# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M6: the director, a pipeline of gated phases over run_plan.

brief -> storyboard -> (the user's approval) -> build -> sound -> qc -> delivery.

* The chat's model is the director: it writes the brief and the storyboard with this tool
  (``creative_pipeline``); the rest it starts with ``run`` and follows with ``status``.
* The storyboard stops the pipeline until the user approves it. Only the user can: the approval is a
  code the storyboard step gives, which the user writes in their own message ("approvo CODE"). The
  server reads that message itself, so the model cannot approve in the user's place; an API key never
  approves. The app's API approves too (routes/creative.py), for the interface of M7.
* ``run`` does the phases in order. The work that needs judgment goes to the specialists
  (specialists.py) as small tasks of a run_plan; what does not (laying the timeline out, loading it in
  the app, exporting, measuring) is done here, the same way every time, and every phase ends with a
  check of its outputs. QC sends each defect it measures to the specialist who fixes it, and checks
  again.
* Resuming: a phase that is done is never done again; a phase that stopped (a restart, the model
  ejected, an error) goes on from its steps already done, and its plan resumes from the tasks already
  completed (run_plan keeps them). The app's project is always the saved file, so a stopped task starts
  from what it saved.
* Every step is in the phase's history in creative.json, and in the chat's trace.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import time
import unicodedata
import uuid
from typing import Any, Callable, Optional

from core.creative import layout, schema
from core.creative.apps import cards
from core.creative.apps.contract import CapabilityError
from core.plugins import request_review

from . import (
    approvals,
    assemble,
    human_review,
    look,
    made_of,
    qc,
    request,
    specialists,
    state,
    subjects,
    variants,
)

MAX_FIX_ROUNDS = 2
APPROVE_WORD = "approvo"
_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
MAX_SCENES = 40
# A specialist has a bounded number of turns and minutes: a long film is split so every task ends.
SCENES_PER_TASK = 8
_VERDICT_EXAMPLE = (
    'VISUAL_QC: [{"id": 1, "status": "passed", "reason": "..."}, '
    '{"id": 2, "status": "failed", "reason": "...", "frames": %s}]'
)
MAX_PLAN_TASKS = 12  # core/plugins/supervisor.py takes no more in one plan


def _tasks(name: str, agent: str, instructions: str, lines: list[str]) -> list[dict]:
    """One task per group of scenes; independent, so free model slots work on them at once."""
    return [
        {
            "id": name if first == 0 else f"{name}-{first // SCENES_PER_TASK + 1}",
            "agent": agent,
            "task": instructions + "\n".join(lines[first : first + SCENES_PER_TASK]),
        }
        for first in range(0, len(lines), SCENES_PER_TASK)
    ]


class PipelineError(ValueError):
    """What the director cannot do now, in words for the model and the user."""


class HumanReviewPending(PipelineError):
    """The owner must supply evidence for the sealed draft."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _text_of(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
    return ""


def last_user_text(branch: Optional[list]) -> str:
    """The user's own last message in this turn's conversation (what they typed, not a tool result)."""
    for message in reversed(branch or []):
        if isinstance(message, dict) and message.get("role") == "user":
            return _text_of(message)
    return ""


def _trace(session_id: Optional[str], phase: str, status: str, **detail) -> None:
    try:
        from core.inference import agent_trace
        agent_trace.current(session_id).add("creative_phase", phase, status = status, **detail)
    except Exception:  # noqa: BLE001 - the trace is a record, never a reason to stop
        pass


# --- reading the pipeline ------------------------------------------------------------------------


def _phase_status(doc: dict, name: str) -> str:
    entry = state.phase(doc, name)
    status = entry.get("status")
    if (
        name == "qc"
        and status in ("done", "skipped")
        and not entry.get("verified_draft")
        and state.phase(doc, "delivery").get("status") != "done"
    ):
        # An older QC pass had no evidence certificate. Do not promise delivery or resume it.
        return "pending"
    return status


def status(workdir: str) -> dict:
    doc, _, _ = layout.read(workdir)
    phases = []
    for name in state.PHASES:
        entry = state.phase(doc, name)
        phases.append(
            {
                "phase": name,
                "status": _phase_status(doc, name),
                "updated": entry.get("updated"),
                "steps": entry.get("steps") or [],
                "last": (entry.get("history") or [{}])[-1],
            }
        )
    board = state.phase(doc, "storyboard")
    approved = board.get("approved") or {}
    changed = bool(approved) and not approvals.storyboard_approved(workdir, doc)
    return {
        "title": doc.get("title"),
        "phases": phases,
        "next": _next_step(doc, changed),
        "storyboard_changed_since_approval": changed,
        "scenes": len(doc.get("scenes") or []),
        "music": (doc.get("timeline") or {}).get("music"),
    }


def _next_step(doc: dict, changed: bool) -> str:
    get = lambda name: _phase_status(doc, name)  # noqa: E731
    if get("brief") != "done":
        return "write the brief (action brief)"
    if get("storyboard") in ("pending", "failed", "in_progress"):
        return "write the storyboard (action storyboard)"
    if get("storyboard") == "waiting_approval":
        return "the user approves the storyboard: they write 'approvo CODE' with the code shown to them"
    if changed:
        return (
            "the storyboard changed since the user approved it: show it again (action storyboard)"
        )
    for name in ("build", "sound", "qc", "delivery"):
        if name in ("qc", "delivery") and get(name) == "waiting_approval":
            return "supply missing human evidence in Quality & delivery, then run the pipeline"
        if get(name) not in ("done", "skipped"):
            return f"run the pipeline (action run): next phase {name}"
    return "done: the film is delivered"


# --- brief and storyboard ------------------------------------------------------------------------


def _entries(value: Any) -> list[str]:
    """A list of the style, however it was written: ["loudness: -16"], {"loudness": -16}, one text."""
    if isinstance(value, dict):
        value = [{key: item} for key, item in value.items()]
    elif not isinstance(value, (list, tuple)):
        value = [value]
    texts = []
    for item in value:
        pairs = item.items() if isinstance(item, dict) else [(None, item)]
        texts += [str(v) if k is None else f"{k}: {v}" for k, v in pairs]
    return [text[:400] for text in texts][:30]


def set_brief(workdir: str, arguments: dict) -> dict:
    goal = str(arguments.get("goal") or "").strip()
    seconds = arguments.get("duration_seconds")
    if not goal:
        raise PipelineError("the brief needs its goal")
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not 3 <= seconds <= 600
    ):
        raise PipelineError("duration_seconds must be the film's length, 3 to 600 seconds")
    style_in = arguments.get("style") or {}
    if not isinstance(style_in, dict):
        raise PipelineError("style must be an object")

    def apply(doc: dict) -> dict:
        brief = doc.setdefault("brief", {})
        brief.update(
            {
                "goal": goal[:4000],
                "audience": str(arguments.get("audience") or "").strip()[:2000],
                "duration_seconds": float(seconds),
                "formats": [str(f)[:40] for f in arguments.get("formats") or []][:5],
                "notes": str(arguments.get("notes") or "").strip()[:4000],
            }
        )
        brief.pop("title", None)  # an earlier film's
        for key in ("title", "language", "voice"):
            given = str(arguments.get(key) or "").strip()[:200]
            if given:
                brief[key] = given
            elif key in arguments:  # an empty one takes the earlier film's away
                brief.pop(key, None)
        style = doc.setdefault("style", {})
        for key in ("tone",):
            if style_in.get(key):
                style[key] = str(style_in[key])[:2000]
        # The look of a project stays from film to film; the volumes were one film's.
        style["rules"] = [
            rule
            for rule in style.get("rules") or []
            if str(rule).split(":")[0].split("=")[0].strip().lower() not in qc.MIX_FIELDS
        ]
        for key in ("palette", "fonts", "rules"):
            if style_in.get(key) is not None:  # an empty list takes the old ones away
                style[key] = _entries(style_in[key])
        entry = state.phase(doc, "brief")
        state.set_status(entry, "done", "brief written")
        board = state.phase(doc, "storyboard")
        if board.get("status") in ("done", "waiting_approval"):
            # A new brief makes the storyboard and its approval old.
            board.pop("approval_request", None)
            state.set_status(board, "pending", "brief changed: storyboard to write again")
        return dict(brief)

    return state.update(workdir, apply)


def _code() -> str:
    return "".join(secrets.choice(_CODE_ALPHABET) for _ in range(6))


def _title_scene(doc: dict, scenes: list[dict]) -> None:
    """A first scene captioned with the film's own name is its title: animated over the picture, not
    in a small box. Any other caption (a place, a date) stays one."""
    first = scenes[0]
    text = str(first.get("title_text") or "")
    names = [(doc.get("brief") or {}).get("title"), (scenes[-1].get("card") or {}).get("title")]
    if (
        len(scenes) < 2
        or first.get("card")
        or first["duration_seconds"] < cards.MIN_SECONDS
        or text.casefold() not in [str(name).casefold() for name in names if name]
        or cards.available()
    ):
        return
    first["card"] = cards.clean({"title": text})
    del first["title_text"]
    first.pop("title_style", None)


def _other_shapes(workdir: str, scenes: list[dict]) -> str:
    """What to know, before the user approves, about pictures made in another shape than the film."""
    doc, _, _ = layout.read(workdir)
    size = assemble.frame_size(doc)
    odd = []
    for scene in scenes:
        asset = state.asset_by_id(doc, scene.get("asset") or "") or {}
        if asset.get("kind") == "image":
            path = os.path.join(workdir, *str(asset["path"]).split("/"))
            if os.path.isfile(path) and not look.fills(path, size):
                odd.append(str(scene["id"]))
    if not odd:
        return ""
    return (
        f"The pictures of {', '.join(odd)} do not have the film's shape: each is shown whole on a blurred "
        f"copy of itself, small in the frame. If you made them for this film, make them again at "
        f"{size[0]}x{size[1]} and write the storyboard with those: the other formats are cut from them "
        "around the subject, by themselves."
    )


def _not_as_asked(run: "Run", branch: Optional[list]) -> tuple[list[dict], bool]:
    """(the points of the storyboard that are not what the user wrote, whether they were already sent
    back once for this message). A review that cannot be made finds nothing and stops nothing."""
    if run.session_id is None and run.plan_runner is None:
        return [], False
    doc = run.doc()
    board = state.phase(doc, "storyboard")
    messages = request_review.said(branch, state.phase(doc, "brief").get("said"))
    if not messages:
        return [], False
    turn = _sha(last_user_text(branch))
    again = board.get("sent_back") == turn
    try:
        report = run.plan(
            "storyboard",
            "request",
            "Is it the film the user asked for?",
            [
                {
                    "id": "request",
                    "agent": request_review.AGENT,
                    "task": request.question(messages, doc),
                }
            ],
            fresh = True,
        )
    except PipelineError:
        return [], again
    points = request_review.verdict(report) or []
    wrong = [p for p in points if p["status"] == "failed"]

    def keep(doc: dict) -> None:
        state.phase(doc, "brief")["said"] = messages
        if wrong:
            state.phase(doc, "storyboard")["sent_back"] = turn

    state.update(run.workdir, keep)
    return wrong, again


def _model_sees() -> bool:
    try:
        from core.plugins.model_router import remote_now
        from routes.inference import get_llama_cpp_backend

        backend = get_llama_cpp_backend()
        return remote_now() is None and bool(getattr(backend, "is_vision", False))
    except Exception:  # noqa: BLE001 - not known: the film is not looked at
        return False


def _the_rest(scenes: list, wanted: float) -> dict:
    """The one scene without a length gets what the others leave of the film's, or nothing."""
    lengths = [s.get("duration_seconds") if isinstance(s, dict) else 0 for s in scenes]
    if lengths.count(None) != 1:
        return {}
    known = [s for s in lengths if isinstance(s, (int, float)) and not isinstance(s, bool)]
    left = round(wanted - sum(known), 3)
    return {"seconds": left} if len(known) == len(lengths) - 1 and 1 <= left <= 15 else {}


def _film_slug(doc: dict) -> str:
    plain = (
        unicodedata.normalize("NFKD", _film_name(doc)).encode("ascii", "ignore").decode().lower()
    )
    return re.sub(r"[^a-z0-9]+", "-", plain)[:40].strip("-") or "film"


def _named_only(doc: dict, scene: dict) -> list[str]:
    """The pictures and clips a scene names in words and does not have. A clip of snow made for the opening was in
    its description, not in its ``asset``: the film came out with a dark opening, and it passed the checks."""
    words = f"{scene.get('description') or ''} {scene.get('title') or ''}"
    return [
        str(asset["id"])
        for asset in doc.get("assets") or []
        if asset.get("kind") in ("image", "video")
        # "bottega" is also a word of the user's language; "neve-vetrina-1280x720" is only a name.
        and re.search(r"[-_\d]", str(asset.get("id") or ""))
        and re.search(rf"(?<![\w-]){re.escape(str(asset['id']))}(?![\w-])", words)
    ]


def set_storyboard(workdir: str, arguments: dict, branch: Optional[list]) -> dict:
    scenes_in = arguments.get("scenes")
    if not isinstance(scenes_in, list) or not scenes_in or len(scenes_in) > MAX_SCENES:
        raise PipelineError(f"scenes must be a list of 1 to {MAX_SCENES} scenes")
    code = _code()

    request: dict = {}
    rest: dict = {}

    def apply(doc: dict) -> dict:
        if state.phase(doc, "brief").get("status") != "done":
            raise PipelineError("write the brief first")
        wanted = float((doc.get("brief") or {}).get("duration_seconds") or 0)
        scenes, seen, total = [], set(), 0.0
        rest.clear()
        rest.update(_the_rest(scenes_in, wanted))
        for index, raw in enumerate(scenes_in, start = 1):
            if not isinstance(raw, dict):
                raise PipelineError(f"scene {index} is not an object")
            sid = (
                re.sub(r"[^A-Za-z0-9_.-]", "-", str(raw.get("id") or f"s{index}"))[:40]
                or f"s{index}"
            )
            if sid in seen:
                raise PipelineError(f"two scenes have the id {sid}")
            seen.add(sid)
            seconds = raw.get("duration_seconds")
            if rest and seconds is None:
                seconds = rest["seconds"]
                rest["scene"] = sid
                raw = {**raw, "duration_seconds": seconds}
            if (
                isinstance(seconds, bool)
                or not isinstance(seconds, (int, float))
                or not 0.5 <= seconds <= 120
            ):
                said = "it is missing" if seconds is None else f"it is {seconds!r}"
                raise PipelineError(f"scene {sid}: duration_seconds must be 0.5 to 120, and {said}")
            total += float(seconds)
            asset_id, prompt = raw.get("asset"), str(raw.get("prompt") or "").strip()
            if asset_id:
                asset = state.asset_by_id(doc, str(asset_id))
                if asset is None or asset.get("kind") not in ("image", "video"):
                    raise PipelineError(f"scene {sid}: there is no picture asset {asset_id!r}")
            elif not prompt and not raw.get("card"):
                raise PipelineError(
                    f"scene {sid}: give an asset (an image or video of the project), a prompt to "
                    "generate one, or a card (an animated title card)"
                )
            if not asset_id and not prompt and (told := _named_only(doc, raw)):
                raise PipelineError(
                    f"scene {sid}: its description speaks of {' and '.join(told)}, but the scene has no "
                    "\"asset\", so the card would be on a bare background. Give as asset the one that is on "
                    "screen, or leave it out of the description if it is not in the scene"
                )
            try:
                card = cards.clean(raw["card"]) if raw.get("card") else None
                film_look = look.clean(raw.get("look", arguments.get("look")))
                motion = look.motion_of(raw.get("motion"), index - 1)
            except (CapabilityError, look.LookError) as exc:
                raise PipelineError(f"scene {sid}: {exc}") from None
            if card:
                missing = cards.available()
                if missing:
                    raise PipelineError(f"scene {sid}: {missing}")
                if seconds < cards.MIN_SECONDS:
                    raise PipelineError(
                        f"scene {sid}: a card needs at least {cards.MIN_SECONDS:g} s to be read"
                    )
                logo = card.get("logo")
                known = state.asset_by_id(doc, logo or "")
                if known:
                    card["logo"] = known["path"]
                elif logo and not os.path.isfile(os.path.join(workdir, *logo.split("/"))):
                    raise PipelineError(f"scene {sid}: there is no logo {logo!r} in the project")
            previous = state.scene_by_id(doc, sid) or {}
            scene = {
                "id": sid,
                "title": str(raw.get("title") or f"Scene {index}")[:300],
                "description": str(raw.get("description") or "").strip()[:2000],
                "duration_seconds": float(seconds),
                "status": "planned",
                "assets": [],
            }
            if card:
                scene["card"] = card
            if film_look and (asset_id or prompt):
                scene["look"] = film_look
            picture = state.asset_by_id(doc, str(asset_id or "")) or {}
            if (prompt or picture) and picture.get("kind") != "video":
                scene["motion"] = motion
            if prompt:
                scene["prompt"] = prompt[:2000]
            if asset_id:
                scene["asset"] = str(asset_id)
                scene["assets"] = [str(asset_id)]
            elif previous.get("asset") and previous.get("prompt") == prompt:
                scene["asset"] = previous["asset"]  # the picture already made for the same prompt
                scene["assets"] = [previous["asset"]]
            for key in ("title_text", "voice_text"):
                if raw.get(key):
                    scene[key] = str(raw[key]).strip()[:1000]
            if "title_style" in raw:
                if raw["title_style"] not in schema.TITLE_STYLES:
                    raise PipelineError(f"scene {sid}: title_style must be outline or contrast")
                scene["title_style"] = raw["title_style"]
            if isinstance(raw.get("start"), (int, float)) and not isinstance(
                raw.get("start"), bool
            ):
                scene["start"] = float(raw["start"])
            for key in ("volume", "voice_volume"):
                if key in raw:
                    value = raw[key]
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not 0 <= value <= 8
                    ):
                        raise PipelineError(f"scene {sid}: {key} must be a number from 0 to 8")
                    scene[key] = float(value)
            if previous.get("voice_asset") and previous.get("voice_text") == scene.get(
                "voice_text"
            ):
                scene["voice_asset"] = previous["voice_asset"]
            scenes.append(scene)
        _title_scene(doc, scenes)
        for index, (raw, scene) in enumerate(zip(scenes_in, scenes)):
            asked = raw.get("transition", arguments.get("transition"))
            try:
                kind = look.transition_of(asked, total / len(scenes))
            except look.LookError as exc:
                raise PipelineError(f"scene {scene['id']}: {exc}") from None
            if index:
                scene["transition"] = kind
        if wanted and abs(total - wanted) > max(1.0, wanted * 0.1):
            raise PipelineError(
                f"the scenes last {total:g} s and the brief asks for {wanted:g} s: make them add up"
            )
        timeline = doc.setdefault("timeline", {})
        music = arguments.get("music", timeline.get("music"))
        # What quality control will hold the film to: said now, not after the user has approved it.
        gain = qc.rules_of(doc.get("style") or {})[0].get("music_gain")
        if gain is not None:
            if isinstance(music, dict) and music.get("volume") is None:
                music = {**music, "volume": gain}
            volume = music.get("volume") if isinstance(music, dict) else None
            if music is None or (
                isinstance(volume, (int, float)) and abs(round(volume, 3) - gain) > 1e-6
            ):
                now = "there is no music" if music is None else f"music.volume is {volume:g}"
                raise PipelineError(
                    f"the brief's rules ask for music_gain {gain:g} and {now}: make them agree, "
                    "here or by writing the brief again with other rules"
                )
        if music is not None:
            try:
                timeline["music"] = schema.soundtrack(music, doc["assets"], total)
            except schema.SchemaError as exc:
                raise PipelineError(str(exc)) from None
        else:
            timeline.pop("music", None)
        state.phase(doc, "storyboard").pop(state.MUSIC_VOLUME, None)
        timeline["opening"] = "cut" if arguments.get("opening") == "cut" else "fade"
        doc["scenes"] = scenes
        board = state.phase(doc, "storyboard")
        request.clear()
        request.update(code_sha = _sha(code), fingerprint = state.fingerprint(doc))
        board["approval_request"] = {
            "code_sha": _sha(code),
            "fingerprint": state.fingerprint(doc),
            "asked_turn": _sha(last_user_text(branch)),
            "asked_at": state.now(),
        }
        board.pop("approved", None)
        state.set_status(
            board,
            "waiting_approval",
            "storyboard written: waiting for the user's approval",
            scenes = len(scenes),
            seconds = total,
        )
        for name in ("build", "sound", "qc", "delivery"):
            entry = state.phase(doc, name)
            if entry.get("status") not in ("pending",):
                state.set_status(entry, "pending", "storyboard written again")
                entry.pop("steps", None)
        return {"scenes": scenes, "seconds": total, "music": timeline.get("music")}

    out = state.update(workdir, apply)
    approvals.withdraw(workdir)
    approvals.record_request(workdir, request)
    _write_storyboard_md(workdir)
    out["code"] = code
    if rest:
        out["length"] = (
            f"Scene {rest['scene']} had no duration_seconds: it was given the {rest['seconds']:g} s "
            "the others leave. Show the user that."
        )
    odd = _other_shapes(workdir, out["scenes"])
    if odd:
        out["shapes"] = odd
    first = out["scenes"][0]
    if len(out["scenes"]) > 1 and first.get("title_text") and not first.get("card"):
        out["opening"] = (
            "The first scene's title_text is only a small caption in a corner. If it is the film's "
            "title, write the storyboard again giving that scene a card {title, line} beside its "
            "prompt or asset, without title_text: it appears animated over the picture."
        )
    still = [s["id"] for s in out["scenes"] if s.get("title_text") and not s.get("card")]
    brief = layout.read(workdir)[0].get("brief") or {}
    asked = " ".join([last_user_text(branch), str(brief.get("goal")), str(brief.get("notes"))])
    if still and _MOVING_WORDS.search(asked) and not cards.available():
        out["moving_words"] = (
            f"Moving words were asked for, and the title_text of {', '.join(still)} stands still for the "
            "whole scene. Write the storyboard again giving those scenes a card {title, line, place} beside "
            "their asset or prompt, without title_text: it comes in animated over the picture. Never tell "
            "the user that a title_text is animated."
        )
    if _nothing_to_hear(layout.read(workdir)[0]):
        out["sound"] = (
            "This film has no sound at all: no music, no voice, no clip with its own. If the user asked for "
            "music, make it now with creative_generate and write the storyboard again with it; if it could "
            "not be made, try again once more. Otherwise tell the user plainly, before the approval, that "
            "the film will be silent."
        )
    if len(out["scenes"]) > 1 and not out["scenes"][-1].get("card"):
        out["ending"] = (
            "The last scene is not a closing card. Viewers find a film without one cut off: unless "
            "the user asked for none, write the storyboard again with a card {title, line, logo}: beside "
            "the last scene's prompt or asset, without title_text, where it appears over that picture and "
            "the scenes stay as many as they are, or alone in a last scene of 3 to 4 seconds, within the "
            "same total length."
        )
    return out


# In the languages of the app that write it alike: "scritte animate", "animated titles", "texte animé", "textos en
# movimiento", "animierte Schrift".
_MOVING_WORDS = re.compile(
    r"\banim(?:at|az|ad|é|ier)\w*|\bin movimento\b|\ben mo[uv]\w+|\bmoving\b|\bmotion\b", re.I
)


def _nothing_to_hear(doc: dict) -> bool:
    if (doc.get("timeline") or {}).get("music"):
        return False
    for scene in doc.get("scenes") or []:
        if scene.get("voice_text") or scene.get("voice_asset"):
            return False
        asset = state.asset_by_id(doc, str(scene.get("asset") or ""))
        if asset is not None and asset.get("kind") == "video":
            return False
    return True


def _write_storyboard_md(workdir: str) -> None:
    doc, _, _ = layout.read(workdir)
    brief = doc.get("brief") or {}
    lines = [
        f"# Storyboard: {doc.get('title')}",
        "",
        f"Goal: {brief.get('goal')}",
        f"Length: {brief.get('duration_seconds')} s",
        "",
    ]
    music = (doc.get("timeline") or {}).get("music")
    if music:
        asset = state.asset_by_id(doc, music["asset"])
        lines.extend(
            [
                f"Music: {asset['path']} ({music['start']:g} s source, {music['at']:g} s timeline, "
                f"{music['duration_seconds']:g} s duration, gain {music['volume']:g})",
                "",
            ]
        )
    elif _nothing_to_hear(doc):
        lines.extend(["Sound: none, the film is silent", ""])
    at = 0.0
    for scene in doc.get("scenes") or []:
        lines.append(
            f"## {scene['id']} - {scene.get('title')} ({at:g}-{at + scene['duration_seconds']:g} s)"
        )
        at += scene["duration_seconds"]
        lines.append(scene.get("description") or "")
        if scene.get("asset"):
            lines.append(f"- Picture: asset {scene['asset']}")
        if scene.get("prompt"):
            lines.append(f"- Picture to generate: {scene['prompt']}")
        if scene.get("card"):
            card = scene["card"]
            shown = [card.get(key) for key in ("logo", "title", "line") if card.get(key)]
            lines.append(f"- Animated card: {' / '.join(shown)}")
        if scene.get("look"):
            lines.append(f"- Colour: {json.dumps(scene['look'])}")
        if scene.get("title_text"):
            lines.append(f"- Title: {scene['title_text']}")
        if scene.get("voice_text"):
            lines.append(f"- Voice: {scene['voice_text']}")
        lines.append("")
    with open(os.path.join(workdir, "storyboard.md"), "w", encoding = "utf-8") as handle:
        handle.write("\n".join(lines))


# --- the user's approval ------------------------------------------------------------------------


def approve(
    workdir: str,
    code: str,
    *,
    by: str,
    user_text: Optional[str] = None,
    via_app: bool = False,
    request_token: Optional[str] = None,
    expected_sha: Optional[str] = None,
) -> dict:
    """Record the user's approval. ``user_text`` is the user's own message (chat); ``via_app`` the app's
    API, where the user's session itself is the proof."""
    from utils.account_context import current_account

    account = current_account()
    if account.via_api_key:
        raise PipelineError("an API key cannot approve a storyboard: the user approves it")
    if not account.is_owner:
        raise PipelineError("only the owner of the project approves its storyboard")
    code = str(code or "").strip().upper()
    if not approvals.project_id(workdir):
        raise PipelineError(
            "this folder is not registered as a Creative Studio project: enable it from the project first"
        )

    def apply(doc: dict) -> dict:
        board = state.phase(doc, "storyboard")
        asked = board.get("approval_request")
        if board.get("status") != "waiting_approval" or not asked:
            raise PipelineError("no storyboard is waiting for approval")
        # The app displays the exact storyboard and sends its request token. The code
        # itself is never persisted in plaintext; the chat approval path still needs it.
        if via_app and request_token is not None:
            if request_token != asked.get("code_sha"):
                raise PipelineError("the approval request changed: review the current storyboard")
        elif _sha(code) != asked.get("code_sha"):
            raise PipelineError("that is not the code of this storyboard")
        if asked.get("fingerprint") != state.fingerprint(doc):
            raise PipelineError(
                "the storyboard changed since it was shown: show it again (action storyboard)"
            )
        if not approvals.request_recorded(workdir, asked):
            raise PipelineError(
                "Ganjalf has no record of showing this storyboard: show it again (action storyboard)"
            )
        if not via_app:
            said = user_text or ""
            if _sha(said) == asked.get("asked_turn"):
                raise PipelineError("the approval must come in a new message of the user")
            if not re.search(rf"\b{APPROVE_WORD}\s+{re.escape(code)}\b", said, re.IGNORECASE):
                raise PipelineError(
                    f"the user's message does not say '{APPROVE_WORD} {code}': only the user approves"
                )
        board.pop("approval_request", None)
        board["approved"] = {"at": state.now(), "by": by, "fingerprint": state.fingerprint(doc)}
        for scene in doc.get("scenes") or []:
            scene["status"] = "approved"
        # The volume this music was first approved at: what louder and lower are said of, afterwards.
        music = (doc.get("timeline") or {}).get("music") or {}
        if not qc.only_music_is_heard(doc, planned = True):
            board.pop(state.MUSIC_FIRST, None)
        elif (board.get(state.MUSIC_FIRST) or {}).get("asset") != music.get("asset"):
            board[state.MUSIC_FIRST] = {"asset": music.get("asset"), "volume": music.get("volume")}
        state.set_status(board, "done", "storyboard approved by the user", by = by)
        return dict(board["approved"])

    approved = state.update(workdir, apply, expected_sha = expected_sha if via_app else None)
    approvals.record_approval(workdir, approved["fingerprint"])
    return approved


def ask_changes(workdir: str, notes: str) -> None:
    def apply(doc: dict) -> None:
        board = state.phase(doc, "storyboard")
        board.pop("approval_request", None)
        board.pop("approved", None)
        state.set_status(board, "pending", "the user asked for changes", notes = notes[:2000])

    state.update(workdir, apply)
    approvals.withdraw(workdir)


# --- running the phases ------------------------------------------------------------------------


def _film_name(doc: dict) -> str:
    """The film's own name: said in the brief, or the title it shows; the project's name last."""
    first = (doc.get("scenes") or [{}])[0]
    shown = (first.get("card") or {}).get("title") or first.get("title_text")
    return str((doc.get("brief") or {}).get("title") or shown or doc.get("title") or "film")


class Run:
    """One ``run``: what the phases need from the chat (its session, to start the specialists' plans)."""

    def __init__(
        self,
        workdir: str,
        *,
        session_id: Optional[str],
        cancel_event = None,
        plan_runner: Optional[Callable[..., str]] = None,
        app: Optional[str] = None,
        **plan_kwargs: Any,
    ) -> None:
        self.workdir = workdir
        self.session_id = session_id
        self.cancel_event = cancel_event
        self.plan_runner = plan_runner
        self.plan_kwargs = plan_kwargs
        self.app = app
        self.log: list[str] = []

    # helpers
    def doc(self) -> dict:
        return layout.read(self.workdir)[0]

    def stopped(self) -> bool:
        return bool(self.cancel_event is not None and self.cancel_event.is_set())

    def mark(
        self,
        name: str,
        status: Optional[str] = None,
        event: Optional[str] = None,
        step: Optional[str] = None,
        **detail,
    ) -> None:
        def apply(doc: dict) -> None:
            entry = state.phase(doc, name)
            if step:
                steps = entry.setdefault("steps", [])
                if step not in steps:
                    steps.append(step)
            if status:
                state.set_status(entry, status, event, **detail)
            elif event:
                state.note(entry, event, **detail)

        state.update(self.workdir, apply)
        _trace(self.session_id, name, status or "step", event = event, step = step)
        if event:
            self.log.append(f"{name}: {event}")

    def steps(self, name: str) -> list[str]:
        return list(state.phase(self.doc(), name).get("steps") or [])

    def plan(
        self,
        name: str,
        step: str,
        goal: str,
        tasks: list[dict],
        *,
        fresh: bool = False,
    ) -> str:
        """Resume only a plan for the exact same instructions and specialists.

        Reusing the phase/step name alone can revive obsolete instructions from a different
        defect, or a previous version's fallback agent. Legacy plans without a signature
        are intentionally created anew; finished assets still live in creative.json.
        """
        from storage import agent_work_db

        doc = self.doc()
        entry = state.phase(doc, name)
        plans = entry.get("plans") or {}
        signature = _sha(
            json.dumps({"goal": goal, "tasks": tasks}, sort_keys = True, ensure_ascii = False)
        )
        signatures = entry.get("plan_signatures") or {}
        previous = plans.get(step) if not fresh and signatures.get(step) == signature else None
        arguments: dict
        if previous:
            run = None
            try:
                run = agent_work_db.get_run(previous)
            except Exception:  # noqa: BLE001
                run = None
            wanted = {t["id"]: (t["agent"], t["task"]) for t in tasks}
            existing = {
                t["key"]: (t["agent"], t["content"])
                for t in (run or {}).get("tasks", [])
                if not t.get("replaced")
            }
            if (
                run is not None
                and run.get("status") in ("interrupted", "running", "cancelled")
                and existing == wanted
            ):
                arguments = {"resume": previous}
                self.mark(name, event = f"{step}: resuming the specialists' plan", plan = previous)
            else:
                previous = None
        if not previous:
            previous = f"cs-{uuid.uuid4().hex[:8]}"
            arguments = {"goal": goal, "tasks": tasks}

            def keep(doc: dict) -> None:
                entry = state.phase(doc, name)
                entry.setdefault("plans", {})[step] = previous
                entry.setdefault("plan_signatures", {})[step] = signature

            state.update(self.workdir, keep)
            self.mark(
                name,
                event = f"{step}: specialists at work",
                agents = sorted({t["agent"] for t in tasks}),
                plan = previous,
            )
        runner = self.plan_runner
        if runner is None:
            from core.plugins.supervisor import run_plan as runner
        report = runner(
            arguments,
            session_id = self.session_id,
            cancel_event = self.cancel_event,
            plan_id = None if "resume" in arguments else previous,
            **self.plan_kwargs,
        )
        return str(report or "")

    # what the specialists are given
    @staticmethod
    def _without_picture(doc: dict) -> list[dict]:
        return [
            s
            for s in doc.get("scenes") or []
            if (s.get("prompt") or not s.get("card"))
            and not state.asset_by_id(doc, s.get("asset") or "")
        ]

    @staticmethod
    def _without_start(doc: dict) -> list[tuple[dict, dict]]:
        """(scene, its video) for the videos nobody has chosen the part of."""
        found = []
        for scene in doc.get("scenes") or []:
            asset = state.asset_by_id(doc, scene.get("asset") or "")
            if asset and asset.get("kind") == "video" and scene.get("start") is None:
                found.append((scene, asset))
        return found

    @staticmethod
    def _without_voice(doc: dict) -> list[dict]:
        return [
            s
            for s in doc.get("scenes") or []
            if s.get("voice_text") and not state.asset_by_id(doc, s.get("voice_asset") or "")
        ]

    def _picture_tasks(self, doc: dict) -> list[dict]:
        width, height = assemble.frame_size(doc)
        return _tasks(
            "pictures",
            specialists.GRAPHICS,
            (
                f"Generate one picture for each of these scenes with creative_generate (kind image, "
                f"width {width}, height {height}, the prompt given), and after each one give it to "
                f"its scene with creative_scene (scene, asset = the asset id the result names):\n"
            ),
            [
                f"- scene {s['id']} ({s['duration_seconds']:g} s): {s.get('prompt')}"
                for s in self._without_picture(doc)
            ],
        )

    def _timing_tasks(self, doc: dict) -> list[dict]:
        videos = self._without_start(doc)
        lengths = self._lengths([a for _, a in videos]) if videos else {}
        return _tasks(
            "timing",
            specialists.EDITOR,
            (
                "For each of these scenes choose the second of its video where the scene starts, so "
                "the scene shows the best part and does not run past the video's end (start + "
                "the scene's length <= the video's length). Set it with creative_scene (scene, "
                "start):\n"
            ),
            [
                f"- scene {s['id']} ({s['duration_seconds']:g} s, {s.get('description') or s.get('title')}): "
                f"video {a['path']}, {lengths.get(a['path'], '?')} s long"
                for s, a in videos
            ],
        )

    def _voice_tasks(self, doc: dict) -> list[dict]:
        brief = doc.get("brief") or {}
        language = brief.get("language") or "it"
        voice = brief.get("voice")
        return _tasks(
            "voice",
            specialists.VOICE,
            (
                f"Generate the voice line of each of these scenes with creative_generate (kind voice, "
                f"text = the line, language {language!r}"
                + (f", voice {voice!r}" if voice else "")
                + "), and give it to its scene with creative_scene (scene, voice_asset = the asset id "
                f"the result names). A line longer than its scene must be shortened first:\n"
            ),
            [
                f"- scene {s['id']} ({s['duration_seconds']:g} s): {s['voice_text']}"
                for s in self._without_voice(doc)
            ],
        )

    # another shape of the same film
    def _subjects(self, doc: dict, size: tuple[int, int]) -> dict:
        """By scene, where the subject is at each moment looked at: what a cut to another shape
        follows. A scene nobody could place has [], and is cut around its middle."""
        known = variants.known_focus(self.workdir, doc, size)
        new = [s for s in doc.get("scenes") or [] if s.get("id") not in known]
        shown = subjects.sheets(self.workdir, {**doc, "scenes": new}, size) if new else []
        if not shown:
            return known
        try:
            said = self.plan(
                "build",
                "subjects",
                "Where the subject is in each picture",
                [
                    {
                        "id": "subjects",
                        "agent": specialists.QC,
                        "task": subjects.question(shown),
                    }
                ],
                fresh = True,
            )
        except PipelineError as exc:
            self.log.append(f"build: the subjects could not be placed: {exc}")
            return known
        found = subjects.answer(said, shown)
        if not found:  # nothing readable: not the same as pictures without a subject
            return known
        return {**{entry["scene"]: [] for entry in shown}, **found, **known}

    def variant(
        self,
        sequence: Optional[str],
        format: str,
        framing: str,
        scenes: Optional[list] = None,
    ) -> dict:
        """The film in another shape, with its own measures, its own review and its own delivery."""
        shown, only = variants.adjusted(self.doc(), scenes)
        sequence = variants.name_for(self.workdir, sequence, format, framing, only)
        made = variants.finished(self.workdir, sequence, format, framing, only)
        if made is None:
            doc = self.doc()
            size = variants.size_of(format)
            focus = self._subjects(doc, size) if framing == "cover" and size else {}
            if self.stopped():
                raise PipelineError("stopped")
            made = variants.render(
                self.workdir, sequence, format, framing, focus = focus, scenes = scenes
            )
        folder = f"renders/variants/{sequence}/qc"
        voice_consent = self._voice_permission()
        report = qc.check(
            self.workdir,
            film = made["film"],
            app = made["app"],
            project = made["project"],
            media = made["media"],
            folder = folder,
        )
        rules = list(report["rules_to_check_by_eye"])
        if framing == "cover":
            rules.append(variants.WHOLE_SUBJECT)
        report["rules_to_check_by_eye"] = rules
        report["technical_passed"] = report["passed"]
        if report["passed"] and rules:
            sheets = report["facts"].get("review_sheets")
            if not sheets:
                try:
                    frames = report["facts"].get("frames") or []
                    sheets = qc.review_sheets(self.workdir, frames, folder)
                    report["facts"]["on_sheets"] = qc.in_review(frames)
                except (OSError, ValueError):
                    sheets = []
                report["facts"]["review_sheets"] = sheets
            visual = self._by_eye(
                "qc", f"variant-{sequence}", report, rules, voice_consent, shown = shown
            )
            report["visual_review"] = visual
            report["passed"] = visual["status"] == "passed"
            for check in visual["checks"]:
                if check["rule"] == variants.WHOLE_SUBJECT and check["status"] == "failed":
                    variants.note_cut(self.workdir, sequence, check.get("frames"))
        if voice_consent:
            report["voice_consent"] = voice_consent
        qc._write_report(self.workdir, report, folder)
        visual = report["visual_review"]
        out = {
            key: made.get(key) for key in ("sequence", "size", "framing", "follows", "app", "film")
        }
        out["report"] = f"{folder}/report.md"
        out["measured"] = {"defects": report["defects"], "warnings": report["warnings"]}
        out["findings"] = [f["message"] for f in report["findings"]][:12]
        out["looked_at"] = visual
        if not report["passed"]:
            out["qc"] = (
                "incomplete"
                if report["technical_passed"] and visual["status"] == "incomplete"
                else "failed"
            )
            variants.note_quality(self.workdir, sequence, out["qc"])
            return out
        certificate = {
            "sha256": made["sha256"],
            "manifest": made["production"],
            "visual_review": visual,
        }
        variants.note_quality(self.workdir, sequence, "passed", certificate)
        out["qc"] = "passed"
        out["delivered"] = variants.deliver(self.workdir, sequence, _film_slug(self.doc()))
        out["made_of"] = made_of.materials(self.workdir)
        return out

    # the phases
    def reopen_if_changed(self) -> None:
        """A film already delivered, with something changed since: its phases are to do again. What was
        generated is kept, so only what the change touches is made anew."""
        doc = self.doc()
        certificate = state.phase(doc, "qc").get("verified_draft") or {}
        if (
            state.phase(doc, "delivery").get("status") != "done"
            or not certificate.get("manifest")
            or certificate["manifest"] == human_review.production_digest(doc)
        ):
            return

        def apply(doc: dict) -> None:
            for name in PHASE_RUNNERS:
                entry = state.phase(doc, name)
                state.set_status(entry, "pending", "changed after the delivery: made again")
                entry.pop("steps", None)

        state.update(self.workdir, apply)
        self.log.append("the film was changed after its delivery: a new version is made")

    def build(self) -> None:
        name = "build"
        if "pictures" not in self.steps(name):
            doc = self.doc()
            pictures = self._picture_tasks(doc)
            # What does not wait for the pictures goes with them, in one plan: how many of these
            # specialists work at once is the supervisor's decision, by the machine and its models.
            # What does not fit in one plan is asked for by the later steps, as before.
            beside = [*self._timing_tasks(doc), *self._voice_tasks(doc)]
            beside = beside[: max(0, MAX_PLAN_TASKS - len(pictures))]
            if pictures or len({t["agent"] for t in beside}) > 1:
                both = bool(pictures and beside)
                self.plan(
                    name,
                    "production" if beside else "pictures",
                    "The film's pictures, cuts and voice-over"
                    if both or not pictures
                    else "Pictures for the storyboard's scenes",
                    [*pictures, *beside],
                )
                still = [s["id"] for s in self._without_picture(self.doc())]
                if still:
                    raise PipelineError(f"these scenes still have no picture: {', '.join(still)}")
            self.mark(name, step = "pictures", event = "every scene has its picture")
        if "timing" not in self.steps(name):
            tasks = self._timing_tasks(self.doc())
            if tasks:
                self.plan(name, "timing", "Where each video scene starts", tasks)
                for scene, _ in self._without_start(self.doc()):
                    # Not chosen: from the beginning, said in the history.
                    self.mark(name, event = f"scene {scene['id']}: no start chosen, from 0 s")
            self.mark(name, step = "timing", event = "each video scene has where it starts")
        self._assemble(name, "rough cut loaded in the app")
        doc = self.doc()

        def built(doc: dict) -> None:
            for scene in doc.get("scenes") or []:
                scene["status"] = "built"
                if scene.get("asset") and scene["asset"] not in (scene.get("assets") or []):
                    scene.setdefault("assets", []).append(scene["asset"])

        state.update(self.workdir, built)

    def _lengths(self, assets: list[dict]) -> dict:
        from core.creative.apps.ffmpeg import Ffmpeg
        from core.media import render

        out = {}
        runner = Ffmpeg(self.workdir)._run
        for asset in assets:
            try:
                out[asset["path"]] = round(render.probe(asset["path"], runner)["seconds"] or 0, 2)
            except Exception:  # noqa: BLE001 - the editor is told it is not known
                out[asset["path"]] = "?"
        return out

    def _assemble(self, name: str, event: str) -> None:
        doc = self.doc()
        assemble.write_timeline(self.workdir, doc)
        loaded = assemble.load_into_app(self.workdir, self.app)
        self.app = loaded.get("app") or self.app
        self.mark(name, step = "assembled", event = event, app = loaded.get("app"))

    def sound(self) -> None:
        name = "sound"
        doc = self.doc()
        lines = [s for s in doc.get("scenes") or [] if s.get("voice_text")]
        music = (doc.get("timeline") or {}).get("music")
        if not lines:
            if music:
                self._assemble(name, "approved soundtrack loaded in the app")
            else:
                self.mark(name, "skipped", "no scene has a voice line or soundtrack")
            return
        if "voice" not in self.steps(name):
            tasks = self._voice_tasks(doc)
            if tasks:
                self.plan(name, "voice", "The voice-over lines", tasks)
                still = [s["id"] for s in self._without_voice(self.doc())]
                if still:
                    raise PipelineError(
                        f"these scenes still have no voice line: {', '.join(still)}"
                    )
            self.mark(name, step = "voice", event = "every voice line is generated")
        self._assemble(name, "voice lines and any approved soundtrack loaded in the app")

    def _voice_permission(self) -> dict | None:
        try:
            return human_review.verified_voice_consent(self.workdir)
        except human_review.ReviewError as exc:
            raise HumanReviewPending(str(exc)) from exc

    def quality(self) -> dict:
        name = "qc"
        # A stopped run may leave the editor's saved project behind creative.json
        # (e.g. scene gains were persisted just before the process was ejected).
        # Rebuild from the approved project's current scenes before measuring, not
        # from a possibly stale app document. Assets and completed phases are reused.
        if self.stopped():
            raise PipelineError("stopped")
        voice_consent = self._voice_permission()
        existing = human_review.current(self.workdir)
        if existing:
            candidate, report = existing
            if not candidate.get("evidence"):
                raise HumanReviewPending("supply the missing human evidence in Quality & delivery")
            report = human_review.combined(candidate, report)
            if voice_consent:
                report["voice_consent"] = voice_consent
            certificate = {
                "sha256": candidate["draft_sha"],
                "manifest": candidate["manifest"],
                "visual_review": report["visual_review"],
                "human_review": report["human_review"],
            }
            if report.get("facts", {}).get("app"):
                certificate["app"] = report["facts"]["app"]
            qc._write_report(self.workdir, report)
            state.update(
                self.workdir, lambda doc: state.phase(doc, name).update(verified_draft = certificate)
            )
            approvals.record_certificate(self.workdir, certificate)
            self.mark(
                name, step = "by_eye", event = "human evidence recorded for the exact reviewed draft"
            )
            return report
        pid = human_review.project_id(self.workdir)
        if pid:
            from storage import creative_db
            creative_db.clear_qc_review(pid)
            creative_db.clear_seals(pid, approvals.CERTIFICATE)
        state.update(self.workdir, lambda doc: state.phase(doc, name).pop("verified_draft", None))
        rules, _ = qc.rules_for(self.doc())
        for edit in qc.mix_corrections(self.doc(), rules):
            specialists.change_scene(self.workdir, edit, by = "qc-mix")
        self._assemble(name, "current scene settings loaded in the app before quality control")
        report: dict = {}
        for round_no in range(MAX_FIX_ROUNDS + 1):
            if self.stopped():
                raise PipelineError("stopped")
            self._export("renders/draft.mp4")
            report = qc.check(self.workdir, film = "renders/draft.mp4", app = self.app)
            self.mark(
                name,
                event = "measured" if round_no == 0 else f"measured again after fix {round_no}",
                passed = report["passed"],
                defects = report["defects"],
                warnings = report["warnings"],
            )
            if report["passed"]:
                break
            if round_no == MAX_FIX_ROUNDS:
                raise PipelineError(
                    f"after {MAX_FIX_ROUNDS} rounds of fixes the film still has {report['defects']} defect(s): "
                    "see qc/report.md"
                )
            self._fix(name, round_no + 1, report)
            self._assemble(name, f"fixes of round {round_no + 1} loaded in the app")
        from core.creative import assets

        draft = os.path.join(self.workdir, "renders", "draft.mp4")
        draft_hash = assets.sha256_of(draft) if os.path.isfile(draft) else None
        production = self._production_digest()
        voice_consent = self._voice_permission()
        if voice_consent:
            report["voice_consent"] = voice_consent
        rules = report.get("rules_to_check_by_eye") or []
        if rules:
            visual = self._by_eye(name, "by_eye", report, rules, voice_consent)
            report["visual_review"] = visual
            report["technical_passed"] = True
            report["passed"] = visual["status"] == "passed"
            qc._write_report(self.workdir, report)
            if not report["passed"]:
                self.mark(name, event = "visual review " + visual["status"], visual_review = visual)
                if draft_hash and human_review.seal(self.workdir, report, draft_hash, production):
                    raise HumanReviewPending(
                        "supply the missing human evidence in Quality & delivery"
                    )
                raise PipelineError(
                    "visual review "
                    + visual["status"]
                    + ": see qc/report.md; the measured draft is preserved"
                )
            self.mark(name, step = "by_eye", event = "visual review passed")
        else:
            report["look"] = self._look(name, report, voice_consent)
            if report.get("film"):
                qc._write_report(self.workdir, report)
        # Certify the exact reviewed bytes and manifest, so delivery need not render a different movie.
        if voice_consent:
            qc._write_report(self.workdir, report)
        if draft_hash:
            if (
                not os.path.isfile(draft)
                or draft_hash != assets.sha256_of(draft)
                or production != self._production_digest()
            ):
                raise PipelineError(
                    "the draft or production settings changed during quality control"
                )
            certificate = {
                "sha256": draft_hash,
                "manifest": production,
                "visual_review": report.get(
                    "visual_review", {"status": "not_required", "checks": []}
                ),
            }
            if self.app:
                certificate["app"] = self.app
            if report.get("look"):
                certificate["look"] = report["look"]
            state.update(
                self.workdir, lambda doc: state.phase(doc, name).update(verified_draft = certificate)
            )
            approvals.record_certificate(self.workdir, certificate)
        return report

    def _look(self, name: str, report: dict, voice_consent: Optional[dict]) -> dict:
        """A film without rules of its own was delivered with only its lengths and levels measured. Its
        frames are looked at too: what is wrong is told to the user, and does not hold the film back."""
        if self.plan_runner is None and not _model_sees():
            return {"status": "incomplete", "reason": "the model cannot see images", "checks": []}
        try:
            return self._by_eye(name, "look", report, qc.looks(self.doc()), voice_consent)
        except PipelineError as exc:
            if self.stopped():
                raise
            return {"status": "incomplete", "reason": str(exc)[:300], "checks": []}

    def _by_eye(
        self,
        name: str,
        step: str,
        report: dict,
        rules: list[str],
        voice_consent: Optional[dict],
        shown: Optional[dict] = None,
    ) -> dict:
        """The rules nobody can measure. One that is about the pixels alone, and held for exactly these frames,
        still holds: with only the music lowered, a reviewer failed the scene it had passed an hour before.
        So does one that held for some of the frames: with only the last card changed, two scenes that had
        not been touched were failed."""
        facts = report.get("facts", {})
        try:
            frames = qc.sheets_digest(self.workdir, facts.get("review_sheets") or [])
            each = qc.frames_digests(self.workdir, facts.get("on_sheets") or []) if frames else {}
        except (OSError, ValueError):
            frames, each = "", {}
        by_pixels = (qc.TITLE_LEGIBILITY, variants.WHOLE_SUBJECT)
        held = [
            rule
            for rule in rules
            if frames
            and rule in by_pixels
            and (
                approvals.already_seen(self.workdir, frames, rule)
                or (
                    each
                    and all(approvals.already_seen(self.workdir, d, rule) for d in each.values())
                )
            )
        ]
        asked = [rule for rule in rules if rule not in held]
        settled = {
            rule: [
                frame
                for frame, digest in each.items()
                if approvals.already_seen(self.workdir, digest, rule)
            ]
            for rule in asked
            if rule in by_pixels
        }
        seen = (
            self._ask_by_eye(name, step, report, asked, voice_consent, shown, settled)
            if asked
            else {"status": "passed", "checks": []}
        )
        for check in seen["checks"]:
            if check.get("frames"):
                check["frames"] = qc.frame_names(check["frames"], facts.get("on_sheets") or [])
                if not check["frames"]:
                    check.pop("frames")
            if not frames or check["rule"] not in by_pixels:
                continue
            good = []
            if check["status"] == "passed":
                good = [frames, *each.values()]
            elif check["status"] == "failed":
                # The reviewer names every frame where the rule fails: it held for the others. Without the
                # names, or with one that is not there, nothing is taken as good.
                bad = set(check.get("frames") or [])
                if bad and bad <= set(settled.get(check["rule"]) or []):
                    check["reason"] = (
                        "Only frames that had already passed, pixel for pixel, were named."
                    )
                    check["status"] = "passed"
                    good = [frames, *each.values()]
                elif bad and bad <= set(each):
                    failing = {each[frame] for frame in bad}
                    good = [digest for digest in each.values() if digest not in failing]
            for digest in good:
                approvals.record_seen(self.workdir, digest, check["rule"])
        seen["status"] = qc.verdict_of(seen["checks"]) if seen["checks"] else seen["status"]
        if not held or (asked and not seen["checks"]):
            return seen
        given = {check["rule"]: check for check in seen["checks"]}
        same = {"status": "passed", "reason": "The same frames were looked at before, and it held."}
        checks = [
            {**given.get(rule, {"rule": rule, **same}), "id": number}
            for number, rule in enumerate(rules, 1)
        ]
        return {**seen, "checks": checks}

    def _ask_by_eye(
        self,
        name: str,
        step: str,
        report: dict,
        rules: list[str],
        voice_consent: Optional[dict],
        shown: Optional[dict] = None,
        settled: Optional[dict] = None,
    ) -> dict:
        """What a reviewer that sees the film's own frames says of these rules. ``shown``: the project as
        this shape has it, when it has something of its own. ``settled``: by rule, the frames for which it already held."""
        sheets = report.get("facts", {}).get("review_sheets") or []
        if not sheets:
            return {
                "status": "incomplete",
                "reason": "no complete set of review frames",
                "checks": [],
            }
        language = (self.doc().get("brief") or {}).get("language")
        example = [f["name"] for f in report["facts"].get("on_sheets") or []][-1:] or ["end"]
        verdict = self.plan(
            name,
            step,
            "Evidence review of the exported film",
            [
                {
                    "id": "by-eye",
                    "agent": specialists.QC,
                    "task": (
                        "Open every contact sheet with view_image: " + ", ".join(sheets) + ". "
                        "These are frames from the measured draft; request any necessary full-size frames "
                        "together in one additional turn, using the paths in the context below. "
                        "Review the rules below using the appropriate evidence: pixels for visuals, "
                        "recorded settings and generation provenance for configuration. "
                        "Output exactly one line VISUAL_QC: followed by a JSON "
                        "array of objects with integer id, status (passed/failed/unverified), and reason "
                        "(at most 25 words: cite the frame or limitation"
                        + (f"; written in the language {language!r}" if language else "")
                        + "); a failed one that is about what is seen has also frames, the names of ALL the "
                        "frames where it fails, as they are written under them on the sheets: a frame left "
                        f"out counts as passed. For example: {_VERDICT_EXAMPLE % json.dumps(example)}\n"
                        "End with RESULT: done if the review was performed, "
                        "even when it found defects. Never claim that a rule was checked without evidence.\n"
                        + "\n".join(
                            f"{i}. {rule}"
                            + (
                                f" (Pixel for pixel, these frames were already looked at and passed this rule: "
                                f"{', '.join(settled[rule])}. Judge it on the others.)"
                                if (settled or {}).get(rule)
                                else ""
                            )
                            for i, rule in enumerate(rules, 1)
                        )
                        + "\n\n"
                        + qc.review_context(
                            shown or self.doc(), report, voice_consent = voice_consent
                        )
                    ),
                }
            ],
            fresh = True,
        )
        return qc.visual_result(verdict, rules)

    def _fix(self, name: str, round_no: int, report: dict) -> None:
        by_owner: dict[str, list[dict]] = {}
        for finding in report["findings"]:
            if finding["severity"] == "defect":
                by_owner.setdefault(finding["owner"], []).append(finding)
        tasks = []
        doc = self.doc()
        for owner, found in by_owner.items():
            if owner not in (specialists.EDITOR, specialists.GRAPHICS, specialists.VOICE):
                raise PipelineError(
                    "a defect for the director: " + "; ".join(f["message"] for f in found)
                )
            lines = []
            for f in found:
                where = []
                scene = None
                if f.get("clip") is not None and 0 <= f["clip"] < len(doc.get("scenes") or []):
                    scene = doc["scenes"][f["clip"]]
                    where.append(f"scene {scene['id']}")
                line = f"- {f['message']}" + (f" ({', '.join(where)})" if where else "")
                if owner == specialists.VOICE:
                    # Preserve the speaker of the take being replaced. Clone-only models
                    # cannot generate with a nameless default, and picking another saved
                    # voice would change the speaker without the user's direction.
                    brief = doc.get("brief") or {}
                    take = state.asset_by_id(doc, (scene or {}).get("voice_asset") or "") or {}
                    params = (take.get("generation") or {}).get("params") or {}
                    language = brief.get("language") or params.get("language") or "it"
                    voice = brief.get("voice") or params.get("voice")
                    line += f" Regenerate using language {language!r}."
                    if voice:
                        line += f" Use voice {voice!r}."
                    else:
                        line += " Omit the voice argument; if the model requires a reference, report that it needs a user-selected voice. Do not pick a different saved voice."
                lines.append(line)
            if owner == specialists.EDITOR and any(f["check"] == "sound" for f in found):
                raise PipelineError(
                    "audio mastering did not satisfy QC; preserve the mix and inspect the draft"
                )
            tasks.append(
                {
                    "id": f"fix-{owner.split('-')[-1]}",
                    "agent": owner,
                    "task": "Quality control measured these defects in the film; fix each one with creative_scene, "
                    "on the scenes named:\n" + "\n".join(lines),
                }
            )
        # A new measured draft can have completely different findings from an earlier round
        # with the same number. Never resume that old correction plan.
        before = doc.get("scenes")
        self.plan(
            name,
            f"fix{round_no}",
            f"Fixes from quality control, round {round_no}",
            tasks,
            fresh = True,
        )
        if self.stopped():
            raise PipelineError("stopped")
        if self.doc().get("scenes") == before:
            raise PipelineError(
                "the specialists did not change any scene; the measured draft is preserved"
            )
        self.mark(name, event = f"fix round {round_no} done by " + ", ".join(sorted(by_owner)))

    def _export(self, out: str) -> dict:
        from core.creative.apps import service
        from core.creative.apps.ffmpeg import Ffmpeg

        result = service.run("media.export", {"out": out}, self.workdir, app = self.app)
        if not result.ok:
            raise PipelineError(f"the export did not run: {result.error}")
        rules, _ = qc.rules_for(self.doc(), Ffmpeg(self.workdir)._run)
        try:
            mastering = qc.master_audio(self.workdir, out, rules)
        except qc.QcError as exc:
            # QC measures the preserved, unmastered export too; never leave an old
            # report claiming a new draft passed after an audio processing failure.
            self.mark("qc", event = "audio mastering unsuccessful", reason = str(exc))
            mastering = None
        if mastering:
            self.mark("qc", event = "combined audio mastered", **mastering)
        return result.as_dict()

    def _production_digest(self) -> str:
        return human_review.production_digest(self.doc())

    def delivery(self) -> dict:
        name = "delivery"
        # Delivery may be resumed after a restart. Copy the certified draft bytes; never
        # silently substitute another export for the film the reviewer actually saw.
        if self.stopped():
            raise PipelineError("stopped")
        doc = self.doc()
        certificate = state.phase(doc, "qc").get("verified_draft") or {}
        # A changed UI preference applies to the next draft, not an already reviewed one.
        if certificate.get("app") in ("filmcraft", "ffmpeg", "filmcraft-desktop"):
            self.app = certificate["app"]
        self._assemble(name, "current scene settings loaded in the app before delivery")
        doc = self.doc()
        slug = _film_slug(doc)
        os.makedirs(os.path.join(self.workdir, "deliver"), exist_ok = True)
        number = 1 + sum(
            1
            for f in os.listdir(os.path.join(self.workdir, "deliver"))
            if f.startswith(slug + "-v") and f.endswith(".mp4")
        )
        out = f"deliver/{slug}-v{number}.mp4"
        voice_consent = self._voice_permission()
        certificate = state.phase(doc, "qc").get("verified_draft")
        if not certificate:
            self.mark("qc", "failed", "review certificate missing")
            raise PipelineError("review certificate missing; run quality control again")
        import shutil
        import tempfile
        from core.creative import assets
        from core.creative.apps import paths

        try:
            source = paths.resolve(
                self.workdir, "renders/draft.mp4", write = False, app = "ffmpeg", must_exist = True
            )
        except paths.PathError as exc:
            self.mark("qc", "failed", "reviewed draft missing or inaccessible")
            raise PipelineError("the reviewed draft is missing; run quality control again") from exc
        target = paths.resolve(self.workdir, out, write = True, app = "ffmpeg")
        if (
            certificate.get("manifest") != self._production_digest()
            or certificate.get("sha256") != assets.sha256_of(source)
            or certificate.get("visual_review", {}).get("status") not in ("passed", "not_required")
            or not human_review.delivery_valid(self.workdir, certificate)
            or not approvals.certificate_recorded(self.workdir, certificate)
        ):
            self.mark("qc", "failed", "the reviewed draft or production settings changed")
            raise PipelineError("the reviewed draft changed, run quality control again")
        if paths.project_relative(self.workdir, source) != "renders/draft.mp4":
            raise PipelineError("the reviewed draft is not inside the project")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir = os.path.dirname(target), delete = False) as handle:
                temporary = handle.name
                with open(source, "rb") as source_file:
                    shutil.copyfileobj(source_file, handle)
            if assets.sha256_of(temporary) != certificate["sha256"]:
                raise PipelineError("the delivered copy differs from the verified draft")
            os.replace(temporary, target)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)
        report = qc.check(self.workdir, film = out, app = self.app)
        report["visual_review"] = certificate["visual_review"]
        if certificate.get("look"):
            report["look"] = certificate["look"]
        if certificate.get("human_review"):
            report["human_review"] = certificate["human_review"]
        if voice_consent:
            report["voice_consent"] = voice_consent
        report["technical_passed"] = report["passed"]
        qc._write_report(self.workdir, report)
        if not report["passed"]:
            raise PipelineError(f"the delivered film did not pass the checks: see qc/report.md")
        from core.creative import assets

        path = os.path.join(self.workdir, *out.split("/"))
        digest = assets.sha256_of(path)

        def record(doc: dict) -> dict:
            asset_id = assets._asset_id(doc, f"{slug}-v{number}")  # noqa: SLF001
            st = os.stat(path)
            doc.setdefault("assets", []).append(
                {
                    "id": asset_id,
                    "path": out,
                    "origin": "render",
                    "kind": "video",
                    "sha256": digest,
                    "bytes": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                    "added": state.now(),
                    "by": "director",
                }
            )
            after = [
                h
                for p in doc.get("phases") or []
                for h in p.get("history") or []
                if h.get("event") == "scene changed after the approval"
            ]
            doc.setdefault("versions", []).append(
                {
                    "id": f"v{number}",
                    "at": state.now(),
                    "files": {out: digest},
                    "note": "delivered by the pipeline",
                    "changed_after_approval": [
                        {"scene": h.get("scene"), "by": h.get("by"), "changes": h.get("changes")}
                        for h in after
                    ],
                }
            )
            return {"asset": asset_id, "changed_after_approval": len(after)}

        recorded = state.update(self.workdir, record)
        self.mark(
            name,
            step = "delivered",
            event = f"delivered {out}",
            film = out,
            seconds = report["facts"].get("film_seconds"),
        )
        return {"film": out, **recorded, "qc": report}


PHASE_RUNNERS = ("build", "sound", "qc", "delivery")


def run(workdir: str, **options: Any) -> dict:
    """Do the phases that are not done, in order, after the approval. Stops at the first that cannot
    finish, saying why; a later ``run`` goes on from there."""
    doc, _, _ = layout.read(workdir)
    board = state.phase(doc, "storyboard")
    if state.phase(doc, "brief").get("status") != "done":
        raise PipelineError("write the brief first (action brief)")
    if board.get("status") != "done" or not board.get("approved"):
        raise PipelineError(
            "the storyboard is not approved by the user: nothing is built before the approval"
        )
    if board["approved"].get("fingerprint") != state.fingerprint(doc):
        raise PipelineError(
            "the storyboard changed since the user approved it: show it again (action storyboard) "
            "and wait for the approval"
        )
    if not approvals.storyboard_approved(workdir, doc):
        raise PipelineError(
            "the storyboard is not approved by the user as far as Ganjalf recorded: show it again "
            "(action storyboard) and wait for the approval"
        )
    runner = Run(workdir, **options)
    runner.reopen_if_changed()
    done: dict = {}
    for name in PHASE_RUNNERS:
        current = runner.doc()
        entry = state.phase(current, name)
        if _phase_status(current, name) in ("done", "skipped"):
            continue
        runner.mark(name, "in_progress", "started" if not entry.get("steps") else "resumed")
        try:
            if name == "build":
                runner.build()
            elif name == "sound":
                runner.sound()
            elif name == "qc":
                done["qc"] = runner.quality()
            else:
                done["delivery"] = runner.delivery()
        except HumanReviewPending as exc:
            runner.mark(name, "waiting_approval", str(exc))
            return {"stopped_at": name, "reason": str(exc), "log": runner.log, **done}
        except (PipelineError, assemble.AssemblyError, qc.QcError) as exc:
            runner.mark(name, "failed", f"stopped: {exc}")
            return {"stopped_at": name, "reason": str(exc), "log": runner.log, **done}
        except Exception as exc:  # noqa: BLE001 - stays resumable, and says why
            runner.mark(name, "failed", f"stopped: {type(exc).__name__}: {exc}")
            return {
                "stopped_at": name,
                "reason": f"{type(exc).__name__}: {exc}",
                "log": runner.log,
                **done,
            }
        if state.phase(runner.doc(), name).get("status") != "skipped":
            runner.mark(name, "done", "done")
    return {"done": True, "log": runner.log, **done}


# --- the tool ------------------------------------------------------------------------------------

TOOL = {
    "type": "function",
    "function": {
        "name": "creative_pipeline",
        "description": (
            "For a film only. A request for just a song, a picture, a clip or a spoken line does not go through "
            "here: use creative_generate and give the user the file. "
            "The Creative Studio pipeline of this project, which you direct: brief -> storyboard -> the "
            "user's approval -> build -> sound -> quality control -> delivery. Actions: "
            "status (where it stands and what is next); "
            "brief (title = the film's own name, which names its file, goal, audience, duration_seconds, formats like '1280x720', notes, language, voice = a "
            "saved voice id or 'saved:Exact voice name' for local generation, or a ready voice 'ready:F1'-'ready:F5' female, 'ready:M1'-'ready:M5' male, style {tone, palette, fonts, rules (numeric linear mix gains: video_gain_min, video_gain_max, voice_gain, music_gain; use name: value)}); "
            "storyboard (scenes: [{id, title, description, duration_seconds, asset = a picture of the "
            "project OR prompt = a picture to generate OR card = an animated title card {title, line, logo = an asset id or image path, background, color, accent, place = top, middle or bottom; the words are made to fit every format, so keep them as the user wants them}: alone it is on a plain background, with an asset or prompt it is over that picture (the way to open a film, and to have moving words over any scene, photo or clip: title_text is only a small caption that does not move), look, start, title_text, title_style (outline or contrast), "
            "voice_text, volume, voice_volume}], optional "
            "music {asset = registered audio id, start = source offset, at = timeline offset, duration_seconds, volume = linear gain}; "
            "look = the film's colour, for every scene or for one: natural, warm, cool, vivid, soft, cinematic, vintage, black_and_white, "
            "or {name, brightness, contrast, saturation, warmth} with numbers from -1 to 1; "
            "end the film with a plain card of 3 to 4 seconds unless the user wants none, and open with one when it suits; "
            "motion = the slow camera move on a still picture: zoom_in, zoom_out, left, right, up, down, or still for a "
            "screenshot, a chart or a logo (moves alternate when not given); the film comes in from black unless opening is 'cut'; "
            "transition = dissolve or cut, for the film or for how one scene comes in (by its pace when not given); "
            "music null removes the soundtrack; scenes add up to the "
            "brief's length): it returns a code; show the storyboard to the user and ask them to reply "
            "'approvo CODE' to approve, or to say what to change. You cannot approve for the user; "
            "approve (code): records the approval, and only works when the user's own last message says "
            "'approvo CODE'; "
            "changes (notes): the user asked for changes, write the storyboard again; "
            "run: builds, adds the sound, checks quality (each defect goes to the specialist who fixes it) "
            "and delivers, phase by phase. If review requires human evidence, the owner supplies it in "
            "Quality & delivery for the sealed draft; never supply it on their behalf. "
            "Saved local voice takes require separate owner authorization in the app before quality control or delivery. "
            "A phase already done is not done again, and a run that stopped "
            "goes on from where it stopped. variant (format, framing, scenes): the same film in another shape (say a vertical one), from the approved storyboard and existing assets, without touching the main film: it is rendered, measured and looked at by itself, and delivered in deliver/variants/ only if it passes. format is the size wanted, like '1080x1920': it needs no new brief, which would take the approval away. framing defaults to contain (all the picture visible, possible black bars); cover fills the frame and cuts the rest, following the subject of each scene. Use cover when the user requests it or leaves the framing to you. What only this shape is to have (a closing card of another colour, one scene brighter) goes in scenes: [{id, card, look, motion, title_style}], only what differs; a card that has a picture behind it shows the picture and not its background, so for a card of a plain colour give also asset: ''; never change the main film's scenes for it, nor run the main film again."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "status",
                        "brief",
                        "storyboard",
                        "approve",
                        "changes",
                        "run",
                        "variant",
                    ],
                },
                "title": {"type": "string"},
                "goal": {"type": "string"},
                "audience": {"type": "string"},
                "duration_seconds": {"type": "number"},
                "formats": {"type": "array", "items": {"type": "string"}},
                "notes": {"type": "string"},
                "language": {"type": "string"},
                "voice": {
                    "type": "string",
                    "description": "brief: who reads; empty for a film without a voice after one that had it",
                },
                "style": {"type": "object"},
                "scenes": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "storyboard: all the scenes; variant: only what this shape has of its own",
                },
                "look": {"type": ["string", "object"]},
                "opening": {"type": "string", "enum": ["fade", "cut"]},
                "transition": {"type": "string", "enum": list(look.TRANSITIONS)},
                "music": {
                    "type": ["object", "null"],
                    "properties": {
                        "asset": {"type": "string"},
                        "start": {"type": "number"},
                        "at": {"type": "number"},
                        "duration_seconds": {"type": "number"},
                        "volume": {"type": "number"},
                    },
                    "required": ["asset", "duration_seconds"],
                },
                "code": {"type": "string"},
                "sequence": {
                    "type": "string",
                    "description": "variant: a name for it; left out, it gets one",
                },
                "format": {"type": "string"},
                "framing": {"type": "string", "enum": ["contain", "cover"]},
            },
            "required": ["action"],
        },
    },
}


def tool(
    arguments: Any,
    workdir: str,
    *,
    session_id: Optional[str] = None,
    cancel_event = None,
    conversation_branch: Optional[list] = None,
    **plan_kwargs: Any,
) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return "Error: creative_pipeline arguments are not valid JSON"
    if not isinstance(arguments, dict):
        return "Error: creative_pipeline takes an object with an action"
    from core.creative import protect

    if not workdir or not os.path.isdir(workdir) or not protect.is_creative(workdir):
        return "Error: this chat's folder is not a Creative Studio project"
    workdir = os.path.realpath(workdir)
    action = str(arguments.get("action") or "status")
    try:
        if action == "status":
            return json.dumps(status(workdir), ensure_ascii = False)
        if action == "brief":
            brief = set_brief(workdir, arguments)
            return "Brief written. Next: the storyboard.\n" + json.dumps(brief, ensure_ascii = False)
        if action == "storyboard":
            made = set_storyboard(workdir, arguments, conversation_branch)
            wrong, again = _not_as_asked(
                Run(workdir, session_id = session_id, cancel_event = cancel_event, **plan_kwargs),
                conversation_branch,
            )
            hints = [made[k] for k in ("shapes", "opening", "sound", "ending") if made.get(k)]
            if wrong and not again:
                return (
                    "Storyboard written, but do NOT show it yet. Compared with the user's own words, this is "
                    "missing or different:\n"
                    + "\n".join(f"- {p['asked']}: {p['reason']}" for p in wrong)
                    + "".join(f"\n- {hint}" for hint in hints)
                    + "\nWrite the storyboard again with these right (action storyboard, every scene)."
                )
            return (
                f"Storyboard written ({len(made['scenes'])} scenes, {made['seconds']:g} s; storyboard.md). "
                + "".join(f"\nTo decide first: {hint}\n" for hint in hints)
                + (f"{made['length']} " if made.get("length") else "")
                + (
                    "Tell the user what is still not as they asked: "
                    + "; ".join(f"{p['asked']} ({p['reason']})" for p in wrong)
                    + ". "
                    if wrong
                    else ""
                )
                + "The pipeline now WAITS for the user. Show them the storyboard, scene by scene, including any soundtrack, and tell them: "
                f"to approve it they reply exactly: {APPROVE_WORD} {made['code']} . Or they say what to change. "
                "Stop here and wait for their answer; do not call approve yourself."
            )
        if action == "approve":
            from utils.account_context import current_account

            done = approve(
                workdir,
                str(arguments.get("code") or ""),
                by = "user (chat)",
                user_text = last_user_text(conversation_branch),
            )
            _trace(session_id, "storyboard", "approved", by = done.get("by"))
            return "Storyboard approved by the user. Next: creative_pipeline run."
        if action == "changes":
            ask_changes(workdir, str(arguments.get("notes") or ""))
            return "Noted: write the storyboard again with the user's changes (action storyboard)."
        if action == "variant":
            made = Run(
                workdir, session_id = session_id, cancel_event = cancel_event, **plan_kwargs
            ).variant(
                arguments.get("sequence"),
                arguments.get("format"),
                arguments.get("framing", "contain"),
                arguments.get("scenes"),
            )
            if made["qc"] == "passed":
                said = (
                    f"Variant delivered, with its own quality control passed: {made['delivered']}. "
                )
            elif made["qc"] == "incomplete":
                said = (
                    "The variant is a draft, NOT delivered: its review could not be finished. The same "
                    "call again only does the review. "
                )
            else:
                said = (
                    "The variant is a draft, NOT delivered: its own quality control did not pass. Say what "
                    "is wrong, correct it, and call variant again. What only this shape needs goes in its "
                    'scenes, as [{"id": "s5", "card": {"place": "top"}, "look": {"brightness": -0.3}}], also '
                    "motion and title_style: creative_scene would change the main film too, which then has to be "
                    "made again. Where a subject is cut away at an edge, "
                    "do not make new pictures for it: they would take the place of the main film's too. "
                    "Call variant again with framing contain, which shows each picture whole on a blurred "
                    "copy of itself, or ask the user which they prefer. "
                )
            return said + json.dumps(made, ensure_ascii = False)
        if action == "run":
            result = run(workdir, session_id = session_id, cancel_event = cancel_event, **plan_kwargs)
            if result.get("done"):
                delivered = result.get("delivery") or {}
                return (
                    f"Pipeline done. Film: {delivered.get('film')} (asset {delivered.get('asset')}); quality "
                    f"control passed. Scene edits recorded after the approval: {delivered.get('changed_after_approval', 0)}.\n"
                    + qc.look_text(workdir)
                    + made_of.text(workdir)
                    + "\n".join(result["log"])
                )
            return (
                f"Pipeline stopped in phase {result['stopped_at']}: {result['reason']}\n"
                + "\n".join(result["log"])
                + "\nA later run goes on from here."
            )
        return f"Error: unknown action {action!r}"
    except (PipelineError, specialists.SceneError, variants.VariantError) as exc:
        return f"Error: {exc}"
