# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M6: the specialists the director gives work to.

Four agents, offered only in a Creative Studio project (core/plugins/agents.available_agents): editing,
graphics and titles, voice, quality control. They ask for capabilities, never for an app's commands: the
part of their instructions about the apps is written from what the apps on this machine can do now, as
the registry read it from each app's own command list (core/creative/apps/registry.py), so an app that
is replaced or updated changes the instructions, not the agents.

``creative_scene`` is how a specialist changes the storyboard after the user approved it, and only in
what the approval leaves to them: the picture a scene uses, where a video starts, a title's wording, the
voice line and the volumes. Each change is written in the phase's history.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Optional

from core.creative import layout
from core.creative.apps import cards
from core.media.project import TITLE_STYLES

from . import look, qc, state

EDITOR = "creative-editor"
GRAPHICS = "creative-graphics"
VOICE = "creative-voice"
QC = "creative-qc"

_COMMON = (
    "You work on one task of a Creative Studio project, a short film. The project's description is "
    "creative.json (brief, style, scenes = the storyboard the user approved, assets); read it first. "
    "Never touch assets/source/: those are the user's originals. Use the tools you are given; you "
    "cannot run commands or edit files directly. Change a scene only with creative_scene. Work only on "
    "the scenes your task names, and report what you did with the asset ids and the scene ids."
)

SPECIALISTS: tuple[dict, ...] = (
    {
        "id": EDITOR,
        "name": EDITOR,
        "builtin": True,
        "creative": True,
        "description": "Creative Studio: editing. Timing of the scenes, which part of a video a scene uses, the volumes.",
        "tools": ["Read", "Glob", "ViewImage", "CreativeScene"],
        "body": (
            "You are the editor. You decide where each video scene starts (creative_scene start, seconds "
            "into the video) so the best part of it is seen, and the volumes (creative_scene volume for "
            "the scene's own sound, voice_volume for its voice line; 1 is unchanged). Change only the manifest "
            "and report. The director rebuilds the timeline, exports, and measures your corrections; never export a stale timeline."
        ),
    },
    {
        "id": GRAPHICS,
        "name": GRAPHICS,
        "builtin": True,
        "creative": True,
        "description": "Creative Studio: graphics and titles. Pictures generated for the scenes, the titles over them.",
        "tools": [
            "Read",
            "Glob",
            "ViewImage",
            "CreativeGenerate",
            "CreativeScene",
        ],
        "body": (
            "You are the graphics and titles specialist. For a scene that needs a picture, generate it "
            "with creative_generate (kind image, the scene's prompt, width 1280 and height 720 unless the "
            "task says otherwise), then give it to the scene: creative_scene with the asset id the "
            "result names. A title must be read whole; a title whose rectangle goes past the frame is cut. Shorten "
            "such a title (creative_scene title_text) keeping its meaning and its language: creative_scene "
            "measures the new title at once and says whether it fits. For poor contrast, set creative_scene "
            "title_style=contrast (dark translucent backplate and stronger outline). Do not edit the app file: "
            "the director rebuilds from the current scenes and checks the rendered film."
        ),
    },
    {
        "id": VOICE,
        "name": VOICE,
        "builtin": True,
        "creative": True,
        "description": "Creative Studio: voice. The voice-over lines of the scenes, generated and given to them.",
        "tools": ["Read", "Glob", "CreativeGenerate", "CreativeScene"],
        "body": (
            "You are the voice specialist. For each scene of your task with a voice line (voice_text), "
            "generate it with creative_generate (kind voice, text = the line, the language and the voice "
            "your task gives), then give it to the scene: creative_scene voice_asset with the asset id "
            "the result names. A line must fit its scene: if the generated audio is longer than the "
            "scene, shorten the line (creative_scene voice_text) and generate it again."
        ),
    },
    {
        "id": QC,
        "name": QC,
        "builtin": True,
        "creative": True,
        "description": "Creative Studio: quality control. Measures the exported film and says what is wrong and who fixes it.",
        "read_only": True,
        "tools": ["ViewImage"],
        "body": (
            "You are quality control, a read-only evidence reviewer. The director has already measured "
            "the export and prepared labelled contact sheets and the relevant production context. "
            "Immediately open every required sheet using view_image in parallel and inspect the pixels. "
            "If needed request additional full-size frames together in one more turn, then report. "
            "If any sheet cannot be seen, report "
            "RESULT: incomplete, never substitute metadata, OCR or scripts. Follow the task's exact "
            "VISUAL_QC JSON format for every numbered rule. Use actual pixels for visual claims, recorded "
            "generation provenance for model/language settings and measured facts for technical claims. "
            "Do not claim to hear audio or infer user consent. Report defects honestly; RESULT: done means "
            "the review was performed, not that every rule passed. Do not edit or export the film."
        ),
    },
)


def capabilities_text(workdir: Optional[str]) -> str:
    """What the apps on this machine can do now, from their own command lists."""
    try:
        from core.creative.apps import registry
        from core.creative.apps.contract import CAPABILITIES, DESKTOP_ONLY
        found = registry.known()
    except Exception:  # noqa: BLE001 - the agent works without the list
        return ""
    lines = [
        "The creative_app capabilities on this machine now (ask for these, never for commands):"
    ]
    for capability, (what, _kind) in CAPABILITIES.items():
        if capability in DESKTOP_ONLY:
            continue
        able = [
            name
            for name, entry in found.items()
            if ((entry.get("capabilities") or {}).get(capability) or {}).get("ok")
        ]
        lines.append(
            f"- {capability}: {what}. "
            + (f"Served by: {', '.join(able)}." if able else "No app can do it now.")
        )
    silent = [
        name
        for name, entry in found.items()
        if entry.get("checking") and not entry.get("capabilities")
    ]
    if silent:
        lines.append(f"Not known yet, still being checked: {', '.join(silent)}.")
    return "\n".join(lines)


def agents_for(
    workdir: Optional[str],
    *,
    listing: bool = False,
    film: bool = False,
) -> list[dict]:
    """The specialists, with today's capabilities in their instructions; none outside a creative project.
    ``listing``: only who they are, without asking any application anything. ``film``: named where the
    first creative tool makes the project one, so that the list the model reads does not change then."""
    from core.creative.apps import service

    if not service.offered(workdir) and not (film and listing):
        return []
    if listing:
        return [dict(agent) for agent in SPECIALISTS]
    caps = capabilities_text(workdir)
    out = []
    for agent in SPECIALISTS:
        body = (
            agent["body"]
            if agent["id"] == QC
            else "\n\n".join(filter(None, (agent["body"], _COMMON, caps)))
        )
        out.append({**agent, "body": body})
    return out


# --- creative_scene ----------------------------------------------------------------------------------

TOOL = {
    "type": "function",
    "function": {
        "name": "creative_scene",
        "description": (
            "Change one scene of the approved storyboard (creative.json), in what is left to the "
            "specialists: asset (the id of the picture, image or video, it shows), start (seconds into "
            "that video), title_text, title_style (outline or contrast; persistent across rebuilds), "
            "look (the scene's colour: a name such as warm, cool, cinematic, natural, or an object with "
            "name, brightness, contrast, saturation, warmth, numbers from -1 to 1: use it when a scene is "
            "too dark, too pale or does not match the others), motion (the camera on a still picture), transition (how the scene comes in: dissolve or cut), card (a title card scene's {title, line, "
            "logo, background, color, accent, place = top, middle or bottom}; what is left out stays as it is; the words are made to fit every "
            "format, upright and square too: never shorten or draw them for that), "
            "voice_text, voice_asset (the id of its generated voice line), "
            "volume, voice_volume (1 is unchanged). Its length, description and order belong to the "
            "user's approval and cannot be changed here."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "scene": {
                    "type": "string",
                    "description": "The scene's id; or 'music' with only volume, when the user wants the film's music louder or lower",
                },
                "asset": {"type": "string"},
                "start": {"type": "number"},
                "title_text": {"type": "string"},
                "title_style": {"type": "string", "enum": list(TITLE_STYLES)},
                "look": {"type": ["string", "object"]},
                "motion": {"type": "string", "enum": list(look.MOTIONS)},
                "transition": {"type": "string", "enum": list(look.TRANSITIONS)},
                "card": {"type": "object"},
                "voice_text": {"type": "string"},
                "voice_asset": {"type": "string"},
                "volume": {"type": "number"},
                "voice_volume": {"type": "number"},
            },
            "required": ["scene"],
        },
    },
}


MUSIC = "music"


class SceneError(ValueError):
    pass


def _number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SceneError(f"{name} must be a number")
    if not low <= value <= high:
        raise SceneError(f"{name} must be between {low:g} and {high:g}")
    return float(value)


def change_scene(
    workdir: str,
    arguments: dict,
    by: str = "specialist",
) -> dict:
    """Apply a creative_scene call; the scene as it is now."""
    scene_id = str(arguments.get("scene") or "").strip()
    if not scene_id:
        raise SceneError("scene is the scene's id")
    if scene_id == MUSIC:
        return change_music(workdir, arguments, by)
    unknown = set(arguments) - {"scene", *state.PRODUCTION_FIELDS}
    if unknown:
        raise SceneError(
            f"{', '.join(sorted(unknown))} cannot be changed here: only {', '.join(state.PRODUCTION_FIELDS)}"
        )
    changes = {k: v for k, v in arguments.items() if k != "scene"}
    if not changes:
        raise SceneError("say what to change")

    def apply(doc: dict) -> dict:
        scene = state.scene_by_id(doc, scene_id)
        if scene is None:
            raise SceneError(f"there is no scene {scene_id!r}")
        clean: dict = {}
        for key, value in changes.items():
            if key in ("asset", "voice_asset"):
                asset = state.asset_by_id(doc, str(value)) or next(
                    (a for a in doc.get("assets") or [] if a.get("path") == str(value)), None
                )
                if asset is None:
                    raise SceneError(f"there is no asset {value!r} in creative.json")
                want = ("image", "video") if key == "asset" else ("audio",)
                if asset.get("kind") not in want:
                    raise SceneError(
                        f"asset {value!r} is {asset.get('kind')}, not {' or '.join(want)}"
                    )
                clean[key] = asset["id"]
            elif key == "start":
                clean[key] = _number(value, "start", 0, 4 * 3600)
            elif key in ("card", "look"):
                if key == "card" and not scene.get("card"):
                    raise SceneError(f"scene {scene_id} is not a title card")
                try:
                    if key == "card" and isinstance(value, dict):
                        value = {**scene["card"], **value}
                    clean[key] = cards.clean(value) if key == "card" else look.clean(value)
                except (cards.CapabilityError, look.LookError) as exc:
                    raise SceneError(str(exc)) from None
            elif key == "motion":
                if value in (None, ""):
                    raise SceneError(f"motion is one of {', '.join(look.MOTIONS)}")
                try:
                    clean[key] = look.motion_of(value, 0)
                except look.LookError as exc:
                    raise SceneError(str(exc)) from None
            elif key == "transition":
                if value not in look.TRANSITIONS:
                    raise SceneError(f"transition is one of {', '.join(look.TRANSITIONS)}")
                clean[key] = value
            elif key == "title_style":
                if value not in TITLE_STYLES:
                    raise SceneError("title_style must be outline or contrast")
                clean[key] = value
            elif key in ("volume", "voice_volume"):
                clean[key] = _number(value, key, 0, 4)
            else:
                text = str(value).strip()
                if len(text) > 1000:
                    raise SceneError(f"{key} is longer than 1000 characters")
                clean[key] = text
        if "voice_asset" in clean:
            from .assemble import _audio_seconds

            voice = state.asset_by_id(doc, clean["voice_asset"])
            length = _audio_seconds(workdir, voice)
            duration = scene.get("duration_seconds")
            if length is None or (duration and length > duration + 0.05):
                raise SceneError(
                    f"voice for scene {scene_id} must fit its {duration:g} s scene "
                    f"(generated: {length if length is not None else 'unknown'} s); shorten the line and regenerate"
                )
        elif "voice_text" in clean and clean["voice_text"] != scene.get("voice_text"):
            # Never keep an old take after changing its narration.
            clean["voice_asset"] = None
        before = {k: scene.get(k) for k in clean}
        scene.update(clean)
        approved = state.phase(doc, "storyboard").get("status") == "done"
        state.note(
            state.phase(doc, _current_phase(doc)),
            "scene changed after the approval" if approved else "scene changed",
            scene = scene_id,
            by = by,
            changes = {k: {"from": before[k], "to": clean[k]} for k in clean},
        )
        return dict(scene)

    return state.update(workdir, apply)


def change_music(workdir: str, arguments: dict, by: str) -> dict:
    """How loud the film's music is, asked for by the user after the approval: which music it is, and where, stay
    theirs to approve. A specialist does not touch it."""
    if set(arguments) != {"scene", "volume"}:
        raise SceneError("of the music only the volume can be changed here")
    volume = _number(arguments["volume"], "volume", 0.001, 8)
    if by != "specialist":
        raise SceneError("the volume of the music is changed only when the user asks for it")

    def apply(doc: dict) -> dict:
        music = (doc.get("timeline") or {}).get("music")
        if not music:
            raise SceneError("the film has no music")
        storyboard = state.phase(doc, "storyboard")
        if storyboard.get("status") != "done":
            raise SceneError(
                "the storyboard is not approved yet: write it again with the new volume"
            )
        before = music["volume"]
        storyboard.setdefault(state.MUSIC_VOLUME, before)
        if qc.only_music_is_heard(doc, planned = True):  # a storyboard approved before this was kept
            storyboard.setdefault(state.MUSIC_FIRST, {"asset": music["asset"], "volume": before})
        music["volume"] = round(volume, 3)
        state.note(
            state.phase(doc, _current_phase(doc)),
            "volume of the music changed",
            by = by,
            changes = {"volume": {"from": before, "to": music["volume"]}},
        )
        return dict(music)

    return state.update(workdir, apply)


def _current_phase(doc: dict) -> str:
    for name in state.PHASES:
        if state.phase(doc, name).get("status") in ("in_progress", "failed"):
            return name
    return "storyboard"


# A title fits when it is at most this share of the frame's width: FilmCraft starts it at 6% of the
# width, FFmpeg centres it; with the 5% title-safe margin on the right, 0.88 fits both.
TITLE_SHARE = 0.88


def title_fit(workdir: str, text: str) -> str:
    """Whether ``text`` fits the frame as a title, measured with the font FFmpeg draws it in."""
    from core.creative import layout
    from core.creative.apps.ffmpeg import _title_bounds

    from . import assemble

    doc, _, _ = layout.read(workdir)
    width, height = assemble.frame_size(doc)
    box = _title_bounds(text, width, height)
    drawn = box[2] - box[0]
    room = width * TITLE_SHARE
    if drawn <= room:
        return f"The title fits: about {drawn:.0f} px of the {room:.0f} px it may take."
    keep = max(1, int(len(text) * room / drawn))
    return (
        f"The title does NOT fit: about {drawn:.0f} px, and it may take {room:.0f} px. Shorten it to about "
        f"{keep} characters and set it again."
    )


def scene_tool(arguments: Any, workdir: str) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return "Error: creative_scene arguments are not valid JSON"
    if not isinstance(arguments, dict):
        return "Error: creative_scene takes an object with the scene's id and what to change"
    from core.creative import protect

    if not workdir or not os.path.isdir(workdir) or not protect.is_creative(workdir):
        return "Error: this chat's folder is not a Creative Studio project"
    try:
        scene = change_scene(workdir, arguments, by = _agent_now())
    except SceneError as exc:
        return f"Error: {exc}"
    text = (
        ("Music" if arguments.get("scene") == MUSIC else "Scene")
        + " changed: "
        + json.dumps(scene, ensure_ascii = False)
    )
    if state.phase(layout.read(workdir)[0], "delivery").get("status") == "done":
        text += (
            "\nThe film already delivered does not show it: creative_pipeline run makes a new version, "
            "with only what changed made again."
        )
    if arguments.get("title_text"):
        try:
            text += "\n" + title_fit(workdir, str(scene.get("title_text") or ""))
        except Exception:  # noqa: BLE001 - the quality check measures it anyway
            pass
    return text


def _agent_now() -> str:
    """The specialist making the call, when a plan's agent is at work in this thread."""
    try:
        from core.plugins import resources
        plan_id, task = resources.plan_task.get()
        if task:
            return f"specialist ({task})"
    except Exception:  # noqa: BLE001
        pass
    return "specialist"
