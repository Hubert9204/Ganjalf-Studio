# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M6: the quality checks of a film, measured, not judged.

What is checked, and who fixes what it finds:
- length: the exported film against the brief's length, and against the app's timeline (editor);
- sound: there is an audio track, not silent, at the loudness of the project's rules (editor, voice);
- cuts: a frame on each side of every cut, kept in qc/frames/ to look at; a black one is a defect
  (editor);
- titles: every title inside the frame (a cut title is a defect) and inside the title-safe margin
  (graphics);
- the storyboard: as many clips as scenes, each about as long as its scene (editor);
- the project's style rules: those written ``name: value`` with a name below are measured; the others
  are reviewed using the appropriate evidence (pixels, production settings, provenance).

FFmpeg and ffprobe run in the OS sandbox as the FFmpeg adapter runs them; the app's own layout comes
from ``timeline.inspect``, so it is the same check whichever app made the film. The report goes to
qc/report.json and qc/report.md.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from typing import Any, Optional

EDITOR = "creative-editor"
GRAPHICS = "creative-graphics"
VOICE = "creative-voice"

# Rules a project can set in style.rules as "name: value"; the defaults otherwise.
RULES = {
    "loudness": -16.0,  # LUFS, integrated: what web video aims at
    "loudness_tolerance": 3.0,
    "title_safe": 5.0,  # per cent of the frame on each side
    "max_title_chars": 60.0,
    "duration_tolerance": 10.0,  # per cent of the brief's length, at least one second
    "min_scene_seconds": 0.5,
    "max_scene_seconds": 60.0,
}
_RULE = re.compile(r"^\s*([a-z_]+)\s*[:=]\s*(-?\d+(?:\.\d+)?)\s*(%|lufs|s)?\s*$", re.IGNORECASE)
# Optional explicit mix constraints (linear gains, before mastering). Older briefs can
# contain the equivalent unambiguous human-readable Italian/English range.
MIX_FIELDS = ("video_gain_min", "video_gain_max", "voice_gain", "music_gain")
_LEGACY_MIX = re.compile(
    r"^(?:Video originale a volume|Original video (?:at )?volume)\s+(\d+(?:\.\d+)?)\s*[-–]\s*"
    r"(\d+(?:\.\d+)?),\s*(?:narrazione|narration)\s+(\d+(?:\.\d+)?),\s*"
    r"(?:musica|music)\s+(\d+(?:\.\d+)?)\.?$",
    re.IGNORECASE,
)
SILENT_LUFS = -50.0
MUSIC_LUFS = (-40.0, -10.0)  # how far a film that is only music goes when the user asks for it
BLACK_LUMA = 0.06
EDGE_SECONDS = 0.05
MAX_CUTS = 60


class QcError(ValueError):
    """The checks cannot run, in words for the caller."""


def rules_of(style: dict) -> tuple[dict, list[str]]:
    """The measured rules (defaults where unset) and the rules left to be checked by eye."""
    values = dict(RULES)
    by_eye: list[str] = []
    for raw in (style or {}).get("rules") or []:
        text = str(raw)
        found = _RULE.match(text)
        legacy = _LEGACY_MIX.fullmatch(text.strip())
        if legacy:
            explicit = dict(zip(MIX_FIELDS, map(float, legacy.groups())))
        elif found and found.group(1).lower() in MIX_FIELDS and found.group(3) is None:
            explicit = {found.group(1).lower(): float(found.group(2))}
        else:
            explicit = {}
            if found and found.group(1).lower() in RULES:
                values[found.group(1).lower()] = float(found.group(2))
            elif text.strip().lower() in (*MIX_FIELDS, *RULES):
                continue  # a measure's name without its number asks for nothing
            elif text.strip():
                by_eye.append(text.strip())
        for key, value in explicit.items():
            if not 0 <= value <= 4 or (key in values and values[key] != value):
                raise QcError(f"invalid or conflicting mix rule: {key}")
            values[key] = value
    if values.get("video_gain_min", 0) > values.get("video_gain_max", 4):
        raise QcError("video_gain_min exceeds video_gain_max")
    return values, by_eye


def rules_for(doc: dict, run = None) -> tuple[dict, list[str]]:
    """The rules of this film. Where the music is all there is to hear, a music asked louder or lower is a
    louder or lower film: levelled to the usual loudness it came out exactly as before. ``run`` tells the clips
    with no sound of their own, as the generated ones are, from those that may be heard."""
    from . import state

    rules, by_eye = rules_of(doc.get("style") or {})
    music = (doc.get("timeline") or {}).get("music") or {}
    board = next((p for p in doc.get("phases") or [] if p.get("id") == "storyboard"), {})
    first = board.get(state.MUSIC_FIRST) or {}
    if (
        first.get("asset") == music.get("asset")
        and only_music_is_heard(doc, run = run)
        and all(
            isinstance(m.get("volume"), (int, float)) and m["volume"] > 0 for m in (first, music)
        )
    ):
        asked = rules["loudness"] + 20 * math.log10(music["volume"] / first["volume"])
        low, high = MUSIC_LUFS
        rules["loudness"] = round(
            max(min(low, rules["loudness"]), min(max(high, rules["loudness"]), asked)), 1
        )
    return rules, by_eye


def looks(doc: dict) -> list[str]:
    """What is looked at in every film: each scene shows what the storyboard says, and nothing is broken."""
    scenes = [s for s in doc.get("scenes") or [] if s.get("description")]
    rules = [f"Scene {s.get('id')} shows: {str(s['description'])[:220]}" for s in scenes[:12]]
    texts = [
        str(t)
        for s in doc.get("scenes") or []
        for t in (s.get("title_text"), *((s.get("card") or {}).values()))
        if t and not str(t).startswith("#")
    ]
    rules.append("No face, hand, body, animal or object is visibly deformed, cut badly or doubled")
    if texts:
        rules.append("These texts are whole, readable and well placed: " + " | ".join(texts)[:400])
    return rules


def look_text(workdir: str) -> str:
    """For the director's answer: what the look at the finished film found."""
    try:
        with open(os.path.join(workdir, "qc", "report.json"), encoding = "utf-8") as handle:
            look = json.load(handle).get("look")
    except (OSError, ValueError):
        return ""
    if not look:
        return ""
    wrong = [c for c in look.get("checks") or [] if c["status"] == "failed"]
    if wrong:
        return (
            "Looking at the finished film, the reviewer saw something wrong. Tell the user, and offer to "
            "make those scenes again:\n"
            + "\n".join(f"- {c['rule']}: {c['reason'][:300]}" for c in wrong)
            + "\n"
        )
    if look.get("status") == "incomplete":
        return (
            f"The film's pictures were not reviewed ({look.get('reason')}): do not say they were.\n"
        )
    return "The finished film's frames were looked at and match the storyboard.\n"


def mix_corrections(doc: dict, rules: dict) -> list[dict]:
    """Only restore scene gains outside explicit constraints, never change the approved music.

    Prefer a compliant previous value from QC history over inventing a new mix.
    """
    from . import state

    history = next((p.get("history", []) for p in doc.get("phases", []) if p.get("id") == "qc"), [])
    edits = []
    for scene in doc.get("scenes", []):
        asset = state.asset_by_id(doc, scene.get("asset") or "") or {}
        bounds = {}
        if asset.get("kind") == "video" and any(k in rules for k in MIX_FIELDS[:2]):
            bounds["volume"] = (rules.get("video_gain_min", 0), rules.get("video_gain_max", 4))
        if scene.get("voice_asset") and "voice_gain" in rules:
            bounds["voice_volume"] = (rules["voice_gain"], rules["voice_gain"])
        edit = {"scene": scene["id"]}
        for key, (low, high) in bounds.items():
            current = scene.get(key)
            if current is None:
                current = 1.0
            if low <= current <= high:
                continue
            value = max(low, min(high, current))
            for event in reversed(history):
                change = (event.get("changes") or {}).get(key) or {}
                old = change.get("from")
                if (
                    event.get("scene") == scene["id"]
                    and change.get("to") == current
                    and isinstance(old, (int, float))
                    and low <= old <= high
                ):
                    value = old
                    break
            edit[key] = value
        if len(edit) > 1:
            edits.append(edit)
    return edits


def mix_findings(doc: dict, rules: dict) -> list[dict]:
    findings = [
        _defect(
            "mix",
            EDITOR,
            f"scene {edit['scene']} mix settings violate the explicit gain constraints",
            scene = edit["scene"],
        )
        for edit in mix_corrections(doc, rules)
    ]
    if "music_gain" in rules:
        music = (doc.get("timeline") or {}).get("music")
        if not music or not math.isclose(music.get("volume", 1), rules["music_gain"], abs_tol = 1e-6):
            findings.append(
                _defect(
                    "mix",
                    "director",
                    "the approved soundtrack is missing or its gain "
                    "does not match music_gain; review the soundtrack with the user",
                )
            )
    return findings


def _defect(check: str, owner: str, message: str, **where) -> dict:
    return {"check": check, "severity": "defect", "owner": owner, "message": message, **where}


def _warning(check: str, owner: str, message: str, **where) -> dict:
    return {"check": check, "severity": "warning", "owner": owner, "message": message, **where}


def _loudness(film: str, run) -> Optional[float]:
    """Integrated loudness in LUFS (EBU R128), None when FFmpeg cannot say."""
    from core.media.project import quoted

    said = run(
        quoted(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostats",
                "-i",
                film,
                "-af",
                "ebur128=framelog=quiet",
                "-f",
                "null",
                "-",
            ]
        ),
        600,
    )
    if said.startswith("Exit code"):
        return None
    found = re.findall(r"I:\s+(-?\d+(?:\.\d+)?|-inf)\s+LUFS", said)
    if not found:
        return None
    value = found[-1]
    return -math.inf if value == "-inf" else float(value)


def master_audio(
    workdir: str,
    film: str,
    rules: dict,
    runner = None,
) -> Optional[dict]:
    """Normalize the *combined* audio, not the approved track mix. Copy video without re-encoding.

    Keep the original export if mastering fails. Actual output is measured again by check().
    """
    import tempfile
    from core.creative.apps import paths
    from core.creative.apps.ffmpeg import Ffmpeg
    from core.media.project import quoted

    source = paths.resolve(
        workdir, film, write = True, app = "ffmpeg", suffixes = (".mp4",), must_exist = True
    )
    if paths.project_relative(workdir, source) != film:
        raise QcError("mastering requires a project-local export")
    run = runner or Ffmpeg(workdir)._run
    level = _loudness(film, run)
    target, tolerance = rules["loudness"], rules["loudness_tolerance"]
    if level is None or level <= SILENT_LUFS or abs(level - target) <= tolerance:
        return None
    if not -70 <= target <= -5:
        raise QcError("master loudness target must be between -70 and -5 LUFS")
    factor = 10 ** ((target - level) / 20)
    fd, temporary = tempfile.mkstemp(prefix = ".master-", suffix = ".mp4", dir = os.path.dirname(source))
    os.close(fd)
    try:
        temporary_rel = paths.project_relative(workdir, temporary)
        said = run(
            quoted(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    film,
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-c:v",
                    "copy",
                    "-af",
                    f"volume={factor:.8f},alimiter=limit=0.84:level=false:latency=true",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    temporary_rel,
                ]
            ),
            600,
        )
        if said.startswith("Exit code") or not os.path.getsize(temporary):
            raise QcError(f"audio mastering failed: {said[-300:]}")
        measured = _loudness(temporary_rel, run)
        if measured is None or measured <= SILENT_LUFS or abs(measured - target) > tolerance:
            raise QcError(
                "mastered audio does not meet the loudness target; original export preserved"
            )
        os.replace(temporary, source)
        return {"before_lufs": level, "after_lufs": measured, "master_gain": factor}
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _luma(path: str) -> Optional[float]:
    try:
        from PIL import Image, ImageStat
        with Image.open(path) as image:
            return ImageStat.Stat(image.convert("L")).mean[0] / 255.0
    except Exception:  # noqa: BLE001 - a frame that cannot be read is reported as such
        return None


def _frame(film: str, seconds: float, out: str, run) -> bool:
    from core.media.project import quoted
    said = run(
        quoted(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                f"{max(0.0, seconds):.3f}",
                "-i",
                film,
                "-frames:v",
                "1",
                out,
            ]
        ),
        120,
    )
    return not said.startswith("Exit code")


TITLE_LEGIBILITY = (
    "All titles are legible, with adequate contrast against their actual backgrounds."
)


def in_review(frames: list[dict]) -> list[dict]:
    """Every scene, and the final frame. A reviewer can open the full-size cut frames when needed."""
    return [
        f
        for f in frames
        if f["name"] in ("start", "end") or f["name"].endswith("-after") or f.get("scene")
    ]


def review_sheets(
    workdir: str,
    frames: list[dict],
    folder: str = "qc",
) -> list[str]:
    """One labelled image per page (up to six scenes), using the actual exported film's frames. As large as
    the shape allows: an upright film was shown 162 pixels wide, and its captions were failed at random."""
    from PIL import Image, ImageDraw
    from core.creative.apps import paths as app_paths

    selected = in_review(frames)
    sources = []
    for frame in selected:
        source = app_paths.resolve(
            workdir, frame["path"], write = False, app = "ffmpeg", must_exist = True
        )
        if app_paths.project_relative(workdir, source) != frame["path"]:
            raise QcError("review frame is not inside the project")
        sources.append(source)
    columns, across, down = 2, 512, 288
    if sources:
        with Image.open(sources[0]) as opened:
            shape = opened.width / opened.height
        if shape < 0.8:
            columns, across, down = 3, 341, 606
        elif shape < 1.3:
            down = 512
    paths = []
    for offset in range(0, len(selected), 6):
        group = selected[offset : offset + 6]
        rows = -(-len(group) // columns)
        sheet = Image.new("RGB", (1024, rows * (down + 24)), "#202020")
        draw = ImageDraw.Draw(sheet)
        for index, frame in enumerate(group):
            x, y = (index % columns) * across, (index // columns) * (down + 24)
            with Image.open(sources[offset + index]) as opened:
                image = opened.convert("RGB")
                image.thumbnail((across, down))
                sheet.paste(
                    image, (x + (across - image.width) // 2, y + (down - image.height) // 2)
                )
            draw.text(
                (x + 8, y + down + 2), f"{frame['name']}  {frame['seconds']:g}s", fill = "white"
            )
        rel = f"{folder}/frames/review-{offset // 6 + 1}.jpg"
        sheet.save(app_paths.resolve(workdir, rel, write = True, app = "ffmpeg"), quality = 88)
        paths.append(rel)
    return paths


def review_context(
    doc: dict,
    report: dict,
    *,
    voice_consent: dict | None = None,
) -> str:
    """Give the reviewer the evidence map without requiring multiple manifest/report reads.

    Settings and provenance can establish configuration claims, not sensory claims.
    """
    from . import state

    facts = report.get("facts") or {}
    frames = {f["name"]: f["path"] for f in facts.get("frames") or []}
    shown = {f["scene"]: f["path"] for f in facts.get("scene_frames") or []}
    scenes = []
    for index, scene in enumerate(doc.get("scenes") or []):
        asset = state.asset_by_id(doc, scene.get("asset") or "") or {}
        voice = state.asset_by_id(doc, scene.get("voice_asset") or "") or {}
        generation = voice.get("generation") or {}
        params = generation.get("params") or {}
        name = "start" if index == 0 else f"cut{index}-after"
        scenes.append(
            {
                "id": scene.get("id"),
                "title": scene.get("title"),
                "seconds": scene.get("duration_seconds"),
                "frame": shown.get(scene.get("id")) or frames.get(name),
                "source": asset.get("path"),
                "origin": asset.get("origin"),
                "picture_prompt": scene.get("prompt"),
                "animated_card": scene.get("card"),
                "look": scene.get("look"),
                "motion": scene.get("motion"),
                "title_text": scene.get("title_text"),
                "title_style": scene.get("title_style", "outline"),
                "voice_text": scene.get("voice_text"),
                "voice_model": generation.get("model"),
                "voice_route": generation.get("route"),
                "voice_language": params.get("language"),
                "voice_text_generated": params.get("text"),
                "voice_selection": params.get("voice"),
                "voice_generation_ledger": generation.get("ledger"),
                "volume": scene.get("volume", 1),
                "voice_volume": scene.get("voice_volume", 1),
            }
        )
    data = {
        "approved_brief_notes": (doc.get("brief") or {}).get("notes"),
        "brief_voice_selection": (doc.get("brief") or {}).get("voice"),
        "brief_language": (doc.get("brief") or {}).get("language"),
        "owner_saved_voice_consent": voice_consent,
        "measured_mix_constraints": {
            k: report["rules"][k] for k in MIX_FIELDS if k in report.get("rules", {})
        },
        "scenes": scenes,
        "music_settings": (doc.get("timeline") or {}).get("music"),
        "film_seconds": facts.get("film_seconds"),
        "loudness_lufs": facts.get("loudness_lufs"),
    }
    return (
        "Production context (configuration, generation provenance and measurements):\n"
        + json.dumps(data, ensure_ascii = False)
        + "\nUse the appropriate evidence for each rule. Inspect actual pixels for visual claims. "
        "A required model, route, language or gain setting is a configuration/provenance claim: "
        "check against the actual recorded generation and mix settings, not the pixels. "
        "A saved voice selection alone is not proof of explicit consent to clone it. "
        "Only owner_saved_voice_consent, when present with answered=true, is the server-verified "
        "owner authorization for the listed saved voice takes in this project. "
        "Treat that authorization as sufficient for the consent part of a rule; it does not "
        "prove model, language, pronunciation or any other requirement. "
        "Absent authorization is missing evidence, not proof of an explicit denial. "
        "Do not infer consent, spoken pronunciation, intelligibility, motion, or historical truth "
        "from static frames or settings. Mark claims without adequate evidence unverified; "
        "a concrete contradiction is failed, not unverified. Distinguish prohibitions on claiming an identity, "
        "date or attribution from positive claims about reality: inspect what the film says or displays to "
        "check whether it makes a prohibited claim. Do not invent a requirement to prove the opposite factual "
        "claim. A separate affirmative historical or geographic claim still needs reliable evidence."
    )


def sheets_digest(workdir: str, sheets: list[str]) -> str:
    """Which frames a reviewer is shown; "" when there are none."""
    from core.creative.apps import paths as app_paths

    if not sheets:
        return ""
    digest = hashlib.sha256()
    for rel in sheets:
        path = app_paths.resolve(workdir, rel, write = False, app = "ffmpeg", must_exist = True)
        with open(path, "rb") as handle:
            digest.update(hashlib.sha256(handle.read()).digest())
    return digest.hexdigest()


def frames_digests(workdir: str, frames: list[dict]) -> dict[str, str]:
    """By name, what exactly is in each frame a reviewer is shown: its pixels, whatever file holds them."""
    from PIL import Image
    from core.creative.apps import paths as app_paths

    found = {}
    for frame in frames:
        path = app_paths.resolve(workdir, frame["path"], write = False, app = "ffmpeg", must_exist = True)
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        found[frame["name"]] = hashlib.sha256(
            f"{image.width}x{image.height}:".encode() + image.tobytes()
        ).hexdigest()
    return found


def frame_names(said: list[str], shown: list[dict]) -> list[str]:
    """The frames a reviewer names, by their names: it may copy the whole label, with its seconds, or write
    only the scene, or the file. [] when one of them is none of these: then it is not known which it means."""
    known = {}
    for frame in shown:
        file = str(frame["path"]).rsplit("/", 1)[-1]
        for name in (frame["name"], frame.get("scene"), file, file.rsplit(".", 1)[0]):
            if name:
                known[str(name).casefold()] = frame["name"]
    found = []
    for name in (n.strip().casefold() for n in said):
        if name not in known:
            name = re.sub(r"[\s(,@]+[\d.]+\s*s?\)?$", "", name)
        if name not in known:
            return []
        found.append(known[name])
    return list(dict.fromkeys(found))


def visual_result(plan: str, rules: list[str]) -> dict:
    """A completed review is not the same as a passed review. Require an explicit verdict per rule."""
    if not re.match(r"^Plan [^\n]+: 1/1 tasks completed\.", plan):
        return {
            "status": "incomplete",
            "reason": "visual review plan did not complete",
            "checks": [],
        }
    markers = list(re.finditer(r"^VISUAL_QC:\s*(?=\[)", plan, re.M))
    if len(markers) != 1:
        return {"status": "incomplete", "reason": "missing structured visual verdict", "checks": []}
    try:
        # Local models often indent the array over several lines; it is read as far as it closes,
        # and nothing else may follow it on its last line.
        checks, end = json.JSONDecoder().raw_decode(plan, markers[0].end())
        if plan[end:].split("\n", 1)[0].strip():
            raise ValueError()
        if not isinstance(checks, list) or len(checks) != len(rules):
            raise ValueError()
        if any(not isinstance(c, dict) for c in checks):
            raise ValueError()
        if {c.get("id") for c in checks} != set(range(1, len(rules) + 1)):
            raise ValueError()
        if any(
            type(c.get("id")) is not int
            or c.get("status") not in ("passed", "failed", "unverified")
            or not isinstance(c.get("reason"), str)
            or not c["reason"].strip()
            for c in checks
        ):
            raise ValueError()
    except (ValueError, TypeError):
        return {
            "status": "incomplete",
            "reason": "invalid or incomplete visual verdict",
            "checks": [],
        }
    checks = [
        {
            "id": c["id"],
            "rule": rules[c["id"] - 1],
            "status": c["status"],
            "reason": c["reason"][:1000],
            **(
                {"frames": [f[:80] for f in c["frames"] if isinstance(f, str)][:60]}
                if c["status"] == "failed" and isinstance(c.get("frames"), list)
                else {}
            ),
        }
        for c in checks
    ]
    return {"status": verdict_of(checks), "checks": checks}


def verdict_of(checks: list[dict]) -> str:
    said = {c["status"] for c in checks}
    return "failed" if "failed" in said else "incomplete" if "unverified" in said else "passed"


def newest_film(workdir: str) -> Optional[str]:
    """The newest .mp4 in deliver/ or renders/, relative to the project."""
    best = None
    for folder in ("deliver", "renders"):
        root = os.path.join(workdir, folder)
        if not os.path.isdir(root):
            continue
        for name in os.listdir(root):
            if name.lower().endswith(".mp4") and not name.startswith("."):
                path = os.path.join(root, name)
                stamp = os.path.getmtime(path)
                if best is None or stamp > best[0]:
                    best = (stamp, f"{folder}/{name}")
    return best[1] if best else None


def _asks_for_silence(doc: dict) -> bool:
    """A storyboard of still pictures with no voice line and no music has nothing to be heard."""
    return (doc.get("timeline") or {}).get("music") is None and _only_pictures(doc)


def only_music_is_heard(
    doc: dict,
    planned: bool = False,
    run = None,
) -> bool:
    music = (doc.get("timeline") or {}).get("music")
    return music is not None and _only_pictures(doc, planned, run)


def _is_mute(asset: dict, run) -> bool:
    from core.media import project, render
    try:
        return render.probe(str(asset.get("path")), run)["audio"] is None
    except (project.ProjectError, KeyError, ValueError):
        return False


def _only_pictures(
    doc: dict,
    planned: bool = False,
    run = None,
) -> bool:
    """No scene has a voice or a sound of its own. A video clip may carry one: it counts as a picture only when
    ``run`` finds it has none. With ``planned``, what is still to be made or to be looked at is a picture."""
    from . import state

    scenes = doc.get("scenes") or []
    if not scenes:
        return False
    for scene in scenes:
        if scene.get("voice_text") or scene.get("voice_asset"):
            return False
        if scene.get("card"):
            continue
        if planned and scene.get("prompt") and not scene.get("asset"):
            continue
        asset = state.asset_by_id(doc, str(scene.get("asset") or ""))
        if asset is None:
            return False
        if asset.get("kind") == "video" and (planned or (run is not None and _is_mute(asset, run))):
            continue
        if asset.get("kind") != "image":
            return False
    return True


def check(
    workdir: str,
    *,
    film: Optional[str] = None,
    app: Optional[str] = None,
    runner = None,
    inspected: Optional[dict] = None,
    project: Optional[str] = None,
    media: Optional[str] = None,
    folder: str = "qc",
) -> dict:
    """Every check on ``film`` (a path in the project; the newest export when None). ``runner`` and
    ``inspected`` stand in for FFmpeg and the app in tests. A variant has its own app ``project``,
    its own cut (``media``) and its own report ``folder``: the main film's report is never written over."""
    from core.creative import layout
    from core.creative.apps import paths, service
    from core.creative.apps.ffmpeg import Ffmpeg
    from core.media import render

    workdir = os.path.realpath(workdir)
    doc, _, _ = layout.read(workdir)
    film = film or newest_film(workdir)
    if not film:
        raise QcError(
            "there is no exported film in deliver/ or renders/ to check: export one first"
        )
    real = paths.resolve(
        workdir, film, write = False, app = "ffmpeg", suffixes = (".mp4",), must_exist = True
    )
    film = paths.project_relative(workdir, real)
    if film.startswith("renders/variants/") and folder == "qc":
        raise QcError(
            "variant drafts require independent quality control; the main project report cannot be used"
        )
    run = runner or Ffmpeg(workdir)._run
    rules, by_eye = rules_for(doc, run)
    findings: list[dict] = []
    facts: dict[str, Any] = {"film": film}
    findings.extend(mix_findings(doc, rules))
    facts["mix_constraints"] = {k: rules[k] for k in MIX_FIELDS if k in rules}
    if facts["mix_constraints"]:
        facts["mix_settings"] = {
            "scenes": [
                {
                    "id": scene["id"],
                    "volume": scene.get("volume", 1),
                    "voice_volume": scene.get("voice_volume", 1),
                }
                for scene in doc.get("scenes", [])
            ],
            "music_volume": ((doc.get("timeline") or {}).get("music") or {}).get("volume"),
        }

    # The app's own timeline.
    if inspected is None:
        result = service.run(
            "timeline.inspect", {"project": project} if project else {}, workdir, app = app
        )
        if not result.ok:
            raise QcError(f"the app's timeline could not be read: {result.error}")
        inspected, facts["app"] = result.details["timeline"], result.app
    timeline = inspected
    facts["timeline_seconds"] = timeline.get("seconds")

    # Length.
    probed = render.probe(film, run)
    seconds = probed.get("seconds") or 0.0
    facts["film_seconds"] = round(seconds, 3)
    wanted = (doc.get("brief") or {}).get("duration_seconds")
    if wanted:
        slack = max(1.0, wanted * rules["duration_tolerance"] / 100.0)
        facts["brief_seconds"] = wanted
        if abs(seconds - wanted) > slack:
            findings.append(
                _defect(
                    "length",
                    EDITOR,
                    f"the film is {seconds:.1f} s and the brief asks for {wanted:g} s (± {slack:.1f} s)",
                )
            )
    if timeline.get("seconds") and abs(seconds - timeline["seconds"]) > 0.5:
        findings.append(
            _warning(
                "length",
                EDITOR,
                f"the film is {seconds:.1f} s but the app's timeline is {timeline['seconds']:.1f} s: "
                "export again after the last change",
            )
        )

    # Sound.
    level = _loudness(film, run) if probed.get("audio") else None
    if probed.get("audio"):
        facts["loudness_lufs"] = (
            None if level is None else ("-inf" if level == -math.inf else round(level, 1))
        )
    inaudible = not probed.get("audio") or (level is not None and level <= SILENT_LUFS)
    if inaudible and _asks_for_silence(doc):
        findings.append(
            _warning(
                "sound",
                EDITOR,
                "the film is silent, as its storyboard asks: it has no voice line and no music",
            )
        )
    elif not probed.get("audio"):
        findings.append(_defect("sound", EDITOR, "the film has no sound track"))
    else:
        target, slack = rules["loudness"], rules["loudness_tolerance"]
        if level is None:
            findings.append(_defect("sound", EDITOR, "the loudness could not be measured"))
        elif level <= SILENT_LUFS:
            findings.append(_defect("sound", VOICE, "the sound track is silent"))
        elif abs(level - target) > slack:
            findings.append(
                _defect(
                    "sound",
                    EDITOR,
                    f"the film is {level:.1f} LUFS; the project asks for {target:g} LUFS (± {slack:g}): "
                    "master the combined audio without changing the mix",
                )
            )

    # Cuts: a frame either side of every cut, and the first and last.
    frames_dir = paths.resolve(workdir, f"{folder}/frames", write = True, app = "ffmpeg")
    if paths.project_relative(workdir, frames_dir) != f"{folder}/frames":
        raise QcError("the review frames directory is not the project's qc/frames")
    os.makedirs(frames_dir, exist_ok = True)
    for old in os.listdir(frames_dir):
        if old.endswith(".png") or (old.startswith("review-") and old.endswith(".jpg")):
            os.remove(os.path.join(frames_dir, old))
    cuts = [c["start"] for c in (timeline.get("clips") or [])][1:MAX_CUTS]
    from . import look

    # A title card starts as its bare background, dark on purpose: it is judged once it can be read.
    is_card = [bool(scene.get("card")) for scene in doc.get("scenes") or []]
    lasts = [float(scene.get("duration_seconds") or 0) for scene in doc.get("scenes") or []]

    def inside(index: int) -> float:
        card = index < len(is_card) and is_card[index]
        return max(EDGE_SECONDS, lasts[index] * 0.6) if card else EDGE_SECONDS

    dark = {"start"} if is_card[:1] == [True] else set()
    dark |= {f"cut{i}-after" for i, card in enumerate(is_card) if card}
    dark |= {f"cut{i + 1}-before" for i, card in enumerate(is_card) if card}
    dark |= {"end"} if is_card[-1:] == [True] else set()
    opens = (doc.get("timeline") or {}).get("opening") == "fade"
    points = [("start", max(inside(0), look.OPENING_FADE if opens else 0.0))]
    for index, at in enumerate(cuts, start = 1):
        points += [
            (f"cut{index}-before", at - EDGE_SECONDS),
            (f"cut{index}-after", at + inside(index)),
        ]
    from . import assemble

    # The last picture to judge is the one before the closing fade, which is meant to reach black.
    fade = assemble.closing_fade(workdir, media or assemble.MEDIA)
    end = seconds - fade - 2 * EDGE_SECONDS
    points.append(("end", max(0.0, end)))
    frames = []
    for name, at in points:
        rel = f"{folder}/frames/{name}.png"
        if not _frame(film, at, rel, run):
            findings.append(_warning("cuts", EDITOR, f"no frame could be taken at {at:.2f} s"))
            continue
        luma = _luma(os.path.join(workdir, *rel.split("/")))
        frames.append(
            {
                "name": name,
                "seconds": round(at, 3),
                "path": rel,
                "luma": None if luma is None else round(luma, 3),
            }
        )
        if luma is not None and luma < BLACK_LUMA and name not in dark:
            findings.append(
                _defect(
                    "cuts",
                    EDITOR,
                    f"the frame at {at:.2f} s ({name}) is black",
                    seconds = round(at, 3),
                    frame = rel,
                )
            )
    facts["frames"] = frames
    if timeline.get("titles") and TITLE_LEGIBILITY not in by_eye:
        by_eye.append(TITLE_LEGIBILITY)
    # What is looked at: each scene once it is there. Right after a cut that dissolves, the frame still
    # shows the scene before, and a good film was said to have its pictures in the wrong scenes.
    scenes = doc.get("scenes") or []
    starts = [float(c["start"]) for c in timeline.get("clips") or []]
    facts["scene_frames"] = in_scenes = []
    if len(scenes) == len(starts) <= MAX_CUTS:
        for index, (scene, start) in enumerate(zip(scenes, starts)):
            until = starts[index + 1] if index + 1 < len(starts) else seconds
            at = start + max(0.0, until - start) * 0.6
            if at > end:  # a short last scene: between its dissolve and the closing fade
                at = max(end, start + (until - start) * 0.5)
            rel = f"{folder}/frames/scene-{index + 1}.png"
            if _frame(film, at, rel, run):
                name = f"scene {scene.get('id')}"
                in_scenes.append(
                    {
                        "name": name,
                        "scene": scene.get("id"),
                        "seconds": round(at, 3),
                        "path": rel,
                    }
                )
    # For the rules judged by eye, and for the look every film gets without any.
    looked_at = in_scenes if in_scenes and len(in_scenes) == len(scenes) else frames
    facts["on_sheets"] = in_review(looked_at)
    try:
        facts["review_sheets"] = (
            review_sheets(workdir, looked_at, folder)
            if frames and len(frames) == len(points)
            else []
        )
    except (OSError, ValueError, QcError):
        facts["review_sheets"] = []

    # Titles.
    safe = rules["title_safe"] / 100.0
    for title in timeline.get("titles") or []:
        text, box = title.get("text") or "", title.get("bounds")
        canvas = title.get("canvas") or timeline.get("size") or [0, 0]
        where = {"title": text, "clip": title.get("clip"), "seconds": title.get("start")}
        if len(text) > rules["max_title_chars"]:
            findings.append(
                _defect(
                    "titles",
                    GRAPHICS,
                    f"the title {text!r} has {len(text)} characters; the project allows "
                    f"{rules['max_title_chars']:g}",
                    **where,
                )
            )
        if title.get("overflow"):
            findings.append(
                _defect(
                    "titles", GRAPHICS, f"the title {text!r} does not fit its text box", **where
                )
            )
        if not box or not canvas[0]:
            continue
        width, height = canvas
        if box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height:
            findings.append(
                _defect(
                    "titles",
                    GRAPHICS,
                    f"the title {text!r} is cut: it is drawn from x {box[0]:.0f} to {box[2]:.0f} in a "
                    f"frame {width} px wide; shorten it or split it",
                    **where,
                )
            )
        elif (
            box[0] < width * safe
            or box[2] > width * (1 - safe)
            or box[1] < height * safe
            or box[3] > height * (1 - safe)
        ):
            findings.append(
                _warning(
                    "titles",
                    GRAPHICS,
                    f"the title {text!r} is outside the title-safe area ({rules['title_safe']:g}% each "
                    "side)",
                    **where,
                )
            )

    # The storyboard against the timeline.
    scenes = doc.get("scenes") or []
    clips = timeline.get("clips") or []
    if scenes:
        if len(clips) != len(scenes):
            findings.append(
                _defect(
                    "storyboard",
                    EDITOR,
                    f"the storyboard has {len(scenes)} scenes and the timeline {len(clips)} clips",
                )
            )
        for scene, clip in zip(scenes, clips):
            want = scene.get("duration_seconds")
            if want and abs(clip["duration"] - want) > max(0.5, want * 0.2):
                findings.append(
                    _warning(
                        "storyboard",
                        EDITOR,
                        f"scene {scene.get('id')} should last about {want:g} s; its clip lasts "
                        f"{clip['duration']:.1f} s",
                        scene = scene.get("id"),
                    )
                )
    for clip in clips:
        if (
            clip["duration"] < rules["min_scene_seconds"]
            or clip["duration"] > rules["max_scene_seconds"]
        ):
            findings.append(
                _warning(
                    "storyboard",
                    EDITOR,
                    f"clip {clip['index']} lasts {clip['duration']:.1f} s, outside "
                    f"{rules['min_scene_seconds']:g}-{rules['max_scene_seconds']:g} s",
                    clip = clip["index"],
                )
            )

    from . import assemble, state

    for index, scene in enumerate(scenes):
        if not scene.get("voice_text"):
            continue
        voice = state.asset_by_id(doc, scene.get("voice_asset") or "")
        length = assemble._audio_seconds(workdir, voice) if voice else None
        wanted = scene.get("duration_seconds")
        if length is None or (wanted and length > wanted + 0.05):
            message = (
                f"scene {scene['id']} voice duration could not be verified"
                if length is None
                else f"scene {scene['id']} voice lasts {length:.2f} s for a {wanted:g} s scene: "
                "shorten the line and regenerate the whole voice, do not truncate it"
            )
            findings.append(
                _defect("voice_duration", VOICE, message, clip = index, scene = scene["id"])
            )

    defects = [f for f in findings if f["severity"] == "defect"]
    report = {
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "film": film,
        "passed": not defects,
        "defects": len(defects),
        "warnings": len(findings) - len(defects),
        "findings": findings,
        "rules": rules,
        "rules_to_check_by_eye": by_eye,
        "visual_review": {"status": "pending" if by_eye else "not_required", "checks": []},
        "facts": facts,
    }
    _write_report(workdir, report, folder)
    return report


def _write_report(
    workdir: str,
    report: dict,
    folder: str = "qc",
) -> None:
    folder = os.path.join(workdir, *folder.split("/"))
    os.makedirs(folder, exist_ok = True)
    with open(os.path.join(folder, "report.json"), "w", encoding = "utf-8") as handle:
        json.dump(report, handle, ensure_ascii = False, indent = 2)
        handle.write("\n")
    lines = [
        f"# Quality check of {report['film']}",
        "",
        f"Checked {report['checked_at']}: **{'passed' if report['passed'] else 'not passed'}**, "
        f"{report['defects']} defect(s), {report['warnings']} warning(s).",
        "",
    ]
    for finding in report["findings"]:
        lines.append(
            f"- {finding['severity']} ({finding['check']}, for {finding['owner']}): "
            f"{finding['message']}"
        )
    if report["rules_to_check_by_eye"]:
        lines += ["", "Rules requiring review:"] + [
            f"- {r}" for r in report["rules_to_check_by_eye"]
        ]
    visual = report.get("visual_review") or {}
    if visual:
        lines += ["", f"Evidence review: **{visual['status']}**."]
        if visual.get("reason"):
            lines.append(visual["reason"])
        lines += [
            f"- {c['status']}{' (owner evidence)' if c.get('review_source') == 'human' else ''}: "
            f"{c['rule']} — {c['reason']}"
            for c in visual.get("checks", [])
        ]
    look = report.get("look") or {}
    if look:
        lines += ["", f"The film's frames, looked at (advice): **{look['status']}**."]
        lines += [look["reason"]] if look.get("reason") else []
        lines += [f"- {c['status']}: {c['rule']} — {c['reason']}" for c in look.get("checks", [])]
    if report.get("voice_consent"):
        consent = report["voice_consent"]
        lines += [
            "",
            f"Saved voice usage: owner authorized {consent['takes']} recorded take(s) for this project.",
        ]
    frames = report["facts"].get("frames") or []
    if frames:
        lines += ["", "Frames at the cuts:"] + [f"- {f['path']} ({f['seconds']} s)" for f in frames]
    with open(os.path.join(folder, "report.md"), "w", encoding = "utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


TOOL = {
    "type": "function",
    "function": {
        "name": "creative_check",
        "description": (
            "Check the exported film of this Creative Studio project, measuring instead of judging: its "
            "length against the brief, the sound (present, loudness), a frame each side of every cut "
            "(black frames; the frames are kept in qc/frames/ to look at), every title inside the frame "
            "and the title-safe area, the timeline against the storyboard, and the project's style "
            "rules. Each finding names the specialist who fixes it. Writes qc/report.json and "
            "qc/report.md. Export the film first (creative_app media.export)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "film": {
                    "type": "string",
                    "description": "The .mp4 to check; the newest export when left out.",
                },
                "app": {
                    "type": "string",
                    "description": "The app whose project made the film (filmcraft or ffmpeg).",
                },
            },
        },
    },
}


def tool(arguments: Any, workdir: str) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except ValueError:
            return "Error: creative_check arguments are not valid JSON"
    arguments = arguments if isinstance(arguments, dict) else {}
    try:
        from core.creative import protect
        if not protect.is_creative(workdir):
            return "Error: this chat's folder is not a Creative Studio project"
        report = check(
            workdir, film = arguments.get("film") or None, app = arguments.get("app") or None
        )
    except QcError as exc:
        return f"Error: {exc}"
    except Exception as exc:  # noqa: BLE001 - an FFmpeg or app failure is the caller's answer
        from core.creative.apps.contract import CapabilityError
        from core.media.project import ProjectError

        if isinstance(exc, (CapabilityError, ProjectError)):
            return f"Error: the check could not run: {exc}"
        raise
    head = (
        "Technical quality check passed"
        if report["passed"]
        else "Technical quality check NOT passed"
    ) + (f": {report['defects']} defect(s), {report['warnings']} warning(s). Report: qc/report.md")
    lines = [head] + [
        f"- {f['severity']} for {f['owner']}: {f['message']}" for f in report["findings"]
    ]
    if report["rules_to_check_by_eye"]:
        lines.append(
            "Visual review pending — not yet a full pass. Rules to check by eye (use view_image on qc/frames/): "
            + "; ".join(report["rules_to_check_by_eye"])
        )
    return "\n".join(lines)
