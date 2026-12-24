# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: renders a media project and looks at what came out. FFmpeg runs like any command of the
chat: in its sandbox, on its files, with their history (core/inference/tools.py)."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from typing import Callable, Optional

from .project import IMAGE, Project, ProjectError, command, lengths, quoted, sources

KEPT = ".ganjalf/media"
MAX_VERSIONS = 30
RENDER_SECONDS = 3600
CHECK_SECONDS = 1200
_BAD = ("Exit code", "Blocked", "Execution", "Error", "Not run")

Run = Callable[[str, int], str]


def _json(text: str) -> Optional[dict]:
    start, end = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[start : end + 1]) if start >= 0 else None
    except ValueError:
        return None


def probe(path: str, run: Run) -> dict:
    """What a media file is: seconds, video {codec, width, height, fps}, audio {codec, rate, channels}."""
    entries = (
        "format=duration,size,format_name:stream=codec_type,codec_name,width,height,avg_frame_rate,"
        "sample_rate,channels,duration:stream_disposition=attached_pic"
    )
    said = run(
        quoted(["ffprobe", "-v", "error", "-show_entries", entries, "-of", "json", path]), 60
    )
    data = _json(said)
    if said.startswith(_BAD) or not data or not data.get("streams"):
        raise ProjectError(f"{path} cannot be read as a media file: {said.strip()[-300:]}")
    kind = str(data["format"].get("format_name") or "")
    if re.search(r"\b(hls|concat|dash|lavfi)\b", kind):
        raise ProjectError(f"{path} is a list of other files ({kind}), not a media file")
    found: dict = {"file": path, "format": kind, "seconds": None, "video": None, "audio": None}
    for stream in data["streams"]:
        if stream.get("codec_type") == "video" and not (stream.get("disposition") or {}).get(
            "attached_pic"
        ):
            above, _, below = str(stream.get("avg_frame_rate") or "0/1").partition("/")
            rate = float(above) / float(below or 1) if float(below or 1) else 0.0
            found["video"] = found["video"] or {
                "codec": stream.get("codec_name"),
                "width": stream.get("width"),
                "height": stream.get("height"),
                "fps": round(rate, 3) or None,
            }
        elif stream.get("codec_type") == "audio":
            found["audio"] = found["audio"] or {
                "codec": stream.get("codec_name"),
                "rate": int(stream.get("sample_rate") or 0) or None,
                "channels": stream.get("channels"),
            }
    length = data["format"].get("duration") or next(
        (s["duration"] for s in data["streams"] if s.get("duration")), None
    )
    if length not in (None, "N/A") and os.path.splitext(path)[1].lower() not in IMAGE:
        found["seconds"] = round(float(length), 3)
    return found


def check(
    path: str,
    run: Run,
    project: Optional[Project] = None,
    facts: Optional[dict] = None,
) -> dict:
    """Whether a media file is whole. With its ``project``, also whether it is what that asks for. A file
    is decoded to its end: one that was cut off still has a good beginning."""
    found = probe(path, run)
    problems: list[str] = []
    notes: list[str] = []
    args = ["ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-v", "info", "-i", path]
    if found["video"]:
        args += ["-map", "0:v:0", "-vf", "blackdetect=d=1:pix_th=0.06"]
    if found["audio"]:
        args += ["-map", "0:a:0", "-af", "volumedetect"]
    said = run(quoted([*args, "-f", "null", "-"]), CHECK_SECONDS)
    broken = re.findall(
        r"^.*(?:Error while decoding|Invalid data found|moov atom not found|corrupt|truncat).*$",
        said,
        re.M,
    )
    if said.startswith(_BAD) or broken:
        problems.append(
            f"it does not decode to its end: {(broken or [said.strip()[-300:]])[0].strip()[:300]}"
        )
    black = sum(float(value) for value in re.findall(r"black_duration:([\d.]+)", said))
    level = re.search(r"max_volume:\s*(-?[\d.]+|-inf) dB", said)
    loudest = float(level.group(1)) if level else None
    if black and found["seconds"]:
        share = black / found["seconds"]
        (problems if share > 0.95 else notes).append(f"{black:.1f} s of the picture are black")
    if loudest is not None and loudest < -80:
        notes.append("it is silent")
    if project is not None and facts is not None:
        wanted = sum(lengths(project, facts))
        have = found["seconds"] or 0.0
        if abs(have - wanted) > max(0.25, wanted * 0.01):
            problems.append(f"it is {have:.2f} s long, the project makes {wanted:.2f} s")
        video = found["video"]
        if project.sound_only and video:
            problems.append("it has a picture, and should be sound only")
        if not project.sound_only:
            if not video:
                problems.append("it has no picture")
            elif (video["width"], video["height"]) != (project.width, project.height):
                problems.append(
                    f"it is {video['width']}x{video['height']}, the project says {project.width}x{project.height}"
                )
        heard = [
            c for c in (*project.clips, *project.audio) if facts[c.file]["audio"] and c.volume > 0
        ]
        if heard and not found["audio"]:
            problems.append("it has no sound, though its clips have")
        elif heard and loudest is not None and loudest < -80:
            problems.append("it is silent, though its clips have sound")
    return {
        "file": path,
        "facts": found,
        "problems": problems,
        "notes": notes,
        "passed": not problems,
    }


def _versions_file(workdir: str, name: str) -> str:
    stem = re.sub(r"[^\w.-]+", "-", name.removesuffix(".json")).strip("-.") or "media"
    return os.path.join(workdir, *KEPT.split("/"), f"{stem}.versions.json")


def versions(workdir: str, name: str) -> list[dict]:
    """Every export of a project, oldest first: what it was made from and what the check said."""
    try:
        with open(_versions_file(workdir, name), encoding = "utf-8") as handle:
            found = json.load(handle)
        return found if isinstance(found, list) else []
    except (OSError, ValueError):
        return []


def _keep(workdir: str, name: str, entry: dict) -> int:
    path = _versions_file(workdir, name)
    found = versions(workdir, name)
    entry = {"version": (found[-1]["version"] + 1) if found else 1, "at": int(time.time()), **entry}
    os.makedirs(os.path.dirname(path), exist_ok = True)
    with open(path + ".new", "w", encoding = "utf-8") as handle:
        json.dump([*found, entry][-MAX_VERSIONS:], handle, ensure_ascii = False, indent = 1)
    os.replace(path + ".new", path)
    return entry["version"]


def render(project: Project, raw: dict, name: str, workdir: str, run: Run) -> dict:
    """Make the film, check it, and only then put it in the place of the last one. Returns the check with
    the version's number; ProjectError when it cannot be made."""
    root = os.path.realpath(workdir)
    for path in (*sources(project), os.path.dirname(project.output) or "."):
        real = os.path.realpath(os.path.join(root, path))
        if real != root and not real.startswith(root + os.sep):
            raise ProjectError(f"{path} leads out of the project folder")
    missing = [path for path in sources(project) if not os.path.isfile(os.path.join(root, path))]
    if missing:
        raise ProjectError(f"these files are not in the project: {', '.join(missing)}")
    facts = {path: probe(path, run) for path in sources(project)}
    lengths(project, facts)
    work = os.path.join(root, *KEPT.split("/"))
    os.makedirs(work, exist_ok = True)
    os.makedirs(os.path.dirname(os.path.join(root, project.output)) or root, exist_ok = True)
    texts: dict[int, list[str]] = {}
    stem, suffix = os.path.splitext(project.output)
    # Separate temporary files for concurrent exports within the same project.
    render_id = uuid.uuid4().hex
    partial = f"{stem}.part-{render_id}{suffix}"
    try:
        for index, clip in enumerate(project.clips):
            if clip.text and not project.sound_only:
                texts[index] = []
                for number, line in enumerate(clip.text.split("\n")):
                    path = f"{KEPT}/title-{render_id}-{index}-{number}.txt"
                    texts[index].append(path)
                    with open(os.path.join(root, path), "w", encoding = "utf-8") as handle:
                        handle.write(line)
        said = run(quoted(command(project, facts, texts, partial)), RENDER_SECONDS)
        if said.startswith(_BAD) or not os.path.isfile(os.path.join(root, partial)):
            raise ProjectError(f"FFmpeg could not make it: {said.strip()[-700:]}")
        result = check(partial, run, project, facts)
        if result["passed"]:
            os.replace(os.path.join(root, partial), os.path.join(root, project.output))
            result["file"] = result["facts"]["file"] = project.output
    finally:
        for path in (*(p for lines in texts.values() for p in lines), partial):
            try:
                os.remove(os.path.join(root, path))
            except FileNotFoundError:
                pass
    result["version"] = _keep(
        workdir,
        name,
        {
            "project": raw,
            "output": project.output if result["passed"] else None,
            "passed": result["passed"],
            "problems": result["problems"],
            "facts": result["facts"],
        },
    )
    return result
