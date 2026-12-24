# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: ``edit_media`` and ``check_media`` for chats and agents."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

from . import render as media
from .project import AUDIO, IMAGE, OUTPUTS, VIDEO, ProjectError, parse, path_in

EDIT_MEDIA = "edit_media"
CHECK_MEDIA = "check_media"
DEFAULT_PROJECT = "media.json"
_CLIP = {
    "type": "object",
    "properties": {
        "file": {"type": "string"},
        "start": {
            "type": "number",
            "description": "Second in the file where it begins (default 0).",
        },
        "end": {
            "type": "number",
            "description": "Second in the file where it ends (default: its end).",
        },
        "volume": {"type": "number", "description": "1 is as it is, 0 is silent."},
    },
    "required": ["file"],
}

EDIT_MEDIA_TOOL = {
    "type": "function",
    "function": {
        "name": EDIT_MEDIA,
        "description": (
            "Cut a film or a sound from files in the project with FFmpeg: clips one after the other "
            "(videos, pictures), sound under them, titles, fades. The result is decoded to its end and "
            "compared with the project before it counts as done. The project stays in a JSON file that "
            "can be changed and rendered again; every export is kept as a version."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "enum": ["render", "versions", "restore"],
                    "description": (
                        "render: save the project and make it. versions: the exports so far. restore: take "
                        "the project back to a version."
                    ),
                },
                "path": {
                    "type": "string",
                    "description": f"The project's file (default {DEFAULT_PROJECT}).",
                },
                "version": {"type": "integer", "description": "For restore."},
                "project": {
                    "type": "object",
                    "description": "The whole project; leave out to render the file as it is.",
                    "properties": {
                        "output": {
                            "type": "string",
                            "description": f"The file to make ({', '.join(OUTPUTS)}).",
                        },
                        "clips": {
                            "type": "array",
                            "items": {
                                **_CLIP,
                                "properties": {
                                    **_CLIP["properties"],
                                    "seconds": {
                                        "type": "number",
                                        "description": "How long a picture shows.",
                                    },
                                    "text": {
                                        "type": "string",
                                        "description": "A title over the clip.",
                                    },
                                },
                            },
                        },
                        "audio": {
                            "type": "array",
                            "description": "Music or speech under the clips.",
                            "items": {
                                **_CLIP,
                                "properties": {
                                    **_CLIP["properties"],
                                    "at": {
                                        "type": "number",
                                        "description": "Second of the film where it starts.",
                                    },
                                },
                            },
                        },
                        "size": {
                            "type": "string",
                            "description": "e.g. 1920x1080 (default 1280x720).",
                        },
                        "fps": {"type": "number"},
                        "fade": {"type": "number", "description": "Seconds of fade in and out."},
                    },
                    "required": ["output", "clips"],
                },
            },
            "required": ["action"],
        },
    },
}

CHECK_MEDIA_TOOL = {
    "type": "function",
    "function": {
        "name": CHECK_MEDIA,
        "description": (
            "Look at a video or audio file in the project: its length, size and codecs, whether it decodes "
            "to its end, and whether it is black or silent."
        ),
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}
TOOLS = (EDIT_MEDIA_TOOL, CHECK_MEDIA_TOOL)
CHECKED = "Checked: it decodes to its end and is what it should be."

_ABOUT = re.compile(
    r"\b(v[ií]d[eé]os?|videoclips?|films?|filmin[oi]|clips?|reels?|footage|trailer|montage|montaggio|filmat[oi]|soundtrack|colonna sonora|"
    r"ffmpeg|podcast|media\.json|slideshow|voiceover)\b|\.(mp4|mov|mkv|webm|wav|mp3|flac)\b",
    re.I,
)


def available() -> bool:
    from core.inference.llama_video_input import video_tools
    return video_tools() is not None


def pertinent(text: str, workdir: str) -> bool:
    """Whether the work is about media: what is asked says so, or the project has a media project."""
    return bool(_ABOUT.search(text[-4000:])) or os.path.isfile(
        os.path.join(workdir, DEFAULT_PROJECT)
    )


def describe(result: dict) -> str:
    facts = result["facts"]
    parts = [f"{facts['seconds']:.2f} s" if facts["seconds"] is not None else "a still picture"]
    if video := facts["video"]:
        parts.append(
            f"{video['width']}x{video['height']} {video['codec']}"
            + (f" at {video['fps']:g} fps" if video["fps"] else "")
        )
    if sound := facts["audio"]:
        parts.append(f"{sound['codec']} {sound['rate']} Hz, {sound['channels']} channels")
    else:
        parts.append("no sound")
    return f"{result['file']}: {', '.join(parts)}."


def _report(result: dict) -> str:
    lines = [describe(result)]
    lines.append(CHECKED if result["passed"] else "NOT right:")
    lines += [f"- {text}" for text in result["problems"]]
    lines += [f"Note: {text}." for text in result["notes"]]
    return "\n".join(lines)


def _load(path: str) -> Any:
    try:
        with open(path, encoding = "utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        raise ProjectError(
            f"there is no project in {os.path.basename(path)}; give it in 'project'"
        ) from None
    except (OSError, ValueError) as exc:
        raise ProjectError(f"{os.path.basename(path)} cannot be read: {exc}") from None


def _save(path: str, raw: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok = True)
    with open(path, "w", encoding = "utf-8") as handle:
        json.dump(raw, handle, ensure_ascii = False, indent = 2)
        handle.write("\n")


def _not_an_original(path: str) -> None:
    """A Creative Studio project's originals are never written, not even by an export (core/creative)."""
    from core.creative import protect
    if protect.protected_root_of(path) is not None:
        raise ProjectError(
            f"{os.path.basename(path)} would be written in {protect.SOURCE}, where the user's originals "
            "are; no tool may change them. Write it under renders/ or assets/generated/ instead"
        )


def _inside(workdir: str, path: str) -> str:
    root = os.path.realpath(workdir)
    full = os.path.realpath(os.path.join(root, path))
    if not full.startswith(root + os.sep):
        raise ProjectError(f"{path} leads out of the project folder")
    return full


def run(
    name: str, arguments: Any, *, session_id: Optional[str], workdir: str, **options: Any
) -> str:
    """The tool call. ``options`` are the ones the chat's terminal runs with."""
    from core.inference.tools import execute_tool

    arguments = arguments if isinstance(arguments, dict) else {}

    def terminal(command: str, seconds: int) -> str:
        return str(
            execute_tool(
                "terminal", {"command": command}, session_id = session_id, timeout = seconds, **options
            )
        )

    if not available():
        return f"Error: {name} needs FFmpeg and ffprobe, which are not installed on the server."
    try:
        if name == CHECK_MEDIA:
            path = path_in(arguments.get("path"), "path", VIDEO | AUDIO | IMAGE)
            if not os.path.isfile(_inside(workdir, path)):
                raise ProjectError(f"{path} is not in the project")
            return _report(media.check(path, terminal))
        action = str(arguments.get("action") or "render")
        path = path_in(arguments.get("path") or DEFAULT_PROJECT, "path", {".json"})
        full = _inside(workdir, path)
        if action == "versions":
            return _list(media.versions(workdir, path))
        _not_an_original(full)
        if action == "restore":
            number = arguments.get("version")
            found = next((v for v in media.versions(workdir, path) if v["version"] == number), None)
            if found is None:
                raise ProjectError(f"there is no version {number!r}; versions lists them")
            _save(full, found["project"])
            return f"{path} is version {number} again. Render it to make the file."
        if action != "render":
            raise ProjectError("action must be render, versions or restore")
        raw = arguments.get("project")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                raise ProjectError("'project' is not valid JSON") from None
        given = raw is not None
        raw = raw if given else _load(full)
        project = parse(raw)
        _not_an_original(os.path.join(workdir, *project.output.split("/")))
        if given:
            _save(full, raw)
        result = media.render(project, raw, path, workdir, terminal)
        head = f"Version {result['version']} of {path}. "
        if not result["passed"]:
            return f"Error: not exported. {head}{_report(result)}"
        return head + _report(result)
    except ProjectError as exc:
        return f"Error: {exc}."


def _list(found: list[dict]) -> str:
    if not found:
        return "No version has been exported yet."
    return "\n".join(
        f"{v['version']}. {v['output'] or 'not exported: ' + '; '.join(v['problems'])} "
        f"({len(v['project'].get('clips') or [])} clips)"
        for v in found
    )
