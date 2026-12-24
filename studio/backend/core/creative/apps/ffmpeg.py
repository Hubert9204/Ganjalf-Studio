# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the FFmpeg adapter. Its "app project" is a media.json (core/media/project.py), and it serves
the same capabilities as FilmCraft, so either can take the other's place.

FFmpeg and ffprobe run in the OS sandbox through launch.py, with the project as the only writable folder.
The film is made by core/media/render.py, the same code edit_media uses, with its checks and versions.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from typing import Optional

from .. import otio
from . import launch, locks, paths
from .contract import CapabilityError, Result

DEFAULT_PROJECT = "apps/ffmpeg/main.json"


def _sha(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return None


def _font_file() -> Optional[str]:
    """The file fontconfig gives FFmpeg's drawtext for its default font."""
    import shutil
    import subprocess

    if shutil.which("fc-match") is None:
        return None
    try:
        found = subprocess.run(
            ["fc-match", "-f", "%{file}", "Sans"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 10,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    return found if found and os.path.isfile(found) else None


def _title_bounds(text: str, width: int, height: int) -> list[float]:
    """Where drawtext puts a title: centred, ending at title_foot, a 14th of title_measure. Without a
    font to measure, 0.6 em a character, which errs wide."""
    from core.media.project import TITLE_LINE, title_foot, title_measure

    size = title_measure(width, height) / 14.0
    lines = text.split("\n")
    if len(lines) > 1:
        boxes = [_title_bounds(line, width, height) for line in lines]
        top = boxes[0][1] - (len(lines) - 1) * size * TITLE_LINE
        return [min(b[0] for b in boxes), round(top, 1), max(b[2] for b in boxes), boxes[-1][3]]
    measured = None
    font = _font_file()
    if font:
        try:
            from PIL import ImageFont
            box = ImageFont.truetype(font, int(round(size))).getbbox(text)
            measured = (box[2] - box[0], box[3] - box[1])
        except Exception:  # noqa: BLE001 - the estimate below
            measured = None
    text_w, text_h = measured or (0.6 * size * len(text), size)
    text_w += 6  # the border, both sides
    x = (width - text_w) / 2.0
    y = height * title_foot(width, height) - text_h
    return [round(x, 1), round(y, 1), round(x + text_w, 1), round(y + text_h, 1)]


class Ffmpeg:
    name = "ffmpeg"

    def __init__(self, workdir: str) -> None:
        self.workdir = os.path.realpath(workdir)
        self.last_launch: dict = {}

    def _run(self, command: str, seconds: int) -> str:
        """The terminal core/media/render.py expects: the output, or 'Exit code N: …' on failure."""
        from storage import creative_db

        shell = ["cmd", "/d", "/c", command] if os.name == "nt" else ["/bin/sh", "-c", command]
        gpu = creative_db.grants(self.name)["gpu"]
        code, out, err = launch.run(
            shell,
            self.workdir,
            app = self.name,
            gpu = gpu,
            read_only = paths.granted_folders(self.name),
            timeout = seconds,
        )
        self.last_launch = {"gpu": gpu}
        return f"{out}{err}" if code == 0 else f"Exit code {code}: {(err or out).strip()[-1500:]}"

    def _project(self, given: Optional[str], *, must_exist: bool) -> str:
        return paths.resolve(
            self.workdir,
            given or DEFAULT_PROJECT,
            write = True,
            app = self.name,
            suffixes = (".json",),
            must_exist = must_exist,
        )

    def _load(self, project: str) -> dict:
        from core.media import project as media

        with open(project, encoding = "utf-8") as handle:
            raw = json.load(handle)
        media.parse(raw)
        return raw

    def _write(self, project: str, raw: dict, read_sha: Optional[str]) -> None:
        from core.media import project as media

        media.parse(raw)
        if _sha(project) != read_sha:
            raise CapabilityError(
                f"{paths.project_relative(self.workdir, project)} was changed by someone else while this ran; "
                "nothing was saved over it. Run it again on the new file"
            )
        os.makedirs(os.path.dirname(project), exist_ok = True)
        fd, tmp = tempfile.mkstemp(dir = os.path.dirname(project), prefix = ".media.", suffix = ".tmp")
        with os.fdopen(fd, "w", encoding = "utf-8") as handle:
            json.dump(raw, handle, ensure_ascii = False, indent = 2)
            handle.write("\n")
        os.replace(tmp, project)

    def _result(
        self, capability: str, outputs: list[str], warnings: list[str], **details
    ) -> Result:
        rel = [paths.project_relative(self.workdir, p) for p in outputs]
        return Result(
            True, capability, self.name, rel, warnings, {**details, "launch": self.last_launch}
        )

    def _render(self, raw: dict, name: str, output: str) -> dict:
        from core.media import project as media, render

        raw = {**raw, "output": output}
        try:
            result = render.render(media.parse(raw), raw, name, self.workdir, self._run)
        except media.ProjectError as exc:
            raise CapabilityError(str(exc)) from None
        if not result.get("passed"):
            raise CapabilityError(
                "the film did not pass its check: " + "; ".join(result.get("problems") or [])
            )
        return result

    # --- capabilities ---------------------------------------------------------------------------
    def import_otio(self, params: dict) -> Result:
        from core.media import project as media

        timeline = paths.resolve(
            self.workdir,
            params["otio"],
            write = False,
            app = self.name,
            suffixes = (".otio",),
            must_exist = True,
        )
        project = self._project(params["project"], must_exist = False)
        if os.path.exists(project) and not params["replace"]:
            raise CapabilityError(
                f"{paths.project_relative(self.workdir, project)} exists; send replace to load the timeline over it"
            )
        otio_dir = os.path.dirname(paths.project_relative(self.workdir, timeline))
        try:
            raw = otio.to_media(otio.read(timeline), otio_dir = otio_dir)
            media.parse(raw)
        except (otio.OtioError, media.ProjectError) as exc:
            raise CapabilityError(f"the timeline cannot become a media project: {exc}") from None
        with locks.hold(project) as waited:
            self._write(project, raw, _sha(project))
        return self._result("timeline.import_otio", [project], [], waited = round(waited, 2))

    def export_otio(self, params: dict) -> Result:
        from core.media import project as media, render

        project = self._project(params["project"], must_exist = True)
        target = paths.resolve(
            self.workdir, params["otio"], write = True, app = self.name, suffixes = (".otio",)
        )
        if os.path.exists(target) and not params["replace"]:
            raise CapabilityError(f"{params['otio']} exists; send replace to write over it")
        with locks.hold(project) as waited:
            raw = self._load(project)
            parsed = media.parse(raw)
            durations = {}
            for clip in (*parsed.clips, *parsed.audio):
                if clip.end is None and clip.kind != "image" and clip.file not in durations:
                    durations[clip.file] = render.probe(clip.file, self._run)["seconds"]
            otio_dir = os.path.dirname(paths.project_relative(self.workdir, target))
            otio.write(target, otio.from_media(raw, durations, otio_dir = otio_dir))
        return self._result("timeline.export_otio", [target], [], waited = round(waited, 2))

    def edit(self, params: dict) -> Result:
        project = self._project(params["project"], must_exist = True)
        warnings = []
        with locks.hold(project) as waited:
            before = _sha(project)
            raw = self._load(project)
            clips = raw.get("clips") or []
            for op in params["ops"]:
                if op["clip"] >= len(clips):
                    warnings.append(f"there is no clip {op['clip']} for the title {op['text']!r}")
                    continue
                item = clips[op["clip"]]
                clips[op["clip"]] = {
                    **({"file": item} if isinstance(item, str) else item),
                    "text": op["text"],
                    **({"title_style": op["title_style"]} if "title_style" in op else {}),
                }
            self._write(project, raw, before)
        return self._result("timeline.edit", [project], warnings, waited = round(waited, 2))

    def inspect(self, params: dict) -> Result:
        """The timeline the media project makes. A title is drawn as core/media/project.py draws it
        (_title_bounds); its width is measured with the font FFmpeg uses,
        so a title wider than the frame shows as cut."""
        from core.media import project as media, render

        project = self._project(params["project"], must_exist = True)
        with locks.hold(project) as waited:
            raw = self._load(project)
            parsed = media.parse(raw)
            facts = {}
            for path in media.sources(parsed):
                facts[path] = render.probe(path, self._run)
        try:
            seconds = media.lengths(parsed, facts)
        except media.ProjectError as exc:
            raise CapabilityError(str(exc)) from None
        width, height = parsed.width, parsed.height
        clips, titles, at = [], [], 0.0
        for index, (clip, length) in enumerate(zip(parsed.clips, seconds)):
            clips.append(
                {
                    "index": index,
                    "name": os.path.basename(clip.file),
                    "start": round(at, 3),
                    "duration": round(length, 3),
                    "file": clip.file,
                }
            )
            if clip.text:
                titles.append(
                    {
                        "text": clip.text,
                        "clip": index,
                        "start": round(at, 3),
                        "duration": round(length, 3),
                        "bounds": _title_bounds(clip.text, width, height),
                        "canvas": [width, height],
                        "overflow": False,
                    }
                )
            at += length
        audio = []
        for clip in parsed.audio:
            have = (facts.get(clip.file) or {}).get("seconds")
            end = clip.end if clip.end is not None else have
            audio.append(
                {
                    "name": os.path.basename(clip.file),
                    "file": clip.file,
                    "start": round(clip.at, 3),
                    "duration": round((end or 0) - clip.start, 3) if end else None,
                }
            )
        for clip, length in zip(clips, seconds):
            source = facts.get(clip["file"]) or {}
            if source.get("audio") and not parsed.clips[clip["index"]].kind == "image":
                audio.append(
                    {
                        "name": clip["name"],
                        "file": clip["file"],
                        "start": clip["start"],
                        "duration": clip["duration"],
                        "from_clip": clip["index"],
                    }
                )
        return self._result(
            "timeline.inspect",
            [],
            [],
            timeline = {
                "seconds": round(at, 3),
                "fps": parsed.fps,
                "size": [width, height],
                "clips": clips,
                "audio": audio,
                "titles": titles,
                "measured": "font" if titles and titles[0]["bounds"] else "estimated",
            },
            waited = round(waited, 2),
        )

    def render_frame(self, params: dict) -> Result:
        from core.media.project import quoted

        project = self._project(params["project"], must_exist = True)
        target = paths.resolve(
            self.workdir, params["out"], write = True, app = self.name, suffixes = (".png",)
        )
        rel_target = paths.project_relative(self.workdir, target)
        with locks.hold(project) as waited:
            raw = self._load(project)
            scratch = "qc/.frame-render.mp4"
            self._render(raw, paths.project_relative(self.workdir, project), scratch)
            try:
                said = self._run(
                    quoted(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-y",
                            "-ss",
                            f"{params['seconds']:.3f}",
                            "-i",
                            scratch,
                            "-frames:v",
                            "1",
                            rel_target,
                        ]
                    ),
                    300,
                )
            finally:
                try:
                    os.remove(os.path.join(self.workdir, *scratch.split("/")))
                except OSError:
                    pass
        if said.startswith("Exit code") or not os.path.isfile(target):
            raise CapabilityError(f"FFmpeg could not take the frame: {said.strip()[-300:]}")
        return self._result(
            "frame.render", [target], [], seconds = params["seconds"], waited = round(waited, 2)
        )

    def export(self, params: dict) -> Result:
        project = self._project(params["project"], must_exist = True)
        target = paths.resolve(
            self.workdir, params["out"], write = True, app = self.name, suffixes = (".mp4",)
        )
        with locks.hold(project) as waited:
            raw = self._load(project)
            result = self._render(
                raw,
                paths.project_relative(self.workdir, project),
                paths.project_relative(self.workdir, target),
            )
        notes = (
            ["FFmpeg exports on the CPU here; hardware_encoding is for FilmCraft"]
            if params["hardware_encoding"]
            else []
        )
        return self._result(
            "media.export", [target], notes, version = result.get("version"), waited = round(waited, 2)
        )
