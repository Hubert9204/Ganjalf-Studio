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
                }
            self._write(project, raw, before)
        return self._result("timeline.edit", [project], warnings, waited = round(waited, 2))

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
