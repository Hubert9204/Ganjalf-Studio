# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the FilmCraft adapter. Headless (``filmcraft-cli mcp``), always in the OS sandbox.

Each capability is one session: FilmCraft starts on the project file, the commands run, the file is
saved, FilmCraft ends. Every command is classified with its arguments first (commands.py). Saving checks
that nobody changed the project file since the session read it; if someone did, nothing is saved and the
caller hears why, so a person's edit in FilmCraft's window is never overwritten.

OTIO carries Ganjalf's clip titles only in its metadata, which FilmCraft does not read: importing a
timeline adds each title as FilmCraft graphics over its clip, so the film shows them.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from typing import Optional

from .. import otio
from . import commands, launch, locks, mcp, paths
from core.inference import gpu_coordinator
from core.media.project import TITLE_LINE, TITLE_STYLES, title_foot, title_measure

from .contract import CapabilityError, Result

# What an export with the GPU's encoder takes, with room to spare: 184 MiB measured at 1280x720 (M0).
EXPORT_GPU_MIB = 384
TICKS = 254_016_000_000
DEFAULT_PROJECT = "apps/filmcraft/main.fcproj"


def title_appearance(height: int, style: str = "outline") -> dict:
    """A light title with an outer stroke, optionally on a dark translucent backplate."""
    if style not in TITLE_STYLES:
        raise CapabilityError("title_style must be outline or contrast")
    props = {
        "fill": True,
        "fill_color": "#ffffff",
        "stroke": True,
        "stroke_color": "#000000",
        "stroke_width": max(2, round(height / 180)),
        "stroke_type": "outer",
    }
    if style == "contrast":
        props.update(
            stroke_width = max(3, round(height / 120)),
            background = True,
            background_color = "#000000",
            background_opacity = 65,
            background_size = max(12, round(height / 26)),
        )
    return props


def _sha(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return None


class FilmCraft:
    name = "filmcraft"

    def __init__(self, workdir: str, cli: str) -> None:
        self.workdir = os.path.realpath(workdir)
        self.cli = cli

    # --- sessions and commands -------------------------------------------------------------------
    def _launch_options(self, gpu: bool) -> dict:
        from .registry import app_read_only
        return {
            "read_only": app_read_only(self.cli) + paths.granted_folders(self.name),
            "gpu": gpu,
        }

    def _session(
        self,
        project: Optional[str] = None,
        *,
        gpu: bool = False,
    ) -> mcp.Session:
        """The GPU only for the work that takes its turn for it (an export with the GPU's encoder): every
        other session runs on the CPU, so nothing uses the GPU outside the queue (gpu_coordinator)."""
        argv = [self.cli, "mcp", *(["--project", project] if project else [])]
        options = self._launch_options(gpu)
        launched = launch.start(argv, self.workdir, app = self.name, **options)
        self.last_launch = {"gpu": launched.gpu, "limitations": list(launched.limitations)}
        return mcp.Session(launched)

    def _command(
        self,
        session: mcp.Session,
        command: str,
        params: dict,
        timeout: float = 600,
    ) -> object:
        decision = commands.classify(command, params, self.workdir, app = self.name)
        if not decision.allowed:
            raise CapabilityError(decision.refusal())
        try:
            found, _ = session.call("command_run", {"id": command, "params": params}, timeout)
        except mcp.McpError as exc:
            raise CapabilityError(f"FilmCraft refused {command}: {exc}") from None
        return found

    def _project(self, given: Optional[str], *, must_exist: bool) -> str:
        return paths.resolve(
            self.workdir,
            given or DEFAULT_PROJECT,
            write = True,
            app = self.name,
            suffixes = (".fcproj",),
            must_exist = must_exist,
        )

    def _picture_clips(self, session: mcp.Session) -> tuple[list[dict], dict]:
        seq, _ = session.call("sequence_inspect", {})
        seq = seq if isinstance(seq, dict) else {}
        tracks = seq.get("video") or []
        clips = sorted(
            (tracks[0].get("items") or []) if tracks else [], key = lambda c: c.get("startFrame", 0)
        )
        return clips, seq

    @staticmethod
    def _frame_of(timeline: dict) -> dict:
        """width, height and fps the timeline asks for (Ganjalf's metadata, else its rate)."""
        media = ((timeline.get("metadata") or {}).get(otio.KEY) or {}).get("media") or {}
        out: dict = {}
        size = str(media.get("size") or "")
        if "x" in size:
            width, _, height = size.partition("x")
            if width.isdigit() and height.isdigit():
                out.update(width = int(width), height = int(height))
        rate = (timeline.get("global_start_time") or {}).get("rate") or media.get("fps")
        if rate:
            out["fps"] = float(rate)
        return out

    def _add_titles(self, session: mcp.Session, titles: list[tuple[int, str, str]]) -> list[str]:
        clips, seq = self._picture_clips(session)
        settings = seq.get("settings") or {}
        rate = settings.get("frame_rate") or {"num": 30, "den": 1}
        fps = float(rate.get("num", 30)) / float(rate.get("den", 1) or 1)
        width, height = settings.get("width", 1280), settings.get("height", 720)
        warnings = []
        for index, text, style in titles:
            if index >= len(clips):
                warnings.append(f"there is no clip {index} for the title {text!r}")
                continue
            clip = clips[index]
            start = int(clip.get("start") or round(clip.get("startFrame", 0) / fps * TICKS))
            seconds = clip.get("durationFrames", fps * 3) / fps
            size = max(24, int(title_measure(width, height) / 14))
            # The place given is the first line's; the last one ends where a single one does.
            above = text.count("\n") * size * TITLE_LINE
            created = self._command(
                session,
                "graphics.newText",
                {
                    "text": text,
                    "newClip": True,
                    "time": start,
                    "seconds": round(seconds, 3),
                    "size": size,
                    "position": [
                        int(width * 0.06),
                        int(height * title_foot(width, height) - above),
                    ],
                },
            )
            if not isinstance(created, dict) or created.get("clip") is None:
                raise CapabilityError("FilmCraft did not identify the new title")
            self._command(
                session,
                "graphics.set",
                {
                    "clip": created["clip"],
                    "layer": created.get("layer", 0),
                    "props": title_appearance(round(title_measure(width, height)), style),
                },
            )
        return warnings

    def _apply_volumes(self, session: mcp.Session, loaded: dict) -> list[str]:
        """OTIO carries each clip's volume in Ganjalf's metadata, which FilmCraft does not read: the
        volumes other than 1 become FilmCraft's clip gain, track by track and clip by clip."""
        import math

        wanted = []
        for track in loaded["tracks"]["children"]:
            if track.get("kind") != "Audio":
                continue
            wanted.append(
                [
                    float(
                        ((item.get("metadata") or {}).get(otio.KEY) or {}).get("volume", 1.0) or 0.0
                    )
                    for item in track.get("children") or []
                    if item.get("OTIO_SCHEMA") in ("Clip.1", "Clip.2")
                ]
            )
        if not any(abs(v - 1.0) > 1e-6 for volumes in wanted for v in volumes):
            return []
        seq, _ = session.call("sequence_inspect", {})
        tracks = (seq or {}).get("audio") or [] if isinstance(seq, dict) else []
        warnings = []
        for index, volumes in enumerate(wanted):
            items = (
                sorted(tracks[index].get("items") or [], key = lambda c: c.get("startFrame", 0))
                if index < len(tracks)
                else []
            )
            for position, volume in enumerate(volumes):
                if abs(volume - 1.0) <= 1e-6:
                    continue
                if position >= len(items):
                    warnings.append(
                        f"audio track {index + 1}: no clip {position + 1} for its volume {volume:g}"
                    )
                    continue
                db = -60.0 if volume <= 0.001 else max(-60.0, min(15.0, 20 * math.log10(volume)))
                self._command(
                    session,
                    "clip.audioGain",
                    {"clips": [items[position]["clip"]], "mode": "set", "db": round(db, 2)},
                )
        return warnings

    def _save(self, session: mcp.Session, project: str, read_sha: Optional[str]) -> None:
        if read_sha is not None and _sha(project) != read_sha:
            raise CapabilityError(
                f"{paths.project_relative(self.workdir, project)} was changed by someone else while this ran "
                "(by hand, or in FilmCraft's window); nothing was saved over it. Run it again on the new file"
            )
        self._command(session, "file.saveAs", {"path": project})

    def _result(
        self, capability: str, outputs: list[str], warnings: list[str], **details
    ) -> Result:
        rel = [paths.project_relative(self.workdir, p) for p in outputs]
        return Result(
            True,
            capability,
            self.name,
            rel,
            warnings,
            {**details, "launch": getattr(self, "last_launch", {})},
        )

    # --- capabilities ---------------------------------------------------------------------------
    def import_otio(self, params: dict) -> Result:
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
        titles = []
        loaded = otio.read(timeline)
        framing = otio.framing(loaded)
        frame = self._frame_of(loaded)
        clips = [t for t in loaded["tracks"]["children"] if t.get("kind") == "Video"][:1]
        for index, item in enumerate(
            c
            for c in (clips[0]["children"] if clips else [])
            if c.get("OTIO_SCHEMA") in ("Clip.1", "Clip.2")
        ):
            meta = (item.get("metadata") or {}).get(otio.KEY) or {}
            if meta.get("text"):
                titles.append((index, meta["text"], meta.get("title_style", "outline")))
        with locks.hold(project) as waited:
            before = _sha(project)
            os.makedirs(os.path.dirname(project), exist_ok = True)
            session = self._session()
            try:
                found = self._command(session, "file.import", {"paths": [timeline]})
                warnings = []
                for doc in (found or {}).get("documents", []) if isinstance(found, dict) else []:
                    if doc.get("offlineMedia"):
                        warnings.append(
                            f"{len(doc['offlineMedia'])} media file(s) of the timeline were not found"
                        )
                # The timeline's own frame size and rate, and its pictures fitted to it, as FFmpeg makes them.
                if frame:
                    self._command(session, "sequence.settings", frame)
                picture, _ = self._picture_clips(session)
                if picture:
                    self._command(
                        session,
                        "clip.fillFrame" if framing == "cover" else "clip.fitToFrame",
                        {"clips": [c["clip"] for c in picture]},
                    )
                warnings += self._add_titles(session, titles)
                warnings += self._apply_volumes(session, loaded)
                self._save(session, project, before)
            finally:
                session.close()
        return self._result(
            "timeline.import_otio", [project], warnings, titles = len(titles), waited = round(waited, 2)
        )

    def export_otio(self, params: dict) -> Result:
        project = self._project(params["project"], must_exist = True)
        target = paths.resolve(
            self.workdir, params["otio"], write = True, app = self.name, suffixes = (".otio",)
        )
        if os.path.exists(target) and not params["replace"]:
            raise CapabilityError(f"{params['otio']} exists; send replace to write over it")
        with locks.hold(project) as waited:
            session = self._session(project)
            try:
                self._command(session, "file.exportOtio", {"path": target})
            finally:
                session.close()
        return self._result("timeline.export_otio", [target], [], waited = round(waited, 2))

    def edit(self, params: dict) -> Result:
        project = self._project(params["project"], must_exist = True)
        with locks.hold(project) as waited:
            before = _sha(project)
            session = self._session(project)
            try:
                warnings = self._add_titles(
                    session,
                    [
                        (op["clip"], op["text"], op.get("title_style", "outline"))
                        for op in params["ops"]
                    ],
                )
                self._save(session, project, before)
            finally:
                session.close()
        return self._result("timeline.edit", [project], warnings, waited = round(waited, 2))

    def inspect(self, params: dict) -> Result:
        """The timeline as FilmCraft lays it out: the picture clips of the first video track, the audio
        clips, and every text layer of the graphics above with the rectangle FilmCraft draws it in."""
        project = self._project(params["project"], must_exist = True)
        with locks.hold(project) as waited:
            session = self._session(project)
            try:
                seq, _ = session.call("sequence_inspect", {})
                seq = seq if isinstance(seq, dict) else {}
                settings = seq.get("settings") or {}
                rate = settings.get("frame_rate") or {"num": 30, "den": 1}
                fps = float(rate.get("num", 30)) / float(rate.get("den", 1) or 1)
                tracks = seq.get("video") or []
                picture = sorted(
                    (tracks[0].get("items") or []) if tracks else [],
                    key = lambda c: c.get("startFrame", 0),
                )
                titles = []
                for track in tracks[1:]:
                    for item in track.get("items") or []:
                        if item.get("enabled") is False or track.get("enabled") is False:
                            continue
                        try:
                            listed = self._command(session, "graphics.list", {"clip": item["clip"]})
                        except CapabilityError:
                            continue  # a picture above the first track, not a graphic
                        canvas = (listed or {}).get("canvas") or [
                            settings.get("width"),
                            settings.get("height"),
                        ]
                        for layer in (listed or {}).get("layers") or []:
                            if layer.get("kind") != "text" or not layer.get("enabled", True):
                                continue
                            quad = layer.get("quad") or []
                            bounds = (
                                [
                                    min(p[0] for p in quad),
                                    min(p[1] for p in quad),
                                    max(p[0] for p in quad),
                                    max(p[1] for p in quad),
                                ]
                                if quad
                                else None
                            )
                            titles.append(
                                {
                                    "text": layer.get("text") or "",
                                    "start": round(item.get("startFrame", 0) / fps, 3),
                                    "duration": round(item.get("durationFrames", 0) / fps, 3),
                                    "bounds": [round(v, 1) for v in bounds] if bounds else None,
                                    "canvas": canvas,
                                    # Paragraph text hides what does not fit its box.
                                    "overflow": bool(layer.get("overflow")),
                                }
                            )
            finally:
                session.close()
        clips = [
            {
                "index": index,
                "name": clip.get("name"),
                "start": round(clip.get("startFrame", 0) / fps, 3),
                "duration": round(clip.get("durationFrames", 0) / fps, 3),
            }
            for index, clip in enumerate(picture)
        ]
        audio = [
            {
                "name": item.get("name"),
                "start": round(item.get("startFrame", 0) / fps, 3),
                "duration": round(item.get("durationFrames", 0) / fps, 3),
            }
            for track in seq.get("audio") or []
            for item in track.get("items") or []
            if item.get("enabled", True)
        ]
        for title in titles:
            title["clip"] = next(
                (
                    c["index"]
                    for c in clips
                    if c["start"] - 0.001 <= title["start"] < c["start"] + c["duration"] - 0.001
                ),
                None,
            )
        return self._result(
            "timeline.inspect",
            [],
            [],
            timeline = {
                "seconds": round(seq.get("durationFrames", 0) / fps, 3),
                "fps": fps,
                "size": [settings.get("width"), settings.get("height")],
                "clips": clips,
                "audio": audio,
                "titles": titles,
                "measured": "app",
            },
            waited = round(waited, 2),
        )

    def render_frame(self, params: dict) -> Result:
        project = self._project(params["project"], must_exist = True)
        target = paths.resolve(
            self.workdir, params["out"], write = True, app = self.name, suffixes = (".png",)
        )
        with locks.hold(project) as waited:
            session = self._session(project)
            try:
                _, images = session.call("render_frame", {"seconds": params["seconds"]}, 300)
            except mcp.McpError as exc:
                raise CapabilityError(f"FilmCraft could not render the frame: {exc}") from None
            finally:
                session.close()
        if not images:
            raise CapabilityError("FilmCraft rendered no picture")
        os.makedirs(os.path.dirname(target), exist_ok = True)
        fd, tmp = tempfile.mkstemp(dir = os.path.dirname(target), prefix = ".frame.", suffix = ".png")
        with os.fdopen(fd, "wb") as handle:
            handle.write(images[0])
        os.replace(tmp, target)
        return self._result(
            "frame.render", [target], [], seconds = params["seconds"], waited = round(waited, 2)
        )

    def export(self, params: dict) -> Result:
        project = self._project(params["project"], must_exist = True)
        target = paths.resolve(
            self.workdir, params["out"], write = True, app = self.name, suffixes = (".mp4",)
        )
        os.makedirs(os.path.dirname(target), exist_ok = True)
        warnings: list[str] = []
        with locks.hold(project) as waited:
            turn = self._gpu_turn(params, target, warnings)
            session = self._session(project, gpu = turn is not None)
            if turn is not None:
                turn.attach(session.proc.pid)
            try:
                self._command(
                    session,
                    "file.exportMedia",
                    {
                        "path": target,
                        "format": params["format"],
                        "wait": True,
                        # The GPU's encoder only where the user granted the GPU; FilmCraft falls back otherwise.
                        "hardwareEncoding": "auto" if params["hardware_encoding"] else "off",
                    },
                    timeout = 3600,
                )
            finally:
                session.close()
                if turn is not None:
                    gpu_coordinator.get().end(turn)
        if not os.path.isfile(target):
            raise CapabilityError("FilmCraft reported the export done, but the file is not there")
        details_gpu = turn.as_dict() if turn is not None else None
        return self._result(
            "media.export",
            [target],
            warnings,
            hardware_encoding = params["hardware_encoding"],
            waited = round(waited, 2),
            gpu = details_gpu,
        )

    def _gpu_turn(self, params: dict, target: str, warnings: list[str]):
        """The GPU's turn for an export with its encoder, where the user granted the GPU to FilmCraft:
        None (and a warning) when it encodes on the CPU instead."""
        from storage import creative_db

        if not params["hardware_encoding"]:
            return None
        if not creative_db.grants(self.name)["gpu"]:
            warnings.append("the GPU is not granted to FilmCraft, so it encoded on the CPU")
            return None
        try:
            return gpu_coordinator.get().begin(
                gpu_coordinator.RENDER,
                f"FilmCraft export {paths.project_relative(self.workdir, target)}",
                need_mib = EXPORT_GPU_MIB,
                project = self.workdir,
            )
        except (gpu_coordinator.NoRoom, gpu_coordinator.WaitedTooLong) as exc:
            warnings.append(f"no room on the GPU ({exc}), so it encoded on the CPU")
            return None
