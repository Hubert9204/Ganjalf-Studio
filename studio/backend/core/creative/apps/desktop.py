# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: FilmCraft with its window on the user's desktop, through the desktop bridge.

The bridge is the device link (core/devices): the program on the desktop calls Ganjalf, so nothing there
listens, and every order is signed and numbered. The program starts FilmCraft itself with a control key
that never leaves the desktop, and passes it only classified commands, checking each argument again on
its side (core/devices/ganjalf_device.py, Bridge). Here, before an order goes out, the same classifier
runs on Ganjalf's own paths (commands.py), and paths are sent relative to the project.

The same capabilities as the headless adapter, plus a screenshot of the window and its state. The
desktop folder must hold the very same project: its creative.json must have the same SHA-256 as here.
FilmCraft on the desktop is the user's app, outside Ganjalf's sandbox: the originals there are kept by
these checks, by their read-only permission bits, and by the hashes Ganjalf compares after.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Optional

from .. import otio
from . import commands, locks, paths
from .contract import CapabilityError, Result
from core.media.project import title_foot, title_measure

from .filmcraft import title_appearance

TICKS = 254_016_000_000
DEFAULT_PROJECT = "apps/filmcraft/main.fcproj"
APP = "filmcraft"
NAME = "filmcraft-desktop"


def _sha(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return None


class FilmCraftDesktop:
    name = NAME

    def __init__(self, workdir: str, project_id: str) -> None:
        from storage import creative_db

        self.workdir = os.path.realpath(workdir)
        self.project_id = project_id
        self.place = creative_db.desktop(project_id)
        if self.place is None:
            raise CapabilityError("this project has no desktop: link it to a device's folder first")

    # --- the link ------------------------------------------------------------------------------
    def _link(self):
        from core.devices import links
        from utils.account_context import current_account_id

        link = links.live(self.place["device"])
        if link is None or link.account.account_id != current_account_id():
            raise CapabilityError(
                "the desktop is not connected now (start the Ganjalf device program there)"
            )
        if APP not in link.bridge:
            raise CapabilityError(
                f"the desktop bridge for {APP} is off on that device; turn it on there with `bridge on {APP}`"
            )
        return link

    def _order(
        self,
        method: str,
        seconds: float = 120,
        **fields: Any,
    ) -> tuple[dict, bytes]:
        from core.devices import links

        about = {
            "do": "app",
            "app": APP,
            "root": self.place["root"],
            "folder": self.place["folder"],
            "method": method,
            **fields,
        }
        try:
            items = self._link().ask(about, seconds = seconds)
        except links.DeviceError as exc:
            raise CapabilityError(f"the desktop refused: {exc}") from None
        about, data = items[0]
        return about, data

    def _relative(
        self,
        params: Any,
        kind: str,
        command: str = "",
    ) -> Any:
        """Ganjalf's paths in the arguments, as the project's relative ones the desktop resolves."""
        from core.devices.ganjalf_device import is_word

        def swap(key: Optional[str], text: str) -> str:
            if (
                key in commands.TEXT_KEYS
                or key not in commands.PATH_KEYS
                or is_word(command, key, text)
            ):
                return text
            full = paths.resolve(self.workdir, text, write = kind in commands.WRITE_KINDS, app = APP)
            rel = paths.project_relative(self.workdir, full)
            if os.path.isabs(rel):
                raise CapabilityError(
                    f"{text} is outside the project; the desktop only gets project paths"
                )
            return rel

        from core.devices.ganjalf_device import _replace_strings

        return _replace_strings(params, swap)

    def command(
        self,
        command: str,
        params: dict,
        *,
        seconds: float = 120,
    ) -> Any:
        decision = commands.classify(command, params, self.workdir, app = APP)
        if not decision.allowed:
            raise CapabilityError(decision.refusal())
        about, _ = self._order(
            "engine.execute",
            seconds = seconds,
            command = command,
            params = self._relative(params, decision.kind, command),
        )
        return about.get("result")

    def status(self) -> dict:
        about, _ = self._order("app.status")
        return about

    def check_same_project(self) -> dict:
        status = self.status()
        here = _sha(os.path.join(self.workdir, "creative.json"))
        if not status.get("creativeSha256") or status["creativeSha256"] != here:
            raise CapabilityError(
                "the desktop folder does not hold this project (its creative.json differs from Ganjalf's)"
            )
        return status

    def start(self, project: Optional[str]) -> dict:
        self.check_same_project()
        rel = None
        if project:
            full = paths.resolve(
                self.workdir, project, write = False, app = APP, suffixes = (".fcproj",), must_exist = True
            )
            rel = paths.project_relative(self.workdir, full)
        about, _ = self._order("app.start", seconds = 90, project = rel)
        return about

    def stop(self) -> dict:
        about, _ = self._order("app.stop", seconds = 60)
        return about

    # --- helpers -------------------------------------------------------------------------------
    def _open_project(self) -> dict:
        found = self.command("project.inspect", {}) or {}
        return found if isinstance(found, dict) else {}

    def _require_open(self, project: str) -> None:
        """The window must have this very project file open: the desktop runs one project at a time."""
        rel = paths.project_relative(self.workdir, project)
        open_path = str(self._open_project().get("path") or "").replace("\\", "/")
        if not open_path.endswith("/" + rel):
            raise CapabilityError(
                f"FilmCraft on the desktop has another project open ({os.path.basename(open_path) or 'none'}); "
                f"start it on {rel}"
            )

    def _picture_clips(self) -> tuple[list[dict], dict]:
        seq = self.command("sequence.inspect", {}) or {}
        tracks = seq.get("video") or [] if isinstance(seq, dict) else []
        clips = sorted(
            (tracks[0].get("items") or []) if tracks else [], key = lambda c: c.get("startFrame", 0)
        )
        return clips, (seq if isinstance(seq, dict) else {})

    def _add_titles(self, titles: list[tuple[int, str, str]]) -> list[str]:
        clips, seq = self._picture_clips()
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
            created = self.command(
                "graphics.newText",
                {
                    "text": text,
                    "newClip": True,
                    "time": start,
                    "seconds": round(clip.get("durationFrames", fps * 3) / fps, 3),
                    "size": max(24, int(title_measure(width, height) / 14)),
                    "position": [int(width * 0.06), int(height * title_foot(width, height))],
                },
            )
            if not isinstance(created, dict) or created.get("clip") is None:
                raise CapabilityError("FilmCraft did not identify the new title")
            self.command(
                "graphics.set",
                {
                    "clip": created["clip"],
                    "layer": created.get("layer", 0),
                    "props": title_appearance(round(title_measure(width, height)), style),
                },
            )
        return warnings

    def _save(self, project: str, read_sha: Optional[str]) -> None:
        if read_sha is not None and _sha(project) != read_sha:
            raise CapabilityError(
                f"{paths.project_relative(self.workdir, project)} was changed by someone else meanwhile; "
                "nothing was saved over it"
            )
        self.command("file.saveAs", {"path": project})

    def _project(self, given: Optional[str], *, must_exist: bool) -> str:
        return paths.resolve(
            self.workdir,
            given or DEFAULT_PROJECT,
            write = True,
            app = APP,
            suffixes = (".fcproj",),
            must_exist = must_exist,
        )

    def _result(
        self, capability: str, outputs: list[str], warnings: list[str], **details
    ) -> Result:
        rel = [paths.project_relative(self.workdir, p) for p in outputs]
        return Result(True, capability, self.name, rel, warnings, details)

    # --- capabilities --------------------------------------------------------------------------
    def import_otio(self, params: dict) -> Result:
        from .filmcraft import FilmCraft

        timeline = paths.resolve(
            self.workdir, params["otio"], write = False, app = APP, suffixes = (".otio",), must_exist = True
        )
        project = self._project(params["project"], must_exist = False)
        if os.path.exists(project) and not params["replace"]:
            raise CapabilityError(
                f"{paths.project_relative(self.workdir, project)} exists; send replace to load the timeline over it"
            )
        loaded = otio.read(timeline)
        framing = otio.framing(loaded)
        frame = FilmCraft._frame_of(loaded)
        video = [t for t in loaded["tracks"]["children"] if t.get("kind") == "Video"][:1]
        titles = []
        for index, item in enumerate(
            c
            for c in (video[0]["children"] if video else [])
            if c.get("OTIO_SCHEMA") in ("Clip.1", "Clip.2")
        ):
            meta = (item.get("metadata") or {}).get(otio.KEY) or {}
            if meta.get("text"):
                titles.append((index, meta["text"], meta.get("title_style", "outline")))
        with locks.hold(project) as waited:
            before = _sha(project)
            self.check_same_project()
            found = self.command("file.import", {"paths": [timeline]})
            warnings = []
            for doc in (found or {}).get("documents", []) if isinstance(found, dict) else []:
                if doc.get("offlineMedia"):
                    warnings.append(
                        f"{len(doc['offlineMedia'])} media file(s) of the timeline were not found"
                    )
            if frame:
                self.command("sequence.settings", frame)
            picture, _ = self._picture_clips()
            if picture:
                self.command(
                    "clip.fillFrame" if framing == "cover" else "clip.fitToFrame",
                    {"clips": [c["clip"] for c in picture]},
                )
            warnings += self._add_titles(titles)
            self._save(project, before)
        return self._result("timeline.import_otio", [project], warnings, waited = round(waited, 2))

    def export_otio(self, params: dict) -> Result:
        project = self._project(params["project"], must_exist = True)
        target = paths.resolve(
            self.workdir, params["otio"], write = True, app = APP, suffixes = (".otio",)
        )
        if os.path.exists(target) and not params["replace"]:
            raise CapabilityError(f"{params['otio']} exists; send replace to write over it")
        with locks.hold(project) as waited:
            self._require_open(project)
            self.command("file.exportOtio", {"path": target})
        return self._result("timeline.export_otio", [target], [], waited = round(waited, 2))

    def edit(self, params: dict) -> Result:
        project = self._project(params["project"], must_exist = True)
        with locks.hold(project) as waited:
            before = _sha(project)
            self._require_open(project)
            warnings = self._add_titles(
                [(op["clip"], op["text"], op.get("title_style", "outline")) for op in params["ops"]]
            )
            self._save(project, before)
        return self._result("timeline.edit", [project], warnings, waited = round(waited, 2))

    def render_frame(self, params: dict) -> Result:
        project = self._project(params["project"], must_exist = True)
        target = paths.resolve(self.workdir, params["out"], write = True, app = APP, suffixes = (".png",))
        with locks.hold(project) as waited:
            self._require_open(project)
            self.command(
                "file.exportFrame",
                {
                    "path": target,
                    "format": "png",
                    "target": "program",
                    "time": int(params["seconds"] * TICKS),
                },
            )
        return self._result(
            "frame.render", [target], [], seconds = params["seconds"], waited = round(waited, 2)
        )

    def export(self, params: dict) -> Result:
        project = self._project(params["project"], must_exist = True)
        target = paths.resolve(self.workdir, params["out"], write = True, app = APP, suffixes = (".mp4",))
        with locks.hold(project) as waited:
            self._require_open(project)
            self.command(
                "file.exportMedia",
                {
                    "path": target,
                    "format": params["format"],
                    "wait": True,
                    "hardwareEncoding": "auto" if params["hardware_encoding"] else "off",
                },
                seconds = 3600,
            )
        return self._result("media.export", [target], [], waited = round(waited, 2))

    def screenshot(self, params: dict) -> Result:
        """Desktop only: the window as the user sees it, to look at."""
        target = paths.resolve(self.workdir, params["out"], write = True, app = APP, suffixes = (".png",))
        rel = paths.project_relative(self.workdir, target)
        about, data = self._order("ui.screenshot", seconds = 60, params = {"path": rel})
        if not data and not os.path.exists(target):
            raise CapabilityError(
                f"the screenshot is on the desktop, in {rel} ({about.get('bytes')} bytes), too large to send here"
            )
        if data and not os.path.exists(target):
            # Ganjalf and the desktop do not share the folder: keep the picture here too.
            os.makedirs(os.path.dirname(target), exist_ok = True)
            with open(target, "wb") as handle:
                handle.write(data)
        return self._result("app.screenshot", [target], [], bytes = about.get("bytes"))

    def state(self, params: dict) -> Result:
        """Desktop only: what is open and whether it has unsaved changes."""
        opened = self._open_project()
        status = self.status()
        return Result(
            True,
            "app.state",
            self.name,
            [],
            [],
            {
                "running": status.get("running"),
                "project": status.get("project"),
                "open": os.path.basename(str(opened.get("path") or "")) or None,
                "dirty": opened.get("dirty"),
            },
        )


def describe(project_id: str) -> dict:
    """The project's desktop link and whether it can be used now, for the API."""
    from core.devices import links
    from storage import creative_db

    place = creative_db.desktop(project_id)
    if place is None:
        return {"linked": False}
    link = links.live(place["device"])
    return {
        "linked": True,
        **place,
        "online": link is not None,
        "bridge": list(link.bridge) if link is not None else [],
        "ready": link is not None and APP in link.bridge,
    }
