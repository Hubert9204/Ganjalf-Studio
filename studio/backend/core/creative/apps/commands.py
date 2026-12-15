# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: what an app command does, from its id and from every argument, before the app runs it.

A name on a list is not enough: ``file.exportMedia`` is harmless into ``renders/`` and not into the
user's originals, and a ``path`` can hide in any argument. So each command is classified by its id, and
every argument that is, or looks like, a path is checked (paths.py): a write must land inside the project
and outside its originals; a read may also come from a folder the user granted to the app.

Kinds: ``read`` (inspects, imports), ``edit`` (changes the app's project in memory), ``write`` (saves in
the project), ``export`` (makes a deliverable in the project), ``destructive`` (removes or resets
something: refused unless the user confirmed that very call), ``unknown`` (not classified: refused).
The same classifier serves the desktop bridge (M3).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

from . import paths

# FilmCraft 0.21 command ids, by what they do. Only these run; a new command needs a line here first.
FILMCRAFT = {
    "read": {
        "file.import",
        "graphics.newFromFile",
        "sequence.inspect",
        "project.inspect",
        "graphics.list",
        "media.status",
        "mixer.inspect",
        "essentialSound.inspect",
        "trim.monitor",
        "color.spaces",
        "lut.list",
        "shortcuts.list",
        "perf.stats",
        "sequence.settings",
        "timeline.slipPreview",
        "clip.audioPeak",
        "effects.list",
        "export.presets.get",
        "prefs.get",
    },
    "edit": {
        "file.newSequence",
        "file.newBin",
        "timeline.place",
        "timeline.razor",
        "timeline.move",
        "edit.rippleDelete",
        "edit.rippleDeleteHead",
        "graphics.newText",
        "graphics.setText",
        "graphics.set",
        "graphics.newShape",
        "graphics.newRectangle",
        "graphics.align",
        "sequence.applyVideoTransition",
        "sequence.applyAudioTransition",
        "sequence.setTransition",
        "clip.audioGain",
        "effects.setParam",
        "effects.apply",
        "captions.setText",
        "sequence.colorSettings",
        "lumetri.setSection",
        "mixer.setStrip",
        "mixer.setValue",
        "sequence.settings",
        "clip.fitToFrame",
    },
    "write": {"file.save", "file.saveAs", "file.saveCopy", "file.exportOtio", "lumetri.exportCube"},
    "export": {"file.exportMedia"},
    "destructive": {
        "file.revert",
        "file.closeProject",
        "media.makeOffline",
        "markers.clearAll",
        "effects.reset",
        "sequence.removeTransition",
        "graphics.deleteLayer",
        "lut.remove",
        "shortcuts.clear",
        "shortcuts.import",
        "prefs.set",
        "prefs.reset",
        "file.recover",
    },
}
# Arguments that name files. Others are checked too when they look like a path.
PATH_KEYS = {
    "path",
    "paths",
    "location",
    "file",
    "files",
    "folder",
    "directory",
    "dir",
    "out",
    "output",
    "target",
    "fileName",
    "quickPath",
    "source",
    "destination",
    "project",
}
WRITE_KINDS = {"write", "export"}


@dataclass
class Decision:
    command: str
    kind: str
    allowed: bool
    reason: str = ""
    reads_outside: list[str] = field(default_factory = list)

    def refusal(self) -> str:
        return f"{self.command} is not run: {self.reason}"


def kind_of(table: dict[str, set[str]], command: str) -> str:
    for kind, ids in table.items():
        if command in ids:
            return kind
    return "unknown"


# Arguments that are words for people, never paths, whatever characters they hold.
TEXT_KEYS = {"text", "name", "label", "title", "caption", "speaker", "query", "description"}


def _looks_like_path(value: str) -> bool:
    """Outside PATH_KEYS: only what is unmistakably a path (absolute, home, a drive, a '..' step)."""
    parts = value.replace("\\", "/").split("/")
    return (
        os.path.isabs(value)
        or value.startswith("~")
        or ".." in parts
        or (len(value) > 2 and value[1] == ":" and value[2] in "/\\")
    )


def _strings(value: Any, key: Optional[str] = None):
    """(key, text) of every string in the arguments, however deep."""
    if isinstance(value, str):
        yield key, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(v, str(k))
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v, key)


def classify(
    command: str,
    params: Any,
    workdir: str,
    *,
    app: str = "filmcraft",
    table: Optional[dict] = None,
    confirmed: bool = False,
) -> Decision:
    """Whether ``command`` with ``params`` may run in the project at ``workdir``, and why not."""
    kind = kind_of(table or FILMCRAFT, command)
    if kind == "unknown":
        return Decision(
            command, kind, False, "this command is not classified yet, so Ganjalf does not run it"
        )
    if kind == "destructive" and not confirmed:
        return Decision(
            command, kind, False, "it removes or resets something; it needs the user's confirmation"
        )
    reads_outside: list[str] = []
    for key, text in _strings(params or {}):
        if key in TEXT_KEYS or (key not in PATH_KEYS and not _looks_like_path(text)):
            continue
        write = kind in WRITE_KINDS and key in PATH_KEYS
        try:
            full = paths.resolve(workdir, text, write = write, app = app)
        except paths.PathError as exc:
            return Decision(command, kind, False, str(exc))
        if not os.path.realpath(full).startswith(os.path.realpath(workdir) + os.sep):
            reads_outside.append(full)
    return Decision(command, kind, True, reads_outside = reads_outside)
