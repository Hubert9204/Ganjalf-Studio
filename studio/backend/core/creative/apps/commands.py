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

from core.devices import ganjalf_device as _device

from . import paths

# FilmCraft 0.21 command ids by what they do, the path arguments and the text arguments: one table for
# both sides of the desktop bridge, kept in the device program that runs there (core/devices).
FILMCRAFT = {kind: set(ids) for kind, ids in _device.FILMCRAFT_COMMANDS.items()}
PATH_KEYS = set(_device.BRIDGE_PATH_KEYS)
TEXT_KEYS = set(_device.BRIDGE_TEXT_KEYS)
WRITE_KINDS = set(_device.BRIDGE_WRITE_KINDS)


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


_looks_like_path = _device.looks_like_path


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
        if key in TEXT_KEYS or _device.is_word(command, key, text):
            continue
        if key not in PATH_KEYS and not _looks_like_path(text):
            continue
        write = kind in WRITE_KINDS and key in PATH_KEYS
        try:
            full = paths.resolve(workdir, text, write = write, app = app)
        except paths.PathError as exc:
            return Decision(command, kind, False, str(exc))
        if not os.path.realpath(full).startswith(os.path.realpath(workdir) + os.sep):
            reads_outside.append(full)
    return Decision(command, kind, True, reads_outside = reads_outside)
