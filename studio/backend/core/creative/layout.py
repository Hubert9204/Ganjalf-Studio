# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the folders of a creative project, and creative.json read and written safely.

Making a creative project never overwrites anything: folders that exist stay as they are, and an existing
creative.json is read (and migrated, the one time it is rewritten without being asked).
Writes are atomic, and a write over a creative.json that changed since it was read is refused, so a
person's edit in a text editor is never lost to an agent's or the API's older copy.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from typing import Optional

from . import schema

FOLDERS = ("assets/source", "assets/generated", "timeline", "apps", "renders", "qc")


class ConflictError(RuntimeError):
    """creative.json changed since it was read."""


def path_of(workdir: str) -> str:
    return os.path.join(workdir, schema.FILE)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(workdir: str) -> tuple[dict, str, bool]:
    """(document at the current version, sha256 of the bytes on disk, whether it needed migrating).
    Raises FileNotFoundError, or schema.SchemaError for a file that cannot be read as a project."""
    with open(path_of(workdir), "rb") as handle:
        data = handle.read()
    try:
        raw = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise schema.SchemaError(f"creative.json is not valid JSON: {exc}") from None
    doc, migrated = schema.migrate(raw)
    return doc, _digest(data), migrated


_locks_guard = threading.Lock()
_locks: dict[str, threading.RLock] = {}


def lock(workdir: str) -> threading.RLock:
    """One lock per project folder, for the writers inside Ganjalf (specialists at once, chat, app).

    The sha check alone is not enough between threads: two of them can both pass it and the second
    replace drops the first one's change. A hand edit or an outside program is still only detected.
    """
    key = os.path.normcase(os.path.realpath(workdir))
    with _locks_guard:
        return _locks.setdefault(key, threading.RLock())


def write(workdir: str, doc: dict, *, expect: Optional[str]) -> str:
    """Write ``doc`` atomically; ``expect`` is the sha256 the file must still have (None: must not exist).
    Returns the new sha256."""
    problems = schema.validate(doc)
    if problems:
        raise schema.SchemaError("; ".join(problems))
    data = (json.dumps(doc, ensure_ascii = False, indent = 2) + "\n").encode("utf-8")
    with lock(workdir):
        return _replace(workdir, data, expect)


def _replace(workdir: str, data: bytes, expect: Optional[str]) -> str:
    target = path_of(workdir)
    try:
        with open(target, "rb") as handle:
            current: Optional[str] = _digest(handle.read())
    except FileNotFoundError:
        current = None
    if current != expect:
        raise ConflictError(
            "creative.json changed since it was read (by hand, or by another chat); read it again first"
        )
    fd, tmp = tempfile.mkstemp(dir = workdir, prefix = ".creative.", suffix = ".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return _digest(data)


def init(workdir: str, title: str) -> tuple[dict, str, list[str]]:
    """Make the folders and creative.json where missing. Returns (document, its sha256, what was made)."""
    made = []
    for folder in FOLDERS:
        full = os.path.join(workdir, *folder.split("/"))
        if os.path.islink(full):
            raise schema.SchemaError(f"{folder} is a link; a creative project needs real folders")
        if not os.path.isdir(full):
            os.makedirs(full, exist_ok = True)
            made.append(folder + "/")
    try:
        doc, sha, migrated = read(workdir)
    except FileNotFoundError:
        doc = schema.new_document(title)
        sha = write(workdir, doc, expect = None)
        made.append(schema.FILE)
        return doc, sha, made
    if migrated:
        sha = write(workdir, doc, expect = sha)
        made.append(f"{schema.FILE} (migrated to version {schema.VERSION})")
    return doc, sha, made
