# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the user's originals (``assets/source`` of a creative project) are never written by an agent
or by an app that Ganjalf starts.

Two walls, because tools write in two ways:

* in this process (``edit_file``, ``edit_media``): ``refusal(path)`` refuses any path that is, or leads
  into, an originals folder: by its real path (symlinks and ``..`` resolved, case folded where the file
  system folds it), and any other name of an original's data (a hard link). It holds in every permission
  mode, Full access included, and for every creative project, not only the chat's own.
* in a sandbox (``terminal``, ``python``, the apps): ``sandbox_read_only_paths(workdir)`` lists the
  originals folders under the workdir, which every OS sandbox mounts read-only after the writable
  workdir (``core/inference/os_sandbox.py``). Before that, ``audit`` refuses a folder that would let a
  write through anyway: the folder or a folder above it as a link, a link or a junction inside it, a file
  with another name somewhere (a hard link), or a pipe or a device.

Which folders are creative projects comes from the database (``storage/creative_db.py``), so that
deleting creative.json does not lift the protection; a folder with a creative.json at its top counts too,
so that protection does not depend on the database being readable.
"""

from __future__ import annotations

import os
import stat
import threading
import time
from typing import Iterable, Optional

SOURCE = "assets/source"
_CACHE_SECONDS = 2.0
_lock = threading.Lock()
_cache: dict[str, object] = {"at": 0.0, "workdirs": ()}


class SourceUnsafeError(RuntimeError):
    """The originals folder is laid out so that a read-only mount would not keep it read-only."""


def _real(path: str) -> str:
    return os.path.normcase(os.path.realpath(path))


def _within(path: str, root: str) -> bool:
    root = root.rstrip("\\/") or root
    return path == root or path.startswith(root + os.sep)


def forget_cache() -> None:
    with _lock:
        _cache["at"] = 0.0


def creative_workdirs() -> tuple[str, ...]:
    """Real paths of every registered creative project, cached for a moment."""
    with _lock:
        if time.monotonic() - float(_cache["at"]) < _CACHE_SECONDS:
            return _cache["workdirs"]  # type: ignore[return-value]
    try:
        from storage import creative_db
        found = tuple(dict.fromkeys(_real(path) for path in creative_db.workdirs()))
    except Exception:  # noqa: BLE001 - a broken database must not break every tool; creative.json still counts
        found = ()
    with _lock:
        _cache["at"], _cache["workdirs"] = time.monotonic(), found
    return found


def is_creative(workdir: str) -> bool:
    try:
        real = _real(workdir)
    except (OSError, ValueError):
        return False
    from .schema import FILE
    return real in creative_workdirs() or os.path.isfile(os.path.join(workdir, FILE))


def _roots_near(path: str) -> list[str]:
    """Creative project folders that contain ``path`` or lie under it."""
    roots = list(creative_workdirs())
    # A creative.json above the path marks a creative project even without the database.
    from .schema import FILE

    probe = path
    for _ in range(64):
        if os.path.isfile(os.path.join(probe, FILE)):
            roots.append(_real(probe))
            break
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    return list(dict.fromkeys(roots))


def source_root(workdir: str) -> str:
    """Where the originals of the project in ``workdir`` are, as written (not resolved)."""
    return os.path.join(workdir, *SOURCE.split("/"))


def _source_inodes(root: str) -> set[tuple[int, int]]:
    found: set[tuple[int, int]] = set()
    for base, dirs, files in os.walk(root, followlinks = False):
        for name in files:
            try:
                st = os.lstat(os.path.join(base, name))
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                found.add((st.st_dev, st.st_ino))
    return found


def _existing_ancestors(path: str) -> set[tuple[int, int]]:
    """(device, inode) of the folders that hold ``path``: those that exist, up to the root."""
    found: set[tuple[int, int]] = set()
    probe = os.path.abspath(path)
    for _ in range(256):
        try:
            st = os.stat(probe)
            if stat.S_ISDIR(st.st_mode) and st.st_ino:
                found.add((st.st_dev, st.st_ino))
        except OSError:
            pass
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    return found


def protected_root_of(path: str) -> Optional[str]:
    """The originals folder ``path`` is in, or whose data it reaches through a hard link; None if neither."""
    if not path:
        return None
    try:
        real = _real(path)
    except (OSError, ValueError):
        return None
    lexical = os.path.normcase(os.path.abspath(path))
    ancestors = _existing_ancestors(path)
    for project in _roots_near(real):
        src = os.path.normcase(source_root(project))
        src_real = _real(src)
        if _within(real, src_real) or _within(real, src) or _within(lexical, src):
            return src_real
        # Another spelling of the same folder (case, a Windows short name, a second mount): by identity.
        try:
            folder = os.stat(src)
        except OSError:
            continue
        if (folder.st_dev, folder.st_ino) in ancestors:
            return src_real
    try:
        st = os.stat(path)
    except OSError:
        return None
    if stat.S_ISREG(st.st_mode) and st.st_nlink > 1:
        for project in _roots_near(real) or creative_workdirs():
            src = source_root(project)
            if os.path.isdir(src) and (st.st_dev, st.st_ino) in _source_inodes(src):
                return _real(src)
    return None


def refusal(path: str) -> Optional[str]:
    """The tool result for a write into the originals, or None when the write may go ahead."""
    root = protected_root_of(path)
    if root is None:
        return None
    return (
        f"Error: not written. '{os.path.basename(path) or path}' is one of the user's originals "
        f"(the {SOURCE} folder of a Creative Studio project), which no agent or app may change. "
        "Write your version under assets/generated/ or renders/ instead, and keep the original as it is."
    )


def audit(workdir: str) -> list[str]:
    """What would let a write reach the originals of the project in ``workdir`` despite a read-only mount."""
    problems: list[str] = []
    top = os.path.realpath(workdir)
    probe = top
    for part in SOURCE.split("/"):
        probe = os.path.join(probe, part)
        if os.path.islink(probe) or _is_junction(probe):
            problems.append(f"{os.path.relpath(probe, top)} is a link; it must be a real folder")
            return problems
    src = source_root(top)
    if not os.path.exists(src):
        return problems
    if not os.path.isdir(src):
        problems.append(f"{SOURCE} is not a folder")
        return problems
    for base, dirs, files in os.walk(src, followlinks = False):
        for name in [*dirs, *files]:
            full = os.path.join(base, name)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            rel = os.path.relpath(full, top).replace(os.sep, "/")
            if stat.S_ISLNK(st.st_mode) or _is_junction(full):
                problems.append(f"{rel} is a link; copy the real file in instead")
            elif stat.S_ISREG(st.st_mode) and st.st_nlink > 1:
                problems.append(
                    f"{rel} has another name on this disk (a hard link); copy it in instead"
                )
            elif not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
                problems.append(f"{rel} is not a regular file")
    return problems


def _is_junction(path: str) -> bool:
    try:
        return bool(getattr(os.lstat(path), "st_file_attributes", 0) & 0x400)
    except OSError:
        return False


def source_roots_under(workdir: str) -> list[str]:
    """Originals folders of the creative projects at, above or below ``workdir`` that a sandbox there sees."""
    try:
        real = _real(workdir)
    except (OSError, ValueError):
        return []
    found = []
    for project in _roots_near(real):
        src = source_root(project)
        if _within(_real(src), real) or _within(src, real):
            found.append(src)
    return found


def related_to_creative(workdir: str) -> bool:
    """A launch in ``workdir`` could reach some originals: it is in, above or below a creative project."""
    try:
        real = _real(workdir)
    except (OSError, ValueError):
        return False
    return any(_within(real, project) or _within(project, real) for project in _roots_near(real))


def sandbox_read_only_paths(workdir: str) -> tuple[str, ...]:
    """Folders a sandbox in ``workdir`` must mount read-only, made if missing so that the mount is always
    there. Raises SourceUnsafeError when one is laid out so that read-only would not hold."""
    out = []
    for src in source_roots_under(workdir):
        project = os.path.dirname(os.path.dirname(src))
        problems = audit(project)
        if problems:
            raise SourceUnsafeError(
                "the originals of this Creative Studio project are not safe to protect: "
                + "; ".join(problems)
            )
        os.makedirs(src, exist_ok = True)
        out.append(os.path.realpath(src))
    return tuple(dict.fromkeys(out))


def lock_files(paths: Iterable[str]) -> None:
    """Read-only permission bits on originals: a second wall where no sandbox runs (another project's
    Full access); not the protection itself, which an owner can always lift."""
    for path in paths:
        try:
            mode = stat.S_IMODE(os.lstat(path).st_mode)
            os.chmod(path, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        except OSError:
            pass
