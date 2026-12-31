#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf on this device: lets the Ganjalf of your network work on files that stay here.

    python3 ganjalf-device.py connect http://192.168.1.10:8888 CODE [--folder PATH]
    python3 ganjalf-device.py              connect again
    python3 ganjalf-device.py allow PATH   let Ganjalf work in another folder
    python3 ganjalf-device.py deny PATH    stop that
    python3 ganjalf-device.py status | log | forget | autostart on|off
    python3 ganjalf-device.py bridge on|off filmcraft [--program PATH] [--port N]

Python 3.9 or later, nothing to install. What it does, and what it cannot do:

* It calls Ganjalf; nothing here listens for connections.
* It reads and changes files in the folders you allowed on this device, and nowhere else. It never
  runs a command: programs and tests run on the Ganjalf computer.
* A link is never followed, and Git hooks and settings are never written: both could lead out of the
  folder, or make a later command of yours run something.
* Every order from Ganjalf is signed with a key that only the two have. The key is made from the code
  you typed and never travels.
* What it replaces or deletes is kept for a week in the trash of its own folder (see `status`).
* The desktop bridge is off until you turn it on for one app (`bridge on filmcraft`). Then Ganjalf may
  start that app here, on a project in an allowed folder, and send it commands. The app is started by
  this program with a key that stays here; each command is checked here too, with every argument:
  only known commands, paths only inside that project and never in its originals (assets/source),
  nothing that removes or resets without your confirmation, and no clicks or keys.

The server imports this file too, so both sides have the same rules for paths.
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import hashlib
import hmac
import http.client
import json
import os
import platform
import queue
import re
import secrets
import shutil
import ssl
import stat
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterator, Optional
from urllib.parse import urlsplit

PROTOCOL = 1
# A higher one makes Ganjalf ask for this file to be fetched again: 1.0 wrote over what the user had just saved.
VERSION = "1.1"

MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_ENTRIES = 60_000
BUNDLE_BYTES = 8 * 1024 * 1024
# More deletions than this in one go need the user's word, see Folder.apply.
MANY_DELETES = 25
TRASH_DAYS = 7
TRASH_BYTES = 1024 * 1024 * 1024  # GANJALF_DEVICE_TRASH_GB
MAX_PATH_CHARS = 1024
IGNORE_FILE = ".ganjalfignore"
# A file on its way out, under a name of its own until what was in it has been looked at (Folder._taken).
ASIDE = ".ganjalf-aside-"
PART = ".ganjalf-part-"
# The scripts Ganjalf runs a command from, there for as long as it runs.
SCRATCH = (".studio_cmd_", "studio_exec_")
# What a browser that was closed in the middle of a write leaves behind (File System Access).
PART_ENDS = (".crswap",)

# Made again by a command where it is needed, or only of use to the machine that made it.
SKIP_DIRS = frozenset(
    "node_modules .venv venv __pycache__ .pytest_cache .mypy_cache .ruff_cache .tox .nox .gradle "
    ".parcel-cache .turbo .next .nuxt .svelte-kit .terraform unsloth-tmp .unsloth_tool_output "
    ".unsloth-packages .cache .npm .unsloth_attachments .ganjalf-copy $RECYCLE.BIN .Trash .Spotlight-V100 .fseventsd".lower().split()
)
# Ganjalf's own marks in the folder of a project are of the machine they are on: never the user's, and never sent.
OWN_MARKS = frozenset({".unsloth_sandbox", ".unsloth_sandbox_remap.json"})
SKIP_FILES = frozenset({".ds_store", "thumbs.db", "desktop.ini"}) | OWN_MARKS
_WINDOWS_NAMES = re.compile(r"^(con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³])(\..*)?$", re.IGNORECASE)
_GIT_SHORT_NAME = re.compile(r"^git~\d+$", re.IGNORECASE)

DIRECTORY = ("d", 0, 0)
# (sha256, size, executable) of a file, DIRECTORY for a folder. Executable is -1 where the system does
# not know such a thing (Windows), and then says nothing about the other side.
Entry = tuple


class Refused(Exception):
    """An operation this device does not do."""


class NoRoom(Exception):
    """What is about to be replaced cannot be kept, so it is not replaced."""

    def __init__(self) -> None:
        super().__init__(NO_ROOM)


# Known to the server too, which shows it on the project's page: change it in both programs (in-browser/folder.ts).
NO_ROOM = "no room to keep the version before: the copies of the last 7 days fill their space"


# --- paths ---------------------------------------------------------------------------------------


def check_path(path: Any, *, writing: bool = False) -> str:
    """``path`` when it names something inside a folder in the one way both sides write it: relative,
    with slashes, without a step back. Refused otherwise."""
    if not isinstance(path, str) or not path or len(path) > MAX_PATH_CHARS:
        raise Refused("not a usable path")
    if path.startswith("/") or "\\" in path:
        raise Refused("the path must be relative")
    parts = path.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise Refused("the path leaves the folder")
        if any(unicodedata.category(char) in ("Cc", "Cf", "Cs") for char in part):
            raise Refused("the path has characters that cannot be seen")
        if len(part.encode("utf-8")) > 255:
            raise Refused("a name in the path is too long")
        if _GIT_SHORT_NAME.match(part):
            raise Refused("the path names .git in another way")
        if os.name == "nt" and (
            _WINDOWS_NAMES.match(part) or part[-1] in " ." or any(c in '<>:"|?*' for c in part)
        ):
            raise Refused("Windows does not allow this name")
    if writing and protected(parts):
        raise Refused("Git hooks and settings, and the ignore list, are only changed by you")
    return path


def protected(parts: list[str]) -> bool:
    """What could make a later command of the user run something: Git's hooks and settings."""
    names = [part.lower().rstrip(" .") for part in parts]
    if names == [IGNORE_FILE]:
        return True
    if ".git" not in names:
        return False
    inside = names[names.index(".git") + 1 :]
    return (
        not inside or "hooks" in inside[:-1] or inside[-1] in ("config", "config.worktree", "hooks")
    )


def _is_link(info: os.stat_result) -> bool:
    if stat.S_ISLNK(info.st_mode):
        return True
    # Junctions and mount points of Windows.
    return bool(getattr(info, "st_file_attributes", 0) & 0x400)


# --- one folder ----------------------------------------------------------------------------------

_BY_DESCRIPTOR = os.name == "posix" and os.open in os.supports_dir_fd
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_BINARY = getattr(os, "O_BINARY", 0)


class _Parent:
    """The directory an entry is in. On POSIX it is held by descriptor, so that nobody can put a link
    in its place between the check and the use."""

    def __init__(self, fd: Optional[int], path: str, name: str):
        self.fd, self.path, self.name = fd, path, name

    def _at(self, name: str) -> tuple[str, dict]:
        if self.fd is not None:
            return name, {"dir_fd": self.fd}
        return os.path.join(self.path, name), {}

    def lstat(self, name: Optional[str] = None) -> Optional[os.stat_result]:
        target, at = self._at(name or self.name)
        try:
            return os.stat(target, follow_symlinks = False, **at)
        except (FileNotFoundError, NotADirectoryError):
            return None

    def open(
        self,
        name: str,
        flags: int,
        mode: int = 0o644,
    ) -> int:
        target, at = self._at(name)
        return os.open(target, flags | _NOFOLLOW | _BINARY, mode, **at)

    def unlink(self, name: str) -> None:
        target, at = self._at(name)
        if os.name == "nt":
            with contextlib.suppress(OSError):
                os.chmod(target, stat.S_IWRITE)  # Git's objects are read-only
        os.unlink(target, **at)

    def rmdir(self, name: str) -> None:
        target, at = self._at(name)
        os.rmdir(target, **at)

    def mkdir(self, name: str) -> None:
        target, at = self._at(name)
        os.mkdir(target, 0o755, **at)

    def replace(self, source: str, name: str) -> None:
        if self.fd is not None:
            os.replace(source, name, src_dir_fd = self.fd, dst_dir_fd = self.fd)
        else:
            target = os.path.join(self.path, name)
            if os.path.exists(target):
                with contextlib.suppress(OSError):
                    os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
            os.replace(os.path.join(self.path, source), target)

    def rename(self, source: str, name: str) -> None:
        old, at = self._at(source)
        new, _ = self._at(name)
        os.rename(old, new, **({"src_dir_fd": self.fd, "dst_dir_fd": self.fd} if at else {}))

    def place(self, source: "_Parent", part: str) -> None:
        """Gives a file its name only when nothing has that name: the system decides, in one step."""
        old, new = source._at(part)[0], self._at(self.name)[0]
        ends = {} if self.fd is None else {"src_dir_fd": source.fd, "dst_dir_fd": self.fd}
        if os.name == "nt":
            os.rename(old, new)  # which on Windows does not replace
            return
        try:
            if os.link in os.supports_follow_symlinks:
                ends["follow_symlinks"] = False
            os.link(old, new, **ends)
        except FileExistsError:
            raise
        except OSError:
            # A disk without hard links (FAT): between the look and the name there is a moment.
            if self.lstat() is not None:
                raise FileExistsError(self.name) from None
            ends.pop("follow_symlinks", None)
            os.rename(old, new, **ends)
            return
        source.unlink(part)

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)


class Folder:
    """A folder whose content is read and changed by relative path, without ever leaving it."""

    def __init__(
        self,
        root: "str | os.PathLike",
        keep: Optional[Callable[[str, bytes], None]] = None,
        guarded: bool = True,
    ):
        self.root = os.path.realpath(root)
        # False only for the server's working copy, where Git needs the settings of the repository.
        self.guarded = guarded
        # Called with the path and content of a file that is about to be replaced or deleted.
        self.keep = keep
        self._hashes: dict[str, tuple] = {}

    # -- reading ----------------------------------------------------------------------------------

    @contextlib.contextmanager
    def _parent(
        self,
        path: str,
        create: bool = False,
    ) -> Iterator[_Parent]:
        *folders, name = path.split("/")
        at = self.root
        fd = None
        if _BY_DESCRIPTOR:
            fd = os.open(at, os.O_RDONLY | os.O_DIRECTORY | _NOFOLLOW)
        here = _Parent(fd, at, name)
        try:
            for folder in folders:
                info = here.lstat(folder)
                if info is None:
                    if not create:
                        raise FileNotFoundError(path)
                    here.mkdir(folder)
                    info = here.lstat(folder)
                if info is None or _is_link(info) or not stat.S_ISDIR(info.st_mode):
                    raise Refused("a folder in the path is a link or a file")
                at = os.path.join(at, folder)
                next_fd = None
                if here.fd is not None:
                    next_fd = os.open(
                        folder, os.O_RDONLY | os.O_DIRECTORY | _NOFOLLOW, dir_fd = here.fd
                    )
                here.close()
                here = _Parent(next_fd, at, name)
            yield here
        finally:
            here.close()

    @contextlib.contextmanager
    def open_file(self, path: str) -> Iterator[Any]:
        check_path(path)
        with self._parent(path) as parent:
            info = parent.lstat()
            if info is None:
                raise FileNotFoundError(path)
            if _is_link(info) or not stat.S_ISREG(info.st_mode):
                raise Refused("not a plain file")
            with os.fdopen(parent.open(parent.name, os.O_RDONLY), "rb") as handle:
                yield handle

    def read(
        self,
        path: str,
        offset: int = 0,
        length: int = -1,
    ) -> bytes:
        with self.open_file(path) as handle:
            handle.seek(offset)
            return handle.read(length)

    def entry(self, path: str) -> Optional[Entry]:
        """What is there now; None for nothing."""
        check_path(path)
        try:
            with self._parent(path) as parent:
                info = parent.lstat()
        except FileNotFoundError:
            return None
        if info is None:
            return None
        if _is_link(info):
            raise Refused("there is a link in its place")
        if stat.S_ISDIR(info.st_mode):
            return DIRECTORY
        if not stat.S_ISREG(info.st_mode):
            raise Refused("there is something else in its place")
        return self._file_entry(path, info)

    def _file_entry(self, path: str, info: os.stat_result) -> Entry:
        stamp = (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino)
        known = self._hashes.get(path)
        # Changed within the clock's grain of the last look: the times cannot tell.
        settled = time.time_ns() - info.st_mtime_ns > 2_000_000_000
        if known is not None and known[0] == stamp and known[2]:
            digest = known[1]
        else:
            total = hashlib.sha256()
            with self.open_file(path) as handle:
                while piece := handle.read(1024 * 1024):
                    total.update(piece)
            digest = total.hexdigest()
            self._hashes[path] = (stamp, digest, settled)
        runs = int(bool(info.st_mode & 0o100)) if os.name == "posix" else -1
        return (digest, info.st_size, runs)

    def scan(self) -> tuple[dict[str, Entry], list[str]]:
        """Every file and folder, and what is left out of it for a reason worth telling."""
        found: dict[str, Entry] = {}
        left_out: list[str] = []
        ignored = self._ignored()
        waiting = [("", self.root)]
        while waiting:
            base, real = waiting.pop()
            try:
                self._recover_in(base, real)
                entries = sorted(os.scandir(real), key = lambda entry: entry.name)
            except OSError as exc:
                if not base:
                    raise
                left_out.append(f"{base} ({exc.strerror or 'not readable'})")
                continue
            for item in entries:
                path = f"{base}/{item.name}" if base else item.name
                try:
                    if item.name.startswith(ASIDE):
                        left_out.append(f"{path} (kept from an interrupted change)")
                        continue
                    if item.name.endswith(PART_ENDS) or item.name.startswith(SCRATCH):
                        continue
                    info = item.stat(follow_symlinks = False)
                    link = _is_link(info)
                    folder = stat.S_ISDIR(info.st_mode) and not link
                    if item.name.lower() in (SKIP_DIRS if folder else SKIP_FILES) or ignored(path):
                        continue
                    if (
                        folder
                        and item.name.lower() == "hooks"
                        and f"/{base.lower()}/".count("/.git/")
                    ):
                        continue  # neither side runs the other's hooks
                    check_path(path)
                    if link:
                        left_out.append(f"{path} (a link)")
                    elif folder:
                        if os.path.lexists(os.path.join(item.path, "CACHEDIR.TAG")):
                            continue
                        found[path] = DIRECTORY
                        waiting.append((path, item.path))
                    elif not stat.S_ISREG(info.st_mode):
                        left_out.append(f"{path} (not a file)")
                    elif info.st_size > MAX_FILE_BYTES:
                        left_out.append(f"{path} (over {MAX_FILE_BYTES // 2**20} MB)")
                    elif item.name.startswith(PART):
                        continue
                    else:
                        # scandir on Windows gives no inode and times of its own: look the same way
                        # entry() does.
                        info = os.lstat(item.path) if os.name == "nt" else info
                        found[path] = self._file_entry(path, info)
                except Refused as exc:
                    left_out.append(f"{path!r} ({exc})")
                except FileNotFoundError:
                    continue  # gone since the listing
                except OSError as exc:
                    left_out.append(f"{path} ({exc.strerror or 'not readable'})")
                if len(found) > MAX_ENTRIES:
                    raise Refused(
                        f"the folder has more than {MAX_ENTRIES} files: choose a smaller one, or "
                        f"leave parts out with {IGNORE_FILE}"
                    )
        self._hashes = {path: known for path, known in self._hashes.items() if path in found}
        return found, left_out

    def _recover_in(self, base: str, real: str) -> None:
        """Gives back their names to files that a crash left aside: until then they would look deleted."""
        for name in [name for name in os.listdir(real) if name.startswith((ASIDE, PART))]:
            if name.startswith(PART):  # half a file of ours
                with contextlib.suppress(OSError):
                    os.unlink(os.path.join(real, name))
                continue
            own = name[len(ASIDE) + 9 :]
            path = f"{base}/{own}" if base else own
            with contextlib.suppress(OSError, Refused, NoRoom), self._parent(path) as parent:
                self._back(parent, name, path)

    def _ignored(self) -> Callable[[str], bool]:
        """The patterns of .ganjalfignore: `name` anywhere, `a/b` from the folder itself."""
        try:
            lines = self.read(IGNORE_FILE, 0, 100_000).decode("utf-8", "replace").splitlines()
        except (OSError, Refused):
            return lambda path: False
        patterns = [
            line.strip().rstrip("/") for line in lines if line.strip() and line.strip()[0] != "#"
        ]

        def ignored(path: str) -> bool:
            name = path.rsplit("/", 1)[-1]
            return any(
                fnmatch.fnmatch(path, pattern.lstrip("/"))
                if "/" in pattern
                else fnmatch.fnmatch(name, pattern)
                for pattern in patterns
            )

        return ignored

    # -- changing ---------------------------------------------------------------------------------

    def _expect(self, path: str, expected: Optional[Entry]) -> Optional[Entry]:
        """Refuses when the file is not what the other side thinks: somebody changed it meanwhile."""
        now = self.entry(path)
        if _same(now, expected):
            return now
        raise Changed(path)

    def _keep(self, path: str, content: bytes) -> None:
        if self.keep is not None:
            self.keep(path, content)

    @staticmethod
    def _content(parent: _Parent, name: str) -> tuple[bytes, os.stat_result]:
        with os.fdopen(parent.open(name, os.O_RDONLY), "rb") as handle:
            content = handle.read()
            return content, os.fstat(handle.fileno())

    @contextlib.contextmanager
    def _taken(
        self, parent: _Parent, path: str, expected: Entry
    ) -> Iterator[tuple[str, os.stat_result]]:
        """Takes a file away from its name and only then looks at what it is.

        To look first and replace afterwards loses what is saved between the two, however short that is: seen with a
        save put exactly there. Taking the name away is one step of the system, so whatever the user saved until then is
        in our hands and is looked at; whatever is saved afterwards is a new file, and nothing is put over it. If it is
        not the expected content it goes back where it was. For that moment the name is missing; after a crash in it,
        the next look puts it back (see _back)."""
        aside = f"{ASIDE}{secrets.token_hex(4)}-{parent.name}"
        if len(aside.encode("utf-8")) > 255:
            raise Refused("the name of the file is too long to replace it safely")
        try:
            parent.rename(parent.name, aside)
        except FileNotFoundError:
            raise Changed(path) from None
        try:
            content, info = self._content(parent, aside)
            if hashlib.sha256(content).hexdigest() != expected[0]:
                raise Changed(path)
            self._keep(path, content)
            yield aside, info
            now = parent.lstat(aside)
            if now is not None:
                if (now.st_size, now.st_mtime_ns) != (info.st_size, info.st_mtime_ns):
                    # A program of the user had it open and went on writing in it.
                    self._keep(path, self._content(parent, aside)[0])
                parent.unlink(aside)
        except BaseException:
            self._back(parent, aside, path)
            raise
        finally:
            self._hashes.pop(path, None)

    def _back(self, parent: _Parent, aside: str, path: str) -> None:
        """Gives a file its name again. If something has the name by now, that is newer: this one is kept."""
        if parent.lstat(aside) is None:
            return
        try:
            parent.place(parent, aside)
        except FileExistsError:
            content, _ = self._content(parent, aside)
            if (
                self.keep is None
                or hashlib.sha256(content).hexdigest()
                != hashlib.sha256(self._content(parent, parent.name)[0]).hexdigest()
            ):
                self._keep(path, content)  # without room for it, it stays beside the other
            parent.unlink(aside)

    def write(
        self, path: str, pieces: Iterator[bytes], entry: Entry, expected: Optional[Entry]
    ) -> None:
        """Puts a file in place whole or not at all, and only over what was expected there."""
        check_path(path, writing = self.guarded)
        digest, size, runs = entry
        if size > MAX_FILE_BYTES:
            raise Refused("the file is too large")
        self._expect(path, expected)
        with self._parent(path, create = True) as parent:
            part = f"{PART}{secrets.token_hex(8)}"
            total, written = hashlib.sha256(), 0
            handle = os.fdopen(parent.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL), "wb")
            try:
                with handle:
                    for piece in pieces:
                        total.update(piece)
                        written += len(piece)
                        if written > size:
                            raise Refused("more came than was announced")
                        handle.write(piece)
                    handle.flush()
                    os.fsync(handle.fileno())
                if total.hexdigest() != digest:
                    raise Changed(path)  # it changed on the way: the next round brings it

                def ready(before: Optional[os.stat_result]) -> None:
                    if os.name == "posix":
                        mode = stat.S_IMODE(before.st_mode) if before else 0o644
                        if runs > 0:
                            mode |= 0o111 & (mode >> 2 | 0o100)  # where it may be read
                        elif runs == 0:
                            mode &= ~0o111
                        target, at = parent._at(part)
                        os.chmod(target, mode, **at)
                    parent.place(parent, part)

                if expected is None:
                    ready(None)
                else:
                    with self._taken(parent, path, expected) as (_, before):
                        ready(before)
            except FileExistsError:
                raise Changed(path) from None  # somebody made it meanwhile
            finally:
                with contextlib.suppress(OSError):
                    parent.unlink(part)
        self._hashes.pop(path, None)

    def make_folder(self, path: str) -> None:
        check_path(path, writing = self.guarded)
        now = self.entry(path)
        if now == DIRECTORY:
            return
        if now is not None:
            raise Changed(path)
        with self._parent(path, create = True) as parent:
            parent.mkdir(parent.name)

    def delete(self, path: str, expected: Optional[Entry]) -> None:
        """A file only when it is the expected one; a folder only when nothing is left in it."""
        check_path(path, writing = self.guarded)
        try:
            now = self.entry(path)
        except FileNotFoundError:
            now = None
        if now is None:
            return
        if not _same(now, expected):
            raise Changed(path)
        with self._parent(path) as parent:
            if now == DIRECTORY:
                with contextlib.suppress(OSError):  # something this side leaves out is still in it
                    parent.rmdir(parent.name)
                return
            with self._taken(parent, path, expected):
                pass

    def move(self, source: str, path: str, expected: Entry) -> None:
        check_path(source, writing = self.guarded)
        check_path(path, writing = self.guarded)
        self._expect(source, expected)
        # On Windows and macOS "Notes" and "notes" are one file: renaming it is no collision.
        if source.casefold() != path.casefold():
            self._expect(path, None)
        keep, self.keep = self.keep, None  # it goes on existing: nothing to keep
        try:
            with self._parent(source) as old, self._parent(path, create = True) as new:
                with self._taken(old, source, expected) as (aside, _):
                    new.place(old, aside)
        except FileExistsError:
            raise Changed(path) from None
        finally:
            self.keep = keep


class Changed(Exception):
    """The file is not what the other side thought it was."""


def _same(now: Optional[Entry], expected: Optional[Entry]) -> bool:
    if now is None or expected is None:
        return now is None and expected is None
    return now[0] == expected[0]


def alike(one: Optional[Entry], other: Optional[Entry]) -> bool:
    """The same content, and the same right to run where both sides know one."""
    return _same(one, other) and (
        one is None or other is None or one[2] == other[2] or min(one[2], other[2]) < 0
    )


def too_many_deletes(deletes: int, known: int) -> bool:
    """A command that went wrong deletes a project; a change deletes some files."""
    return deletes > MANY_DELETES and deletes * 2 > known


# --- messages ------------------------------------------------------------------------------------


def sign(key: bytes, *parts: Any) -> str:
    """An HMAC over the parts, each with its length so that none can run into the next."""
    mac = hmac.new(key, digestmod = hashlib.sha256)
    for part in parts:
        raw = part if isinstance(part, bytes) else str(part).encode("utf-8")
        mac.update(f"{len(raw)}:".encode())
        mac.update(raw)
    return mac.hexdigest()


def derive(key: bytes, *parts: Any) -> bytes:
    return bytes.fromhex(sign(key, "derive", *parts))


def split_code(code: str) -> tuple[str, bytes]:
    """The public name of a pairing and the secret that proves it, from the code the user types."""
    plain = re.sub(r"[^A-Z2-7]", "", code.upper())
    if len(plain) != 32:
        raise ValueError("the code is not complete")
    return plain[:6], plain[6:].encode()


def pack(items: list[tuple[dict, bytes]]) -> bytes:
    """Several files in one message: the length of the list, the list, the contents."""
    head = json.dumps([{**about, "length": len(data)} for about, data in items]).encode("utf-8")
    return b"%08x" % len(head) + head + b"".join(data for _, data in items)


def unpack(raw: bytes) -> list[tuple[dict, bytes]]:
    size = int(raw[:8], 16)
    head = json.loads(raw[8 : 8 + size])
    at, items = 8 + size, []
    for about in head:
        length = int(about["length"])
        if length < 0 or at + length > len(raw):
            raise ValueError("a message is cut short")
        items.append((about, raw[at : at + length]))
        at += length
    return items


# --- this device ---------------------------------------------------------------------------------


def data_dir() -> Path:
    chosen = os.environ.get("GANJALF_DEVICE_HOME")
    if chosen:
        return Path(chosen)
    if os.name == "nt":
        return Path(os.environ.get("APPDATA") or Path.home()) / "ganjalf-device"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ganjalf-device"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "ganjalf-device"


ITALIAN = any(
    (os.environ.get(name) or "").lower().startswith("it")
    for name in ("LC_ALL", "LC_MESSAGES", "LANG")
)
if os.name == "nt" and not ITALIAN:
    with contextlib.suppress(Exception):
        import ctypes
        ITALIAN = (ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0xFF) == 0x10


def say(english: str, italian: str) -> None:
    print(italian if ITALIAN else english, flush = True)


class Config:
    """The link to one Ganjalf and the folders it may use. Readable only by the user."""

    def __init__(self) -> None:
        self.path = data_dir() / "config.json"
        self.values: dict = {"roots": []}
        self.reload()

    def reload(self) -> None:
        """`allow` and `deny` run in another process while this one is connected."""
        with contextlib.suppress(OSError, ValueError):
            self.values = {"roots": [], **json.loads(self.path.read_text(encoding = "utf-8"))}

    def save(self) -> None:
        self.path.parent.mkdir(parents = True, exist_ok = True, mode = 0o700)
        part = self.path.with_suffix(".part")
        descriptor = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding = "utf-8") as handle:
            json.dump(self.values, handle, indent = 1)
        os.replace(part, self.path)

    @property
    def paired(self) -> bool:
        return bool(self.values.get("device") and self.values.get("key"))

    @property
    def key(self) -> bytes:
        return bytes.fromhex(self.values["key"])

    def allow(self, folder: str) -> dict:
        path = os.path.realpath(os.path.expanduser(folder))
        problem = unsuitable(path)
        if problem:
            raise Refused(problem)
        os.makedirs(path, exist_ok = True)
        for root in self.values["roots"]:
            if os.path.normcase(root["path"]) == os.path.normcase(path):
                return root
        # The same folder, allowed again, is the one Ganjalf's projects know.
        name = hashlib.sha256(os.path.normcase(path).encode("utf-8", "surrogateescape")).hexdigest()
        root = {"id": name[:12], "path": path, "name": os.path.basename(path) or path}
        self.values["roots"].append(root)
        self.save()
        return root

    def deny(self, folder: str) -> bool:
        path = os.path.normcase(os.path.realpath(os.path.expanduser(folder)))
        kept = [r for r in self.values["roots"] if os.path.normcase(r["path"]) != path]
        changed = len(kept) != len(self.values["roots"])
        self.values["roots"] = kept
        if changed:
            self.save()
        return changed


def unsuitable(path: str) -> Optional[str]:
    """Why a folder cannot be given to Ganjalf: it would be the whole home or the system."""
    here = os.path.normcase(path)
    home = os.path.normcase(os.path.realpath(Path.home()))
    own = os.path.normcase(os.path.realpath(data_dir()))
    if here == home or (home + os.sep).startswith(here.rstrip(os.sep) + os.sep):
        return "that is your whole home folder, or more: choose a folder inside it"
    if (own + os.sep).startswith(here + os.sep) or (here + os.sep).startswith(own + os.sep):
        return "that folder has this program's own data"
    inside = os.path.relpath(here, home).split(os.sep) if here.startswith(home + os.sep) else []
    if (
        inside
        and inside[0].startswith(".")
        or (inside and inside[0].lower() in ("appdata", "library"))
    ):
        return "that folder has settings and passwords of your programs"
    if os.name == "posix":
        system = (
            "bin",
            "boot",
            "dev",
            "etc",
            "lib",
            "lib64",
            "proc",
            "run",
            "sbin",
            "sys",
            "usr",
            "var",
        )
        first = here.strip("/").split("/")[0]
        if first in system and not here.startswith(("/var/home/", "/run/media/")):
            return "that is a folder of the system"
    elif here.startswith(os.path.normcase(os.environ.get("SystemRoot") or "C:\\Windows")):
        return "that is a folder of the system"
    return None


class Journal:
    """What was done here, one line each, for the user to read; never a file's content."""

    def __init__(self) -> None:
        self.path = data_dir() / "log.jsonl"
        self._lock = threading.Lock()

    def add(self, what: str, **about: Any) -> None:
        line = json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "what": what, **about})
        with self._lock, contextlib.suppress(OSError):
            self.path.parent.mkdir(parents = True, exist_ok = True, mode = 0o700)
            if self.path.exists() and self.path.stat().st_size > 5 * 1024 * 1024:
                os.replace(self.path, self.path.with_suffix(".old.jsonl"))
            with open(self.path, "a", encoding = "utf-8") as handle:
                handle.write(line + "\n")


def trash_bytes() -> int:
    try:
        return int(float(os.environ.get("GANJALF_DEVICE_TRASH_GB") or 0) * 2**30) or TRASH_BYTES
    except ValueError:
        return TRASH_BYTES


class Trash:
    """The files Ganjalf replaced or deleted, as they were, for a week."""

    def __init__(self) -> None:
        self.path = data_dir() / "trash"
        self._cleaned = 0.0
        self._used = 0

    def keeper(self, root: dict) -> Callable[[str, bytes], None]:
        def keep(path: str, content: bytes) -> None:
            if "/.git/" in f"/{path}":
                return  # Git keeps its own history
            self._clean()
            if self._used + len(content) > trash_bytes():
                self._cleaned = 0.0  # the user may make room: look again the next time
                raise NoRoom
            day, at = time.strftime("%Y-%m-%d"), f"{time.strftime('%H%M%S')}-{secrets.token_hex(2)}"
            target = self.path / day / root["id"] / at / path
            target.parent.mkdir(parents = True, exist_ok = True, mode = 0o700)
            target.write_bytes(content)
            self._used += len(content)

        return keep

    def _clean(self) -> None:
        """A copy goes after a week and never before: when they fill their space, nothing more is replaced."""
        if time.monotonic() - self._cleaned < 3600 and self._cleaned:
            return
        self._cleaned, self._used = time.monotonic(), 0
        with contextlib.suppress(OSError):
            oldest = time.strftime("%Y-%m-%d", time.localtime(time.time() - TRASH_DAYS * 86400))
            for day in [day for day in self.path.iterdir() if day.is_dir()]:
                if day.name < oldest:
                    shutil.rmtree(day, ignore_errors = True)
                else:
                    self._used += sum(f.stat().st_size for f in day.rglob("*") if f.is_file())


class LinkError(Exception):
    """Ganjalf could not be reached, or did not answer as it should."""


class Unknown(LinkError):
    """Ganjalf does not know this device (any more)."""


class Client:
    """Signed requests to Ganjalf. One connection for each thread."""

    def __init__(
        self,
        server: str,
        fingerprint: Optional[str] = None,
    ):
        parts = urlsplit(server if "//" in server else f"http://{server}")
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise LinkError("the address must look like http://192.168.1.10:8888")
        self.scheme, self.host = parts.scheme, parts.hostname
        self.port = parts.port or (443 if parts.scheme == "https" else 80)
        self.fingerprint = re.sub(r"[^0-9a-f]", "", (fingerprint or "").lower())
        self.session: Optional[str] = None
        self.key = b""
        self._counter = 0
        self._lock = threading.Lock()
        self._local = threading.local()

    def _connect(self, timeout: float) -> http.client.HTTPConnection:
        if self.scheme == "http":
            return http.client.HTTPConnection(self.host, self.port, timeout = timeout)
        context = ssl.create_default_context()
        if self.fingerprint:
            # A certificate of one's own is known by its fingerprint, not by who signed it.
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
        connection = http.client.HTTPSConnection(
            self.host, self.port, timeout = timeout, context = context
        )
        connection.connect()
        if self.fingerprint:
            seen = hashlib.sha256(connection.sock.getpeercert(binary_form = True)).hexdigest()
            if not hmac.compare_digest(seen, self.fingerprint):
                connection.close()
                raise LinkError("the server's certificate is not the one of the pairing")
        return connection

    def request(
        self,
        path: str,
        body: bytes,
        headers: Optional[dict] = None,
        timeout: float = 60,
    ) -> tuple[int, dict, bytes]:
        for fresh in (False, True):
            connection = None if fresh else getattr(self._local, "connection", None)
            reused = connection is not None
            try:
                if connection is None:
                    connection = self._connect(timeout)
                if connection.sock is not None:
                    connection.sock.settimeout(timeout)
                connection.request(
                    "POST",
                    path,
                    body = body,
                    headers = {"Content-Type": "application/octet-stream", **(headers or {})},
                )
                response = connection.getresponse()
                raw = response.read()
                self._local.connection = connection
                return response.status, {k.lower(): v for k, v in response.getheaders()}, raw
            except ssl.SSLCertVerificationError as exc:
                raise LinkError(
                    f"the server's certificate cannot be checked: {exc.reason}"
                ) from exc
            except (OSError, http.client.HTTPException) as exc:
                self._local.connection = None
                with contextlib.suppress(Exception):
                    connection.close()
                # Only a connection that was closed while idle is worth an immediate second try.
                idle = isinstance(
                    exc, (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError)
                )
                if not (reused and idle):
                    raise LinkError(str(exc) or type(exc).__name__) from exc
        raise LinkError("not reachable")

    def call(self, path: str, about: dict) -> dict:
        status, _, raw = self.request(path, json.dumps(about).encode("utf-8"))
        try:
            answer = json.loads(raw)
        except ValueError:
            answer = {}
        if status in (401, 403, 404):
            raise Unknown(str(answer.get("detail") or f"answer {status}"))
        if status != 200:
            raise LinkError(str(answer.get("detail") or f"answer {status}"))
        return answer

    def signed(
        self,
        path: str,
        body: bytes,
        timeout: float = 60,
    ) -> bytes:
        """A request of the session; the answer is only believed when Ganjalf signed it for this very
        request."""
        with self._lock:
            self._counter += 1
            counter = self._counter
        session, key = self.session, self.key
        status, headers, raw = self.request(
            path,
            body,
            {
                "X-Ganjalf-Session": str(session),
                "X-Ganjalf-Counter": str(counter),
                "X-Ganjalf-Sign": sign(key, "ask", path, session, counter, body),
            },
            timeout,
        )
        if status == 401:
            raise Unknown("the session ended")
        expected = sign(key, "answer", path, session, counter, status, raw)
        if not hmac.compare_digest(headers.get("x-ganjalf-sign", ""), expected):
            raise LinkError("an answer was not signed by Ganjalf")
        if status != 200:
            raise LinkError(raw[:300].decode("utf-8", "replace"))
        return raw


class Device:
    """Keeps the link and does what Ganjalf asks, one thing after the other."""

    def __init__(self, config: Config, client: Client):
        self.config, self.client = config, client
        self.journal, self.trash = Journal(), Trash()
        self.stop = threading.Event()
        self._folders: dict[tuple, Folder] = {}
        self._told: dict[tuple, tuple[str, dict]] = {}
        self._work: "queue.Queue[dict]" = queue.Queue()
        self._roots_seen = ""
        self.bridge = Bridge(config, self.journal)

    # -- the link ---------------------------------------------------------------------------------

    def hello(self) -> None:
        name = self.config.values["device"]
        challenge = self.client.call("/api/devices/link/challenge", {"device": name})["challenge"]
        about = json.dumps(
            {
                "platform": platform.system(),
                "version": VERSION,
                "protocol": PROTOCOL,
                "roots": self.roots(),
                "bridge": self.bridge.enabled(),
            }
        )
        key = self.config.key
        answer = self.client.call(
            "/api/devices/link/hello",
            {
                "device": name,
                "challenge": challenge,
                "about": about,
                "sign": sign(key, "hello", name, challenge, about),
            },
        )
        session = str(answer.get("session"))
        if not hmac.compare_digest(
            str(answer.get("sign")), sign(key, "welcome", name, challenge, session)
        ):
            raise LinkError("this is not the Ganjalf the device was paired with")
        self.client.session = session
        self.client.key = derive(key, "session", challenge, session)
        self._told.clear()

    def roots(self) -> list[dict]:
        self.config.reload()
        return [
            {
                "id": root["id"],
                "name": root["name"],
                "path": root["path"],
                "there": os.path.isdir(root["path"]),
            }
            for root in self.config.values["roots"]
        ]

    def run(self) -> None:
        threading.Thread(target = self._worker, daemon = True).start()
        wait, linked = 1.0, False
        while not self.stop.is_set():
            try:
                self.hello()
                wait = 1.0
                if not linked:
                    linked = True
                    say(
                        "Connected. Leave this window open.",
                        "Collegato. Lascia aperta questa finestra.",
                    )
                    self.journal.add("connected")
                while not self.stop.is_set():
                    roots = json.dumps({"roots": self.roots(), "bridge": self.bridge.enabled()})
                    news = {} if roots == self._roots_seen else json.loads(roots)
                    raw = self.client.signed(
                        "/api/devices/link/poll", json.dumps(news).encode("utf-8"), timeout = 40
                    )
                    self._roots_seen = roots
                    for order in json.loads(raw)["orders"]:
                        self._work.put(order)
            except Unknown as exc:
                self._roots_seen = ""
                if str(exc) != "the session ended":
                    say(
                        f"Ganjalf does not accept this device: {exc}. If you removed it, run "
                        "`forget` and connect it again.",
                        f"Ganjalf non accetta questo dispositivo: {exc}. Se lo hai rimosso, usa "
                        "`forget` e collegalo di nuovo.",
                    )
                    wait = 30.0
            except (LinkError, ValueError, KeyError) as exc:
                self._roots_seen = ""
                if linked or wait <= 1.0:
                    say(f"Not connected ({exc}). Trying again.", f"Non collegato ({exc}). Riprovo.")
                    self.journal.add("disconnected", why = str(exc)[:200])
                linked = False
            self.stop.wait(wait)
            wait = min(wait * 2, 15.0)

    def _worker(self) -> None:
        while not self.stop.is_set():
            order = self._work.get()
            try:
                answer = self.obey(order)
                body = (
                    answer if isinstance(answer, bytes) else pack([({"ok": True, **answer}, b"")])
                )
            except (Refused, Changed, OSError, ValueError, KeyError, TypeError) as exc:
                said = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
                body = pack([({"ok": False, "error": said[:500] or type(exc).__name__}, b"")])
                self.journal.add("refused", order = str(order.get("do")), why = said[:200])
            except LinkError:
                continue  # the order is lost with the link; Ganjalf notices and asks again
            with contextlib.suppress(LinkError):
                self.client.signed(f"/api/devices/link/result/{order.get('id')}", body, timeout = 120)

    # -- the orders -------------------------------------------------------------------------------

    def folder(self, order: dict) -> Folder:
        """The folder an order is about: one of the allowed ones, or a folder in it."""
        self.config.reload()  # a folder that is no longer allowed is closed at once
        root = next((r for r in self.config.values["roots"] if r["id"] == order.get("root")), None)
        if root is None:
            raise Refused("that folder is not allowed on this device")
        inside = order.get("folder") or ""
        key = (root["id"], inside)
        if key not in self._folders:
            outer = Folder(root["path"])
            if inside and outer.entry(inside) != DIRECTORY:
                raise Refused("the folder is not there")
            path = os.path.join(root["path"], *inside.split("/")) if inside else root["path"]
            self._folders[key] = Folder(path, self.trash.keeper(root))
        folder = self._folders[key]
        if not os.path.isdir(folder.root) or os.path.realpath(folder.root) != folder.root:
            self._folders.pop(key)
            raise Refused("the folder is not there")
        return folder

    def obey(self, order: dict) -> "dict | bytes":
        do = {
            "look": self.look,
            "send": self.send,
            "change": self.change,
            "folders": self.folders,
            "create": self.create,
            "app": self.app,
        }.get(str(order.get("do")))
        if do is None:
            raise Refused("this version does not know that order")
        return do(order)

    def look(self, order: dict) -> bytes:
        """What is in the folder: everything, or what changed since the answer named by ``since``."""
        folder = self.folder(order)
        found, left_out = folder.scan()
        key = (order.get("root"), order.get("folder") or "")
        mark, known = self._told.get(key, ("", {}))
        news = secrets.token_hex(6)
        self._told[key] = (news, found)
        about: dict = {
            "ok": True,
            "mark": news,
            "leftOut": left_out[:50],
            "leftOutCount": len(left_out),
        }
        if order.get("since") and order.get("since") == mark:
            changed = {path: entry for path, entry in found.items() if known.get(path) != entry}
            about["gone"] = [path for path in known if path not in found]
        else:
            changed, about["whole"] = found, True
        return pack([(about, json.dumps(changed).encode("utf-8"))])

    def send(self, order: dict) -> bytes:
        """Files, or a piece of a large one."""
        folder, items, room = self.folder(order), [], BUNDLE_BYTES
        for path, offset, length in order["files"]:
            data = folder.read(path, int(offset), min(int(length), room))
            items.append(({"path": path, "offset": int(offset)}, data))
            room -= len(data)
            if room <= 0:
                break
        self.journal.add("read", files = [path for path, _, _ in order["files"]][:20])
        return pack([({"ok": True}, b""), *items])

    def change(self, order: dict) -> dict:
        """Writes, moves and deletes, in the given order. Each says for itself how it ended: the rest
        goes on, so that one file somebody has just changed does not hold back the others."""
        folder = self.folder(order)
        steps = order["steps"]
        deletes = sum(step["do"] == "delete" and step.get("was", [""])[0] != "d" for step in steps)
        if too_many_deletes(deletes, int(order.get("known") or 0)) and not order.get("confirmed"):
            raise Refused("so many deletions need the user's confirmation")
        ends: list[str] = []
        done: list[str] = []
        ready: dict[int, bytes] = {}
        for number, step in enumerate(steps):
            path = step["path"]
            was = tuple(step["was"]) if step.get("was") else None
            try:
                if step["do"] == "write":
                    pieces = self._pieces(order["id"], steps, number, ready)
                    folder.write(path, pieces, tuple(step["new"]), was)
                elif step["do"] == "folder":
                    folder.make_folder(path)
                elif step["do"] == "delete":
                    folder.delete(path, was)
                elif step["do"] == "move":
                    folder.move(step["from"], path, was)
                else:
                    raise Refused("unknown step")
                ends.append("ok")
                done.append(f"{step['do']} {path}")
            except Changed:
                ends.append("changed")
            except Refused as exc:
                ends.append(f"refused: {exc}")
            except NoRoom as exc:
                ends.append(f"failed: {exc}")
            except OSError as exc:
                ends.append(f"failed: {exc.strerror or type(exc).__name__}")
        # The next look tells everything again: this device made changes of its own.
        self.journal.add(
            "changed", root = order.get("root"), folder = order.get("folder"), steps = done[:200]
        )
        return {"ends": ends}

    def _pieces(self, order: str, steps: list, number: int, ready: dict) -> Iterator[bytes]:
        """The content of one file. Small files that follow come with it, to save the trips."""
        size = int(steps[number]["new"][1])
        if number in ready:
            yield ready.pop(number)
            return
        wanted, room = [], BUNDLE_BYTES
        if size <= BUNDLE_BYTES:
            for later in range(number, len(steps)):
                if steps[later]["do"] != "write" or int(steps[later]["new"][1]) > room:
                    break
                wanted.append([later, 0, int(steps[later]["new"][1])])
                room -= int(steps[later]["new"][1])
            for about, data in self._fetch(order, wanted):
                ready[int(about["step"])] = data
            yield ready.pop(number, b"")
            return
        for offset in range(0, size, BUNDLE_BYTES):
            for _, data in self._fetch(order, [[number, offset, BUNDLE_BYTES]]):
                yield data

    def _fetch(self, order: str, wanted: list) -> list[tuple[dict, bytes]]:
        raw = self.client.signed(
            f"/api/devices/link/content/{order}", json.dumps(wanted).encode("utf-8"), timeout = 120
        )
        return unpack(raw)

    def folders(self, order: dict) -> dict:
        """The folders in an allowed one, to choose from."""
        folder = self.folder(order)
        names = []
        for item in os.scandir(folder.root):
            with contextlib.suppress(OSError, Refused):
                info = item.stat(follow_symlinks = False)
                if stat.S_ISDIR(info.st_mode) and not _is_link(info):
                    check_path(item.name)
                    if item.name.lower() not in SKIP_DIRS and not item.name.startswith("."):
                        names.append(item.name)
        return {"folders": sorted(names, key = str.lower)[:2000]}

    def app(self, order: dict) -> "dict | bytes":
        """The desktop bridge: a command for a creative app, on a project in an allowed folder."""
        return self.bridge.order(order, self.folder(order).root)

    def create(self, order: dict) -> dict:
        """A new folder in an allowed one; an existing one is taken as it is."""
        name = check_path(order.get("name"), writing = True)
        folder = self.folder(order)
        fresh = folder.entry(name) is None
        folder.make_folder(name)
        self.journal.add("created folder", path = os.path.join(folder.root, name))
        return {"created": fresh}


# --- the desktop bridge --------------------------------------------------------------------------

# What a creative app on this desktop may be asked through the bridge. The server imports these
# tables (core/creative/apps/commands.py), so both sides judge a command by the same rules.
BRIDGE_APPS = {
    "filmcraft": {
        "port": 9886,
        "programs": ("filmcraft", "filmcraft.exe", "FilmCraft.exe"),
        "token_env": "FILMCRAFT_CONTROL_TOKEN",
    },
}
# Only these: engine commands go through the classifier below, and no click, drag or key, which would
# reach any menu or dialog without it.
BRIDGE_METHODS = frozenset(
    {
        "app.start",
        "app.status",
        "app.stop",
        "engine.execute",
        "engine.commands",
        "ui.inspect",
        "ui.screenshot",
    }
)
ORIGINALS = "assets/source"
FILMCRAFT_COMMANDS = {
    "read": frozenset(
        {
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
            "timeline.slipPreview",
            "clip.audioPeak",
            "effects.list",
            "export.presets.get",
            "prefs.get",
        }
    ),
    "edit": frozenset(
        {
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
            "clip.fillFrame",
        }
    ),
    "write": frozenset(
        {
            "file.save",
            "file.saveAs",
            "file.saveCopy",
            "file.exportOtio",
            "lumetri.exportCube",
            "file.exportFrame",
        }
    ),
    "export": frozenset({"file.exportMedia"}),
    "destructive": frozenset(
        {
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
        }
    ),
}
# Arguments that name files; others are checked when they are unmistakably a path.
BRIDGE_PATH_KEYS = frozenset(
    {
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
)
# Words for people, never paths, whatever characters they hold.
BRIDGE_TEXT_KEYS = frozenset(
    {"text", "name", "label", "title", "caption", "speaker", "query", "description"}
)
BRIDGE_WRITE_KINDS = frozenset({"write", "export"})
# A path key that, for one command, takes one of a few words and no path: file.exportFrame's target is
# the source or the program monitor. Only these exact words pass as they are; anything else is a path.
BRIDGE_WORDS = {"file.exportFrame": {"target": frozenset({"source", "program"})}}


def is_word(command: str, key: Optional[str], text: str) -> bool:
    return text in BRIDGE_WORDS.get(command, {}).get(key or "", ())


MAX_SCREENSHOT_BYTES = 20 * 1024 * 1024


def command_kind(table: dict, command: str) -> str:
    for kind, ids in table.items():
        if command in ids:
            return kind
    return "unknown"


def looks_like_path(value: str) -> bool:
    """Outside the path arguments: only what is unmistakably a path (absolute, home, a drive, '..')."""
    parts = value.replace("\\", "/").split("/")
    return (
        os.path.isabs(value)
        or value.startswith("~")
        or ".." in parts
        or (len(value) > 2 and value[1] == ":" and value[2] in "/\\")
    )


def _strings(value: Any, key: Optional[str] = None) -> Iterator[tuple[Optional[str], str]]:
    if isinstance(value, str):
        yield key, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(v, str(k))
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v, key)


def _replace_strings(
    value: Any,
    swap: Callable[[Optional[str], str], str],
    key: Optional[str] = None,
) -> Any:
    if isinstance(value, str):
        return swap(key, value)
    if isinstance(value, dict):
        return {k: _replace_strings(v, swap, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace_strings(v, swap, key) for v in value]
    return value


def _within_root(path: str, root: str) -> bool:
    root = os.path.normcase(os.path.realpath(root))
    real = os.path.normcase(os.path.realpath(path))
    return real == root or real.startswith(root.rstrip(os.sep) + os.sep)


def bridge_path(project: str, rel: str, *, writing: bool) -> str:
    """The desktop path of a path of the project, written relative as the server sends it. Refused when
    it leaves the project, goes through a link out of it, or (writing) lands in the originals."""
    check_path(rel, writing = writing)
    full = os.path.join(project, *rel.split("/"))
    if not _within_root(full, project):
        raise Refused(f"{rel} leads out of the project")
    if writing and (
        rel == ORIGINALS
        or rel.startswith(ORIGINALS + "/")
        or _within_root(full, os.path.join(project, *ORIGINALS.split("/")))
    ):
        raise Refused(f"{rel} is one of the user's originals; nothing is written there")
    if writing:
        # The app writes the file; its folder in the project may not be there yet on this side.
        os.makedirs(os.path.dirname(full), exist_ok = True)
        if not _within_root(full, project):
            raise Refused(f"{rel} leads out of the project")
    return full


def installed_by_ganjalf(app: str) -> Optional[str]:
    """The app as Ganjalf installs it on this computer (core/creative/apps/install.py, apps_root): its
    newest version. This program stands alone, so the folder rule is repeated here."""
    override = (os.environ.get("GANJALF_APPS_HOME") or "").strip()
    if override:
        root = Path(override).expanduser()
    elif os.name == "nt":
        root = (
            Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
            / "Ganjalf"
            / "apps"
        )
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support" / "Ganjalf" / "apps"
    else:
        root = (
            Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
            / "ganjalf"
            / "apps"
        )

    def version(folder: Path) -> tuple:
        return tuple(int(part) if part.isdigit() else 0 for part in folder.name.split("."))

    with contextlib.suppress(OSError):
        for folder in sorted((root / app).iterdir(), key = version, reverse = True):
            for name in BRIDGE_APPS[app]["programs"]:
                found = next((p for p in folder.rglob(name) if p.is_file()), None)
                if found is not None:
                    return str(found)
    return None


class Bridge:
    """The apps this program started for Ganjalf, and the commands it passes them."""

    def __init__(self, config: Config, journal: "Journal") -> None:
        self.config, self.journal = config, journal
        self.running: dict[str, dict] = {}
        self._seen: "dict[str, None]" = {}

    def enabled(self) -> list[str]:
        self.config.reload()
        return sorted(
            app
            for app, entry in (self.config.values.get("bridge") or {}).items()
            if isinstance(entry, dict) and entry.get("on") and app in BRIDGE_APPS
        )

    def _entry(self, app: str) -> dict:
        self.config.reload()
        entry = (self.config.values.get("bridge") or {}).get(app)
        if app not in BRIDGE_APPS:
            raise Refused(f"the bridge does not know the app {app!r}")
        if not isinstance(entry, dict) or not entry.get("on"):
            raise Refused(
                f"the desktop bridge for {app} is off on this device (`bridge on {app}` turns it on)"
            )
        return entry

    def order(self, order: dict, project: str) -> "dict | bytes":
        app = str(order.get("app") or "")
        entry = self._entry(app)
        number = str(order.get("id") or "")
        if not number or number in self._seen:
            raise Refused("this order was already carried out")
        self._seen[number] = None
        while len(self._seen) > 2000:
            self._seen.pop(next(iter(self._seen)))
        method = str(order.get("method") or "")
        if method not in BRIDGE_METHODS:
            raise Refused(f"the bridge does not pass {method!r}")
        if method == "app.start":
            return self.start(app, entry, project, order.get("project"))
        if method == "app.status":
            return self.status(app, project)
        if method == "app.stop":
            return self.stop(app)
        run = self.running.get(app)
        same = run is not None and (
            os.path.normcase(os.path.realpath(project))
            == os.path.normcase(os.path.realpath(run["root"]))
        )
        if run is None or run["proc"].poll() is not None or not same:
            raise Refused(
                f"{app} is not running here on this project; start it through Ganjalf first"
            )
        params = order.get("params") if isinstance(order.get("params"), dict) else {}
        if method == "engine.execute":
            command = str(order.get("command") or "")
            kind = command_kind(FILMCRAFT_COMMANDS, command)
            if kind == "unknown":
                raise Refused(f"{command} is not a command the bridge knows")
            if kind == "destructive" and order.get("confirmed") is not True:
                raise Refused(f"{command} removes or resets something; it needs your confirmation")
            params = self._paths(
                project, params, writing = kind in BRIDGE_WRITE_KINDS, command = command
            )
            self.journal.add("app command", app = app, command = command, kind = kind)
            reply = self.control(
                run,
                "engine.execute",
                {"command": command, "params": params},
                timeout = 3600 if kind == "export" else 120,
            )
            return {"result": reply}
        if method == "ui.screenshot":
            rel = str(params.get("path") or "qc/desktop.png")
            if not rel.lower().endswith(".png"):
                raise Refused("a screenshot is a .png file")
            target = bridge_path(project, rel, writing = True)
            os.makedirs(os.path.dirname(target), exist_ok = True)
            self.control(run, "ui.screenshot", {"path": target}, timeout = 60)
            size = os.path.getsize(target)
            # It is in the project here in any case; the bytes travel too when they are not too many, for a
            # Ganjalf that does not see this folder.
            data = b""
            if size <= MAX_SCREENSHOT_BYTES:
                with open(target, "rb") as handle:
                    data = handle.read(MAX_SCREENSHOT_BYTES + 1)
            return pack([({"ok": True, "path": rel, "bytes": size, "sent": bool(data)}, data)])
        reply = self.control(run, method, {}, timeout = 60)
        return {"result": reply}

    def _paths(
        self,
        project: str,
        params: dict,
        *,
        writing: bool,
        command: str = "",
    ) -> dict:
        def swap(key: Optional[str], text: str) -> str:
            if key in BRIDGE_TEXT_KEYS or is_word(command, key, text):
                return text
            if key in BRIDGE_PATH_KEYS:
                return bridge_path(project, text, writing = writing)
            if looks_like_path(text):
                raise Refused(f"{text!r} is a path outside the project")
            return text

        return _replace_strings(params, swap)

    def control(
        self,
        run: dict,
        method: str,
        params: dict,
        timeout: float = 120,
    ) -> Any:
        """One request on the app's loopback control channel, with the key only this program has."""
        import socket

        request = {"id": 1, "token": run["token"], "method": method, "params": params}
        with socket.create_connection(("127.0.0.1", run["port"]), timeout = 10) as sock:
            sock.settimeout(timeout)
            sock.sendall((json.dumps(request) + "\n").encode("utf-8"))
            data = b""
            while not data.endswith(b"\n"):
                chunk = sock.recv(65536)
                if not chunk:
                    break
                data += chunk
                if len(data) > 64 * 1024 * 1024:
                    raise Refused("the app's answer is too large")
        try:
            reply = json.loads(data.decode("utf-8"))
        except ValueError:
            raise Refused("the app gave an answer that cannot be read") from None
        if not reply.get("ok"):
            raise Refused(f"{run['app']}: {str(reply.get('error') or 'refused')[:300]}")
        return reply.get("result")

    def start(self, app: str, entry: dict, project: str, given: Any) -> dict:
        import socket
        import subprocess

        run = self.running.get(app)
        if run is not None and run["proc"].poll() is None:
            raise Refused(f"{app} is already running for Ganjalf; stop it first")
        program = (
            entry.get("program")
            or next(
                (found for name in BRIDGE_APPS[app]["programs"] if (found := shutil.which(name))),
                None,
            )
            or installed_by_ganjalf(app)
        )
        if not program or not os.path.isfile(program):
            raise Refused(
                f"{app} is not installed here (`bridge on {app} --program PATH` names it)"
            )
        port = int(entry.get("port") or BRIDGE_APPS[app]["port"])
        with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), timeout = 1):
            raise Refused(
                f"something already listens on port {port}; close it or pick another port"
            )
        argv = [program, "--control", str(port), "--no-recover"]
        project_file = None
        if given:
            if not str(given).lower().endswith(".fcproj"):
                raise Refused("the project to open must be a .fcproj file")
            project_file = bridge_path(project, str(given), writing = False)
            argv.append(project_file)
        token = secrets.token_hex(32)
        env = {**os.environ, BRIDGE_APPS[app]["token_env"]: token}
        proc = subprocess.Popen(
            argv,
            cwd = project,
            env = env,
            stdin = subprocess.DEVNULL,
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
        )
        run = {
            "app": app,
            "proc": proc,
            "port": port,
            "token": token,
            "root": project,
            "project": str(given or ""),
        }
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise Refused(f"{app} ended at start (exit {proc.returncode})")
            try:
                self.control(run, "ui.inspect", {}, timeout = 10)
                break
            except (OSError, Refused):
                time.sleep(0.5)
        else:
            proc.terminate()
            raise Refused(f"{app} did not open its control channel within a minute")
        self.running[app] = run
        self.journal.add("app started", app = app, project = run["project"])
        return {"started": True, "project": run["project"]}

    def status(self, app: str, project: str) -> dict:
        run = self.running.get(app)
        alive = run is not None and run["proc"].poll() is None
        sha = None
        with contextlib.suppress(OSError):
            with open(os.path.join(project, "creative.json"), "rb") as handle:
                sha = hashlib.sha256(handle.read()).hexdigest()
        here = alive and os.path.normcase(os.path.realpath(run["root"])) == os.path.normcase(
            os.path.realpath(project)
        )
        return {
            "running": alive,
            "thisProject": bool(here),
            "project": run["project"] if here else None,
            "creativeSha256": sha,
        }

    def stop(self, app: str) -> dict:
        run = self.running.pop(app, None)
        if run is None or run["proc"].poll() is not None:
            return {"stopped": False}
        with contextlib.suppress(OSError, Refused):
            # Quits without the save prompt; unsaved changes stay in the app's recovery journal.
            self.control(run, "app.quit", {}, timeout = 20)
        with contextlib.suppress(Exception):
            run["proc"].wait(timeout = 20)
        if run["proc"].poll() is None:
            run["proc"].terminate()
        self.journal.add("app stopped", app = app)
        return {"stopped": True}


# --- commands ------------------------------------------------------------------------------------


def connect(
    config: Config, server: str, code: str, folders: list[str], fingerprint: str, name: str
) -> None:
    try:
        public, secret = split_code(code)
    except ValueError:
        raise LinkError("the code has 32 letters and digits: copy it from Ganjalf whole") from None
    client = Client(server, fingerprint)
    nonce = secrets.token_hex(16)
    name = (name or platform.node() or "Device")[:60]
    system = platform.system()
    answer = client.call(
        "/api/devices/link/pair",
        {
            "pairing": public,
            "nonce": nonce,
            "name": name,
            "platform": system,
            "sign": sign(secret, "pair", public, nonce, name, system),
        },
    )
    device, theirs = str(answer.get("device")), str(answer.get("nonce"))
    if not hmac.compare_digest(
        str(answer.get("sign")), sign(secret, "paired", public, nonce, theirs, device)
    ):
        raise LinkError("the answer does not come from the Ganjalf that made the code")
    config.values.update(
        server = f"{client.scheme}://{client.host}:{client.port}",
        fingerprint = client.fingerprint,
        device = device,
        name = name,
        key = derive(secret, "device", device, nonce, theirs).hex(),
    )
    config.save()
    say(f"Paired as “{name}”.", f"Dispositivo associato come “{name}”.")


def ask_folder() -> str:
    default = str(Path.home() / "Ganjalf")
    if not sys.stdin or not sys.stdin.isatty():
        return default
    say(
        "Which folder may Ganjalf work in? Only this one, until you allow another.",
        "In quale cartella può lavorare Ganjalf? Solo in questa, finché non ne autorizzi un'altra.",
    )
    return input(f"[{default}] ").strip() or default


def autostart(on: bool) -> None:
    """Starts this program when the user signs in, the plain way of each system."""
    script, python = os.path.realpath(__file__), sys.executable
    if os.name == "nt":
        place = Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/Startup"
        target = place / "ganjalf-device.cmd"
        quiet = python.replace("python.exe", "pythonw.exe")
        text = f'@start "" "{quiet if os.path.exists(quiet) else python}" "{script}"\r\n'
    elif sys.platform == "darwin":
        target = Path.home() / "Library/LaunchAgents/studio.ganjalf.device.plist"
        from xml.sax.saxutils import escape
        text = (
            '<?xml version="1.0" encoding="UTF-8"?>\n<plist version="1.0"><dict>'
            "<key>Label</key><string>studio.ganjalf.device</string><key>RunAtLoad</key><true/>"
            f"<key>ProgramArguments</key><array><string>{escape(python)}</string>"
            f"<string>{escape(script)}</string></array></dict></plist>\n"
        )
    else:
        target = Path.home() / ".config/autostart/ganjalf-device.desktop"
        text = (
            "[Desktop Entry]\nType=Application\nName=Ganjalf device\n"
            f'Exec="{python}" "{script}"\nX-GNOME-Autostart-enabled=true\n'
        )
    if on:
        target.parent.mkdir(parents = True, exist_ok = True)
        target.write_text(text, encoding = "utf-8")
    else:
        target.unlink(missing_ok = True)
    say(
        f"Start at sign-in: {'on' if on else 'off'} ({target})",
        f"Avvio all'accesso: {'attivo' if on else 'spento'} ({target})",
    )


def show_status(config: Config) -> None:
    values = config.values
    if not config.paired:
        say("Not connected to a Ganjalf yet.", "Non ancora collegato a un Ganjalf.")
    else:
        say(
            f"Ganjalf: {values['server']}, as “{values['name']}”",
            f"Ganjalf: {values['server']}, come “{values['name']}”",
        )
    say("Folders Ganjalf may use:", "Cartelle che Ganjalf può usare:")
    for root in values["roots"]:
        print(f"  {root['path']}")
    bridge = {
        app: entry for app, entry in (values.get("bridge") or {}).items() if isinstance(entry, dict)
    }
    on = [app for app, entry in bridge.items() if entry.get("on")]
    say(
        f"Desktop bridge: {', '.join(on) if on else 'off'}",
        f"Ponte desktop: {', '.join(on) if on else 'spento'}",
    )
    say(f"Log: {Journal().path}", f"Registro: {Journal().path}")
    say(f"Trash: {Trash().path}", f"Cestino: {Trash().path}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog = "ganjalf-device", description = __doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest = "command")
    pair = commands.add_parser("connect", help = "pair with a Ganjalf and connect")
    pair.add_argument("server")
    pair.add_argument("code")
    pair.add_argument("--folder", action = "append", default = [], help = "a folder Ganjalf may use")
    pair.add_argument("--fingerprint", default = "", help = "SHA-256 of the server's own certificate")
    pair.add_argument("--name", default = "", help = "how this device is called in Ganjalf")
    for name, text in (
        ("allow", "let Ganjalf use a folder"),
        ("deny", "stop Ganjalf using a folder"),
    ):
        commands.add_parser(name, help = text).add_argument("folder")
    commands.add_parser("status", help = "the link and the folders")
    commands.add_parser("log", help = "what was done here lately")
    commands.add_parser("forget", help = "forget the Ganjalf and the folders; files stay")
    commands.add_parser("autostart", help = "start at sign-in").add_argument(
        "state", choices = ["on", "off"]
    )
    bridge = commands.add_parser(
        "bridge", help = "let Ganjalf drive a creative app here (off by default)"
    )
    bridge.add_argument("state", choices = ["on", "off"])
    bridge.add_argument("app", choices = sorted(BRIDGE_APPS))
    bridge.add_argument("--program", default = "", help = "the app's program, when it is not on PATH")
    bridge.add_argument("--port", type = int, default = 0, help = "its local control port")
    options = parser.parse_args(argv)
    config = Config()
    try:
        if options.command == "connect":
            connect(
                config,
                options.server,
                options.code,
                options.folder,
                options.fingerprint,
                options.name,
            )
            for folder in options.folder or ([] if config.values["roots"] else [ask_folder()]):
                root = config.allow(folder)
                say(f"Ganjalf may use {root['path']}", f"Ganjalf può usare {root['path']}")
        elif options.command == "allow":
            root = config.allow(options.folder)
            say(f"Ganjalf may use {root['path']}", f"Ganjalf può usare {root['path']}")
            return 0
        elif options.command == "deny":
            found = config.deny(options.folder)
            say(
                "Done." if found else "That folder was not allowed.",
                "Fatto." if found else "Quella cartella non era autorizzata.",
            )
            return 0 if found else 1
        elif options.command == "status":
            show_status(config)
            return 0
        elif options.command == "bridge":
            entries = config.values.setdefault("bridge", {})
            if options.state == "off":
                entries.pop(options.app, None)
            else:
                program = (
                    os.path.realpath(os.path.expanduser(options.program)) if options.program else ""
                )
                if program and not os.path.isfile(program):
                    raise Refused(f"{options.program} is not a file")
                entries[options.app] = {
                    "on": True,
                    "program": program,
                    "port": options.port or BRIDGE_APPS[options.app]["port"],
                }
            config.save()
            say(
                f"Desktop bridge for {options.app}: {options.state}",
                f"Ponte desktop per {options.app}: {'acceso' if options.state == 'on' else 'spento'}",
            )
            return 0
        elif options.command == "log":
            with contextlib.suppress(OSError):
                print(
                    "".join(Journal().path.read_text(encoding = "utf-8").splitlines(True)[-50:]),
                    end = "",
                )
            return 0
        elif options.command == "forget":
            config.path.unlink(missing_ok = True)
            say("Forgotten. Your files are where they were.", "Fatto. I tuoi file sono dove erano.")
            return 0
        elif options.command == "autostart":
            autostart(options.state == "on")
            return 0
        if not config.paired:
            parser.print_help()
            say(
                "\nIn Ganjalf, open Settings > Devices and follow “Add a device”.",
                "\nIn Ganjalf apri Impostazioni > Dispositivi e segui “Aggiungi un dispositivo”.",
            )
            return 1
        device = Device(config, Client(config.values["server"], config.values.get("fingerprint")))
        show_status(config)
        device.run()
    except (LinkError, Refused) as exc:
        say(f"Error: {exc}", f"Errore: {exc}")
        return 1
    except KeyboardInterrupt:
        say("Disconnected.", "Scollegato.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
