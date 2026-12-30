# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: finds the engineering programs and runs them in the sandbox.

They are the computer's own (installed by the owner), or a folder with a ``bin`` inside
``<apps folder>/engineering``. Every run is offline, in the chat's folder, for every account alike.
"""

from __future__ import annotations

import contextlib
import fnmatch
import os
import re
import secrets
import shutil
import stat
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

from core.creative.apps import install as apps_install
from core.creative.apps import launch

MAX_OUTPUT = 2_000_000
_MOST_TEXT = 25_000_000  # more than a library may be, or its end would go unchecked
_SYSTEM = ("/usr/local/bin", "/usr/bin", "/bin")


class EngineeringError(Exception):
    """Said to the model as it is."""


def _own() -> list[Path]:
    root = Path(apps_install.apps_root(), "engineering")
    try:
        return sorted(p.resolve() for p in root.iterdir() if (p / "bin").is_dir())
    except OSError:
        return []


def find(name: str) -> Optional[tuple[str, tuple[str, ...]]]:
    """The program and the folders it needs to read, or None. Never one from the chat's folder."""
    for folder in _own():
        found = shutil.which(name, path = str(folder / "bin"))
        if found:
            return found, (str(folder),)
    system = os.pathsep.join(_SYSTEM) if os.name != "nt" else None
    found = shutil.which(name, path = system)
    return (found, ()) if found else None


def need(name: str, label: str) -> tuple[str, tuple[str, ...]]:
    found = find(name)
    if found is None:
        raise EngineeringError(
            f"{label} is not installed on this computer; its owner can install it (on Fedora and "
            f"Nobara: sudo dnf install {PACKAGES.get(name, name)})"
        )
    return found


PACKAGES = {
    "kicad-cli": "kicad",
    "iverilog": "iverilog",
    "ngspice": "ngspice",
    "ghdl": "ghdl",
    "vvp": "iverilog",
}


class OutOfTime(EngineeringError):
    """``said``: what the program had said by then."""

    def __init__(self, seconds: int, said: str) -> None:
        super().__init__(f"stopped after {seconds} seconds: make it shorter, or its steps larger")
        self.said = said


def run(
    argv: list[str],
    workdir: str,
    *,
    app: str,
    read_only: tuple[str, ...] = (),
    seconds: int,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[int, str]:
    """(exit code, everything it said). Stops at the time limit and with the user's stop button."""
    if os.name == "nt":
        raise EngineeringError(
            "the simulators are not connected on Windows yet, only on Linux and macOS"
        )
    launched = launch.start(
        argv, workdir, app = app, read_only = read_only, timeout = seconds, offline = True
    )
    kept: list[bytes] = []

    def read(stream) -> None:
        # Drained to the end, or a chatty program blocks; only the beginning is kept.
        size = 0
        while block := stream.read1(65536):
            if size < MAX_OUTPUT:
                kept.append(block)
                size += len(block)

    readers = [
        threading.Thread(target = read, args = (stream,), daemon = True)
        for stream in (launched.proc.stdout, launched.proc.stderr)
    ]
    try:
        launched.proc.stdin.close()
        for reader in readers:
            reader.start()
        until = time.monotonic() + seconds
        while launched.proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                raise EngineeringError("stopped")
            if time.monotonic() > until:
                launched.close()
                for reader in readers:
                    reader.join(5)
                raise OutOfTime(seconds, b"".join(kept).decode("utf-8", "replace"))
            time.sleep(0.05)
        for reader in readers:
            reader.join(5)
        return launched.proc.returncode, b"".join(kept).decode("utf-8", "replace")
    finally:
        launched.close()


def slug(name: Any) -> str:
    return re.sub(r"[^\w-]+", "-", str(name or "").strip()).strip("-")[:60]


# The chat's own programs may still be running, and can put a link in place of a folder between a check and
# a write. They are confined and the server is not, so it holds every folder open from the root down, never
# through a link, and names files relative to that. Windows has no such calls, and runs no simulator.
_HELD = os.name != "nt" and {os.open, os.mkdir, os.unlink, os.rename} <= os.supports_dir_fd
_FOLDER = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)


def _enter(held: int, name: str) -> int:
    """The folder ``name`` of a held one, which is let go."""
    try:
        return os.open(name, _FOLDER | getattr(os, "O_PATH", 0), dir_fd = held)
    finally:
        os.close(held)


@contextlib.contextmanager
def _hold(folder: Path) -> Iterator[Optional[int]]:
    """A descriptor of ``folder``, a path without links in it; None where the system cannot hold one."""
    if not _HELD:
        yield None
        return
    held = os.open(folder.anchor, _FOLDER | getattr(os, "O_PATH", 0))
    for name in folder.parts[1:]:
        held = _enter(held, name)
    try:
        yield held
    finally:
        os.close(held)


def _named(path: Path, name: str, held: Optional[int]) -> Any:
    return path.with_name(name) if held is None else name


def _make(parent: Path, *names: str) -> Path:
    """The folders ``names``, one in the other, made if missing; refused where one is a link."""
    path = parent.joinpath(*names)
    if not _HELD:
        if Path(os.path.realpath(path)) != path:
            raise EngineeringError(f"{'/'.join(names)} is linked to another place")
        path.mkdir(parents = True, exist_ok = True)
        return path
    with _hold(parent) as first:
        held = os.dup(first)
    for name in names:
        try:
            os.mkdir(name, dir_fd = held)
        except FileExistsError:
            pass
        except OSError:
            os.close(held)
            raise
        try:
            held = _enter(held, name)
        except OSError as exc:
            raise EngineeringError(f"{'/'.join(names)} is linked to another place") from exc
    os.close(held)
    return path


def folder(workdir: str, area: str, name: Any, label: str) -> Path:
    """``<area>/<name>`` in the chat's folder, made if missing; refused where a link leads elsewhere."""
    short = slug(name)
    if not short:
        raise EngineeringError(f"{label} needs a short name")
    return _make(Path(workdir), area, short)


def subfolder(directory: Path, name: str) -> Path:
    return _make(directory, name)


def write(path: Path, text: str) -> None:
    with create(path) as handle:
        handle.write(text)


@contextlib.contextmanager
def create(path: Path, mode: str = "w") -> Iterator[Any]:
    """A new file that takes the place of what had its name once it is whole. Never written through a link,
    soft or hard: the name is given to another file."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    text = {} if "b" in mode else {"newline": ""}
    with _hold(path.parent) as held:
        final = _named(path, path.name, held)
        part = _named(path, f".{secrets.token_hex(8)}.part", held)
        descriptor = os.open(part, flags, 0o644, dir_fd = held)
        try:
            with os.fdopen(
                descriptor, mode, encoding = None if "b" in mode else "utf-8", **text
            ) as handle:
                yield handle
            os.replace(part, final, src_dir_fd = held, dst_dir_fd = held)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(part, dir_fd = held)
            raise


def read(path: Path):
    """A file a program left, opened only if it is one: never what a link points to."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with _hold(path.parent) as held:
        descriptor = os.open(_named(path, path.name, held), flags, dir_fd = held)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise OSError(f"{path.name} is not a file")
    return os.fdopen(descriptor, encoding = "utf-8", errors = "replace")


def read_text(path: Path) -> Optional[str]:
    """What a saved file says, or None when there is none, or a link."""
    try:
        with read(path) as handle:
            return handle.read(_MOST_TEXT)
    except OSError:
        return None


def remove(directory: Path, *patterns: str) -> None:
    """The files of the folder with these names."""
    with _hold(directory) as held:
        if held is None:
            names = os.listdir(directory)
        else:
            inside = os.open(".", _FOLDER, dir_fd = held)
            try:
                names = os.listdir(inside)
            finally:
                os.close(inside)
        for name in names:
            if any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns):
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(_named(directory / name, name, held), dir_fd = held)


def guarded(work) -> dict:
    """The answer of ``work``, or its refusal in words."""
    try:
        return work()
    except EngineeringError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - a fault here is the caller's answer, not a crash
        from core.inference.os_sandbox import SandboxUnavailableError

        if isinstance(exc, SandboxUnavailableError):
            return {"ok": False, "error": f"the sandbox cannot start here: {exc}"}
        if isinstance(exc, (OSError, subprocess.SubprocessError, ValueError)):
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        raise
