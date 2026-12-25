# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: finds the engineering programs and runs them in the sandbox.

They are the computer's own (installed by the owner), or a folder with a ``bin`` inside
``<apps folder>/engineering``. Every run is offline, in the chat's folder, for every account alike.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Optional

from core.creative.apps import install as apps_install
from core.creative.apps import launch

MAX_OUTPUT = 2_000_000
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


PACKAGES = {"iverilog": "iverilog", "ngspice": "ngspice", "ghdl": "ghdl", "vvp": "iverilog"}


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
                raise EngineeringError(
                    f"stopped after {seconds} seconds: make it shorter, or its steps larger"
                )
            time.sleep(0.05)
        for reader in readers:
            reader.join(5)
        return launched.proc.returncode, b"".join(kept).decode("utf-8", "replace")
    finally:
        launched.close()


def slug(name: Any) -> str:
    return re.sub(r"[^\w-]+", "-", str(name or "").strip()).strip("-")[:60]


def folder(workdir: str, area: str, name: Any, label: str) -> Path:
    """``<area>/<name>`` in the chat's folder, made if missing; refused where a link leads elsewhere."""
    short = slug(name)
    if not short:
        raise EngineeringError(f"{label} needs a short name")
    path = Path(workdir, area, short)
    if Path(os.path.realpath(path)) != path:
        raise EngineeringError(f"{area}/{short} is linked to another place")
    path.mkdir(parents = True, exist_ok = True)
    return path


def write(path: Path, text: str) -> None:
    if path.is_symlink():
        raise EngineeringError(f"{path.name} is linked to another place")
    path.write_text(text, encoding = "utf-8")


def create(path: Path, mode: str = "w"):
    """A new file in place of what was there. A program of the chat may have left a link by that name, and
    the server, unlike the program, could write where it leads."""
    path.unlink(missing_ok = True)
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    descriptor = os.open(path, flags, 0o644)
    if "b" in mode:
        return os.fdopen(descriptor, mode, encoding = None)
    return os.fdopen(descriptor, mode, encoding = "utf-8", newline = "")


def read(path: Path):
    """A file a program left, opened only if it is one: never what a link points to."""
    descriptor = os.open(
        path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise OSError(f"{path.name} is not a file")
    return os.fdopen(descriptor, encoding = "utf-8", errors = "replace")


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
