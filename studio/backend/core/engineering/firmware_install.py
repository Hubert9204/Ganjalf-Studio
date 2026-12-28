# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: installs PlatformIO with what an Arduino board needs, beside the creative apps, outside every project.

PlatformIO comes from PyPI, every package pinned with its SHA-256 (firmware.lock.txt) and taken only as a wheel. The
compiler, the Arduino core and the build program come from PlatformIO's own registry at the versions written here, and
PlatformIO checks them against the registry's SHA-256. That second step runs code that came with it, so it runs in the
sandbox: it can write only in the folder being made.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

from core.creative.apps import install as apps_install

APP = "platformio"
VERSION = "6.2.0"
LOCK = Path(__file__).with_name("firmware.lock.txt")
PLATFORM = "platformio/atmelavr@5.3.0"
TOOLS = (
    "platformio/toolchain-atmelavr@~1.70300.0",
    "platformio/framework-arduino-avr@~5.4.0",
    "platformio/tool-scons@~4.41101.0",
)
_TIMEOUT = 1800
_HOSTS = {("linux", "x86_64"), ("linux", "aarch64"), ("darwin", "universal")}


def _identity() -> dict:
    return {
        "app": APP,
        "version": VERSION,
        "lockSha256": hashlib.sha256(LOCK.read_bytes()).hexdigest(),
        "packages": [PLATFORM, *TOOLS],
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
    }


def folder() -> str:
    return os.path.join(apps_install.apps_root(), APP, VERSION)


def supported() -> Optional[str]:
    """None where it can be installed, else why not."""
    if apps_install.host() not in _HOSTS:
        return (
            f"firmware cannot be built here yet: not connected on {' '.join(apps_install.host())}"
        )
    if sys.version_info[:2] < (3, 12):
        return "PlatformIO needs Ganjalf to run on Python 3.12 or newer"
    return None


def installed() -> Optional[dict]:
    try:
        found = json.loads(Path(folder(), apps_install.MANIFEST).read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(found, dict) or any(found.get(k) != v for k, v in _identity().items()):
        return None
    return found if os.path.isdir(os.path.join(folder(), "platforms", "atmelavr")) else None


def command(top: str, state: str, *arguments: str) -> list[str]:
    """PlatformIO with its programs in ``top`` and everything it writes about itself in ``state``. It locks a folder
    with a file beside it, and beside ``top`` nothing can be written: it is given links to them, made in ``state``."""
    linked = os.path.join(state, "top")
    settings = {
        "PYTHONPATH": os.path.join(top, "site"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PLATFORMIO_CORE_DIR": state,
        "PLATFORMIO_PLATFORMS_DIR": os.path.join(linked, "platforms"),
        "PLATFORMIO_PACKAGES_DIR": os.path.join(linked, "packages"),
        "PLATFORMIO_SETTING_ENABLE_TELEMETRY": "no",
        "PLATFORMIO_SETTING_CHECK_PLATFORMIO_INTERVAL": "9999",
        "PLATFORMIO_NO_ANSI": "true",
        "CI": "1",  # no invitations, no questions
    }
    return [
        "/bin/sh",
        "-c",
        'mkdir -p "$1" && ln -sfn "$2/platforms" "$1/platforms" && ln -sfn "$2/packages" "$1/packages" '
        '&& shift 2 && exec "$@"',
        "sh",
        linked,
        top,
        "/usr/bin/env",
        *(f"{k}={v}" for k, v in settings.items()),
        sys.executable,
        "-m",
        "platformio",
        *arguments,
    ]


def _site(target: str, run: Callable[..., Any]) -> None:
    from core.creative.cad import install as cad_install

    argv = cad_install.command(target)
    argv[-1] = str(LOCK)
    try:
        done = run(
            argv,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = _TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise apps_install.InstallError("the download took too long; try again") from None
    if done.returncode != 0:
        raise apps_install.InstallError(f"not installed: {str(done.stdout)[-600:].strip()}")


def _packages(work: str) -> None:
    from core.creative.apps import launch

    state = os.path.join(work, "state")
    for name in ("platforms", "packages", "state"):
        os.makedirs(os.path.join(work, name), exist_ok = True)
    argv = command(work, state, "pkg", "install", "-g", "-p", PLATFORM)
    for tool in TOOLS:
        argv += ["-t", tool]
    code, out, err = launch.run(argv, work, app = APP, timeout = _TIMEOUT)
    if code != 0:
        raise apps_install.InstallError(f"not installed: {(out + err)[-600:].strip()}")
    for name in ("state", ".ganjalf"):
        shutil.rmtree(os.path.join(work, name), ignore_errors = True)


def install(
    run: Callable[..., Any] = subprocess.run, packages: Callable[[str], None] = _packages
) -> dict:
    reason = supported()
    if reason:
        raise apps_install.InstallError(reason)
    done = installed()
    if done is not None:
        return done
    parent = os.path.dirname(folder())
    os.makedirs(parent, exist_ok = True)
    work = os.path.realpath(tempfile.mkdtemp(prefix = f".{APP}-", dir = parent))
    try:
        _site(os.path.join(work, "site"), run)
        packages(work)
        if not os.path.isdir(os.path.join(work, "platforms", "atmelavr")):
            raise apps_install.InstallError("not installed: PlatformIO left no compiler behind")
        manifest = _identity()
        Path(work, apps_install.MANIFEST).write_text(
            json.dumps(manifest, indent = 2), encoding = "utf-8"
        )
        apps_install._read_only(work)
        if os.path.isdir(folder()):  # another version's or an unfinished one, ours either way
            shutil.rmtree(folder())
        os.replace(work, folder())
        return manifest
    finally:
        shutil.rmtree(work, ignore_errors = True)
