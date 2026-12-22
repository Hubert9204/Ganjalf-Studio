# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: installs build123d and its hardware library beside the creative apps, outside every project.

Every package is pinned with its SHA-256 (requirements.lock.txt) and taken only as a wheel, so nothing
is built or run while installing. They go in a folder of their own: Ganjalf's environment is untouched.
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

from ..apps import install as apps_install

APP = "build123d"
VERSION = "0.13.0"
LOCK = Path(__file__).with_name("requirements.lock.txt")
_TIMEOUT = 1800
_HOSTS = {
    ("linux", "x86_64"),
    ("linux", "aarch64"),
    ("windows", "x86_64"),
    ("darwin", "universal"),
}


def _identity() -> dict:
    """What an install must match: some of the packages fit only one Python version."""
    return {
        "app": APP,
        "version": VERSION,
        "lockSha256": hashlib.sha256(LOCK.read_bytes()).hexdigest(),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
    }


def folder() -> str:
    return os.path.join(apps_install.apps_root(), APP, VERSION)


def site() -> str:
    return os.path.join(folder(), "site")


def supported() -> Optional[str]:
    """None where it can be installed, else why not."""
    if apps_install.host() not in _HOSTS:
        return f"build123d has no build for {' '.join(apps_install.host())}"
    if not (3, 12) <= sys.version_info[:2] <= (3, 14):
        return "build123d needs Ganjalf to run on Python 3.12, 3.13 or 3.14"
    return None


def installed() -> Optional[dict]:
    try:
        found = json.loads(Path(folder(), apps_install.MANIFEST).read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(found, dict) or any(found.get(k) != v for k, v in _identity().items()):
        return None
    return found if os.path.isdir(os.path.join(site(), "build123d")) else None


def command(target: str) -> list[str]:
    try:
        from utils.mlx_repair import _uv_executable
        uv = _uv_executable()
    except Exception:  # noqa: BLE001 - pip does it too
        uv = shutil.which("uv")
    if uv:
        # copy: the files are made read-only later, which must not reach uv's shared cache.
        start = [uv, "pip", "install", "--python", sys.executable, "--link-mode", "copy"]
        start.append("--compile-bytecode")
    else:
        start = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-input",
            "--disable-pip-version-check",
        ]
    return [
        *start,
        "--target",
        target,
        "--require-hashes",
        "--only-binary",
        ":all:",
        "-r",
        str(LOCK),
    ]


def install(run: Callable[..., Any] = subprocess.run) -> dict:
    reason = supported()
    if reason:
        raise apps_install.InstallError(reason)
    done = installed()
    if done is not None:
        return done
    parent = os.path.dirname(folder())
    os.makedirs(parent, exist_ok = True)
    work = tempfile.mkdtemp(prefix = f".{APP}-", dir = parent)
    try:
        target = os.path.join(work, "site")
        try:
            result = run(
                command(target),
                stdout = subprocess.PIPE,
                stderr = subprocess.STDOUT,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = _TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            raise apps_install.InstallError("the download took too long; try again") from None
        if result.returncode != 0:
            raise apps_install.InstallError(f"not installed: {str(result.stdout)[-600:].strip()}")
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
