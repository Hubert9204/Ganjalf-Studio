# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: creative apps that Ganjalf installs itself, pinned to a version and its SHA-256.

The download is checked against the hash written here (taken from the release's SHA256SUMS.txt), unpacked
without letting any entry leave its folder, and kept outside every project and outside Ganjalf's own
state: the sandbox mounts it read-only for the app, so no agent can change the program it runs.
Updating means a new pin here, tested first; nothing updates by itself.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import stat
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from typing import Optional

PINNED = {
    "filmcraft": {
        "version": "0.21.1",
        "tested": ">=0.21.0,<0.22.0",
        "assets": {
            ("linux", "x86_64"): (
                "filmcraft-0.21.1-linux-x86_64.tar.gz",
                "899e882e0b09ecbb7f3903b3babc61e774fb9c517074e3f0c47afb1b91b9a172",
            ),
            ("linux", "aarch64"): (
                "filmcraft-0.21.1-linux-aarch64.tar.gz",
                "1d4904136260dc566dc7335a7d7f2c101ba52f455aca1e43f45c2651dc296432",
            ),
            ("windows", "x86_64"): (
                "filmcraft-0.21.1-windows-x64-portable.zip",
                "f30e9b77f48a443ad7a226b2a61e7eae12cb72a7cfa242213a768f46f6a14890",
            ),
            ("windows", "aarch64"): (
                "filmcraft-0.21.1-windows-arm64-portable.zip",
                "2b9a8466bf4b1710b3a3729a2426036050f550fac41f2a0481790a37a314484d",
            ),
            ("darwin", "universal"): (
                "filmcraft-cli-0.21.1-macos-universal.zip",
                "97580c16a9ec5f45ca2748fd5d59d689317f947a4776b17a7e236401db877b75",
            ),
        },
        "url": "https://github.com/storytold/filmcraft/releases/download/v{version}/{name}",
        "cli": ("filmcraft-cli", "filmcraft-cli.exe"),
    },
}
MANIFEST = "ganjalf-app.json"


class InstallError(RuntimeError):
    pass


def apps_root() -> str:
    """GANJALF_APPS_HOME, else a per-user folder outside Ganjalf's state and outside every project."""
    override = (os.environ.get("GANJALF_APPS_HOME") or "").strip()
    if override:
        return os.path.realpath(os.path.expanduser(override))
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local")
        return os.path.join(base, "Ganjalf", "apps")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/Ganjalf/apps")
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(base, "ganjalf", "apps")


def host() -> tuple[str, str]:
    system = sys.platform if sys.platform in ("win32", "darwin") else "linux"
    system = {"win32": "windows"}.get(system, system)
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "x64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    return system, ("universal" if system == "darwin" else machine)


def folder(app: str, version: Optional[str] = None) -> str:
    return os.path.join(apps_root(), app, version or PINNED[app]["version"])


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_cli(app: str, top: str) -> Optional[str]:
    names = PINNED[app]["cli"]
    for base, _dirs, files in os.walk(top):
        for name in files:
            if name in names:
                return os.path.join(base, name)
    return None


def installed(app: str) -> Optional[dict]:
    """The installed pinned version's manifest, or None."""
    path = os.path.join(folder(app), MANIFEST)
    try:
        with open(path, encoding = "utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError):
        return None
    cli = os.path.join(folder(app), manifest.get("cli", ""))
    return manifest if os.path.isfile(cli) else None


def verify(app: str) -> dict:
    """Read the installed CLI again and compare it with the hash recorded at install."""
    manifest = installed(app)
    if manifest is None:
        return {"app": app, "installed": False}
    cli = os.path.join(folder(app), manifest["cli"])
    now = _sha256(cli)
    return {
        "app": app,
        "installed": True,
        "cli": cli,
        "sha256": now,
        "intact": now == manifest["cliSha256"],
    }


def _safe_extract(archive: str, target: str) -> None:
    root = os.path.realpath(target)

    def inside(name: str) -> bool:
        full = os.path.realpath(os.path.join(root, name))
        return full == root or full.startswith(root + os.sep)

    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if not inside(info.filename):
                    raise InstallError(
                        f"the archive has an entry outside its folder: {info.filename}"
                    )
            zf.extractall(root)
    else:
        with tarfile.open(archive) as tf:
            if hasattr(tarfile, "data_filter"):
                # Refuses absolute names, links that leave the folder, devices; keeps safe modes.
                try:
                    tf.extractall(root, filter = "data")
                except tarfile.FilterError as exc:
                    raise InstallError(
                        f"the archive has an entry Ganjalf does not unpack: {exc}"
                    ) from None
                return
            for member in tf.getmembers():
                if (
                    not inside(member.name)
                    or member.islnk()
                    or member.isdev()
                    or (
                        member.issym()
                        and not inside(os.path.join(os.path.dirname(member.name), member.linkname))
                    )
                ):
                    raise InstallError(
                        f"the archive has an entry Ganjalf does not unpack: {member.name}"
                    )
            tf.extractall(root)


def _read_only(top: str) -> None:
    for base, dirs, files in os.walk(top):
        for name in files:
            full = os.path.join(base, name)
            mode = stat.S_IMODE(os.lstat(full).st_mode)
            os.chmod(full, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def install(app: str, *, archive: Optional[str] = None) -> dict:
    """Download (or take ``archive``), check the SHA-256, unpack, record. Returns the manifest."""
    if app not in PINNED:
        raise InstallError(f"Ganjalf does not install {app}")
    pin = PINNED[app]
    key = host()
    if key not in pin["assets"]:
        raise InstallError(f"{app} {pin['version']} has no build for {key[0]} {key[1]}")
    name, expected = pin["assets"][key]
    done = installed(app)
    if done is not None:
        return done
    os.makedirs(os.path.join(apps_root(), app), exist_ok = True)
    work = tempfile.mkdtemp(prefix = f".{app}-", dir = os.path.join(apps_root(), app))
    try:
        local = os.path.join(work, name)
        if archive:
            shutil.copyfile(archive, local)
        else:
            url = pin["url"].format(version = pin["version"], name = name)
            with urllib.request.urlopen(url, timeout = 120) as response, open(local, "wb") as out:
                shutil.copyfileobj(response, out)
        got = _sha256(local)
        if got != expected:
            raise InstallError(
                f"{name} has SHA-256 {got}, not the pinned {expected}; not installed"
            )
        unpacked = os.path.join(work, "unpacked")
        os.makedirs(unpacked)
        _safe_extract(local, unpacked)
        cli = find_cli(app, unpacked)
        if cli is None:
            raise InstallError(f"{name} has no {pin['cli'][0]}")
        if os.name != "nt":
            os.chmod(cli, stat.S_IMODE(os.stat(cli).st_mode) | stat.S_IXUSR)
        manifest = {
            "app": app,
            "version": pin["version"],
            "archive": name,
            "archiveSha256": got,
            "cli": os.path.relpath(cli, unpacked),
            "cliSha256": _sha256(cli),
        }
        with open(os.path.join(unpacked, MANIFEST), "w", encoding = "utf-8") as handle:
            json.dump(manifest, handle, indent = 2)
        _read_only(unpacked)
        target = folder(app)
        if os.path.exists(target):
            raise InstallError(
                f"{target} exists but is not a complete install; remove it and retry"
            )
        os.replace(unpacked, target)
        return manifest
    finally:
        shutil.rmtree(work, ignore_errors = True)
