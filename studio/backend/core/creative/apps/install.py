# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: creative apps that Ganjalf installs itself, pinned to a version and its SHA-256.

The download is checked against the hash written here (taken from the release's published asset digest or SHA256SUMS.txt), unpacked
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
from pathlib import Path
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
    "soundcraft": {
        "version": "0.21.0",
        "tested": "==0.21.0",
        "assets": {
            ("linux", "x86_64"): (
                "soundcraft-0.21.0-linux-x86_64.tar.gz",
                "865c004305f8704fc5568b94a28db6f6ce5c2809a0a3ce34a02f62c07fdacf98",
            ),
            ("linux", "aarch64"): (
                "soundcraft-0.21.0-linux-aarch64.tar.gz",
                "82959ccc812deb78e841d362047f18cd67318a54b3984c7aeb66508e52b6a9e5",
            ),
            ("windows", "x86_64"): (
                "soundcraft-0.21.0-windows-x64-portable.zip",
                "52d35b6977e48404110b3a70f5b817191543d51906da609e12940d0abd89ae90",
            ),
            ("windows", "aarch64"): (
                "soundcraft-0.21.0-windows-arm64-portable.zip",
                "6c0e6886adcbc5a850fc38db9eca0b1ad5ed502e92dc3092c2e0ecd991ceadb4",
            ),
            ("darwin", "universal"): (
                "soundcraft-cli-0.21.0-macos-universal.zip",
                "8f765ae92917254b5231d75e89acf903f7258f23d1604305385fbe93efcdb6a7",
            ),
        },
        "url": "https://github.com/storytold/soundcraft/releases/download/v{version}/{name}",
        "cli": ("soundcraft-cli", "soundcraft-cli.exe"),
    },
    "photocraft": {
        "version": "0.24.6",
        "tested": "==0.24.6",
        "assets": {
            ("linux", "x86_64"): (
                "photocraft-0.24.6-linux-x86_64.tar.gz",
                "b4fe2594df1481a3c24348ecfaab2611e8594f757373b70975f5802635a27859",
            ),
            ("linux", "aarch64"): (
                "photocraft-0.24.6-linux-aarch64.tar.gz",
                "329099cdee20a8bb7938d80e80cf1d19c0b70be1ba359d653aaeb598bad44e7f",
            ),
            ("windows", "x86_64"): (
                "photocraft-0.24.6-windows-x64-portable.zip",
                "1ea07afe59fc0e750f3d6bc529fce1834fe36f7985e214e160e84cbe6300b5eb",
            ),
            ("windows", "aarch64"): (
                "photocraft-0.24.6-windows-arm64-portable.zip",
                "4097142edec8c9ac410a45528dcce4f19daaa99efde74b0f4d66ce4d2c6618cd",
            ),
            ("darwin", "universal"): (
                "photocraft-cli-0.24.6-macos-universal.zip",
                "5550efeeae6c8998746de67816a5ad5d350a0ac9db20456f6da773810fbf530a",
            ),
        },
        "url": "https://github.com/storytold/photocraft/releases/download/v{version}/{name}",
        "cli": ("photocraft-cli", "photocraft-cli.exe"),
    },
    "effectcraft": {
        "version": "0.27.0",
        "tested": "==0.27.0",
        "assets": {
            ("linux", "x86_64"): (
                "effectcraft-0.27.0-linux-x86_64.tar.gz",
                "dc9374a70cc151a4a00ceea2dbfa0e90181c6fa89d74d111890794a62c0cb285",
            ),
            ("linux", "aarch64"): (
                "effectcraft-0.27.0-linux-aarch64.tar.gz",
                "68d91e20820680220d8d4a90dbd1f7d54fbe3a2b7387e457b4aa7b22baec42d4",
            ),
            ("windows", "x86_64"): (
                "effectcraft-0.27.0-windows-x64-portable.zip",
                "304bb6a717a4776baaa6aebe8356d669fae64ba3e029f831bec70584c08bcb23",
            ),
            ("windows", "aarch64"): (
                "effectcraft-0.27.0-windows-arm64-portable.zip",
                "888bed2ac19c6301531060c3c8d4c932f97a7f34e7bfb7b5f90729a723397a8b",
            ),
            ("darwin", "universal"): (
                "effectcraft-cli-0.27.0-macos-universal.zip",
                "b09123f6c7e2e2a1fcc43ce07b43ea93b2a79948e531b61f0f531d587a1c49d6",
            ),
        },
        "url": "https://github.com/storytold/effectcraft/releases/download/v{version}/{name}",
        "cli": ("effectcraft-cli", "effectcraft-cli.exe"),
    },
    "vectorcraft": {
        "version": "0.27.0",
        "tested": "==0.27.0",
        "assets": {
            ("linux", "x86_64"): (
                "vectorcraft-0.27.0-linux-x86_64.tar.gz",
                "1d1beaa36fb701c503a2b4973bd9d9a402f355779b6b688e3755a8483a2e18f7",
            ),
            ("linux", "aarch64"): (
                "vectorcraft-0.27.0-linux-aarch64.tar.gz",
                "1a4a3195b8cc8e9a141ad398745ccd4326cb928d5a3fb64200eb3defd7e10ef8",
            ),
            ("windows", "x86_64"): (
                "vectorcraft-0.27.0-windows-x64-portable.zip",
                "266fddfe5984af7d2d67183237dae39714e0439e0dcc752afadce85b6728f1e3",
            ),
            ("windows", "aarch64"): (
                "vectorcraft-0.27.0-windows-arm64-portable.zip",
                "64127c3a87cf5d1305d20902a9268528304e01a88df22773f2bca3f588752033",
            ),
            ("darwin", "universal"): (
                "vectorcraft-cli-0.27.0-macos-universal.zip",
                "b9ec8f70eeb06ce7f3cab01f6018d52cab72d0b0c2f3839ab284138ab82b3329",
            ),
        },
        "url": "https://github.com/storytold/vectorcraft/releases/download/v{version}/{name}",
        "cli": ("vectorcraft-cli", "vectorcraft-cli.exe"),
    },
    "lightcraft": {
        "version": "0.23.0",
        "tested": "==0.23.0",
        "assets": {
            ("linux", "x86_64"): (
                "lightcraft-0.23.0-linux-x86_64.tar.gz",
                "228e148d98f8efc39ff762b5266d44aea65a302778018f871b617c5ce017f16b",
            ),
            ("linux", "aarch64"): (
                "lightcraft-0.23.0-linux-aarch64.tar.gz",
                "16a5f003f32078f1d626a979689ddf0346c09ea2f4ee377228dac57d1f6f65d5",
            ),
            ("windows", "x86_64"): (
                "lightcraft-0.23.0-windows-x64-portable.zip",
                "e2098447cfe78dbbf4e0a52e73ea63f75eaa543b93ee5a3571cbbb0373965fe6",
            ),
            ("windows", "aarch64"): (
                "lightcraft-0.23.0-windows-arm64-portable.zip",
                "443ba684c7325e8cd5368388a2545aa9b9c207c256c8fba358edcb97bc946d00",
            ),
            ("darwin", "universal"): (
                "lightcraft-cli-0.23.0-macos-universal.zip",
                "bfbc70891314a1f6486d23c1e2f0264d3b6b294cd0531041be4097fadc76b0ba",
            ),
        },
        "url": "https://github.com/storytold/lightcraft/releases/download/v{version}/{name}",
        "cli": ("lightcraft-cli", "lightcraft-cli.exe"),
    },
    "designcraft": {
        "version": "0.23.0",
        "tested": "==0.23.0",
        "assets": {
            ("linux", "x86_64"): (
                "designcraft-0.23.0-linux-x86_64.tar.gz",
                "571fbaac477cabaf8f4d65a9a03e00d14fd355dbaccbd54107c9c56ded4f5c14",
            ),
            ("linux", "aarch64"): (
                "designcraft-0.23.0-linux-aarch64.tar.gz",
                "39d7a6bdb8f9835b8eda9e8c1fa27167c4622efc8104265ad9f3bf9d41fdc6d5",
            ),
            ("windows", "x86_64"): (
                "designcraft-0.23.0-windows-x64-portable.zip",
                "e03b9799bfb778c29c17e7fa39c3763095597701bc243fd988bfda85900a0f47",
            ),
            ("windows", "aarch64"): (
                "designcraft-0.23.0-windows-arm64-portable.zip",
                "ad6470e9e3d35bf55ab3f0e5b17f9cb631ef3885b40b7274517811b0e7a2adf0",
            ),
            ("darwin", "universal"): (
                "designcraft-cli-0.23.0-macos-universal.zip",
                "c8ebd8a51514d32f5947359c9b7acd9d00832525d7448b7ecedddab7d009cabf",
            ),
        },
        "url": "https://github.com/storytold/designcraft/releases/download/v{version}/{name}",
        "cli": ("designcraft-cli", "designcraft-cli.exe"),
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


def _completion(path: str) -> bool:
    """A shell completion script: some packages ship one named exactly like the program."""
    return "completions" in Path(path).parts[:-1]


def find_cli(app: str, top: str) -> Optional[str]:
    """The program in the unpacked package: the one in ``bin`` when there are several."""
    names = PINNED[app]["cli"]
    found = [
        os.path.join(base, name)
        for base, _dirs, files in os.walk(top)
        for name in files
        if name in names and not _completion(os.path.relpath(os.path.join(base, name), top))
    ]
    return min(
        found,
        key = lambda f: (os.path.basename(os.path.dirname(f)) != "bin", f.count(os.sep), f),
        default = None,
    )


def installed(app: str) -> Optional[dict]:
    """The installed pinned version's manifest, or None."""
    path = os.path.join(folder(app), MANIFEST)
    try:
        with open(path, encoding = "utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    pin = PINNED[app]
    asset = pin["assets"].get(host())
    rel = manifest.get("cli")
    if (
        not isinstance(rel, str)
        or not rel
        or os.path.isabs(rel)
        or os.path.basename(rel) not in pin["cli"]
        or _completion(rel)
        or manifest.get("version") != pin["version"]
        or asset is None
        or (manifest.get("archive"), manifest.get("archiveSha256")) != asset
        or not isinstance(manifest.get("cliSha256"), str)
        or len(manifest["cliSha256"]) != 64
    ):
        return None
    root = os.path.realpath(folder(app))
    cli = os.path.realpath(os.path.join(root, rel))
    try:
        if os.path.commonpath([root, cli]) != root or not os.path.isfile(cli):
            return None
    except ValueError:
        return None
    return manifest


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


def _recorded_a_completion_script(target: str) -> bool:
    try:
        with open(os.path.join(target, MANIFEST), encoding = "utf-8") as handle:
            rel = json.load(handle).get("cli")
    except (OSError, ValueError, AttributeError):
        return False
    return isinstance(rel, str) and _completion(rel)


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
        if _recorded_a_completion_script(target):
            shutil.rmtree(target)  # an earlier Ganjalf recorded the wrong file; our own download
        if os.path.exists(target):
            raise InstallError(
                f"{target} exists but is not a complete install; remove it and retry"
            )
        os.replace(unpacked, target)
        return manifest
    finally:
        shutil.rmtree(work, ignore_errors = True)
