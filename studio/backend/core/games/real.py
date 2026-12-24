# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: an optional addition to the game kit, realistic people, machines and surfaces.

The people are made here from MakeHuman's body (CC0). The science-fiction models come out of the third
person shooter demo of the Godot engine, by Juan Linietsky and Fernando Miguel Calabró, under CC BY 3.0:
every game that uses one gets their credit. Each file is pinned by its hash, and the pack is installed only
when the user asks, in its own folder next to the kit.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from core.creative.apps import install as apps_install

from . import install

APP = "gamekit-real"
VERSION = "1"
COMMIT = "a82f15448e9b015440d3bbdf5e10801b260c4e9f"
BODY_COMMIT = "30c159e4632ce72a6c0c6ec9650987cf432608cc"
RAW = "https://raw.githubusercontent.com"
# Where each list of pinned files comes from, and the folder it is downloaded to.
SOURCES = {
    "scifi": f"{RAW}/godotengine/tps-demo/{COMMIT}/",
    "people": f"{RAW}/makehumancommunity/mpfb2/{BODY_COMMIT}/src/mpfb/data/",
}
CREDIT = (
    "- Science-fiction models and surfaces: Third Person Shooter Demo by Juan Linietsky and Fernando "
    "Miguel Calabró, CC BY 3.0 (https://github.com/godotengine/tps-demo). Converted for this game."
)
InstallError = install.InstallError
_lock = threading.Lock()
_progress: dict[str, Any] = {}
_failed: list[str] = []


def folder() -> str:
    return os.path.join(apps_install.apps_root(), APP, VERSION)


def files(source: str) -> dict[str, tuple[int, str]]:
    listed = json.loads((install.TOOLKIT / f"{source}.lock.json").read_text(encoding = "utf-8"))
    return {name: (size, digest) for name, (size, digest) in listed.items()}


def _identity() -> dict:
    made = hashlib.sha256()
    for name in (
        "scifi.py", "scifi.lock.json", "library.py", "people.py", "people.lock.json", "wardrobe.py", "arms.py",
    ):  # fmt: skip
        made.update((install.TOOLKIT / name).read_bytes())
    return {"app": APP, "version": VERSION, "commit": COMMIT, "made": made.hexdigest()}


def installed() -> Optional[dict]:
    try:
        found = json.loads(Path(folder(), apps_install.MANIFEST).read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    # Made by an older converter it still works: only a game's new models would differ.
    return found if isinstance(found, dict) and found.get("commit") == COMMIT else None


def outdated() -> bool:
    found = installed()
    return found is not None and found != _identity()


def progress() -> dict:
    return dict(_progress)


def failure() -> Optional[str]:
    return _failed[-1] if _failed else None


def _get(url: str, limit: int) -> bytes:
    """One file; a server that is busy or asks to slow down is asked again, later and later."""
    for wait in (2, 6, 15, 40, 90, None):
        try:
            request = urllib.request.Request(url, headers = install._AGENT)
            with urllib.request.urlopen(request, timeout = 120) as response:
                return response.read(limit)
        except urllib.error.HTTPError as exc:
            if wait is None or (exc.code != 429 and exc.code < 500):
                raise
            asked = str(exc.headers.get("Retry-After") or "")
            wait = max(wait, min(int(asked), 120)) if asked.isdigit() else wait
        except (OSError, http.client.HTTPException):
            if wait is None:
                raise
        time.sleep(wait)
    raise AssertionError


def _download(top: Path) -> None:
    listed = {(source, name): pin for source in SOURCES for name, pin in files(source).items()}
    done = [0]

    def one(key: tuple[str, str]) -> None:
        source, name = key
        size, expected = listed[key]
        target = top / source / name
        target.parent.mkdir(parents = True, exist_ok = True)
        # What a try that stopped had already downloaded is not downloaded again.
        data = target.read_bytes() if target.is_file() else b""
        if hashlib.sha256(data).hexdigest() != expected:
            data = _get(SOURCES[source] + name, size + 1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
            raise InstallError(f"{name} is not the pinned file; not installed")
        target.write_bytes(data)
        with _lock:
            done[0] += size
            _progress["stage"] = f"models, {done[0] >> 20} of {total >> 20} MB"

    total = sum(size for size, _ in listed.values())
    with ThreadPoolExecutor(max_workers = 4, thread_name_prefix = "game-pack") as pool:
        for answer in [pool.submit(one, key) for key in listed]:
            answer.result()


def do_install() -> dict:
    """Downloads about 280 MB, checks every file and converts them. Needs the kit itself."""
    if install.installed() is None:
        raise InstallError('install "Games (Godot + Blender)" first')
    top = Path(folder())
    source, work = top.parent / ".source", top.parent / ".work"
    try:
        shutil.rmtree(work, ignore_errors = True)
        for new in (source, work):
            new.mkdir(parents = True, exist_ok = True)
        if shutil.disk_usage(work).free < 2 << 30:
            raise InstallError("the realistic models need 2 GB of free disk space")
        _progress.update(stage = "models", step = 1, steps = 2)
        _download(source)
        _progress.update(stage = "converting", step = 2, steps = 2)
        run = [install.python(), "-I"]
        install._run(
            [*run, str(install.TOOLKIT / "scifi.py"), str(source / "scifi"), str(work)],
            "converting the models",
        )
        _progress.update(stage = "people")
        rig = next(Path(install.folder(), "packs", "adventurers").rglob("Knight.glb"))
        install._run(
            [
                *run,
                str(install.TOOLKIT / "wardrobe.py"),
                str(source / "people"),
                str(rig),
                str(work),
            ],
            "making the people",
        )
        install._run([*run, str(install.TOOLKIT / "library.py"), str(work)], "indexing the models")
        shutil.copyfile(source / "scifi" / "LICENSE.md", work / "LICENSE.md")
        if top.exists():
            install._writable(top)
            shutil.rmtree(top)
        os.replace(work, top)
        apps_install._read_only(str(top))
        manifest = _identity()
        note = top / apps_install.MANIFEST
        note.write_text(json.dumps(manifest, indent = 2), encoding = "utf-8")
        shutil.rmtree(source, ignore_errors = True)
        return manifest
    except (OSError, http.client.HTTPException) as exc:
        raise InstallError(
            f"not installed: {exc}; try again, what is already here is kept"
        ) from exc
    finally:
        shutil.rmtree(work, ignore_errors = True)


def start() -> Optional[str]:
    """Installs in the background. Returns why it cannot start, or None."""
    if reason := install.supported():
        return reason
    if install.installed() is None:
        return 'install "Games (Godot + Blender)" first'
    with _lock:
        if _progress:
            return "it is already being installed"
        _progress.update(stage = "starting", step = 1, steps = 2)

    def work() -> None:
        _failed.clear()
        try:
            do_install()
        except Exception as exc:  # noqa: BLE001 - shown on the app's card
            _failed.append(str(exc))
        finally:
            _progress.clear()

    threading.Thread(target = work, daemon = True, name = "game-pack-install").start()
    return None
