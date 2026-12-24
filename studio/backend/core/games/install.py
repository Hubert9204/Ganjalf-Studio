# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: installs what games are made with, each piece pinned to a version and its hash.

One folder under the apps' own root, outside every project and mounted read-only for the sandbox:
Godot, Terrain3D, Blender as a library in its own Python, a private screen and a software renderer (so
checking a game needs neither the desktop nor the graphics card), CC0 model packs, and the models and
textures this toolkit makes itself. Nothing updates by itself.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import threading
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any, Callable, Optional

from core.creative.apps import install as apps_install

APP = "gamekit"
VERSION = "1"
TOOLKIT = Path(__file__).with_name("toolkit")
InstallError = apps_install.InstallError
_HOSTS = {("linux", "x86_64")}
_AGENT = {"User-Agent": "Ganjalf-Studio (https://github.com/Hubert9204/Ganjalf-Studio)"}

GODOT = "4.8-stable"
_GODOT_URL = f"https://github.com/godotengine/godot/releases/download/{GODOT}/Godot_v{GODOT}_"
_KAYKIT = "https://codeload.github.com/KayKit-Game-Assets/{repo}/zip/{commit}"

# name -> (url, algorithm, digest of the file)
FILES = {
    "godot": (
        f"{_GODOT_URL}linux.x86_64.zip",
        "sha512",
        "3b56f9fe8f0ea24c9af9ed820d6f7897664aef4aa0fba5fa8cfc2ed6022782bba1a7a1ca69b940e680b0e942b3e154c651db1609c9eb9c96f31f2fad8352193b",
    ),
    "terrain3d": (
        "https://github.com/TokisanGames/Terrain3D/releases/download/v1.1.0-stable/"
        "Terrain3D_v1.1.0-stable.zip",
        "sha256",
        "51b78bc758f5759cbc8eaaab14e5cf4e8661717e265fdd760f5abf945f15b243",
    ),
    "micromamba": (
        "https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-1.tar.bz2",
        "sha256",
        "ac4e93e4e20c41525042e7c789efc6a3a615a954dfed52afebe83ddafe4199ad",
    ),
    "blender": (
        "https://files.pythonhosted.org/packages/7a/ab/"
        "b8de75a117ccd13cb5affb61276cbd9bb80bc7009bec7d30ea810f2bc34e/"
        "bpy-5.3.1-cp313-cp313-manylinux_2_28_x86_64.whl",
        "sha256",
        "840909a6f9295f38a9316372300cf2c98aa27831e1a75bf9e94d41c786c01177",
    ),
}

# Models by Kay Lousberg, CC0. GitHub may pack the same commit differently one day, so what is
# checked is the content: every file's name and bytes.
PACKS = {
    "adventurers": (
        "KayKit-Character-Pack-Adventures-1.0",
        "672074b73ba276876a19e8816ecdc5241817ab47",
        "ec9112af775177afb044179ac8ea2cf188cdc835db0720e00c0953b5478c3047",
    ),
    "skeletons": (
        "KayKit-Character-Pack-Skeletons-1.0",
        "15b62b9bad122f72926c10fb14d622c73819fa54",
        "86bc56a60fb8934d3caa1b7ef237e0b88b3f9481b8d24eedd8cbd88713136a6c",
    ),
    "dungeon": (
        "KayKit-Dungeon-Remastered-1.0",
        "b0ca9bd96a8072ab36a3a5464f00ed1e06a16d07",
        "b0b2bd1d8c14961aa77546526bbac77cd95fe22f6459aa368d8e9e43e6e43c6f",
    ),
    "halloween": (
        "KayKit-Halloween-Bits-1.0",
        "6dc69bf6b2fa766a985754f35ec6a0324090e6c6",
        "f804096115523dec200626053c1be3bc24199f741153d64d5bb41bd04c5a5d04",
    ),
    "furniture": (
        "KayKit-Furniture-Bits-1.0",
        "96d5930a8dbdb363409bbc2d3341718b00e17c9c",
        "6c40cd2ab4734df55764529f67adc5465e2c96e81039dfaffe8a91803a78a8c9",
    ),
    "restaurant": (
        "KayKit-Restaurant-Bits-1.0",
        "153c8a7535b48237854cb54ff6890679f8c574d1",
        "69f264b3b4de0b69559dc270028978b697f2b4ccef45c8700606bba3bef6ea26",
    ),
    "prototype": (
        "KayKit-Prototype-Bits-1.0",
        "bb159596f4f5106b663741d002c8eb45c80c0f41",
        "ba09f7570a5d7df5f75efd54822d5ee4b2f55718388c3469cb2cb52191e736c8",
    ),
    "medieval": (
        "KayKit-Medieval-Hexagon-Pack-1.0",
        "84fa4e91af6a88989be7c99e0891cede11f2ca38",
        "bf6f5c8380f1ed1164caac96af3a9953b68449c96e9bb879a84f2b9cc7ddeef4",
    ),
    "city": (
        "KayKit-City-Builder-Bits-1.0",
        "63976910ca04d16f0fc531b9c614244be8128713",
        "2bef575d6fb22b7b084ac49b71f96206390c0b2b9af9879ae5533dc636fe4000",
    ),
    "space": (
        "KayKit-Space-Base-Bits-1.0",
        "6dfbcac9927d06283752c4defd4882cfe0d29666",
        "c67573d34780d9320fcd95a46279d3281b9e0b1a80244ce514c0f996803e46e9",
    ),
}

# Only these members of Godot's 1.3 GB of export templates are fetched.
TEMPLATES_URL = f"{_GODOT_URL}export_templates.tpz"
TEMPLATES = {
    "linux_release.x86_64": "b82e14a8372e07ac58abf333459175bbe2c156e2c66258390dcc7adb4900a535",
    "windows_release_x86_64.exe": (
        "582330ed96d4981bc408e6db5cf2c46033c5e46c43254f229a6ab1ee1711f9eb"
    ),
}

STAGES = (
    "Godot",
    "Terrain3D",
    "Blender's Python",
    "Blender",
    "model packs",
    "export templates",
    "models and textures",
)
_lock = threading.Lock()
_progress: dict[str, Any] = {}
_failed: list[str] = []


def folder() -> str:
    return os.path.join(apps_install.apps_root(), APP, VERSION)


def python() -> str:
    return os.path.join(folder(), "env", "bin", "python")


def supported() -> Optional[str]:
    """None where it can be installed, else why not."""
    if apps_install.host() not in _HOSTS:
        return "for now the game tools run only on Linux with an x86_64 processor"
    return None


def _identity() -> dict:
    """What an install must match: ``pins`` is everything downloaded, ``made`` what this toolkit makes
    out of it."""
    pins = hashlib.sha256((TOOLKIT / "env-linux-64.lock").read_bytes())
    pins.update(json.dumps([FILES, PACKS, TEMPLATES], sort_keys = True).encode())
    made = hashlib.sha256()
    for name in (
        "kit.py",
        "beasts.py",
        "nature.py",
        "textures.py",
        "library.py",
        "materials.py",
        "arms.py",
    ):
        made.update((TOOLKIT / name).read_bytes())
    return {
        "app": APP,
        "version": VERSION,
        "godot": GODOT,
        "pins": pins.hexdigest(),
        "made": made.hexdigest(),
    }


def _manifest() -> dict:
    try:
        found = json.loads(Path(folder(), apps_install.MANIFEST).read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _matches(*, but: str = "") -> bool:
    found = _manifest()
    return bool(found) and all(found.get(k) == v for k, v in _identity().items() if k != but)


def installed() -> Optional[dict]:
    return _manifest() if _matches() else None


def refreshable() -> bool:
    """Everything downloaded is still right and only our own models changed: no download needed."""
    return not _matches() and _matches(but = "made")


def progress() -> dict:
    """What a running install is doing: {"stage", "step", "steps"}, or empty."""
    return dict(_progress)


# ---------------------------------------------------------------- pieces


def _fetch(url: str, target: Path, algorithm: str, expected: str) -> None:
    digest = hashlib.new(algorithm)
    request = urllib.request.Request(url, headers = _AGENT)
    with urllib.request.urlopen(request, timeout = 120) as response, open(target, "wb") as out:
        while block := response.read(1 << 20):
            digest.update(block)
            out.write(block)
    if digest.hexdigest() != expected:
        target.unlink()
        raise InstallError(
            f"{url.rsplit('/', 1)[-1]} is not the pinned file ({algorithm} {digest.hexdigest()}); "
            "not installed"
        )


def content_digest(top: Path) -> str:
    """One hash of every file under ``top``: names and bytes, whatever archive they came in."""
    digest = hashlib.sha256()
    for path in sorted(p for p in top.rglob("*") if p.is_file()):
        digest.update(path.relative_to(top).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _range(url: str, start: int, end: int) -> tuple[bytes, int]:
    request = urllib.request.Request(url, headers = {**_AGENT, "Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout = 300) as response:
        if response.status != 206:
            raise InstallError("the server does not send parts of the export templates")
        return response.read(), int(response.headers["Content-Range"].rsplit("/", 1)[1])


def _templates(target: Path) -> None:
    """Takes the needed members out of the remote zip: its index first, then only their bytes."""
    _, size = _range(TEMPLATES_URL, 0, 0)
    tail, _ = _range(TEMPLATES_URL, size - 66_000, size - 1)
    end = tail.rfind(b"PK\x05\x06")
    if end < 0:
        raise InstallError("the export templates are not a zip")
    count, length, offset = struct.unpack("<HII", tail[end + 10 : end + 20])
    index, _ = _range(TEMPLATES_URL, offset, offset + length - 1)
    target.mkdir(parents = True)
    at, left = 0, dict(TEMPLATES)
    for _ in range(count):
        method = struct.unpack("<H", index[at + 10 : at + 12])[0]
        packed = struct.unpack("<I", index[at + 20 : at + 24])[0]
        name_len, extra, comment = struct.unpack("<HHH", index[at + 28 : at + 34])
        local = struct.unpack("<I", index[at + 42 : at + 46])[0]
        name = index[at + 46 : at + 46 + name_len].decode("utf-8").rsplit("/", 1)[-1]
        at += 46 + name_len + extra + comment
        if name not in left:
            continue
        head, _ = _range(TEMPLATES_URL, local, local + 29)
        start = local + 30 + sum(struct.unpack("<HH", head[26:30]))
        data, _ = _range(TEMPLATES_URL, start, start + packed - 1)
        data = zlib.decompress(data, -15) if method == 8 else data
        if hashlib.sha256(data).hexdigest() != left.pop(name):
            raise InstallError(f"the export template {name} is not the pinned one; not installed")
        (target / name).write_bytes(data)
        (target / name).chmod(0o755)
    if left:
        raise InstallError(f"the export templates lack {', '.join(left)}")


def _run(
    command: list[str],
    what: str,
    env: Optional[dict] = None,
) -> None:
    try:
        done = subprocess.run(
            command,
            stdin = subprocess.DEVNULL,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 3600,
            env = env,
        )
    except subprocess.TimeoutExpired:
        raise InstallError(f"{what} took too long; try again") from None
    if done.returncode != 0:
        raise InstallError(f"{what} failed: {done.stdout.strip()[-600:]}")


def _godot(top: Path, work: Path) -> None:
    archive = work / "godot.zip"
    _fetch(FILES["godot"][0], archive, *FILES["godot"][1:])
    apps_install._safe_extract(str(archive), str(work / "godot"))
    program = next(p for p in (work / "godot").rglob("Godot_*") if p.is_file())
    (top / "godot").mkdir()
    shutil.move(program, top / "godot" / "godot")
    (top / "godot" / "godot").chmod(0o755)


def _terrain(top: Path, work: Path) -> None:
    archive = work / "terrain3d.zip"
    _fetch(FILES["terrain3d"][0], archive, *FILES["terrain3d"][1:])
    apps_install._safe_extract(str(archive), str(work / "terrain3d"))
    addon = work / "terrain3d" / "addons" / "terrain_3d"
    for part in ("csharp", "brushes"):
        shutil.rmtree(addon / part, ignore_errors = True)
    for library in (addon / "bin").iterdir():
        if not any(
            k in library.name for k in ("linux", "windows.debug.x86_64", "windows.release.x86_64")
        ):
            shutil.rmtree(library) if library.is_dir() else library.unlink()
    (top / "addons").mkdir()
    shutil.move(addon, top / "addons" / "terrain_3d")


def _python(top: Path, work: Path) -> None:
    archive = work / "micromamba.tar.bz2"
    _fetch(FILES["micromamba"][0], archive, *FILES["micromamba"][1:])
    with tarfile.open(archive) as packed:
        program = packed.extractfile("bin/micromamba")
        if program is None:
            raise InstallError("micromamba is not in its package")
        (work / "micromamba").write_bytes(program.read())
    (work / "micromamba").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CONDA", "MAMBA", "PYTHON"))}
    env["MAMBA_ROOT_PREFIX"] = str(work / "mamba")
    # Made where it will stay: its programs have this path written inside.
    _run(
        [
            str(work / "micromamba"),
            "create",
            "--yes",
            "--quiet",
            "--no-rc",
            "--always-copy",
            "--prefix",
            str(top / "env"),
            "--file",
            str(TOOLKIT / "env-linux-64.lock"),
        ],
        "installing Blender's Python",
        env,
    )


def _blender(top: Path, work: Path) -> None:
    wheel = work / "bpy.whl"
    _fetch(FILES["blender"][0], wheel, *FILES["blender"][1:])
    site = next((top / "env" / "lib").glob("python3.*/site-packages"))
    with zipfile.ZipFile(wheel) as packed:
        packed.extractall(site)


def _packs(top: Path, work: Path) -> None:
    for name, (repo, commit, expected) in PACKS.items():
        archive = work / f"{name}.zip"
        request = urllib.request.Request(_KAYKIT.format(repo = repo, commit = commit), headers = _AGENT)
        with urllib.request.urlopen(request, timeout = 120) as response, open(archive, "wb") as out:
            shutil.copyfileobj(response, out)
        apps_install._safe_extract(str(archive), str(work / name))
        inside = next(p for p in (work / name).iterdir() if p.is_dir())
        got = content_digest(inside)
        if got != expected:
            raise InstallError(
                f"the models of {repo} are not the pinned ones ({got}); not installed"
            )
        for heavy in ("*.fbx", "*.obj", "*.mtl", "*.blend", "*.unitypackage"):
            for path in inside.rglob(heavy):
                path.unlink()
        (top / "packs").mkdir(exist_ok = True)
        shutil.move(inside, top / "packs" / name)


def _make(top: Path, _work: Path) -> None:
    run = [str(top / "env" / "bin" / "python"), "-I"]
    _run(
        [*run, str(TOOLKIT / "materials.py"), str(top / "materials"), "1024"], "making the surfaces"
    )
    surfaces = {**os.environ, "GANJALF_SURFACES": str(top / "materials")}
    models = [*run, str(TOOLKIT / "nature.py"), str(TOOLKIT)]
    _run([*models, str(top / "nature")], "making the models", env = surfaces)
    _run([*models, str(top / "real"), "real"], "making the realistic models", env = surfaces)
    _run([*run, str(TOOLKIT / "textures.py"), str(top / "ground"), "1024"], "making the textures")
    _run([*run, str(TOOLKIT / "library.py"), str(top)], "indexing the models")


_STEPS: tuple[Callable[[Path, Path], None], ...] = (
    _godot,
    _terrain,
    _python,
    _blender,
    _packs,
    lambda top, _work: _templates(top / "templates"),
    _make,
)


def _writable(top: Path) -> None:
    for base, folders, files in os.walk(top):
        for name in (*folders, *files):
            full = os.path.join(base, name)
            if not os.path.islink(full):
                os.chmod(full, stat.S_IMODE(os.lstat(full).st_mode) | stat.S_IWUSR)


def _seal(top: Path) -> dict:
    manifest = _identity()
    apps_install._read_only(str(top))
    note = Path(top, apps_install.MANIFEST)
    note.unlink(missing_ok = True)
    note.write_text(json.dumps(manifest, indent = 2), encoding = "utf-8")
    return manifest


def _refresh(top: Path) -> dict:
    """Makes our own models and textures again. Until it ends the kit counts as not installed."""
    for name in ("nature", "ground", "materials", "real"):
        if (top / name).exists():
            _writable(top / name)
            shutil.rmtree(top / name)
    (top / "library.json").unlink(missing_ok = True)
    _make(top, top)
    return _seal(top)


def install() -> dict:
    """Downloads about 900 MB, checks every piece and makes the rest. Returns the manifest."""
    reason = supported()
    if reason:
        raise InstallError(reason)
    if not _lock.acquire(blocking = False):
        raise InstallError("the game tools are already being installed")
    try:
        done = installed()
        if done is not None:
            return done
        top = Path(folder())
        if refreshable():
            _progress.update(stage = STAGES[-1], step = len(STAGES), steps = len(STAGES))
            return _refresh(top)
        if top.exists():  # an older or an unfinished one: ours either way, there is no manifest
            _writable(top)
            shutil.rmtree(top)
        top.mkdir(parents = True)
        if shutil.disk_usage(top).free < 6 << 30:
            top.rmdir()
            raise InstallError("the game tools need 6 GB of free disk space")
        work = top.parent / f".{APP}-work"
        shutil.rmtree(work, ignore_errors = True)
        work.mkdir()
        try:
            for number, (stage, step) in enumerate(zip(STAGES, _STEPS), 1):
                _progress.update(stage = stage, step = number, steps = len(STAGES))
                step(top, work)
        except BaseException:
            _writable(top)
            shutil.rmtree(top, ignore_errors = True)
            raise
        finally:
            shutil.rmtree(work, ignore_errors = True)
        return _seal(top)
    except (OSError, StopIteration, zipfile.BadZipFile, tarfile.TarError) as exc:
        raise InstallError(f"not installed: {exc}") from exc
    finally:
        _progress.clear()
        _lock.release()


def start() -> Optional[str]:
    """Installs in the background: progress() tells how far, failure() what went wrong. Returns why
    it cannot start, or None."""
    reason = supported()
    if reason:
        return reason
    if installed() is not None:
        return None
    if _progress or _lock.locked():
        return "the game tools are already being installed"
    _failed.clear()
    _progress.update(stage = STAGES[0], step = 1, steps = len(STAGES))

    def work() -> None:
        try:
            install()
        except Exception as exc:  # noqa: BLE001 - shown in the list of applications
            _failed.append(str(exc))
            _progress.clear()

    threading.Thread(target = work, name = "gamekit-install", daemon = True).start()
    return None


def failure() -> str:
    """Why the last install stopped, or nothing."""
    return _failed[-1] if _failed else ""


if __name__ == "__main__":
    print(json.dumps(install(), indent = 2))
    sys.exit(0)
