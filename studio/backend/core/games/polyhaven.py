# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: photographed textures, skies and models from Poly Haven, all CC0.

Its live API asks for a User-Agent of our own and a "Powered by Poly Haven" credit, which every game
gets in CREDITS.md. Files are checked against the MD5 the API gives and kept in a cache outside every
project; the sandboxed runner copies them into the game.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from core.creative.apps import install as apps_install
from core.creative.apps.contract import CapabilityError

API = "https://api.polyhaven.com"
HOSTS = ("dl.polyhaven.org", "dl.polyhaven.com")
THUMBS = ("cdn.polyhaven.com", "cdn.polyhaven.org")
KINDS = {0: "sky", 1: "texture", 2: "model"}
CREDIT = "- {name} by {authors}, CC0. Powered by Poly Haven (https://polyhaven.com/a/{id})"
_AGENT = {"User-Agent": "Ganjalf-Studio (https://github.com/Hubert9204/Ganjalf-Studio)"}
_LARGEST = 160 << 20
_WEEK = 7 * 86400
MAPS = {"diff": "Diffuse", "nor_gl": "nor_gl", "rough": "Rough", "disp": "Displacement"}


def cache() -> Path:
    return Path(apps_install.apps_root(), "game-library", "polyhaven")


def _get(path: str) -> Any:
    request = urllib.request.Request(f"{API}{path}", headers = _AGENT)
    try:
        with urllib.request.urlopen(request, timeout = 40) as response:
            return json.loads(response.read(32 << 20))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise CapabilityError(
            f"Poly Haven does not answer ({exc}); use the library instead"
        ) from None


def assets() -> dict:
    """Everything Poly Haven has: id -> name, type, tags. Kept for a week."""
    note = cache() / "assets.json"
    if note.is_file() and time.time() - note.stat().st_mtime < _WEEK:
        try:
            return json.loads(note.read_text(encoding = "utf-8"))
        except ValueError:
            pass
    found = _get("/assets")
    if not isinstance(found, dict):
        raise CapabilityError("Poly Haven answered something else than its list")
    note.parent.mkdir(parents = True, exist_ok = True)
    note.write_text(json.dumps(found), encoding = "utf-8")
    return found


def find(
    query: str,
    kind: str = "",
    limit: int = 14,
) -> list[dict]:
    words = re.findall(r"[a-z0-9]+", query.lower())
    scored = []
    for name, one in assets().items():
        if kind and KINDS.get(one.get("type")) != kind:
            continue
        title = f"{name} {one.get('name', '')}".lower()
        tags = " ".join([*(one.get("tags") or []), *(one.get("categories") or [])]).lower()
        score = sum(3 * (w in title) + (w in tags) for w in words)
        if score:
            scored.append((score, one.get("download_count") or 0, name, one))
    scored.sort(key = lambda s: (-s[0], -s[1]))
    return [
        {"id": name, "kind": KINDS.get(one.get("type"), "?"), "name": one.get("name", name)}
        for _, _, name, one in scored[:limit]
    ]


def picture(ids: list[str], target: Path) -> str:
    """One picture of several assets, out of the site's own thumbnails. Empty when none arrives."""
    from io import BytesIO

    from PIL import Image, ImageDraw

    listed, cell = assets(), 256
    sheet = Image.new("RGB", (cell * 4, (cell + 22) * ((len(ids) + 3) // 4)), "#6b737a")
    drawn, seen = ImageDraw.Draw(sheet), 0
    for i, name in enumerate(ids):
        url = str((listed.get(name) or {}).get("thumbnail_url") or "")
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "https" or parts.hostname not in THUMBS:
            continue
        x, y = i % 4 * cell, i // 4 * (cell + 22)
        try:
            request = urllib.request.Request(
                f"https://{parts.hostname}{parts.path}?width={cell}&height={cell}", headers = _AGENT
            )
            with urllib.request.urlopen(request, timeout = 20) as response:
                one = Image.open(BytesIO(response.read(4 << 20))).convert("RGBA")
        except (urllib.error.URLError, OSError, ValueError):
            continue
        one.thumbnail((cell, cell))
        sheet.paste(one, (x + (cell - one.width) // 2, y + (cell - one.height) // 2), one)
        drawn.text((x + 6, y + cell + 5), name, fill = "white")
        seen += 1
    if not seen:
        return ""
    target.parent.mkdir(parents = True, exist_ok = True)
    sheet.save(target)
    return str(target)


def _download(entry: Any, target: Path) -> Path:
    """One file of the API's answer, checked against its MD5."""
    url, expected, size = entry.get("url", ""), entry.get("md5", ""), entry.get("size", 0)
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or parts.hostname not in HOSTS:
        raise CapabilityError(
            f"Poly Haven pointed to {parts.hostname}, which is not its own server"
        )
    if size > _LARGEST:
        raise CapabilityError(f"{parts.path.rsplit('/', 1)[-1]} is too large ({size >> 20} MB)")
    if target.is_file() and hashlib.md5(target.read_bytes()).hexdigest() == expected:
        return target
    target.parent.mkdir(parents = True, exist_ok = True)
    try:
        request = urllib.request.Request(url, headers = _AGENT)
        with urllib.request.urlopen(request, timeout = 120) as response:
            data = response.read(_LARGEST + 1)
    except (urllib.error.URLError, OSError) as exc:
        raise CapabilityError(f"the download failed: {exc}") from None
    if hashlib.md5(data).hexdigest() != expected:
        raise CapabilityError(f"{target.name} did not arrive whole; try again")
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(data)
    os.replace(partial, target)
    return target


def _pick(entry: dict, sizes: tuple[str, ...], formats: tuple[str, ...]) -> tuple[str, Any]:
    for size in sizes:
        for form in formats:
            if form in (entry.get(size) or {}):
                return form, entry[size][form]
    raise CapabilityError("it has no version of a usable size")


def bring(asset: str, ground: str = "") -> dict:
    """Downloads one asset. Returns {"kind", "files": [[path here, path in the game]], "credit"}."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{2,80}", asset):
        raise CapabilityError(f"{asset!r} is not a Poly Haven id: search with find first")
    about = assets().get(asset)
    if about is None:
        close = ", ".join(a["id"] for a in find(asset.replace("_", " "), limit = 4))
        raise CapabilityError(
            f"Poly Haven has no {asset}" + (f"; there is {close}" if close else "")
        )
    kind = KINDS.get(about.get("type"), "")
    listed = _get(f"/files/{asset}")
    here = cache() / asset
    files: list[list[str]] = []
    if kind == "texture":
        for short, key in MAPS.items():
            entry = listed.get(key) or listed.get(key.lower())
            if not entry:
                continue
            form, one = _pick(entry, ("1k", "2k"), ("jpg", "png"))
            got = _download(one, here / f"{asset}_{short}.{form}")
            place = (
                f".ganjalf/photos/{ground}_{short}.{form}"
                if ground
                else f"assets/textures/{asset}/{got.name}"
            )
            files.append([str(got), place])
    elif kind == "model":
        _, one = _pick(listed.get("gltf") or {}, ("1k", "2k"), ("gltf",))
        files.append(
            [str(_download(one, here / f"{asset}.gltf")), f"assets/polyhaven/{asset}/{asset}.gltf"]
        )
        for relative, part in (one.get("include") or {}).items():
            clean = Path(relative)
            if clean.is_absolute() or ".." in clean.parts:
                raise CapabilityError(f"{asset} names a file outside its folder")
            files.append(
                [str(_download(part, here / clean)), f"assets/polyhaven/{asset}/{clean.as_posix()}"]
            )
    elif kind == "sky":
        form, one = _pick(listed.get("hdri") or {}, ("2k", "1k"), ("hdr", "exr"))
        files.append([str(_download(one, here / f"{asset}.{form}")), f"assets/sky/{asset}.{form}"])
    if not files:
        raise CapabilityError(f"{asset} has nothing a game can use")
    credit = CREDIT.format(
        name = about.get("name", asset),
        authors = ", ".join(about.get("authors") or ["Poly Haven"]),
        id = asset,
    )
    return {"kind": kind, "files": files, "credit": credit}
