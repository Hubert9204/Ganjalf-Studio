# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio: where the subject of each scene is, for a film cut to another shape.

A 16:9 picture in a vertical film loses two thirds of its width. Cut around its middle, it often loses
the one thing it was about. Here a reviewer that sees pictures says where the subject is, on tiles with
a ruler drawn on them (a small model reads "between 3 and 4" far better than it guesses a fraction), at
several moments of a clip; look.following then cuts around it and glides from one moment to the next.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Optional

from . import look, qc, state

DIR = "qc/subjects"
TILES = 24
# One above the other. In two columns the model gave the place in the sheet, not in the tile: flour falling
# at 6 in all of four tiles was read at 5, 7.2, 2.5 and 6.5, and the girl of the last scene was cut out of
# a vertical film. In one column the same four were read at 5.3, 6.1, 6 and 6.2.
PER_SHEET = 3
_TILE = (768, 432)
_MARGIN = 24
_EVERY = 1.5  # seconds between two looks at a clip
_STILL = 0.04  # a subject said to move less than this has not moved


def moments(
    kind: str,
    seconds: float,
    most: int = 5,
) -> list[float]:
    """When a scene is looked at, from its own beginning."""
    if kind != "video":
        return [0.0]
    count = max(2, min(most, 1 + round(seconds / _EVERY)))
    last = max(0.0, seconds - 0.1)
    return [round(last * i / (count - 1), 3) for i in range(count)]


def _tile(source: str, number: int):
    """The picture whole, with a ruler from 0 to 10 along its top and its left side."""
    from PIL import Image, ImageDraw, ImageOps

    tile = Image.new("RGB", (_TILE[0] + _MARGIN, _TILE[1] + 2 * _MARGIN), "#101010")
    with Image.open(source) as opened:
        picture = ImageOps.exif_transpose(opened).convert("RGB")
    picture.thumbnail(_TILE)
    draw = ImageDraw.Draw(picture, "RGBA")
    width, height = picture.size
    for step in range(1, 10):
        x, y = round(width * step / 10), round(height * step / 10)
        draw.line([(x, 0), (x, height)], fill = (255, 255, 255, 90))
        draw.line([(0, y), (width, y)], fill = (255, 255, 255, 45))
    tile.paste(picture, (_MARGIN, _MARGIN))
    draw = ImageDraw.Draw(tile)
    for step in range(11):
        draw.text((_MARGIN + width * step / 10 - 4, 5), str(step), fill = "#ffd866")
        draw.text((5, _MARGIN + height * step / 10 - 6), str(step), fill = "#78dce8")
    draw.text((_MARGIN, _TILE[1] + _MARGIN + 6), f"TILE {number}", fill = "white")
    return tile


def sheets(
    workdir: str,
    doc: dict,
    size: tuple[int, int],
    run: Optional[Callable[[str, int], str]] = None,
) -> list[dict]:
    """The numbered tiles to look at: [{tile, scene, seconds, sheet, title}]. Only the scenes whose
    picture loses something in this shape."""
    from PIL import Image

    from core.creative.apps import paths
    from core.creative.apps.ffmpeg import Ffmpeg

    run = run or Ffmpeg(workdir)._run  # noqa: SLF001
    wanted = []
    for scene in doc.get("scenes") or []:
        asset = state.asset_by_id(doc, scene.get("asset") or "") or {}
        if asset.get("kind") not in ("image", "video"):
            continue
        path = str(asset["path"])
        if asset["kind"] == "image":
            whole = look.fills(os.path.join(workdir, *path.split("/")), size)
        else:
            whole = look.same_shape(look.shape_of(path, run), size)
        if not whole:
            wanted.append((scene, asset, path))
    if not wanted:
        return []
    most = max(1, min(5, TILES // len(wanted)))
    folder = paths.resolve(workdir, DIR, write = True, app = "ffmpeg")
    if paths.project_relative(workdir, folder) != DIR:
        return []
    os.makedirs(folder, exist_ok = True)
    shown, tiles, across = [], [], True
    for scene, asset, path in wanted[:TILES]:
        start = float(scene.get("start") or 0.0)
        for at in moments(asset["kind"], float(scene["duration_seconds"]), max(2, most)):
            source = os.path.join(workdir, *path.split("/"))
            if asset["kind"] == "video":
                frame = f"{DIR}/frame.png"
                if not qc._frame(path, start + at, frame, run):  # noqa: SLF001
                    continue
                source = os.path.join(workdir, *frame.split("/"))
            number = len(shown) + 1
            try:
                tiles.append(_tile(source, number))
            except (OSError, ValueError):
                continue
            with Image.open(source) as opened:
                across = across and opened.width * size[1] >= opened.height * size[0]
            shown.append(
                {
                    "tile": number,
                    "scene": scene["id"],
                    "seconds": at,
                    "title": str(scene.get("title") or "")[:120],
                    "description": str(scene.get("description") or "")[:200],
                }
            )
    # Where the height is what is lost, tiles above each other would mix the places up again.
    together = PER_SHEET if across else 1
    for entry in shown:
        entry["sheet"] = f"{DIR}/sheet-{(entry['tile'] - 1) // together + 1}.jpg"
    for offset in range(0, len(tiles), together):
        group = tiles[offset : offset + together]
        wide, high = group[0].size
        sheet = Image.new("RGB", (wide, len(group) * high), "#101010")
        for index, tile in enumerate(group):
            sheet.paste(tile, (0, index * high))
        rel = f"{DIR}/sheet-{offset // together + 1}.jpg"
        sheet.save(paths.resolve(workdir, rel, write = True, app = "ffmpeg"), quality = 90)
    return shown


def question(shown: list[dict]) -> str:
    listed = "\n".join(
        f"- tile {s['tile']}: scene {s['scene']}, {s['seconds']:g} s, {s['title']}"
        + (f" ({s['description']})" if s["description"] else "")
        for s in shown
    )
    return (
        "This film will be cut to another shape, and the cut must follow the main subject of each picture. "
        "Open every sheet with view_image: "
        + ", ".join(sorted({s["sheet"] for s in shown}))
        + ". Each tile has a ruler from 0 to 10 along its top (x, left to right) and one along its left side "
        "(y, top to bottom). For every tile read where the centre of the main subject is: the face when "
        "someone or an animal is shown, the thing the scene is about otherwise; for a group, the middle "
        "of the group. Judge only what you see in the tile, do not suppose the middle.\n"
        + listed
        + "\nThen write exactly one line SUBJECTS: followed by a JSON array, one object per tile: "
        '{"tile": 1, "x": 3.5, "y": 4}. Leave out a tile with no subject. End with RESULT: done.'
    )


def answer(said: Any, shown: list[dict]) -> dict:
    """{scene: [(seconds, x, y)]}, x and y from 0 to 1. What is not readable is left out."""
    text = str(said or "")
    marks = list(re.finditer(r"^\W*SUBJECTS\W*?:\W*?(?=\[)", text, re.M))
    if not marks:
        return {}
    try:
        items, _end = json.JSONDecoder().raw_decode(text, marks[-1].end())
    except ValueError:
        return {}
    by_tile = {s["tile"]: s for s in shown}
    found: dict[str, list] = {}
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        place = by_tile.get(item.get("tile"))
        x, y = item.get("x"), item.get("y", 5)
        numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (x, y))
        if place is None or not numbers or not (0 <= x <= 10 and 0 <= y <= 10):
            continue
        found.setdefault(place["scene"], []).append((place["seconds"], x / 10, y / 10))
    out = {}
    for scene, points in found.items():
        points = sorted({p[0]: p for p in points}.values())
        calm = [points[0]]
        for at, x, y in points[1:]:
            _, was_x, was_y = calm[-1]
            calm.append(
                (
                    at,
                    was_x if abs(x - was_x) < _STILL else x,
                    was_y if abs(y - was_y) < _STILL else y,
                )
            )
        out[scene] = calm
    return out
