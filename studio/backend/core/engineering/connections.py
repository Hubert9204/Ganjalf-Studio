# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the wires that were checked, as a picture and a list anyone can follow.

The wires of a pump were right, and the drawing the model then made of them with dashes and arrows joined the contact of
the relay to the ground: a short, under the title "exactly these, verified". So the drawing is not left to the model.
Every wire is one vertical line with its number and its colour; a dot is a joint, a crossing without a dot is not.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Optional

from . import programs
from .schematic import what_it_is

_ROW, _PAD, _GAP, _TRACK = 34, 14, 26, 46
_SIZE = 19
_INK, _PAPER, _BOX = "#1b1b1f", "#ffffff", "#f3f4f8"
_GROUND, _PLUS, _FIVE = "#1b1b1f", "#d32323", "#e8780c"
_COLOURS = (
    "#1f6fd1", "#1c8a43", "#8a3fc0", "#b08900", "#0c8f9c", "#c2307c", "#6b4a2b", "#5f6b7a",
)  # fmt: skip


def title(part: dict) -> str:
    """What the user calls it, or what it is; with its values, and the ref that tells two of the same apart."""
    return f"{what_it_is(part)} ({part['ref']})"


def _written(part: dict) -> str:
    """The title, with letters the font has: the list has them all."""
    said = title(part)
    return title({**part, "label": ""}) if any("\u2e80" <= letter for letter in said) else said


def wires(parts: list[dict]) -> list[tuple[str, list[tuple[str, str]]]]:
    """(wire, its (ref, pin)) in the order of their numbers: what feeds first, the ground, then the signals."""
    joined: dict[str, list[tuple[str, str]]] = {}
    for part in parts:
        for pin, wire in part["pins"].items():
            joined.setdefault(wire, []).append((part["ref"], pin))
    # A supply of the board that nobody uses is no wire.
    kept = {wire: pins for wire, pins in joined.items() if len(pins) > 1}
    plus, ground = _rails(parts)
    first = [*plus, *ground]
    order = sorted(kept, key = lambda wire: first.index(wire) if wire in first else len(first))
    return [(wire, kept[wire]) for wire in order]


def _rails(parts: list[dict]) -> tuple[list[str], list[str]]:
    plus, ground = [], []
    for part in parts:
        pins = part["pins"]
        if part["type"] == "supply":
            plus.append(pins.get("+"))
            ground.append(pins.get("-"))
        elif part["type"] == "board":
            ground.append(pins.get("GND"))
    return [w for w in dict.fromkeys(plus) if w], [w for w in dict.fromkeys(ground) if w]


def listed(parts: list[dict]) -> str:
    """The same wires as rows of a table: the number the picture gives them, and every pin they join."""
    names = {part["ref"]: title(part) for part in parts}
    rows = ["| n. | wire | joins |", "|---|---|---|"]
    for number, (wire, pins) in enumerate(wires(parts), 1):
        ends = " — ".join(f"{names[ref]} **{pin}**" for ref, pin in pins)
        rows.append(f"| {number} | {wire.replace('|', '/')} | {ends.replace('|', '/')} |")
    return "\n".join(rows)


def _font(size: int):
    from PIL import ImageFont

    # matplotlib comes with Ganjalf, and its letters have Greek, Cyrillic and Ω; found without importing it.
    spec = importlib.util.find_spec("matplotlib")
    for folder in (spec.submodule_search_locations or []) if spec else []:
        path = Path(folder, "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)


def _colours(parts: list[dict], order: list[str]) -> dict[str, str]:
    plus, ground = _rails(parts)
    board = next((part["pins"] for part in parts if part["type"] == "board"), {})
    out: dict[str, str] = {}
    for wire in order:
        fixed: Optional[str] = (
            _GROUND
            if wire in ground
            else _PLUS
            if wire in plus
            else _FIVE
            if wire == board.get("5V")
            else None
        )
        used = sum(colour in _COLOURS for colour in out.values())
        out[wire] = fixed or _COLOURS[used % len(_COLOURS)]
    return out


def picture(parts: list[dict], path: Path) -> list[tuple[int, str, str, int, int]]:
    """The PNG at ``path``; every joint drawn, as (number of the wire, ref, pin, x, y)."""
    from PIL import Image, ImageDraw

    plain, small = _font(_SIZE), _font(_SIZE - 4)
    numbered = {wire: i for i, (wire, _) in enumerate(wires(parts), 1)}
    colours = _colours(parts, list(numbered))
    boxes = [
        (_written(part), part["ref"], [(p, w) for p, w in part["pins"].items() if w in numbered])
        for part in parts
    ]
    boxes = [box for box in boxes if box[2]]
    wide = max(plain.getlength(said) for said, _, _ in boxes) + 2 * _PAD
    left, right = 24, 24 + int(wide)
    first = right + 70
    top = 24 + _ROW + 12
    ends: dict[str, list[int]] = {}
    y = top
    placed = []
    for said, ref, pins in boxes:
        rows = []
        for i, (pin, wire) in enumerate(pins):
            at = y + _ROW * (i + 1) + _ROW // 2
            rows.append((pin, wire, at))
            ends.setdefault(wire, []).append(at)
        bottom = y + _ROW * (len(pins) + 1) + 6
        placed.append((said, ref, y, bottom, rows))
        y = bottom + _GAP
    size = (first + _TRACK * len(numbered) + 10, y)
    sheet = Image.new("RGB", size, _PAPER)
    pen = ImageDraw.Draw(sheet)

    def track(wire: str) -> int:
        return first + _TRACK * (numbered[wire] - 1)

    for *_, rows in placed:
        for _, wire, at in rows:
            pen.line([(right, at), (track(wire), at)], fill = colours[wire], width = 4)
    for wire in numbered:
        x = track(wire)
        start = 24 + _ROW // 2
        # White on both sides: where it only crosses another wire, it passes over it.
        pen.line([(x, start), (x, max(ends[wire]))], fill = _PAPER, width = 14)
    for wire, number in numbered.items():
        x = track(wire)
        pen.line([(x, 24 + _ROW // 2), (x, max(ends[wire]))], fill = colours[wire], width = 4)
        for at in ends[wire]:
            pen.line([(x - 9, at), (x, at)], fill = colours[wire], width = 4)
            pen.ellipse([x - 8, at - 8, x + 8, at + 8], fill = colours[wire])
        pen.ellipse([x - 16, 20, x + 16, 52], fill = colours[wire])
        pen.text((x, 36), str(number), font = small, fill = _PAPER, anchor = "mm")
    for said, _, up, bottom, rows in placed:
        pen.rounded_rectangle([left, up, right, bottom], 8, fill = _BOX, outline = _INK, width = 2)
        pen.text((left + _PAD, up + 6 + _ROW // 2), said, font = plain, fill = _INK, anchor = "lm")
        for pin, wire, at in rows:
            pen.text((right - _PAD, at), pin, font = plain, fill = _INK, anchor = "rm")
            pen.rectangle([right + 8, at - 12, right + 34, at + 12], fill = _PAPER)
            pen.text((right + 21, at), str(numbered[wire]), font = small, fill = colours[wire], anchor = "mm")  # fmt: skip
    with programs.create(path, "wb") as handle:
        sheet.save(handle, "PNG", optimize = True)
    return [
        (numbered[wire], ref, pin, track(wire), at)
        for _, ref, _, _, rows in placed
        for pin, wire, at in rows
    ]
