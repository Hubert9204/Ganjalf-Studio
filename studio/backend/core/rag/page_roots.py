# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: how far each root of a printed page reaches, measured on its line.

In the text of a PDF a root is a sign with nothing after it: "√ mnRC" is written the same for √(mn)·RC and √(mnRC), and
a model that has the picture too still copies the text. The line over the root is in the file, with its two ends."""

from __future__ import annotations

# Large roots of TeX are letters of its extension font; how far down each reaches, in sizes of the letter.
_DEPTH = {"√": 1.1, "p": 1.3, "q": 1.9, "r": 2.5, "s": 3.1, "t": 3.1}
_BEFORE, _AFTER = 6, 8
_MOST = 24


def _is_root(char: dict) -> bool:
    font = char["font"].upper()
    return char["c"] == "√" or (char["c"] in "pqrst" and ("CMEX" in font or "MATHEXT" in font))


def _big(char: dict) -> bool:
    """A sign of the extension font: a sum, an integral, a tall bracket."""
    return char["c"] == "√" or "CMEX" in char["font"].upper() or "MATHEXT" in char["font"].upper()


def _index(chars: list[dict], sign: dict, height: float, level: float) -> list[dict]:
    """The small "3" of a cube root, which stands over the sign and not before it."""
    size = sign["size"]
    small = [
        char
        for char in chars
        if char["size"] < 0.8 * size and height - 0.5 * size <= char["y"] <= level
    ]
    index = [c for c in small if sign["x0"] + 0.1 * size < c["x1"] <= sign["x1"]]
    for char in sorted(small, key = lambda one: -one["x0"]):
        if index and char not in index and abs(char["y"] - index[0]["y"]) < 1:
            if -1 <= min(one["x0"] for one in index) - char["x1"] < 1:
                index.append(char)
    return index


def _chars(page) -> list[dict]:
    return [
        {
            "c": char["c"],
            "font": span["font"],
            "size": span["size"],
            "x0": char["bbox"][0],
            "x1": char["bbox"][2],
            "top": char["bbox"][1],
            "y": char["origin"][1],
        }
        for block in page.get_text("rawdict")["blocks"]
        for line in block.get("lines", ())
        for span in line["spans"]
        for char in span["chars"]
        if char["c"].strip()
    ]


def _lines(page) -> list[tuple[float, float, float]]:
    """The thin level lines of the page, as left end, right end, height."""
    found = []
    for drawing in page.get_drawings():
        box = drawing["rect"]
        if box.y1 - box.y0 <= 1.5 and box.x1 - box.x0 >= 2:
            found.append((box.x0, box.x1, (box.y0 + box.y1) / 2))
    return found


def _written(chars: list[dict]) -> str:
    """One row of a formula, with what is raised or lowered marked as such."""
    if not chars:
        return ""
    size = max(char["size"] for char in chars)
    level = _level(chars)
    text, last, edge = "", "", None
    for char in sorted(chars, key = lambda one: one["x0"]):
        off = level - char["y"]
        mark = "^" if off > 0.15 * size else "_" if off < -0.08 * size else ""
        if mark != last:
            text += "}" if last else ""
        if edge is not None and char["x0"] - edge > 0.2 * size:
            text += " "
        if mark != last:
            text += mark + "{" if mark else ""
        text += char["c"]
        last, edge = mark, char["x1"]
    return text + ("}" if last else "")


def _level(chars: list[dict]) -> float:
    size = max(char["size"] for char in chars)
    return max(char["y"] for char in chars if char["size"] > 0.85 * size)


def _over(char: dict, left: float, right: float) -> bool:
    return left - 0.5 <= (char["x0"] + char["x1"]) / 2 <= right + 0.5


def roots_of(page) -> list[str]:
    """Each root that could be measured, with what stands around it: "2π√(mn)RC"."""
    chars = _chars(page)
    signs = [char for char in chars if _is_root(char)]
    if not signs or len(signs) > _MOST:
        return []
    lines = _lines(page)
    measured = []
    for sign in signs:
        near = [
            line
            for line in lines
            if abs(line[0] - sign["x1"]) <= 0.08 * sign["size"]
            and sign["top"] - 1 <= line[2] <= sign["y"] + 1
        ]
        if len(near) == 1:
            left, right, height = near[0]
            depth = height + _DEPTH[sign["c"]] * sign["size"]
            under = [c for c in chars if _over(c, left, right) and height < c["y"] <= depth]
            measured.append((sign, near[0], depth, under))
    # Beside another root a character is not to be taken for one that stands free.
    taken = {id(sign) for sign in signs} | {id(c) for *_, under in measured for c in under}
    found = []
    for sign, (left, right, height), depth, under in measured:
        # A fraction or another root under the line does not fit on one row, and one that is itself under
        # another would be read without it: the picture has them.
        nested = any(
            left - 0.5 <= one[0] and one[1] <= right + 0.5 and height + 0.5 < one[2] < depth
            for one in lines
        )
        within = any(sign in others for *_, others in measured)
        if not under or nested or within or any(_big(char) for char in under):
            continue
        size = max(char["size"] for char in under)
        level = _level(under)
        index = _index(chars, sign, height, level)
        row = [char for char in chars if abs(char["y"] - level) <= 0.6 * size and char not in index]
        start = min([sign["x0"], *(char["x0"] for char in index)])
        before = _touching([c for c in row if c["x1"] <= start + 1], start, -1, taken)
        after = _touching(
            [c for c in row if c["x0"] >= right - 1 and c not in under], right, 1, taken
        )
        name = f"[root of index {_plain(index)}]" if index else "√"
        found.append(
            f"{_written(before[-_BEFORE:])}{name}({_written(under)}){_written(after[:_AFTER])}"
        )
    return list(dict.fromkeys(found))


def _plain(chars: list[dict]) -> str:
    return "".join(char["c"] for char in sorted(chars, key = lambda one: one["x0"]))


def _touching(chars: list[dict], edge: float, way: int, taken: set[int]) -> list[dict]:
    """The characters next to an edge, up to a word's space or another root."""
    kept: list[dict] = []
    for char in sorted(chars, key = lambda one: way * one["x0"]):
        gap = char["x0"] - edge if way > 0 else edge - char["x1"]
        if gap > 0.3 * char["size"] or id(char) in taken:
            break
        kept.append(char)
        edge = char["x1"] if way > 0 else char["x0"]
    return kept if way > 0 else kept[::-1]
