# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the shapes people ask for most, already drawn. Given a script to write, Qwen worked out a wall shelf in its
head for five to ten minutes, corner by corner, and still got a rib off the wall. Here only the sizes are given; what
comes out is an ordinary script, with its sizes at the top, to change like any other.
"""

from __future__ import annotations

import re
from typing import Any

from ..apps.contract import CapabilityError

# name: (default, smallest, largest). In mm, but for the counts.
_SCREWS = {"screw": (4, 2, 12)}
SHAPES: dict[str, dict[str, tuple[float, float, float]]] = {
    "shelf": {
        "depth": (100, 20, 400),
        "width": (80, 15, 400),
        "thickness": (6, 2, 40),
        "back": (6, 3, 40),
        "above": (25, 14, 200),
        "below": (40, 0, 300),
        "lip": (0, 0, 60),
        "holes": (0, 0, 4),
        **_SCREWS,
    },
    "hook": {
        "reach": (40, 8, 200),
        "thickness": (10, 3, 60),
        "width": (25, 10, 120),
        "tip": (20, 0, 100),
        "back": (6, 3, 40),
        "above": (45, 25, 200),
        **_SCREWS,
    },
    "box": {
        "length": (80, 5, 400),
        "width": (60, 5, 400),
        "height": (30, 3, 400),
        "wall": (2, 0.8, 20),
        "lid": (1, 0, 1),
        "gap": (0.2, 0, 1),
    },
    "plate": {
        "length": (80, 5, 400),
        "width": (50, 5, 400),
        "thickness": (4, 0.8, 60),
        "holes_along": (2, 0, 12),
        "holes_across": (2, 0, 12),
        "hole": (4.4, 1, 60),
        "edge": (8, 2, 100),
    },
    "ring": {
        "outside": (20, 2, 400),
        "inside": (10, 0.5, 390),
        "height": (10, 0.6, 400),
    },
}
_WHOLE = {"holes_along", "holes_across", "lid", "holes"}
# What a name alone does not say.
_MEANS = {
    "reach": "how far the arm comes out from the wall",
    "tip": "how much the end of the arm rises, to stop what hangs",
    "back": "the thickness of the part on the wall",
    "above": "how much of the part on the wall is over the arm, where the screws are",
    "below": "how far the filled corner goes down",
    "lip": "how much the front edge rises",
    "holes": "in the arm, to screw a board on it from below",
    "screw": "its diameter, 6 for M6; a wall plug of 6 takes a screw of 4 to 5",
}


def _named(sizes) -> str:
    return ", ".join(f"{name} ({_MEANS[name]})" if name in _MEANS else name for name in sizes)


SAID = (
    "a shape already drawn, in place of code: {'shape': 'shelf', 'depth': 90, ...}, sizes in mm, the others have a "
    "usual value. shelf (a wall shelf in one piece, its corner filled underneath; or a bracket for a board: two of "
    "them, 30 wide, with 2 holes): "
    + _named(SHAPES["shelf"])
    + ". hook (on a wall): "
    + _named(SHAPES["hook"])
    + ". box (inside sizes; lid 0 or 1): "
    + ", ".join(SHAPES["box"])
    + ". plate (with holes): "
    + ", ".join(SHAPES["plate"])
    + ". ring (a spacer, a washer, a foot; diameters): "
    + ", ".join(SHAPES["ring"])
)

_SHELF = """\
# A wall shelf, drawn as its side view and extruded by its width: the wall is at X=0, the top of the shelf at Y=0. It lies as
# it is to be printed, so the weight does not pull the layers apart.
fill = min(below, depth - back - max(thickness if lip else 0, 1))
edge = max(screw + 4.4, width * 0.2)
side = [
    (0, above), (back, above), (back, 0),{lip} (depth, -thickness),
    (back + fill, -thickness), (back, -thickness - below), (0, -thickness - below), (0, above)]
side = [p for p, q in zip(side, side[1:]) if p != q] + side[-1:]
s = extrude(make_face(Polyline(*side)), width)
s -= [Plane((back, above * 0.6, z), z_dir=(1, 0, 0)) * CounterSinkHole(screw / 2 + 0.2, screw + 0.4, depth=back)
      for z in (edge, width - edge)]
{holes}parts = {"shelf": s}
"""
_BOARD_HOLES = """\
free = (back + fill + screw + 2.4, depth - (thickness if lip else 0) - screw - 4.4)  # beyond the filled corner
s -= [Plane((x, -thickness, width / 2), z_dir=(0, -1, 0)) * CounterSinkHole(screw / 2 + 0.2, screw + 0.4, depth=thickness)
      for x in [(free[0] + free[1]) / 2 if holes == 1 else free[0] + (free[1] - free[0]) * n / (holes - 1)
                for n in range(int(holes))]]
"""
_HOOK = """\
# A wall hook, drawn as its side view and extruded by its width: the wall is at X=0 and Y is up. What hangs rests on the arm, at
# Y=thickness; the end of the arm rises to stop it, and the part on the wall goes up from there to the two screws. It lies as
# it is to be printed, so the weight does not pull the layers apart.
end = back + reach + thickness
corner = min(reach, above) * 0.25
head = 2 * screw + 0.8
top = thickness + tip + max(above, 2 * head + 14)
side = [
    (0, 0), (end, 0), (end, thickness + tip), (end - thickness, thickness + tip), (end - thickness, thickness),
    (back + corner, thickness), (back, thickness + corner), (back, top), (0, top), (0, 0)]
side = [p for p, q in zip(side, side[1:]) if p != q] + side[-1:]
s = extrude(make_face(Polyline(*side)), width)
s -= [Plane((back, y, width / 2), z_dir=(1, 0, 0)) * CounterSinkHole(screw / 2 + 0.2, screw + 0.4, depth=back)
      for y in (thickness + tip + head / 2 + 3, top - head / 2 - 4)]  # both over the tip, where a screwdriver gets
parts = {"hook": s}
"""
_BOX = """\
# The sizes are those of the inside. The lid lies beside it, upside down as it is to be printed.
s = Pos(0, 0, (height + wall) / 2) * Box(length + 2 * wall, width + 2 * wall, height + wall)
s -= Pos(0, 0, wall + height / 2 + 0.5) * Box(length, width, height + 1)
parts = {"box": s}
"""
_LID = """\
inner = min(3, height / 2)
top = Pos(0, 0, wall / 2) * Box(length + 2 * wall, width + 2 * wall, wall)
top += Pos(0, 0, wall + inner / 2) * Box(length - 2 * gap, width - 2 * gap, inner)
parts["lid"] = top
assembly = {"box": s, "lid": Pos(0, 0, height + 2 * wall) * Rot(180, 0, 0) * top}
"""
_PLATE = """\
s = Pos(0, 0, thickness / 2) * Box(length, width, thickness)
s -= [Pos(x, y, thickness / 2) * Cylinder(hole / 2, thickness * 2) for x, y in ({places})]
parts = {"plate": s}
"""
_RING = """\
s = Pos(0, 0, height / 2) * (Cylinder(outside / 2, height) - Cylinder(inside / 2, height * 2))
parts = {"ring": s}
"""

_ABOUT = {
    "shelf": (
        "It is exported lying on its side: print it so, with no support. On the wall, both screws are above the arm, side by "
        "side, {screws}, none below it, and their heads are flush; the filled corner is underneath. As a bracket it is "
        "printed twice, and the board lies on the arm, in front of the part with the screws. In the preview the side view "
        "is 'Top'. {pull}"
    ),
    "hook": (
        "It is exported lying on its side: print it so, with no support. On the wall, the two screws are one above "
        "the other, over the arm, and their heads are flush. In the preview the side view is 'Top'. {pull}"
    ),
    "box": "The lid is printed upside down and has an edge that goes into the box; nothing else holds it.",
    "plate": "It is exported flat, as it is to be printed.",
    "ring": "It is exported standing on its base, as it is to be printed.",
}


def _sizes(shape: str, given: dict) -> dict[str, float]:
    known = SHAPES[shape]
    strange = sorted(k for k in given if k != "shape" and k not in known)
    if strange:
        raise CapabilityError(f"{shape} has no {', '.join(strange)}: it has {', '.join(known)}")
    sizes = {}
    for name, (usual, least, most) in known.items():
        value = given.get(name, usual)
        if name == "screw" and isinstance(value, str):
            said = re.fullmatch(r"\s*[mM]?\s*(\d+(?:\.\d+)?)\s*(?:mm)?\s*", value)
            value = float(said[1]) if said else value
        if name in _WHOLE and value in (True, False):
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
            raise CapabilityError(
                f"{name} must be a number" + (f": {_MEANS[name]}" if name in _MEANS else "")
            )
        if not least <= value <= most:
            meaning = f", {_MEANS[name]}," if name in _MEANS else ""
            raise CapabilityError(f"{name}{meaning} can be from {least:g} to {most:g}")
        sizes[name] = int(value) if name in _WHOLE else float(value)
    return sizes


def _tuple(values) -> str:
    return "".join(
        f"{v:g}, " if isinstance(v, (int, float)) else f"({v[0]:g}, {v[1]:g}), " for v in values
    )


def _spread(count: int, room: float) -> list[float]:
    if count < 2:
        return [0.0] * count
    return [round(-room / 2 + room * n / (count - 1), 3) for n in range(count)]


def _shape_of(given: dict) -> str:
    """The shape named, or the only one that has all these sizes. Seen live: a bracket with depth, back, above, below and
    lip, and no word "shelf". Refused, it was drawn by hand instead, in four minutes."""
    if given.get("shape") in SHAPES:
        return given["shape"]
    sizes = set(given) - {"shape"}
    fits = [name for name, known in SHAPES.items() if sizes and sizes <= set(known)]
    return fits[0] if len(fits) == 1 else ""


def _apart(given: dict, z: dict) -> None:
    """The screws of a hook hold by being apart: as far as the arm is long, or the upper one is torn out."""
    if "above" not in given:
        head = 2 * z["screw"] + 0.8
        z["above"] = max(z["above"], min(z["reach"] + head, SHAPES["hook"]["above"][2]))


def mounting(given: Any) -> dict | None:
    """Where a shape that goes on a wall has its screws and its room, for the drawing of the measures. The wall is at x=0 and
    y is up, as in the script; "arm" is where a thing rests."""
    shape = _shape_of(given) if isinstance(given, dict) else ""
    if shape not in ("shelf", "hook"):
        return None
    z = _sizes(shape, given)
    head = 2 * z["screw"] + 0.8
    if shape == "hook":
        _apart(given, z)
        thick, end = z["thickness"], z["back"] + z["reach"] + z["thickness"]
        top = thick + z["tip"] + max(z["above"], 2 * head + 14)
        inner = end - thick
        side = [
            (0, 0),
            (end, 0),
            (end, thick + z["tip"]),
            (inner, thick + z["tip"]),
            (inner, thick),
        ]
        side += [(z["back"], thick), (z["back"], top), (0, top)]
        middle = z["width"] / 2
        screws = [(middle, thick + z["tip"] + head / 2 + 3), (middle, top - head / 2 - 4)]
        arm, room = thick, (z["back"], inner)
    else:
        thick, back, depth = z["thickness"], z["back"], z["depth"]
        front = thick if z["lip"] else 0
        fill = min(z["below"], depth - back - max(front, 1))
        side = [(0, z["above"]), (back, z["above"]), (back, 0), (depth - front, 0)]
        side += [(depth - front, z["lip"]), (depth, z["lip"])] if front else []
        side += [
            (depth, -thick),
            (back + fill, -thick),
            (back, -thick - z["below"]),
            (0, -thick - z["below"]),
        ]
        edge = max(z["screw"] + 4.4, z["width"] * 0.2)
        screws = [(edge, z["above"] * 0.6), (z["width"] - edge, z["above"] * 0.6)]
        arm, room = 0.0, (back, depth - front)
    return {
        "side": side,
        "width": z["width"],
        "screws": screws,
        "screw": z["screw"],
        "arm": arm,
        "room": room,
    }


def script(given: Any) -> tuple[str, str]:
    """The script of a ready shape, and what to know to print and mount it."""
    shape = _shape_of(given) if isinstance(given, dict) else ""
    if not shape:
        raise CapabilityError(f"ready needs a shape: {', '.join(SHAPES)}")
    z = _sizes(shape, given)
    head = 2 * z["screw"] + 0.8 if "screw" in z else 0.0
    if shape == "shelf":
        if z["back"] >= z["depth"] / 2:
            raise CapabilityError("back is the thickness on the wall: less than half of depth")
        if z["above"] < head + 4:
            raise CapabilityError(
                f"above must be at least {head + 4:g} for the heads of the screws"
            )
        if z["width"] < 2 * head + 8:
            raise CapabilityError(
                f"width must be at least {2 * head + 8:g} for two screws side by side"
            )
        lip = " (depth, 0),"
        if z["lip"]:
            lip = " (depth - thickness, 0), (depth - thickness, lip), (depth, lip),"
            if z["thickness"] + z["back"] >= z["depth"]:
                raise CapabilityError("depth is too small for a lip as thick as the shelf")
        if z["holes"]:
            fill = min(
                z["below"], z["depth"] - z["back"] - max(z["thickness"] if z["lip"] else 0, 1)
            )
            room = z["depth"] - (z["thickness"] if z["lip"] else 0) - z["back"] - fill - head - 6
            if room < (z["holes"] - 1) * (head + 2):
                raise CapabilityError(
                    "no room for the holes between the filled corner and the end of the arm: "
                    "a smaller below, a larger depth or fewer holes"
                )
        body = _SHELF.replace("{lip}", lip).replace("{holes}", _BOARD_HOLES if z["holes"] else "")
    elif shape == "hook":
        if z["width"] < head + 4:
            raise CapabilityError(f"width must be at least {head + 4:g} for the head of the screw")
        _apart(given, z)
        body = _HOOK
    elif shape == "box":
        body = _BOX + (_LID if z["lid"] else "")
        if z["lid"] and min(z["length"], z["width"]) <= 2 * z["gap"] + 2:
            raise CapabilityError("the box is too small for a lid with this gap")
    elif shape == "plate":
        along, across = z["length"] - 2 * z["edge"], z["width"] - 2 * z["edge"]
        if z["edge"] < z["hole"] / 2 + 1:
            raise CapabilityError(
                f"edge, from the side to the middle of a hole, must be at least {z['hole'] / 2 + 1:g}"
            )
        for count, room, name in (
            (z["holes_along"], along, "length"),
            (z["holes_across"], across, "width"),
        ):
            if count > 1 and room / (count - 1) < z["hole"] + 1:
                raise CapabilityError(f"{name} is too small for so many holes")
        places = [
            (x, y)
            for x in _spread(z["holes_along"], along)
            for y in _spread(z["holes_across"], across)
        ]
        body = (
            _PLATE.replace("{places}", _tuple(places))
            if places
            else _PLATE.replace(_PLATE.splitlines(keepends = True)[1], "")
        )
    else:
        if z["inside"] > z["outside"] - 1.6:
            raise CapabilityError("inside leaves a wall under 0.8 mm: make it smaller")
        body = _RING
    top = "".join(f"{name} = {value:g}\n" for name, value in z.items() if name != "lid")
    about = _ABOUT[shape]
    if shape == "hook":
        upper = z["thickness"] + z["tip"] + max(z["above"], 2 * head + 14) - head / 2 - 4
        about = about.replace(
            "{pull}",
            f"A weight at the end of the arm pulls the upper screw out of the wall with about "
            f"{(z['back'] + z['reach']) / upper:.1f} times its force: the wall and the plug have to hold that.",
        )
        lower = z["tip"] + head / 2 + 3
        about += f" The lower screw is {lower:.0f} mm over the top of the arm, the upper one {upper - z['thickness']:.0f}."
        if z["tip"]:
            # Seen live: a coil of hose 150 mm thick for an arm of 120, with the 150 taken for a size along the wall.
            about += (
                f" Between the wall plate and the tip there are {z['reach']:g} mm: what hangs goes in there only if it "
                "is not thicker, measured out from the wall. A coil, a wheel or a bag hangs flat on the wall, with the arm "
                "through its hole or handle: its thickness goes here, and the arm need not be as wide as it is. If it does "
                "not fit, make the same call again with reach = that thickness + 5 and the other sizes as they are: no "
                "script of your own is needed."
            )
    if shape == "shelf":
        apart = z["width"] - 2 * max(z["screw"] + 4.4, z["width"] * 0.2)
        lever = z["above"] * 0.6 + z["thickness"] + z["below"]
        about = about.replace(
            "{screws}",
            f"{apart:.0f} mm apart and {z['above'] * 0.6:.0f} mm over the top of the arm",
        ).replace(
            "{pull}",
            f"A weight in the middle of the arm pulls the two screws together out of the wall with about "
            f"{z['depth'] / 2 / lever:.1f} times its force: the wall and the plugs have to hold that.",
        )
        if z["lip"]:
            # Seen live: a flower box 180 mm deep for two arms of 150 with a lip in front, "slide it behind the lip".
            about += (
                f" Between the wall plate and the lip there are {z['depth'] - z['back'] - z['thickness']:g} mm: what "
                "stands on it goes in there only if it is not deeper. Compare it with the depth the user gave. If it does "
                f"not fit, make the same call again with depth = that depth + {z['back'] + z['thickness'] + 2:g} and the "
                "other sizes as they are: no script of your own is needed."
            )
    return f"# Sizes in mm.\n{top}\n{body}", about
