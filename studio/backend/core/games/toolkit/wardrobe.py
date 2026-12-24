# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: who the realistic people are and what they wear and hold.

python wardrobe.py <MakeHuman data folder> <Knight.glb> <out> [name ...]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402
import materials  # noqa: E402
import people  # noqa: E402
from arms import (  # noqa: E402
    BRASS, DARK, IRON, LEATHER, axe, book, crossbow, dagger, metal, mug, of, pistol, rifle, shield, staff, sword, wand,
)  # fmt: skip
from people import Person, linear  # noqa: E402

THINGS = {
    "sword": sword, "greatsword": lambda: sword(1.12, 0.066, 0.26, 0.27), "axe": axe,
    "greataxe": lambda: axe(1.1, 0.22, True), "dagger": dagger, "staff": staff, "wand": wand, "mug": mug,
    "book": lambda: book(False), "book_open": lambda: book(True), "crossbow": lambda: crossbow(False),
    "heavy_crossbow": lambda: crossbow(True), "round": lambda: shield("round", "#8a3b2e"),
    "kite": lambda: shield("kite", "#35508a", 0.66), "tall": lambda: shield("tall", "#6a2f2b", 0.6),
    "plain": lambda: shield("round", "#7c6248", 0.7), "bottle": lambda: kit.lathe([(0.03, 0), (0.036, 0.02), (0.03, 0.05), (0.01, 0.062), (0.011, 0.085)], (0, 0, -0.04), "#79c24e", sides = 14, mat = of("marble", "#4f7a3a", 0.3)),
    "rifle": rifle, "blaster": lambda: rifle(False), "pistol": pistol, "laser_pistol": lambda: pistol(False),
}  # fmt: skip
SWORDS = [
    ("r", "1H_Sword", "sword"),
    ("r", "2H_Sword", "greatsword"),
    ("l", "1H_Sword_Offhand", "sword"),
]
SHIELDS = [
    ("l", "Badge_Shield", "kite"),
    ("l", "Rectangle_Shield", "tall"),
    ("l", "Round_Shield", "round"),
    ("l", "Spike_Shield", "plain"),
]
AXES = [
    ("r", "1H_Axe", "axe"),
    ("r", "2H_Axe", "greataxe"),
    ("l", "1H_Axe_Offhand", "axe"),
    ("l", "Barbarian_Round_Shield", "plain"),
    ("r", "Mug", "mug"),
]
MAGIC = [
    ("l", "Spellbook", "book"),
    ("l", "Spellbook_open", "book_open"),
    ("r", "1H_Wand", "wand"),
    ("r", "2H_Staff", "staff"),
]
KNIVES = [
    ("r", "Knife", "dagger"),
    ("l", "Knife_Offhand", "dagger"),
    ("r", "1H_Crossbow", "crossbow"),
    ("r", "2H_Crossbow", "heavy_crossbow"),
    ("r", "Throwable", "bottle"),
]
GUNS = [("r", "Rifle", "rifle"), ("r", "Pistol", "pistol"), ("r", "Knife", "dagger")]
LASERS = [("r", "Rifle", "blaster"), ("r", "Pistol", "laser_pistol"), ("r", "Knife", "dagger")]


# ---------------------------------------------------------------- clothes


def collar(p: Person, q, open_by: float):
    """Below the neck: open round it by ``open_by``, or standing up when that is less than nothing."""
    if open_by <= 0:
        return q[:, 1] < p.neck - open_by
    around = np.hypot(q[:, 0], q[:, 2] - p.joint["joint-neck"][2])
    return ~((around < 0.066 + open_by) & (q[:, 1] > p.neck - 0.09 - open_by))


def shirt(
    p: Person,
    surface: str,
    colour,
    *,
    sleeve = 0.93,
    hem = 0.16,
    off = 0.012,
    neck = 0.02,
    crease = 0.006,
    **more,
):
    p.wear(
        p.where(
            "helper-tights",
            lambda a, g, q: ((a > 0.02) & (a <= sleeve))
            | ((a <= 0.02) & (g > -9) & (g <= hem) & collar(p, q, neck)),
        ),
        off,
        surface,
        colour,
        crease = crease,
        **more,
    )


def trousers(
    p: Person,
    surface: str,
    colour,
    *,
    to = 1.02,
    off = 0.011,
    crease = 0.007,
    **more,
):
    p.wear(
        p.where("helper-tights", lambda a, g, q: (a <= 0.02) & (g > -0.22) & (g <= to)),
        off,
        surface,
        colour,
        crease = crease,
        **more,
    )


def boots(
    p: Person,
    colour,
    *,
    top = 0.6,
    off = 0.017,
    surface = "leather",
):
    def flat(points, _used):
        points = points.copy()
        low = points[:, 1] < 0.035
        points[low, 1] = np.maximum(points[low, 1] - 0.016, 0.0)
        return points

    p.wear(
        p.where("helper-tights", lambda a, g, q: (a <= 0.02) & (g > top)),
        off,
        surface,
        colour,
        smooth = 7,
        shape = flat,
    )
    p.wear(
        p.where("helper-tights", lambda a, g, q: (a <= 0.02) & (g > top) & (g < top + 0.055)),
        off + 0.007,
        surface,
        kit.mix(colour, "#000000", 0.25),
        smooth = 1,
    )


def gloves(
    p: Person,
    colour,
    *,
    start = 0.88,
    off = 0.0035,
    surface = "leather",
):
    p.wear(p.where("body", lambda a, g, q: a > start), off, surface, colour, smooth = 1, tile = 0.25)


def skirt(
    p: Person,
    surface: str,
    colour,
    *,
    long = 0.5,
    off = 0.012,
    wide = 1.0,
    **more,
):
    """From the waist down to ``long`` of the way to the ankle."""
    quads = p.source.quads("helper-skirt")
    y = p.points[quads][..., 1]
    high, low = y.max(), y.min()

    def cut(points, _used):
        points = points.copy()
        f = np.clip((high - points[:, 1]) / (high - low), 0, 1)
        points[:, 1] = high - (high - points[:, 1]) * long
        points[:, 0] *= 1 + (wide - 1) * f
        points[:, 2] *= 1 + (wide - 1) * f
        angle = np.arctan2(points[:, 0], points[:, 2])
        points[:, [0, 2]] *= 1 + np.sin(angle * 11 + points[:, 1] * 3)[:, None] * 0.045 * f[:, None]
        return points

    p.wear(quads, off, surface, colour, smooth = 1, shape = cut, lined = True, rim = 0.004, **more)


def belt(
    p: Person,
    colour = LEATHER,
    *,
    at = -0.17,
    high = 0.05,
    off = 0.024,
    buckle = BRASS,
):
    band = p.where(
        "helper-tights",
        lambda a, g, q: (a <= 0.02) & (g > at - high / 2 - 0.02) & (g < at + high / 2 + 0.02),
    )
    p.wear(band, off, "leather", colour, smooth = 2, tile = 0.3)
    front = p.points[np.unique(band)]
    spot = front[front[:, 2].argmax()]
    p.fix(
        kit.box((0.055, 0.012, 0.042), (0, 0, -0.021), buckle, bevel = 0.004, mat = metal(buckle)),
        "hips",
        (0, spot[1], spot[2] + off + 0.006),
    )


def pads(
    p: Person,
    surface: str,
    colour,
    *,
    size = 0.098,
    layers = 3,
):
    """Shoulder plates, one over the other."""
    for side, sign in (("l", 1), ("r", -1)):
        at = p.spot[f"upperarm.{side}"]
        for k in range(layers):
            tilt = people.about((0, 0, 1), -sign * (38 + k * 13))
            push = np.array([sign * (0.012 + k * 0.036), 0.012 - k * 0.012, 0.0])
            r = size * (1 - k * 0.09)
            middle = at + push

            def lean(
                points,
                _way,
                middle = middle,
                tilt = tilt,
            ):
                return (points - middle) @ tilt.T + middle

            p.shell(
                middle,
                (r, r * 0.72, r * 0.98),
                lambda w: w[:, 1] > 0.12,
                f"upperarm.{side}",
                surface,
                colour,
                rows = 14,
                cols = 22,
                bend = lean,
                rim = 0.006,
            )


def caps(p: Person, surface: str, colour, joint: str, size: float):
    """Small domes over knees or elbows."""
    for side in "lr":
        at = p.spot[f"{joint}.{side}"]
        front = np.array([0, 0, 0.03]) if joint == "lowerleg" else np.array([0, 0, -0.02])
        way = np.sign(front[2])
        p.shell(
            at + front,
            (size * 0.86, size, size * 0.8),
            lambda w, way = way: w[:, 2] * way > 0.2,
            f"{joint}.{side}",
            surface,
            colour,
            rows = 12,
            cols = 18,
            rim = 0.006,
        )


def torso_plate(
    p: Person,
    surface: str,
    colour,
    *,
    off = 0.03,
    low = -0.14,
    smooth = 14,
):
    first = p.spot["upperarm.l"][0]
    top = p.neck - 0.045
    p.wear(
        p.where(
            "helper-tights",
            lambda a, g, q: (a <= 0.03)
            & (g > -9)
            & (g < low)
            & (q[:, 1] < top)
            & (np.abs(q[:, 0]) < first * 0.99),
        ),
        off,
        surface,
        colour,
        smooth = smooth,
        rim = 0.014,
    )


def limb_plate(
    p: Person,
    surface: str,
    colour,
    arm = None,
    leg = None,
    *,
    off = 0.02,
    side = None,
    smooth = 5,
):
    def test(a, g, q):
        found = np.zeros(len(a), bool)
        if arm:
            found |= (a > arm[0]) & (a < arm[1])
        if leg:
            here = (a <= 0.02) & (g > leg[0]) & (g < leg[1])
            found |= (
                here
                & (
                    q[:, 2]
                    > np.where(g > 0.5, p.spot["lowerleg.l"][2] - 0.02, p.spot["upperleg.l"][2])
                )
                if side == "front"
                else here
            )
        return found

    p.wear(p.where("helper-tights", test), off, surface, colour, smooth = smooth, rim = 0.01)


def cape(
    p: Person,
    surface: str,
    colour,
    *,
    long = 0.86,
    wide = 0.27,
    hood_gap = 0.0,
):
    rows, cols = 18, 13
    top, low = p.neck - 0.05, p.neck - 0.05 - (p.neck - 0.05) * long
    back = p.points[p.source.quads("helper-tights").ravel()]
    points, weights = [], []
    for r in range(rows):
        f = r / (rows - 1)
        y = top + (low - top) * f
        near = back[np.abs(back[:, 1] - y) < 0.05]
        behind = near[np.abs(near[:, 0]) < 0.2][:, 2].min() if len(near) else 0
        for c in range(cols):
            s = c / (cols - 1) * 2 - 1
            half = wide * (0.62 + 0.55 * f**0.8)
            wave = math.sin(s * 9 + 0.6) * 0.022 * f
            curl = (abs(s) ** 2.4) * (0.11 * (1 - f) + 0.035)
            points.append(
                (
                    s * half,
                    y - abs(s) ** 2 * 0.035 * (1 - f),
                    min(behind, -0.02) - 0.034 - 0.09 * f + wave + curl,
                )
            )
            row = np.zeros(len(people.BONES))
            chest = max(0.0, 1 - f * 2.0)
            leg = max(0.0, f - 0.45) * 0.8
            row[people.BONES.index("chest")] = chest
            row[people.BONES.index("hips")] = 1 - chest - leg
            row[people.BONES.index("upperleg.l")] = leg * (s + 1) / 2
            row[people.BONES.index("upperleg.r")] = leg * (1 - s) / 2
            weights.append(row)
    faces = np.array(
        [
            [r * cols + c, r * cols + c + 1, (r + 1) * cols + c + 1, (r + 1) * cols + c]
            for r in range(rows - 1)
            for c in range(cols - 1)
        ]
    )
    points, weights = np.array(points), np.array(weights)
    normal = people.normals_of(points, faces)
    if normal[:, 2].mean() > 0:
        faces, normal = faces[:, ::-1], -normal
    count = len(points)
    both = np.concatenate([points, points - normal * 0.006])
    p._boxed(
        both,
        np.concatenate([normal, -normal]),
        np.concatenate([faces, faces[:, ::-1] + count]),
        np.concatenate([weights, weights]),
        surface,
        colour,
        0,
    )


def hood(
    p: Person,
    surface: str,
    colour,
    *,
    mantle = True,
):
    s, m = p.skull, p.middle

    def drop(points, way):
        points = points.copy()
        back = np.clip(-way[:, 2], 0, 1)
        points[:, 2] -= back * np.clip(way[:, 1] + 0.3, 0, 1) * 0.025
        return points

    p.shell(
        m + [0, 0.0, -0.006],
        (s[0] + 0.026, p.crown - m[1] + 0.026, s[2] + 0.028),
        lambda w: ~((w[:, 2] > 0.52) & (w[:, 1] < 0.7)) & (w[:, 1] > -0.93),
        "head",
        surface,
        colour,
        rows = 26,
        cols = 36,
        bend = drop,
    )
    if mantle:
        top = p.neck + 0.045
        p.wear(
            p.where(
                "helper-tights",
                lambda a, g, q: (a < 0.2) & (q[:, 1] > p.spot["chest"][1] + 0.1) & (q[:, 1] < top),
            ),
            0.03,
            surface,
            kit.mix(colour, "#000000", 0.12),
            smooth = 6,
            crease = 0.008,
        )


def helmet(
    p: Person,
    surface: str,
    colour,
    *,
    kind = "open",
    trim = BRASS,
):
    s, m = p.skull, p.middle
    radii = np.array([s[0] + 0.02, p.crown - m[1] + 0.022, s[2] + 0.022])
    if kind == "open":  # cheeks covered, face free, a bar over the nose
        keep = lambda w: (w[:, 1] > -0.85) & ~(
            (w[:, 2] > 0.6) & (w[:, 1] < 0.32) & (np.abs(w[:, 0]) < 0.62)
        )  # noqa: E731
    elif kind == "cap":
        keep = lambda w: (w[:, 1] > np.where(w[:, 2] > 0.3, 0.3, -0.18))  # noqa: E731
    else:
        keep = lambda w: w[:, 1] > -0.96  # noqa: E731
    p.shell(m, radii, keep, "head", surface, colour, rows = 30, cols = 44, rim = 0.012)
    if kind == "open":
        nose = kit.box((0.02, 0.006, 0.075), (0, 0, -0.04), trim, bevel = 0.002, mat = metal(colour))
        p.fix(nose, "head", (0, p.eye[0][1] + 0.005, p.nose[2] + 0.004))
    if kind == "closed":
        glass = radii + 0.004
        p.shell(
            m,
            glass,
            lambda w: (w[:, 2] > 0.48) & (w[:, 1] < 0.42) & (w[:, 1] > -0.3),
            "head",
            "metal_brushed",
            "#20242c",
            rows = 40,
            cols = 60,
            rim = 0.006,
            tile = 3.0,
        )
        p.shell(
            m,
            glass + 0.0015,
            lambda w: (w[:, 2] > 0.5) & (np.abs(w[:, 1] - 0.06) < 0.04),
            "head",
            "metal_brushed",
            "#20242c",
            rows = 60,
            cols = 60,
            rim = 0.0,
            tile = 3.0,
        )
        for sign in (-1, 1):
            ear = kit.cylinder(
                0.034, 0.022, (0, 0, 0), IRON, sides = 18, bevel = 0.004, mat = metal("#54595f")
            )
            p.fix(
                ear,
                "head",
                m + [sign * (radii[0] - 0.006), -0.01, 0],
                people.about((0, 0, 1), -90 * sign),
            )


def pouch(
    p: Person,
    bone: str,
    at,
    size = (0.07, 0.035, 0.09),
    colour = "#5b5f45",
    surface = "fabric",
    turn = 0.0,
):
    p.fix(
        kit.box(size, (0, 0, -size[2] / 2), colour, bevel = 0.01, mat = of(surface, colour, 0.3)),
        bone,
        at,
        people.about((0, 1, 0), turn),
    )


def front_of(
    p: Person,
    y: float,
    x: float = 0.0,
    back: bool = False,
) -> float:
    q = p.points[np.unique(p.source.quads("helper-tights"))]
    near = q[(np.abs(q[:, 1] - y) < 0.03) & (np.abs(q[:, 0] - x) < 0.04)]
    return float(near[:, 2].min() if back else near[:, 2].max())


# ---------------------------------------------------------------- who


def knight(p: Person):
    shirt(p, "chainmail", "#aeb3b8", hem = 0.42, off = 0.013, neck = -0.045, crease = 0.004)
    trousers(p, "chainmail", "#aeb3b8", to = 0.7)
    torso_plate(p, "metal_worn", "#9a9ea4")
    skirt(p, "fabric", "#7c2a2a", long = 0.42, off = 0.034)
    belt(p, "#4a3224", at = -0.15, off = 0.045)
    pads(p, "metal_worn", "#9a9ea4")
    limb_plate(p, "metal_worn", "#9a9ea4", arm = (0.55, 0.97), leg = (0.56, 0.95))
    limb_plate(p, "metal_worn", "#9a9ea4", leg = (0.14, 0.42), off = 0.024)
    caps(p, "metal_worn", "#90949a", "lowerleg", 0.074)
    caps(p, "metal_worn", "#90949a", "lowerarm", 0.058)
    boots(p, "#8d9298", top = 0.9, surface = "metal_worn")
    gloves(p, "#8d9298", surface = "chainmail", off = 0.005)
    helmet(p, "metal_worn", "#9a9ea4")
    cape(p, "fabric", "#7c2a2a")
    p.skin(bare_arm = 9)


def guard(p: Person):
    shirt(p, "chainmail", "#8f959b", sleeve = 0.55, hem = 0.3, neck = -0.03, crease = 0.004)
    shirt(p, "fabric", "#5b4a3a", sleeve = 0.95, hem = 0.1, off = 0.008)
    trousers(p, "fabric", "#4a4038")
    skirt(p, "fabric", "#2f4d7a", long = 0.4, off = 0.024)
    torso_plate(p, "fabric", "#2f4d7a", off = 0.024, smooth = 4)
    belt(p, at = -0.14)
    limb_plate(p, "leather", LEATHER, arm = (0.6, 0.95))
    boots(p, "#4a3324", top = 0.55)
    gloves(p, "#4a3324")
    helmet(p, "metal_worn", "#a9adb2", kind = "cap")
    p.hair(p.spec["hair"], 0.004, beard = 0.007)
    p.skin(bare_arm = 9)


def barbarian(p: Person):
    trousers(p, "leather", "#6a4c33", off = 0.012)
    skirt(p, "fur", "#6b543c", long = 0.3, off = 0.028)
    p.wear(
        p.where(
            "helper-tights",
            lambda a, g, q: (a <= 0.02)
            & (g > -9)
            & (g < -0.05)
            & (q[:, 1] < p.spot["chest"][1] + 0.12),
        ),
        0.012,
        "leather",
        "#5a3d28",
        smooth = 3,
        crease = 0.003,
    )
    p.wear(
        p.where(
            "helper-tights",
            lambda a, g, q: (a < 0.2)
            & (q[:, 1] > p.spot["chest"][1] + 0.1)
            & (q[:, 1] < p.neck + 0.03),
        ),
        0.04,
        "fur",
        "#75604a",
        smooth = 6,
        crease = 0.02,
    )
    belt(p, "#3d2a1c", at = -0.13, high = 0.08, off = 0.045)
    limb_plate(p, "leather", "#4a3222", arm = (0.55, 0.96), off = 0.014)
    boots(p, "#5a4230", top = 0.5)
    limb_plate(p, "fur", "#75604a", leg = (0.5, 0.62), off = 0.036)
    p.hair(p.spec["hair"], 0.008, beard = 0.022, long = True)
    p.skin(bare_arm = 0.14)


def mage(p: Person):
    robe, trim = "#2c3566", "#b3924c"
    shirt(p, "fabric", robe, off = 0.02, hem = 0.1, crease = 0.011, sleeve = 0.98)
    skirt(p, "fabric", robe, long = 0.98, off = 0.026, wide = 0.95)
    p.wear(
        p.where(
            "helper-tights",
            lambda a, g, q: (a <= 0.02)
            & (g > -9)
            & (g < 0.05)
            & (np.abs(q[:, 0]) < 0.055)
            & (q[:, 2] > 0)
            & (q[:, 1] < p.neck - 0.05),
        ),
        0.036,
        "fabric",
        trim,
        smooth = 3,
    )
    p.wear(
        p.where("helper-tights", lambda a, g, q: (a > 0.86) & (a < 1.0)),
        0.034,
        "fabric",
        trim,
        smooth = 2,
    )
    belt(p, "#5a3a24", off = 0.036)
    boots(p, "#3a2a20", top = 0.8)
    hood(p, "fabric", robe)
    cape(p, "fabric", "#232a52")
    p.hair(p.spec["hair"], 0.008, beard = 0.03)
    p.skin()


def rogue(p: Person, hooded = False):
    shirt(p, "fabric", "#3b3f38", off = 0.01)
    trousers(p, "leather", "#3a2f27", off = 0.01, crease = 0.005)
    torso_plate(p, "leather", "#5a3e2a", off = 0.022, smooth = 4)
    skirt(p, "leather", "#4c3525", long = 0.26, off = 0.018)
    belt(p, "#2f221a", at = -0.13)
    pads(p, "leather", "#4c3525", size = 0.085, layers = 2)
    limb_plate(p, "leather", "#4c3525", arm = (0.55, 0.96), off = 0.016)
    boots(p, "#33271f", top = 0.5)
    gloves(p, "#2c221b")
    for x, turn in ((0.13, 40), (-0.13, -40)):
        y = p.spot["hips"][1] + 0.045
        pouch(
            p,
            "hips",
            (x, y, front_of(p, y, x) + 0.02),
            (0.075, 0.04, 0.085),
            "#5a3e2a",
            "leather",
            turn,
        )
    if hooded:
        hood(p, "fabric", "#34423a")
        cape(p, "fabric", "#34423a", long = 0.7)
        p.hair(p.spec["hair"], 0.006)
    else:
        p.hair(p.spec["hair"], 0.017)
    p.skin(bare_arm = 9)


def villager_man(p: Person):
    shirt(
        p, "fabric", p.spec.get("cloth", "#b9a98a"), off = 0.012, hem = 0.0, sleeve = 0.72, crease = 0.009
    )
    vest = p.spec.get("vest", "#6a4b32")
    p.wear(
        p.where(
            "helper-tights",
            lambda a, g, q: (a <= 0.03) & (g > -9) & (g < -0.1) & collar(p, q, 0.035),
        ),
        0.027,
        "leather",
        vest,
        smooth = 4,
    )
    skirt(p, "leather", vest, long = 0.33, off = 0.022)
    trousers(p, "fabric", "#5d5040")
    belt(p, "#3d2a1c", at = -0.14, off = 0.04)
    boots(p, "#4b3626", top = 0.62)
    p.hair(p.spec["hair"], 0.014, beard = p.spec.get("beard", 0.0))
    p.skin(bare_arm = 0.7)


def villager_woman(p: Person):
    cloth = p.spec.get("cloth", "#7d4e4a")
    shirt(p, "fabric", "#d8cdb6", off = 0.011, hem = 0.05, sleeve = 0.8, neck = 0.045, crease = 0.005)
    p.wear(
        p.where(
            "helper-tights",
            lambda a, g, q: (a <= 0.0)
            & (g > -9)
            & (g < -0.05)
            & (q[:, 1] < p.spot["chest"][1] + 0.13),
        ),
        0.027,
        "fabric",
        cloth,
        smooth = 4,
    )
    skirt(p, "fabric", cloth, long = 0.88, off = 0.024)
    p.wear(
        p.where(
            "helper-skirt", lambda a, g, q: (q[:, 2] > 0.06) & (np.abs(q[:, 0]) < 0.13) & (g < 0.62)
        ),
        0.046,
        "fabric",
        "#cfc4aa",
        smooth = 2,
    )
    belt(p, "#cfc4aa", at = -0.2, off = 0.05, buckle = "#8d8066")
    boots(p, "#4b3626", top = 0.8)
    p.hair(p.spec["hair"], 0.007, long = True)
    p.skin(bare_arm = 0.78)


def undead(p: Person):
    def ragged(a, g, q):
        return people.lumps(q, 0.1, 2.0) > -0.42

    p.wear(
        p.where(
            "helper-tights",
            lambda a, g, q: (
                (a > 0.02) & (a < 0.5)
                | (a <= 0.02) & (g > -9) & (g < 0.12) & (q[:, 1] < p.neck - 0.04)
            )
            & ragged(a, g, q),
        ),
        0.012,
        "fabric",
        "#4c463c",
        crease = 0.01,
    )
    trousers(p, "fabric", "#3a342c", to = 0.82, crease = 0.01)
    boots(p, "#2f261f", top = 0.75)
    torso_plate(p, "rust", "#8a6a55", off = 0.022, low = -0.4, smooth = 6)
    pads(p, "rust", "#8a6a55", size = 0.09, layers = 2)
    p.hair(p.spec["hair"], 0.005)
    p.skin(bare_arm = 0.1)


def soldier(p: Person):
    camo = ("#5b5f45", "#3f4433", "#7a7356")

    def spots(q):
        t, u = people.lumps(q, 0.11, 0.4), people.lumps(q, 0.09, 7.3)
        made = np.broadcast_to(linear(camo[0]), q.shape).copy()
        made[t > 0.22], made[u > 0.36] = linear(camo[1]), linear(camo[2])
        return made

    shirt(p, "fabric", spots, off = 0.013, hem = 0.12, crease = 0.009, neck = 0.0)
    trousers(p, "fabric", spots, off = 0.015, crease = 0.011)
    vest = "#4c4f3c"
    torso_plate(p, "fabric", vest, off = 0.038, low = -0.1, smooth = 8)
    y = p.spot["chest"][1] - 0.02
    for x in (-0.085, 0.0, 0.085):
        pouch(p, "chest", (x, y, front_of(p, y, x) + 0.058), (0.072, 0.036, 0.13), vest)
    pouch(p, "chest", (0, y + 0.03, front_of(p, y, 0, back = True) - 0.105), (0.28, 0.13, 0.36), vest)
    belt(p, "#3a3c30", at = -0.1, off = 0.028, buckle = "#2a2b26")
    pouch(
        p,
        "upperleg.r",
        p.spot["upperleg.r"] + [-0.115, -0.16, 0],
        (0.05, 0.11, 0.17),
        "#2a2b26",
        "leather",
    )
    caps(p, "paint", "#33352c", "lowerleg", 0.075)
    boots(p, "#3a2f25", top = 0.72)
    gloves(p, "#33352c", surface = "fabric")
    helmet(p, "fabric", "#54583f", kind = "cap")
    p.hair(p.spec["hair"], 0.004)
    p.skin(bare_arm = 9)


def operative(p: Person):
    """Armour of a future war, closed helmet."""
    plate, edge, suit = p.spec.get("plate", "#c5c9ce"), p.spec.get("edge", "#d0752e"), "#24272c"
    glow = p.spec.get("glow", "glow_blue")
    shirt(p, "fabric", suit, off = 0.008, hem = 0.2, neck = -0.05, crease = 0.004, sleeve = 1.0)
    trousers(p, "fabric", suit, off = 0.008, crease = 0.004)
    torso_plate(p, "metal_worn", plate, off = 0.034, low = -0.36)
    p.wear(
        p.where("helper-tights", lambda a, g, q: (a <= 0.0) & (g > -0.38) & (g < -0.12)),
        0.018,
        "metal_worn",
        "#4a4e55",
        smooth = 6,
    )
    limb_plate(p, "metal_worn", plate, arm = (0.17, 0.4), off = 0.02)
    limb_plate(p, "metal_worn", plate, arm = (0.56, 0.95), leg = (0.57, 0.93), off = 0.022)
    limb_plate(p, "metal_worn", plate, leg = (0.13, 0.42), off = 0.024)
    pads(p, "metal_worn", edge, size = 0.1, layers = 2)
    caps(p, "metal_worn", edge, "lowerleg", 0.078)
    caps(p, "metal_worn", "#4a4e55", "lowerarm", 0.058)
    belt(p, "#2f3238", at = -0.06, high = 0.07, off = 0.028, buckle = edge)
    boots(p, "#4a4e55", top = 0.86, surface = "metal_worn")
    gloves(p, "#2c2f35")
    helmet(p, "metal_worn", plate, kind = "closed")
    y = p.spot["chest"][1] + 0.1
    z = front_of(p, y) + 0.036
    p.fix(
        kit.box((0.05, 0.012, 0.022), (0, 0, 0), "#4fc3ff", bevel = 0, mat = kit.material(glow)),
        "chest",
        (0, y, z),
    )
    behind = front_of(p, y, 0, back = True) - 0.075
    p.fix(
        kit.box(
            (0.24, 0.09, 0.3),
            (0, 0, -0.17),
            plate,
            bevel = 0.03,
            mat = of("metal_worn", "#5b6068", 0.6),
        ),
        "chest",
        (0, y - 0.02, behind),
    )
    for x in (-0.07, 0.07):
        p.fix(
            kit.box((0.02, 0.01, 0.2), (0, 0, -0.1), "#4fc3ff", bevel = 0, mat = kit.material(glow)),
            "chest",
            (x, y - 0.04, behind - 0.045),
        )


def civilian_man(p: Person):
    shirt(p, "fabric", "#d9dadb", off = 0.009, hem = 0.0, neck = 0.02, crease = 0.004)
    p.wear(
        p.where(
            "helper-tights",
            lambda a, g, q: ((a > 0.02) & (a < 0.98))
            | (
                (a <= 0.02)
                & (g > -9)
                & (g < 0.02)
                & (q[:, 1] < p.neck + 0.0)
                & ~((q[:, 2] > 0.02) & (np.abs(q[:, 0]) < 0.035 + 0.02 * (g < -0.4)))
            ),
        ),
        0.022,
        "leather",
        p.spec.get("cloth", "#3a3029"),
        smooth = 3,
        crease = 0.009,
    )
    trousers(p, "fabric", "#33455f", off = 0.012, crease = 0.009, tile = 0.25)
    belt(p, "#2f221a", at = -0.02, off = 0.018)
    boots(p, "#3b3531", top = 0.9)
    p.hair(p.spec["hair"], 0.02)
    p.skin()


def civilian_woman(p: Person):
    shirt(p, "fabric", p.spec.get("cloth", "#7a2f3a"), off = 0.011, hem = 0.16, neck = 0.03, crease = 0.006)
    trousers(p, "fabric", "#2a2c33", off = 0.008, crease = 0.005, tile = 0.25)
    belt(p, "#2f221a", at = 0.0, off = 0.016)
    boots(p, "#2b2624", top = 0.6)
    p.hair(p.spec["hair"], 0.007, long = True)
    p.skin()


ASIA, AFRICA = {"asian": 1.0}, {"african": 1.0}
PEOPLE = {
    "knight": (knight, SWORDS + SHIELDS + AXES[:2], {"sex": "male", "muscle": 0.72, "tall": 1.83, "hair": "#4a3423"}),
    "guard": (guard, SWORDS + SHIELDS + AXES[:2], {"sex": "male", "muscle": 0.62, "tall": 1.78, "hair": "#2e2118", "skin": "#c9946e"}),
    "barbarian": (barbarian, AXES + SWORDS, {"sex": "male", "muscle": 0.98, "weight": 0.62, "tall": 1.92, "hair": "#7a4a26", "eyes": "blue", "skin": "#cf9a76"}),
    "mage": (mage, MAGIC + KNIVES[:1], {"sex": "male", "old": 0.75, "muscle": 0.4, "tall": 1.8, "hair": "#c9c6bf", "eyes": "blue", "skin": "#d3a486"}),
    "rogue": (rogue, KNIVES + SWORDS, {"sex": "male", "muscle": 0.6, "tall": 1.76, "hair": "#241a14", "skin": "#b98560"}),
    "rogue_hooded": (lambda p: rogue(p, True), KNIVES + SWORDS, {"sex": "female", "muscle": 0.6, "tall": 1.7, "hair": "#3a2418", "eyes": "green", "skin": "#d2a283"}),
    "villager_man": (villager_man, AXES[:1] + AXES[4:] + KNIVES[:1], {"sex": "male", "muscle": 0.55, "weight": 0.6, "tall": 1.74, "hair": "#5a3d26", "beard": 0.012}),
    "villager_woman": (villager_woman, MAGIC[:2] + KNIVES[:1] + AXES[4:], {"sex": "female", "tall": 1.65, "hair": "#5b3a22", "eyes": "green", "skin": "#dcab8b"}),
    "elder": (villager_man, MAGIC + AXES[4:], {"sex": "male", "old": 1.0, "muscle": 0.35, "tall": 1.7, "hair": "#cfcbc3", "beard": 0.026, "cloth": "#8b8674", "vest": "#4b4640", "skin": "#cf9f80", "eyes": "blue"}),
    "undead": (undead, [*SWORDS, *SHIELDS, *AXES[:3], *MAGIC[2:], *KNIVES[2:4]], {"sex": "male", "old": 0.9, "muscle": 0.15, "weight": 0.0, "tall": 1.76, "hair": "#3a3a34", "skin": "#8f9680", "eyes": "dead", "grime": 0.6, "stubble": 0}),
    "soldier": (soldier, GUNS, {"sex": "male", "muscle": 0.7, "tall": 1.8, "hair": "#2a2019", "skin": "#c58f6a"}),
    "soldier_woman": (soldier, GUNS, {"sex": "female", "muscle": 0.68, "tall": 1.7, "hair": "#1c1512", "race": AFRICA, "skin": "#7a4f38"}),
    "operative": (operative, LASERS, {"sex": "male", "muscle": 0.7, "tall": 1.85}),
    "operative_red": (operative, LASERS, {"sex": "male", "muscle": 0.75, "tall": 1.85, "plate": "#3b3f46", "edge": "#a3322b", "glow": "glow_red"}),
    "civilian_man": (civilian_man, GUNS, {"sex": "male", "muscle": 0.5, "tall": 1.79, "hair": "#17130f", "race": ASIA, "skin": "#d8ab84"}),
    "civilian_woman": (civilian_woman, GUNS, {"sex": "female", "tall": 1.67, "hair": "#20160f", "race": {"african": 0.5, "caucasian": 0.5}, "skin": "#a8744f"}),
}  # fmt: skip
EYES = {"brown": "#5a3517", "blue": "#5c84a8", "green": "#5f7a4a", "dead": "#c9cbb8"}


def eye(
    out: Path,
    name: str,
    colour: str,
    size: int = 256,
) -> None:
    from PIL import Image

    y, x = np.mgrid[0:size, 0:size] / size * 2 - 1
    r, a = np.hypot(x, y), np.arctan2(y, x)
    look = np.broadcast_to(np.array([0.86, 0.83, 0.8]), (size, size, 3)) * (
        1 - 0.28 * np.clip(r - 0.45, 0, 1)[..., None]
    )
    rays = 0.75 + 0.25 * np.sin(a * 37 + np.sin(a * 11) * 2) * np.clip(r / 0.4, 0, 1)
    iris = (
        people.colour_of(colour)
        * (rays * (1.25 - 0.65 * np.clip((r - 0.3) / 0.13, 0, 1)))[..., None]
    )
    look = np.where((r < 0.44)[..., None], iris, look)
    if name != "dead":
        look = np.where((r < 0.17)[..., None], 0.02, look)
    folder = out / f"eye_{name}"
    folder.mkdir(parents = True, exist_ok = True)
    ones = np.ones((size, size))
    for kind, picture in (
        ("albedo", look),
        ("normal", np.dstack([ones * 0.5, ones * 0.5, ones])),
        ("orm", np.dstack([ones, ones * 0.12, ones * 0])),
    ):
        Image.fromarray((np.clip(picture, 0, 1) * 255).astype(np.uint8)).save(
            folder / f"{kind}.jpg", quality = 90
        )


def main(data: Path, rig: Path, out: Path, names: list[str]) -> None:
    folder = out / "materials"
    folder.mkdir(parents = True, exist_ok = True)
    # Names of surfaces only: their pictures are the kit's.
    kit.SURFACES[:] = [folder]
    kit.photo = _surface
    for name, colour in EYES.items():
        eye(folder, name, colour)
    source, bones = people.Source(data), people.Skeleton(rig)
    kit.clear()
    things = {}
    for name in names or PEOPLE:
        dress, holds, spec = PEOPLE[name]
        person = Person(source, bones, name, spec)
        dress(person)
        for side, node, thing in holds:
            if thing not in things:
                things[thing] = (thing, [part[:6] for part in people.arrays(THINGS[thing]())])
            person.held.append((f"handslot.{side}", node, things[thing], *hold(thing, side)))
        if any(look[0] == f"skin_{name}" for look in person.parts):
            person.paint(folder)
        print(json.dumps(person.save(out / "packs" / "people" / f"{name}.glb")), flush = True)


def hold(thing: str, side: str) -> tuple[list, list]:
    """Where a thing sits in the closed hand, and how it is turned."""
    if thing in ("round", "kite", "tall", "plain"):
        return [0, 0, 0.05], [0, 0, 0, 1]
    if thing in ("rifle", "blaster", "pistol", "laser_pistol", "crossbow", "heavy_crossbow"):
        return [0, 0, 0], [0, 0.70710678, 0, 0.70710678]
    if thing.startswith("book"):
        return [0, 0.09, 0], [0, -0.70710678, -0.70710678, 0]
    return [0, 0, 0], [0, 0, 0, 1] if side == "r" else [0, 1, 0, 0]


def _surface(
    name: str,
    size = None,
    colour = None,
):
    """kit.photo for surfaces of the kit, which are not in this pack."""
    if name not in materials.MATERIALS:
        raise ValueError(name)
    size = size or kit.TILES.get(name, 1.0)
    made = kit.material(f"@{name}|tint|{colour}|{size}", rough = 0.8)
    made["surface"], made["kind"], made["tile"], made["paint"] = (
        name,
        "tint",
        float(size),
        colour or "",
    )
    return made


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
