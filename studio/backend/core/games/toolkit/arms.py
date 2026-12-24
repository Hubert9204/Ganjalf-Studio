# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: weapons and shields with real surfaces, the grip at the origin, the blade upwards.
Firearms and crossbows point to -Y, as every model's front does."""

from __future__ import annotations

import math

import kit
import numpy as np

STEEL, IRON, BRASS = "#aeb3b9", "#7e8389", "#b08d4a"
LEATHER, DARK, WOOD = "#6e4a2e", "#33271f", "#6b4a30"


def metal(colour = STEEL):
    return kit.photo("metal_brushed", 0.5, colour = colour)


def of(
    surface: str,
    colour: str,
    size: "float | None" = None,
):
    return kit.photo(surface, size, colour = colour)


# ---------------------------------------------------------------- weapons, grip at 0, blade upwards


def blade(
    long: float,
    wide: float,
    thick: float,
    colour = STEEL,
    tip = 0.12,
):
    """A double-edged blade with a ridge down its middle."""
    w, t, top = wide / 2, thick / 2, long * (1 - tip)
    ring = lambda z, k: [(-w * k, 0, z), (0, -t * k, z), (w * k, 0, z), (0, t * k, z)]  # noqa: E731
    points = ring(0, 1) + ring(top, 0.82) + [(0, 0, long)]
    faces = [(i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)] + [
        (i + 4, (i + 1) % 4 + 4, 8) for i in range(4)
    ]
    return kit.solid(points, faces, colour, mat = metal(colour))


def sword(
    long = 0.78,
    wide = 0.055,
    grip = 0.11,
    guard = 0.2,
):
    up = grip * 0.55
    return kit.join([
        kit.move(blade(long, wide, 0.011), (0, 0, up + 0.02)),
        kit.box((guard, 0.026, 0.022), (0, 0, up), BRASS, bevel = 0.006, mat = metal(BRASS)),
        kit.cylinder(0.0145, grip, (0, 0, up - grip), DARK, sides = 10, bevel = 0, mat = of("leather", "#4a3224", 0.2)),
        kit.lathe([(0, 0), (0.02, 0.008), (0.024, 0.022), (0.016, 0.038), (0.008, 0.042)], (0, 0, up - grip - 0.04), BRASS, sides = 12, mat = metal(BRASS)),
    ], "sword")  # fmt: skip


def dagger():
    return sword(0.27, 0.034, 0.1, 0.09)


def axe(
    long = 0.62,
    head = 0.17,
    double = False,
):
    low = -0.18 if not double else -0.42
    parts = [
        kit.cylinder(0.014, long, (0, 0, low), WOOD, top = 0.0165, sides = 9, bevel = 0, mat = of("wood_fine", "#7a5637", 0.5)),
        kit.box((0.05, 0.036, 0.075), (0, 0, low + long - 0.09), IRON, bevel = 0.006, mat = metal(IRON)),
    ]  # fmt: skip
    z = low + long - 0.052
    for side in (1, -1) if double else (1,):
        edge = [
            (side * (0.02 + head * math.cos(a)), z + head * 0.86 * math.sin(a))
            for a in np.linspace(-0.95, 0.95, 9)
        ]
        points = [(side * 0.02, y, z + s * 0.024) for s in (-1, 1) for y in (-0.013, 0.013)] + [
            (x, 0, h) for x, h in edge
        ]
        faces = (
            [(0, 1, 4), (2, 3, 12)]
            + [(0 if i < 4 else 2, 4 + i, 5 + i) for i in range(8)]
            + [(1 if i < 4 else 3, 5 + i, 4 + i) for i in range(8)]
        )
        faces += [(0, 8, 2), (1, 3, 8)]
        parts.append(kit.solid(points, faces, STEEL, mat = metal(STEEL)))
    return kit.join(parts, "axe")


def shield(
    kind: str,
    face: str,
    across = 0.62,
):
    """Held by its middle, looking to -Y."""
    wood, rim = of("wood_planks", face, 0.5), metal(IRON)
    r = across / 2
    if kind == "round":
        outline = [
            (math.cos(a) * r, math.sin(a) * r)
            for a in np.linspace(0, 2 * math.pi, 28, endpoint = False)
        ]
    else:
        side = (
            [(1.0, 0.95), (1.0, 0.2), (0.93, -0.25), (0.72, -0.72), (0.4, -1.1), (0, -1.38)]
            if kind == "kite"
            else [(1.0, 1.25), (1.0, 0), (1.0, -1.25)]
        )
        outline = [(x * r * 0.86, z * r) for x, z in side]
        outline += [(-x, z) for x, z in reversed(outline) if x > 0]
        outline = [(0, outline[0][1] * 1.03), *outline]
    n, dish = len(outline), 0.055
    curve = lambda x, z: dish * (1 - (x * x + z * z) / (r * r * 1.6))  # noqa: E731
    front = [
        (x * k, -curve(x * k, z * k) - 0.014, z * k) for k in (1.0, 0.55) for x, z in outline
    ] + [(0, -dish - 0.014, 0)]
    back = [(x * k, -curve(x * k, z * k), z * k) for k in (1.0, 0.55) for x, z in outline] + [
        (0, -dish, 0)
    ]
    f, m = [], 2 * n + 1
    for i in range(n):
        j = (i + 1) % n
        f += [
            (j, i, i + n, j + n),
            (j + n, i + n, 2 * n),
            (m + i, m + j, m + j + n, m + i + n),
            (m + i + n, m + j + n, m + 2 * n),
            (i, j, m + j, m + i),
        ]
    parts = [kit.solid(front + back, f, face, mat = wood)]
    for i in range(n):
        a, b = outline[i], outline[(i + 1) % n]
        parts.append(
            kit.beam(
                (a[0], -curve(*a) - 0.008, a[1]),
                (b[0], -curve(*b) - 0.008, b[1]),
                0.013,
                IRON,
                sides = 6,
                mat = rim,
            )
        )
    parts.append(
        kit.ball((0.17, 0.09, 0.17), (0, -dish - 0.012, 0), STEEL, detail = 2, mat = metal(STEEL))
    )
    parts.append(
        kit.beam(
            (-0.07, 0.02, 0), (0.07, 0.02, 0), 0.014, DARK, sides = 6, mat = of("leather", DARK, 0.2)
        )
    )
    return kit.join(parts, "shield")


def staff():
    parts = [
        kit.cylinder(
            0.017,
            1.62,
            (0, 0, -0.95),
            WOOD,
            top = 0.02,
            sides = 9,
            bevel = 0,
            mat = of("bark", "#7d5f45", 0.5),
        )
    ]
    for k in range(4):
        a = k / 4 * math.tau
        tip = (math.cos(a) * 0.052, math.sin(a) * 0.052, 0.76)
        parts += [
            kit.beam((0, 0, 0.64), tip, 0.011, WOOD, sides = 6, mat = of("bark", "#7d5f45", 0.5)),
            kit.beam(
                tip,
                (math.cos(a) * 0.02, math.sin(a) * 0.02, 0.86),
                0.009,
                WOOD,
                sides = 6,
                mat = of("bark", "#7d5f45", 0.5),
            ),
        ]
    gem = kit.ball(
        (0.07, 0.07, 0.09),
        (0, 0, 0.765),
        "#6fd0ff",
        detail = 1,
        smooth = False,
        mat = kit.material("glow_blue"),
    )
    return kit.join([*parts, gem], "staff")


def wand():
    tip = kit.ball(0.022, (0, 0, 0.3), "#6fd0ff", detail = 1, mat = kit.material("glow_blue"))
    return kit.join(
        [
            kit.cylinder(
                0.011,
                0.36,
                (0, 0, -0.07),
                WOOD,
                top = 0.005,
                sides = 8,
                bevel = 0,
                mat = of("wood_fine", "#5a3c26", 0.3),
            ),
            tip,
        ],
        "wand",
    )


def book(opened: bool):
    cover, page = of("leather", "#5a2f28", 0.25), of("plaster", "#e6dcc0", 0.5)
    if not opened:
        return kit.join(
            [
                kit.box((0.17, 0.045, 0.23), (0, 0, -0.11), "#5a2f28", bevel = 0.005, mat = cover),
                kit.box((0.16, 0.036, 0.222), (0.008, 0, -0.106), "#e6dcc0", bevel = 0, mat = page),
            ],
            "book",
        )
    halves = []
    for s in (-1, 1):
        half = kit.join(
            [
                kit.box(
                    (0.17, 0.012, 0.23),
                    (s * 0.086, 0.012, -0.115),
                    "#5a2f28",
                    bevel = 0.003,
                    mat = cover,
                ),
                kit.box(
                    (0.16, 0.018, 0.22),
                    (s * 0.082, -0.002, -0.11),
                    "#e6dcc0",
                    bevel = 0.003,
                    mat = page,
                ),
            ],
            "half",
        )
        halves.append(kit.move(half, (0, 0, 0), 14 * s))
    return kit.join(halves, "book_open")


def crossbow(big: bool):
    """Points to -Y."""
    k = 1.25 if big else 0.8
    stock = of("wood_fine", "#74502f", 0.4)
    parts = [
        kit.box((0.042, 0.62 * k, 0.05), (0, -0.12 * k, 0.012), WOOD, bevel = 0.01, mat = stock),
        kit.box((0.03, 0.045, 0.11), (0, 0.02, -0.075), WOOD, bevel = 0.008, mat = stock),
    ]
    arm = [(x * k, (-0.38 + 0.55 * x * x) * k, 0.045) for x in np.linspace(-0.36, 0.36, 9)]
    parts += [kit.beam(a, b, 0.0135, IRON, sides = 6, mat = metal(IRON)) for a, b in zip(arm, arm[1:])]
    nock = (0, -0.05 * k, 0.066)
    parts += [
        kit.beam(end, nock, 0.0025, "#d8ceb4", sides = 4, mat = of("fabric", "#cfc4a8", 0.2))
        for end in (arm[0], arm[-1])
    ]
    parts += [
        kit.beam(nock, (0, -0.46 * k, 0.066), 0.0045, WOOD, sides = 6, mat = stock),
        kit.beam(
            (0, -0.46 * k, 0.066), (0, -0.5 * k, 0.066), 0.009, IRON, sides = 6, mat = metal(IRON)
        ),
    ]
    return kit.join(parts, "crossbow")


def rifle(modern: bool = True):
    """Points to -Y, held by the grip."""
    body = "#2b2d30" if modern else "#c9ccd0"
    steel, grip = (
        of("metal_worn" if not modern else "paint", body, 0.6),
        of("leather", "#1d1e20", 0.12),
    )
    b = lambda size, at, mat = steel, bevel = 0.006: kit.box(size, at, body, bevel = bevel, mat = mat)  # noqa: E731
    parts = [
        b((0.044, 0.3, 0.07), (0, -0.08, 0.03)), b((0.05, 0.25, 0.052), (0, -0.33, 0.036), grip),
        b((0.034, 0.05, 0.12), (0, 0.012, -0.075), grip), b((0.03, 0.062, 0.15), (0, -0.13, -0.1), steel),
        b((0.036, 0.2, 0.045), (0, 0.16, 0.045)), b((0.042, 0.045, 0.125), (0, 0.255, -0.02), grip),
        b((0.03, 0.12, 0.042), (0, -0.08, 0.098), of("metal_brushed", "#3a3d42", 0.4)),
        kit.beam((0, -0.45, 0.06), (0, -0.66, 0.06), 0.0105, IRON, sides = 10, mat = metal("#5b5f65")),
        kit.beam((0, -0.63, 0.06), (0, -0.7, 0.06), 0.0165, IRON, sides = 10, mat = metal("#3a3d42")),
    ]  # fmt: skip
    if not modern:
        parts += [
            kit.box(
                (0.05, 0.16, 0.007),
                (0, -0.33, 0.09),
                "#4fc3ff",
                bevel = 0,
                mat = kit.material("glow_blue"),
            ),
            kit.box(
                (0.047, 0.05, 0.02),
                (0, -0.05, 0.05),
                "#4fc3ff",
                bevel = 0,
                mat = kit.material("glow_blue"),
            ),
        ]
    return kit.join(parts, "rifle")


def pistol(modern: bool = True):
    body, steel = (
        "#2b2d30" if modern else "#c9ccd0",
        of("paint" if modern else "metal_worn", "#2b2d30" if modern else "#c9ccd0", 0.4),
    )
    parts = [
        kit.box((0.028, 0.19, 0.036), (0, -0.065, 0.035), body, bevel = 0.005, mat = steel),
        kit.box(
            (0.026, 0.05, 0.115),
            (0, 0.008, -0.07),
            body,
            bevel = 0.007,
            mat = of("leather", "#1d1e20", 0.12),
        ),
        kit.box((0.022, 0.13, 0.02), (0, -0.075, 0.017), body, bevel = 0.003, mat = steel),
        kit.beam((0, -0.05, 0.05), (0, -0.172, 0.053), 0.007, IRON, sides = 8, mat = metal("#54585e")),
    ]
    if not modern:
        parts.append(
            kit.box(
                (0.03, 0.08, 0.005),
                (0, -0.09, 0.058),
                "#4fc3ff",
                bevel = 0,
                mat = kit.material("glow_blue"),
            )
        )
    return kit.join(parts, "pistol")


def mug():
    parts = [
        kit.lathe(
            [(0.036, 0), (0.041, 0.012), (0.039, 0.1), (0.035, 0.1), (0.034, 0.075), (0, 0.075)],
            (0.07, 0, -0.05),
            WOOD,
            sides = 14,
            mat = of("wood_planks", "#7a5637", 0.2),
        )
    ]
    parts += [
        kit.beam((0.035, 0, 0.035), (0, 0, 0.03), 0.008, IRON, sides = 6, mat = metal(IRON)),
        kit.beam((0, 0, 0.03), (0, 0, -0.03), 0.009, IRON, sides = 6, mat = metal(IRON)),
        kit.beam((0, 0, -0.03), (0.035, 0, -0.035), 0.008, IRON, sides = 6, mat = metal(IRON)),
    ]
    return kit.join(parts, "mug")


def shotgun():
    body, steel, wood = "#33363b", metal("#5b5f65"), of("wood_fine", "#6b452b", 0.4)
    parts = [
        kit.box((0.04, 0.24, 0.06), (0, -0.06, 0.02), body, bevel = 0.006, mat = of("metal_brushed", "#4a4e54", 0.5)),
        kit.beam((0, -0.16, 0.062), (0, -0.74, 0.062), 0.0125, IRON, sides = 12, mat = steel),
        kit.beam((0, -0.16, 0.034), (0, -0.66, 0.034), 0.012, IRON, sides = 12, mat = steel),
        kit.box((0.044, 0.19, 0.046), (0, -0.42, 0.01), WOOD, bevel = 0.012, mat = wood),
        kit.beam((0, 0.05, 0.03), (0, 0.36, -0.035), 0.026, WOOD, sides = 8, taper = 1.5, mat = wood),
        kit.box((0.012, 0.012, 0.012), (0, -0.73, 0.073), BRASS, bevel = 0, mat = metal(BRASS)),
        kit.beam((0, 0.0, 0.005), (0, -0.05, -0.02), 0.004, IRON, sides = 6, mat = steel),
    ]  # fmt: skip
    return kit.join(parts, "shotgun")


def sniper():
    body, dark = "#4a4d3c", of("paint", "#2b2d30", 0.6)
    skin = of("paint", body, 0.6)
    b = lambda size, at, mat = skin, bevel = 0.006: kit.box(size, at, body, bevel = bevel, mat = mat)  # noqa: E731
    parts = [
        b((0.042, 0.42, 0.06), (0, -0.12, 0.02)), b((0.034, 0.05, 0.115), (0, 0.012, -0.08)), b((0.032, 0.07, 0.08), (0, -0.12, -0.045), dark),
        b((0.036, 0.26, 0.05), (0, 0.2, 0.015)), b((0.04, 0.05, 0.13), (0, 0.33, -0.035)), b((0.03, 0.14, 0.02), (0, 0.2, 0.066)),
        kit.beam((0, -0.32, 0.055), (0, -0.98, 0.055), 0.0115, IRON, sides = 12, mat = metal("#3f4348")),
        kit.beam((0, -0.95, 0.055), (0, -1.04, 0.055), 0.019, IRON, sides = 10, mat = metal("#3a3d42")),
        kit.beam((0, 0.05, 0.125), (0, -0.21, 0.125), 0.018, IRON, sides = 16, mat = dark),
        kit.beam((0, -0.19, 0.125), (0, -0.27, 0.125), 0.026, IRON, sides = 16, mat = dark),
        kit.beam((0, 0.1, 0.125), (0, 0.04, 0.125), 0.023, IRON, sides = 16, mat = dark),
        kit.box((0.012, 0.03, 0.03), (0, 0.0, 0.08), body, bevel = 0, mat = dark), kit.box((0.012, 0.03, 0.03), (0, -0.14, 0.08), body, bevel = 0, mat = dark),
    ]  # fmt: skip
    return kit.join(parts, "sniper")


def launcher():
    tube = of("paint", "#565b3e", 0.8)
    parts = [
        kit.beam((0, 0.34, 0.09), (0, -0.62, 0.09), 0.052, IRON, sides = 20, mat = tube),
        kit.beam((0, -0.6, 0.09), (0, -0.7, 0.09), 0.064, IRON, sides = 20, mat = of("paint", "#2b2d30", 0.6)),
        kit.beam((0, 0.42, 0.09), (0, 0.32, 0.09), 0.066, IRON, sides = 20, mat = of("paint", "#2b2d30", 0.6)),
        kit.box((0.034, 0.05, 0.13), (0, 0.01, -0.08), DARK, bevel = 0.006, mat = of("leather", "#1d1e20", 0.12)),
        kit.box((0.034, 0.045, 0.11), (0, -0.28, -0.06), DARK, bevel = 0.006, mat = of("leather", "#1d1e20", 0.12)),
        kit.box((0.02, 0.09, 0.07), (0.055, -0.12, 0.13), DARK, bevel = 0.004, mat = of("paint", "#2b2d30", 0.6)),
    ]  # fmt: skip
    return kit.join(parts, "launcher")
