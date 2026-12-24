# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: the models every new world starts with, made by the kit in Blender.

python nature.py <kit folder> <output folder> [name ...]
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import arms  # noqa: E402
import beasts  # noqa: E402
import kit  # noqa: E402

GREEN, DEEP = "#7fa83f", "#3c6b2c"


def well():
    parts = [
        kit.cylinder(1.15, 0.95, (0, 0, -0.15), "#8e887d", sides = 10, bevel = 0.08),
        kit.cylinder(0.85, 0.05, (0, 0, 0.78), "#1d3440", sides = 10, bevel = 0),
    ]
    for s in (-1, 1):
        parts.append(kit.box((0.18, 0.18, 2.3), (s * 1.0, 0, 0.5), "#6a472c"))
    parts.append(kit.beam((-1, 0, 2.2), (1, 0, 2.2), 0.11, "#7a5638", sides = 6))
    parts.append(kit.cylinder(0.2, 0.3, (0.1, 0, 1.45), "#8a6138", top = 0.24, sides = 8))
    parts.append(kit.beam((0.1, 0, 1.7), (0.1, 0, 2.2), 0.02, "#c9b48a"))
    parts.append(kit.gable(2.1, 1.7, 0.8, (0, 0, 2.65), "#a5482f", over = 0.25, thick = 0.12))
    return kit.join(parts, "well")


def market_stall():
    parts = [
        kit.box((3.0, 1.2, 0.95), (0, 0, 0), "#7d5a39"),
        kit.box((3.2, 1.4, 0.1), (0, 0, 0.95), "#96714a"),
    ]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(
                kit.box((0.13, 0.13, 2.6 if sy > 0 else 2.2), (sx * 1.5, sy * 0.75, 0), "#6a472c")
            )
    for i in range(6):
        x = (i - 2.5) * 0.56
        parts.append(
            kit.solid(
                [
                    (x - 0.28, -1.25, 2.1),
                    (x + 0.28, -1.25, 2.1),
                    (x + 0.28, 0.95, 2.7),
                    (x - 0.28, 0.95, 2.7),
                    (x - 0.28, -1.25, 1.85),
                    (x + 0.28, -1.25, 1.85),
                ],
                [(0, 1, 2, 3), (4, 5, 1, 0)],
                "#c4452f" if i % 2 else "#efe3c8",
                mat = kit.material("cloth", rough = 0.95, double = True),
            )
        )
    for i, c in enumerate(("#d23b2e", "#e8a33a", "#7fa83f", "#b9632f")):
        for k in range(5):
            parts.append(
                kit.ball(
                    0.2,
                    ((i - 1.5) * 0.72 + (k % 3 - 1) * 0.17, (k // 3) * 0.2 - 0.1, 1.13),
                    c,
                    detail = 1,
                )
            )
    return kit.join(parts, "market_stall")


def cart():
    parts = [kit.box((1.5, 2.4, 0.14), (0, 0, 0.8), "#8a643f")]
    for s in (-1, 1):
        parts.append(kit.box((0.1, 2.4, 0.5), (s * 0.72, 0, 0.9), "#7a5638"))
        parts.append(kit.beam((s * 0.5, -1.2, 0.85), (s * 0.4, -2.7, 0.55), 0.07, "#6a472c"))
        for k in range(10):
            a, b = k / 10 * kit.TAU, (k + 1) / 10 * kit.TAU
            from math import cos, sin

            parts.append(
                kit.beam(
                    (s * 0.9, cos(a) * 0.62, 0.66 + sin(a) * 0.62),
                    (s * 0.9, cos(b) * 0.62, 0.66 + sin(b) * 0.62),
                    0.09,
                    "#54381f",
                )
            )
            if k % 2 == 0:
                parts.append(
                    kit.beam(
                        (s * 0.9, 0, 0.66),
                        (s * 0.9, cos(a) * 0.62, 0.66 + sin(a) * 0.62),
                        0.05,
                        "#7a5638",
                    )
                )
    parts.append(kit.ball((1.25, 2.0, 0.8), (0, 0.05, 1.1), "#d8b14e", rough = 0.5, smooth = False))
    return kit.join(parts, "cart")


def campfire():
    from math import cos, sin

    parts = [kit.cylinder(0.85, 0.06, (0, 0, -0.02), "#2e2723", sides = 10, bevel = 0)]
    for k in range(9):
        a = k / 9 * kit.TAU
        parts.append(
            kit.ball(
                (0.42, 0.34, 0.32),
                (cos(a) * 0.85, sin(a) * 0.85, 0.08),
                "#8e887d",
                detail = 1,
                rough = 0.4,
                seed = k,
                smooth = False,
            )
        )
    for k in range(5):
        a = k / 5 * kit.TAU
        parts.append(
            kit.beam(
                (cos(a) * 0.6, sin(a) * 0.6, 0.04),
                (-cos(a) * 0.05, -sin(a) * 0.05, 0.62),
                0.09,
                "#5a3b25",
                sides = 6,
            )
        )
    parts.append(
        kit.ball(
            (0.5, 0.5, 0.2),
            (0, 0, 0.08),
            "#ff8a2a",
            detail = 1,
            mat = kit.material("embers", glow = "#ff6a10", glow_strength = 5),
        )
    )
    return kit.join(parts, "campfire")


def tent():
    w, d, h = 1.7, 2.0, 2.3
    cloth = kit.dressed("fabric") or kit.material("cloth", rough = 0.95, double = True)
    cloth.use_backface_culling = False
    parts = []
    for s in (-1, 1):
        parts.append(
            kit.solid(
                [(s * w, -d, 0), (s * w, d, 0), (0, d, h), (0, -d, h)],
                [(0, 1, 2, 3)],
                "#c9a66b",
                mat = cloth,
            )
        )
        parts.append(
            kit.solid(
                [(s * w, -d, 0), (s * w * 0.4, -d + 0.35, 0), (0, -d, h)],
                [(0, 1, 2)],
                "#b08d55",
                mat = cloth,
            )
        )
        parts.append(
            kit.beam((s * 0.12, s * (d + 0.1), -0.1), (0, s * (d + 0.1), h + 0.35), 0.06, "#6a472c")
        )
    parts.append(kit.solid([(-w, d, 0), (w, d, 0), (0, d, h)], [(0, 1, 2)], "#b08d55", mat = cloth))
    parts.append(kit.beam((0, -d - 0.25, h), (0, d + 0.25, h), 0.06, "#6a472c"))
    parts.append(kit.box((1.6, 2.6, 0.16), (0, 0.3, 0), "#8b3d34", bevel = 0.05))
    return kit.join(parts, "tent")


def fence():
    parts = [kit.box((0.2, 0.2, 1.45), (x, 0, -0.3), "#7a5638") for x in (-1.9, 0, 1.9)]
    parts += [kit.beam((-2.05, 0, z), (2.05, 0, z + 0.04), 0.075, "#8a643f") for z in (0.42, 0.85)]
    return kit.join(parts, "fence")


def lamp_post():
    parts = [
        kit.box((0.2, 0.2, 2.9), (0, 0, -0.2), "#5a3d28"),
        kit.beam((0, 0, 2.5), (0, -0.7, 2.62), 0.07, "#5a3d28"),
    ]
    parts.append(
        kit.box(
            (0.3, 0.3, 0.42),
            (0, -0.62, 2.0),
            "#ffd080",
            bevel = 0.03,
            mat = kit.material("window_lit", glow = "#ffb347", glow_strength = 1.6, rough = 0.4),
        )
    )
    parts.append(kit.cylinder(0.27, 0.2, (0, -0.62, 2.42), "#33302e", top = 0.04, sides = 4))
    parts.append(kit.box((0.36, 0.36, 0.06), (0, -0.62, 1.95), "#33302e"))
    return kit.join(parts, "lamp_post")


def hay():
    parts = [
        kit.box((1.7, 0.95, 0.8), (0, 0, 0), "#d8b14e", bevel = 0.1),
        kit.box((1.5, 0.9, 0.7), (0.15, 0.05, 0.8), "#e2bf62", bevel = 0.1, turn = 12),
    ]
    parts += [kit.box((0.06, 1.0, 0.84), (x, 0, -0.02), "#a5793a", bevel = 0) for x in (-0.45, 0.45)]
    return kit.join(parts, "hay")


def woodpile():
    parts = []
    for row in range(4):
        for k in range(6 - row):
            x = (k - (5 - row) / 2) * 0.36
            z = 0.18 + row * 0.31
            parts.append(kit.beam((x, -0.6, z), (x, 0.6, z), 0.23, "#7a5638", sides = 7))
            parts.append(kit.beam((x, -0.62, z), (x, -0.6, z), 0.19, "#d9b98a", sides = 7))
    return kit.join(parts, "woodpile")


def ruin(kind: str):
    stone = "#a8a294"
    if kind == "arch":
        parts = [kit.box((0.9, 0.9, 3.6), (s * 1.7, 0, -0.3), stone, bevel = 0.1) for s in (-1, 1)]
        parts += [
            kit.box(
                (1.1, 1.1, 0.35), (s * 1.7, 0, 3.2), kit.mix(stone, "#000000", 0.12), bevel = 0.06
            )
            for s in (-1, 1)
        ]
        parts += [
            kit.box(
                (1.45, 0.95, 0.75),
                ((k - 1) * 1.4, 0, 3.55 + (0.22 if k == 1 else 0)),
                stone,
                bevel = 0.1,
            )
            for k in range(3)
        ]
    elif kind == "wall":
        parts = []
        for row in range(4):
            for k in range(5):
                if row >= 2 and k > 4 - row * 0.9:
                    continue
                parts.append(
                    kit.box(
                        (0.96, 0.8, 0.56),
                        ((k - 2) * 1.0 + 0.4 * (row % 2), 0, row * 0.57 - 0.1),
                        kit.mix(stone, "#000000", 0.05 * ((row * 3 + k) % 4)),
                        bevel = 0.07,
                    )
                )
        parts.append(kit.box((1.5, 1.0, 0.08), (-1.2, 0, 2.16), "#6d7f45", bevel = 0.03))
    else:
        tall = 4.2 if kind == "column" else 1.9
        parts = [
            kit.box((1.5, 1.5, 0.45), (0, 0, -0.15), stone, bevel = 0.08),
            kit.cylinder(0.52, tall, (0, 0, 0.3), stone, top = 0.45, sides = 12, bevel = 0),
        ]
        if kind == "column":
            parts.append(kit.box((1.35, 1.35, 0.4), (0, 0, tall + 0.3), stone, bevel = 0.08))
        else:
            lying = kit.cylinder(0.46, 2.0, (0, 0, 0), stone, sides = 12, bevel = 0)
            import math
            from mathutils import Matrix

            lying.data.transform(
                Matrix.Translation((1.7, 0.4, 0.42))
                @ Matrix.Rotation(math.pi / 2, 4, "X")
                @ Matrix.Translation((0, 0, -1))
            )
            parts.append(lying)
    return kit.join(parts, f"ruin_{kind}")


def altar():
    parts = [
        kit.cylinder(2.6 - i * 0.5, 0.28, (0, 0, i * 0.28 - 0.1), "#a8a294", sides = 12, bevel = 0.06)
        for i in range(3)
    ]
    parts.append(kit.box((1.7, 0.95, 0.95), (0, 0, 0.72), "#8f897c", bevel = 0.08))
    parts.append(kit.box((2.0, 1.2, 0.2), (0, 0, 1.66), "#a8a294", bevel = 0.05))
    parts.append(
        kit.ball(
            (0.4, 0.4, 0.62),
            (0, 0, 2.25),
            "#6fe3ff",
            detail = 1,
            smooth = False,
            mat = kit.material("crystal", glow = "#38c8ff", glow_strength = 4, rough = 0.2),
        )
    )
    return kit.join(parts, "altar")


def standing_stone():
    big = kit.rock(5, (1.5, 1.0, 5.2), "#8b8780")
    return kit.join([big, kit.rock(9, (1.1, 0.9, 0.7), "#8b8780")], "standing_stone")


def keep():
    parts = [kit.box((15, 12, 11.5), (0, 0, -0.5), "#a29c90", bevel = 0.1)]
    for s in (-1, 1):
        for t in (-1, 1):
            parts.append(kit.move(kit.tower(2.1, 14, sides = 10), (s * 7.4, t * 5.9, 0)))
    parts.append(kit.move(kit.wall(15, 11.2, 0.8, stone = "#a29c90"), (0, -5.9, 0)))
    parts.append(kit.move(kit.wall(15, 11.2, 0.8, stone = "#a29c90"), (0, 5.9, 0)))
    parts.append(kit.gable(9, 11, 4, (0, 0, 11), "#8a3a2c"))
    parts.append(kit.door((0, -6.32, 0), 2.6, 3.6))
    parts += [kit.window((x, -6.34, 7), 0.9, 1.7) for x in (-4, 0, 4)]
    return kit.join(parts, "keep")


def log_seat():
    return kit.join(
        [
            kit.beam((-0.95, 0, 0.26), (0.95, 0, 0.26), 0.36, "#6a472c", sides = 8),
            kit.beam((-0.97, 0, 0.26), (0.97, 0, 0.26), 0.29, "#d9b98a", sides = 8),
        ],
        "log_seat",
    )


# Things people carry, about half a metre so that they are seen lying in the grass.


def pouch(colour = "#8a5a34"):
    parts = [
        kit.ball((0.42, 0.38, 0.36), (0, 0, 0.17), colour, detail = 2, rough = 0.18),
        kit.cylinder(0.07, 0.14, (0, 0, 0.3), colour, top = 0.14, sides = 8, bevel = 0),
        kit.cylinder(0.088, 0.04, (0, 0, 0.32), "#e0c27a", sides = 8, bevel = 0),
    ]
    return kit.join(parts, "pouch")


def scroll(seal = "#b3322b"):
    parts = [
        kit.beam((-0.26, 0, 0.1), (0.26, 0, 0.1), 0.13, "#ead9ae", sides = 10),
        kit.beam((-0.3, 0, 0.1), (0.3, 0, 0.1), 0.05, "#7a5230", sides = 8),
        kit.beam((-0.035, 0, 0.1), (0.035, 0, 0.1), 0.145, seal, sides = 10),
        kit.cylinder(0.05, 0.03, (0, -0.1, 0.075), seal, sides = 8, bevel = 0.01),
    ]
    return kit.join(parts, "scroll")


def potion(colour: str):
    drink = kit.material("drink" + colour, glow = colour, glow_strength = 0.8, rough = 0.15)
    parts = [
        kit.ball((0.34, 0.34, 0.32), (0, 0, 0.17), colour, mat = drink),
        kit.cylinder(0.065, 0.14, (0, 0, 0.3), "#cfe3e6", top = 0.055, sides = 10, bevel = 0),
        kit.cylinder(0.085, 0.03, (0, 0, 0.42), "#cfe3e6", sides = 10, bevel = 0.01),
        kit.cylinder(0.055, 0.08, (0, 0, 0.44), "#9a6b3f", sides = 8, bevel = 0.01),
        kit.cylinder(0.1, 0.03, (0, 0, 0.3), "#d9b45a", sides = 10, bevel = 0),
    ]
    return kit.join(parts, "potion")


def crystals(colour: str):
    shine = kit.material("crystal" + colour, glow = colour, glow_strength = 1.6, rough = 0.15)
    parts = []
    for x, y, lean_x, lean_y, tall, wide in (
        (0, 0, 0.02, 0.0, 0.5, 0.15),
        (-0.11, 0.03, -0.12, 0.03, 0.34, 0.11),
        (0.11, -0.03, 0.13, -0.04, 0.38, 0.11),
        (0.02, -0.11, 0.02, -0.13, 0.26, 0.09),
    ):
        neck = (x + lean_x * 0.75, y + lean_y * 0.75, tall * 0.75)
        tip = (x + lean_x, y + lean_y, tall)
        parts.append(kit.beam((x, y, 0), neck, wide, colour, sides = 6, mat = shine))
        parts.append(kit.beam(neck, tip, wide, colour, sides = 6, taper = 0.02, mat = shine))
    return kit.join(parts, "crystals")


def gem(colour: str):
    shine = kit.material("gem" + colour, glow = colour, glow_strength = 0.9, rough = 0.08)
    parts = [
        kit.cylinder(0.02, 0.2, (0, 0, 0), colour, top = 0.2, sides = 8, bevel = 0, mat = shine),
        kit.cylinder(0.2, 0.08, (0, 0, 0.2), colour, top = 0.12, sides = 8, bevel = 0, mat = shine),
    ]
    return kit.join(parts, "gem")


def ore(vein: str):
    parts = [kit.rock(4, (0.42, 0.36, 0.3), "#6f6a66", None)]
    shine = kit.material("vein" + vein, rough = 0.3, metal = 0.8)
    for i, at in enumerate(
        ((-0.1, -0.13, 0.2), (0.12, -0.1, 0.16), (0.02, 0.03, 0.29), (0.13, 0.1, 0.2))
    ):
        parts.append(kit.ball(0.12, at, vein, detail = 1, rough = 0.5, seed = i, smooth = False, mat = shine))
    return kit.join(parts, "ore")


def ingots(colour: str):
    shine = kit.material("ingot" + colour, rough = 0.32, metal = 0.85)
    parts = []
    for x, z in ((-0.12, 0), (0.12, 0), (0, 0.11)):
        parts.append(
            kit.solid(
                [
                    (x + sx * w, sy * d, z + h)
                    for h, w, d in ((0, 0.105, 0.22), (0.1, 0.07, 0.18))
                    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
                ],
                [
                    (0, 1, 2, 3),
                    (4, 5, 6, 7),
                    (0, 1, 5, 4),
                    (1, 2, 6, 5),
                    (2, 3, 7, 6),
                    (3, 0, 4, 7),
                ],
                colour,
                mat = shine,
            )
        )
    return kit.join(parts, "ingots")


def pelt(colour = "#8a6a4c"):
    outline = [
        (0.0, -0.42), (0.09, -0.34), (0.12, -0.24), (0.33, -0.33), (0.36, -0.22), (0.2, -0.1),
        (0.19, 0.12), (0.35, 0.25), (0.3, 0.36), (0.1, 0.24), (0.04, 0.3), (0.03, 0.5),
    ]  # fmt: skip
    outline += [(-x, y) for x, y in reversed(outline[1:])]
    low = [(x, y, 0.02) for x, y in outline]
    high = [(x * 0.86, y * 0.86, 0.085) for x, y in outline]
    n = len(outline)
    sides = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    fur = kit.solid(low + high, [*sides, tuple(range(n, 2 * n))], colour)
    back = kit.ball((0.2, 0.62, 0.07), (0, 0, 0.085), kit.mix(colour, "#201812", 0.35), rough = 0.4)
    return kit.join([fur, back], "pelt")


def fang():
    points = [(0, 0, 0.03), (0.09, 0, 0.07), (0.17, 0, 0.16), (0.2, 0, 0.3), (0.18, 0, 0.42)]
    widths = [0.13, 0.12, 0.09, 0.055]
    parts = [
        kit.beam(
            points[i],
            points[i + 1],
            widths[i],
            "#efe6cf",
            sides = 8,
            taper = (widths + [0.004])[i + 1] / widths[i],
        )
        for i in range(4)
    ]
    parts.append(kit.ball(0.15, (0, 0, 0.05), "#b98f6a", detail = 1, rough = 0.3))
    return kit.join(parts, "fang")


def bone():
    parts = [kit.beam((-0.2, 0, 0.07), (0.2, 0, 0.07), 0.07, "#e9e0ca", sides = 8)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(kit.ball(0.11, (sx * 0.23, sy * 0.045, 0.07), "#e9e0ca", detail = 2))
    return kit.join(parts, "bone")


def ring_of(
    points,
    width,
    colour,
    mat,
    sides = 6,
):
    return [
        kit.beam(points[i], points[(i + 1) % len(points)], width, colour, sides = sides, mat = mat)
        for i in range(len(points))
    ]


def key():
    gold = kit.material("gold", rough = 0.3, metal = 0.85)
    round_ = [
        (0, 0.1 * math.cos(i * math.pi / 5), 0.42 + 0.1 * math.sin(i * math.pi / 5))
        for i in range(10)
    ]
    parts = ring_of(round_, 0.045, "#e0b354", gold)
    parts.append(kit.beam((0, 0, 0.02), (0, 0, 0.33), 0.045, "#e0b354", sides = 8, mat = gold))
    for z, long in ((0.03, 0.13), (0.11, 0.1)):
        parts.append(kit.box((0.035, long, 0.045), (0, long / 2, z), "#e0b354", bevel = 0, mat = gold))
    return kit.join(parts, "key")


def ring(stone = "#d6485e"):
    gold = kit.material("gold", rough = 0.3, metal = 0.85)
    round_ = [
        (0.14 * math.cos(i * math.pi / 7), 0, 0.16 + 0.14 * math.sin(i * math.pi / 7))
        for i in range(14)
    ]
    parts = ring_of(round_, 0.04, "#e0b354", gold)
    shine = kit.material("gem" + stone, glow = stone, glow_strength = 0.9, rough = 0.08)
    parts.append(
        kit.ball((0.13, 0.13, 0.11), (0, 0, 0.35), stone, detail = 1, smooth = False, mat = shine)
    )
    return kit.join(parts, "ring")


def herb():
    parts = [kit.beam((0, 0, 0), (0, 0, 0.12), 0.05, "#c9b48a", sides = 8)]
    for i in range(7):
        a = i * 2.4
        out = (math.cos(a) * 0.16, math.sin(a) * 0.16, 0.34 + 0.04 * (i % 3))
        parts.append(kit.beam((0, 0, 0.04), out, 0.018, "#4f7d35", sides = 5))
        parts.append(kit.ball((0.12, 0.12, 0.09), out, "#6f9f3f" if i % 3 else "#b58ad6", detail = 1))
    return kit.join(parts, "herb")


def medikit():
    white, red = kit.photo("paint", colour = "#d9dbdc"), kit.photo("paint", colour = "#b8322c")
    return kit.join(
        [
            kit.box((0.34, 0.13, 0.24), (0, 0, 0), "#d9dbdc", bevel = 0.02, mat = white),
            kit.box((0.13, 0.012, 0.04), (0, -0.066, 0.1), "#b8322c", bevel = 0, mat = red),
            kit.box((0.04, 0.012, 0.13), (0, -0.0665, 0.055), "#b8322c", bevel = 0, mat = red),
            kit.box(
                (0.1, 0.03, 0.03),
                (0, 0, 0.24),
                "#3a3d42",
                bevel = 0.008,
                mat = kit.photo("paint", colour = "#3a3d42"),
            ),
        ],
        "medikit",
    )


def ammo_box():
    green, dark = kit.photo("metal_worn", colour = "#5c6244"), kit.photo("paint", colour = "#2b2d30")
    parts = [
        kit.box((0.3, 0.15, 0.17), (0, 0, 0), "#5c6244", bevel = 0.008, mat = green),
        kit.box((0.315, 0.165, 0.035), (0, 0, 0.165), "#5c6244", bevel = 0.008, mat = green),
        kit.box((0.05, 0.02, 0.07), (0, -0.082, 0.12), "#2b2d30", bevel = 0.004, mat = dark),
        kit.beam((-0.07, 0, 0.215), (0.07, 0, 0.215), 0.009, "#2b2d30", sides = 8, mat = dark),
    ]
    return kit.join(parts, "ammo_box")


MODELS = {
    "tree_oak_a": lambda: kit.tree(1, 9.5, leaves = GREEN, shade = DEEP),
    "tree_oak_b": lambda: kit.tree(2, 8, leaves = "#8fb045", shade = "#466f2c"),
    "tree_oak_c": lambda: kit.tree(5, 11, leaves = "#72993a", shade = "#355f2b"),
    "tree_birch_a": lambda: kit.tree(
        3, 9, kind = "birch", leaves = "#a9bf4d", shade = "#5f8434", bark = "#d9d3c4"
    ),
    "tree_birch_b": lambda: kit.tree(
        8, 7.5, kind = "birch", leaves = "#b9c456", shade = "#6b8a38", bark = "#d9d3c4"
    ),
    "tree_pine_a": lambda: kit.tree(1, 12, kind = "pine", leaves = "#5d8a4c", shade = "#22452f"),
    "tree_pine_b": lambda: kit.tree(4, 9, kind = "pine", leaves = "#6a9650", shade = "#284d32"),
    "tree_pine_c": lambda: kit.tree(6, 14.5, kind = "pine", leaves = "#558247", shade = "#1f402c"),
    "tree_pine_snow_a": lambda: kit.tree(2, 11, kind = "pine", leaves = "#f2f7fc", shade = "#4d7268"),
    "tree_pine_snow_b": lambda: kit.tree(5, 8.5, kind = "pine", leaves = "#ffffff", shade = "#5d8076"),
    "palm_a": lambda: kit.palm(1, 7.5),
    "palm_b": lambda: kit.palm(4, 5.5),
    "cactus_a": lambda: kit.cactus(1, 3.4),
    "cactus_b": lambda: kit.cactus(5, 2.2),
    "tree_autumn": lambda: kit.tree(7, 9, leaves = "#d9822b", shade = "#8c3f1c"),
    "tree_blossom": lambda: kit.tree(9, 7.5, leaves = "#f3b6cd", shade = "#b9688c"),
    "bush_a": lambda: kit.tree(11, 1.3, kind = "bush", leaves = GREEN, shade = DEEP),
    "bush_b": lambda: kit.tree(12, 1.8, kind = "bush", leaves = "#6d9440", shade = "#33582a"),
    "fern": lambda: kit.fern(1),
    "flowers_a": lambda: kit.flowers(1, "#f2cf3f"),
    "flowers_b": lambda: kit.flowers(2, "#e9e4f5"),
    "flowers_c": lambda: kit.flowers(3, "#d6485e"),
    "rock_a": lambda: kit.rock(1, (1.8, 1.4, 1.1)),
    "rock_b": lambda: kit.rock(2, (1.3, 1.6, 1.5)),
    "rock_c": lambda: kit.rock(3, (2.6, 1.8, 1.2)),
    "rock_dry_a": lambda: kit.rock(4, (1.9, 1.5, 1.2), "#b58a5e", None),
    "rock_dry_b": lambda: kit.rock(7, (1.4, 1.7, 2.1), "#a87a50", None),
    "rock_dry_c": lambda: kit.rock(8, (3.0, 2.1, 1.0), "#c0986a", None),
    "house_a": lambda: kit.house(6.5, 7.5, 1, seed = 1),
    "house_b": lambda: kit.house(6.2, 7, 2, seed = 2, roof = "#6d5a48", walls = "#d9cbb0"),
    "house_c": lambda: kit.house(8, 6.5, 1, seed = 3, roof = "#7d6a3c", walls = "#cfc6b4"),
    "castle_tower": lambda: kit.tower(),
    "castle_wall": lambda: kit.wall(),
    "keep": keep,
    "well": well,
    "market_stall": market_stall,
    "cart": cart,
    "campfire": campfire,
    "tent": tent,
    "fence": fence,
    "lamp_post": lamp_post,
    "hay": hay,
    "woodpile": woodpile,
    "log_seat": log_seat,
    "ruin_arch": lambda: ruin("arch"),
    "ruin_wall": lambda: ruin("wall"),
    "ruin_column": lambda: ruin("column"),
    "ruin_column_broken": lambda: ruin("broken"),
    "altar": altar,
    "standing_stone": standing_stone,
    "deer": lambda: kit.quadruped(
        length = 1.45,
        height = 1.15,
        bulk = 0.46,
        neck = 0.6,
        head = 0.4,
        tail = 0.16,
        horns = "antlers",
        hooves = True,
        waist = 0.8,
        ears = 0.17,
    ),
    "wolf": lambda: kit.quadruped(
        length = 1.3,
        height = 0.88,
        bulk = 0.46,
        neck = 0.34,
        head = 0.46,
        tail = 0.5,
        colour = "#6e6a66",
        belly = "#c9c2b6",
        snout = 0.72,
        brush = 0.55,
        ears = 0.13,
        waist = 0.78,
    ),
    "dog": lambda: kit.quadruped(
        length = 0.95,
        height = 0.66,
        bulk = 0.36,
        neck = 0.26,
        head = 0.4,
        tail = 0.32,
        colour = "#b98247",
        belly = "#f1e3c8",
        snout = 0.55,
        ears = 0.16,
        floppy = True,
        brush = 0.15,
        muzzle = 0.18,
        legs = "#e6d3b0",
    ),
    "puppy": lambda: kit.quadruped(
        length = 0.52,
        height = 0.38,
        bulk = 0.26,
        neck = 0.15,
        head = 0.34,
        tail = 0.17,
        colour = "#e2b878",
        belly = "#fff3dc",
        snout = 0.36,
        ears = 0.13,
        floppy = True,
        muzzle = 0.18,
        legs = "#f4e0ba",
        waist = 0.98,
    ),
    "husky": lambda: kit.quadruped(
        length = 1.0,
        height = 0.68,
        bulk = 0.38,
        neck = 0.26,
        head = 0.4,
        tail = 0.36,
        colour = "#4c5560",
        belly = "#f3f1ec",
        snout = 0.55,
        ears = 0.12,
        brush = 0.7,
        muzzle = 0.16,
        legs = "#e9e5dc",
    ),
    "cat": lambda: kit.quadruped(
        length = 0.52,
        height = 0.34,
        bulk = 0.18,
        neck = 0.13,
        head = 0.24,
        tail = 0.36,
        colour = "#d98a3d",
        belly = "#fbe9d2",
        snout = 0.2,
        ears = 0.085,
        muzzle = 0.13,
        legs = "#e9b981",
    ),
    "cat_black": lambda: kit.quadruped(
        length = 0.52,
        height = 0.34,
        bulk = 0.18,
        neck = 0.13,
        head = 0.24,
        tail = 0.36,
        colour = "#2c2a30",
        belly = "#3d3a42",
        snout = 0.2,
        ears = 0.085,
        muzzle = 0.13,
    ),
    "sheep": lambda: kit.quadruped(
        length = 1.1,
        height = 0.85,
        bulk = 0.6,
        neck = 0.26,
        head = 0.36,
        tail = 0.12,
        colour = "#ece6d8",
        belly = "#e0d8c6",
        legs = "#3a322d",
        woolly = 1,
        hooves = True,
        floppy = True,
        ears = 0.1,
        snout = 0.45,
    ),
    "ram": lambda: kit.quadruped(
        length = 1.2,
        height = 0.95,
        bulk = 0.66,
        neck = 0.3,
        head = 0.4,
        tail = 0.12,
        colour = "#d8ccb4",
        belly = "#c9bb9f",
        legs = "#3a322d",
        horns = "curved",
        woolly = 1,
        hooves = True,
        ears = 0.08,
        snout = 0.5,
    ),
    "cow": lambda: kit.quadruped(
        length = 1.9,
        height = 1.35,
        bulk = 0.84,
        neck = 0.36,
        head = 0.6,
        tail = 0.5,
        colour = "#f1ece2",
        belly = "#e7dccb",
        patches = "#3b2d27",
        legs = "#d9cfbf",
        horns = "small",
        hooves = True,
        floppy = True,
        ears = 0.17,
        muzzle = 0.24,
        snout = 0.55,
        waist = 1.0,
    ),
    "pig": lambda: kit.quadruped(
        length = 1.15,
        height = 0.72,
        bulk = 0.58,
        neck = 0.16,
        head = 0.44,
        tail = 0.1,
        colour = "#eba79c",
        belly = "#f6c8bd",
        legs = "#dd9488",
        hooves = True,
        floppy = True,
        ears = 0.12,
        muzzle = 0.21,
        snout = 0.42,
        waist = 1.04,
    ),
    "horse": lambda: kit.quadruped(
        length = 2.0,
        height = 1.55,
        bulk = 0.7,
        neck = 0.85,
        head = 0.62,
        tail = 0.75,
        colour = "#8a5230",
        belly = "#95603b",
        snout = 0.95,
        muzzle = 0.21,
        hooves = True,
        mane = "#2d1d15",
        legs = "#4a2c1c",
        brush = 0.25,
        ears = 0.12,
        waist = 0.92,
    ),
    "horse_white": lambda: kit.quadruped(
        length = 2.0,
        height = 1.55,
        bulk = 0.7,
        neck = 0.85,
        head = 0.62,
        tail = 0.75,
        colour = "#ece8e0",
        belly = "#e2dcd2",
        snout = 0.95,
        muzzle = 0.21,
        hooves = True,
        mane = "#c9c2b6",
        legs = "#cfc8bc",
        brush = 0.25,
        ears = 0.12,
        waist = 0.92,
    ),
    "bear": lambda: kit.quadruped(
        length = 1.75,
        height = 1.2,
        bulk = 0.92,
        neck = 0.32,
        head = 0.62,
        tail = 0.08,
        colour = "#5a4030",
        belly = "#8a6a50",
        ears = 0.14,
        round_ears = True,
        snout = 0.5,
        muzzle = 0.18,
        waist = 1.0,
    ),
    "fox": lambda: kit.quadruped(
        length = 0.75,
        height = 0.44,
        bulk = 0.24,
        neck = 0.2,
        head = 0.29,
        tail = 0.45,
        colour = "#c8642a",
        belly = "#f4e6d2",
        legs = "#3a2a20",
        snout = 0.66,
        brush = 1.0,
        ears = 0.1,
        muzzle = 0.13,
        waist = 0.8,
    ),
    "spider": beasts.spider,
    "spider_poison": lambda: beasts.spider("#2f3b2a", "#9fd63a"),
    "slime": beasts.slime,
    "slime_blue": lambda: beasts.slime("#4a9fe0"),
    "slime_red": lambda: beasts.slime("#e0564a"),
    "dragon": beasts.dragon,
    "dragon_green": lambda: beasts.dragon("#3d6b34", "#cdbf7a", "#7a9a3c"),
    "dragon_frost": lambda: beasts.dragon("#5c86a8", "#e6eef2", "#a9cfe4", "#f4f8fa"),
    "pouch": pouch,
    "scroll": scroll,
    "scroll_blue": lambda: scroll("#2f62b8"),
    "potion_red": lambda: potion("#d8322e"),
    "potion_blue": lambda: potion("#2f6fe0"),
    "potion_green": lambda: potion("#4fae3a"),
    "crystals_blue": lambda: crystals("#46b8ff"),
    "crystals_red": lambda: crystals("#ff4a4a"),
    "crystals_violet": lambda: crystals("#b06cff"),
    "gem_red": lambda: gem("#e8364a"),
    "gem_green": lambda: gem("#35c46a"),
    "ore_iron": lambda: ore("#c08a62"),
    "ore_gold": lambda: ore("#f0c04a"),
    "ingots_iron": lambda: ingots("#aeb6bd"),
    "ingots_gold": lambda: ingots("#e8b94a"),
    "pelt": pelt,
    "fang": fang,
    "bone": bone,
    "key": key,
    "ring": ring,
    "herb": herb,
}
if kit.surfaces():  # these are only made with real surfaces
    MODELS |= {
        "gun_rifle": arms.rifle,
        "gun_blaster": lambda: arms.rifle(False),
        "gun_pistol": arms.pistol,
        "gun_laser_pistol": lambda: arms.pistol(False),
        "gun_shotgun": arms.shotgun,
        "gun_sniper": arms.sniper,
        "gun_launcher": arms.launcher,
        "steel_sword": arms.sword,
        "steel_greatsword": lambda: arms.sword(1.12, 0.066, 0.26, 0.27),
        "steel_dagger": arms.dagger,
        "steel_axe": arms.axe,
        "steel_greataxe": lambda: arms.axe(1.1, 0.22, True),
        "steel_crossbow": lambda: arms.crossbow(True),
        "wizard_staff": arms.staff,
        "wizard_wand": arms.wand,
        "shield_round": lambda: arms.shield("round", "#8a3b2e"),
        "shield_kite": lambda: arms.shield("kite", "#35508a", 0.66),
        "shield_tall": lambda: arms.shield("tall", "#6a2f2b", 0.6),
        "medikit": medikit,
        "ammo_box": ammo_box,
    }

# What a realistic world uses in place of the model of the same name.
REAL = [
    name
    for name in MODELS
    if name.startswith(
        ("tree_", "bush_", "rock_", "house_", "castle_", "ruin_", "standing", "palm", "fence", "wood", "log", "lamp")
    )
    or name in ("keep", "well", "market_stall", "cart", "tent", "altar", "campfire")
]  # fmt: skip

if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(parents = True, exist_ok = True)
    chosen = sys.argv[3:]
    if chosen[:1] == ["real"]:  # the same models, with real surfaces
        kit.realistic()
        chosen = chosen[1:] or REAL
    for name in chosen or MODELS:
        kit.clear()
        MODELS[name]()
        print(json.dumps({"name": name, **kit.export(str(out / f"{name}.glb"))}), flush = True)
