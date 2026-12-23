# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: the models every new world starts with, made by the kit in Blender.

python nature.py <kit folder> <output folder> [name ...]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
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
    cloth = kit.material("cloth", rough = 0.95, double = True)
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
        length = 1.45, height = 1.15, bulk = 0.42, neck = 0.6, head = 0.36, horns = "antlers"
    ),
    "wolf": lambda: kit.quadruped(
        length = 1.3,
        height = 0.85,
        bulk = 0.38,
        neck = 0.32,
        head = 0.36,
        tail = 0.5,
        colour = "#6e6a66",
        belly = "#b9b2a6",
        snout = 0.7,
    ),
    "sheep": lambda: kit.quadruped(
        length = 1.1,
        height = 0.85,
        bulk = 0.62,
        neck = 0.25,
        head = 0.32,
        tail = 0.12,
        colour = "#ece6d8",
        belly = "#d8cfbd",
        legs = "#3a322d",
        horns = "curved",
        woolly = 1,
    ),
    "horse": lambda: kit.quadruped(
        length = 2.1,
        height = 1.55,
        bulk = 0.62,
        neck = 0.8,
        head = 0.5,
        tail = 0.6,
        colour = "#7a4a2b",
        belly = "#8a5a38",
        snout = 0.9,
    ),
    "bear": lambda: kit.quadruped(
        length = 1.9,
        height = 1.2,
        bulk = 0.85,
        neck = 0.3,
        head = 0.48,
        tail = 0.08,
        colour = "#5a4030",
        belly = "#6e5240",
        ears = 0.12,
    ),
    "fox": lambda: kit.quadruped(
        length = 0.75,
        height = 0.42,
        bulk = 0.2,
        neck = 0.18,
        head = 0.22,
        tail = 0.45,
        colour = "#c8642a",
        belly = "#efe2cf",
        legs = "#3a2a20",
        snout = 0.8,
    ),
}

if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(parents = True, exist_ok = True)
    for name in sys.argv[3:] or MODELS:
        kit.clear()
        MODELS[name]()
        print(json.dumps({"name": name, **kit.export(str(out / f"{name}.glb"))}), flush = True)
