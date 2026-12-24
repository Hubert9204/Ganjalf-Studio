# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: monsters with a skeleton and the animations Idle, Walk, Run, Attack and Death."""

import math

import kit

TAU = math.tau


def rigged(
    bones: dict,
    shapes: dict,
    soft = (),
):
    """One animated body. ``shapes``: {bone: [meshes that follow it]}; ``soft``: [(mesh, [the bone of
    each of its points])] for skin stretched between bones."""
    parts = []
    for bone, meshes in shapes.items():
        part = kit.join(meshes, bone)
        part.vertex_groups.new(name = bone).add(range(len(part.data.vertices)), 1.0, "REPLACE")
        parts.append(part)
    for mesh, owners in soft:
        for bone in sorted(set(owners)):
            mine = [i for i, owner in enumerate(owners) if owner == bone]
            mesh.vertex_groups.new(name = bone).add(mine, 1.0, "REPLACE")
        parts.append(mesh)
    return kit.skeleton(bones, kit.join(parts, "beast"))


def spider(colour = "#3a2f33", mark = "#c23b2e"):
    """Eight legs, a metre and a half across, knee high."""
    bones = {
        "body": ((0, -0.1, 0.42), (0, -0.35, 0.42), None),
        "belly": ((0, 0.08, 0.46), (0, 0.5, 0.55), "body"),
    }
    shapes = {
        "body": [
            kit.ball((0.4, 0.46, 0.28), (0, -0.14, 0.42), colour, rough = 0.12),
            *(
                kit.ball(r, (x, y, z), "#ff5a3c", detail = 1, mat = kit.material("eye", glow = "#ff4a2a"))
                for x, y, z, r in (
                    (0.06, -0.35, 0.49, 0.06), (-0.06, -0.35, 0.49, 0.06),
                    (0.13, -0.31, 0.5, 0.045), (-0.13, -0.31, 0.5, 0.045),
                )
            ),
            *(
                kit.beam((s * 0.06, -0.34, 0.38), (s * 0.04, -0.42, 0.22), 0.05, "#1d1718", sides = 6, taper = 0.1)
                for s in (-1, 1)
            ),
        ],
        "belly": [
            kit.ball((0.56, 0.72, 0.5), (0, 0.36, 0.52), colour, rough = 0.1, detail = 3),
            kit.ball((0.2, 0.36, 0.1), (0, 0.36, 0.755), mark, detail = 2),
        ],
    }  # fmt: skip
    legs = []
    for s in (-1, 1):
        for k, angle in enumerate((-58, -20, 18, 56)):
            a = math.radians(angle)
            way = (s * math.cos(a), math.sin(a))
            hip = (way[0] * 0.14, -0.12 + way[1] * 0.16, 0.42)
            knee = (way[0] * 0.5, -0.12 + way[1] * 0.52, 0.78)
            foot = (way[0] * 0.86, -0.12 + way[1] * 0.92, 0.0)
            tag = f"{'l' if s > 0 else 'r'}{k}"
            legs.append((tag, s, k))
            bones[f"up_{tag}"] = (hip, knee, "body")
            bones[f"low_{tag}"] = (knee, foot, f"up_{tag}")
            shapes[f"up_{tag}"] = [kit.beam(hip, knee, 0.075, colour, sides = 6, taper = 0.8)]
            shapes[f"low_{tag}"] = [
                kit.beam(knee, foot, 0.06, kit.mix(colour, "#000000", 0.2), sides = 6, taper = 0.25),
                kit.ball(0.09, knee, mark, detail = 1),
            ]
    rig = rigged(bones, shapes)

    def gait(swing: float, lift: float, frames: int):
        keys = []
        for i in range(9):
            t = i / 8 * TAU
            pose = {
                "body": {"up": 0.02 * math.sin(t * 2)},
                "belly": {"turn": (0, 0, 4 * math.sin(t))},
            }
            for tag, s, k in legs:
                p = t + (0 if (k + (s > 0)) % 2 else math.pi)
                pose[f"up_{tag}"] = {
                    "turn": (0, -s * lift * max(0.0, math.cos(p)), -s * swing * math.sin(p))
                }
            keys.append((round(i / 8 * frames), pose))
        return keys

    front = [f"up_{tag}" for tag, _, k in legs if k == 0]
    kit.animate(rig, "Idle", [
        (0, {}),
        (20, {"body": {"up": -0.03}, "belly": {"turn": (4, 0, 0)}, front[0]: {"turn": (0, 8, 0)}}),
        (40, {"belly": {"turn": (-2, 0, 3)}, front[1]: {"turn": (0, -8, 0)}}),
        (60, {}),
    ])  # fmt: skip
    kit.animate(rig, "Walk", gait(14, 14, 20))
    kit.animate(rig, "Run", gait(24, 22, 10))
    rear = {bone: {"turn": (-46, 0, 0)} for bone in front}
    kit.animate(rig, "Attack", [
        (0, {}),
        (7, {"body": {"back": 0.18, "up": 0.08, "turn": (-22, 0, 0)}, **rear}),
        (11, {"body": {"back": -0.4, "up": -0.05, "turn": (12, 0, 0)}, **{b: {"turn": (18, 0, 0)} for b in front}}),
        (20, {}),
    ])  # fmt: skip
    curled = {f"up_{tag}": {"turn": (0, -s * 26, 0)} for tag, s, _ in legs}
    curled |= {f"low_{tag}": {"turn": (0, s * 62, 0)} for tag, s, _ in legs}
    kit.animate(rig, "Death", [
        (0, {}),
        (8, {"body": {"up": 0.3, "turn": (0, 90, 0)}}),
        (16, {"body": {"up": -0.12, "turn": (0, 180, 0)}, **curled}),
    ])  # fmt: skip
    return rig


def slime(colour = "#5fc44a"):
    """A jelly that hops, 0.9 m wide."""
    jelly = kit.material("jelly" + colour, rough = 0.12, glow = colour, glow_strength = 0.35)
    bones = {
        "body": ((0, 0, 0), (0, 0, 0.35), None),
        "head": ((0, 0, 0.35), (0, 0, 0.7), "body"),
    }
    dark = "#16241a"
    shapes = {
        "body": [
            *(kit.ball((0.13, 0.08, 0.19), (s * 0.16, -0.375, 0.38), dark, detail = 2) for s in (-1, 1)),
            *(kit.ball(0.045, (s * 0.16 + 0.02, -0.41, 0.43), "#ffffff", detail = 1) for s in (-1, 1)),
            kit.ball((0.2, 0.06, 0.06), (0, -0.46, 0.23), dark, detail = 2),
        ],
    }  # fmt: skip
    outline = [
        (0.0, 0.0), (0.3, 0.01), (0.43, 0.09), (0.47, 0.22), (0.44, 0.36), (0.36, 0.48),
        (0.26, 0.58), (0.16, 0.67), (0.075, 0.76), (0.0, 0.86),
    ]  # fmt: skip
    drop = kit.lathe(outline, colour = colour, sides = 20, mat = jelly)
    owners = ["head" if p.co.z > 0.5 else "body" for p in drop.data.vertices]
    rig = rigged(bones, shapes, [(drop, owners)])

    def hop(high: float, frames: int):
        low, tall = {"size": (1.16, 1.16, 0.74)}, {"size": (0.88, 0.88, 1.24)}
        return [
            (0, {"body": low}),
            (round(frames * 0.25), {"body": {**tall, "up": high * 0.6}}),
            (round(frames * 0.5), {"body": {"up": high}, "head": {"turn": (8, 0, 0)}}),
            (round(frames * 0.75), {"body": {**tall, "up": high * 0.5}}),
            (frames, {"body": low}),
        ]

    kit.animate(rig, "Idle", [
        (0, {}),
        (16, {"body": {"size": (1.07, 1.07, 0.88)}, "head": {"turn": (0, 4, 0)}}),
        (32, {"body": {"size": (0.95, 0.95, 1.08)}, "head": {"turn": (0, -4, 0)}}),
        (48, {}),
    ])  # fmt: skip
    kit.animate(rig, "Walk", hop(0.2, 20))
    kit.animate(rig, "Run", hop(0.42, 14))
    kit.animate(rig, "Attack", [
        (0, {}),
        (7, {"body": {"size": (1.25, 1.25, 0.6), "back": 0.1}}),
        (12, {"body": {"size": (0.85, 1.2, 1.15), "up": 0.35, "back": -0.55}}),
        (20, {}),
    ])  # fmt: skip
    kit.animate(rig, "Death", [
        (0, {}),
        (5, {"body": {"size": (0.8, 0.8, 1.35)}}),
        (12, {"body": {"size": (1.55, 1.55, 0.14)}, "head": {"size": (0.9, 0.9, 0.5)}}),
        (18, {"body": {"size": (1.7, 1.7, 0.08)}, "head": {"size": (0.9, 0.9, 0.4)}}),
    ])  # fmt: skip
    return rig


def dragon(
    colour = "#8f2a22",
    belly = "#d8b47c",
    skin = "#c4562f",
    horn = "#e2d6b8",
):
    """A winged boss: 2.2 m at the shoulder, eight metres from nose to tail."""
    dark = kit.mix(colour, "#000000", 0.35)
    hide = {"mat": kit.material("scales", rough = 0.6)}
    membrane = kit.material("wing", rough = 0.7, double = True)
    neck = [(0, -1.15, 2.15), (0, -1.75, 2.75), (0, -2.15, 3.45)]
    nose = (0, -3.2, 3.4)
    tail = [(0, 1.15, 1.95), (0, 2.2, 1.6), (0, 3.3, 1.1), (0, 4.5, 0.9)]
    bones = {
        "body": ((0, 0, 1.95), (0, -0.4, 1.95), None),
        "neck": (neck[0], neck[1], "body"),
        "throat": (neck[1], neck[2], "neck"),
        "head": (neck[2], nose, "throat"),
        "jaw": ((0, -2.3, 3.3), (0, -3.1, 3.2), "head"),
        "tail": (tail[0], tail[1], "body"),
        "tail2": (tail[1], tail[2], "tail"),
        "tail3": (tail[2], tail[3], "tail2"),
    }

    def coat(p, n):
        return kit.mix(belly, colour, max(0.0, min(1.0, (p.z - 1.45) * 1.7)))

    def spikes(points, size):
        """Plates along the back, one between each two points."""
        out = []
        for (ax, ay, az), (_bx, by, bz) in zip(points, points[1:]):
            for t in (0.2, 0.6):
                y, z = ay + (by - ay) * t, az + (bz - az) * t
                out.append(
                    kit.beam(
                        (ax, y, z), (ax, y + size * 0.5, z + size), size * 0.34, horn, taper = 0.05
                    )
                )
        return out

    def limb(a, b, wide, narrow, **more):
        return kit.beam(a, b, wide, colour, sides = 9, taper = narrow / wide, **hide, **more)

    raised = lambda p, up: (p[0], p[1], p[2] + up)  # noqa: E731
    shapes = {
        "body": [
            kit.ball((1.25, 1.9, 1.3), (0, -0.6, 1.98), coat, rough = 0.06, detail = 3, **hide),
            kit.ball((1.15, 2.0, 1.15), (0, 0.6, 1.92), coat, rough = 0.06, detail = 3, seed = 2, **hide),
            *spikes([(0, -1.0, 2.5), (0, 0.0, 2.52), (0, 1.0, 2.38)], 0.42),
        ],
        "neck": [
            limb((0, -0.9, 2.0), neck[1], 0.62, 0.42),
            kit.ball(0.6, neck[1], colour, **hide),
            *spikes([raised(neck[0], 0.3), raised(neck[1], 0.28)], 0.32),
        ],
        "throat": [
            limb(neck[1], neck[2], 0.42, 0.32),
            *spikes([raised(neck[1], 0.26), raised(neck[2], 0.2)], 0.28),
        ],
        "head": [
            kit.ball((0.62, 0.78, 0.56), (0, -2.28, 3.5), colour, **hide),
            kit.beam((0, -2.45, 3.5), (0, -3.2, 3.38), 0.33, colour, sides = 7, taper = 0.55, **hide),
        ],
        "jaw": [
            kit.beam((0, -2.35, 3.3), (0, -3.08, 3.2), 0.2, belly, sides = 7, taper = 0.55, **hide),
        ],
        "tail": [limb((0, 0.9, 1.95), tail[1], 0.62, 0.36), *spikes([raised(p, 0.3) for p in tail[:2]], 0.34)],
        "tail2": [limb(tail[1], tail[2], 0.36, 0.2), *spikes([raised(p, 0.18) for p in tail[1:3]], 0.26)],
        "tail3": [
            limb(tail[2], tail[3], 0.2, 0.08),
            kit.solid(
                [(0, 4.3, 0.92), (0.3, 4.65, 0.9), (0, 5.2, 0.9), (-0.3, 4.65, 0.9), (0, 4.65, 1.02), (0, 4.65, 0.8)],
                [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (1, 0, 5), (2, 1, 5), (3, 2, 5), (0, 3, 5)],
                horn,
            ),
        ],
    }  # fmt: skip
    eye = kit.material("eye", glow = "#ffb02e", glow_strength = 4)
    for s in (-1, 1):
        shapes["head"] += [
            kit.ball((0.09, 0.13, 0.11), (s * 0.25, -2.5, 3.62), "#ffb02e", detail = 2, mat = eye),
            kit.beam(
                (s * 0.17, -2.1, 3.68), (s * 0.34, -1.62, 3.98), 0.13, horn, sides = 6, taper = 0.6
            ),
            kit.beam(
                (s * 0.34, -1.62, 3.98), (s * 0.36, -1.2, 4.0), 0.078, horn, sides = 6, taper = 0.05
            ),
            kit.beam(
                (s * 0.27, -2.2, 3.4), (s * 0.44, -1.88, 3.42), 0.09, horn, sides = 5, taper = 0.05
            ),
            kit.ball(0.06, (s * 0.08, -3.2, 3.46), "#1a0f0d", detail = 1),
        ]
        for y in (-2.65, -2.85, -3.05):
            shapes["head"].append(
                kit.beam(
                    (s * 0.12, y, 3.3), (s * 0.12, y - 0.02, 3.17), 0.045, "#f4ecd8", taper = 0.05
                )
            )
    for tag, s, y in (("fl", 1, -0.95), ("fr", -1, -0.95), ("bl", 1, 0.85), ("br", -1, 0.85)):
        hip, knee, foot = (s * 0.5, y, 1.75), (s * 0.66, y + 0.18, 0.95), (s * 0.66, y - 0.02, 0.12)
        bones[f"leg_{tag}"] = (hip, knee, "body")
        bones[f"foot_{tag}"] = (knee, foot, f"leg_{tag}")
        shapes[f"leg_{tag}"] = [
            kit.ball((0.55, 0.85, 1.05), (s * 0.55, y + 0.05, 1.6), colour, **hide),
            limb(hip, knee, 0.4, 0.26),
        ]
        shapes[f"foot_{tag}"] = [
            kit.beam(knee, foot, 0.27, dark, sides = 8, taper = 0.75, **hide),
            kit.ball((0.4, 0.55, 0.24), (foot[0], foot[1] - 0.1, 0.11), dark, **hide),
            *(
                kit.beam(
                    (foot[0] + k * 0.12, foot[1] - 0.3, 0.12), (foot[0] + k * 0.15, foot[1] - 0.52, 0.02),
                    0.08, horn, sides = 5, taper = 0.1,
                )
                for k in (-1, 0, 1)
            ),
        ]  # fmt: skip
    soft = []
    for s in (-1, 1):
        side = "l" if s > 0 else "r"
        root, elbow, wrist = (s * 0.42, -0.75, 2.4), (s * 1.75, -0.35, 3.75), (s * 3.2, -0.95, 3.75)
        tips = [(s * 5.0, 0.15, 3.0), (s * 4.0, 1.25, 2.6), (s * 2.6, 1.6, 2.35)]
        rear_ = (s * 0.42, 1.15, 2.15)
        bones[f"arm_{side}"] = (root, elbow, "body")
        bones[f"wing_{side}"] = (elbow, wrist, f"arm_{side}")
        shapes[f"arm_{side}"] = [
            limb(root, elbow, 0.24, 0.15),
            kit.ball(0.24, elbow, colour, **hide),
        ]
        shapes[f"wing_{side}"] = [
            limb(elbow, wrist, 0.15, 0.1),
            kit.beam(wrist, (s * 3.25, -1.35, 3.85), 0.09, horn, sides = 5, taper = 0.05),
            *(kit.beam(wrist, tip, 0.07, dark, sides = 5, taper = 0.3) for tip in tips),
        ]
        # The skin: a fan from the wrist, then from the elbow to the flank. Its edge dips between fingers.
        dip = lambda a, b, c: tuple((p + q) / 2 * 0.8 + r * 0.2 for p, q, r in zip(a, b, c))  # noqa: E731
        points = [
            wrist, tips[0], dip(tips[0], tips[1], wrist), tips[1], dip(tips[1], tips[2], wrist), tips[2],
            elbow, dip(tips[2], rear_, elbow), rear_, root,
        ]  # fmt: skip
        faces = [
            (0, 1, 2),
            (0, 2, 3),
            (0, 3, 4),
            (0, 4, 5),
            (0, 5, 6),
            (6, 5, 7),
            (6, 7, 8),
            (6, 8, 9),
        ]
        wing, arm = f"wing_{side}", f"arm_{side}"
        owners = [wing] * 6 + [arm, arm, "body", "body"]
        soft.append((kit.solid(points, faces, skin, mat = membrane), owners))
    rig = rigged(bones, shapes, soft)

    def wings(
        arm: float,
        tip: float,
        sweep: float = 0.0,
    ):
        """Both wings: ``arm`` and ``tip`` degrees up, ``sweep`` degrees towards the tail."""
        return {
            f"{bone}_{side}": {
                "turn": (0, -s * up, s * sweep if bone == "arm" else s * sweep * 1.4)
            }
            for side, s in (("l", 1), ("r", -1))
            for bone, up in (("arm", arm), ("wing", tip))
        }

    folded = (10, -8, 32)

    def gait(swing: float, bounce: float, frames: int, beat: float):
        keys = []
        for i in range(9):
            t = i / 8 * TAU
            arm, tip, sweep = (
                folded if not beat else (math.sin(t) * beat, math.sin(t - 0.9) * beat, 6)
            )
            pose = {
                "body": {"up": bounce * abs(math.sin(t + 0.4)), "turn": (0, math.sin(t) * 2, 0)},
                "neck": {"turn": (math.sin(t * 2) * 4, 0, math.sin(t) * 3)},
                "throat": {"turn": (-math.sin(t * 2) * 4, 0, math.sin(t) * 3)},
                "tail": {"turn": (0, 0, math.sin(t) * 9)},
                "tail2": {"turn": (0, 0, math.sin(t - 0.8) * 12)},
                "tail3": {"turn": (0, 0, math.sin(t - 1.6) * 14)},
                **wings(arm, tip, sweep),
            }
            for tag, p in {"fl": 0, "br": 0.08, "fr": 0.5, "bl": 0.58}.items():
                a = t + p * TAU
                pose[f"leg_{tag}"] = {"turn": (math.sin(a) * swing, 0, 0)}
                pose[f"foot_{tag}"] = {"turn": (max(0.0, math.cos(a)) * swing * 1.3, 0, 0)}
            keys.append((round(i / 8 * frames), pose))
        return keys

    rest = wings(*folded)
    kit.animate(rig, "Idle", [
        (0, rest),
        (30, {
            "body": {"up": 0.05}, "neck": {"turn": (5, 0, 7)}, "head": {"turn": (0, 0, 8)},
            "tail": {"turn": (0, 0, 8)}, "tail3": {"turn": (0, 0, 16)}, **wings(16, -4, 28),
        }),
        (60, {
            "neck": {"turn": (-3, 0, -7)}, "head": {"turn": (4, 0, -9)}, "jaw": {"turn": (8, 0, 0)},
            "tail": {"turn": (0, 0, -8)}, "tail3": {"turn": (0, 0, -16)}, **wings(9, -9, 32),
        }),
        (90, rest),
    ])  # fmt: skip
    kit.animate(rig, "Walk", gait(17, 0.05, 34, 0))
    kit.animate(rig, "Run", gait(30, 0.22, 20, 30))
    kit.animate(rig, "Attack", [
        (0, rest),
        (9, {
            "body": {"back": 0.3, "turn": (-9, 0, 0)}, "neck": {"turn": (-26, 0, 0)}, "throat": {"turn": (-16, 0, 0)},
            "head": {"turn": (22, 0, 0)}, "jaw": {"turn": (14, 0, 0)}, **wings(30, 24, 0),
        }),
        (15, {
            "body": {"back": -0.7, "turn": (7, 0, 0)}, "neck": {"turn": (30, 0, 0)}, "throat": {"turn": (22, 0, 0)},
            "head": {"turn": (-30, 0, 0)}, "jaw": {"turn": (30, 0, 0)}, **wings(-22, -16, 8),
        }),
        (28, rest),
    ])  # fmt: skip
    fallen = {
        f"leg_{t}": {"turn": (-38 if t[0] == "f" else 38, 0, 0)} for t in ("fl", "fr", "bl", "br")
    }
    fallen |= {
        f"foot_{t}": {"turn": (70 if t[0] == "b" else -50, 0, 0)} for t in ("fl", "fr", "bl", "br")
    }
    kit.animate(rig, "Death", [
        (0, rest),
        (12, {"body": {"up": 0.1, "turn": (-12, 0, 0)}, "neck": {"turn": (-30, 0, 0)}, "jaw": {"turn": (28, 0, 0)}, **wings(35, 20, 0)}),
        (28, {
            "body": {"up": -1.25, "turn": (0, 10, 0)}, "neck": {"turn": (42, 0, 14)}, "throat": {"turn": (36, 0, 16)},
            "head": {"turn": (-38, 0, 10)}, "jaw": {"turn": (16, 0, 0)}, "tail": {"turn": (14, 0, 12)},
            "tail2": {"turn": (-6, 0, 18)}, **fallen, **wings(-24, -14, 10),
        }),
    ])  # fmt: skip
    return rig
