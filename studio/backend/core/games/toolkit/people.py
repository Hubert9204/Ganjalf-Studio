# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: people with real proportions, dressed, armed and animated.

The body is MakeHuman's (CC0): one mesh, shaped by sex, age and build, with a whole-body suit, a skirt and
hair shapes made to fit it, which clothes and armour are cut from. The bones and the 76 movements are those
of the KayKit adventurers (CC0): the body is posed as their skeleton rests, so every movement and every
"hold" name of a game works the same with either.

    python people.py <MakeHuman data folder> <Knight.glb> <out>
"""

from __future__ import annotations

import gzip
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402
import materials  # noqa: E402

BONES = ["hips", "spine", "chest", "head"] + [
    f"{part}.{side}"
    for side in "lr"
    for part in ("upperarm", "lowerarm", "wrist", "hand", "upperleg", "lowerleg", "foot", "toes")
]
UP = np.array([0.0, 1.0, 0.0])


def turn(a, b) -> np.ndarray:
    """The rotation that takes direction a to direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / max(1 + c, 1e-6)


def about(axis, degrees: float) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = math.radians(degrees)
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def linear(colour) -> np.ndarray:
    return np.array(kit.rgb(colour))


def lumps(
    p: np.ndarray,
    size: float,
    seed: float = 0,
) -> np.ndarray:
    """Smooth noise -1..1 of points in metres, its lumps about ``size`` wide."""
    q = p / size * 2.2 + seed
    a = np.sin(q[:, 0] * 1.3 + np.sin(q[:, 1] * 1.7 + seed) * 1.4) * np.cos(q[:, 1] * 1.1 + q[:, 2])
    return (a + np.sin(q[:, 2] * 2.3 + q[:, 0] + np.cos(q[:, 1] * 2.9)) * 0.5) / 1.5


# ---------------------------------------------------------------- the sources


class Skeleton:
    """The KayKit rig at rest, and its movements."""

    def __init__(self, path: Path):
        data = path.read_bytes()
        size = struct.unpack("<I", data[12:16])[0]
        self.doc = json.loads(data[20 : 20 + size])
        self.bin = data[28 + size :]
        self.at: dict[str, np.ndarray] = {}
        self.turn: dict[str, np.ndarray] = {}
        self.above: dict[str, str] = {}
        self.names = {n.get("name"): i for i, n in enumerate(self.doc["nodes"])}

        def walk(index: int, place: np.ndarray, spin: np.ndarray, above: str) -> None:
            node = self.doc["nodes"][index]
            name = node.get("name", "")
            here = place + spin @ np.array(node.get("translation", (0, 0, 0)), float)
            now = spin @ matrix(node.get("rotation", (0, 0, 0, 1)))
            self.at[name], self.turn[name], self.above[name] = here, now, above
            for child in node.get("children", ()):
                walk(child, here, now, name)

        for root in self.doc["scenes"][0]["nodes"]:
            walk(root, np.zeros(3), np.eye(3), "")

    def raw(self, accessor: int) -> tuple[dict, bytes]:
        about_it = self.doc["accessors"][accessor]
        view = self.doc["bufferViews"][about_it["bufferView"]]
        width = {"SCALAR": 4, "VEC3": 12, "VEC4": 16}[about_it["type"]]
        start = view.get("byteOffset", 0) + about_it.get("byteOffset", 0)
        return about_it, self.bin[start : start + about_it["count"] * width]


def matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class Source:
    """MakeHuman's mesh, its shapes, its weights and the places of its joints."""

    def __init__(self, data: Path):
        self.data = data
        points, uvs, self.faces = [], [], {}
        group = ""
        for line in (data / "3dobjs" / "base.obj").read_text(encoding = "utf-8").splitlines():
            if line.startswith("v "):
                points.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                uvs.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("g "):
                group = line.split()[1]
            elif line.startswith("f "):
                corners = [tuple(int(x) - 1 for x in c.split("/")[:2]) for c in line.split()[1:]]
                self.faces.setdefault(group, []).append(corners)
        self.points, self.uvs = np.array(points), np.array(uvs)
        groups = json.loads(
            (data / "mesh_metadata" / "basemesh_vertex_groups.json").read_text(encoding = "utf-8")
        )
        self.cubes = {k: v[0] for k, v in groups.items() if k.startswith("joint-")}
        self.eyes = [groups["helper-l-eye"][0], groups["helper-r-eye"][0]]
        self.weights = json.loads(
            (data / "rigs" / "standard" / "weights.game_engine.json").read_text(encoding = "utf-8")
        )["weights"]

    def shape(self, name: str) -> np.ndarray:
        moved = np.zeros_like(self.points)
        with gzip.open(
            self.data / "targets" / f"{name}.target.gz", "rt", encoding = "utf-8"
        ) as lines:
            for line in lines:
                if line.strip() and not line.startswith("#"):
                    index, *by = line.split()
                    moved[int(index)] = [float(x) for x in by[:3]]
        return moved

    def quads(self, group: str) -> np.ndarray:
        return np.array([[c[0] for c in f] for f in self.faces[group] if len(f) == 4])


# ---------------------------------------------------------------- one person


class Person:
    def __init__(self, source: Source, bones: Skeleton, name: str, spec: dict):
        self.source, self.bones, self.name, self.spec = source, bones, name, spec
        self.parts: dict[tuple, list] = {}
        self.held: list[tuple] = []
        sex, muscle, weight = spec["sex"], spec.get("muscle", 0.5), spec.get("weight", 0.5)
        old = spec.get("old", 0.0)
        points = source.points.copy()
        for age, much in (("young", 1 - old), ("old", old)):
            if much <= 0:
                continue
            for race, part in spec.get("race", {"caucasian": 1.0}).items():
                points += source.shape(f"macrodetails/{race}-{sex}-{age}") * part * much
            for m, a in self._between(muscle, ("minmuscle", "averagemuscle", "maxmuscle")):
                for w, b in self._between(weight, ("minweight", "averageweight", "maxweight")):
                    points += (
                        source.shape(f"macrodetails/universal-{sex}-{age}-{m}-{w}") * a * b * much
                    )
        self.points, self.joint = self._pose(points * 0.1)
        self.weights = self._weights()
        self._places()

    @staticmethod
    def _between(value: float, names: tuple) -> list[tuple[str, float]]:
        spot = min(max(value, 0), 1) * 2
        low = min(int(spot), 1)
        return [
            (n, a) for n, a in ((names[low], 1 - spot + low), (names[low + 1], spot - low)) if a > 0
        ]

    def _pose(self, points: np.ndarray):
        """The body stood as the skeleton rests: arms out, hands closed, feet forward."""
        cubes, rest = self.source.cubes, self.bones.at

        def joint(name: str) -> np.ndarray:
            low, high = cubes[name]
            return points[low : high + 1].mean(0)

        moves: dict[str, np.ndarray] = {}
        still = np.eye(4)

        def bend(bone: str, above: str, at: np.ndarray, spin: np.ndarray) -> None:
            """Turns a bone about a joint, on top of what the bones above do."""
            top = moves.get(above, still)
            place = top[:3, :3] @ at + top[:3, 3]
            here = np.eye(4)
            here[:3, :3] = spin @ top[:3, :3]
            here[:3, 3] = place - here[:3, :3] @ at
            moves[bone] = here

        def now(bone: str, p: np.ndarray) -> np.ndarray:
            m = moves.get(bone, still)
            return m[:3, :3] @ p + m[:3, 3]

        for side, sign in (("l", 1), ("r", -1)):
            j = {k: joint(f"joint-{side}-{k}") for k in ("clavicle", "shoulder", "elbow", "hand", "upper-leg", "knee", "ankle", "foot-1")}  # fmt: skip
            bend(f"clavicle_{side}", "", j["clavicle"], about((0, 0, 1), 9 * sign))
            chain = (
                ("upperarm", "clavicle", "shoulder", "elbow"),
                ("lowerarm", "upperarm", "elbow", "hand"),
            )
            for bone, above, a, b in chain:
                way = now(f"{above}_{side}", j[b]) - now(f"{above}_{side}", j[a])
                names = {"shoulder": "upperarm", "elbow": "lowerarm", "hand": "wrist"}
                wanted = rest[f"{names[b]}.{side}"] - rest[f"{names[a]}.{side}"]
                bend(f"{bone}_{side}", f"{above}_{side}", j[a], turn(way, wanted))
            finger = joint(f"joint-{side}-finger-3-1")
            above = f"lowerarm_{side}"
            way = now(above, finger) - now(above, j["hand"])
            spin = turn(way, np.array([sign, 0.0, 0.0]))
            # The line across the knuckles, first finger to last, points back: the palm looks down.
            m = spin @ moves[above][:3, :3]
            across = m @ (joint(f"joint-{side}-finger-5-1") - joint(f"joint-{side}-finger-2-1"))
            roll = math.degrees(math.atan2(across[1], -across[2]))
            bend(f"hand_{side}", above, j["hand"], about((1, 0, 0), roll) @ spin)
            for number, name in ((2, "index"), (3, "middle"), (4, "ring"), (5, "pinky")):
                above = f"hand_{side}"
                for k, angle in ((1, 62), (2, 82), (3, 45)):
                    bone = f"{name}_0{k}_{side}"
                    spot = joint(f"joint-{side}-finger-{number}-{k}")
                    bend(bone, above, spot, about((0, 0, 1), -angle * sign))
                    above = bone
            above = f"hand_{side}"
            for k, spin in ((1, about((0, 1, 0.4), 18 * sign)), (2, about((0.3, 1, 0.5), 34 * sign)), (3, about((0, 1, 0.6), 38 * sign))):  # fmt: skip
                bone = f"thumb_0{k}_{side}"
                bend(bone, above, joint(f"joint-{side}-finger-1-{k}"), spin)
                above = bone
            for bone, above, a, b, c in (("thigh", "", "upper-leg", "knee", "upperleg"), ("calf", "thigh", "knee", "ankle", "lowerleg")):  # fmt: skip
                top = f"{above}_{side}" if above else ""
                way = now(top, j[b]) - now(top, j[a])
                end = {"knee": "lowerleg", "ankle": "foot"}[b]
                wanted = rest[f"{end}.{side}"] - rest[f"{c}.{side}"]
                bend(f"{bone}_{side}", top, j[a], turn(way, wanted))
            m = moves[f"calf_{side}"][:3, :3]
            # The foot keeps the slope it had on the ground and looks forward.
            ahead = j["foot-1"] - j["ankle"]
            level = turn(np.array([ahead[0], 0, ahead[2]]), np.array([0.08 * sign, 0, 1.0]))
            bend(f"foot_{side}", f"calf_{side}", j["ankle"], level @ m.T)
            moves[f"ball_{side}"] = moves[f"foot_{side}"]

        blend = np.zeros((len(points), 4, 4))
        for bone, listed in self.source.weights.items():
            if listed:
                which = np.array([i for i, _ in listed])
                blend[which] += np.array([w for _, w in listed])[:, None, None] * moves.get(
                    bone, still
                )
        posed = np.einsum("nij,nj->ni", blend[:, :3, :3], points) + blend[:, :3, 3]
        joints = {}
        for name in cubes:
            bone = ""
            for side in "lr":
                bone = {
                    f"joint-{side}-shoulder": f"clavicle_{side}", f"joint-{side}-elbow": f"upperarm_{side}",
                    f"joint-{side}-hand": f"lowerarm_{side}", f"joint-{side}-finger-3-1": f"hand_{side}",
                    f"joint-{side}-finger-3-2": f"middle_01_{side}", f"joint-{side}-knee": f"thigh_{side}",
                    f"joint-{side}-ankle": f"calf_{side}", f"joint-{side}-foot-1": f"foot_{side}",
                    f"joint-{side}-toe-2-4": f"foot_{side}",
                }.get(name, bone)  # fmt: skip
            joints[name] = now(bone, joint(name))
        body = posed[:13380]
        sole = 0.018 if self.spec.get("shod", True) else 0.0
        scale = self.spec.get("tall", 1.78) / float(np.ptp(body[:, 1]))
        floor = body[:, 1].min()

        def settle(p):
            return (p - np.array([0, floor, 0])) * scale + np.array([0, sole, 0])

        return settle(posed), {k: settle(v) for k, v in joints.items()}

    def _weights(self) -> np.ndarray:
        to = {
            "pelvis": "hips",
            "spine_01": "spine",
            "spine_02": "spine",
            "spine_03": "chest",
            "head": "head",
        }
        made = np.zeros((len(self.points), len(BONES)))
        for bone, listed in self.source.weights.items():
            if not listed:
                continue
            which, much = np.array([i for i, _ in listed]), np.array([w for _, w in listed])
            if bone == "neck_01":
                made[which, BONES.index("chest")] += much * 0.5
                made[which, BONES.index("head")] += much * 0.5
                continue
            stem, side = bone.rsplit("_", 1) if bone not in to else (bone, "")
            stem = stem.split("_0")[0]
            name = to.get(bone) or {
                "clavicle": "chest", "upperarm": f"upperarm.{side}", "lowerarm": f"lowerarm.{side}",
                "thigh": f"upperleg.{side}", "calf": f"lowerleg.{side}", "foot": f"foot.{side}", "ball": f"toes.{side}",
            }.get(stem, f"hand.{side}")  # fmt: skip
            made[which, BONES.index(name)] += much
        return made / np.maximum(made.sum(1, keepdims = True), 1e-9)

    def _places(self) -> None:
        j, p = self.joint, self.points
        self.spot = {
            "hips": (j["joint-l-upper-leg"] + j["joint-r-upper-leg"]) / 2 + UP * 0.02,
            "spine": j["joint-spine-3"], "chest": j["joint-spine-2"], "head": j["joint-head"],
        }  # fmt: skip
        self.spot["root"] = np.zeros(3)
        for side in "lr":
            hand = j[f"joint-{side}-hand"]
            knuckle = j[f"joint-{side}-finger-3-1"]
            fist = (knuckle * 0.62 + j[f"joint-{side}-finger-3-2"] * 0.38) - UP * 0.028
            self.spot.update({
                f"upperarm.{side}": j[f"joint-{side}-shoulder"], f"lowerarm.{side}": j[f"joint-{side}-elbow"],
                f"wrist.{side}": hand, f"hand.{side}": hand * 0.7 + knuckle * 0.3, f"handslot.{side}": fist,
                f"upperleg.{side}": j[f"joint-{side}-upper-leg"], f"lowerleg.{side}": j[f"joint-{side}-knee"],
                f"foot.{side}": j[f"joint-{side}-ankle"], f"toes.{side}": j[f"joint-{side}-foot-1"],
            })  # fmt: skip
        most = self.weights.argmax(1)
        names = np.array(BONES)[most]
        self.is_arm = np.char.startswith(names, ("upperarm")) | np.char.startswith(
            names, "lowerarm"
        )
        self.is_hand = np.char.startswith(names, "hand") | np.char.startswith(names, "wrist")
        first, last = j["joint-l-shoulder"][0], j["joint-l-hand"][0]
        side = np.abs(p[:, 0])
        # How far along the arm (0 shoulder, 1 wrist) and down the leg (0 hip joint, 1 ankle).
        self.arm = np.where(
            self.is_arm | self.is_hand | (side > first * 1.12),
            (side - first) / (last - first),
            -1.0,
        )
        high, low = j["joint-l-upper-leg"][1], j["joint-l-ankle"][1]
        self.leg = np.where(self.arm > 0.02, -9.0, (high - p[:, 1]) / (high - low))
        self.neck = j["joint-neck"][1]
        eyes = [p[a : b + 1].mean(0) for a, b in self.source.eyes]
        self.eye, self.eye_size = (
            eyes,
            float(np.ptp(p[self.source.eyes[0][0] : self.source.eyes[0][1] + 1, 0]) / 2),
        )
        head = p[:13380][self.weights[:13380, BONES.index("head")] > 0.95]
        self.crown, self.back = head[:, 1].max(), head[:, 2].min()
        face = head[np.abs(head[:, 0]) < 0.012]
        self.nose = face[face[:, 2].argmax()]
        self.mouth = j["joint-mouth"]
        chin = face[(face[:, 1] < self.mouth[1] - 0.02) & (face[:, 2] > self.mouth[2] - 0.05)]
        self.chin = chin[:, 1].min() if len(chin) else self.mouth[1] - 0.045
        wide = head[np.abs(head[:, 1] - (self.eye[0][1] + self.crown) / 2) < 0.03]
        self.skull = np.array([np.ptp(wide[:, 0]) / 2, 0, np.ptp(wide[:, 2]) / 2])
        self.middle = np.array(
            [0, self.eye[0][1] + 0.01, (wide[:, 2].max() + wide[:, 2].min()) / 2]
        )

    # -- adding geometry

    def add(self, look: tuple, points, normals, uvs, colours, weights, faces) -> None:
        self.parts.setdefault(look, []).append((points, normals, uvs, colours, weights, faces))

    def where(self, group: str, test) -> np.ndarray:
        """The faces of a group whose middle passes ``test(arm, leg, point)``."""
        quads = self.source.quads(group)
        a, g, p = self.arm[quads].mean(1), self.leg[quads].mean(1), self.points[quads].mean(1)
        return quads[test(a, g, p)]

    def wear(
        self, quads: np.ndarray, off: float, surface: str, colour, *, tile: float = 0.0, smooth: int = 2,
        rim: "float | None" = None, crease: float = 0.0, shape = None, fade: bool = False, lined: bool = False,
    ) -> None:  # fmt: skip
        """A layer over some faces of the body: moved out by ``off``, smoothed, its edge turned in as far
        as the body. ``fade``: thinner towards the edge, as hair is. ``lined``: seen from inside too."""
        rim = off + 0.008 if rim is None else rim
        if len(quads) == 0:
            raise ValueError(f"{self.name}: nothing to wear there")
        used, faces = np.unique(quads, return_inverse = True)
        faces = faces.reshape(-1, 4)
        points, weights = self.points[used].copy(), self.weights[used]
        edges = np.concatenate([faces[:, [i, (i + 1) % 4]] for i in range(4)])
        once = np.sort(edges, 1)
        _, back, count = np.unique(once, axis = 0, return_inverse = True, return_counts = True)
        border = edges[count[back.ravel()] == 1]
        fixed = np.zeros(len(points), bool)
        fixed[border.ravel()] = True

        def relax(times: int) -> None:
            nonlocal points
            for _ in range(times):
                total, number = np.zeros_like(points), np.zeros(len(points))
                np.add.at(total, once[:, 0], points[once[:, 1]])
                np.add.at(total, once[:, 1], points[once[:, 0]])
                np.add.at(number, once.ravel(), 1)
                mean = total / np.maximum(number, 1)[:, None]
                points = np.where(fixed[:, None], points, points * 0.4 + mean * 0.6)

        def even(times: int) -> None:
            """The edge follows a line, not the corners of the faces it was cut along."""
            for _ in range(times):
                total, number = np.zeros_like(points), np.zeros(len(points))
                np.add.at(total, border[:, 0], points[border[:, 1]])
                np.add.at(total, border[:, 1], points[border[:, 0]])
                np.add.at(number, border.ravel(), 1)
                two = number == 2
                points[two] = points[two] * 0.4 + total[two] / 2 * 0.6

        even(5)
        normal = normals_of(points, faces)
        relax(smooth)
        much = np.ones(len(points))
        if fade:
            much = np.where(fixed, 0.0, 1.0)
            for _ in range(2):
                total, number = np.zeros(len(points)), np.zeros(len(points))
                np.add.at(total, once[:, 0], much[once[:, 1]])
                np.add.at(total, once[:, 1], much[once[:, 0]])
                np.add.at(number, once.ravel(), 1)
                much = np.where(fixed, 0.12, much * 0.5 + total / np.maximum(number, 1) * 0.5)
        points = points + normal * (off * much)[:, None]
        if crease:
            stretch = points * np.array([1.0, 0.45, 1.0])
            points = points + normal * (np.abs(lumps(stretch, 0.055, 3.1)) ** 0.7 * crease)[:, None]
        if shape is not None:
            points = shape(points, used)
        normal = normals_of(points, faces)
        if lined:
            self._boxed(
                points - normal * 0.003, -normal, faces[:, ::-1], weights, surface, colour, tile
            )
        if rim and len(border):
            start = len(points)
            points = np.concatenate([points, points - normal * rim])
            weights = np.concatenate([weights, weights])
            turned = np.stack(
                [border[:, 1], border[:, 0], border[:, 0] + start, border[:, 1] + start], 1
            )
            faces = np.concatenate([faces, turned])
            normal = np.concatenate([normal, normal])
        self._boxed(points, normal, faces, weights, surface, colour, tile)

    def _boxed(self, points, normal, faces, weights, surface, colour, tile: float) -> None:
        """Adds faces with texture coordinates in metres, taken from the side each looks to."""
        size = tile or kit.TILES.get(surface, 1.0)
        corner = points[faces]
        flat = np.cross(corner[:, 2] - corner[:, 0], corner[:, -1] - corner[:, 1])
        axis = np.abs(flat * np.array([1.0, 0.8, 1.05])).argmax(1)
        key = faces * 3 + axis[:, None]
        kinds, index = np.unique(key, return_inverse = True)
        vertex, side = kinds // 3, kinds % 3
        p = points[vertex]
        u = np.where(side == 0, p[:, 2], p[:, 0])
        v = np.where(side == 1, p[:, 2], -p[:, 1])
        if surface in ("hair", "fur"):  # their strands lie along the picture
            u, v = v, u
        tone = np.broadcast_to(colour(p) if callable(colour) else linear(colour), p.shape)
        self.add(
            (surface, "tint"), p, normal[vertex], np.stack([u, v], 1) / size, tone, weights[vertex],
            index.reshape(faces.shape),
        )  # fmt: skip

    def shell(self, middle, radii, keep, bone: str, surface: str, colour, *, rows = 22, cols = 32, rim = 0.012, tile = 0.0, bend = None):  # fmt: skip
        """Part of an ellipsoid: helmets, hoods, shoulder plates. ``keep(direction)`` chooses the faces."""
        v, u = np.meshgrid(np.linspace(0, math.pi, rows + 1), np.linspace(0, 2 * math.pi, cols, endpoint = False), indexing = "ij")  # fmt: skip
        way = np.stack([np.sin(v) * np.sin(u), np.cos(v), np.sin(v) * np.cos(u)], -1).reshape(-1, 3)
        faces = np.array([
            [r * cols + c, (r + 1) * cols + c, (r + 1) * cols + (c + 1) % cols, r * cols + (c + 1) % cols]
            for r in range(rows) for c in range(cols)
        ])  # fmt: skip
        mean = way[faces].mean(1)
        faces = faces[keep(mean / np.linalg.norm(mean, axis = 1, keepdims = True))]
        points = np.asarray(middle) + way * np.asarray(radii)
        if bend is not None:
            points = bend(points, way)
        normal = normals_of(points, faces)
        # The poles are one point many times over: their normals must agree.
        normal[:cols], normal[-cols:] = normal[:cols].mean(0), normal[-cols:].mean(0)
        normal /= np.maximum(np.linalg.norm(normal, axis = 1, keepdims = True), 1e-9)
        edges = np.concatenate([faces[:, [i, (i + 1) % 4]] for i in range(4)])
        _, back, count = np.unique(
            np.sort(edges, 1), axis = 0, return_inverse = True, return_counts = True
        )
        border = edges[count[back.ravel()] == 1]
        border = border[(border.min(1) >= cols) & (border.max(1) < rows * cols)]
        start = len(points)
        points, normal = (
            np.concatenate([points, points - normal * rim]),
            np.concatenate([normal, normal]),
        )
        if len(border):
            turned = np.stack(
                [border[:, 1], border[:, 0], border[:, 0] + start, border[:, 1] + start], 1
            )
            faces = np.concatenate([faces, turned])
        self._boxed(points, normal, faces, self.rigid(bone, len(points)), surface, colour, tile)

    @staticmethod
    def rigid(bone: str, count: int) -> np.ndarray:
        made = np.zeros((count, len(BONES)))
        made[:, BONES.index(bone)] = 1
        return made

    def fix(
        self,
        thing,
        bone: str,
        at,
        spin = None,
    ) -> None:
        """A model of the kit (Blender's axes) fixed to a bone at ``at``."""
        for look, points, normals, uvs, colours, faces in arrays(thing):
            m = np.eye(3) if spin is None else spin
            self.add(
                look,
                points @ m.T + np.asarray(at),
                normals @ m.T,
                uvs,
                colours,
                self.rigid(bone, len(points)),
                faces,
            )

    # -- skin, eyes, hair

    def skin(
        self,
        bare_arm: float = 0.9,
        bare_leg: float = 9.0,
    ) -> None:
        """What clothes leave bare: head, neck and hands, the arms from ``bare_arm`` on."""
        arm, leg, p = self.arm, self.leg, self.points
        corners = self.source.faces["body"]
        quads = np.array([[c[0] for c in f] for f in corners])
        uvs = np.array([[c[1] for c in f] for f in corners])
        a, g, h = arm[quads].mean(1), leg[quads].mean(1), p[quads, 1].mean(1)
        low = self.neck - self.spec.get("neckline", 0.17)
        keep = ((h > low) & (a < 0.02)) | (a > bare_arm) | (g > bare_leg)
        quads, uvs = quads[keep], uvs[keep]
        normal = normals_of(p, np.array([[c[0] for c in f] for f in corners]))
        pairs, index = np.unique(
            np.stack([quads.ravel(), uvs.ravel()], 1), axis = 0, return_inverse = True
        )
        uv = self.source.uvs[pairs[:, 1]] * [1, -1] + [0, 1]
        ones = np.ones((len(pairs), 3))
        self.add((f"skin_{self.name}", "albedo"), p[pairs[:, 0]], normal[pairs[:, 0]], uv, ones, self.weights[pairs[:, 0]], index.reshape(-1, 4))  # fmt: skip
        for (low_i, high_i), group in zip(self.source.eyes, ("helper-l-eye", "helper-r-eye")):
            quads = self.source.quads(group)
            middle = p[low_i : high_i + 1].mean(0)
            used, faces = np.unique(quads, return_inverse = True)
            way = (p[used] - middle) / self.eye_size
            uv = np.stack([0.5 + way[:, 0] * 0.5, 0.5 - way[:, 1] * 0.5], 1)
            uv = np.where(way[:, 2:3] < 0, 0.02, uv)
            self.add((f"eye_{self.spec.get('eyes', 'brown')}", "albedo"), p[used], way, uv, np.ones((len(used), 3)), self.rigid("head", len(used)), faces.reshape(-1, 4))  # fmt: skip

    def scalp(self, p: np.ndarray) -> np.ndarray:
        """How much hair grows at each point of the head, 0..1."""
        brow = self.eye[0][1] + 0.052
        ear = self.middle[2] + 0.012
        front = np.clip(
            (p[..., 1] - brow - 0.012 + (np.abs(p[..., 0]) / 0.075) ** 2 * 0.004) / 0.01, 0, 1
        )
        behind = np.clip((ear - 0.012 - p[..., 2]) / 0.012, 0, 1) * np.clip(
            (p[..., 1] - self.mouth[1] - 0.012) / 0.02, 0, 1
        )
        temple = np.clip((ear + 0.022 - p[..., 2]) / 0.01, 0, 1) * np.clip(
            (p[..., 1] - self.eye[0][1] - 0.022) / 0.012, 0, 1
        )
        return np.maximum(np.maximum(front, behind), temple) * (1 - self.ear(p))

    def ear(self, p: np.ndarray) -> np.ndarray:
        side = np.clip((np.abs(p[..., 0]) - self.skull[0] * 0.93) / 0.002, 0, 1)
        return (
            side
            * (np.abs(p[..., 1] - self.eye[0][1] + 0.012) < 0.045)
            * (np.abs(p[..., 2] - self.middle[2]) < 0.05)
        )

    def jaw(self, p: np.ndarray) -> np.ndarray:
        """Where a beard grows, 0..1."""
        side = np.abs(p[..., 0])
        top = self.nose[1] - 0.014 + np.clip(side - 0.024, 0, 1) * 0.7
        lower = np.clip((top - p[..., 1]) / 0.006, 0, 1) * np.clip(
            (p[..., 1] - self.chin + 0.03) / 0.015, 0, 1
        )
        front = np.clip((p[..., 2] - self.middle[2] - 0.004) / 0.012, 0, 1)
        lips = (
            np.clip(1.35 - np.hypot(side / 0.026, (p[..., 1] - self.mouth[1]) / 0.0105), 0, 1) * 3
        )
        return lower * front * (1 - np.clip(lips, 0, 1))

    def hair(
        self,
        colour: str,
        thick: float = 0.014,
        beard: float = 0.0,
        long: bool = False,
    ) -> None:
        quads = self.source.quads("body")
        p = self.points[quads].mean(1)
        head = self.weights[quads, BONES.index("head")].mean(1) > 0.55
        dark = kit.mix(colour, "#000000", 0.25)

        def shaggy(points, _used):
            return (
                points
                + normals_like(points, self.middle)
                * (lumps(points, 0.022, 1.3) * thick * 0.35)[:, None]
            )

        def tone(points):
            much = (lumps(points * [1, 0.3, 1], 0.012, 5.0) * 0.5 + 0.5)[:, None]
            return linear(dark) * (1 - much) + linear(colour) * much

        if thick:
            self.wear(
                quads[head & (self.scalp(p) > 0.5)],
                thick,
                "hair",
                tone,
                smooth = 4,
                shape = shaggy,
                fade = True,
            )
        if beard:
            self.wear(
                quads[head & (self.jaw(p) > 0.5)],
                beard,
                "hair",
                tone,
                smooth = 2,
                shape = shaggy if thick else None,
                fade = True,
            )
        if long:
            quads = self.source.quads("helper-hair")
            q = self.points[quads].mean(1)
            face = (q[:, 2] > self.middle[2] + 0.03) & (q[:, 1] < self.eye[0][1] + 0.075)
            low = self.neck - 0.045

            def fall(points, _used):
                points = points.copy()
                under = points[:, 1] < low
                points[under, 1] = low + (points[under, 1] - low) * 0.25
                return (
                    points
                    + normals_like(points, self.middle)
                    * (lumps(points * [1, 0.25, 1], 0.03) * 0.007)[:, None]
                )

            self.wear(
                quads[~face & (q[:, 1] > low - 0.1)],
                0.004,
                "hair",
                tone,
                smooth = 1,
                rim = 0.02,
                shape = fall,
            )

    def paint(
        self,
        out: Path,
        size: int = 1024,
    ) -> None:
        """The person's skin: tone, lips, brows, eyelids, stubble, pores."""
        spec, folder = self.spec, out / f"skin_{self.name}"
        folder.mkdir(parents = True, exist_ok = True)
        place = np.full((size, size, 3), np.nan)
        for face in self.source.faces["body"]:
            ids, uv = [c[0] for c in face], self.source.uvs[[c[1] for c in face]] * [1, -1] + [0, 1]
            if self.weights[ids, BONES.index("head")].mean() < 0.3:
                continue
            for tri in ((0, 1, 2), (0, 2, 3)):
                stamp(place, uv[list(tri)] * size, self.points[[ids[t] for t in tri]])
        known = ~np.isnan(place[..., 0])
        nearest = ndimage.distance_transform_edt(
            ~known, return_distances = False, return_indices = True
        )
        face = ndimage.binary_dilation(known, iterations = 6)
        place = np.where(face[..., None], place[tuple(nearest)], 0.0)

        def mask(name: str) -> np.ndarray:
            with Image.open(self.source.data / "textures" / f"mpfb_{name}.jpg") as picture:
                return (
                    np.asarray(picture.convert("L").resize((size, size), Image.LANCZOS), float)
                    / 255
                )

        broad, fine = materials.cloud(size, 7, 1.6, 3), materials.cloud(size, 8, 0.4, 90)
        base = colour_of(spec.get("skin", "#d9a582"))
        look = base * (0.93 + broad[..., None] * 0.1 + fine[..., None] * 0.05)
        warm = np.array([1.0, 0.74, 0.68])

        def toward(
            target,
            much,
            everywhere: bool = False,
        ) -> None:
            nonlocal look
            much = (np.clip(much, 0, 1) * (1 if everywhere else face))[..., None]
            look = look * (1 - much) + target * much

        x, y, z = np.abs(place[..., 0]), place[..., 1], place[..., 2]
        eye = self.eye[0]
        for spot, wide, much in (
            ((0.036, self.nose[1] + 0.004, 0), 0.02, 0.28),
            ((0, self.nose[1], 0), 0.013, 0.3),
        ):
            near = np.exp(-(((x - spot[0]) / wide) ** 2 + ((y - spot[1]) / wide) ** 2)) * (
                z > self.middle[2]
            )
            toward(look * warm, near * much)
        toward(look * warm, mask("ears") * 0.25)
        toward(
            look * [0.80, 0.70, 0.70],
            np.exp(-(((x - eye[0]) / 0.019) ** 2 + ((y - eye[1] + 0.004) / 0.012) ** 2))
            * (z > self.middle[2] + 0.03)
            * 0.75,
        )
        lips = np.clip(mask("lips") * 1.4, 0, 1)
        toward(
            look
            * (
                np.array([0.86, 0.52, 0.52])
                if spec["sex"] == "female"
                else np.array([0.84, 0.62, 0.6])
            ),
            lips * 0.85,
        )
        hair = colour_of(spec.get("hair", "#3a2a1e"))
        strokes = materials.cloud(size, 9, 0.2, 60)
        arch = eye[1] + 0.0215 + 0.004 * np.sin(np.clip((x - 0.012) / 0.042, 0, 1) * math.pi * 0.85)
        slim = (0.0032 if spec["sex"] == "female" else 0.0046) * (
            1.15 - np.clip((x - 0.03) / 0.03, 0, 1) * 0.7
        )
        brow = np.clip(1.25 - np.abs(y - arch) / slim, 0, 1) * (
            (x > 0.011) & (x < 0.052) & (z > self.middle[2])
        )
        toward(hair * 0.75, brow * (0.55 + strokes * 0.6))
        if spec["sex"] == "male" and spec.get("stubble", 0.35):
            toward(
                look * 0.45 + hair * 0.3,
                self.jaw(place) * spec.get("stubble", 0.35) * (0.4 + strokes),
            )
        if spec.get("mane", True):
            toward(hair * 0.7, self.scalp(place) * 0.85)
        if spec.get("grime"):
            toward(colour_of("#4a3a2e"), np.clip(broad * 2.2 - 0.9, 0, 1) * spec["grime"], True)
        toward(look * [1.05, 0.9, 0.86], mask("fingernails") * 0.5, True)
        brow = brow * face
        height = fine * 0.5 + materials.cloud(size, 10, 0.5, 40) * 0.5 + brow * strokes * 0.8
        gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 1.1
        gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 1.1
        normal = np.dstack([-gx, gy, np.ones_like(height)])
        normal /= np.linalg.norm(normal, axis = 2, keepdims = True)
        shine = (
            0.52
            + fine * 0.14
            - lips * 0.14
            - np.exp(-((x / 0.012) ** 2 + ((y - self.nose[1]) / 0.03) ** 2)) * 0.08 * face
        )
        orm = np.dstack([np.ones_like(height), np.clip(shine, 0, 1), np.zeros_like(height)])
        for kind, picture in (("albedo", look), ("normal", normal * 0.5 + 0.5), ("orm", orm)):
            data = (np.clip(picture, 0, 1) * 255 + 0.5).astype(np.uint8)
            side = size if kind == "albedo" else size // 2
            Image.fromarray(data).resize((side, side), Image.LANCZOS).save(
                folder / f"{kind}.jpg", quality = 88
            )

    # -- the file

    def save(self, path: Path) -> dict:
        return write(path, self)


def colour_of(text: str) -> np.ndarray:
    text = text.lstrip("#")
    return np.array([int(text[i : i + 2], 16) / 255 for i in (0, 2, 4)])


def normals_like(points, middle) -> np.ndarray:
    way = points - middle
    return way / np.maximum(np.linalg.norm(way, axis = 1, keepdims = True), 1e-9)


def normals_of(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    c = points[faces]
    flat = np.cross(c[:, 2] - c[:, 0], c[:, -1] - c[:, 1])
    made = np.zeros_like(points)
    for i in range(faces.shape[1]):
        np.add.at(made, faces[:, i], flat)
    return made / np.maximum(np.linalg.norm(made, axis = 1, keepdims = True), 1e-12)


def stamp(picture: np.ndarray, uv: np.ndarray, values: np.ndarray) -> None:
    """One triangle drawn into a picture, its corners' values blended across it."""
    low, high = np.floor(uv.min(0)).astype(int), np.ceil(uv.max(0)).astype(int) + 1
    low, high = np.maximum(low, 0), np.minimum(high, picture.shape[0])
    if (high <= low).any():
        return
    x, y = np.meshgrid(np.arange(low[0], high[0]) + 0.5, np.arange(low[1], high[1]) + 0.5)
    (ax, ay), (bx, by), (cx, cy) = uv
    area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
    if abs(area) < 1e-9:
        return
    b = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / area
    c = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / area
    a = 1 - b - c
    inside = (a >= -0.02) & (b >= -0.02) & (c >= -0.02)
    made = a[..., None] * values[0] + b[..., None] * values[1] + c[..., None] * values[2]
    picture[low[1] : high[1], low[0] : high[0]][inside] = made[inside]


def arrays(thing) -> list[tuple]:
    """A Blender object as arrays in the game's axes, one set per material."""
    mesh = thing.data
    if not mesh.uv_layers:
        kit._wrap(mesh, 1.0, False)
    count = len(mesh.loops)
    spot, vertex = np.empty(len(mesh.vertices) * 3, np.float32), np.empty(count, np.int32)
    mesh.vertices.foreach_get("co", spot)
    mesh.loops.foreach_get("vertex_index", vertex)
    normal, uv, tone = (
        np.empty(count * 3, np.float32),
        np.empty(count * 2, np.float32),
        np.empty(count * 4, np.float32),
    )
    mesh.corner_normals.foreach_get("vector", normal)
    mesh.uv_layers[0].data.foreach_get("uv", uv)
    mesh.color_attributes[0].data.foreach_get("color", tone)
    spot, normal = spot.reshape(-1, 3)[vertex], normal.reshape(-1, 3)
    uv, tone = uv.reshape(-1, 2) * [1, -1], tone.reshape(-1, 4)[:, :3]
    axes = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    made = []
    for slot, mat in enumerate(mesh.materials):
        triangles = []
        for poly in mesh.polygons:
            if poly.material_index == slot:
                loops = list(poly.loop_indices)
                triangles += [(loops[0], a, b) for a, b in zip(loops[1:], loops[2:])]
        if not triangles:
            continue
        used, faces = np.unique(np.array(triangles), return_inverse = True)
        look = (mat["surface"], mat["kind"]) if mat.get("surface") else (mat.name, "plain")
        made.append(
            (
                look,
                spot[used] @ axes.T,
                normal[used] @ axes.T,
                uv[used],
                tone[used],
                faces.reshape(-1, 3),
            )
        )
    kit.bpy.data.objects.remove(thing)
    return made


CALM = ("Idle", "Unarmed_Idle", "Interact", "Use_Item", "Cheer", "Hit", "Block", "Spellcast", "Throw", "1H_", "2H_", "Unarmed_", "Dualwield", "PickUp")  # fmt: skip
FREE = ("Jump", "Lie", "Sit", "Death", "Dodge", "T-Pose")


def straighter(turns: np.ndarray, bone: str, movement: str, bones: Skeleton) -> np.ndarray:
    """Short legs stand with their knees bent; long ones hardly do. Every joint of the leg by the same
    share, so the sole stays level."""
    if bone.split(".")[0] not in ("upperleg", "lowerleg", "foot"):
        return turns
    share = 0.42 if movement.startswith(CALM) else 0.7 if movement.startswith("Walking") else 1.0
    if share == 1.0:
        return turns
    rest = np.array(bones.doc["nodes"][bones.names[bone]].get("rotation", (0, 0, 0, 1)), float)
    turns = np.where((turns @ rest)[:, None] < 0, -turns, turns)
    made = rest * (1 - share) + turns * share
    return made / np.linalg.norm(made, axis = 1, keepdims = True)


def stand(movement: dict, person: "Person", stride: float):
    """How much to raise the hips over a movement's time so that the lower foot is on the ground."""
    bones, name = person.bones, movement["name"]
    if name.startswith(FREE):
        return lambda times: np.zeros(len(times))
    tracks = {}
    for channel in movement["channels"]:
        node = bones.doc["nodes"][channel["target"]["node"]].get("name")
        sampler = movement["samplers"][channel["sampler"]]
        if channel["target"]["path"] == "rotation" and node.split(".")[0] in (
            "root",
            "hips",
            "upperleg",
            "lowerleg",
            "foot",
        ):
            turns = np.frombuffer(bones.raw(sampler["output"])[1], "<f4").reshape(-1, 4)
            turns = closer(straighter(turns, node, name, bones), node, name, bones)
        elif channel["target"]["path"] == "translation" and node == "hips":
            turns = np.frombuffer(bones.raw(sampler["output"])[1], "<f4").reshape(-1, 3)
        else:
            continue
        tracks[node, channel["target"]["path"]] = (
            np.frombuffer(bones.raw(sampler["input"])[1], "<f4"),
            turns,
        )

    def at(node: str, path: str, time: float) -> np.ndarray:
        if (node, path) not in tracks:
            return np.array(
                bones.doc["nodes"][bones.names[node]].get(
                    path, (0, 0, 0, 1) if path == "rotation" else (0, 0, 0)
                ),
                float,
            )
        times, values = tracks[node, path]
        value = values[min(int(np.searchsorted(times, time - 1e-4)), len(values) - 1)]
        return value

    rest = np.array(bones.doc["nodes"][bones.names["hips"]].get("translation", (0, 0, 0)), float)
    ground = person.spot["toes.l"][1]

    def missing(time: float) -> float:
        top = matrix(at("root", "rotation", time)) @ matrix(at("hips", "rotation", time))
        place = (at("hips", "translation", time) - rest) * stride + person.spot["hips"]
        low = 1e9
        for side in "lr":
            spin, spot, above = top, place, "hips"
            for part in ("upperleg", "lowerleg", "foot", "toes"):
                bone = f"{part}.{side}"
                step = bones.turn[above].T @ (person.spot[bone] - person.spot[above])
                spot = spot + spin @ step
                if part != "toes":
                    spin = spin @ matrix(at(bone, "rotation", time))
                above = bone
                if part == "foot":
                    low = min(low, spot[1] - person.spot[bone][1] + ground)
            low = min(low, spot[1])
        return ground - low

    if name.startswith(CALM):
        return lambda times: np.array([missing(t) for t in times])
    return lambda times: np.full(len(times), min(missing(t) for t in times))


def closer(turns: np.ndarray, bone: str, movement: str, bones: Skeleton) -> np.ndarray:
    """The adventurers are broad and short: what keeps their arms and legs clear of the body looks like a
    swagger on a real one. Hanging arms come nearer to the side, legs under the hips."""
    part = bone.split(".")[0]
    if part not in ("upperarm", "upperleg") or movement.startswith(
        ("2H_", "Lie", "Sit", "Death", "T-Pose")
    ):
        return turns
    top = bones.turn[bones.above[bone]]
    keep = 0.42 if part == "upperarm" else 0.62
    made = turns.copy()
    for i, q in enumerate(turns):
        spin = top @ matrix(q)
        way = spin[:, 1]  # a bone's length runs along its Y
        if way[1] >= 0:
            continue
        out = math.atan2(way[0], -way[1])
        side = 1 if bone.endswith("l") else -1
        if out * side <= 0:
            continue
        hangs = min(1.0, -way[1] * 1.6)
        back = about((0, 0, 1), math.degrees(-out * (1 - keep) * hangs))
        new = quaternion(top.T @ back @ spin)
        made[i] = new if new @ q >= 0 else -new
    return made


def quaternion(m: np.ndarray) -> np.ndarray:
    k = np.array([
        [m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0],
        [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
        [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
        [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], m[0, 0] + m[1, 1] + m[2, 2]],
    ])  # fmt: skip
    values, vectors = np.linalg.eigh(k / 3)
    return vectors[:, values.argmax()]


GLOW = {
    "glow_blue": "#4fc3ff",
    "glow_red": "#ff4a3a",
    "glow_green": "#69ff8a",
    "glow_warm": "#ffb35a",
}


def write(path: Path, person: Person) -> dict:
    """The .glb: the skeleton as it is, longer bones, the parts on it, the movements."""
    bones = person.bones
    doc: dict = {
        "asset": {"version": "2.0", "generator": "Ganjalf Studio"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [], "meshes": [], "accessors": [], "bufferViews": [], "materials": [], "images": [], "textures": [],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
    }  # fmt: skip
    blob = bytearray()
    looks: dict[tuple, int] = {}

    def store(
        data: bytes,
        kind: str,
        component: int,
        count: int,
        target: int = 0,
        **more,
    ) -> int:
        while len(blob) % 4:
            blob.append(0)
        view = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            view["target"] = target
        doc["bufferViews"].append(view)
        blob.extend(data)
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": component, "count": count, "type": kind, **more})  # fmt: skip
        return len(doc["accessors"]) - 1

    def picture(surface: str, kind: str) -> dict:
        doc["images"].append(
            {"uri": f"../../surfaces/{surface}_{kind}.jpg", "mimeType": "image/jpeg"}
        )
        doc["textures"].append({"source": len(doc["images"]) - 1, "sampler": 0})
        return {"index": len(doc["textures"]) - 1}

    def material(look: tuple) -> int:
        if look in looks:
            return looks[look]
        surface, kind = look
        if kind == "plain":
            made: dict = {
                "name": surface,
                "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.4},
            }
            if surface in GLOW:
                made["emissiveFactor"] = [round(float(v), 3) for v in linear(GLOW[surface])]
                made["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": 3.0}}
                doc["extensionsUsed"] = ["KHR_materials_emissive_strength"]
        else:
            wear = picture(surface, "orm")
            made = {
                "name": f"@{surface}|{kind}",
                "pbrMetallicRoughness": {"baseColorTexture": picture(surface, kind), "metallicRoughnessTexture": wear},
                "normalTexture": picture(surface, "normal"), "occlusionTexture": wear,
            }  # fmt: skip
        doc["materials"].append(made)
        looks[look] = len(doc["materials"]) - 1
        return looks[look]

    def primitive(
        look: tuple,
        points,
        normals,
        uvs,
        colours,
        faces,
        weights = None,
    ) -> dict:
        faces = np.asarray(faces)
        if faces.shape[1] == 4:
            faces = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
        points = np.asarray(points, np.float32)
        count = len(points)
        tone = (
            np.clip(np.concatenate([colours, np.ones((count, 1))], 1), 0, 1) * 65535 + 0.5
        ).astype("<u2")
        made = {
            "POSITION": store(points.tobytes(), "VEC3", 5126, count, 34962, min = points.min(0).tolist(), max = points.max(0).tolist()),
            "NORMAL": store(np.asarray(normals, np.float32).tobytes(), "VEC3", 5126, count, 34962),
            "TEXCOORD_0": store(np.asarray(uvs, np.float32).tobytes(), "VEC2", 5126, count, 34962),
            "COLOR_0": store(tone.tobytes(), "VEC4", 5123, count, 34962, normalized = True),
        }  # fmt: skip
        if weights is not None:
            order = np.argsort(-weights, 1)[:, :4]
            much = np.take_along_axis(weights, order, 1)
            much = much / much.sum(1, keepdims = True)
            order = np.where(much > 0, order, 0)
            made["JOINTS_0"] = store(order.astype(np.uint8).tobytes(), "VEC4", 5121, count, 34962)
            made["WEIGHTS_0"] = store(much.astype(np.float32).tobytes(), "VEC4", 5126, count, 34962)
        index = store(faces.astype("<u4").tobytes(), "SCALAR", 5125, faces.size, 34963)
        return {"attributes": made, "indices": index, "material": material(look)}

    number: dict[str, int] = {}
    order = ["Rig", "root", "hips", "spine", "chest", "head"] + [
        f"{part}.{side}"
        for side in "lr"
        for part in (
            "upperarm",
            "lowerarm",
            "wrist",
            "hand",
            "handslot",
            "upperleg",
            "lowerleg",
            "foot",
            "toes",
        )
    ]
    for name in order:
        node = bones.doc["nodes"][bones.names[name]]
        made: dict = {"name": name}
        if name != "Rig":
            above = bones.above[name]
            step = person.spot[name] - person.spot.get(above, np.zeros(3))
            made["translation"] = [round(float(v), 6) for v in bones.turn[above].T @ step]
            made["rotation"] = node.get("rotation", [0, 0, 0, 1])
            doc["nodes"][number[above]].setdefault("children", []).append(len(doc["nodes"]))
        number[name] = len(doc["nodes"])
        doc["nodes"].append(made)

    primitives = []
    for look, parts in person.parts.items():
        start, joined = 0, [[], [], [], [], [], []]
        for part in parts:
            faces = np.asarray(part[5])
            if faces.shape[1] == 4:
                faces = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
            for i in range(5):
                joined[i].append(np.asarray(part[i]))
            joined[5].append(faces + start)
            start += len(part[0])
        points, normals, uvs, colours, weights, faces = (np.concatenate(x) for x in joined)
        primitives.append(primitive(look, points, normals, uvs, colours, faces, weights))
    inverse = []
    for name in BONES:
        spin = bones.turn[name]
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = spin.T, -spin.T @ person.spot[name]
        inverse.append(m.T)
    binds = store(np.array(inverse, np.float32).tobytes(), "MAT4", 5126, len(BONES))
    doc["skins"] = [
        {
            "joints": [number[b] for b in BONES],
            "inverseBindMatrices": binds,
            "skeleton": number["root"],
        }
    ]
    doc["meshes"].append({"name": person.name, "primitives": primitives})
    doc["nodes"].append({"name": "body", "mesh": 0, "skin": 0})
    doc["nodes"][0].setdefault("children", []).append(len(doc["nodes"]) - 1)

    shared: dict[str, int] = {}
    for slot, name, thing, at, spin in person.held:
        key = json.dumps([thing[0], slot[-1]])
        if key not in shared:
            doc["meshes"].append(
                {"name": thing[0], "primitives": [primitive(*part) for part in thing[1]]}
            )
            shared[key] = len(doc["meshes"]) - 1
        doc["nodes"].append(
            {"name": name, "mesh": shared[key], "translation": at, "rotation": spin}
        )
        doc["nodes"][number[slot]].setdefault("children", []).append(len(doc["nodes"]) - 1)

    stride = person.spot["upperleg.l"][1] / bones.at["upperleg.l"][1]
    doc["animations"], times = [], {}
    for old in bones.doc["animations"]:
        channels, samplers = [], []
        lifted = stand(old, person, stride)
        for channel in old["channels"]:
            name, what = (
                bones.doc["nodes"][channel["target"]["node"]].get("name"),
                channel["target"]["path"],
            )
            if name not in number or name.startswith("handslot") or what == "scale":
                continue
            if what == "translation" and name != "hips":
                continue
            sampler = old["samplers"][channel["sampler"]]
            if sampler["input"] not in times:
                info, data = bones.raw(sampler["input"])
                times[sampler["input"]] = store(
                    data, "SCALAR", 5126, info["count"], min = info["min"], max = info["max"]
                )
            info, data = bones.raw(sampler["output"])
            if what == "translation":
                rest = np.array(
                    bones.doc["nodes"][bones.names["hips"]].get("translation", (0, 0, 0))
                )
                moved = (np.frombuffer(data, "<f4").reshape(-1, 3) - rest) * stride + person.spot[
                    "hips"
                ]
                moved[:, 1] += lifted(np.frombuffer(bones.raw(sampler["input"])[1], "<f4"))
                data = moved.astype("<f4").tobytes()
                values = store(data, "VEC3", 5126, info["count"])
            else:
                turns = straighter(
                    np.frombuffer(data, "<f4").reshape(-1, 4), name, old["name"], bones
                )
                turns = closer(turns, name, old["name"], bones)
                small = np.round(np.clip(turns, -1, 1) * 32767).astype("<i2")
                if len(small) > 1 and np.ptp(small, 0).max() <= 2:
                    ends = bones.doc["accessors"][sampler["input"]]
                    key = f"{ends['min']}{ends['max']}"
                    if key not in times:
                        both = np.array([ends["min"][0], ends["max"][0]], "<f4").tobytes()
                        times[key] = store(
                            both, "SCALAR", 5126, 2, min = ends["min"], max = ends["max"]
                        )
                    values = store(small[[0, -1]].tobytes(), "VEC4", 5122, 2, normalized = True)
                    samplers.append(
                        {"input": times[key], "output": values, "interpolation": "LINEAR"}
                    )
                    channels.append(
                        {
                            "sampler": len(samplers) - 1,
                            "target": {"node": number[name], "path": what},
                        }
                    )
                    continue
                values = store(small.tobytes(), "VEC4", 5122, info["count"], normalized = True)
            samplers.append({"input": times[sampler["input"]], "output": values, "interpolation": sampler.get("interpolation", "LINEAR")})  # fmt: skip
            channels.append(
                {"sampler": len(samplers) - 1, "target": {"node": number[name], "path": what}}
            )
        doc["animations"].append({"name": old["name"], "channels": channels, "samplers": samplers})
    while len(blob) % 4:
        blob.append(0)
    doc["buffers"] = [{"byteLength": len(blob)}]
    text = json.dumps(doc, separators = (",", ":")).encode()
    text += b" " * (-len(text) % 4)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(
        b"glTF" + struct.pack("<II", 2, 28 + len(text) + len(blob)) + struct.pack("<I", len(text)) + b"JSON" + text
        + struct.pack("<I", len(blob)) + b"BIN\0" + bytes(blob)
    )  # fmt: skip
    triangles = sum(doc["accessors"][p["indices"]]["count"] // 3 for p in primitives)
    return {"name": person.name, "triangles": triangles, "bytes": path.stat().st_size}
