# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: the index of the ready models, with their real sizes and animations.

python library.py <kit folder>      writes <kit folder>/library.json
"""

from __future__ import annotations

import itertools
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

# Folder of each pack, how much its models are enlarged to match a 1.9 m person, and what is in it.
PACKS = {
    "adventurers": (1.0, "characters with 76 animations, their weapons and shields"),
    "skeletons": (1.0, "skeleton characters with animations, and their weapons"),
    "dungeon": (1.0, "dungeon walls, floors, stairs, furniture, chests, coins, bottles, banners"),
    "halloween": (1.0, "graves, crypt, fences, lanterns, dead trees, pumpkins, bones"),
    "furniture": (1.0, "beds, chairs, tables, lamps, shelves, rugs, pictures"),
    "restaurant": (1.0, "kitchen, food, crates, plates, jars, tables"),
    "prototype": (1.0, "crates, doors, walls, stairs, targets for testing"),
    "medieval": (6.0, "medieval buildings in four colours, walls, bridges, ships, nature"),
    "city": (5.0, "modern buildings, roads, cars, street furniture"),
    "space": (3.0, "space base modules, landers, solar panels, vehicles, rocks"),
    "scifi": (
        1.0,
        "realistic, with photographed-looking metal: two animated robots, a truck, a train, containers, "
        "crates, barriers, lights, walls, gates",
    ),
    "people": (
        1.0,
        "realistic people with the same 76 animations as the adventurers: knight, guard, barbarian, mage, "
        "rogue, villagers, undead, soldiers, armoured operatives, people of today, each with weapons to hold",
    ),
}


def document(path: Path) -> dict:
    data = path.read_bytes()
    if path.suffix == ".glb":
        return json.loads(data[20 : 20 + struct.unpack("<I", data[12:16])[0]])
    return json.loads(data)


def matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    turn = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    made = np.eye(4)
    made[:3, :3] = turn * np.array(node.get("scale", (1, 1, 1)))
    made[:3, 3] = node.get("translation", (0, 0, 0))
    return made


def measure(doc: dict) -> list[float]:
    """Width, height and depth in metres; the far version and a character's extra weapons left out."""
    low, high = np.full(3, 1e9), np.full(3, -1e9)

    def walk(index: int, above: np.ndarray, held: bool) -> None:
        nonlocal low, high
        node = doc["nodes"][index]
        here = above @ matrix(node)
        held = held or str(node.get("name", "")).startswith("handslot")
        if "mesh" in node and not held and node.get("name") != "far":
            place = np.eye(4) if "skin" in node else here
            for part in doc["meshes"][node["mesh"]]["primitives"]:
                box = doc["accessors"][part["attributes"]["POSITION"]]
                for corner in itertools.product((0, 1), repeat = 3):
                    p = [(box["min"], box["max"])[c][i] for i, c in enumerate(corner)]
                    at = (place @ np.array([*p, 1.0]))[:3]
                    low, high = np.minimum(low, at), np.maximum(high, at)
        for child in node.get("children", ()):
            walk(child, here, held)

    for root in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4), False)
    return [round(float(v), 2) for v in np.maximum(high - low, 0)]


def holds(doc: dict) -> list[str]:
    """What a character can carry: the meshes in its hand slots."""
    return [
        doc["nodes"][child].get("name", "")
        for node in doc["nodes"]
        if str(node.get("name", "")).startswith("handslot")
        for child in node.get("children", ())
        if "mesh" in doc["nodes"][child]
    ]


def build(kit: Path) -> dict:
    models: dict[str, dict] = {}
    groups = [(p, kit / "packs" / p, scale) for p, (scale, _) in PACKS.items()]
    for pack, folder, scale in [*groups, ("", kit / "nature", 1.0)]:
        found = sorted(folder.rglob("*.glb")) + sorted(folder.rglob("*.gltf"))
        for path in found:
            stem = path.name.split(".")[0]
            name = f"{pack}/{stem}" if pack else stem
            if name in models:
                continue
            doc = document(path)
            entry = {
                "file": os.path.relpath(path, kit).replace(os.sep, "/"),
                "scale": scale,
                "size": [round(v * scale, 2) for v in measure(doc)],
            }
            if not pack and (kit / "real" / path.name).is_file():
                entry["real"] = f"real/{path.name}"
            anims = [a.get("name", "") for a in doc.get("animations", ())]
            if anims:
                entry["animations"] = anims
            if holds(doc):
                entry["holds"] = holds(doc)
            models[name] = entry
    present = {name.split("/")[0] for name in models if "/" in name}
    index = {
        "packs": {p: about for p, (_, about) in PACKS.items() if p in present},
        "models": models,
    }
    (kit / "library.json").write_text(json.dumps(index, separators = (",", ":")), encoding = "utf-8")
    return index


if __name__ == "__main__":
    print(len(build(Path(sys.argv[1]))["models"]))
