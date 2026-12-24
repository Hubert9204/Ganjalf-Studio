# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: builds the open world a project's world.json describes.

Runs in the games toolkit's own Python (numpy, scipy, pillow), inside the sandbox. Reads world.json,
writes the folder world/: height, control and colour maps for Terrain3D, everything placed (props,
vegetation, roads), layout.json for the game's scripts and map.png for the player and for checking.
The same world.json always gives the same world.

    python worldgen.py <project folder> <library index json>
"""

from __future__ import annotations

import heapq
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

CELL = 64.0  # metres of one streamed square; the game reads it from layout.json
TEXTURES = ("grass", "forest", "dirt", "rock", "sand", "snow")
GRASS, FOREST, DIRT, ROCK, SAND, SNOW = range(6)


class WorldError(ValueError):
    """world.json asks for something that cannot be built. The message is for its author."""


def number(value, low: float, high: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise WorldError(f"{name} must be a number from {low:g} to {high:g}, not {value!r}")
    return float(value)


# ---------------------------------------------------------------- noise


def _lattice(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    h = (x.astype(np.uint32) * np.uint32(374761393)) ^ (y.astype(np.uint32) * np.uint32(668265263))
    h = (h ^ np.uint32((seed * 2654435761) & 0xFFFFFFFF)) * np.uint32(1274126177)
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1103515245)
    angle = (h ^ (h >> np.uint32(16))).astype(np.float32) * np.float32(2 * math.pi / 4294967296)
    return np.cos(angle), np.sin(angle)


def perlin(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Gradient noise, about -1..1."""
    xi, yi = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    fx, fy = (x - xi).astype(np.float32), (y - yi).astype(np.float32)
    u, v = fx**3 * (fx * (fx * 6 - 15) + 10), fy**3 * (fy * (fy * 6 - 15) + 10)

    def corner(dx: int, dy: int) -> np.ndarray:
        gx, gy = _lattice(xi + dx, yi + dy, seed)
        return gx * (fx - dx) + gy * (fy - dy)

    top = corner(0, 0) * (1 - u) + corner(1, 0) * u
    low = corner(0, 1) * (1 - u) + corner(1, 1) * u
    return (top * (1 - v) + low * v) * 1.5


def fbm(
    x,
    y,
    seed: int,
    octaves: int = 5,
    gain: float = 0.5,
) -> np.ndarray:
    total, weight, amp, freq = 0.0, 0.0, 1.0, 1.0
    for i in range(octaves):
        total = total + perlin(x * freq + i * 17.3, y * freq - i * 9.1, seed + i * 101) * amp
        weight, amp, freq = weight + amp, amp * gain, freq * 2.03
    return total / weight


def ridged(
    x,
    y,
    seed: int,
    octaves: int = 6,
) -> np.ndarray:
    """Mountain crests: sharp ridges, with detail only near the crests."""
    total, weight, amp, freq, carry = 0.0, 0.0, 1.0, 1.0, 1.0
    for i in range(octaves):
        n = 1.0 - np.abs(perlin(x * freq + i * 31.7, y * freq + i * 5.3, seed + i * 57))
        n = n * n * carry
        carry = np.clip(n * 1.6, 0, 1)
        total, weight, amp, freq = total + n * amp, weight + amp, amp * 0.5, freq * 2.07
    return total / weight


def smooth(a, low: float, high: float):
    t = np.clip((a - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def broad(make, x: np.ndarray, z: np.ndarray, step: int) -> np.ndarray:
    """``make(x, z)`` for shapes much wider than ``step`` samples: worked out coarsely, then smoothed
    up to full size. The grid is even, so the coarse one is every ``step``-th point and one more."""
    size = x.shape[0]
    pitch = float(x[0, 1] - x[0, 0]) * step
    count = size // step + 3
    axis = (np.arange(count, dtype = np.float32) - 1) * pitch + float(x[0, 0])
    small = make(*np.meshgrid(axis, axis)).astype(np.float32)
    at = np.arange(size, dtype = np.float32) / step + 1
    rows = ndimage.map_coordinates(
        small, np.meshgrid(at, np.arange(count), indexing = "ij"), order = 1, mode = "nearest"
    )
    cols = ndimage.map_coordinates(
        rows, np.meshgrid(np.arange(size), at, indexing = "ij"), order = 1, mode = "nearest"
    )
    return ndimage.uniform_filter(cols, step).astype(np.float32)


# ---------------------------------------------------------------- the ground


class World:
    def __init__(self, spec: dict, library: dict, root: Path) -> None:
        self.spec, self.library, self.root = spec, library, root
        self.seed = int(number(spec.get("seed", 1), 0, 2**31, "seed"))
        self.rng = np.random.default_rng(self.seed)
        km = number(spec.get("size_km", 2), 0.5, 8, "size_km")
        self.spacing = 1.0 if km <= 4 else 2.0
        # Terrain3D stores squares of 512 vertices; a world is whole squares around the centre.
        side = max(1, round(km * 1000 / self.spacing / 1024)) * 1024
        self.n, self.half = side, side * self.spacing / 2
        self.terrain = spec.get("terrain") or {}
        self.props: list[dict] = []
        self.places: list[dict] = []
        self.roads: list[list[list[float]]] = []
        axis = (np.arange(side, dtype = np.float32) * self.spacing) - self.half
        self.x, self.z = np.meshgrid(axis, axis)

    # -- shape

    def shape(self) -> None:
        t, s = self.terrain, self.seed
        hills = number(t.get("hills", 18), 0, 200, "terrain.hills")
        peaks = number(t.get("mountains", 160), 0, 1200, "terrain.mountains")
        cover = number(t.get("mountain_cover", 0.35), 0, 1, "terrain.mountain_cover")
        sea = number(t.get("water_cover", 0.15), 0, 0.9, "terrain.water_cover")
        kind = t.get("coast", "island")
        if kind not in ("island", "inland"):
            raise WorldError('terrain.coast is "island" (sea all around) or "inland"')
        x, z = self.x, self.z

        def warped(make):
            """``make`` on bent coordinates, so nothing in the land looks like a grid."""

            def at(px, pz):
                bend = 260.0
                return make(
                    px + fbm(px / 900, pz / 900, s + 1, 3) * bend,
                    pz + fbm(px / 900 + 40, pz / 900 - 13, s + 2, 3) * bend,
                )

            return at

        base = broad(warped(lambda px, pz: fbm(px / 1100, pz / 1100, s + 3, 5)), x, z, 8)
        rolling = broad(warped(lambda px, pz: fbm(px / 260, pz / 260, s + 4, 4)), x, z, 4) * hills
        where = broad(warped(lambda px, pz: fbm(px / 1500 + 7, pz / 1500 + 3, s + 5, 3)), x, z, 8)
        edge = float(np.quantile(where, 1 - cover)) if cover < 1 else float(where.min()) - 1
        mask = smooth(where, edge - 0.08, edge + 0.22) if cover > 0 else np.zeros_like(where)
        crest = broad(warped(lambda px, pz: ridged(px / 620, pz / 620, s + 6)), x, z, 2)
        height = base * 34 + rolling * (1 - 0.6 * mask) + 14 + mask * (crest**1.5) * peaks * 1.25
        height = height + fbm(x / 23, z / 23, s + 7, 2) * (0.35 + 1.6 * mask)
        if kind == "island":
            reach = self.half * 0.9
            bays = broad(lambda px, pz: fbm(px / 480, pz / 480, s + 8, 4), x, z, 8)
            far = np.hypot(x, z) / reach + bays * 0.34
            fall = smooth(far, 0.72, 1.02)
            fall = np.maximum(
                fall, smooth(np.maximum(np.abs(x), np.abs(z)) / self.half, 0.86, 0.97)
            )
            height = height * (1 - fall) - fall * 38
        # The sea level is 0: slide the whole land until the asked share is under water.
        inner = height[np.hypot(x, z) < self.half * 0.72] if kind == "island" else height
        height = height - np.quantile(inner, sea) if sea > 0 else height - inner.min() + 2
        # A gentle shelf at the shore, so there are beaches rather than cliffs everywhere.
        near = np.exp(-((height / 3.0) ** 2))
        self.height = (height * (1 - near * 0.5)).astype(np.float32)
        self._erode()

    def _erode(self) -> None:
        """Slopes steeper than the ground can hold slide down: softer foothills, no spikes."""
        h = self.height
        step = 4
        small = ndimage.zoom(h, 1 / step, order = 1)
        before = small.copy()
        limit = 0.95 * self.spacing * step
        for _ in range(40):
            for axis in (0, 1):
                d = np.diff(small, axis = axis)
                move = (np.sign(d) * np.maximum(np.abs(d) - limit, 0) * 0.25).astype(np.float32)
                pad = [(0, 0), (0, 0)]
                pad[axis] = (0, 1)
                small = small + np.pad(move, pad)
                pad[axis] = (1, 0)
                small = small - np.pad(move, pad)
        self.height = h + ndimage.zoom(small - before, np.array(h.shape) / small.shape, order = 1)

    # -- lookups

    def index(self, x: float, z: float) -> tuple[int, int]:
        i = int(round((z + self.half) / self.spacing))
        j = int(round((x + self.half) / self.spacing))
        return min(max(i, 0), self.n - 1), min(max(j, 0), self.n - 1)

    def ground(self, x: float, z: float) -> float:
        fi = min(max((z + self.half) / self.spacing, 0), self.n - 1.001)
        fj = min(max((x + self.half) / self.spacing, 0), self.n - 1.001)
        i, j = int(fi), int(fj)
        a, b = fi - i, fj - j
        h = self.height
        return float(
            (h[i, j] * (1 - b) + h[i, j + 1] * b) * (1 - a)
            + (h[i + 1, j] * (1 - b) + h[i + 1, j + 1] * b) * a
        )

    # -- places

    def settle(self) -> None:
        """Every place gets a spot: the one asked for, or the best flat dry ground left."""
        wanted = self.spec.get("places") or []
        if not isinstance(wanted, list):
            raise WorldError("places must be a list")
        step = max(1, int(16 / self.spacing))
        coarse = ndimage.uniform_filter(self.height, step * 2)[::step, ::step]
        gy, gx = np.gradient(coarse, 16.0)
        slope = ndimage.maximum_filter(np.hypot(gx, gy), 3)
        cx, cz = self.x[::step, ::step], self.z[::step, ::step]
        names: set[str] = set()
        for number_, raw in enumerate(wanted):
            if not isinstance(raw, dict):
                raise WorldError(f"places[{number_}] must be an object")
            name = str(raw.get("name") or f"Place {number_ + 1}")
            if name in names:
                raise WorldError(f'two places are called "{name}"')
            names.add(name)
            kind = str(raw.get("kind") or "custom")
            if kind not in LAYOUTS:
                raise WorldError(f"{name}: kind must be one of {', '.join(sorted(LAYOUTS))}")
            radius = number(raw.get("radius", LAYOUTS[kind][1]), 4, 400, f"{name}: radius")
            if raw.get("at") is not None:
                at = raw["at"]
                if not isinstance(at, list) or len(at) != 2:
                    raise WorldError(f"{name}: at is [x, z] in metres from the centre")
                limit = self.half - radius
                x = number(at[0], -limit, limit, f"{name}: at x")
                z = number(at[1], -limit, limit, f"{name}: at z")
            else:
                score = slope * 120 + np.hypot(cx, cz) / self.half * 14
                score = score + np.where(coarse < 2.5, 1e4, 0)
                near = str(raw.get("near") or "")
                if near == "coast":
                    score = score + np.abs(coarse - 5) * 3
                elif near == "mountains":
                    score = score - np.clip(coarse, 0, 90) * 0.7
                elif near == "forest":
                    score = score - self._woods(cx, cz) * 30
                elif near == "hilltop":
                    # The highest ground of its surroundings, but not up in the mountains.
                    top = ndimage.maximum_filter(coarse, 15)
                    rise = coarse - ndimage.uniform_filter(coarse, 25)
                    score = score - slope * 100 + (top - coarse) * 6 - np.clip(rise, 0, 40) * 1.5
                    score = score + np.clip(coarse - 80, 0, None) * 0.5
                elif near and near not in {p["name"] for p in self.places}:
                    raise WorldError(
                        f'{name}: near is "coast", "mountains", "forest", "hilltop" or an earlier place'
                    )
                for other in self.places:
                    away = np.hypot(cx - other["x"], cz - other["z"])
                    room = other["radius"] + radius + 40
                    score = score + np.where(away < room, 1e4, 0)
                    if near == other["name"]:
                        score = score + away * 0.12
                    elif not near:
                        score = score + np.clip(self.half * 0.5 - away, 0, None) * 0.05
                score = score + np.where(
                    np.maximum(np.abs(cx), np.abs(cz)) > self.half - radius - 60, 1e5, 0
                )
                score = score + self.rng.random(score.shape) * 3
                k = int(np.argmin(score))
                if score.flat[k] >= 1e4:
                    raise WorldError(
                        f"{name}: no dry free ground left for it; make the world larger, the places "
                        "smaller, or give it a position with at"
                    )
                x, z = float(cx.flat[k]), float(cz.flat[k])
            self.places.append(
                {
                    "name": name,
                    "kind": kind,
                    "x": round(x, 2),
                    "z": round(z, 2),
                    "radius": radius,
                    "spec": raw,
                }
            )
        for place in self.places:
            self._flatten(place)

    def _flatten(self, place: dict) -> None:
        r, x, z = place["radius"], place["x"], place["z"]
        reach = r * 1.9 + 12
        (i0, j0), (i1, j1) = self.index(x - reach, z - reach), self.index(x + reach, z + reach)
        box = np.s_[i0 : i1 + 1, j0 : j1 + 1]
        away = np.hypot(self.x[box] - x, self.z[box] - z)
        inside = away < r
        level = max(float(np.median(self.height[box][inside])), 2.2) if inside.any() else 2.2
        keep = smooth(away, r * 0.95, reach)
        gentle = ndimage.gaussian_filter(self.height[box], 6 / self.spacing) - level
        flat = level + np.clip(gentle * 0.12, -0.5, 0.5) * smooth(away, r * 0.3, r)
        self.height[box] = self.height[box] * keep + flat * (1 - keep)
        place["y"] = round(level, 2)

    # -- roads

    def connect(self) -> None:
        """A road between places, along gentle ground, dry where it can be."""
        self.road = np.zeros((self.n, self.n), np.float32)
        wanted = self.spec.get("roads", "auto")
        by_name = {p["name"]: p for p in self.places}
        pairs: list[tuple[dict, dict]] = []
        if wanted == "auto":
            joined = [p for p in self.places if p["spec"].get("road", True)]
            done, left = joined[:1], joined[1:]
            while left:
                a, b = min(
                    ((p, q) for p in done for q in left),
                    key = lambda e: math.hypot(e[0]["x"] - e[1]["x"], e[0]["z"] - e[1]["z"]),
                )
                pairs.append((a, b))
                done.append(b)
                left.remove(b)
        elif isinstance(wanted, list):
            for pair in wanted:
                if (
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or any(str(p) not in by_name for p in pair)
                ):
                    raise WorldError(f"roads: {pair!r} is not a pair of place names")
                pairs.append((by_name[pair[0]], by_name[pair[1]]))
        else:
            raise WorldError('roads is "auto" or a list of pairs of place names')
        if not pairs:
            return
        step = max(1, int(round(8 / self.spacing)))
        metres = step * self.spacing
        coarse = ndimage.uniform_filter(self.height, step)[::step, ::step]
        for a, b in pairs:
            path = self._route(coarse, metres, a, b)
            if path is None:
                continue
            self.roads.append(path)
            self._lay(path)

    def _route(self, h: np.ndarray, metres: float, a: dict, b: dict):
        size = h.shape[0]

        def cell(p: dict) -> tuple[int, int]:
            return (
                min(max(int(round((p["z"] + self.half) / metres)), 0), size - 1),
                min(max(int(round((p["x"] + self.half) / metres)), 0), size - 1),
            )

        start, goal = cell(a), cell(b)
        best, came = {start: 0.0}, {}
        heap = [(0.0, start)]
        moves = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
        while heap:
            _, here = heapq.heappop(heap)
            if here == goal:
                break
            cost = best[here]
            for di, dj in moves:
                there = (here[0] + di, here[1] + dj)
                if not (0 <= there[0] < size and 0 <= there[1] < size):
                    continue
                run = metres * math.hypot(di, dj)
                rise = abs(float(h[there]) - float(h[here])) / run
                price = run * (1 + rise * 9 + (rise * 6) ** 2)
                if h[there] < 1.0:
                    price *= 14
                total = cost + price
                if total < best.get(there, 1e18):
                    best[there], came[there] = total, here
                    ahead = metres * math.hypot(goal[0] - there[0], goal[1] - there[1])
                    heapq.heappush(heap, (total + ahead, there))
        if goal not in came:
            return None
        cells = [goal]
        while cells[-1] != start:
            cells.append(came[cells[-1]])
        points = np.array(cells[::-1], float)[:, ::-1] * metres - self.half
        for _ in range(4):
            points[1:-1] = (points[:-2] + points[1:-1] * 2 + points[2:]) / 4
        return [[round(float(px), 2), round(float(pz), 2)] for px, pz in points]

    def _lay(self, path: list[list[float]]) -> None:
        width = number(self.spec.get("road_width", 4), 1.5, 14, "road_width")
        line = Image.new("L", (self.n, self.n), 0)
        pixels = [((x + self.half) / self.spacing, (z + self.half) / self.spacing) for x, z in path]
        ImageDraw.Draw(line).line(pixels, fill = 255, width = 1)
        rows, cols = np.nonzero(np.asarray(line))
        pad = int(16 / self.spacing) + 4
        i0, i1 = max(rows.min() - pad, 0), min(rows.max() + pad, self.n)
        j0, j1 = max(cols.min() - pad, 0), min(cols.max() + pad, self.n)
        box = np.s_[i0:i1, j0:j1]
        away = ndimage.distance_transform_edt(np.asarray(line)[box] == 0) * self.spacing
        height = self.height[box]
        level = ndimage.gaussian_filter(height, 7 / self.spacing)
        level = np.maximum(level, 0.7)
        keep = smooth(away, width * 0.55, width * 0.55 + 7)
        self.height[box] = height * keep + level * (1 - keep)
        wobble = perlin(self.x[box] / 5, self.z[box] / 5, self.seed + 90) * 0.7
        worn = 1 - smooth(away + wobble, width * 0.38, width * 0.38 + 1.6)
        self.road[box] = np.maximum(self.road[box], worn)

    # -- what the ground is made of

    def _woods(self, x, z) -> np.ndarray:
        cover = number((self.spec.get("nature") or {}).get("forest", 0.45), 0, 1, "nature.forest")

        def shape(px, pz):
            return fbm(px / 420 + 3, pz / 420 - 8, self.seed + 20, 4)

        n = (broad(shape, x, z, 4) if x.shape[0] >= 1024 else shape(x, z)) * 0.5 + 0.5
        return smooth(n, 0.78 - cover * 0.62, 0.92 - cover * 0.62) if cover > 0 else n * 0

    def paint(self) -> None:
        h = self.height
        gy, gx = np.gradient(h, self.spacing)
        self.slope = np.hypot(gx, gy)
        snow_line = number(self.terrain.get("snow_above", 120), -100, 3000, "terrain.snow_above")
        dry = number(self.terrain.get("dryness", 0.15), 0, 1, "terrain.dryness")
        x, z = self.x, self.z
        patch = broad(lambda px, pz: fbm(px / 34, pz / 34, self.seed + 30, 3), x, z, 2)
        self.woods = self._woods(x, z)
        weight = np.zeros((len(TEXTURES), self.n, self.n), np.float32)
        weight[GRASS] = 1.0
        weight[FOREST] = self.woods * 1.9 + patch * 0.5 - 0.25
        weight[DIRT] = np.where(patch > 0.34, (patch - 0.34) * 6, 0) + dry * 0.8
        for place in self.places:
            away = np.hypot(x - place["x"], z - place["z"])
            worn = 1 - smooth(away + patch * 9, place["radius"] * 0.45, place["radius"] * 0.95)
            weight[DIRT] = np.maximum(weight[DIRT], worn * PLACE_WEAR.get(place["kind"], 0.9) * 2.4)
        weight[DIRT] = np.maximum(weight[DIRT], self.road * 5)
        weight[SAND] = (1 - smooth(h + patch * 1.1, 0.8, 1.9)) * 6 + smooth(dry, 0.45, 1) * 4
        weight[SNOW] = smooth(h + patch * 14, snow_line - 8, snow_line + 18) * 7
        weight[SNOW] *= 1 - smooth(self.slope, 0.9, 1.5)
        weight[ROCK] = smooth(self.slope + patch * 0.12, 0.55, 0.95) * 9
        weight = np.maximum(weight, 0)
        order = np.argsort(weight, axis = 0)
        base, over = order[-1], order[-2]
        first = np.take_along_axis(weight, base[None], 0)[0]
        second = np.take_along_axis(weight, over[None], 0)[0]
        blend = np.clip(second / np.maximum(first + second, 1e-6), 0, 0.5) * 255
        self.base = base
        self.control = (
            (base.astype(np.uint32) << 27)
            | (over.astype(np.uint32) << 22)
            | (blend.astype(np.uint32) << 14)
        )
        # The colour map multiplies the textures: large soft patches, so nothing repeats visibly.
        tone = broad(lambda px, pz: fbm(px / 210, pz / 210, self.seed + 40, 3), x, z, 8)
        warm = broad(lambda px, pz: fbm(px / 520 + 9, pz / 520, self.seed + 41, 3), x, z, 8)
        rgb = np.stack([0.9 + tone * 0.13 + warm * 0.12, 0.92 + tone * 0.12, 0.86 + tone * 0.1])
        if self.spec.get("style") == "realistic":  # drier, uneven meadows
            dry = broad(lambda px, pz: fbm(px / 46 + 3, pz / 46, self.seed + 42, 4), x, z, 4)
            green = TEXTURES.index("grass")
            much = ndimage.gaussian_filter((base == green).astype(np.float32), 1.0)
            rgb = rgb * (
                1 + (np.stack([0.94 + dry * 0.12, 0.8 + dry * 0.06, 0.86 - dry * 0.1]) - 1) * much
            )
            pale = np.stack(
                [0.84 + dry * 0.1, 0.88 + dry * 0.1, 0.94 + dry * 0.1]
            )  # earth, not brick
            rgb = np.where(base == TEXTURES.index("dirt"), rgb * pale, rgb)
        shade = ndimage.gaussian_filter(h, 10 / self.spacing) - h
        rgb = rgb * np.clip(1 - shade * 0.02, 0.8, 1.1)
        wet = 1 - smooth(h, 0.1, 1.4)
        rough = 0.5 - wet * 0.35
        self.colour = (
            np.clip(np.concatenate([rgb * (1 - wet * 0.35), rough[None]]), 0, 1) * 255
        ).astype(np.uint8)

    # -- things

    def put(
        self,
        asset: str,
        x: float,
        z: float,
        turn: float = 0.0,
        scale: float = 1.0,
        up: float = 0.0,
        **more,
    ) -> dict:
        known = self.library["models"].get(asset)
        if known is None and not (self.root / asset).is_file():
            raise WorldError(
                f'there is no model "{asset}": search the library, or give the path of a .glb in '
                "the project"
            )
        size = float((known or {}).get("scale", 1.0)) * scale
        prop = {
            "asset": asset,
            "p": [round(x, 2), round(self.ground(x, z) + up, 3), round(z, 2)],
            "r": round(turn % 360, 1),
            "s": round(size, 3),
            **more,
        }
        self.props.append(prop)
        return prop

    def furnish(self) -> None:
        for place in self.places:
            before = len(self.props)
            LAYOUTS[place["kind"]][0](self, place, np.random.default_rng(self._seed_of(place)))
            extra = place["spec"].get("props") or []
            if not isinstance(extra, list):
                raise WorldError(f"{place['name']}: props must be a list")
            for item in extra:
                if not isinstance(item, dict) or not item.get("asset"):
                    raise WorldError(f"{place['name']}: every prop needs an asset")
                at = item.get("at") or [0, 0]
                if not isinstance(at, list) or len(at) not in (2, 3):
                    raise WorldError(f"{place['name']}: a prop's at is [x, z] or [x, up, z]")
                dx, dz = float(at[0]), float(at[-1])
                self.put(
                    str(item["asset"]),
                    place["x"] + dx,
                    place["z"] + dz,
                    float(item.get("turn", 0)),
                    float(item.get("scale", 1)),
                    float(at[1]) if len(at) == 3 else 0.0,
                    **({"id": str(item["id"])} if item.get("id") else {}),
                )
            for prop in self.props[before:]:
                prop["place"] = place["name"]

    def _seed_of(self, place: dict) -> int:
        return self.seed * 1009 + sum(
            ord(c) * (i + 7) for i, c in enumerate(place["name"] + place["kind"])
        )

    def grow(self) -> None:
        """Trees, bushes, rocks and flowers: denser in woods, never on roads, places or in water."""
        nature = self.spec.get("nature") or {}
        species = nature.get("species") or DEFAULT_SPECIES
        if not isinstance(species, list):
            raise WorldError("nature.species must be a list")
        free = self.road < 0.02
        for place in self.places:
            room = place["radius"] * (0.55 if place["kind"] in ("camp", "landmark") else 0.92)
            (i0, j0), (i1, j1) = (
                self.index(place["x"] - room, place["z"] - room),
                self.index(place["x"] + room, place["z"] + room),
            )
            box = np.s_[i0 : i1 + 1, j0 : j1 + 1]
            free[box] &= np.hypot(self.x[box] - place["x"], self.z[box] - place["z"]) > room
        cells: dict[tuple[int, int, int], list] = {}
        kinds: list[dict] = []
        total = 0
        for number_, one in enumerate(species):
            if not isinstance(one, dict) or not one.get("assets"):
                raise WorldError(f"nature.species[{number_}] needs assets")
            label = f"nature.species[{number_}]"
            assets = [str(a) for a in one["assets"]]
            for asset in assets:
                if asset not in self.library["models"] and not (self.root / asset).is_file():
                    raise WorldError(f'{label}: there is no model "{asset}"')
            per_hectare = number(one.get("per_hectare", 40), 0, 4000, f"{label}.per_hectare")
            if per_hectare == 0:
                continue
            pitch = 100 / math.sqrt(per_hectare)
            count = int(self.half * 2 / pitch)
            rng = np.random.default_rng(self.seed * 31 + number_)
            grid = np.arange(count, dtype = np.float32)
            gx, gz = np.meshgrid(grid, grid)
            px = ((gx + rng.random(gx.shape) * 0.92) * pitch - self.half).ravel()
            pz = ((gz + rng.random(gx.shape) * 0.92) * pitch - self.half).ravel()
            i = np.clip(((pz + self.half) / self.spacing).round().astype(int), 0, self.n - 1)
            j = np.clip(((px + self.half) / self.spacing).round().astype(int), 0, self.n - 1)
            h, s, w = self.height[i, j], self.slope[i, j], self.woods[i, j]
            where = str(one.get("where", "forest"))
            if where not in ("forest", "meadow", "anywhere", "shore", "rocky"):
                raise WorldError(f"{label}.where: forest, meadow, anywhere, shore or rocky")
            chance = {
                "forest": w,
                "meadow": 1 - w,
                "anywhere": np.ones_like(w),
                "shore": 1 - smooth(h, 1.5, 5.0),
                "rocky": np.clip(smooth(s, 0.35, 0.8) + 0.08, 0, 1),
            }[where]
            low, high = one.get("height") or [1.4, 1e4]
            steep = float(one.get("max_slope", 2.0 if where == "rocky" else 0.75))
            keep = (
                (rng.random(len(px)) < chance)
                & (h > float(low))
                & (h < float(high))
                & (s < steep)
                & free[i, j]
            )
            px, pz, h, s = px[keep], pz[keep], h[keep], s[keep]
            size = one.get("scale") or [0.8, 1.25]
            scale = rng.uniform(float(size[0]), float(size[1]), len(px))
            pick = rng.integers(0, len(assets), len(px))
            turn = rng.random(len(px)) * 2 * math.pi
            first = len(kinds)
            for asset in assets:
                known = self.library["models"].get(asset) or {}
                kinds.append(
                    {
                        "asset": asset,
                        "size": float(known.get("scale", 1.0)),
                        "solid": float(one.get("solid", 0)),
                        "far": float(one.get("far", 420)),
                        "shadow": bool(one.get("shadow", True)),
                        "wind": float(one.get("wind", 0)),
                    }
                )
            cx = np.floor((px + self.half) / CELL).astype(int)
            cz = np.floor((pz + self.half) / CELL).astype(int)
            sink = np.minimum(s * 0.35, 0.4) * scale
            rows = np.stack([px, h - sink, pz, turn, scale], 1).astype("<f4")
            key = cx * 1_000_000 + cz * 100 + pick
            order = np.argsort(key, kind = "stable")
            splits = np.nonzero(np.diff(key[order]))[0] + 1
            for group in np.split(order, splits) if len(order) else []:
                g = group[0]
                cells.setdefault((int(cx[g]), int(cz[g]), first + int(pick[g])), []).append(
                    rows[group]
                )
            total += len(px)
        self.kinds, self.plants = kinds, total
        blob, index, at = [], {}, 0
        for (cx_, cz_, kind), parts in sorted(cells.items()):
            data = np.concatenate(parts)
            index.setdefault(f"{cx_},{cz_}", []).append([kind, at, len(data)])
            blob.append(data.tobytes())
            at += len(data)
        self.plant_index, self.plant_data = index, b"".join(blob)

    # -- output

    def picture(self) -> Image.Image:
        step = max(1, self.n // 1024)
        h, base = self.height[::step, ::step], self.base[::step, ::step]
        colours = np.array(
            [
                [122, 158, 84],
                [78, 116, 62],
                [160, 128, 88],
                [132, 128, 122],
                [222, 203, 152],
                [240, 244, 248],
            ],
            np.float32,
        )
        rgb = colours[base]
        gy, gx = np.gradient(h, self.spacing * step)
        light = np.clip(1 + (-gx * 0.6 - gy * 0.8) * 0.75, 0.45, 1.45)[..., None]
        rgb = rgb * light
        deep = np.clip(-h / 24, 0, 1)[..., None]
        sea = np.array([96, 168, 190.0]) * (1 - deep) + np.array([36, 84, 128.0]) * deep
        rgb = np.where((h < 0)[..., None], sea, rgb)
        woods = (self.woods[::step, ::step] > 0.5) & (base <= FOREST) & (h > 1.5)
        speckle = np.random.default_rng(1).random(h.shape) < 0.35
        rgb = np.where((woods & speckle)[..., None], rgb * 0.72, rgb)
        return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")

    def save(self) -> dict:
        out = self.root / "world"
        out.mkdir(exist_ok = True)
        for stale in out.glob("*"):
            if stale.is_file():
                stale.unlink()
        # Under the sea there is nothing to see below this.
        np.maximum(self.height, -60).astype("<f4").tofile(out / "height.bin")
        self.control.astype("<u4").tofile(out / "control.bin")
        np.moveaxis(self.colour, 0, -1).tofile(out / "colour.bin")
        self.base.astype(np.uint8).tofile(out / "ground.bin")
        (out / "plants.bin").write_bytes(self.plant_data)
        spawn = self._spawn()
        layout = {
            "size": self.n,
            "spacing": self.spacing,
            "half": self.half,
            "cell": CELL,
            "textures": list(TEXTURES),
            "style": "realistic" if self.spec.get("style") == "realistic" else "painted",
            "spawn": spawn,
            "places": [{k: v for k, v in p.items() if k != "spec"} for p in self.places],
            "roads": self.roads,
            "props": self.props,
            "plant_kinds": self.kinds,
            "plant_cells": self.plant_index,
        }
        (out / "layout.json").write_text(
            json.dumps(layout, ensure_ascii = False, separators = (",", ":")), encoding = "utf-8"
        )
        picture = self.picture()
        picture.save(out / "map.png")
        self._chart(picture, spawn)
        return {
            "size_m": round(self.half * 2),
            "highest_m": round(float(self.height.max())),
            "land_percent": round(float((self.height > 0).mean()) * 100),
            "props": len(self.props),
            "plants": self.plants,
            "places": [
                {"name": p["name"], "kind": p["kind"], "at": [p["x"], p["z"]], "height": p["y"]}
                for p in self.places
            ],
            "roads_m": round(
                sum(
                    math.hypot(b[0] - a[0], b[1] - a[1])
                    for road in self.roads
                    for a, b in zip(road, road[1:])
                )
            ),
        }

    def _spawn(self) -> list[float]:
        wanted = self.spec.get("start")
        by_name = {p["name"]: p for p in self.places}
        if isinstance(wanted, list) and len(wanted) == 2:
            x, z = float(wanted[0]), float(wanted[1])
        elif isinstance(wanted, str):
            if wanted not in by_name:
                raise WorldError(f'start: there is no place called "{wanted}"')
            place = by_name[wanted]
            x, z = place["x"], place["z"] + place["radius"] * 0.5
        elif self.places:
            x, z = self.places[0]["x"], self.places[0]["z"] + self.places[0]["radius"] * 0.5
        else:
            dry = np.where((self.height > 3) & (self.slope < 0.2), np.hypot(self.x, self.z), 1e9)
            k = int(np.argmin(dry))
            x, z = float(self.x.flat[k]), float(self.z.flat[k])
        if abs(x) > self.half or abs(z) > self.half:
            raise WorldError("start is outside the world")
        # Not inside a house: step away until nothing solid is near.
        for turn in range(60):
            if all(math.hypot(p["p"][0] - x, p["p"][2] - z) > 4.5 for p in self.props):
                break
            x, z = x + math.cos(turn * 2.4) * 1.6, z + math.sin(turn * 2.4) * 1.6
        return [round(x, 2), round(self.ground(x, z) + 0.3, 2), round(z, 2)]

    def _chart(self, picture: Image.Image, spawn: list[float]) -> None:
        """The map with names, for whoever designs the world."""
        chart = picture.copy()
        draw = ImageDraw.Draw(chart)
        k = chart.width / (self.half * 2)

        def spot(x: float, z: float) -> tuple[float, float]:
            return (x + self.half) * k, (z + self.half) * k

        for road in self.roads:
            draw.line([spot(*p) for p in road], fill = (112, 78, 44), width = 3)
        for place in self.places:
            cx, cy = spot(place["x"], place["z"])
            r = max(place["radius"] * k, 5)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline = (190, 40, 30), width = 3)
            draw.text(
                (cx + r + 4, cy - 7),
                place["name"],
                fill = (20, 16, 12),
                stroke_width = 2,
                stroke_fill = (255, 250, 235),
                font_size = 17,
            )
        cx, cy = spot(spawn[0], spawn[2])
        draw.polygon([(cx, cy - 9), (cx - 7, cy + 6), (cx + 7, cy + 6)], fill = (30, 60, 200))
        chart.save(self.root / "world" / "chart.png")


# ---------------------------------------------------------------- what stands in a place

HOMES = ("house_a", "house_b", "house_c")


def _ring(
    world: World,
    place: dict,
    rng,
    assets,
    count: int,
    at: float,
    spread: float = 0.0,
    face: float = 180.0,
    skip = (),
    **more,
) -> None:
    for i in range(count):
        a = (i + rng.uniform(-0.12, 0.12)) / count * 2 * math.pi
        if any(abs((a - s + math.pi) % (2 * math.pi) - math.pi) < w for s, w in skip):
            continue
        r = place["radius"] * at + rng.uniform(-spread, spread)
        x, z = place["x"] + math.cos(a) * r, place["z"] + math.sin(a) * r
        # Models face +Z; 180 turns them to look at the middle.
        look = math.degrees(math.atan2(math.cos(a), math.sin(a)))
        world.put(str(rng.choice(assets)), x, z, look + face + rng.uniform(-6, 6), **more)


def _gates(world: World, place: dict) -> list[tuple[float, float]]:
    """The directions roads enter from, kept free of walls and houses."""
    found = []
    for road in world.roads:
        for end in (road, road[::-1]):
            if math.hypot(end[0][0] - place["x"], end[0][1] - place["z"]) < 20:
                for x, z in end:
                    if math.hypot(x - place["x"], z - place["z"]) > place["radius"] * 0.75:
                        found.append((math.atan2(z - place["z"], x - place["x"]), 0.22))
                        break
    return found


def village(world: World, place: dict, rng) -> None:
    r, skip = place["radius"], _gates(world, place)
    world.put("well", place["x"], place["z"], rng.uniform(0, 360))
    world.put("market_stall", place["x"] + 8, place["z"] + 3, 250)
    world.put("cart", place["x"] - 7, place["z"] + 6, 40)
    _ring(world, place, rng, HOMES, max(4, int(r / 6)), 0.52, 1.5, skip = skip)
    if r >= 40:
        _ring(world, place, rng, HOMES, int(r / 4.2), 0.84, 2.5, skip = skip)
    _ring(
        world,
        place,
        rng,
        ("dungeon/barrel_small", "dungeon/box_small", "hay", "woodpile"),
        int(r / 5),
        0.38,
        3,
        skip = skip,
    )
    _ring(world, place, rng, ("lamp_post",), max(4, int(r / 9)), 0.31, 0.5, skip = skip)
    _ring(world, place, rng, ("fence",), int(2 * math.pi * r / 4.2), 1.0, face = 180, skip = skip)


def camp(world: World, place: dict, rng) -> None:
    world.put("campfire", place["x"], place["z"])
    _ring(world, place, rng, ("tent",), max(3, int(place["radius"] / 5)), 0.55, 0.6)
    _ring(
        world,
        place,
        rng,
        ("log_seat", "dungeon/barrel_small", "dungeon/box_large", "woodpile"),
        max(4, int(place["radius"] / 3)),
        0.32,
        0.8,
    )


def ruins(world: World, place: dict, rng) -> None:
    r = place["radius"]
    _ring(world, place, rng, ("ruin_column", "ruin_column_broken"), max(6, int(r / 2.4)), 0.6)
    _ring(world, place, rng, ("ruin_wall", "ruin_arch"), max(4, int(r / 4)), 0.92, 0.8)
    _ring(world, place, rng, ("rock_a", "rock_b"), int(r / 3), 0.75, 4)
    world.put("altar", place["x"], place["z"], rng.uniform(0, 360))


def graveyard(world: World, place: dict, rng) -> None:
    r, skip = place["radius"], _gates(world, place)
    world.put("halloween/crypt", place["x"], place["z"] - r * 0.45, 0)
    graves = [f"halloween/{n}" for n in ("grave_A", "grave_B", "gravestone", "gravemarker_A")]
    for row in range(int(r / 5)):
        for col in range(-int(r / 6), int(r / 6) + 1):
            if rng.random() < 0.8:
                world.put(
                    str(rng.choice(graves)),
                    place["x"] + col * 4 + rng.uniform(-0.4, 0.4),
                    place["z"] + r * 0.05 + row * 4,
                    rng.uniform(-8, 8),
                )
    _ring(
        world,
        place,
        rng,
        ("halloween/fence", "halloween/fence_broken"),
        int(2 * math.pi * r / 4.2),
        1.0,
        skip = skip,
    )
    _ring(world, place, rng, ("halloween/tree_dead_large", "halloween/post_lantern"), 7, 0.85, 1)


def castle(world: World, place: dict, rng) -> None:
    r, skip = place["radius"], _gates(world, place) or [(math.pi / 2, 0.22)]
    world.put("keep", place["x"], place["z"] - r * 0.25, 0)
    towers = 8
    for i in range(towers):
        a = (i + 0.5) / towers * 2 * math.pi
        x, z = place["x"] + math.cos(a) * r * 0.95, place["z"] + math.sin(a) * r * 0.95
        world.put("castle_tower", x, z, -math.degrees(a))
        b = (i + 1.5) / towers * 2 * math.pi
        x2, z2 = place["x"] + math.cos(b) * r * 0.95, place["z"] + math.sin(b) * r * 0.95
        long = math.hypot(x2 - x, z2 - z)
        look = -math.degrees(math.atan2(z2 - z, x2 - x))
        pieces = max(1, round(long / 6))
        for k in range(pieces):
            f = (k + 0.5) / pieces
            wx, wz = x + (x2 - x) * f, z + (z2 - z) * f
            angle = math.atan2(wz - place["z"], wx - place["x"])
            if any(abs((angle - s + math.pi) % (2 * math.pi) - math.pi) < w for s, w in skip):
                continue
            world.put("castle_wall", wx, wz, look, long / pieces / 6)
    _ring(world, place, rng, HOMES, int(r / 9), 0.6, 1, skip = skip)
    _ring(world, place, rng, ("dungeon/banner_red", "lamp_post"), 6, 0.35)


def landmark(world: World, place: dict, rng) -> None:
    asset = str(place["spec"].get("asset") or "standing_stone")
    world.put(asset, place["x"], place["z"], float(place["spec"].get("turn", 0)))


def custom(world: World, place: dict, rng) -> None:
    """Only the ground: everything on it comes from props."""


# Interiors stand far above the land, each at its own height; the game treats anything there as indoors.
INSIDE = 1000.0
TILE = 4.0


def dungeon(world: World, place: dict, rng) -> None:
    """An entrance on the ground, and below it (kept far above, out of sight) rooms and corridors."""
    x, z = place["x"], place["z"]
    world.put("ruin_arch", x, z, 0)
    for side in (-1, 1):
        world.put("ruin_wall", x + side * 4.6, z - 0.4, side * 12)
        world.put("ruin_column", x + side * 2.6, z + 5, 0)
    world.put("rock_c", x, z - 3.4, 40, 2.2)
    rooms = max(2, min(int(place["spec"].get("rooms", 7)), 24))
    laid: list[tuple[int, int, int, int]] = [(-1, -1, 3, 3)]
    floor = {(i, j) for i in range(-1, 2) for j in range(-1, 2)}
    tries = 0
    while len(laid) < rooms and tries < 600:
        tries += 1
        a, b, w, d = laid[-1] if rng.random() < 0.7 else laid[int(rng.integers(len(laid)))]
        nw, nd = int(rng.integers(3, 7)), int(rng.integers(3, 7))
        gap = int(rng.integers(2, 5))
        way = int(rng.integers(4))
        na = [
            a + w + gap,
            a - nw - gap,
            a + int(rng.integers(-2, 3)),
            a + int(rng.integers(-2, 3)),
        ][way]
        nb = [
            b + int(rng.integers(-2, 3)),
            b + int(rng.integers(-2, 3)),
            b + d + gap,
            b - nd - gap,
        ][way]
        area = {(i, j) for i in range(na - 1, na + nw + 1) for j in range(nb - 1, nb + nd + 1)}
        if area & floor:
            continue
        i, j = a + w // 2, b + d // 2
        goal = (na + nw // 2, nb + nd // 2)
        while (i, j) != goal:
            # Straight out of the room first, then across.
            along = i != goal[0] and (way < 2 or j == goal[1])
            i, j = (
                (i + (goal[0] > i) - (goal[0] < i), j)
                if along
                else (i, j + (goal[1] > j) - (goal[1] < j))
            )
            floor.add((i, j))
        floor |= {(i, j) for i in range(na, na + nw) for j in range(nb, nb + nd)}
        laid.append((na, nb, nw, nd))
    y = INSIDE + 60 * len([p for p in world.places if p.get("inside")])

    def put(
        asset: str,
        i: float,
        j: float,
        turn: float = 0,
        up: float = 0,
        scale: float = 1,
        **more,
    ) -> None:
        prop = world.put(asset, x, z, turn, scale, **more)
        prop["p"] = [round(x + i * TILE, 2), round(y + up, 2), round(z + j * TILE, 2)]

    lit = 0
    for i, j in sorted(floor):
        tile = str(
            rng.choice(
                (
                    "floor_tile_large",
                    "floor_tile_large",
                    "floor_tile_large",
                    "floor_tile_large_rocks",
                )
            )
        )
        put(f"dungeon/{tile}", i, j, 90 * int(rng.integers(4)))
        put("dungeon/floor_tile_large", i, j, 0, 4.05, ghost = True, flip = True)
        for di, dj, turn in ((0, 1, 180), (0, -1, 0), (1, 0, 270), (-1, 0, 90)):
            if (i + di, j + dj) in floor:
                continue
            wall = str(rng.choice(("wall", "wall", "wall", "wall_cracked", "wall_arched")))
            put(f"dungeon/{wall}", i + di * 0.5, j + dj * 0.5, turn)
            lit += 1
            if lit % 5 == 0:
                put("dungeon/torch_mounted", i + di * 0.36, j + dj * 0.36, turn, 1.9, ghost = True)
    things = (
        "barrel_large",
        "barrel_small_stack",
        "crates_stacked",
        "box_large",
        "shelves",
        "keg",
        "trunk_large_A",
    )
    for number_, (a, b, w, d) in enumerate(laid[1:], 1):
        if w >= 5 and d >= 5:
            for i, j in (
                (a + 1, b + 1),
                (a + w - 2, b + 1),
                (a + 1, b + d - 2),
                (a + w - 2, b + d - 2),
            ):
                put("dungeon/pillar_decorated", i, j)
        elif number_ % 3 == 1:
            put("dungeon/table_long_decorated_A", a + w // 2, b + d // 2, 90 * int(rng.integers(2)))
        for i, j in ((a, b), (a + w - 1, b), (a, b + d - 1), (a + w - 1, b + d - 1)):
            if rng.random() < 0.6:
                put(f"dungeon/{rng.choice(things)}", i, j, 90 * int(rng.integers(4)))
    place["inside"] = {
        "y": y,
        "rooms": [
            [
                round(x + (a + (w - 1) / 2) * TILE, 2),
                round(z + (b + (d - 1) / 2) * TILE, 2),
                w * TILE - 2.4,
                d * TILE - 2.4,
            ]
            for a, b, w, d in laid
        ],
    }


LAYOUTS = {
    "village": (village, 38),
    "camp": (camp, 13),
    "ruins": (ruins, 20),
    "graveyard": (graveyard, 24),
    "castle": (castle, 48),
    "landmark": (landmark, 8),
    "dungeon": (dungeon, 12),
    "custom": (custom, 16),
}
PLACE_WEAR = {
    "village": 1.0,
    "castle": 1.0,
    "camp": 0.9,
    "ruins": 0.45,
    "landmark": 0.3,
    "dungeon": 0.6,
}

DEFAULT_SPECIES = [
    {
        "assets": ["tree_oak_a", "tree_oak_b", "tree_oak_c"],
        "per_hectare": 95,
        "where": "forest",
        "height": [2.5, 70],
        "solid": 0.45,
        "far": 700,
        "wind": 1,
    },
    {
        "assets": ["tree_pine_a", "tree_pine_b", "tree_pine_c"],
        "per_hectare": 170,
        "where": "forest",
        "height": [38, 150],
        "max_slope": 0.95,
        "solid": 0.4,
        "far": 700,
        "wind": 1,
    },
    {
        "assets": ["tree_oak_a", "tree_birch_a", "tree_birch_b"],
        "per_hectare": 7,
        "where": "meadow",
        "height": [2.5, 80],
        "solid": 0.4,
        "far": 700,
        "wind": 1,
    },
    {
        "assets": ["bush_a", "bush_b", "fern"],
        "per_hectare": 260,
        "where": "forest",
        "height": [2.2, 100],
        "far": 130,
        "wind": 0.6,
    },
    {
        "assets": ["bush_a", "flowers_a", "flowers_b", "flowers_c"],
        "per_hectare": 200,
        "where": "meadow",
        "height": [2.2, 90],
        "far": 110,
        "shadow": False,
        "wind": 0.6,
    },
    {
        "assets": ["rock_a", "rock_b", "rock_c"],
        "per_hectare": 26,
        "where": "rocky",
        "scale": [0.5, 2.4],
        "solid": 0.9,
        "far": 380,
    },
]


def build(root: Path, library: dict) -> dict:
    try:
        spec = json.loads((root / "world.json").read_text(encoding = "utf-8"))
    except ValueError as exc:
        raise WorldError(f"world.json is not valid JSON: {exc}") from None
    if not isinstance(spec, dict):
        raise WorldError("world.json must be an object")
    world = World(spec, library, root)
    world.shape()
    world.settle()
    world.connect()
    world.paint()
    world.furnish()
    world.grow()
    return world.save()


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    index = json.loads(Path(sys.argv[2]).read_text(encoding = "utf-8"))
    try:
        print(json.dumps({"ok": True, **build(folder, index)}, ensure_ascii = False))
    except WorldError as error:
        print(json.dumps({"ok": False, "error": f"world.json: {error}"}, ensure_ascii = False))
        sys.exit(1)
