# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: ground textures made here, so a world looks right without downloading any.

Each one tiles: <name>_albedo.png holds colour and, in alpha, height; <name>_normal.png holds the
normal (OpenGL) and, in alpha, roughness. That is the packing Terrain3D reads.

    python textures.py <output folder> [size] [photo folder]

With a photo folder, <name>_diff, _disp, _nor_gl and _rough images there (Poly Haven's names) are
packed instead of the made ones.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

NAMES = ("grass", "forest", "dirt", "rock", "sand", "snow")


def cloud(
    size: int,
    seed: int,
    roughness: float,
    low: float = 2,
    high: float = 1e9,
) -> np.ndarray:
    """Tiling noise 0..1: random waves, weaker the finer they are; only low..high waves per tile."""
    rng = np.random.default_rng(seed)
    f = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None]) * size
    weight = np.where((f >= low) & (f <= high), np.maximum(f, 1) ** -roughness, 0)
    waves = np.fft.irfft2(np.fft.rfft2(rng.normal(size = (size, size))) * weight, (size, size))
    a, b = np.quantile(waves, [0.01, 0.99])
    return np.clip((waves - a) / (b - a), 0, 1)


def cells(
    size: int,
    count: int,
    seed: int,
    bend: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tiling cells: distance to the nearest point, to the border, and which cell it is."""
    rng = np.random.default_rng(seed)
    points = rng.random((count, 2))
    y, x = np.mgrid[0:size, 0:size] / size
    if bend:
        x = x + (cloud(size, seed + 1, 1.6) - 0.5) * bend
        y = y + (cloud(size, seed + 2, 1.6) - 0.5) * bend
    near, which = cKDTree(points, boxsize = 1).query(np.stack([y % 1, x % 1], -1).reshape(-1, 2), k = 2)
    scale = np.sqrt(count)
    first = near[:, 0].reshape(size, size) * scale
    return first, near[:, 1].reshape(size, size) * scale - first, which[:, 0].reshape(size, size)


def ramp(t: np.ndarray, *colours: str) -> np.ndarray:
    stops = np.array([[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in colours], float)
    at = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.minimum(at.astype(int), len(stops) - 2)
    f = (at - i)[..., None]
    return stops[i] * (1 - f) + stops[i + 1] * f


def normal(height: np.ndarray, strength: float) -> np.ndarray:
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * strength
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * strength
    n = np.stack([-gx, gy, np.ones_like(gx)], -1)
    return n / np.linalg.norm(n, axis = -1, keepdims = True) * 0.5 + 0.5


def blades(size: int, seed: int, count: int, length: float) -> np.ndarray:
    """Short strokes in every direction, the later ones on top: grass or needles from above."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), np.float32)
    steps = max(4, int(length * size))
    at = rng.random((count, 2)) * size
    angle = rng.random(count) * 2 * np.pi
    level = np.sort(rng.random(count)) ** 0.7
    for k in range(steps):
        f = k / steps
        for off in (-0.6, 0.6):
            i = (at[:, 0] + np.sin(angle) * k + np.cos(angle) * off * (1 - f)).astype(int) % size
            j = (at[:, 1] + np.cos(angle) * k - np.sin(angle) * off * (1 - f)).astype(int) % size
            np.maximum.at(out, (i, j), (level * (0.55 + 0.45 * f)).astype(np.float32))
    return out


def make(name: str, size: int):
    soft = cloud(size, 11, 1.7)
    fine = cloud(size, 12, 0.7, 24)
    if name == "grass":
        b = blades(size, 3, size * 26, 0.03)
        h = np.clip(b * 0.75 + soft * 0.25, 0, 1)
        colour = ramp(h * 0.8 + soft * 0.2, "#3f5a26", "#5c7f33", "#7c9f43", "#9bb858")
        return colour, h, 5.0, 0.88 + fine * 0.08
    if name == "forest":
        near, edge, which = cells(size, 900, 5, 0.03)
        tone = np.random.default_rng(6).random(900)[which]
        leaf = np.clip(1 - near * 1.1, 0, 1) * np.clip(edge * 5, 0, 1)
        h = np.clip(leaf * 0.6 + soft * 0.3 + blades(size, 7, size * 4, 0.02) * 0.2, 0, 1)
        colour = ramp(
            tone * 0.55 + leaf * 0.25 + soft * 0.25,
            "#3b2f20",
            "#5a4629",
            "#6f5a30",
            "#66692f",
            "#8a6b38",
        )
        return colour * (0.62 + 0.38 * h[..., None]), h, 5.0, 0.92 + fine * 0.05
    if name == "dirt":
        near, edge, which = cells(size, 420, 8, 0.02)
        big = np.random.default_rng(9).random(420)[which] > 0.72
        pebble = np.clip(1 - near * 1.7, 0, 1) ** 0.6 * big
        h = np.clip(soft * 0.5 + fine * 0.18 + pebble * 0.42, 0, 1)
        colour = ramp(soft * 0.6 + fine * 0.4, "#6b5136", "#876846", "#a3825a")
        colour = (
            colour * (1 - pebble[..., None] * 0.75)
            + ramp(fine, "#8d8372", "#b0a58f") * pebble[..., None] * 0.75
        )
        return colour, h, 6.0, 0.93 - pebble * 0.15
    if name == "rock":
        near, edge, which = cells(size, 26, 10, 0.16)
        crack = np.clip(edge * 5, 0, 1) ** 0.5
        layer = np.random.default_rng(4).random(26)[which] * 0.25
        h = np.clip(cloud(size, 14, 1.25) * 0.55 + layer + crack * 0.2, 0, 1)
        colour = ramp(h * 0.7 + soft * 0.3, "#55524d", "#78746c", "#928d83", "#aca69a")
        return colour * (0.72 + 0.28 * crack[..., None]), h, 11.0, 0.82 + fine * 0.12
    if name == "sand":
        y, x = np.mgrid[0:size, 0:size] / size
        ripple = np.sin((y * 22 + (soft - 0.5) * 2.4) * 2 * np.pi) * 0.5 + 0.5
        h = np.clip(ripple * 0.4 + soft * 0.4 + fine * 0.2, 0, 1)
        return ramp(h, "#cdb27c", "#dec694", "#ecd9ae"), h, 3.0, 0.9 + fine * 0.08
    h = np.clip(cloud(size, 15, 2.1) * 0.85 + fine * 0.12, 0, 1)
    return ramp(h, "#d3e0ee", "#eaf1f8", "#fbfdff"), h, 3.5, 0.55 + fine * 0.25


def photo(folder: Path, name: str, size: int):
    """A photographed texture packed the same way, or None when its pictures are not there."""

    def read(kind: str, mode: str):
        found = sorted(folder.glob(f"{name}_{kind}*"))
        if not found:
            return None
        with Image.open(found[0]) as picture:
            if picture.mode.startswith("I"):
                raw = np.asarray(picture, np.float32)
                picture = Image.fromarray((raw / max(raw.max(), 1) * 255).astype(np.uint8))
            return np.asarray(picture.convert(mode).resize((size, size), Image.LANCZOS), float)

    colour, turn = read("diff", "RGB"), read("nor_gl", "RGB")
    if colour is None or turn is None:
        return None
    height, rough = read("disp", "L"), read("rough", "L")
    height = colour.mean(-1) if height is None else height
    height = (height - height.min()) / max(float(np.ptp(height)), 1) * 255
    rough = np.full((size, size), 225.0) if rough is None else rough
    return colour, height, turn, rough


def save(path: Path, rgb: np.ndarray, alpha: np.ndarray) -> None:
    data = np.concatenate([rgb, alpha[..., None]], -1)
    Image.fromarray(np.clip(data, 0, 255).astype(np.uint8), "RGBA").save(path)


def main(out: Path, size: int, photos: "Path | None") -> None:
    out.mkdir(parents = True, exist_ok = True)
    for name in NAMES:
        found = photo(photos, name, size) if photos else None
        if found is not None:
            colour, height, turn, rough = found
        else:
            colour, h, strength, r = make(name, size)
            turn = normal(ndimage.gaussian_filter(h, 0.8, mode = "wrap"), strength) * 255
            height, rough = h * 255, r * 255
        save(out / f"{name}_albedo.png", colour, height)
        save(out / f"{name}_normal.png", turn, rough)


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        int(sys.argv[2]) if len(sys.argv) > 2 else 1024,
        Path(sys.argv[3]) if len(sys.argv) > 3 else None,
    )
