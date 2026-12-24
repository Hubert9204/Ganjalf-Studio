# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: surfaces made here, for models that must look like the real thing.

    python materials.py <output folder> [size] [name ...]

Each is <name>/albedo.jpg, normal.jpg (OpenGL) and orm.jpg (occlusion, roughness, metal), and tiles.
tint.jpg is the albedo without its own colour, to be multiplied by any.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textures import cells, cloud  # noqa: E402


def colour(text: str) -> np.ndarray:
    return np.array([int(text[i : i + 2], 16) / 255 for i in (1, 3, 5)])


def mix(a, b, t: np.ndarray) -> np.ndarray:
    a, b = (colour(c) if isinstance(c, str) else c for c in (a, b))
    return a + (b - a) * np.clip(t, 0, 1)[..., None]


def soft(low: float, high: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:size, 0:size] / size
    return x, y


def pick(which: np.ndarray, seed: int) -> np.ndarray:
    """A number 0..1 for each piece, always the same."""
    return np.random.default_rng(seed).random(int(which.max()) + 1)[which]


def laid(
    size: int,
    across: int,
    down: int,
    gap: float,
    shift: float = 0.5,
    seed: int = 0,
    bend: float = 0.0,
):
    """Bricks, planks, tiles: (how deep inside a piece 0..1, which piece, its own u and v)."""
    x, y = grid(size)
    if bend:
        x = x + (cloud(size, seed + 50, 1.7) - 0.5) * bend
        y = y + (cloud(size, seed + 51, 1.7) - 0.5) * bend
    row = np.floor(y * down)
    u = x * across + (row % 2) * shift
    column = np.floor(u) % across
    u, v = u % 1, (y * down) % 1
    edge = np.minimum(np.minimum(u, 1 - u) / across, np.minimum(v, 1 - v) / down)
    return soft(gap * 0.35, gap, edge), ((row % down) * across + column).astype(int), u, v


def streaks(
    size: int,
    seed: int,
    long: int = 60,
) -> np.ndarray:
    """Fine lines along x: brushed metal, wood grain."""
    rng = np.random.default_rng(seed)
    lines = ndimage.gaussian_filter1d(rng.normal(size = (size, size)), long, axis = 1, mode = "wrap")
    lines = ndimage.gaussian_filter1d(lines, 0.7, axis = 0, mode = "wrap")
    return np.clip(lines / (4 * lines.std()) + 0.5, 0, 1)


def scratches(size: int, count: int, seed: int) -> np.ndarray:
    from PIL import ImageDraw

    rng = np.random.default_rng(seed)
    big = Image.new("L", (size, size))
    draw = ImageDraw.Draw(big)
    for _ in range(count):
        x, y = rng.random(2) * size
        angle, long = rng.normal(0, 0.9), rng.exponential(size * 0.06)
        for ox in (-size, 0, size):
            for oy in (-size, 0, size):
                a = (x + ox, y + oy)
                draw.line(
                    [a, (a[0] + np.cos(angle) * long, a[1] + np.sin(angle) * long)],
                    fill = int(rng.integers(90, 255)),
                )
    return np.asarray(big, float) / 255


def grain(size: int, seed: int, which: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Wood seen along the plank: rings cut at a slant, different in each plank."""
    x, _ = grid(size)
    own = pick(which, seed) * 40
    wave = (cloud(size, seed + 1, 1.9) - 0.5) * 1.6
    rings = np.sin((v * 5 + wave + own) * 7 + np.sin(x * 2 * np.pi + own) * 0.7)
    return np.clip(0.55 + rings * 0.22 + (streaks(size, seed + 2, 50) - 0.5) * 0.9, 0, 1)


# Each gives (albedo, height, strength of its relief, roughness, metal).


def brick(n: int):
    inside, which, _, _ = laid(n, 4, 12, 0.006, seed = 1, bend = 0.006)
    worn, fine = cloud(n, 2, 1.1), cloud(n, 3, 0.4, 40)
    face = mix("#7d3b2a", "#b06a4a", pick(which, 4) * 0.7 + worn * 0.4)
    face = mix(face, "#4a2a22", soft(0.72, 0.95, fine) * 0.6)
    mortar = mix("#8f877a", "#b5ad9e", fine)
    height = inside * (0.72 + pick(which, 5) * 0.12 + worn * 0.1) + fine * 0.13
    return mix(mortar, face, inside), height, 5.0, 0.86 + fine * 0.1, 0


def stone_blocks(n: int):
    inside, which, _, _ = laid(n, 3, 6, 0.008, seed = 7, bend = 0.018)
    big, fine = cloud(n, 8, 1.5), cloud(n, 9, 0.6, 24)
    face = mix("#77736a", "#a49e92", pick(which, 10) * 0.6 + big * 0.5)
    face = mix(face, "#5d6046", soft(0.62, 0.9, cloud(n, 11, 1.4)) * 0.45)
    height = inside * (0.6 + pick(which, 12) * 0.16 + big * 0.22) + fine * 0.2
    return (
        mix("#5b554b", mix(face, "#4b4842", soft(0.65, 1, fine) * 0.4), inside),
        height,
        7.0,
        0.88 + fine * 0.08,
        0,
    )


def cobblestone(n: int):
    first, border, which = cells(n, 70, 13, 0.03)
    inside, fine = soft(0.05, 0.3, border), cloud(n, 14, 0.7, 20)
    face = mix("#5f5e5c", "#a09b92", pick(which, 15) * 0.8 + fine * 0.3)
    height = inside * (0.65 + 0.35 * (1 - np.clip(first, 0, 1) ** 2)) + fine * 0.12
    return (
        mix(mix("#3f3a31", "#5d5647", fine), face, inside),
        height,
        8.0,
        0.78 + fine * 0.15 + (1 - inside) * 0.1,
        0,
    )


def concrete(n: int):
    big, mid, fine = cloud(n, 16, 1.7), cloud(n, 17, 1.0, 8), cloud(n, 18, 0.2, 90)
    holes = soft(0.965, 0.995, cloud(n, 19, 0.35, 30))
    x, y = grid(n)
    seams = 1 - soft(0.0015, 0.004, np.minimum(np.abs(x - 0.5), np.abs(y - 0.5)))
    face = mix("#84827c", "#aeaba3", big * 0.6 + mid * 0.4)
    face = mix(face, "#5c5a55", holes * 0.8 + seams * 0.7 + soft(0.7, 1, big) * 0.15)
    return (
        face,
        0.6 + mid * 0.12 + fine * 0.08 - holes * 0.4 - seams * 0.4,
        3.0,
        0.82 + mid * 0.12,
        0,
    )


def plaster(n: int):
    big, mid, fine = cloud(n, 20, 1.8), cloud(n, 21, 1.1, 10), cloud(n, 22, 0.3, 70)
    crack = 1 - soft(0.004, 0.02, cells(n, 9, 23, 0.12)[1])
    crack = crack * soft(0.55, 0.75, cloud(n, 24, 1.6))
    face = mix("#cfc4ae", "#e9e1d0", big * 0.7 + mid * 0.3)
    face = mix(face, "#8d7f69", crack * 0.7 + soft(0.72, 1, big) * 0.25)
    return face, 0.6 + mid * 0.3 + fine * 0.12 - crack * 0.5, 2.6, 0.9 + fine * 0.06, 0


def wood_planks(n: int):
    inside, which, u, v = laid(n, 1, 6, 0.004, 0.37, 25)
    lines = grain(n, 26, which, v)
    face = mix("#5b3c22", "#a87c4d", lines * 0.75 + pick(which, 28) * 0.35)
    nails = (
        np.hypot((np.minimum(u, 1 - u) - 0.03) * 6, np.minimum(np.abs(v - 0.25), np.abs(v - 0.75)))
        < 0.05
    )
    face = mix(face, "#26221f", nails * 0.8)
    return (
        mix("#1f150d", face, inside),
        inside * (0.7 + pick(which, 29) * 0.1) + lines * 0.16,
        4.5,
        0.66 + (1 - lines) * 0.2,
        nails * 0.6,
    )


def wood_fine(n: int):
    lines = grain(n, 30, np.zeros((n, n), int), grid(n)[1] * 2 % 1)
    return mix("#5a341c", "#9c6a3c", lines), lines * 0.4, 1.4, 0.38 + (1 - lines) * 0.14, 0


def roof_tiles(n: int):
    _, which, u, v = laid(n, 8, 8, 0.004, 0.5, 31)
    bow = np.sqrt(np.clip(1 - ((u - 0.5) * 2) ** 2, 0, 1))
    fine, worn = cloud(n, 32, 0.6, 20), cloud(n, 33, 1.4)
    height = bow * 0.45 + v * 0.5 + fine * 0.06
    dark = soft(0.0, 0.1, v) * soft(0.0, 0.16, np.minimum(u, 1 - u))
    face = mix("#7a3a26", "#b8623f", pick(which, 34) * 0.7 + worn * 0.35)
    face = mix(face, "#5a5c3c", soft(0.68, 0.95, worn) * 0.5)
    return mix("#33190f", face, 0.25 + dark * 0.75), height, 8.0, 0.8 + fine * 0.12, 0


def marble(n: int):
    bend = cloud(n, 35, 1.7, 2, 40) * 4 + cloud(n, 36, 1.4, 5, 90) * 0.8
    vein = np.abs(np.sin((grid(n)[0] + grid(n)[1]) * 2 * np.pi + bend * 2.2))
    thin = np.abs(np.sin((grid(n)[0] * 2 - grid(n)[1]) * 2 * np.pi + cloud(n, 78, 1.6, 2, 60) * 9))
    face = mix("#80858c", "#f0eeea", soft(0.0, 0.3, vein) * 0.85 + 0.15)
    face = mix("#a3a5a8", face, 0.4 + soft(0.0, 0.09, thin) * 0.6)
    return (
        mix(face, "#cfcac2", cloud(n, 37, 1.6) * 0.5),
        np.full((n, n), 0.5),
        0.2,
        np.full((n, n), 0.16),
        0,
    )


def ceramic_tiles(n: int):
    inside, which, _, _ = laid(n, 6, 6, 0.004, 0)
    face = mix("#cdd6d8", "#eef2f1", pick(which, 38) * 0.6 + cloud(n, 39, 1.6) * 0.4)
    return (
        mix("#7f7d76", face, inside),
        inside * 0.8 + cloud(n, 40, 1.8) * 0.04,
        3.0,
        0.14 + (1 - inside) * 0.7,
        0,
    )


def metal_brushed(n: int):
    lines = streaks(n, 41, 90)
    face = mix("#8b8f93", "#b9bdc1", lines * 0.6 + cloud(n, 42, 1.7) * 0.4)
    return face, lines * 0.3, 0.6, 0.3 + lines * 0.16 + scratches(n, 90, 43) * 0.1, 1


def metal_worn(n: int):
    """Painted steel, chipped at random: bare metal and a little rust under the paint."""
    noise, fine, worn = cloud(n, 44, 1.25), cloud(n, 45, 0.5, 30), scratches(n, 260, 46)
    bare = np.clip(soft(0.72, 0.76, noise * 0.85 + fine * 0.15) + worn * 0.9, 0, 1)
    rust = soft(0.66, 0.73, noise * 0.85 + fine * 0.15) * (1 - bare)
    face = mix(mix("#5d6b74", "#75838b", cloud(n, 47, 1.6)), "#6b3d22", rust * 0.85)
    return (
        mix(face, "#9a9c9e", bare),
        0.6 - bare * 0.3 - rust * 0.1 + fine * 0.03,
        1.8,
        0.48 + rust * 0.4 - bare * 0.12 + fine * 0.08,
        bare,
    )


def rust(n: int):
    big, mid, fine = cloud(n, 48, 1.4), cloud(n, 49, 0.9, 8), cloud(n, 50, 0.3, 60)
    face = mix("#3d2015", "#a3552a", mid * 0.7 + fine * 0.35)
    face = mix(face, "#7c7873", soft(0.62, 0.74, big) * 0.75)
    return (
        face,
        mid * 0.35 + fine * 0.3,
        3.4,
        0.85 - soft(0.62, 0.74, big) * 0.35,
        soft(0.62, 0.74, big) * 0.7,
    )


def leather(n: int):
    first, border, which = cells(n, 2600, 51, 0.012)
    fold = cloud(n, 52, 1.5)
    face = mix(
        "#3d2416", "#7d5230", fold * 0.6 + pick(which, 53) * 0.2 + soft(0, 0.3, border) * 0.25
    )
    return (
        face,
        soft(0, 0.35, border) * 0.5 + fold * 0.5,
        2.2,
        0.5 + (1 - soft(0, 0.3, border)) * 0.25,
        0,
    )


def fabric(n: int):
    x, y = grid(n)
    threads = 128
    a, b = np.sin(x * threads * np.pi * 2), np.sin(y * threads * np.pi * 2)
    over = (np.floor(x * threads * 2) + np.floor(y * threads * 2)) % 2
    weave = np.where(over > 0, np.abs(a), np.abs(b))
    shade = weave * 0.35 + cloud(n, 54, 1.4) * 0.3 + cloud(n, 55, 0.3, 60) * 0.35
    return mix("#5f5a52", "#a59d90", shade), weave * 0.6, 1.6, 0.94 + weave * 0.05, 0


def asphalt(n: int):
    first, border, which = cells(n, 5200, 56)
    stones, big = soft(0.05, 0.3, border), cloud(n, 57, 1.7)
    face = mix("#2b2b2d", mix("#434346", "#8a8784", pick(which, 58) ** 2), stones * 0.8)
    crack = (1 - soft(0.004, 0.014, cells(n, 7, 59, 0.16)[1])) * soft(0.5, 0.7, cloud(n, 60, 1.6))
    return (
        mix(mix(face, "#1f1f21", big * 0.35), "#121213", crack),
        stones * (0.4 + pick(which, 61) * 0.3) - crack * 0.6,
        3.6,
        0.84 + big * 0.1,
        0,
    )


def gravel(n: int):
    first, border, which = cells(n, 900, 62, 0.02)
    inside = soft(0.03, 0.25, border)
    face = mix("#6a6156", "#b3a897", pick(which, 63) * 0.9 + cloud(n, 64, 0.6, 20) * 0.2)
    return (
        mix("#3a332a", face, inside),
        inside * (0.4 + pick(which, 65) * 0.4) * (1 - np.clip(first, 0, 1) ** 2 * 0.6),
        9.0,
        0.86 + 0.08 * inside,
        0,
    )


def bark(n: int):
    x, y = grid(n)
    bend = (cloud(n, 66, 1.8, 2, 24) - 0.5) * 2.2 + (cloud(n, 67, 1.3, 8, 120) - 0.5) * 0.5
    ridge = np.abs(np.sin((x * 12 + bend) * np.pi))
    ridge = np.clip(ridge * 1.2 - soft(0.7, 0.95, cloud(n, 68, 0.8, 10)) * 0.6, 0, 1)
    fine = cloud(n, 69, 0.6, 24)
    return (
        mix("#2a1f17", mix("#5d4a39", "#8a7560", fine), ridge),
        ridge * 0.8 + fine * 0.25,
        9.0,
        0.92 + fine * 0.05,
        0,
    )


def thatch(n: int):
    lines = np.rot90(streaks(n, 70, 36))
    rows = grid(n)[1] * 4 % 1
    face = mix("#5d4a26", "#c6a55c", lines * 0.8 + cloud(n, 71, 1.4) * 0.3)
    return (
        mix("#3a2d16", face, 0.35 + soft(0, 0.25, rows) * 0.65),
        lines * 0.5 + rows * 0.5,
        7.0,
        0.93 + lines * 0.05,
        0,
    )


def rock_face(n: int):
    """Broken stone: slabs at every size, darker where it is deep."""
    first, border, which = cells(n, 26, 80, 0.16)
    small, edge, piece = cells(n, 260, 81, 0.05)
    big, mid, fine = cloud(n, 82, 1.6), cloud(n, 83, 1.1, 6), cloud(n, 84, 0.6, 30)
    height = pick(which, 85) * 0.35 + big * 0.35 + pick(piece, 86) * 0.1 + mid * 0.25 + fine * 0.12
    height = height * (0.75 + 0.25 * soft(0, 0.12, border)) * (0.92 + 0.08 * soft(0, 0.1, edge))
    face = mix("#5a564f", "#a8a195", height * 0.9 + fine * 0.15)
    return mix(face, "#7c7452", soft(0.6, 0.95, big) * 0.3), height, 7.0, 0.9 + fine * 0.07, 0


def paint(n: int):
    """A painted surface, used a little."""
    mid, fine = cloud(n, 87, 1.3, 4), cloud(n, 88, 0.3, 90)
    worn = scratches(n, 60, 89) * 0.5
    face = mix("#c2c4c6", "#dcdddf", mid * 0.7 + fine * 0.3)
    return (
        mix(face, "#8f9091", worn),
        0.5 + fine * 0.1 + mid * 0.05 - worn * 0.15,
        1.2,
        0.44 + mid * 0.14 + worn * 0.3,
        0,
    )


def hair(n: int):
    """Strands, running up and down."""
    lock = streaks(n, 90, 240) * 0.55 + streaks(n, 91, 90) * 0.45
    lock = (lock - lock.min()) / np.ptp(lock)
    wave = cloud(n, 92, 1.5, 2, 12)
    face = mix("#5a5a5a", "#d2d2d2", lock * 0.8 + wave * 0.2)
    return face, lock * 0.9, 3.2, 0.46 + (1 - lock) * 0.3, 0


def fur(n: int):
    """Short tufts, all more or less downwards."""
    lock = streaks(n, 93, 36) * 0.6 + streaks(n, 94, 16) * 0.4
    lock = (lock - lock.min()) / np.ptp(lock)
    tuft = cloud(n, 95, 1.0, 5, 40)
    face = mix("#6c6c6c", "#d4d4d4", lock * 0.55 + tuft * 0.45)
    return face, lock * 0.6 + tuft * 0.6, 4.2, 0.9 + lock * 0.06, 0


def chainmail(n: int):
    """Small rings, each row over the one below."""
    x, y = grid(n)
    height = np.zeros((n, n))
    for shift in (0.0, 0.5):
        u, v = (x * 40 + shift) % 1 - 0.5, (y * 40 + shift) % 1 - 0.5
        ring = np.clip(1 - np.abs(np.hypot(u, v * 1.15) - 0.42) / 0.15, 0, 1)
        height = np.maximum(height, np.sqrt(ring) * (0.8 + v * 0.4))
    face = mix("#17181a", "#a9adb2", height * 0.95 + cloud(n, 96, 0.6, 20) * 0.05)
    return face, height, 4.0, 0.62 - height * 0.26, soft(0.15, 0.4, height)


def scales(n: int):
    """Hide of a reptile or a dragon."""
    _, which, u, v = laid(n, 14, 28, 0.002, 0.5, 72)
    shape = np.clip(1 - np.hypot((u - 0.5) * 1.9, (v - 0.35) * 1.35), 0, 1)
    face = mix("#30382c", "#7b8a5f", shape * 0.9 + pick(which, 73) * 0.25)
    return face, shape * 0.9 + v * 0.3, 6.0, 0.46 + (1 - shape) * 0.3, 0


def skin(n: int):
    first, border, _ = cells(n, 6000, 74, 0.01)
    blotch, fine = cloud(n, 75, 1.5), cloud(n, 76, 0.4, 50)
    face = mix("#c58f74", "#e2b79c", blotch * 0.6 + fine * 0.3)
    return (
        mix(face, "#b0604e", soft(0.6, 1, cloud(n, 77, 1.7)) * 0.3),
        soft(0, 0.4, border) * 0.4 + fine * 0.2,
        0.9,
        0.5 + fine * 0.12,
        0,
    )


MATERIALS = {
    f.__name__: f
    for f in (
        brick, stone_blocks, cobblestone, concrete, plaster, wood_planks, wood_fine, roof_tiles, marble,
        ceramic_tiles, metal_brushed, metal_worn, rust, leather, fabric, asphalt, gravel, bark, thatch,
        scales, skin, rock_face, paint, hair, fur, chainmail,
    )
}  # fmt: skip


def write(name: str, out: Path, size: int) -> None:
    albedo, height, strength, rough, metal = MATERIALS[name](size)
    folder = out / name
    folder.mkdir(parents = True, exist_ok = True)
    height = np.asarray(height, float)
    around = ndimage.gaussian_filter(height, size / 90, mode = "wrap")
    hollow = np.clip(1 - np.clip(around - height, 0, 1) * 1.8 * min(strength / 5, 1), 0.25, 1)

    def slope(axis: int) -> np.ndarray:
        return (np.roll(height, -1, axis) - np.roll(height, 1, axis)) * strength * size / 1024

    normal = np.dstack([-slope(1), slope(0), np.ones_like(height)])
    normal /= np.linalg.norm(normal, axis = 2, keepdims = True)
    flat = np.ones((size, size))
    orm = np.dstack([hollow, np.clip(rough * flat, 0.04, 1), np.clip(metal * flat, 0, 1)])
    mean = albedo.reshape(-1, 3).mean(0)
    pictures = {
        "albedo": albedo, "tint": np.clip(albedo / mean * 0.8, 0, 1), "normal": normal * 0.5 + 0.5, "orm": orm,
    }  # fmt: skip
    for kind, picture in pictures.items():
        data = (np.clip(picture, 0, 1) * 255 + 0.5).astype(np.uint8)
        Image.fromarray(data).save(folder / f"{kind}.jpg", quality = 90, subsampling = 0)


if __name__ == "__main__":
    where, side = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    for one in sys.argv[3:] or MATERIALS:
        write(one, where, side)
        print(one, flush = True)
