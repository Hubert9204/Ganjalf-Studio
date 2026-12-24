# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: the modelling kit a Blender script gets as ``kit``.

Everything here makes ordinary Blender objects, so a script can mix the kit with plain bpy. Metres, Z
is up, the front of a model faces -Y (the game sees it as +Z). Colours are "#rrggbb"; each object has
vertex colours, so one material serves a whole model and the game draws it in one call.
"""

from __future__ import annotations

import colorsys
import json
import math
import os
import random
import struct
from pathlib import Path
from typing import Iterable, Optional, Sequence

import bpy  # first: bmesh and mathutils exist only after it
import bmesh
import numpy as np
from mathutils import Matrix, Vector, noise

TAU = 2 * math.pi

# Surfaces with relief, as folders of pictures (materials.py, scifi.py). How many metres one covers.
SURFACES = [Path(p) for p in os.environ.get("GANJALF_SURFACES", "").split(os.pathsep) if p]
TILES = {
    "brick": 1.0, "stone_blocks": 2.4, "cobblestone": 1.6, "concrete": 3.0, "plaster": 3.0, "wood_planks": 1.2,
    "wood_fine": 1.0, "roof_tiles": 2.0, "marble": 2.0, "ceramic_tiles": 1.2, "metal_brushed": 1.0,
    "metal_worn": 2.0, "rust": 2.0, "leather": 0.5, "fabric": 0.4, "asphalt": 2.5, "gravel": 1.5, "bark": 1.2,
    "thatch": 2.0, "scales": 1.0, "skin": 0.3, "rock_face": 2.6, "paint": 1.5, "hair": 0.22, "fur": 0.5,
    "chainmail": 0.4,
}  # fmt: skip
_real = False


def realistic(yes: bool = True) -> None:
    """From here on every part gets a surface with relief that suits it, tinted with its own colour:
    wood for browns, stone for greys, plaster for pale walls. ``mat`` still decides where it is given."""
    global _real
    _real = yes


def surfaces() -> list[str]:
    """The names photo() knows."""
    return sorted({p.name for top in SURFACES if top.is_dir() for p in top.iterdir() if p.is_dir()})


def photo(
    name: str,
    size: "float | None" = None,
    colour: "str | None" = None,
):
    """A surface to pass as ``mat``: relief, shine, wear and colour of the real thing. ``size``: the metres
    its picture covers. ``colour``: only its relief and grain are kept, painted in that colour. ``name`` is
    one of surfaces(), or the game's folder of a downloaded texture ("assets/textures/rusty_metal")."""
    where = next((top / name for top in SURFACES if (top / name).is_dir()), None)
    if where is None and "/" not in name:
        raise ValueError(
            f"there is no surface {name}; there are {', '.join(surfaces()) or 'none here'}"
        )
    painted = colour is not None and (where is None or (where / "tint.jpg").is_file())
    kind = "tint" if painted else "albedo"
    size = size or TILES.get(name, 2.0)
    label = f"@{name}|{kind}" + (f"|{colour}" if colour not in (None, "") else "")
    made = material(label, rough = 0.8)
    made["surface"], made["kind"], made["tile"] = name, kind, float(size)
    made["paint"] = colour if colour is not None else "#ffffff"  # "": the part's own colour
    return made


def dressed(name: str):
    """That surface in the part's own colour once realistic() was called, else nothing."""
    return photo(name, colour = "") if _real and name in surfaces() else None


def _suiting(colour):
    """What a part of this colour is most likely made of."""
    if not _real or callable(colour):
        return None
    h, s, v = colorsys.rgb_to_hsv(*(c ** (1 / 2.2) for c in rgb(colour)))
    if s < 0.2:
        return dressed("plaster" if v > 0.84 else "concrete")
    if 0.02 < h < 0.13 and v < 0.78:
        return dressed("wood_fine")
    return dressed("plaster" if s < 0.35 and v > 0.7 else "paint")


def _wrap(mesh, metres: float, smooth: bool) -> None:
    """Texture coordinates in real size, whatever the shape: along each face, or along the axis a round
    one looks to most."""
    layer = mesh.uv_layers.new(name = "UVMap")
    for poly in mesh.polygons:
        n = poly.normal
        if smooth or abs(n.z) > 0.95:
            axis = max(range(3), key = lambda i: abs(n[i]))
            along, up = ((Vector((0, 1, 0)), Vector((0, 0, 1))), (Vector((1, 0, 0)), Vector((0, 0, 1))),
                         (Vector((1, 0, 0)), Vector((0, 1, 0))))[axis]  # fmt: skip
        else:
            along = Vector((0, 0, 1)).cross(n).normalized()
            up = n.cross(along)
        for loop in poly.loop_indices:
            co = mesh.vertices[mesh.loops[loop].vertex_index].co
            layer.data[loop].uv = (co.dot(along) / metres, co.dot(up) / metres)


def clear() -> None:
    bpy.ops.wm.read_factory_settings(use_empty = True)


def rgb(colour: "str | Sequence[float]") -> tuple[float, float, float]:
    """#rrggbb as linear light."""
    if not isinstance(colour, str):
        return tuple(colour)[:3]
    text = colour.lstrip("#")
    part = [int(text[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in part)


def mix(a, b, t: float) -> tuple[float, float, float]:
    a, b = rgb(a), rgb(b)
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def material(
    name: str = "matte",
    *,
    rough: float = 0.85,
    metal: float = 0.0,
    glow: "str | None" = None,
    glow_strength: float = 3.0,
    image = None,
    double: bool = False,
):
    """A material that takes its colour from the vertex colours, times ``image`` when given."""
    found = bpy.data.materials.get(name)
    if found:
        return found
    made = bpy.data.materials.new(name)
    made.use_nodes = True
    made.use_backface_culling = not double
    nodes, links = made.node_tree.nodes, made.node_tree.links
    shader = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Roughness"].default_value = rough
    shader.inputs["Metallic"].default_value = metal
    colour = nodes.new("ShaderNodeVertexColor")
    colour.layer_name = "Col"
    source = colour.outputs["Color"]
    if image is not None:
        picture = nodes.new("ShaderNodeTexImage")
        picture.image = image
        times = nodes.new("ShaderNodeMix")
        times.data_type, times.blend_type = "RGBA", "MULTIPLY"
        times.inputs["Factor"].default_value = 1
        links.new(picture.outputs["Color"], times.inputs[6])
        links.new(source, times.inputs[7])
        source = times.outputs[2]
        if image.get("cutout"):
            cut = nodes.new("ShaderNodeMath")
            cut.operation = "GREATER_THAN"
            cut.inputs[1].default_value = 0.45
            links.new(picture.outputs["Alpha"], cut.inputs[0])
            links.new(cut.outputs["Value"], shader.inputs["Alpha"])
    links.new(source, shader.inputs["Base Color"])
    if glow:
        shader.inputs["Emission Color"].default_value = (*rgb(glow), 1)
        shader.inputs["Emission Strength"].default_value = glow_strength
    return made


def _finish(
    bm,
    name: str,
    colour,
    mat,
    smooth: bool = False,
    shade: bool = True,
):
    """bmesh to object, with vertex colours: ``colour`` is one colour or a function of (co, normal)."""
    mat = mat or _suiting(colour)
    if mat is not None and mat.get("paint"):
        colour = mat["paint"]
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    layer = mesh.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    low = min((v.co.z for v in mesh.vertices), default = 0)
    high = max((v.co.z for v in mesh.vertices), default = 1)
    flat = None if callable(colour) else rgb(colour)
    for poly in mesh.polygons:
        poly.use_smooth = smooth
        for loop in poly.loop_indices:
            co = mesh.vertices[mesh.loops[loop].vertex_index].co
            c = flat or rgb(colour(co, poly.normal))
            # A little darker towards the base: the shadow models rest in.
            k = 0.82 + 0.18 * (co.z - low) / max(high - low, 1e-5) if shade else 1
            layer.data[loop].color = (c[0] * k, c[1] * k, c[2] * k, 1)
    made = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(made)
    mesh.materials.append(mat or material())
    if mat is not None and mat.get("tile"):
        _wrap(mesh, mat["tile"], smooth)
    return made


# ---------------------------------------------------------------- simple solids


def box(
    size,
    at = (0, 0, 0),
    colour = "#9a7b5a",
    *,
    bevel: float = 0.04,
    turn = 0.0,
    mat = None,
    name = "box",
):
    """A box standing on ``at`` (its base centre), edges rounded by ``bevel``; turn in degrees."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size = 1)
    bmesh.ops.scale(bm, vec = Vector(size), verts = bm.verts)
    if bevel > 0:
        bmesh.ops.bevel(
            bm,
            geom = bm.edges[:],
            offset = min(bevel, min(size) * 0.45),
            segments = 1,
            affect = "EDGES",
            profile = 0.5,
        )
    bmesh.ops.translate(bm, vec = (0, 0, size[2] / 2), verts = bm.verts)
    bmesh.ops.rotate(bm, matrix = Matrix.Rotation(math.radians(turn), 3, "Z"), verts = bm.verts)
    bmesh.ops.translate(bm, vec = at, verts = bm.verts)
    return _finish(bm, name, colour, mat)


def cylinder(
    radius: float,
    height: float,
    at = (0, 0, 0),
    colour = "#9a7b5a",
    *,
    top: Optional[float] = None,
    sides: int = 10,
    bevel: float = 0.03,
    mat = None,
    smooth: bool = False,
    name = "cylinder",
):
    """A cylinder standing on ``at``; ``top`` is another radius for the upper end (0: a cone)."""
    bm = bmesh.new()
    top = radius if top is None else top
    bmesh.ops.create_cone(
        bm,
        cap_ends = True,
        segments = sides,
        radius1 = radius,
        radius2 = max(top, 0.0),
        depth = height,
    )
    if bevel > 0:
        rim = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-5]
        bmesh.ops.bevel(
            bm,
            geom = [e for e in rim if e.calc_length() > bevel],
            offset = min(bevel, height * 0.3),
            segments = 1,
            affect = "EDGES",
        )
    bmesh.ops.translate(bm, vec = (at[0], at[1], at[2] + height / 2), verts = bm.verts)
    return _finish(bm, name, colour, mat, smooth)


def ball(
    size,
    at = (0, 0, 0),
    colour = "#9a7b5a",
    *,
    detail: int = 2,
    rough: float = 0.0,
    seed: int = 0,
    mat = None,
    smooth: bool = True,
    name = "ball",
):
    """An ellipsoid centred on ``at``; ``rough`` 0..1 makes it lumpy."""
    bm = bmesh.new()
    size = (size,) * 3 if isinstance(size, (int, float)) else size
    bmesh.ops.create_icosphere(bm, subdivisions = detail, radius = 0.5)
    for v in bm.verts:
        if rough:
            v.co *= 1 + noise.noise(v.co * 2.6 + Vector((seed * 7.1, seed * 3.3, 0))) * rough
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2])) + Vector(at)
    return _finish(bm, name, colour, mat, smooth)


def beam(
    a,
    b,
    width: float,
    colour = "#7a5a3c",
    *,
    sides: int = 4,
    taper: float = 1.0,
    mat = None,
    name = "beam",
):
    """A bar from point ``a`` to point ``b``: posts, rails, branches."""
    a, b = Vector(a), Vector(b)
    along = b - a
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends = True,
        segments = sides,
        radius1 = width * 0.7,
        radius2 = width * 0.7 * taper,
        depth = along.length,
    )
    turn = Vector((0, 0, 1)).rotation_difference(along).to_matrix()
    if sides == 4:
        bmesh.ops.rotate(bm, matrix = Matrix.Rotation(math.pi / 4, 3, "Z"), verts = bm.verts)
    bmesh.ops.rotate(bm, matrix = turn, verts = bm.verts)
    bmesh.ops.translate(bm, vec = (a + b) / 2, verts = bm.verts)
    return _finish(bm, name, colour, mat)


def solid(
    points,
    faces,
    colour = "#9a7b5a",
    *,
    mat = None,
    smooth: bool = False,
    name = "solid",
):
    """Any mesh from its points and faces."""
    bm = bmesh.new()
    verts = [bm.verts.new(p) for p in points]
    for face in faces:
        bm.faces.new([verts[i] for i in face])
    bmesh.ops.recalc_face_normals(bm, faces = bm.faces)
    return _finish(bm, name, colour, mat, smooth)


def lathe(
    profile,
    at = (0, 0, 0),
    colour = "#9a7b5a",
    *,
    sides: int = 16,
    mat = None,
    smooth: bool = True,
    name = "lathe",
):
    """A shape turned round the upright axis: vases, cups, columns, drops. ``profile`` is
    [(radius, height), ...] from the bottom up; radius 0 closes an end in a point."""
    points, rings = [], []
    for radius, height in profile:
        count = 1 if radius <= 1e-4 else sides
        rings.append(range(len(points), len(points) + count))
        for i in range(count):
            a = i / count * TAU
            points.append((radius * math.cos(a), radius * math.sin(a), height))
    faces = []
    for low, high in zip(rings, rings[1:]):
        for i in range(sides):
            corners = [
                low[i % len(low)],
                low[(i + 1) % len(low)],
                high[(i + 1) % len(high)],
                high[i % len(high)],
            ]
            corners = list(dict.fromkeys(corners))
            if len(corners) > 2:
                faces.append(corners)
    faces += [list(ring) for ring in (rings[0], rings[-1]) if len(ring) > 2]
    made = solid(points, faces, colour, mat = mat, smooth = smooth, name = name)
    return move(made, at)


def gable(
    width: float,
    depth: float,
    height: float,
    at = (0, 0, 0),
    colour = "#a5482f",
    *,
    over: float = 0.35,
    thick: float = 0.22,
    mat = None,
):
    """A pitched roof with overhanging tiles; the ridge runs along Y."""
    w, d = width / 2 + over, depth / 2 + over
    drop = height * over / (width / 2)
    x, y, z = at
    rows = 5
    parts = []
    for side in (-1, 1):
        for i in range(rows):
            f0, f1 = i / rows, (i + 1.12) / rows
            p0 = Vector((side * w * (1 - f0), 0, -drop + (height + drop) * f0))
            p1 = Vector((side * w * max(1 - f1, 0), 0, -drop + (height + drop) * min(f1, 1)))
            lift = Vector((side * height, 0, width / 2)).normalized() * thick
            tip = lift * 0.55
            points = []
            for yy in (-d, d):
                for p in (p0, p1, p1 + tip, p0 + lift):
                    points.append((x + p.x, y + yy, z + p.z))
            faces = [
                (0, 1, 2, 3),
                (7, 6, 5, 4),
                (0, 4, 5, 1),
                (1, 5, 6, 2),
                (2, 6, 7, 3),
                (3, 7, 4, 0),
            ]
            parts.append(
                solid(
                    points,
                    faces,
                    mix(colour, "#000000", 0.05 * (i % 2)),
                    mat = mat or dressed("roof_tiles"),
                )
            )
    parts.append(
        beam(
            (x, y - d, z + height + thick * 0.4),
            (x, y + d, z + height + thick * 0.4),
            thick,
            mix(colour, "#000000", 0.2),
        )
    )
    return join(parts, "roof")


def join(parts: Iterable, name: str = "model"):
    """One object out of several; the first one's name is replaced by ``name``."""
    flat = []
    for part in parts:  # a tree comes with its light version: joined to other parts, only the tree
        flat += part if isinstance(part, (list, tuple)) else [part]
    for part in [p for p in flat if p is not None and p.name.startswith("far")]:
        flat.remove(part)
        bpy.data.objects.remove(part)
    parts = [p for p in flat if p is not None]
    for other in bpy.context.selected_objects:
        other.select_set(False)
    for part in parts:
        part.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    if len(parts) > 1:
        bpy.ops.object.join()
    parts[0].name = name
    parts[0].data.name = name
    parts[0].select_set(False)
    return parts[0]


def move(
    thing,
    by = (0, 0, 0),
    turn: float = 0.0,
    scale: float = 1.0,
):
    """Moves, turns (degrees around Z) and scales the mesh itself."""
    matrix = (
        Matrix.Translation(by)
        @ Matrix.Rotation(math.radians(turn), 4, "Z")
        @ Matrix.Scale(scale, 4)
    )
    thing.data.transform(matrix)
    return thing


# ---------------------------------------------------------------- plants


def leaf_image(kind: str = "round", size: int = 256):
    """A cluster of leaves on transparency, white and grey: the vertex colour gives the green."""
    name = f"leaves_{kind}"
    if name in bpy.data.images:
        return bpy.data.images[name]
    rng = random.Random(len(kind) * 97)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size - 0.5
    tone, alpha = np.full((size, size), 0.62, np.float32), np.zeros((size, size), np.float32)
    if kind == "pine":
        leaves = []
        for i in range(17):
            f = i / 16
            for side in (-1, 1):
                leaves.append(
                    (0.0, 0.46 - f * 0.9, side * (0.62 + 0.4 * f), 0.40 * (1 - f * 0.78), 0.026)
                )
    else:
        leaves = []
        many, small = (120, 0.5) if kind == "fine" else (34, 1.0)
        for i in range(many):
            a, r = rng.uniform(0, TAU), (0.42 - 0.09 * small) * math.sqrt(rng.random())
            leaves.append(
                (
                    math.cos(a) * r,
                    math.sin(a) * r,
                    a + rng.uniform(-0.9, 0.9),
                    rng.uniform(0.13, 0.19) * small,
                    rng.uniform(0.045, 0.07) * small,
                )
            )
        leaves.sort(key = lambda leaf: -math.hypot(leaf[0], leaf[1]))
    for px, py, angle, long, wide in leaves:
        dx, dy = x - px, y - py
        if kind == "pine":
            u = dx * math.sin(angle) - dy * -math.cos(angle)
            v = dx * math.cos(angle) + dy * -math.sin(angle)
        else:
            u, v = (
                dx * math.cos(angle) + dy * math.sin(angle),
                -dx * math.sin(angle) + dy * math.cos(angle),
            )
        f = np.clip(u / long, 0, 1)
        half = wide * np.sin(np.pi * np.clip(f, 0.02, 1) ** 0.8)
        inside = (u > 0) & (u < long) & (np.abs(v) < half)
        shade = rng.uniform(0.72, 1.0) * (0.86 + 0.14 * f) * np.where(np.abs(v) < 0.004, 0.86, 1)
        tone = np.where(inside, shade, tone)
        alpha = np.where(inside, 1, alpha)
    if kind == "pine":
        stem = (np.abs(x) < 0.008) & (np.abs(y) < 0.47)
        tone, alpha = np.where(stem, 0.5, tone), np.where(stem, 1, alpha)
    pixels = np.stack([tone, tone, tone, alpha], -1)
    image = bpy.data.images.new(name, size, size, alpha = True)
    image.pixels.foreach_set(pixels.astype(np.float32).ravel())
    image["cutout"] = 1
    image.update()
    image.pack()
    return image


def _cards(cards, name: str, image, colour, middle: Vector):
    """Leaf cards: quads whose normals point away from the crown's middle, so light wraps softly."""
    mesh = bpy.data.meshes.new(name)
    verts, faces, uvs, normals, colours = [], [], [], [], []
    for at, right, up, tint in cards:
        base = len(verts)
        for sx, sy, u, v in ((-1, -1, 0, 0), (1, -1, 1, 0), (1, 1, 1, 1), (-1, 1, 0, 1)):
            p = at + right * sx + up * sy
            verts.append(p)
            uvs.append((u, v))
            normals.append((p - middle).normalized())
            c = rgb(colour(p, tint))
            colours.append((*c, 1))
        faces.append((base, base + 1, base + 2, base + 3))
    mesh.from_pydata(verts, [], faces)
    layer = mesh.uv_layers.new(name = "UVMap")
    paint = mesh.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    for i, (uv, c) in enumerate(zip(uvs, colours)):
        layer.data[i].uv = uv
        paint.data[i].color = c
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.normals_split_custom_set(normals)
    made = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(made)
    mesh.materials.append(material(image.name, image = image, rough = 0.9, double = True))
    return made


def _trunk(
    points,
    radius: float,
    colour,
    sides: int = 7,
    tip: float = 0.35,
):
    """A bent tapered tube through the points, flared at the ground."""
    bm = bmesh.new()
    rings = []
    for i, p in enumerate(points):
        f = i / (len(points) - 1)
        r = radius * (1 + (tip - 1) * f) * (1.45 if i == 0 else 1)
        rings.append(
            [
                bm.verts.new(
                    Vector(p)
                    + Vector((math.cos(k / sides * TAU) * r, math.sin(k / sides * TAU) * r, 0))
                )
                for k in range(sides)
            ]
        )
    for a, b in zip(rings, rings[1:]):
        for k in range(sides):
            bm.faces.new((a[k], a[(k + 1) % sides], b[(k + 1) % sides], b[k]))
    bm.faces.new(rings[-1])
    return _finish(
        bm, "trunk", colour, dressed("bark") or material("bark", rough = 0.95), smooth = True
    )


def tree(
    seed: int = 1,
    height: float = 8.0,
    *,
    kind: str = "oak",
    leaves: str = "#6f9e3a",
    shade: str = "#33602c",
    bark: str = "#6b4a33",
    lush: float = 1.0,
):
    """A tree: kind "oak" (round crown), "birch" (slim), "pine" (layers), "bush" (no trunk).
    Returns [the tree, a light version of it for far away]."""
    rng = random.Random(seed)
    parts, cards, blobs = [], [], []
    if _real:  # the greens of a wood, not of a toy box; more leaves, and smaller
        leaves, shade = mix(leaves, "#5a6238", 0.5), mix(shade, "#1f2a16", 0.55)
        bark, lush = mix(bark, "#6a6054", 0.5), lush * 1.35
    if kind == "pine":
        trunk = [(0, 0, -0.3), (0, 0, height * 0.5), (0, 0, height * 0.88)]
        parts.append(_trunk(trunk, height * 0.028, bark, 6, 0.12))
        layers = max(9, int(height * 1.5))
        for i in range(layers):
            f = i / (layers - 1)
            z = height * (0.14 + 0.84 * f)
            reach = height * 0.21 * (1 - f) ** 0.75 + 0.35
            count = max(5, int((10 - 5 * f) * lush))
            for k in range(count):
                a = k / count * TAU + i * 0.9 + rng.uniform(-0.2, 0.2)
                out = Vector((math.cos(a), math.sin(a), -0.34 + 0.28 * f)).normalized()
                side = Vector((-math.sin(a), math.cos(a), 0))
                at = Vector((0, 0, z)) + out * reach * 0.52
                roll = rng.uniform(-0.3, 0.3)
                cards.append(
                    (at, (side + Vector((0, 0, roll))) * reach * 0.8, out * -reach * 0.66, f)
                )
        middle = Vector((0, 0, height * 0.35))
        far = [
            cylinder(
                height * 0.2,
                height * 0.5,
                (0, 0, height * 0.12),
                mix(shade, leaves, 0.25),
                top = height * 0.03,
                sides = 7,
                bevel = 0,
            ),
            cylinder(
                height * 0.14,
                height * 0.45,
                (0, 0, height * 0.52),
                mix(shade, leaves, 0.5),
                top = 0,
                sides = 7,
                bevel = 0,
            ),
        ]
        image = leaf_image("pine", 512 if _real else 256)
    else:
        slim = 0.62 if kind == "birch" else 1.0
        if kind == "bush":
            crown, low, wide = height * 0.95, height * 0.42, height * 0.62
            blobs = [
                (
                    Vector((rng.uniform(-0.3, 0.3) * height, rng.uniform(-0.3, 0.3) * height, low)),
                    wide * rng.uniform(0.75, 1),
                )
                for _ in range(3)
            ]
        else:
            lean = Vector((rng.uniform(-0.07, 0.07), rng.uniform(-0.07, 0.07), 0)) * height
            fork = Vector((lean.x, lean.y, height * (0.5 if kind == "birch" else 0.4)))
            top = Vector((lean.x * 1.3, lean.y * 1.3, height * 0.72))
            parts.append(
                _trunk(
                    [(0, 0, -0.35), lean * 0.3 + Vector((0, 0, height * 0.18)), fork, top],
                    height * 0.045 * slim,
                    bark,
                )
            )
            count = 4 if kind == "birch" else 6
            for k in range(count):
                a = k / count * TAU + rng.uniform(-0.4, 0.4)
                r = height * rng.uniform(0.15, 0.24) * slim
                z = height * rng.uniform(0.5, 0.74)
                spot = Vector((lean.x + math.cos(a) * r, lean.y + math.sin(a) * r, z))
                blobs.append((spot, height * rng.uniform(0.17, 0.235) * (slim * 0.5 + 0.5)))
                parts.append(
                    beam(
                        fork * 0.92,
                        spot,
                        height * 0.02 * slim,
                        bark,
                        sides = 5,
                        taper = 0.4,
                        mat = dressed("bark") or material("bark", rough = 0.95),
                    )
                )
            blobs.append((top + Vector((0, 0, height * 0.07)), height * 0.21 * (slim * 0.4 + 0.6)))
        image = leaf_image("fine", 512) if _real else leaf_image("round")
        for spot, r in blobs:
            for _ in range(int((34 if kind != "bush" else 22) * lush)):
                d = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0.18, 0.9))).normalized()
                at = spot + d * r * rng.uniform(0.62, 0.98)
                right = d.cross(
                    Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))
                ).normalized()
                up = d.cross(right).normalized()
                bend = d * rng.uniform(-0.5, 0.5)
                size = r * rng.uniform(0.42, 0.6)
                cards.append(
                    (
                        at,
                        (right + bend * 0.6).normalized() * size,
                        (up - bend * 0.6).normalized() * size,
                        0,
                    )
                )
        middle = sum((b[0] for b in blobs), Vector()) / len(blobs)
        middle.z -= height * 0.06
        far = []
        for i, (spot, r) in enumerate(blobs):
            parts.append(
                ball(
                    (r * 1.45, r * 1.45, r * 1.3),
                    spot,
                    mix(shade, "#000000", 0.25),
                    detail = 1,
                    name = "core",
                )
            )
            far.append(
                ball(
                    (r * 2.15, r * 2.15, r * 1.9),
                    spot,
                    lambda p, n: mix(shade, leaves, max(0.0, min(1.0, 0.45 + n.z * 0.5))),
                    detail = 1,
                    rough = 0.25,
                    seed = seed + i,
                    smooth = False,
                )
            )
        if kind != "bush":
            far.append(
                cylinder(height * 0.045 * slim, height * 0.5, (0, 0, -0.2), bark, sides = 5, bevel = 0)
            )
    low = min(c[0].z for c in cards)
    high = max(c[0].z for c in cards)

    def tint(p: Vector, layer: float) -> tuple[float, float, float]:
        f = (p.z - low) / max(high - low, 0.1)
        wobble = noise.noise(p * 0.9 + Vector((seed, 0, 0))) * 0.35
        return mix(shade, leaves, max(0.0, min(1.0, f * 0.95 + wobble + 0.08)))

    if _real:  # from far, the same leaves: fewer and larger
        few = [(at, right * 1.75, up * 1.75, layer) for at, right, up, layer in cards[::5]]
        for plain in far:
            bpy.data.objects.remove(plain)
        far = [_cards(few, "far_leaves", image, tint, middle)]
        far += [
            ball(
                (r * 1.5, r * 1.5, r * 1.35),
                spot,
                mix(shade, "#000000", 0.25),
                detail = 1,
                mat = material(),
            )
            for spot, r in blobs
        ]
        if kind != "bush":
            far.append(
                cylinder(
                    height * 0.04,
                    height * 0.5,
                    (0, 0, -0.2),
                    bark,
                    sides = 5,
                    bevel = 0,
                    mat = material(),
                )
            )
    parts.append(_cards(cards, "leaves", image, tint, middle))
    return [join(parts, "near"), join(far, "far")]


def rock(
    seed: int = 1,
    size = (1.6, 1.3, 1.0),
    colour: str = "#8b8780",
    moss: "str | None" = "#6d7f45",
):
    """A boulder with chipped faces, moss on top when ``moss`` is a colour."""
    bm = bmesh.new()
    rng = random.Random(seed)
    bmesh.ops.create_icosphere(bm, subdivisions = 3, radius = 0.5)
    for v in bm.verts:
        v.co *= 1 + noise.noise(v.co * 1.7 + Vector((seed * 3.7, 0, seed))) * 0.55
    for _ in range(11):
        d = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0.2, 0.8))).normalized()
        reach = 0.36 + rng.random() * 0.12
        for v in bm.verts:
            over = v.co.dot(d) - reach
            if over > 0:
                v.co -= d * over
    bmesh.ops.dissolve_limit(bm, angle_limit = math.radians(9), verts = bm.verts, edges = bm.edges)
    bmesh.ops.triangulate(bm, faces = bm.faces)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2] + size[2] * 0.3))

    def paint(p, n):
        c = mix(colour, "#000000", 0.12 * (1 - n.z) + noise.noise(p * 1.3) * 0.1)
        return mix(c, moss, 0.75) if moss and n.z > 0.72 else c

    return _finish(bm, "rock", paint, dressed("rock_face") or material("stone", rough = 0.92))


def cactus(
    seed: int = 1,
    height: float = 3.0,
    colour: str = "#5f8a4a",
):
    """A column with ribs, and arms that turn up."""
    rng = random.Random(seed)
    wide = height * 0.09

    def column(low, high, radius: float):
        low, high = Vector(low), Vector(high)
        parts = [beam(low, high, radius * 1.42, colour, sides = 9)]
        cap = mix(colour, "#ffffff", 0.12)
        parts.append(ball((radius * 2, radius * 2, radius * 1.5), high, cap, detail = 1))
        for k in range(9):
            a = k / 9 * TAU
            out = Vector((math.cos(a), math.sin(a), 0)) * radius * 0.98
            rib = mix(colour, "#e8f0c0", 0.35)
            parts.append(beam(low + out, high + out, radius * 0.2, rib, sides = 3))
        return parts

    parts = column((0, 0, -0.2), (0, 0, height), wide)
    for k in range(rng.randint(1, 3)):
        a = k * 2.3 + rng.uniform(-0.4, 0.4)
        z, reach = height * rng.uniform(0.35, 0.6), wide * rng.uniform(2.6, 3.4)
        elbow = Vector((math.cos(a) * reach, math.sin(a) * reach, z))
        parts.append(beam((0, 0, z), elbow, wide * 0.95, colour, sides = 8))
        parts.append(ball(wide * 1.35, elbow, colour, detail = 1))
        up = Vector((0, 0, height * rng.uniform(0.2, 0.36)))
        parts += column(elbow, elbow + up, wide * 0.68)
    return join(parts, "cactus")


def palm(
    seed: int = 1,
    height: float = 7.0,
    leaves: str = "#7f9f3e",
    shade: str = "#3f6a2c",
    bark: str = "#8a6a48",
):
    """A palm: a leaning trunk with rings, and a crown of hanging fronds."""
    rng = random.Random(seed)
    lean = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), 0)).normalized() * height * 0.16
    way = [
        Vector((0, 0, -0.3)),
        lean * 0.2 + Vector((0, 0, height * 0.35)),
        lean * 0.6 + Vector((0, 0, height * 0.7)),
        lean + Vector((0, 0, height)),
    ]
    parts = [_trunk(way, height * 0.032, bark, 8, 0.7)]
    for k in range(1, 9):
        f = k / 9
        i = min(int(f * 3), 2)
        at = way[i].lerp(way[i + 1], f * 3 - i)
        ring = height * 0.036 * (1.12 - f * 0.3)
        dark = mix(bark, "#000000", 0.25)
        parts.append(cylinder(ring, 0.12, tuple(at), dark, sides = 8, bevel = 0))
    top, cards, long = way[-1], [], height * 0.13
    for k in range(13):
        a = k / 13 * TAU + rng.uniform(-0.15, 0.15)
        droop = rng.uniform(-0.1, 0.45)
        flat = Vector((math.cos(a), math.sin(a), 0))
        side = Vector((-math.sin(a), math.cos(a), 0))
        for step in range(3):
            out = (flat + Vector((0, 0, droop - step * 0.55))).normalized()
            rise = long * (droop * 1.6 * (step + 1) - 0.55 * step * step)
            at = top + flat * long * (step * 1.35 + 0.8) + Vector((0, 0, rise))
            cards.append((at, side * long * (1.05 - step * 0.2), out * -long, 0))

    def tint(p: Vector, _layer: float):
        return mix(shade, leaves, max(0.0, min(1.0, (p.z - top.z) / height * 4 + 0.7)))

    middle = top - Vector((0, 0, height * 0.2))
    parts.append(_cards(cards, "leaves", leaf_image("pine"), tint, middle))
    for k in range(3):
        at = top + Vector((math.cos(k * 2.1) * 0.25, math.sin(k * 2.1) * 0.25, -0.15))
        parts.append(ball(0.26, tuple(at), "#6b4a2a", detail = 1))
    return join(parts, "palm")


def fern(
    seed: int = 1,
    size: float = 0.8,
    colour: str = "#5f8f3c",
):
    rng = random.Random(seed)
    cards = []
    for k in range(8):
        a = k / 8 * TAU + rng.uniform(-0.2, 0.2)
        out = Vector((math.cos(a), math.sin(a), rng.uniform(0.45, 0.85))).normalized()
        side = Vector((-math.sin(a), math.cos(a), 0))
        cards.append((out * size * 0.5, side * size * 0.3, out * -size * 0.5, 0))
    return _cards(
        cards,
        "fern",
        leaf_image("pine"),
        lambda p, _: mix(mix(colour, "#000000", 0.45), colour, min(1, p.length / size)),
        Vector((0, 0, -size)),
    )


def flowers(
    seed: int = 1,
    colour: str = "#e8c33a",
    count: int = 9,
    spread: float = 0.55,
):
    rng = random.Random(seed)
    parts = []
    for _ in range(count):
        a, r = rng.uniform(0, TAU), spread * math.sqrt(rng.random())
        x, y, h = math.cos(a) * r, math.sin(a) * r, rng.uniform(0.28, 0.5)
        tip = (x + rng.uniform(-0.06, 0.06), y + rng.uniform(-0.06, 0.06), h)
        parts.append(beam((x, y, -0.05), tip, 0.014, "#5c8a3a", sides = 3))
        parts.append(
            cylinder(0.02, 0.05, (tip[0], tip[1], h - 0.02), colour, top = 0.085, sides = 6, bevel = 0)
        )
        parts.append(cylinder(0.03, 0.03, (tip[0], tip[1], h + 0.02), "#7a5520", sides = 5, bevel = 0))
    return join(parts, "flowers")


# ---------------------------------------------------------------- buildings


def window(
    at,
    width = 0.8,
    height = 1.0,
    *,
    turn = 0.0,
    lit: bool = True,
    frame = "#5a3d28",
):
    """A framed window; ``at`` is its middle on the wall, facing -Y before ``turn``."""
    parts = [
        box(
            (width, 0.08, height),
            (0, -0.02, -height / 2),
            "#ffce7a" if lit else "#4b6b80",
            bevel = 0,
            mat = material("window_lit", glow = "#ffb347", glow_strength = 1.6, rough = 0.4)
            if lit
            else material("glass", rough = 0.15),
        ),
        box((width + 0.2, 0.16, 0.12), (0, -0.06, height / 2), frame, bevel = 0.02),
        box((width + 0.3, 0.24, 0.12), (0, -0.08, -height / 2 - 0.1), frame, bevel = 0.02),
        box((0.08, 0.12, height), (0, -0.06, -height / 2), frame, bevel = 0),
        box((width, 0.12, 0.08), (0, -0.06, -0.04), frame, bevel = 0),
    ]
    for side in (-1, 1):
        parts.append(
            box(
                (0.12, 0.16, height + 0.1),
                (side * (width / 2 + 0.05), -0.06, -height / 2 - 0.05),
                frame,
                bevel = 0.02,
            )
        )
    return move(join(parts, "window"), at, turn)


def door(
    at,
    width = 1.3,
    height = 2.3,
    *,
    turn = 0.0,
    colour = "#7a4e2c",
    frame = "#54381f",
):
    parts = [
        box(
            (width / 4 - 0.02, 0.12, height),
            ((i - 1.5) * width / 4, -0.04, 0),
            mix(colour, "#000000", 0.08 * (i % 2)),
            bevel = 0.02,
        )
        for i in range(4)
    ]
    parts += [
        box((0.2, 0.26, height + 0.1), (s * (width / 2 + 0.1), -0.06, 0), frame, bevel = 0.03)
        for s in (-1, 1)
    ]
    parts.append(box((width + 0.6, 0.3, 0.24), (0, -0.08, height), frame, bevel = 0.03))
    parts.append(ball(0.12, (width * 0.32, -0.16, height * 0.45), "#d9b25a", detail = 1))
    parts.append(box((width + 0.6, 0.7, 0.16), (0, -0.4, -0.02), "#8d877c", bevel = 0.03))
    return move(join(parts, "door"), at, turn)


def house(
    width: float = 6.5,
    depth: float = 7.5,
    floors: int = 1,
    *,
    seed: int = 1,
    walls: str = "#e4d3b2",
    timber: str = "#5f4129",
    roof: str = "#a5482f",
    stone: str = "#8e887d",
    chimney: bool = True,
):
    """A timber-framed house on a stone base, front door to -Y, windows on every side."""
    rng = random.Random(seed)
    tall, base = 2.9, 0.55
    w, d = width, depth
    parts = [
        box(
            (w + 0.25, d + 0.25, base + 0.4),
            (0, 0, -0.4),
            stone,
            bevel = 0.08,
            mat = dressed("stone_blocks"),
        )
    ]
    z = base
    for level in range(floors):
        grow = 0.35 * level
        ww, dd = w + grow, d + grow
        parts.append(box((ww, dd, tall), (0, 0, z), walls, bevel = 0, mat = dressed("plaster")))
        for sx in (-1, 1):
            for sy in (-1, 1):
                parts.append(
                    box((0.32, 0.32, tall), (sx * ww / 2, sy * dd / 2, z), timber, bevel = 0.04)
                )
        for zz in (z, z + tall - 0.12):
            for s in (-1, 1):
                parts.append(box((ww + 0.2, 0.24, 0.26), (0, s * dd / 2, zz), timber, bevel = 0.03))
                parts.append(box((0.24, dd + 0.2, 0.26), (s * ww / 2, 0, zz), timber, bevel = 0.03))
        for s in (-1, 1):
            for f in (-0.27, 0.27):
                y = f * dd
                lean = 0.5 * s
                parts.append(
                    beam(
                        (s * ww / 2, y - lean, z + 0.2),
                        (s * ww / 2, y + lean, z + tall - 0.2),
                        0.14,
                        timber,
                    )
                )
                parts.append(
                    window(
                        (s * (ww / 2 + 0.02), y + dd * 0.12 * (1 if f < 0 else -1), z + 1.55),
                        0.75,
                        0.95,
                        turn = 90 * s,
                        lit = rng.random() < 0.7,
                    )
                )
        for f in (-0.3, 0.3):
            parts.append(
                window((f * ww, -dd / 2 - 0.02, z + 1.55), 0.8, 0.95, lit = rng.random() < 0.7)
            )
            parts.append(
                window(
                    (f * ww, dd / 2 + 0.02, z + 1.55), 0.8, 0.95, turn = 180, lit = rng.random() < 0.5
                )
            )
        z += tall
    grow = 0.35 * (floors - 1)
    ww, dd = w + grow, d + grow
    rise = ww * 0.52
    parts.append(
        solid(
            [
                (-ww / 2, -dd / 2, z),
                (ww / 2, -dd / 2, z),
                (0, -dd / 2, z + rise),
                (-ww / 2, dd / 2, z),
                (ww / 2, dd / 2, z),
                (0, dd / 2, z + rise),
            ],
            [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)],
            walls,
            mat = dressed("plaster"),
        )
    )
    for s in (-1, 1):
        y = s * (dd / 2 + 0.03)
        parts.append(beam((0, y, z), (0, y, z + rise - 0.2), 0.14, timber))
        parts.append(beam((-ww * 0.24, y, z), (0, y, z + rise * 0.5), 0.12, timber))
        parts.append(beam((ww * 0.24, y, z), (0, y, z + rise * 0.5), 0.12, timber))
    parts.append(gable(ww, dd, rise, (0, 0, z + 0.05), roof))
    parts.append(door((0, -d / 2 - 0.04, base)))
    if chimney:
        x, y = ww * 0.24, dd * 0.22
        parts.append(
            box(
                (0.85, 0.85, rise * 0.9),
                (x, y, z + rise * 0.3),
                stone,
                bevel = 0.06,
                mat = dressed("brick"),
            )
        )
        parts.append(
            box((1.05, 1.05, 0.22), (x, y, z + rise * 1.2), mix(stone, "#000000", 0.2), bevel = 0.04)
        )
    return join(parts, "house")


def tower(
    radius: float = 3.2,
    height: float = 11,
    *,
    stone: str = "#9b958a",
    roof: "str | None" = "#8a3a2c",
    sides: int = 12,
):
    """A round stone tower: battlements, or a pointed roof when ``roof`` is a colour."""
    parts = [
        cylinder(
            radius * 1.15,
            1.2,
            (0, 0, -0.6),
            mix(stone, "#000000", 0.15),
            top = radius * 1.04,
            sides = sides,
            mat = dressed("stone_blocks"),
        )
    ]
    parts.append(
        cylinder(
            radius, height, (0, 0, 0), stone, sides = sides, bevel = 0, mat = dressed("stone_blocks")
        )
    )
    rng = random.Random(3)
    for _ in range(0 if _real else int(height * 4)):
        a, z = (rng.randrange(sides) + 0.5) / sides * TAU, rng.uniform(0.6, height - 1)
        r = radius * math.cos(math.pi / sides)
        parts.append(
            box(
                (rng.uniform(0.5, 0.9), 0.1, 0.32),
                (math.cos(a) * r, math.sin(a) * r, z),
                mix(stone, "#000000", rng.uniform(-0.05, 0.16) + 0.05),
                bevel = 0.03,
                turn = math.degrees(a) + 90,
            )
        )
    parts.append(
        cylinder(
            radius * 1.02,
            0.7,
            (0, 0, height - 0.1),
            mix(stone, "#000000", 0.1),
            top = radius * 1.2,
            sides = sides,
            bevel = 0,
            mat = dressed("stone_blocks"),
        )
    )
    if roof:
        parts.append(
            cylinder(
                radius * 1.18,
                0.9,
                (0, 0, height + 0.55),
                stone,
                sides = sides,
                mat = dressed("stone_blocks"),
            )
        )
        parts.append(
            cylinder(
                radius * 1.45,
                radius * 2.3,
                (0, 0, height + 1.4),
                roof,
                top = 0.05,
                sides = sides,
                bevel = 0,
                mat = dressed("roof_tiles"),
            )
        )
        parts.append(
            cylinder(
                radius * 1.0,
                radius * 1.62,
                (0, 0, height + 1.4 + radius * 0.75),
                mix(roof, "#ffffff", 0.08),
                top = 0.03,
                sides = sides,
                bevel = 0,
                mat = dressed("roof_tiles"),
            )
        )
    else:
        parts.append(
            cylinder(radius * 1.2, 0.3, (0, 0, height + 0.55), stone, sides = sides, bevel = 0)
        )
        for k in range(sides):
            a = (k + 0.5) / sides * TAU
            if k % 2 == 0:
                parts.append(
                    box(
                        (radius * 0.5, 0.45, 1.0),
                        (math.cos(a) * radius * 1.08, math.sin(a) * radius * 1.08, height + 0.8),
                        stone,
                        turn = math.degrees(a) + 90,
                        bevel = 0.05,
                    )
                )
    for k in range(3):
        a = k * TAU / 3 + 0.5 + math.pi / sides
        r = radius * math.cos(math.pi / sides) + 0.02
        parts.append(
            window(
                (math.cos(a) * r, math.sin(a) * r, height * (0.35 + 0.2 * k)),
                0.5,
                1.2,
                turn = math.degrees(a) + 90,
            )
        )
    return join(parts, "tower")


def wall(
    length: float = 6,
    height: float = 5,
    thick: float = 1.6,
    *,
    stone: str = "#9b958a",
):
    """A straight battlemented wall along X."""
    rng = random.Random(8)
    parts = [
        box(
            (length, thick, height + 0.6), (0, 0, -0.6), stone, bevel = 0, mat = dressed("stone_blocks")
        )
    ]
    for s in (-1, 1):
        for _ in range(0 if _real else int(length * height * 0.9)):
            parts.append(
                box(
                    (rng.uniform(0.5, 0.95), 0.1, 0.34),
                    (
                        rng.uniform(-length / 2 + 0.5, length / 2 - 0.5),
                        s * thick / 2,
                        rng.uniform(0.2, height - 0.6),
                    ),
                    mix(stone, "#000000", rng.uniform(0, 0.18)),
                    bevel = 0.03,
                )
            )
        parts.append(
            box(
                (length, 0.35, 0.35),
                (0, s * (thick / 2 + 0.12), height - 0.2),
                mix(stone, "#000000", 0.12),
                bevel = 0.04,
            )
        )
        n = max(2, int(length / 1.5))
        for k in range(n):
            parts.append(
                box(
                    (length / n * 0.55, 0.42, 0.95),
                    ((k + 0.5) / n * length - length / 2, s * (thick / 2 + 0.06), height + 0.1),
                    stone,
                    bevel = 0.05,
                )
            )
    return join(parts, "wall")


# ---------------------------------------------------------------- animals


def flesh(
    limbs,
    colour = "#9a7b5a",
    *,
    faces: int = 1500,
    grain: float = 0.0,
    name = "flesh",
):
    """One smooth skin over a body: ``limbs`` is [[(point, radius), (point, radius), ...], ...], each a
    chain of round parts that melt into each other; a radius may be (x, y, z). ``grain``: the finest
    detail in metres (0: chosen from the size)."""
    bm = bmesh.new()
    low, high = Vector((9e9,) * 3), Vector((-9e9,) * 3)
    for chain in limbs:
        chain = [
            (Vector(at), Vector((r,) * 3 if isinstance(r, (int, float)) else r)) for at, r in chain
        ]
        for (a, ra), (b, rb) in zip(chain, chain[1:] or chain):
            steps = max(1, math.ceil((b - a).length / max(min(*ra, *rb) * 0.45, 1e-4)))
            for i in range(steps + 1):
                t = i / steps
                at, r = a.lerp(b, t), ra.lerp(rb, t)
                bmesh.ops.create_icosphere(
                    bm,
                    subdivisions = 2,
                    radius = 1,
                    matrix = Matrix.Translation(at) @ Matrix.Diagonal((*r, 1)),
                )
                low = Vector(map(min, low, at - r))
                high = Vector(map(max, high, at + r))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    made = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(made)
    bpy.context.view_layer.objects.active = made
    melt = made.modifiers.new("melt", "REMESH")
    melt.mode, melt.voxel_size = "VOXEL", grain or max(high - low) / 85
    soft = made.modifiers.new("soft", "SMOOTH")
    soft.factor, soft.iterations = 0.5, 4
    bpy.ops.object.modifier_apply(modifier = "melt")
    bpy.ops.object.modifier_apply(modifier = "soft")
    fewer = made.modifiers.new("fewer", "DECIMATE")
    fewer.ratio = min(1.0, faces / max(len(made.data.polygons) * 2, 1))
    bpy.ops.object.modifier_apply(modifier = "fewer")
    bm = bmesh.new()
    bm.from_mesh(made.data)
    bpy.data.objects.remove(made)
    return _finish(bm, name, colour, None, True)


def follow_bones(body, lines: dict) -> None:
    """Gives every point of ``body`` to the nearest of ``lines`` {bone: (from, to, radius)}, softly
    where two meet: a skin that bends."""
    lines = {bone: (Vector(a), Vector(b), r) for bone, (a, b, r) in lines.items()}
    groups = {bone: body.vertex_groups.new(name = bone) for bone in lines}
    for v in body.data.vertices:
        near = []
        for bone, (a, b, r) in lines.items():
            along = b - a
            t = max(0.0, min(1.0, (v.co - a).dot(along) / max(along.length_squared, 1e-9)))
            near.append(((v.co - (a + along * t)).length / r, bone))
        near.sort()
        shares = [(1 / max(d, 0.05) ** 5, bone) for d, bone in near[:3]]
        whole = sum(w for w, _ in shares)
        for w, bone in shares:
            if w / whole > 0.03:
                groups[bone].add([v.index], w / whole, "REPLACE")


def quadruped(
    *,
    length: float = 1.5,
    height: float = 1.1,
    bulk: float = 0.5,
    neck: float = 0.55,
    head: float = 0.38,
    tail: float = 0.3,
    colour: str = "#8a5f3d",
    belly: str = "#cdb08a",
    legs: "str | None" = None,
    horns: "str | None" = None,
    ears: float = 0.16,
    snout: float = 0.6,
    woolly: float = 0.0,
    waist: float = 0.88,
    brush: float = 0.0,
    floppy: bool = False,
    hooves: bool = False,
    muzzle: float = 0.17,
    round_ears: bool = False,
    mane: "str | None" = None,
    patches: "str | None" = None,
):
    """A four-legged animal with a skeleton and the animations Idle, Walk, Run, Attack and Death.
    Sizes in metres; ``height`` is at the shoulder. ``horns``: None, "antlers", "curved" or "small".
    ``waist``: 0.6 lean, 1 round. ``brush``: a bushy tail, 0-1. ``muzzle``: how thick it ends (0.1
    pointed, 0.24 blunt). ``floppy`` or ``round_ears``, ``hooves`` instead of paws, ``mane`` and
    ``patches``: a colour."""
    legs = legs or mix(colour, "#000000", 0.25)
    back = height - bulk * 0.42
    leg = back - bulk * 0.22  # the hips are inside the body
    front, rear = -length * 0.34, length * 0.34
    neck_top = Vector((0, front - neck * 0.55, back + neck * 0.75))
    rump = Vector((0, rear + bulk * 0.3, back + bulk * 0.18))
    tip = Vector(
        (0, rear + bulk * 0.3 + tail * 0.9, back + bulk * 0.1 - tail * (0.3 if brush else 0.1))
    )
    bones = {
        "body": ((0, 0, back), (0, -0.2, back), None),
        "neck": ((0, front, back), tuple(neck_top), "body"),
        "head": (tuple(neck_top), tuple(neck_top + Vector((0, -head, -0.02))), "neck"),
        "tail": (tuple(rump), tuple(tip), "body"),
    }
    spread = bulk * 0.3
    for tag, x, y in (
        ("fl", spread, front),
        ("fr", -spread, front),
        ("bl", spread, rear),
        ("br", -spread, rear),
    ):
        bones[f"leg_{tag}"] = ((x, y, leg), (x, y, leg * 0.5), "body")
        bones[f"foot_{tag}"] = ((x, y, leg * 0.5), (x, y, 0), f"leg_{tag}")

    skull = neck_top + Vector((0, -head * 0.16, 0.02))
    nose = skull + Vector((0, -head * (0.34 + snout * 0.62), -head * 0.14))
    slim = bulk * 0.5
    limbs = [
        # The trunk: chest, waist and hips.
        [
            ((0, front - bulk * 0.06, back - bulk * 0.02), (slim * 0.84, slim * 0.86, slim * 1.02)),
            ((0, 0, back + bulk * 0.04), (slim * waist * 0.94, slim * 0.9, slim * waist * 0.94)),
            ((0, rear - bulk * 0.02, back + bulk * 0.04), (slim * 0.8, slim * 0.84, slim * 0.9)),
        ],
        [
            ((0, front + bulk * 0.04, back + bulk * 0.06), bulk * 0.36),
            (tuple(neck_top + Vector((0, 0.01, -head * 0.05))), head * 0.3),
        ],
        [(tuple(skull), (head * 0.33, head * 0.38, head * 0.33))],
        [
            (
                tuple(skull + Vector((0, -head * 0.18, -head * 0.07))),
                (head * 0.23, head * 0.22, head * 0.22),
            ),
            (tuple(nose), (head * muzzle, head * muzzle * 0.95, head * muzzle * 0.95)),
        ],
        [
            (tuple(rump), bulk * (0.1 + brush * 0.08)),
            (tuple(rump.lerp(tip, 0.55)), bulk * (0.075 + brush * 0.3)),
            (tuple(tip), bulk * (0.055 + brush * 0.05)),
        ],
    ]
    if woolly:
        spin = random.Random(4)
        for _ in range(60):
            t, a = spin.uniform(front - bulk * 0.2, rear + bulk * 0.3), spin.uniform(0, TAU)
            r = slim * 0.92
            limbs.append(
                [((math.cos(a) * r, t, back + math.sin(a) * r), bulk * spin.uniform(0.11, 0.17))]
            )
        limbs.append([(tuple(skull + Vector((0, head * 0.12, head * 0.26))), head * 0.24)])
    lines = {
        "body": ((0, front, back), (0, rear, back), bulk * 0.5),
        "neck": (
            (0, front - bulk * 0.12, back + bulk * 0.2),
            tuple(neck_top.lerp(Vector((0, front, back)), 0.15)),
            bulk * 0.3,
        ),
        "head": (tuple(neck_top + Vector((0, -head * 0.05, 0.02))), tuple(nose), head * 0.34),
        "tail": (tuple(rump + Vector((0, bulk * 0.06, 0))), tuple(tip), bulk * 0.14),
    }
    for tag in ("fl", "fr", "bl", "br"):
        (x, y, z), knee, _ = bones[f"leg_{tag}"]
        ahead = tag[0] == "f"
        thick = bulk * (0.2 if ahead else 0.25)
        bend = length * (0.02 if ahead else -0.035)
        hock = length * (-0.005 if ahead else 0.055)
        limbs.append(
            [
                ((x * 0.92, y, z + bulk * 0.02), (thick, thick * 1.25, thick * 1.3)),
                ((x, y + bend, leg * 0.62), thick * 0.62),
                ((x, y + hock, leg * 0.33), bulk * 0.085),
                ((x, y + hock * 0.3, 0.05 * height), bulk * 0.075),
            ]
        )
        if not hooves:
            limbs.append(
                [((x, y - bulk * 0.06, 0.045 * height), (bulk * 0.105, bulk * 0.15, 0.05 * height))]
            )
        lines[f"leg_{tag}"] = ((x, y, z - bulk * 0.1), (x, y + bend, leg * 0.5), thick)
        lines[f"foot_{tag}"] = ((x, y + hock * 0.7, leg * 0.42), (x, y, 0.03), bulk * 0.12)

    def coat(p, n):
        if abs(p.y - skull.y) < head * 1.2 and p.z > back + neck * 0.3 and p.y < front - bulk * 0.1:
            low = max(0.0, min(1.0, (skull.z - p.z) / head * 4 + 0.35)) * (
                1 if p.y < skull.y else 0.4
            )
            return mix(colour, belly, low)
        if p.y > rump.y + bulk * 0.12:
            return mix(
                colour, belly if brush else legs, max(0.0, (p.y - tip.y) / max(tail, 0.01) + 0.35)
            )
        if p.z < leg * 0.75:
            return mix(legs, colour, max(0.0, min(1.0, p.z / leg * 1.8 - 0.35)))
        if (
            patches
            and noise.noise(
                Vector((p.x * 2.4, p.y * 2.1, p.z * 2.2)) / bulk * 0.62 + Vector((3, 1, 7))
            )
            > 0.08
        ):
            return patches
        return mix(belly, colour, max(0.0, min(1.0, (p.z - back) / bulk * 2.4 + 0.95)))

    skin = flesh(limbs, coat, faces = 2600 if woolly else 1900)
    follow_bones(skin, lines)

    extra = []
    if not mane:  # a horse's nose is only the end of its muzzle
        extra.append(
            ball(
                (head * muzzle * 0.95, head * 0.11, head * muzzle * 0.75),
                tuple(nose + Vector((0, -head * muzzle * 0.88, head * muzzle * 0.35))),
                "#221a16" if muzzle < 0.2 else mix(colour, "#1c1512", 0.6),
            )
        )
    for s in (-1, 1):
        eye = skull + Vector((s * head * 0.245, -head * 0.235, head * 0.09))
        extra.append(ball(head * 0.135, tuple(eye), "#140f0d", detail = 2))
        extra.append(
            ball(
                head * 0.045,
                tuple(eye + Vector((s * head * 0.035, -head * 0.05, head * 0.035))),
                "#ffffff",
                detail = 1,
            )
        )
        root = skull + Vector((s * head * 0.2, head * 0.06, head * 0.24))
        if round_ears:
            extra.append(
                ball(
                    (ears * 1.1, ears * 0.5, ears * 1.1),
                    tuple(root + Vector((s * ears * 0.2, 0, ears * 0.3))),
                    colour,
                )
            )
        elif floppy:
            extra.append(
                ball(
                    (ears * 0.3, ears * 0.72, ears * 1.35),
                    tuple(root + Vector((s * head * 0.15, -head * 0.02, -ears * 0.5))),
                    mix(colour, legs, 0.6),
                )
            )
        else:
            out = root + Vector((s * ears * 0.32, ears * 0.06, ears))
            extra.append(
                beam(
                    tuple(root - Vector((0, 0, ears * 0.25))),
                    tuple(out),
                    ears * 0.62,
                    colour,
                    sides = 7,
                    taper = 0.1,
                )
            )
            ahead_ = Vector((0, -ears * 0.12, 0))
            extra.append(
                beam(
                    tuple(root + ahead_ * 2.2),
                    tuple(out + ahead_ * 1.4 - (out - root) * 0.25),
                    ears * 0.36,
                    mix(belly, "#d98f86", 0.45),
                    sides = 6,
                    taper = 0.12,
                )
            )
        if horns == "antlers":
            h0 = skull + Vector((s * head * 0.12, 0, head * 0.3))
            h1 = h0 + Vector((s * 0.2, 0.08, 0.3))
            h2 = h1 + Vector((s * 0.1, -0.06, 0.3))
            for p, q in (
                (h0, h1),
                (h1, h2),
                (h1, h1 + Vector((s * 0.02, -0.22, 0.14))),
                (h2 - Vector((0, 0, 0.1)), h2 + Vector((s * 0.14, 0.1, 0.06))),
            ):
                extra.append(beam(tuple(p), tuple(q), 0.032, "#d8c49c", sides = 5, taper = 0.6))
        elif horns == "curved":
            p = skull + Vector((s * head * 0.2, 0.02, head * 0.24))
            for k in range(6):
                q = p + Vector(
                    (s * 0.05, 0.075 * math.cos(k * 0.8), 0.075 * math.sin(1.2 - k * 0.8))
                )
                extra.append(beam(tuple(p), tuple(q), 0.05 - k * 0.006, "#cbb78e", sides = 6))
                p = q
        elif horns == "small":
            p = skull + Vector((s * head * 0.2, 0, head * 0.28))
            extra.append(
                beam(
                    tuple(p),
                    tuple(p + Vector((s * head * 0.2, 0, head * 0.3))),
                    head * 0.1,
                    "#e2d6b8",
                    sides = 6,
                    taper = 0.3,
                )
            )
    if mane:
        for k in range(9):
            t = k / 8
            at = Vector((0, front + bulk * 0.12, back + bulk * 0.42)).lerp(
                skull + Vector((0, head * 0.18, head * 0.3)), t
            )
            extra.append(
                ball(
                    (bulk * 0.12, neck * 0.24, neck * 0.4),
                    tuple(at + Vector((0, neck * 0.06, -neck * 0.04))),
                    mane,
                    detail = 1,
                    rough = 0.2,
                    seed = k,
                )
            )
    held = join(extra, "extra")
    held.vertex_groups.new(name = "head" if not mane else "head").add(
        range(len(held.data.vertices)), 1.0, "REPLACE"
    )
    if mane:  # the hair of the neck bends with the neck
        ring = held.vertex_groups.new(name = "neck")
        for v in held.data.vertices:
            if v.co.y > skull.y + head * 0.12:
                held.vertex_groups["head"].remove([v.index])
                ring.add([v.index], 1.0, "REPLACE")
    parts = [skin, held]
    if hooves:
        for tag in ("fl", "fr", "bl", "br"):
            x, y, _z = bones[f"foot_{tag}"][1]
            hoof = cylinder(
                bulk * 0.11,
                0.07 * height,
                (x, y - bulk * 0.02, 0),
                "#2b2320",
                top = bulk * 0.085,
                sides = 8,
                bevel = 0,
            )
            hoof.vertex_groups.new(name = f"foot_{tag}").add(
                range(len(hoof.data.vertices)), 1.0, "REPLACE"
            )
            parts.append(hoof)
    body = join(parts, "animal")
    rig = skeleton(bones, body)
    s = height

    def gait(swing: float, bounce: float, frames: int, phase: dict, nod: float):
        steps = 8
        keys = []
        for i in range(steps + 1):
            t = i / steps * TAU
            pose = {
                "body": {
                    "up": bounce * s * abs(math.sin(t + 0.4)),
                    "turn": (math.sin(t) * nod * 0.4, 0, 0),
                },
                "neck": {"turn": (math.sin(t * 2) * nod, 0, 0)},
                "tail": {"turn": (0, 0, math.sin(t) * 14)},
            }
            for tag, p in phase.items():
                a = math.sin(t + p * TAU)
                lift = max(0.0, math.cos(t + p * TAU))
                pose[f"leg_{tag}"] = {"turn": (a * swing, 0, 0)}
                pose[f"foot_{tag}"] = {
                    "turn": (lift * swing * (1.5 if tag[0] == "f" else 1.2), 0, 0)
                }
            keys.append((round(i / steps * frames), pose))
        return keys

    walk = {"fl": 0, "br": 0.08, "fr": 0.5, "bl": 0.58}
    run = {"fl": 0, "fr": 0.12, "bl": 0.55, "br": 0.67}
    animate(
        rig,
        "Idle",
        [
            (0, {}),
            (24, {"neck": {"turn": (5, 0, 4)}, "tail": {"turn": (0, 0, 16)}}),
            (
                48,
                {
                    "body": {"up": 0.01},
                    "neck": {"turn": (-2, 0, -5)},
                    "tail": {"turn": (0, 0, -14)},
                },
            ),
            (72, {}),
        ],
    )
    animate(rig, "Walk", gait(22, 0.015, 26, walk, 3))
    animate(rig, "Run", gait(40, 0.09, 14, run, 9))
    animate(
        rig,
        "Attack",
        [
            (0, {}),
            (6, {"body": {"back": 0.12 * s}, "neck": {"turn": (-24, 0, 0)}}),
            (
                11,
                {
                    "body": {"back": -0.32 * s, "turn": (-6, 0, 0)},
                    "neck": {"turn": (34, 0, 0)},
                    "head": {"turn": (-14, 0, 0)},
                },
            ),
            (20, {}),
        ],
    )
    animate(
        rig,
        "Death",
        [
            (0, {}),
            (10, {"body": {"turn": (0, 40, 0), "up": -0.1 * s}}),
            (
                20,
                {
                    "body": {"turn": (0, 88, 0), "up": -(back - bulk * 0.45)},
                    "neck": {"turn": (14, 0, 0)},
                },
            ),
        ],
    )
    return rig


def skeleton(bones: dict, body):
    """An armature from {name: (head, tail, parent or None)}; ``body`` follows it through vertex
    groups named like the bones."""
    data = bpy.data.armatures.new("rig")
    rig = bpy.data.objects.new("rig", data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode = "EDIT")
    for name, (start, end, parent) in bones.items():
        bone = data.edit_bones.new(name)
        bone.head, bone.tail = start, end
        if parent:
            bone.parent = data.edit_bones[parent]
    bpy.ops.object.mode_set(mode = "OBJECT")
    body.parent = rig
    follow = body.modifiers.new("rig", "ARMATURE")
    follow.object = rig
    return rig


def animate(
    rig,
    name: str,
    keys,
    fps: int = 24,
) -> None:
    """One animation: keys is [(frame, {bone: {"turn": (x, y, z) degrees in the model's own axes,
    "up": metres, "back": metres, "size": (x, y, z) times, for a bone that stands upright}})]. Bones a
    key leaves out go back to rest."""
    bpy.context.scene.render.fps = fps
    used = sorted({bone for _, pose in keys for bone in pose})
    resized = any("size" in change for _, pose in keys for change in pose.values())
    if rig.animation_data is None:
        rig.animation_data_create()
    rig.animation_data.action = bpy.data.actions.new(name)
    for frame, pose in keys:
        for bone_name in used:
            bone = rig.pose.bones[bone_name]
            wanted = pose.get(bone_name, {})
            rest = bone.bone.matrix_local.to_3x3()
            turn = [math.radians(a) for a in wanted.get("turn", (0, 0, 0))]
            world = (
                Matrix.Rotation(turn[2], 3, "Z")
                @ Matrix.Rotation(turn[1], 3, "Y")
                @ Matrix.Rotation(turn[0], 3, "X")
            )
            bone.rotation_mode = "QUATERNION"
            bone.rotation_quaternion = (rest.inverted() @ world @ rest).to_quaternion()
            shift = Vector((0, wanted.get("back", 0), wanted.get("up", 0)))
            bone.location = rest.inverted() @ shift
            bone.keyframe_insert("rotation_quaternion", frame = frame)
            bone.keyframe_insert("location", frame = frame)
            if resized:
                x, y, z = wanted.get("size", (1, 1, 1))
                bone.scale = (x, z, y)  # an upright bone's own y runs along it
                bone.keyframe_insert("scale", frame = frame)
    action = rig.animation_data.action
    track = rig.animation_data.nla_tracks.new()
    track.name = name
    track.strips.new(name, int(keys[0][0]), action).name = name
    rig.animation_data.action = None
    for bone in rig.pose.bones:
        bone.rotation_quaternion, bone.location, bone.scale = (1, 0, 0, 0), (0, 0, 0), (1, 1, 1)


# ---------------------------------------------------------------- out


def _dress(path: str, folder: str) -> list[str]:
    """Gives the parts made with photo() their pictures, which stay files that every model shares: the
    .glb names them as ``folder``/<surface>_<kind>.jpg. Returns the surfaces used."""
    data = Path(path).read_bytes()
    size = struct.unpack("<I", data[12:16])[0]
    document = json.loads(data[20 : 20 + size])
    images, textures, used = (
        document.setdefault("images", []),
        document.setdefault("textures", []),
        [],
    )
    samplers = document.setdefault("samplers", [])
    samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
    sampler = len(samplers) - 1

    def texture(surface: str, kind: str) -> "dict | None":
        top = next((t / surface for t in SURFACES if (t / surface).is_dir()), Path(surface))
        if kind == "glow" if "/" in surface else not (top / f"{kind}.jpg").is_file():
            return None
        uri = f"{folder}/{surface.rsplit('/', 1)[-1]}_{kind}.jpg".lstrip("/")
        at = next(
            (i for i, t in enumerate(textures) if images[t["source"]].get("uri") == uri), None
        )
        if at is None:
            images.append({"uri": uri, "mimeType": "image/jpeg"})
            textures.append({"source": len(images) - 1, "sampler": sampler})
            at = len(textures) - 1
        return {"index": at}

    for one in document.get("materials", ()):
        if not one.get("name", "").startswith("@"):
            continue
        surface, kind = one["name"][1:].split("|")[:2]
        kind = kind.split(".")[0]
        if surface not in used:
            used.append(surface)
        shader = one.setdefault("pbrMetallicRoughness", {})
        shader.update(metallicFactor = 1.0, roughnessFactor = 1.0)
        for place, name in (("baseColorTexture", kind), ("metallicRoughnessTexture", "orm")):
            if found := texture(surface, name):
                shader[place] = found
        if found := texture(surface, "orm"):
            one["occlusionTexture"] = found
        if found := texture(surface, "normal"):
            one["normalTexture"] = found
        if found := texture(surface, "glow"):
            one.update(emissiveTexture = found, emissiveFactor = [1, 1, 1])
    if used:
        text = json.dumps(document, separators = (",", ":")).encode()
        text += b" " * (-len(text) % 4)
        rest = data[20 + size :]
        whole = 12 + 8 + len(text) + len(rest)
        Path(path).write_bytes(
            data[:8] + struct.pack("<II", whole, len(text)) + b"JSON" + text + rest
        )
    return used


def export(
    path: str,
    things = None,
    pictures: str = "../surfaces",
) -> dict:
    """Writes a .glb of ``things`` (or of the whole scene) with its animations; returns what is in it."""
    for other in bpy.context.scene.objects:
        other.select_set(
            things is None or other in things or (other.parent in things if things else False)
        )
    bpy.ops.export_scene.gltf(
        filepath = path,
        export_format = "GLB",
        use_selection = True,
        export_apply = True,
        export_yup = True,
        export_animations = True,
        export_animation_mode = "NLA_TRACKS",
        export_vertex_color = "ACTIVE",
        export_all_vertex_colors = False,
        export_active_vertex_color_when_no_material = True,
        export_image_format = "AUTO",
    )
    used = _dress(path, pictures)
    chosen = [o for o in bpy.context.scene.objects if o.select_get() and o.type == "MESH"]
    corners = [o.matrix_world @ Vector(c) for o in chosen for c in o.bound_box]
    size = (
        [max(c[i] for c in corners) - min(c[i] for c in corners) for i in range(3)]
        if corners
        else [0, 0, 0]
    )
    return {
        "size_m": {"wide": round(size[0], 2), "tall": round(size[2], 2), "deep": round(size[1], 2)},
        "triangles": sum(len(p.vertices) - 2 for o in chosen for p in o.data.polygons),
        **({"surfaces": used} if used else {}),
        "materials": len({m.name for o in chosen for m in o.data.materials if m}),
        "animations": [
            t.name
            for o in bpy.context.scene.objects
            if o.animation_data
            for t in o.animation_data.nla_tracks
        ],
    }
