# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: builds one model script inside the sandbox. Started by service.py, never imported by it.

Usage: python -I -S runner.py <site folder>, with a JSON job on stdin. The last line of stdout is the
JSON answer. Only the standard library and the packages in <site folder> are available.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import math
import os
import re
import sys
import traceback

MARK = "@@GANJALF-CAD@@"
COMMON_BED = 220.0
VIEWS = {
    "3D view": (1.0, -1.3, 0.9),
    "From behind and below": (-1.0, 1.3, -0.7),
    "From behind": (-1.0, 1.3, 0.9),
    "Front": (0.0, -1.0, 0.0),
    "Right": (1.0, 0.0, 0.0),
    "Top": (0.0, 0.0, 1.0),
}


# --- what the script made --------------------------------------------------------------------------


def _shape(value):
    """A build123d shape from a shape, a builder, or a list of them; None for anything else."""
    import build123d as bd

    for attribute in ("part", "sketch", "line"):
        if type(value).__name__ == f"Build{attribute.capitalize()}":
            value = getattr(value, attribute)
    if isinstance(value, bd.Shape):
        return value
    if isinstance(value, (list, tuple)) and value:
        inner = [_shape(item) for item in value]
        if all(item is not None for item in inner):
            return bd.Compound(children = inner) if len(inner) > 1 else inner[0]
    return None


def _named(value, stem: str) -> dict:
    if isinstance(value, dict):
        found = {str(key): _shape(item) for key, item in value.items()}
    elif isinstance(value, (list, tuple)):
        found = {f"{stem}-{index}": _shape(item) for index, item in enumerate(value, 1)}
    else:
        found = {stem: _shape(value)}
    wrong = [key for key, item in found.items() if item is None]
    if wrong:
        raise ValueError(f"not a build123d shape: {', '.join(wrong)}")
    return found


def collect(space: dict, shown: list, stem: str) -> dict:
    for key in ("parts", "result", "part", "model"):
        value = space.get(key)
        if value is not None and value != {} and value != [] and not inspect.isclass(value):
            return _named(value, stem)
    if shown:
        return _named(shown if len(shown) > 1 else shown[0], stem)
    last = None
    for key, value in space.items():
        if not key.startswith("_") and not inspect.isclass(value) and _shape(value) is not None:
            last = value
    if last is None:
        raise ValueError(
            "the script made no shape: set parts = {'name': shape, ...} at the end (or result = shape)"
        )
    return _named(last, stem)


# --- checks ----------------------------------------------------------------------------------------


def mesh(
    shape,
    tolerance: float,
    angular: float = 0.3,
):
    import numpy as np
    points, faces = shape.tessellate(tolerance, angular)
    return (
        np.array([(p.X, p.Y, p.Z) for p in points], dtype = float).reshape(-1, 3),
        np.array(faces, dtype = int).reshape(-1, 3),
    )


def normals(corners):
    import numpy as np

    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(cross, axis = 1)
    return cross / np.maximum(length, 1e-12)[:, None], length / 2


def open_edges(points, faces) -> int:
    """Edges of the surface that do not join exactly two triangles."""
    import numpy as np

    _, same = np.unique(np.round(points, 4), axis = 0, return_inverse = True)
    tri = same.reshape(-1)[faces]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])]
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis = 1)
    _, count = np.unique(edges, axis = 0, return_counts = True)
    return int((count % 2 != 0).sum())


def thinnest_wall(
    corners,
    normal,
    area,
    samples: int = 240,
):
    """The smallest distance between two parallel facing surfaces, sampled; None if none was met."""
    import numpy as np

    if not len(corners):
        return None
    chosen = np.argsort(-area)[: samples // 2]
    rest = np.linspace(0, len(corners) - 1, samples // 2).astype(int)
    chosen = np.unique(np.concatenate([chosen, rest]))
    a, e1, e2 = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    best = None
    for index in chosen:
        if area[index] < 1e-6:
            continue
        ray, start = -normal[index], corners[index].mean(axis = 0)
        p = np.cross(ray, e2)
        det = (e1 * p).sum(axis = 1)
        with np.errstate(divide = "ignore", invalid = "ignore"):
            t0 = start - a
            u = (t0 * p).sum(axis = 1) / det
            q = np.cross(t0, e1)
            v = (q @ ray) / det
            t = (q * e2).sum(axis = 1) / det
        hit = (np.abs(det) > 1e-9) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4)
        if not hit.any():
            continue
        near = np.where(hit, t, np.inf).argmin()
        if normal[near] @ normal[index] < -0.95 and (best is None or t[near] < best):
            best = float(t[near])
    return best


def _fits(size, bed) -> str:
    x, y, z = size
    bx, by, bz = bed
    if z <= bz and ((x <= bx and y <= by) or (y <= bx and x <= by)):
        return ""
    turned = sorted(size)
    if all(have <= room for have, room in zip(turned, sorted(bed))):
        return "does not fit the bed as oriented, but fits in another orientation: rotate it"
    return "does not fit the bed in any straight orientation: split it into joined pieces"


def check(shape, bed, tolerance: float) -> tuple:
    """(facts, problems, notes, mesh) of one shape."""
    box = shape.bounding_box()
    size = [round(v, 2) for v in (box.size.X, box.size.Y, box.size.Z)]
    solids = shape.solids()
    facts: dict = {"size_mm": size}
    problems, notes = [], []
    if not solids:
        faces = shape.faces()
        facts["kind"] = "2D shape" if faces else "lines"
        if faces:
            facts["area_mm2"] = round(sum(face.area for face in faces), 2)
        return facts, problems, notes, None
    facts["kind"] = "solid"
    facts["volume_cm3"] = round(sum(abs(s.volume) for s in solids) / 1000, 3)
    if not shape.is_valid:
        problems.append("the solid is not valid (self-crossing or broken surfaces)")
    if len(solids) > 1:
        notes.append(f"{len(solids)} separate bodies in one part: join them unless this is wanted")
    points, faces = mesh(shape, tolerance)
    corners = points[faces]
    normal, area = normals(corners)
    # is_manifold alone is wrong about spheres and cones: the surface itself has to be open too.
    if not all(solid.is_manifold for solid in solids) and open_edges(points, faces):
        problems.append("the solid is not closed")
    if bed:
        reason = _fits(size, bed)
        if reason:
            problems.append(reason)
    elif max(size) > COMMON_BED:
        notes.append(
            f"longer than {COMMON_BED:.0f} mm: if it is for 3D printing, ask the user for the size of "
            "their printer's bed and pass it as 'bed'"
        )
    wall = thinnest_wall(corners, normal, area)
    if wall is not None:
        facts["thinnest_wall_mm"] = round(wall, 2)
        if wall < 0.8:
            notes.append(f"a wall is about {wall:.2f} mm: under 0.8 mm may not print")
    floor = points[:, 2].min() + 0.05
    hanging = (normal[:, 2] < -0.72) & (corners[:, :, 2].max(axis = 1) > floor)
    share = float(area[hanging].sum() / max(area.sum(), 1e-9))
    if share > 0.03:
        notes.append(
            f"{share:.0%} of the surface hangs over steeper than 45 degrees as oriented: for printing "
            "turn the part or expect supports"
        )
    return facts, problems, notes, (corners, normal)


def crossings(placed: dict) -> list:
    """Pairs of assembled parts that occupy the same space."""
    names, found = list(placed), []
    if len(names) > 40:
        return []
    boxes = {name: placed[name].bounding_box() for name in names}
    for i, one in enumerate(names):
        for two in names[i + 1 :]:
            a, b = boxes[one], boxes[two]
            if any(
                getattr(a.max, k) <= getattr(b.min, k) or getattr(b.max, k) <= getattr(a.min, k)
                for k in "XYZ"
            ):
                continue
            try:
                common = placed[one].intersect(placed[two])
                solids = [
                    s
                    for item in (common if isinstance(common, (list, tuple)) else [common])
                    if item is not None
                    for s in item.solids()
                ]
                volume = sum(abs(s.volume) for s in solids)
            except Exception:  # noqa: BLE001 - one pair that cannot be computed is not a finding
                continue
            if volume > 0.5:
                found.append(f"{one} and {two} overlap by {volume:.1f} mm3 when assembled")
    return found


# --- pictures --------------------------------------------------------------------------------------


def picture(
    corners,
    normal,
    colours,
    view,
    side: int = 460,
):
    """A shaded orthographic view, drawn on the CPU by sampling every triangle densely."""
    import numpy as np
    from PIL import Image

    away = np.array(view, dtype = float)
    away /= np.linalg.norm(away)
    up = np.array([0.0, 1.0, 0.0]) if abs(away[2]) > 0.99 else np.array([0.0, 0.0, 1.0])
    right = np.cross(up, away)
    right /= np.linalg.norm(right)
    up = np.cross(away, right)
    flat = np.stack([corners @ right, corners @ up, corners @ away], axis = -1)
    low, high = flat[..., :2].min(axis = (0, 1)), flat[..., :2].max(axis = (0, 1))
    scale = (side - 40) / max(float((high - low).max()), 1e-6)
    flat[..., :2] = (flat[..., :2] - (low + high) / 2) * scale + side / 2
    flat[..., 1] = side - flat[..., 1]
    colour = np.full((side, side, 3), 255.0)
    depth = np.full(side * side, -np.inf)
    facing = np.zeros((side, side, 3))
    seen = normal @ away > 1e-6
    flat, normal, colours = flat[seen], normal[seen], colours[seen]
    longest = np.max(
        np.linalg.norm(flat[..., :2] - np.roll(flat[..., :2], 1, axis = 1), axis = -1), axis = 1
    )
    light = np.array([0.35, -0.5, 0.8])
    light /= np.linalg.norm(light)
    shade = 0.42 + 0.58 * np.clip(normal @ (light * 0.6 + away * 0.55), 0, 1)
    steps = np.clip(np.ceil(longest * 1.6).astype(int), 1, 1100)
    for count in np.unique(2 ** np.ceil(np.log2(steps)).astype(int)):
        group = np.nonzero(2 ** np.ceil(np.log2(steps)).astype(int) == count)[0]
        i, j = np.meshgrid(np.arange(count + 1), np.arange(count + 1), indexing = "ij")
        keep = i + j <= count
        u, v = i[keep] / count, j[keep] / count
        batch = max(1, 3_000_000 // len(u))
        for begin in range(0, len(group), batch):
            index = group[begin : begin + batch]
            tri = flat[index]
            spots = (
                tri[:, None, 0] * (1 - u - v)[None, :, None]
                + tri[:, None, 1] * u[None, :, None]
                + tri[:, None, 2] * v[None, :, None]
            )
            x = np.clip(spots[..., 0].astype(int), 0, side - 1).ravel()
            y = np.clip(spots[..., 1].astype(int), 0, side - 1).ravel()
            z = spots[..., 2].ravel()
            owner = np.repeat(index, len(u))
            cell = y * side + x
            order = np.argsort(z)
            cell, z, owner = cell[order], z[order], owner[order]
            top = np.full(side * side, -1)
            top[cell] = np.arange(len(cell))  # the last write is the nearest
            cells = np.nonzero(top >= 0)[0]
            nearest = top[cells]
            better = z[nearest] > depth[cells]
            cells, nearest = cells[better], nearest[better]
            depth[cells] = z[nearest]
            who = owner[nearest]
            colour.reshape(-1, 3)[cells] = colours[who] * shade[who, None]
            facing.reshape(-1, 3)[cells] = normal[who]
    depth = depth.reshape(side, side)
    solid = np.isfinite(depth)
    span = float(np.ptp(depth[solid])) if solid.any() else 1.0
    line = np.zeros((side, side), dtype = bool)
    for axis in (0, 1):
        turned = (facing * np.roll(facing, 1, axis = axis)).sum(axis = -1) < 0.8
        inside = solid & np.roll(solid, 1, axis = axis)
        with np.errstate(invalid = "ignore"):
            jump = np.abs(depth - np.roll(depth, 1, axis = axis)) > max(span * 0.03, 0.3)
        line |= (inside & (turned | jump)) | (solid ^ np.roll(solid, 1, axis = axis))
    colour[line] = (38, 46, 58)
    return Image.fromarray(np.clip(colour, 0, 255).astype("uint8"))


PALETTE = (
    (126, 172, 214),
    (238, 170, 104),
    (138, 196, 142),
    (216, 134, 140),
    (178, 156, 214),
    (208, 196, 116),
    (128, 196, 196),
    (196, 160, 136),
)


def sheet(
    tiles: list,
    target: str,
    columns: int = 2,
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    side = tiles[0][1].size[0]
    rows = math.ceil(len(tiles) / columns)
    page = Image.new("RGB", (columns * side, rows * (side + 30)), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size = 16)
    for index, (label, image) in enumerate(tiles):
        x, y = (index % columns) * side, (index // columns) * (side + 30)
        page.paste(image, (x, y + 30))
        draw.text((x + 10, y + 7), label[:56], fill = (20, 28, 40), font = font)
        draw.rectangle((x, y, x + side - 1, y + side + 29), outline = (205, 210, 218))
    page.save(target)


def _outline(shape):
    """A flat shape as thin triangles, so that the same drawing code shows it."""
    import build123d as bd
    return mesh(bd.extrude(shape, 0.01) if shape.faces() else shape, 0.05)


# --- files -----------------------------------------------------------------------------------------


def _place_of(edge) -> tuple:
    """The same for two projected edges that lie on each other."""
    middle = edge @ 0.5
    return round(middle.X, 2), round(middle.Y, 2), round(edge.length, 2)


def drawing(shape, stem: str, formats: list) -> list:
    """Front, right, top and 3D projections with the overall sizes, as SVG and DXF, at 1:1."""
    import build123d as bd

    box = shape.bounding_box()
    centre, reach = box.center(), max(box.size.X, box.size.Y, box.size.Z) * 10 + 100
    width, deep, high = box.size.X, box.size.Y, box.size.Z
    gap = max(width, deep, high) * 0.35 + 12
    views = (
        ((0, -1, 0), (0, 0, 1), (0, 0), (width, high)),
        ((1, 0, 0), (0, 0, 1), ((width + deep) / 2 + gap, 0), (deep, high)),
        ((0, 0, 1), (0, 1, 0), (0, -(high + deep) / 2 - gap), (width, deep)),
        (
            (1, -1, 0.8),
            (0, 0, 1),
            ((width + deep) / 2 + gap * 1.3, -(high + deep) / 2 - gap),
            None,
        ),
    )
    seen, hidden, sizes = [], [], []
    letter = min(max(max(width, deep, high) * 0.035, 2.0), 6.0)
    style = bd.Draft(font_size = letter, decimal_precision = 1, arrow_length = letter * 0.8)
    for direction, up, (x, y), measured in views:
        origin = centre + bd.Vector(*direction).normalized() * reach
        front, back = shape.project_to_viewport(origin, up, centre)
        place = bd.Pos(x, y, 0)
        seen += [place * edge for edge in front]
        if measured is None:
            continue
        drawn = {_place_of(edge) for edge in front}
        hidden += [place * edge for edge in back if _place_of(edge) not in drawn]
        w, h = measured
        away = letter * 2.2
        for start, end, offset in (
            ((x - w / 2, y - h / 2), (x + w / 2, y - h / 2), away),
            ((x - w / 2, y + h / 2), (x - w / 2, y - h / 2), away),
        ):
            length = math.dist(start, end)
            if length < letter * 6:  # no room between the arrows: the number alone, beside the side
                spot = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
                aside = (0, -away) if start[1] == end[1] else (-away * 1.4, 0)
                label = bd.Text(f"{length:.1f}", font_size = letter)
                sizes.append(bd.Pos(spot[0] + aside[0], spot[1] + aside[1], 0) * label)
                continue
            try:
                sizes.append(bd.ExtensionLine([start + (0,), end + (0,)], offset, style))
            except Exception:  # noqa: BLE001 - too small a side for its arrows
                continue
    files = []
    if "svg" in formats:
        out = bd.ExportSVG(margin = letter * 3, line_weight = 0.35)
        out.add_layer("hidden", line_type = bd.LineType.HIDDEN, line_weight = 0.15)
        out.add_layer("visible", line_weight = 0.35)
        out.add_layer("sizes", fill_color = bd.Color("black"), line_weight = 0.02)
        for layer, shapes in (("visible", seen), ("hidden", hidden), ("sizes", sizes)):
            if shapes:
                out.add_shape(shapes, layer = layer)
        out.write(stem + ".svg")
        files.append(stem + ".svg")
    if "dxf" in formats:
        out = bd.ExportDXF(unit = bd.Unit.MM)
        out.add_layer("visible")
        out.add_layer("hidden", line_type = bd.LineType.HIDDEN)
        out.add_layer("sizes")
        for layer, shapes in (("visible", seen), ("hidden", hidden), ("sizes", sizes)):
            if shapes:
                out.add_shape(shapes, layer = layer)
        out.write(stem + ".dxf")
        files.append(stem + ".dxf")
    return files


def flat_files(shape, stem: str, formats: list) -> list:
    import build123d as bd

    files = []
    if "svg" in formats:
        out = bd.ExportSVG(margin = 2)
        out.add_shape(shape)
        out.write(stem + ".svg")
        files.append(stem + ".svg")
    if "dxf" in formats:
        out = bd.ExportDXF(unit = bd.Unit.MM)
        out.add_shape(shape)
        out.write(stem + ".dxf")
        files.append(stem + ".dxf")
    if "step" in formats:
        bd.export_step(shape, stem + ".step")
        files.append(stem + ".step")
    return files


def solid_files(shape, stem: str, formats: list, tolerance: float) -> list:
    import build123d as bd

    files = []
    if "stl" in formats:
        if not bd.export_stl(shape, stem + ".stl", tolerance = tolerance, angular_tolerance = 0.2):
            raise ValueError(f"the STL of {os.path.basename(stem)} could not be written")
        files.append(stem + ".stl")
    if "step" in formats:
        bd.export_step(shape, stem + ".step")
        files.append(stem + ".step")
    if "3mf" in formats:
        out = bd.Mesher()
        out.add_shape(shape, linear_deflection = tolerance, angular_deflection = 0.2)
        out.write(stem + ".3mf")
        files.append(stem + ".3mf")
    if "glb" in formats:
        bd.export_gltf(shape, stem + ".glb", binary = True)
        files.append(stem + ".glb")
    return files


def slug(name: str) -> str:
    return re.sub(r"[^\w-]+", "-", name).strip("-")[:60] or "part"


# --- the two jobs ----------------------------------------------------------------------------------


def _script_error(exc: BaseException, script: str) -> str:
    if isinstance(exc, SyntaxError):
        return f"line {exc.lineno}: SyntaxError: {exc.msg}: {(exc.text or '').strip()}"
    where = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == script]
    head = f"line {where[-1].lineno}: {where[-1].line}\n" if where else ""
    return f"{head}{type(exc).__name__}: {str(exc)[:700]}"


def crossing(points) -> str:
    """Where a closed outline crosses itself, "" if it does not: what is made of one cannot be meshed, and the error
    that comes of it names neither the line nor the reason."""
    if len(points) < 5 or math.dist(points[0], points[-1]) > 1e-6:
        return ""
    sides = list(zip(points, points[1:]))

    def turn(a, b, c) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    for i, (a, b) in enumerate(sides):
        for j in range(i + 2, len(sides) - (i == 0)):
            c, d = sides[j]
            if turn(a, b, c) * turn(a, b, d) < -1e-9 and turn(c, d, a) * turn(c, d, b) < -1e-9:
                return (
                    f"the outline crosses itself: the side from {a} to {b} and the side from {c} to {d}. "
                    "Give the corners in the order in which one walks around the shape"
                )
    return ""


def _checked_polyline(polyline):
    """The library's own, refused with a reason when it closes on itself crossed."""

    def make(*given, **options):
        points = (
            list(given[0])
            if len(given) == 1 and isinstance(given[0], (list, tuple))
            else list(given)
        )
        try:
            flat = [tuple(round(float(v), 6) for v in tuple(p)[:2]) for p in points]
            level = {round(float(tuple(p)[2]), 6) for p in points if len(tuple(p)) > 2}
        except (TypeError, ValueError, IndexError):
            return polyline(*given, **options)
        if options.get("close") and flat and flat[0] != flat[-1]:
            flat.append(flat[0])
        if len(level) < 2 and (why := crossing(flat)):
            raise ValueError(why)
        return polyline(*given, **options)

    return make


def build(job: dict) -> dict:
    import numpy as np

    import build123d as bd

    script, out, stem = job["script"], job["out"], job["name"]
    space: dict = {"__name__": "__main__", "__file__": script}
    exec("from build123d import *", space)  # noqa: S102 - the sandboxed script's usual first line
    space["Polyline"] = _checked_polyline(bd.Polyline)
    starting = set(space)
    shown: list = []

    def show(*objects, **_options):
        shown.extend(item for item in objects if _shape(item) is not None)

    space.update(show = show, show_object = show)
    sys.path.insert(0, os.path.dirname(script))
    with open(script, encoding = "utf-8") as handle:
        source = handle.read()
    try:
        exec(compile(source, script, "exec"), space)  # noqa: S102
        made = {
            k: v for k, v in space.items() if k not in starting and k not in ("show", "show_object")
        }
        parts = collect(made, shown, stem)
        together = made.get("assembly")
        placed = _named(together, "piece") if together is not None else {}
    except BaseException as exc:  # noqa: BLE001 - the script's fault is the answer
        return {"ok": False, "error": _script_error(exc, script)}

    asked = job["formats"]
    problems, warnings, listed, tiles, files = [], [], [], [], []
    used: set = set()
    for index, (name, shape) in enumerate(parts.items()):
        base = slug(name)
        while base in used:
            base += "-2"
        used.add(base)
        path = os.path.join(out, base)
        box = shape.bounding_box()
        tolerance = min(max(box.diagonal / 4000, 0.01), 0.1)
        facts, wrong, notes, found = check(shape, job.get("bed"), tolerance)
        if found is not None:
            formats = asked or ["stl", "step"]
            written = solid_files(shape, path, formats, tolerance)
            if {"svg", "dxf"} & set(formats):
                written += drawing(shape, path + "-drawing", formats)
            corners, normal = found
        else:
            formats = asked or ["dxf", "svg"]
            written = flat_files(shape, path, formats)
            if not shape.faces():
                corners = None
            else:
                points, faces = _outline(shape)
                corners = points[faces]
                normal = normals(corners)[0]
        if not written:
            wrong.append(f"no file: {', '.join(formats)} does not suit a {facts['kind']}")
        files += written
        problems += [f"{name}: {text}" for text in wrong]
        warnings += [f"{name}: {text}" for text in notes]
        listed.append({"part": name, **facts, "files": [os.path.basename(f) for f in written]})
        if corners is not None and len(corners) and len(tiles) < 12:
            colours = np.tile(np.array(PALETTE[index % len(PALETTE)], float), (len(corners), 1))
            size = " x ".join(f"{v:g}" for v in facts["size_mm"])
            chosen = VIEWS if len(parts) == 1 else {"3D view": VIEWS["3D view"]}
            if found is None:
                chosen = {"Top": VIEWS["Top"]}
            for label, view in chosen.items():
                text = f"{name}: {size} mm" if len(chosen) == 1 else f"{label} - {size} mm"
                tiles.append((text, picture(corners, normal, colours, view)))
    if len(placed) > 1:
        problems += crossings(placed)
        groups = [mesh(shape, 0.1) for shape in placed.values()]
        corners = np.concatenate([points[faces] for points, faces in groups])
        colours = np.concatenate(
            [
                np.tile(np.array(PALETTE[i % len(PALETTE)], float), (len(faces), 1))
                for i, (_, faces) in enumerate(groups)
            ]
        )
        normal = normals(corners)[0]
        tiles = [
            ("Assembled", picture(corners, normal, colours, VIEWS["3D view"])),
            ("Assembled, front", picture(corners, normal, colours, VIEWS["Front"])),
        ] + tiles
        whole = os.path.join(out, f"{slug(stem)}-assembly.step")
        bd.export_step(bd.Compound(children = [s for s in placed.values()]), whole)
        files.append(whole)
    preview = None
    if tiles:
        preview = os.path.join(out, "preview.png")
        sheet(tiles, preview, columns = 2 if len(tiles) < 5 else 3)
    return {
        "ok": True,
        "parts": listed,
        "problems": problems,
        "warnings": warnings,
        "files": files,
        "preview": preview,
    }


def reference(job: dict) -> dict:
    """The classes and functions whose name or description has the asked words."""
    import importlib
    import pkgutil

    import bd_warehouse
    import build123d

    words = [w for w in re.split(r"\W+", job["query"].lower()) if w]
    sources = [("build123d", build123d)]
    for item in pkgutil.iter_modules(bd_warehouse.__path__):
        if not item.name.startswith("_"):
            try:
                name = f"bd_warehouse.{item.name}"
                sources.append((name, importlib.import_module(name)))
            except Exception:  # noqa: BLE001 - one module that cannot load hides only itself
                continue
    scored, seen = [], set()
    for module, content in sources:
        for name in dir(content):
            value = getattr(content, name)
            if name.startswith("_") or name in seen or not callable(value):
                continue
            home = getattr(value, "__module__", "") or ""
            if not home.startswith(("build123d", "bd_warehouse")):
                continue
            seen.add(name)
            text = inspect.getdoc(value) or ""
            head = name.lower()
            score = sum(
                (12 if w == head else 6 if w in head else 1 if w in text.lower() else 0)
                for w in words
            )
            if score:
                scored.append((score, module, name, value, text))
    scored.sort(key = lambda item: (-item[0], item[2]))
    found = []
    for _, module, name, value, text in scored[:6]:
        try:
            signature = str(inspect.signature(value))
        except (TypeError, ValueError):
            signature = "(...)"
        if signature.startswith("(*args") and inspect.isclass(value):
            signature = str(inspect.signature(value.__init__)).replace("(self, ", "(")
        entry = {"from": module, "call": f"{name}{signature}"[:420], "about": text[:600]}
        try:  # the hardware classes know their own standards and sizes
            kinds = sorted(value.types())
            entry["types"] = kinds[:8]
            entry["sizes"] = {kind: value.sizes(kind)[:40] for kind in kinds[:2]}
        except Exception:  # noqa: BLE001 - most classes have none
            pass
        found.append(entry)
    others = [item[2] for item in scored[6:30]]
    return {"ok": True, "found": found, "also": others}


def main() -> None:
    sys.path.insert(0, sys.argv[1])
    job = json.loads(sys.stdin.read())
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(io.StringIO()):
        try:
            answer = reference(job) if job["action"] == "reference" else build(job)
        except Exception as exc:  # noqa: BLE001 - the answer says what went wrong
            answer = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:600]}"}
    if printed.getvalue().strip():
        answer["printed"] = printed.getvalue()[-1500:]
    sys.stdout.write(f"\n{MARK}{json.dumps(answer, ensure_ascii = False)}\n")


if __name__ == "__main__":
    main()
