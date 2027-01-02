# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the ``creative_cad`` tool. The agent describes any object as a build123d script; Ganjalf
builds it in the sandbox (no network, no GPU, originals read-only), checks it, exports it and draws it.

The script is the editable source: it stays beside the files it makes, and changing a model is
changing its script.
"""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from typing import Any, Optional

from .. import protect
from ..apps import install as apps_install
from ..apps import launch, locks, paths
from ..apps.contract import CapabilityError
from . import install, mounting, ready

# One folder deep: files further down are not shown or opened by the chat and the library.
OUTPUT = "assets/generated/cad-"
ORDINARY = "cad-"  # outside Creative Studio
FORMATS = ("stl", "step", "3mf", "glb", "svg", "dxf")
RUNNER = Path(__file__).with_name("runner.py")
_MARK = "@@GANJALF-CAD@@"
_SECONDS = 600
_MAX_CODE = 200_000

# Read first, alone: with the rest below it, a hook "that must hold more" was still drawn by hand
# in the head, corner by corner for minutes, as the example of a bracket showed how.
READY_GUIDE = f"""\
A wall shelf, a bracket for a board, a hook, a box with a lid, a plate with holes, a ring are already drawn, lying the right way to
be printed. The end of the hook rises to stop what hangs, its corner and that of the shelf are filled, and both have two
holes for wall screws of the size you give. If it is one of these, do not draw it and do not work out how the layers run.
Build it with the sizes:
  {{"action": "build", "name": "gancio", "ready": {{"shape": "hook", "reach": 50, "thickness": 12, "width": 25, "screw": 4}}}}
{ready.SAID[0].upper()}{ready.SAID[1:]}.
It must hold more, or somebody may lean on it: it is the same shape with a larger thickness and width, whose stress the
engineering tool works out for a cantilever of that section. Its script is saved beside it: for a detail that the sizes do
not cover, build first and then edit that.
Only for an object that is none of these, call guide again with query "own drawing": it says how to write one."""

GUIDE = """\
Units are millimetres, Z is up. `from build123d import *` is already done. End the script with:
  parts = {"name": shape, ...}      one entry per separate object, each lying as it will be printed
  assembly = {"name": placed_shape} optional: the parts in their working position; overlaps are found
Put the dimensions in named variables at the top, so the model is easy to change.

Solids (algebra): + joins, - cuts, & intersects.
  Box(60, 40, 5)  Cylinder(radius=10, height=30)  Cone(10, 5, 20)  Sphere(8)  Torus(20, 4)
  all are centred; align=(Align.CENTER, Align.CENTER, Align.MIN) puts the base on Z=0
  Pos(10, 0, 5) * shape moves it, Rot(0, 90, 0) * shape turns it (degrees), mirror(shape, about=Plane.YZ)
  plate = Box(60, 40, 5) - [Pos(x, 0, 0) * Cylinder(1.7, 5) for x in (-20, 20)]
From a flat shape:
  extrude(Rectangle(40, 20) - Circle(5), 10)        extrude(..., 10, taper=5)
  revolve(Pos(20, 0, 0) * Circle(4), Axis.Y)         a ring; the profile stays on one side of the axis
  loft([Plane.XY * Circle(20), Plane.XY.offset(30) * Rectangle(15, 15)])
  path = Spline((0, 0, 0), (20, 0, 20), (40, 0, 20)); sweep(Plane(path @ 0, z_dir=path % 0) * Circle(3), path=path)
  outline: make_face(Polyline((0, 0), (40, 0), (20, 30), (0, 0)))   RectangleRounded(40, 20, 4)
  RegularPolygon(10, 6)  SlotOverall(30, 8)  Text("ABC", font_size=12)  Ellipse(20, 10)
Choosing edges and faces, then finishing:
  fillet(s.edges().filter_by(Axis.Z), 3)    chamfer(s.faces().sort_by(Axis.Z)[-1].edges(), 1)
  hollow with one open face: offset(s, -2, openings=s.faces().sort_by(Axis.Z)[-1])
  on a face: Plane(s.faces().sort_by(Axis.X)[-1]) * Pos(0, 0, -5) * Cylinder(2, 10)
  if a fillet fails use a smaller radius, or round before cutting holes
Screw holes, and anything on a face, by where it is in the model and the way it faces, with no turning by hand:
  s -= [Plane((x, 4, 20), z_dir=(0, 1, 0)) * CounterSinkHole(2.2, 4.4, depth=8) for x in (-40, 40)]
  CounterBoreHole(2.2, 4, 3, depth=8) for a round head; the sizes are radii: hole, head, and depth of the head
Repeats: [loc * shape for loc in GridLocations(20, 20, 3, 2)]   PolarLocations(25, 6)
The builder style (with BuildPart() as p: ...; result p.part) works too.
Lettering: Plane(face) * Text(...) reads correctly from outside that face, on the underside too; extrude
  it and add or cut. Check in the preview that it is not mirrored.
Existing files: import_step("assets/source/a.step"), Mesher().read("assets/source/a.stl")[0],
  import_svg("assets/source/logo.svg") (then make_face and extrude)
Standard hardware (bd_warehouse; use action 'reference' for names and sizes):
  from bd_warehouse.fastener import SocketHeadCapScrew, HexNut   SocketHeadCapScrew("M3-0.5", length=10)
  from bd_warehouse.bearing import SingleRowDeepGrooveBallBearing
  from bd_warehouse.gear import SpurGear   SpurGear(module=1, tooth_count=20, pressure_angle=20, thickness=6)
  from bd_warehouse.thread import IsoThread
For 3D printing: clearance about 0.2 mm for a tight fit and 0.4 mm for a moving one; screw holes about
0.4 mm over the screw; walls 1.2 mm or more; a flat base; split what is larger than the bed and give the
pieces pegs, screws or dovetails. Layers lie parallel to the bed and hold least one on the other: a bracket, hook
or shelf is printed lying on its side, never standing on its wall plate, where the weight would pull the layers
apart at the root; this comes before saving supports. So draw such a part as its side view, extruded by its width:
it already lies as it is printed, with no support, and there is nothing to turn. A wall bracket that sticks out
120, 70 tall, 10 thick, 80 wide, its corner filled, the wall at X=0:
  s = extrude(make_face(Polyline((0,0), (120,0), (120,10), (50,10), (10,50), (10,70), (0,70), (0,0))), 80)
  s -= [Plane((10, 60, z), z_dir=(1, 0, 0)) * CounterSinkHole(2.2, 4.4, depth=10) for z in (20, 60)]
A flat part for laser or CNC cutting: make parts a 2D shape."""

TOOL = {
    "type": "function",
    "function": {
        "name": "creative_cad",
        "description": (
            "Design any solid object or technical drawing: parts to 3D print, mechanical pieces, "
            "enclosures, gears, mounts, models, whole assemblies, flat shapes to laser cut. A wall shelf or "
            "bracket, a hook, a box with a lid, a plate with holes, a ring: 'build' with a name and 'ready', the "
            "sizes only, no guide and no script to work out. For anything else you write "
            "a build123d (Python) script; it is built offline, checked (closed solid, size, bed fit, "
            "thin walls, overhangs, colliding parts), exported and drawn from several sides. Action "
            "'guide' comes first. 'reference' with a query: the exact call of any "
            "function, and standard screws, nuts, bearings, gears and their sizes. 'build' with name "
            "and code: files go to a folder cad-<name>, the script beside them as <name>.py. "
            "For a separate iteration, set output_dir to a project-relative parent folder (e.g. V2/cad); "
            "build and app caches are then scoped there. In Creative Studio use a folder under assets/generated. "
            "Use the same output_dir when rebuilding. To change "
            "a model later, edit that script and call build with only its name. Then look at the "
            "preview with view_image and compare it with the request."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["guide", "reference", "build"]},
                "query": {
                    "type": "string",
                    "description": "reference: what to look for",
                },
                "name": {"type": "string", "description": "build: a short name for the model"},
                "output_dir": {
                    "type": "string",
                    "description": (
                        "Optional relative parent directory for cad-<name> (build) or app state (reference). "
                        "No absolute paths, parent traversal or links. When set, the build runs in its "
                        "own cad-<name> folder; relative script imports start there."
                    ),
                },
                "code": {
                    "type": "string",
                    "description": "build: the whole script; leave out to build the saved one again",
                },
                "ready": {"type": "object", "description": f"build: {ready.SAID}"},
                "formats": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(FORMATS)},
                    "description": (
                        "default: stl and step for solids, dxf and svg for flat shapes. svg or dxf "
                        "of a solid is a drawing with front, right and top views and overall sizes"
                    ),
                },
                "bed": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "the user's printer: [x, y, z] in mm, to check that parts fit",
                },
            },
            "required": ["action"],
        },
    },
}


# Asked in an ordinary chat for a bracket to print, Qwen worked it out in its head for three minutes and wrote the mesh
# by hand, with a tool made for it one menu away.
_WANTED = re.compile(
    r"\b(stamp\w+ (in |a )?(3d|tre dimensioni)|3d[- ]?(print\w*|stamp\w*|druck\w*)|(print|impr\w+|druck\w*)( \w+)? (in |en )?3d|"
    r"stampante 3d|modell\w+ (in )?3d|3d[- ]model\w*|cad|build123d|openscad|freecad|(file|formato|un|an?) (stl|step|3mf|dxf)|"
    r"\.?stl|\.3mf|\.dxf|\.step|taglio laser|laser[- ]?cut\w*|fres(are|a|atrice) cnc|cnc|filamento|(in|di) (pla|petg|abs|tpu))\b",
    re.IGNORECASE,
)
# A model of a game or of a rendered scene is another thing.
_OTHER = re.compile(
    r"\b(gioco|giochi|videogioc\w+|game\w*|blender|unity|unreal|godot|three\.?js|webgl)\b",
    re.IGNORECASE,
)


def wanted(text: str) -> bool:
    """Whether the user is asking for an object to print, cut or machine."""
    text = text[-4000:]
    return bool(_WANTED.search(text)) and not _OTHER.search(text)


def offered(asked, workdir: str) -> list[dict]:
    """The tool, in an ordinary chat that is about such an object or already has one, where it is installed."""
    if install.installed() is None:
        return []
    try:
        with os.scandir(workdir) as entries:
            has = any(e.name.startswith(ORDINARY) and e.is_dir() for e in entries)
    except OSError:
        has = False
    return [TOOL] if has or asked(wanted) else []


def _run(job: dict, workdir: str) -> dict:
    """One job in the sandbox."""
    launched = launch.start(
        [sys.executable, "-I", "-S", str(RUNNER), install.site()],
        workdir,
        app = install.APP,
        read_only = (install.folder(), str(RUNNER.parent)),
        gpu = False,
        timeout = _SECONDS,
        offline = True,
    )
    try:
        out, err = launched.proc.communicate(json.dumps(job).encode("utf-8"), timeout = _SECONDS)
    except subprocess.TimeoutExpired:
        launched.proc.kill()
        raise CapabilityError(
            f"the model took more than {_SECONDS // 60} minutes to build: simplify it (fewer threads, "
            "text or repeated details)"
        ) from None
    finally:
        launched.close()
    text = out.decode("utf-8", "replace")
    if _MARK not in text:
        detail = err.decode("utf-8", "replace").strip()[-500:]
        raise CapabilityError(
            f"the model builder stopped (exit {launched.proc.returncode}): {detail}"
        )
    return json.loads(text.rsplit(_MARK, 1)[1].strip())


def probe(workdir: str) -> dict:
    found = _run({"action": "reference", "query": "box"}, workdir)
    if not found.get("found"):
        raise CapabilityError("build123d does not answer")
    return {"ok": True}


def _slug(name: str) -> str:
    return re.sub(r"[^\w-]+", "-", name.strip().rsplit("/", 1)[-1].removesuffix(".py")).strip("-")[
        :60
    ]


def _bed(value: Any) -> Optional[list[float]]:
    if value in (None, [], ""):
        return None
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value)
        or any(not 1 <= v <= 10_000 for v in value)
    ):
        raise CapabilityError("bed is the printer's room in mm: [x, y, z]")
    return [float(v) for v in value]


def _output_parent(workdir: str, value: Any, creative: bool) -> Path:
    """A caller-selected directory, never a link or a path into protected project sources."""
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise CapabilityError("output_dir must be a non-empty project-relative directory")
    raw = value.strip().replace("\\", "/")
    parts = raw.split("/")
    if PureWindowsPath(raw).drive or any(
        part in ("", ".", "..")
        or part.startswith(".")
        or part.endswith((" ", "."))
        or PureWindowsPath(part).is_reserved()
        or any(c in part for c in '<>:"|?*')
        for part in parts
    ):
        raise CapabilityError(
            "output_dir must be a relative directory without traversal or hidden folders"
        )
    if creative and parts[:2] != ["assets", "generated"]:
        raise CapabilityError("output_dir in Creative Studio must be under assets/generated")
    expected = Path(workdir, *parts)
    resolved = Path(paths.resolve(workdir, raw, write = True, app = install.APP))
    if resolved != expected:
        raise CapabilityError("output_dir is linked")
    if expected.exists() and not expected.is_dir():
        raise CapabilityError("output_dir is not a directory")
    return expected


def _check_scoped_tree(directory: Path) -> None:
    """The host creates files and app caches before sandbox launch; do not follow existing links."""
    if directory.is_symlink() or getattr(directory, "is_junction", lambda: False)():
        raise CapabilityError(f"linked CAD output: {directory.name}")
    if not directory.exists():
        return
    if not directory.is_dir():
        raise CapabilityError("CAD output is not a directory")

    def walk_error(exc):
        raise CapabilityError(f"cannot inspect CAD output: {exc}") from exc

    for root, dirs, files in os.walk(directory, followlinks = False, onerror = walk_error):
        for name in dirs + files:
            entry = Path(root, name)
            if entry.is_symlink() or getattr(entry, "is_junction", lambda: False)():
                raise CapabilityError(f"linked CAD output: {entry.name}")
            info = entry.stat()
            if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
                raise CapabilityError(f"special CAD output: {entry.name}")
            if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
                raise CapabilityError(f"hard-linked CAD output: {entry.name}")


def run(action: str, workdir: str, arguments: dict) -> dict:
    if action not in ("guide", "reference", "build"):
        raise CapabilityError("action must be guide, reference or build")
    workdir = str(Path(workdir).resolve())
    creative = protect.is_creative(workdir)
    output = OUTPUT if creative else ORDINARY
    if action == "guide":
        # How to draw is told to who has read what is already drawn, which says how to ask: when the tool itself
        # named the query, a hook was drawn by hand once more, without a look at the ready one.
        asked = str(arguments.get("query") or "").lower()
        return {"ok": True, "guide": GUIDE if "own drawing" in asked else READY_GUIDE}
    if install.installed() is None:
        raise CapabilityError(
            "build123d is not installed; the user installs it in Creative Studio, Applications"
        )
    parent = (
        _output_parent(workdir, arguments["output_dir"], creative)
        if "output_dir" in arguments
        else None
    )
    if action == "reference":
        query = str(arguments.get("query") or "").strip()
        if not query:
            raise CapabilityError("reference needs a query, e.g. 'thread' or 'ball bearing'")
        if parent is not None:
            _check_scoped_tree(parent / ".ganjalf")
            parent.mkdir(parents = True, exist_ok = True)
        return _run({"action": "reference", "query": query[:200]}, str(parent or workdir))

    name = _slug(str(arguments.get("name") or ""))
    if not name:
        raise CapabilityError("build needs a name")
    formats = arguments.get("formats") or []
    if not isinstance(formats, list) or any(f not in FORMATS for f in formats):
        raise CapabilityError(f"formats can be: {', '.join(FORMATS)}")
    bed = _bed(arguments.get("bed"))
    code, about = arguments.get("code"), ""
    if arguments.get("ready") not in (None, {}):
        if code:
            raise CapabilityError("give either code or ready, not both")
        code, about = ready.script(arguments["ready"])
    if code is not None and (not isinstance(code, str) or len(code) > _MAX_CODE):
        raise CapabilityError("code must be the script's text")
    expected = (
        parent / f"{ORDINARY}{name}"
        if parent is not None
        else Path(workdir, *f"{output}{name}".split("/"))
    )
    relative = expected.relative_to(workdir).as_posix()
    directory = Path(paths.resolve(workdir, relative, write = True, app = install.APP))
    if directory != expected:
        raise CapabilityError(f"{relative} is linked")
    if parent is not None:
        _check_scoped_tree(directory)
    script = directory / f"{name}.py"
    if script.is_symlink():
        raise CapabilityError(f"{script.name} is linked")
    with locks.hold(str(script), timeout = _SECONDS):
        if code and code.strip():
            directory.mkdir(parents = True, exist_ok = True)
            script.write_text(code, encoding = "utf-8")
        elif not script.is_file():
            raise CapabilityError(f"there is no saved script {relative}/{name}.py: give the code")
        job = {
            "action": "build",
            "script": str(script),
            "out": str(directory),
            "name": name,
            "formats": formats,
            "bed": bed,
        }
        result = _run(job, str(directory) if parent is not None else workdir)
    result["script"] = paths.project_relative(workdir, str(script))
    if not result.get("ok"):
        result["next"] = (
            f"Nothing was exported. Fix {result['script']} with edit_file and build again with only "
            "the name (and the same output_dir, if set)."
        )
        return result
    if about:
        result["about"] = about
    measures = directory / f"{name}-mm.png"
    if measures.is_symlink():
        raise CapabilityError(f"{measures.name} is linked")
    piece = ready.mounting(arguments["ready"]) if about else None
    if not piece:
        # Drawn by a script, or changed in it since: the measures of the piece before are not its own.
        measures.unlink(missing_ok = True)
    else:
        mounting.draw(piece, str(measures))
        result["measures"] = (
            f"{paths.project_relative(workdir, str(measures))} is shown to the user under the answer: the piece from the "
            "side and from the front, with the height of each screw over the arm. Say those heights too, and draw no other."
        )
    result["files"] = [paths.project_relative(workdir, f) for f in result["files"]]
    if result.get("preview"):
        result["preview"] = paths.project_relative(workdir, result["preview"])
        result["next"] = (
            f"Open {result['preview']} with view_image and compare it with the request: is every "
            "asked feature there, in the right place and proportion? Front shows X to the right and Z up, Right "
            "shows Y to the right and Z up, Top shows X to the right and Y up. Fix the problems listed here. "
            "Tell the user about the warnings that matter for their use, and how to mount or use only what "
            "the model really has: no hook, slot or hole that is not in the script, and where its screws are. Nothing here "
            "worked out how much it holds: if it carries a weight, say so, or work it out with engineering (beam_bending, "
            "material pla), and never say that something else would give way first."
        )
    return result


def tool(arguments: Any, workdir: str) -> str:
    """The creative_cad tool."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return "Error: creative_cad arguments are not valid JSON"
    if not isinstance(arguments, dict):
        return "Error: creative_cad needs an object with an action"
    try:
        result = run(str(arguments.get("action") or ""), workdir, arguments)
    except (CapabilityError, apps_install.InstallError, locks.LockTimeout) as exc:
        return f"Error: {exc}"
    except Exception as exc:  # noqa: BLE001 - a fault here is the caller's answer, not a crash
        from core.inference.os_sandbox import SandboxUnavailableError
        if isinstance(exc, SandboxUnavailableError):
            return f"Error: the model builder cannot start in the sandbox here: {exc}"
        return f"Error: {type(exc).__name__}: {exc}"
    if "guide" in result:
        return result["guide"]
    text = json.dumps(result, ensure_ascii = False)
    return f"Error: {text}" if result.get("ok") is False else text
