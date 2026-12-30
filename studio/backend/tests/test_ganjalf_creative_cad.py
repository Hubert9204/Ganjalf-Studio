# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: creative_cad, objects described as build123d scripts and built in the sandbox.

The real builds run when GANJALF_TEST_CAD_HOME names an apps folder where build123d is installed.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from core.creative.apps import install as apps_install  # noqa: E402
from core.creative.apps.contract import CapabilityError  # noqa: E402
from core.creative.cad import install, service  # noqa: E402
from test_ganjalf_creative_apps import (  # noqa: E402,F401 - fixtures
    BWRAP,
    apps_home,
    project,
)

HOME = os.environ.get("GANJALF_TEST_CAD_HOME", "")
needs_cad = pytest.mark.skipif(
    not (BWRAP and HOME and os.path.isdir(HOME)), reason = "needs bubblewrap, GANJALF_TEST_CAD_HOME"
)


@pytest.fixture
def cad(project, monkeypatch):
    monkeypatch.setenv("GANJALF_APPS_HOME", HOME)
    assert install.installed(), "build123d is not installed in GANJALF_TEST_CAD_HOME"
    root = str(Path(project).resolve())

    def build(
        name,
        code = None,
        **extra,
    ):
        call = {"action": "build", "name": name, **extra}
        if code is not None:
            call["code"] = code
        answer = service.tool(call, root)
        return json.loads(answer.removeprefix("Error: "))

    build.root = root
    return build


def test_the_lock_has_a_hash_for_every_package():
    text = install.LOCK.read_text(encoding = "utf-8")
    assert "build123d==0.13.0" in text and "bd-warehouse==0.4.0" in text
    for block in text.split("\n# ")[-1].split("\n"):
        if "==" in block and not block.startswith((" ", "#")):
            assert block.rstrip().endswith("\\"), block


def test_a_failed_install_leaves_nothing_behind(apps_home):
    def run(command, **_options):
        assert "--require-hashes" in command and "--only-binary" in command
        return types.SimpleNamespace(returncode = 1, stdout = "no network")

    with pytest.raises(apps_install.InstallError, match = "no network"):
        install.install(run)
    assert install.installed() is None
    assert not [n for n in os.listdir(os.path.dirname(install.folder())) if n.startswith(".")]


def test_an_install_for_another_python_is_not_used(apps_home):
    os.makedirs(os.path.join(install.site(), "build123d"))
    manifest = Path(install.folder(), apps_install.MANIFEST)
    manifest.write_text(json.dumps(install._identity()))
    assert install.installed()
    manifest.write_text(json.dumps({**install._identity(), "python": "3.1"}))
    assert install.installed() is None


def test_what_the_tool_refuses(project, tmp_path, apps_home, monkeypatch):
    root = str(Path(project).resolve())
    # What is already drawn comes first, alone; how to write a script is asked for.
    first = service.tool({"action": "guide"}, root)
    assert '"shape": "hook"' in first and "how far the arm comes out" in first
    assert "Polyline" not in first and "extrude" not in first and 'query "own drawing"' in first
    # The tool does not say how to skip it: named there, the second guide was asked for at once.
    assert "own drawing" not in json.dumps(service.TOOL)
    assert service.tool({"action": "guide", "query": "script for a hook"}, root) == first
    script = service.tool({"action": "guide", "query": "own drawing"}, root)
    assert "Units are millimetres" in script and "lying on its side" in script
    assert "not installed" in service.tool({"action": "build", "name": "a", "code": "1"}, root)
    monkeypatch.setattr(install, "installed", lambda: {"ok": True})
    for wrong, words in (
        ({"name": "../..", "code": "1"}, "needs a name"),
        ({"name": "a", "code": "1", "formats": ["exe"]}, "formats can be"),
        ({"name": "a", "code": "1", "bed": [1, 2]}, "bed is"),
        ({"name": "nothing-saved"}, "no saved script"),
    ):
        assert words in service.tool({"action": "build", **wrong}, root)
    # Outside Creative Studio it works too, in a folder of its own at the top.
    plain = tmp_path / "plain"
    plain.mkdir()
    assert "already drawn" in service.tool({"action": "guide"}, str(plain))
    assert "script cad-a/a.py" in service.tool({"action": "build", "name": "a"}, str(plain))
    out = Path(root, "assets", "generated")
    out.mkdir(parents = True, exist_ok = True)
    (out / "cad-bad").symlink_to(tmp_path)
    assert "Error" in service.tool({"action": "build", "name": "bad", "code": "1"}, root)


def test_a_ready_shape_is_known_by_its_sizes():
    from core.creative.apps.contract import CapabilityError
    from core.creative.cad import ready

    # As it was asked, live, without the word "shelf".
    bracket = {
        "depth": 180,
        "width": 40,
        "thickness": 10,
        "back": 10,
        "above": 110,
        "below": 80,
        "holes": 2,
        "screw": 4,
    }
    assert ready.script(bracket) == ready.script({"shape": "shelf", **bracket})
    assert ready.script({**bracket, "shape": "bracket"}) == ready.script(
        {"shape": "shelf", **bracket}
    )
    assert ready.script({"outside": 20, "inside": 8}) == ready.script(
        {"shape": "ring", "outside": 20, "inside": 8}
    )
    # Two shapes have these, or none does.
    for unclear in (
        {"width": 40, "back": 6, "screw": 4},
        {"depth": 100, "tip": 5},
        {},
        {"shape": "bracket"},
        None,
    ):
        with pytest.raises(CapabilityError, match = "ready needs a shape"):
            ready.script(unclear)


def test_it_counts_as_writing_and_asks_as_python_does():
    """The owner decided on 30 December that a new file in the working folder does not ask in "Approve for me"."""
    from core.creative import changes
    from state.tool_policy import needs_tool_confirmation

    def asks(mode, code):
        return needs_tool_confirmation(
            confirm_tool_calls = True,
            bypass_permissions = False,
            permission_mode = mode,
            name = "creative_cad",
            arguments = {"action": "build", "name": "a", "code": code},
        )

    assert asks("ask", "import os") and not asks("auto", "import os")
    assert asks("auto", "import os\nos.remove('../original.step')")
    assert "creative_cad" in changes.WRITING_TOOLS


GUIDE_LINES = {
    "align": "parts={'a':Cylinder(radius=10,height=30,align=(Align.CENTER,Align.CENTER,Align.MIN))}",
    "holes": "parts={'a':Box(60,40,5)-[Pos(x,0,0)*Cylinder(1.7,5) for x in (-20,20)]}",
    "screws": "s=Box(120,8,60)\ns-=[Plane((x,4,20),z_dir=(0,1,0))*CounterSinkHole(2.2,4.4,depth=8) for x in (-40,40)]\ns-=Plane((0,4,0),z_dir=(0,1,0))*CounterBoreHole(2.2,4,3,depth=8)\nparts={'a':s}",
    "bracket": "s=extrude(make_face(Polyline((0,0),(120,0),(120,10),(50,10),(10,50),(10,70),(0,70),(0,0))),80)\ns-=[Plane((10,60,z),z_dir=(1,0,0))*CounterSinkHole(2.2,4.4,depth=10) for z in (20,60)]\nparts={'a':s}",
    "solids": "parts={'a':Cone(10,5,20),'b':Sphere(8),'c':Torus(20,4),'d':mirror(Pos(20,0,0)*Box(5,5,5),about=Plane.YZ)}",
    "extrude": "parts={'a':extrude(Rectangle(40,20)-Circle(5),10),'b':extrude(Rectangle(40,20),10,taper=5)}",
    "revolve": "parts={'a':revolve(Pos(20,0,0)*Circle(4),Axis.Y)}",
    "loft": "parts={'a':loft([Plane.XY*Circle(20),Plane.XY.offset(30)*Rectangle(15,15)])}",
    "sweep": "path=Spline((0,0,0),(20,0,20),(40,0,20))\nparts={'a':sweep(Plane(path@0,z_dir=path%0)*Circle(3),path=path)}",
    "outline": "parts={'a':extrude(make_face(Polyline((0,0),(40,0),(20,30),(0,0))),5),'b':extrude(RectangleRounded(40,20,4),3),'c':extrude(RegularPolygon(10,6),3),'d':extrude(SlotOverall(30,8),3),'e':extrude(Ellipse(20,10),3)}",
    "text": "parts={'a':Box(60,20,3)+Pos(0,0,1.5)*extrude(Text('ABC',font_size=12),1)}",
    "lettering": "s=Box(60,20,3)\nunder=Plane(s.faces().sort_by(Axis.Z)[0])\ns-=extrude(under*Text('ABC',font_size=12),-1)\nparts={'a':s}",
    "finish": "s=Box(40,30,20)\ns=fillet(s.edges().filter_by(Axis.Z),3)\ns=chamfer(s.faces().sort_by(Axis.Z)[-1].edges(),1)\nparts={'a':s}",
    "hollow": "s=Box(40,30,20)\ns=offset(s,-2,openings=s.faces().sort_by(Axis.Z)[-1])\nparts={'a':s}",
    "on a face": "s=Box(40,30,20)\ns-=Plane(s.faces().sort_by(Axis.X)[-1])*Pos(0,0,-5)*Cylinder(2,10)\nparts={'a':s}",
    "repeats": "p=Box(80,60,4)\np-=[l*Cylinder(2,4) for l in GridLocations(20,20,3,2)]\np-=[l*Cylinder(1,4) for l in PolarLocations(25,6)]\nparts={'a':p}",
    "builder": "with BuildPart() as p:\n    Box(20,20,5)\n    Hole(3)\nresult=p.part",
    "fastener": "from bd_warehouse.fastener import SocketHeadCapScrew, HexNut\nparts={'a':SocketHeadCapScrew('M3-0.5',length=10)}",
    "gear": "from bd_warehouse.gear import SpurGear\nparts={'a':SpurGear(module=1,tooth_count=20,pressure_angle=20,thickness=6)}",
    "thread": "from bd_warehouse.thread import IsoThread\nt=IsoThread(major_diameter=8,pitch=1.25,length=10,external=True,end_finishes=('fade','fade'))\nparts={'a':Cylinder(t.min_radius,10,align=(Align.CENTER,Align.CENTER,Align.MIN))+t}",
}


@needs_cad
@pytest.mark.parametrize("line", sorted(GUIDE_LINES))
def test_what_the_guide_teaches_works(cad, line):
    made = cad("guide", GUIDE_LINES[line])
    assert made["ok"], made
    assert not made["problems"], made
    for part in made["parts"]:
        assert part["volume_cm3"] > 0
        for name in part["files"]:
            assert Path(cad.root, service.OUTPUT + "guide", name).stat().st_size > 100


@needs_cad
def test_a_model_is_changed_through_its_script_and_mistakes_are_explained(cad):
    first = cad("box", "side = 20\nparts = {'cube': Box(side, side, side)}", formats = ["stl"])
    assert first["parts"][0]["size_mm"] == [20, 20, 20] and "view_image" in first["next"]
    script = Path(cad.root, first["script"])
    from core.inference.tools import _MAX_SANDBOX_PATH_SEGMENTS

    for name in [
        *first["files"],
        first["preview"],
        first["script"],
    ]:  # else the chat cannot open it
        assert len(name.split("/")) <= _MAX_SANDBOX_PATH_SEGMENTS
    script.write_text(script.read_text().replace("side = 20", "side = 30"))
    assert cad("box", formats = ["stl"])["parts"][0]["size_mm"] == [30, 30, 30]
    wrong = cad("box", "a = Box(10, 10, 10)\nb = fillet(a.edges(), 9)\n")
    assert not wrong["ok"] and wrong["error"].startswith("line 2:") and "edit_file" in wrong["next"]
    assert "no shape" in cad("box", "x = 1")["error"]


@needs_cad
def test_the_checks_find_what_would_fail_on_a_printer(cad):
    made = cad(
        "long", "parts={'bar': Box(300, 20, 5), 'tall': Box(5, 5, 240)}", bed = [220, 220, 250]
    )
    assert any("bar: does not fit the bed in any" in p for p in made["problems"]), made
    assert not any(p.startswith("tall") for p in made["problems"])
    thin = cad("thin", "parts={'t': Box(40,40,20) - Pos(0,0,2)*Box(39,39,20)}")
    assert any("0.50 mm" in w for w in thin["warnings"]), thin
    table = cad("table", "parts={'t': Pos(0,0,20)*Box(60,60,4) + Pos(0,0,9)*Cylinder(4,18)}")
    assert any("hangs over" in w for w in table["warnings"]), table
    crash = cad("crash", "a=Box(10,10,10)\nparts={'a':a}\nassembly={'a':a,'b':Pos(8,0,0)*a}")
    assert any("overlap by 200" in p for p in crash["problems"]), crash


@needs_cad
def test_drawings_flat_shapes_and_existing_files(cad):
    plate = "parts={'plate': Box(60,40,5) - [Pos(x,0,0)*Cylinder(3,5) for x in (-20,20)]}"
    drawn = cad("plate", plate, formats = ["svg", "dxf", "3mf", "glb", "stl", "step"])
    assert len(drawn["files"]) == 6 and not drawn["problems"], drawn
    out = Path(cad.root, service.OUTPUT + "plate")
    assert (out / "plate-drawing.svg").read_text().count("<path") > 10
    flat = cad("gasket", "parts={'gasket': Circle(30) - Circle(20)}")
    assert {Path(f).suffix for f in flat["files"]} == {".svg", ".dxf"}
    assert flat["parts"][0]["area_mm2"] == pytest.approx(1570.8, abs = 1)
    source = Path(cad.root, "assets", "source")
    source.mkdir(parents = True, exist_ok = True)
    for name in ("plate.stl", "plate.step"):
        shutil.copy(out / name, source / name)
    for code in (
        "s = import_step('assets/source/plate.step')",
        "s = Mesher().read('assets/source/plate.stl')[0]",
    ):
        again = cad("again", code + "\nparts = {'p': s - Cylinder(5, 10)}")
        assert again["ok"] and again["parts"][0]["volume_cm3"] < 11.8, again


@needs_cad
def test_the_script_is_confined(cad):
    code = (
        "import socket\n"
        "try:\n    open('assets/source/new.txt', 'w'); print('WROTE')\n"
        "except OSError: print('kept')\n"
        "try:\n    socket.create_connection(('1.1.1.1', 53), 2); print('ONLINE')\n"
        "except OSError: print('offline')\n"
        "parts = {'a': Box(1, 1, 1)}\n"
    )
    Path(cad.root, "assets", "source").mkdir(parents = True, exist_ok = True)
    assert cad("safe", code)["printed"].split() == ["kept", "offline"]


@needs_cad
def test_the_reference_knows_functions_and_hardware_sizes(cad):
    answer = json.loads(
        service.tool({"action": "reference", "query": "SocketHeadCapScrew"}, cad.root)
    )
    screw = answer["found"][0]
    assert "size" in screw["call"] and any("M3" in s for v in screw["sizes"].values() for s in v)
    with pytest.raises(CapabilityError):
        service.run("reference", cad.root, {})


def test_an_ordinary_chat_about_something_to_print_is_given_it(tmp_path, monkeypatch):
    def offered(text):
        return [
            t["function"]["name"] for t in service.offered(lambda about: about(text), str(tmp_path))
        ]

    monkeypatch.setattr(install, "installed", lambda: {"ok": True})
    for asked in (
        "Mi serve un supporto da stampare in 3D per appendere al muro un router",
        "fammi un ingranaggio per la stampante 3D",
        "can you 3D print a hook for my bike?",
        "vorrei un file STL di una scatola con coperchio",
        "una staffa in PETG",
        "ein Halter für den 3D-Druck",
        "un pannello per il taglio laser",
    ):
        assert offered(asked) == ["creative_cad"], asked
    for other in (
        "stampa il documento in A4",
        "vorrei un gioco in 3D con modelli 3D",
        "a three.js page with a 3d model",
        "explain the next step",
        "quanto costa tenere acceso il computer?",
    ):
        assert offered(other) == [], other
    # It stays for the changes that follow.
    (tmp_path / "cad-hook").mkdir()
    assert offered("rendilo più lungo di un centimetro") == ["creative_cad"]
    monkeypatch.setattr(install, "installed", lambda: None)
    assert offered("un gancio da stampare in 3D") == []


def test_it_is_told_apart_from_the_suite():
    from routes.inference import _build_tool_action_nudge

    terminal = {"type": "function", "function": {"name": "terminal"}}
    suite = {"type": "function", "function": {"name": "creative_suite"}}
    model = "unsloth/Qwen4-35B-A3B-GGUF"
    alone = _build_tool_action_nudge(tools = [terminal, service.TOOL], model_name = model)
    assert "not with a mesh written in Python" in alone and "Creative Studio project" not in alone
    both = _build_tool_action_nudge(tools = [terminal, suite, service.TOOL], model_name = model)
    assert "not with a mesh" not in both and "Creative Studio project" in both


@needs_cad
def test_a_bracket_is_built_in_an_ordinary_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("GANJALF_APPS_HOME", HOME)
    script = "plate=Box(80,80,6)-[Pos(x,0,0)*Cylinder(2.25,6) for x in (-20,20)]\nparts={'bracket':plate}"
    said = service.tool({"action": "build", "name": "bracket", "code": script}, str(tmp_path))
    answer = json.loads(said)
    assert answer["ok"] and "cad-bracket/bracket.stl" in answer["files"]
    assert Path(tmp_path, "cad-bracket", "bracket.py").read_text() == script
    assert "no hook" in answer["next"]


@needs_cad
def test_the_ready_shapes_build_with_nothing_to_warn_about(cad):
    from core.creative.cad import ready
    for shape in ready.SHAPES:
        made = cad(f"ready-{shape}", ready = {"shape": shape})
        assert made["ok"] and not made["problems"] and not made["warnings"], (shape, made)
        assert made["about"] and made["parts"][0]["part"] == shape


def test_what_goes_behind_a_lip_is_told_in_mm():
    """A flower box 180 mm deep for arms of 150 with a lip in front: it could not go in."""
    from core.creative.cad import ready

    sizes = {"shape": "shelf", "depth": 150, "back": 12, "thickness": 10, "width": 50, "screw": 6}
    _, about = ready.script({**sizes, "above": 45, "lip": 15})
    assert "Between the wall plate and the lip there are 128 mm" in about
    # Told only that it did not fit, the model wrote a script of its own, and it broke.
    assert "depth = that depth + 24" in about
    longer = ready.script({**sizes, "depth": 180 + 24, "above": 45, "lip": 15})[1]
    assert "there are 182 mm" in longer
    assert "lip there are" not in ready.script({**sizes, "above": 45})[1]
