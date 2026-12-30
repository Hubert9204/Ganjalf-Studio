# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: creative_suite, the agent's way into the Craft apps' own MCP tools.

The real apps run when GANJALF_TEST_CRAFT_ARCHIVES names a folder with one subfolder per app holding
its pinned Linux x86_64 archive.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from core.creative.apps import install, launch, suite  # noqa: E402
from core.creative.apps.contract import CapabilityError  # noqa: E402
from core.inference import os_sandbox  # noqa: E402
from test_ganjalf_creative_apps import (  # noqa: E402,F401 - fixtures
    BWRAP,
    apps_home,
    project,
)

ARCHIVES = os.environ.get("GANJALF_TEST_CRAFT_ARCHIVES", "")
needs_bwrap = pytest.mark.skipif(not BWRAP, reason = "needs bubblewrap")
needs_apps = pytest.mark.skipif(
    not (BWRAP and ARCHIVES and os.path.isdir(ARCHIVES)),
    reason = "needs bubblewrap and GANJALF_TEST_CRAFT_ARCHIVES",
)


def _one(app: str, tool: str, arguments: dict, workdir: str) -> dict:
    return suite.check_steps(app, [{"tool": tool, "arguments": arguments}], workdir)[0][1]


def test_only_the_listed_tools_run(project):
    with pytest.raises(CapabilityError, match = "has no tool"):
        suite.check_steps("vectorcraft", [{"tool": "open_window"}], str(project))
    with pytest.raises(CapabilityError, match = "1 to"):
        suite.check_steps("vectorcraft", [{"tool": "undo"}] * (suite.MAX_STEPS + 1), str(project))
    # Seen live: a wiring diagram of 34 steps was refused twice, four minutes of writing each time.
    assert len(suite.check_steps("vectorcraft", [{"tool": "undo"}] * 40, str(project))) == 40
    with pytest.raises(CapabilityError, match = "each step"):
        suite.check_steps("vectorcraft", [{"tool": "undo", "x": 1}], str(project))


def test_paths_stay_in_the_project_and_writes_in_their_folder(project, tmp_path):
    root = str(Path(project).resolve())
    out = os.path.join(root, *suite.OUTPUT.split("/"))
    source = os.path.join(root, "assets", "source", "a.png")
    Path(source).parent.mkdir(parents = True, exist_ok = True)
    Path(source).write_bytes(b"x")

    assert _one("photocraft", "doc_export", {"path": "card.png"}, root)["path"] == os.path.join(
        out, "card.png"
    )
    assert _one("photocraft", "doc_open", {"path": "assets/source/a.png"}, root)["path"] == source
    kept = _one("designcraft", "render_page", {"page": 0, "path": "menu-p1.png"}, root)
    assert kept["path"] == os.path.join(out, "menu-p1.png")
    for bad in ("../x.png", "/etc/passwd", str(tmp_path / "x.png")):
        with pytest.raises(CapabilityError):
            _one("photocraft", "doc_open", {"path": bad}, root)
    with pytest.raises(CapabilityError, match = "originals"):
        _one("photocraft", "doc_export", {"path": "assets/source/a.png"}, root)
    with pytest.raises(CapabilityError, match = "go under"):
        _one("photocraft", "doc_export", {"path": "assets/other.png"}, root)
    with pytest.raises(CapabilityError):
        _one("photocraft", "command_run", {"id": "x", "params": {"path": "../../x.png"}}, root)


def test_words_that_only_look_like_paths_are_left_alone(project):
    root = str(Path(project).resolve())
    points = {"path": [[0, 0], [1, 1]]}
    assert _one("vectorcraft", "draw_path", points, root) == points
    named = {"id": "select.mask", "params": {"output": "newLayer", "path": "Path 1"}}
    assert _one("photocraft", "command_run", named, root) == named
    nested = {"id": "file.export", "params": {"path": "a.png"}}
    assert _one("photocraft", "command_run", nested, root)["params"]["path"] == os.path.join(
        root, *suite.OUTPUT.split("/"), "a.png"
    )


def test_commands_that_name_the_words_come_first():
    listed = [
        {"id": "view.rulers", "label": "Rulers", "params": "for a new document"},
        {"id": "file.new", "label": "New document"},
    ]
    found = suite._matches({"commands": listed}, "new document")
    assert [c["id"] for c in found["commands"]] == ["file.new", "view.rulers"]


def test_a_sandbox_that_cannot_cut_the_network_refuses(project, monkeypatch):
    cleaned = []

    class Prepared:
        offline = False

        def cleanup(self):
            cleaned.append(True)

    monkeypatch.setattr(os_sandbox, "prepare_tool_launch", lambda plan: Prepared())
    with pytest.raises(os_sandbox.SandboxUnavailableError, match = "without a network"):
        launch.start(["/bin/true"], str(project), app = "photocraft", offline = True)
    assert cleaned


@needs_bwrap
def test_an_offline_launch_has_no_network(project):
    launched = launch.start(
        ["/bin/cat", "/proc/net/dev"], str(project), app = "photocraft", offline = True, timeout = 30
    )
    try:
        out, _ = launched.proc.communicate(timeout = 30)
    finally:
        launched.close()
    text = out if isinstance(out, str) else out.decode()
    names = [line.split(":")[0].strip() for line in text.splitlines()[2:]]
    assert names == ["lo"]


def test_the_suite_tool_asks_first_and_counts_as_writing():
    from core.creative import changes
    from state.tool_policy import needs_tool_confirmation

    for mode in ("ask", "auto"):
        assert needs_tool_confirmation(
            confirm_tool_calls = True,
            bypass_permissions = False,
            permission_mode = mode,
            name = "creative_suite",
            arguments = {"app": "photocraft", "action": "run", "steps": []},
        )
    assert "creative_suite" in changes.WRITING_TOOLS


def test_not_installed_says_who_installs_it(project):
    answer = suite.tool({"app": "vectorcraft", "action": "tools"}, str(project))
    assert answer.startswith("Error:") and "not installed" in answer


def test_a_completion_script_is_not_the_program(tmp_path):
    top = tmp_path / "pack"
    for rel in ("share/bash-completion/completions", "bin"):
        (top / rel).mkdir(parents = True)
        (top / rel / "soundcraft-cli").write_text("x")
    assert install.find_cli("soundcraft", str(top)) == str(top / "bin" / "soundcraft-cli")


@needs_apps
def test_the_three_apps_make_files_through_their_own_tools(project):
    for app in suite.APPS:
        name = install.PINNED[app]["assets"][("linux", "x86_64")][0]
        install.install(app, archive = os.path.join(ARCHIVES, app, name))
    root = str(Path(project).resolve())
    Path(root, "assets", "source").mkdir(parents = True, exist_ok = True)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=2"]
        + [os.path.join(root, "assets", "source", "tone.wav")],
        check = True,
    )

    def run(app, *steps):
        answer = suite.tool(
            {
                "app": app,
                "action": "run",
                "steps": [{"tool": t, "arguments": a} for t, a in steps],
            },
            root,
        )
        assert not answer.startswith("Error"), answer
        return json.loads(answer)["files"]

    assert f"{suite.OUTPUT}/mix.wav" in run(
        "soundcraft",
        ("new_session", {}),
        ("import_audio", {"path": "assets/source/tone.wav"}),
        ("bounce_mix", {"path": "mix.wav"}),
    )
    assert f"{suite.OUTPUT}/card.png" in run(
        "photocraft",
        ("doc_new", {"width": 320, "height": 200}),
        ("doc_export", {"path": "card.png"}),
    )
    assert f"{suite.OUTPUT}/logo.svg" in run(
        "vectorcraft",
        ("draw_shape", {"shape": "ellipse", "x": 8, "y": 8, "width": 64, "height": 64}),
        ("export", {"path": "logo.svg", "format": "svg"}),
    )
    listed = suite.tool({"app": "photocraft", "action": "commands", "query": "gaussian"}, root)
    assert "filter.blur.gaussianBlur" in listed


def test_the_editable_project_gets_a_name_of_its_own():
    steps = [("export", {"path": "/w/assets/generated/suite/logo.svg"})]
    assert suite._project_file("vectorcraft", "", steps) == f"{suite.OUTPUT}/logo.vectorcraft"
    assert suite._project_file("photocraft", "../../My post!.pcraft", []) == (
        f"{suite.OUTPUT}/My post.pcraft"
    )
    assert suite._project_file("soundcraft", "", []).startswith(f"{suite.OUTPUT}/soundcraft-")


@needs_apps
def test_work_is_kept_and_continued_in_a_later_call(project):
    for app in suite.APPS:
        name = install.PINNED[app]["assets"][("linux", "x86_64")][0]
        install.install(app, archive = os.path.join(ARCHIVES, app, name))
    root = str(Path(project).resolve())
    out = Path(root, *suite.OUTPUT.split("/"))
    ellipse = {"shape": "ellipse", "x": 8, "y": 8, "width": 64, "height": 64}

    def run(app, steps, **extra):
        answer = suite.tool({"app": app, "action": "run", "steps": steps, **extra}, root)
        assert not answer.startswith("Error"), answer
        return json.loads(answer)

    first = run("vectorcraft", [{"tool": "draw_shape", "arguments": ellipse}], project = "luna")
    assert first["project"] == f"{suite.OUTPUT}/luna.vectorcraft"
    assert (out / "luna.vectorcraft").stat().st_size > 0
    assert "view_image" in first["check"]
    # the second call finds the first drawing and adds to it, saving over the same project
    second = run(
        "vectorcraft",
        [
            {"tool": "draw_shape", "arguments": {**ellipse, "x": 90}},
            {"tool": "inspect_document"},
        ],
        project = first["project"],
    )
    assert second["project"] == first["project"]
    seen = second["steps"][-1]["result"]
    assert seen.lower().count("ellipse") >= 2, seen

    for app, steps, inspect in (
        (
            "photocraft",
            [{"tool": "doc_new", "arguments": {"width": 64, "height": 48}}],
            "doc_inspect",
        ),
        ("soundcraft", [{"tool": "new_session"}], "inspect_session"),
    ):
        once = run(app, steps, project = "keep")
        assert once["project"], once
        looked = run(app, [{"tool": inspect}], project = once["project"])
        assert looked["project"] == once["project"] and looked["ok"]
        again = run(app, steps, project = once["project"])  # saving over it works
        assert again["project"] == once["project"], again

    broken = suite.tool(
        {
            "app": "vectorcraft",
            "action": "run",
            "project": "luna",
            "steps": [{"tool": "draw_shape", "arguments": {"shape": "ellipse", "cx": 1}}],
        },
        root,
    )
    assert broken.startswith("Error") and "Nothing was changed" in broken
    half = {
        "app": "vectorcraft",
        "action": "run",
        "project": "half",
        "steps": [
            {"tool": "draw_shape", "arguments": ellipse},
            {"tool": "draw_shape", "arguments": {"shape": "ellipse", "cx": 1}},
        ],
    }
    kept = json.loads(suite.tool(half, root).removeprefix("Error: "))
    assert kept["project"] and "Steps 1 to 1 are done" in kept["note"], kept
    after = run("vectorcraft", [{"tool": "inspect_document"}], project = "half")
    assert "no failed" in suite.tool({"app": "photocraft", "action": "fix", "steps": [{}]}, root)
    wrong = {"tool": "draw_shape", "arguments": {"shape": "ellipse", "cx": 1}}
    good = {"tool": "draw_shape", "arguments": {**ellipse, "x": 200}}
    for steps, count in (([wrong, good, good], 2), ([good, wrong, good], 1)):
        call = {"app": "vectorcraft", "action": "run", "project": f"fix{count}", "steps": steps}
        assert "action 'fix'" in suite.tool(call, root)
        answer = suite.tool({"app": "vectorcraft", "action": "fix", "steps": [good]}, root)
        fixed = json.loads(answer)
        assert fixed["project"].endswith(f"fix{count}.vectorcraft")
        assert len(fixed["steps"]) == count + 1, fixed
        look = run("vectorcraft", [{"tool": "inspect_document"}], project = fixed["project"])
        assert look["steps"][0]["result"].count('"kind": "Ellipse"') == 3
        assert "no failed" in suite.tool(
            {"app": "vectorcraft", "action": "fix", "steps": [good]}, root
        )
    assert '"Ellipse"' in after["steps"][0]["result"]
    assert "already there" in after["continued"]  # by its name
    assert "continued" not in second  # by the path an earlier result gave


def test_a_hand_edit_of_an_export_points_to_its_project(project):
    root = str(Path(project).resolve())
    out = suite._output_dir(root)
    (out / "logo.svg").write_text("<svg/>")
    assert suite.export_note(root, f"{suite.OUTPUT}/logo.svg") == ""
    (out / "logo.vectorcraft").write_text("x")
    assert "logo.vectorcraft" in suite.export_note(root, f"{suite.OUTPUT}/logo.svg")
    assert suite.export_note(root, "creative.json") == ""


@needs_apps
def test_the_page_is_fitted_around_the_drawing(project):
    name = install.PINNED["vectorcraft"]["assets"][("linux", "x86_64")][0]
    install.install("vectorcraft", archive = os.path.join(ARCHIVES, "vectorcraft", name))
    root = str(Path(project).resolve())
    shape = {"shape": "ellipse", "x": 100, "y": 50, "width": 80, "height": 40, "stroke": "none"}
    steps = [
        {"tool": "draw_shape", "arguments": shape},
        {"tool": "fit_page", "arguments": {"margin": 10}},
        {"tool": "export", "arguments": {"path": "dot.svg"}},
    ]
    answer = suite.tool({"app": "vectorcraft", "action": "run", "steps": steps}, root)
    assert json.loads(answer)["project"].endswith("dot.vectorcraft")
    text = {"text": "Ciao", "x": 140, "y": 75, "size": 12, "justify": "center"}
    more = [
        {"tool": "add_text", "arguments": text},
        {"tool": "export", "arguments": {"path": "word.svg"}},
        {"tool": "export", "arguments": {"path": "word.png"}},
        {"tool": "export", "arguments": {"path": "white.png", "options": {"background": "white"}}},
    ]
    answer = suite.tool({"app": "vectorcraft", "action": "run", "steps": steps[:2] + more}, root)
    assert not answer.startswith("Error"), answer
    from PIL import Image

    out = Path(root, *suite.OUTPUT.split("/"))
    assert "<text" not in (out / "word.svg").read_text()
    assert Image.open(out / "word.png").convert("RGBA").getpixel((1, 1))[3] == 0
    assert Image.open(out / "white.png").convert("RGBA").getpixel((1, 1)) == (255, 255, 255, 255)
    svg = Path(root, *suite.OUTPUT.split("/"), "dot.svg").read_text()
    assert 'width="100"' in svg and 'height="60"' in svg, svg[:400]
    # Seen live: a box drawn beyond the first 612 points was cut off by the page "fitted" to the drawing.
    far = {"shape": "rectangle", "x": 620, "y": 470, "width": 250, "height": 80, "stroke": "none"}
    steps = [
        {"tool": "draw_shape", "arguments": shape},
        {"tool": "draw_shape", "arguments": far},
        {"tool": "fit_page", "arguments": {"margin": 10}},
    ]
    answer = json.loads(
        suite.tool({"app": "vectorcraft", "action": "run", "project": "far", "steps": steps}, root)
    )
    assert json.loads(answer["steps"][-1]["result"]) == {
        "x": 90,
        "y": 40,
        "width": 790,
        "height": 520,
    }


@pytest.mark.parametrize(
    "pages, art, fitted",
    [
        (1, [(30, 90, 180, 160), (620, 470, 870, 550)], (20, 80, 860, 480)),
        (1, [], None),
        (2, [(30, 90, 180, 160), (620, 470, 870, 550)], (20, 80, 170, 90)),
    ],
)
def test_the_page_is_fitted_to_all_that_is_drawn(pages, art, fitted):
    """The app fits a page to what touches it, and refuses when nothing is drawn."""
    first = {"x": 0, "y": 0, "width": 612, "height": 792}
    boards = [dict(first), *({**first, "x": 5000} for _ in range(pages - 1))]

    class Session:
        def call(
            self,
            name,
            arguments,
            timeout = None,
        ):
            if name == "inspect_document":
                return {"artboards": [dict(b) for b in boards]}, []
            board, params = boards[0], arguments["params"]
            if arguments["id"] == "artboard.setProps":
                board.update({k: v for k, v in params.items() if k != "index"})
                return {}, []
            right, low = board["x"] + board["width"], board["y"] + board["height"]
            on = [
                a
                for a in art
                if a[0] < right and a[2] > board["x"] and a[1] < low and a[3] > board["y"]
            ]
            if not on:
                raise suite.mcp.McpError("no artwork")
            x, y = min(a[0] for a in on), min(a[1] for a in on)
            board.update(
                x = x, y = y, width = max(a[2] for a in on) - x, height = max(a[3] for a in on) - y
            )
            return {}, []

    if fitted is None:
        with pytest.raises(suite.mcp.McpError):
            suite._fit_page(Session(), {"margin": 10})
        assert boards[0] == first
    else:
        suite._fit_page(Session(), {"margin": 10})
        assert tuple(boards[0].values()) == fitted


def test_effectcraft_property_paths_are_not_files(project):
    root = str(Path(project).resolve())
    out = os.path.join(root, *suite.OUTPUT.split("/"))
    prop = {"layer": 1, "path": "text/sourceText", "value": "x"}
    assert _one("effectcraft", "set_property", prop, root) == prop
    generic = {"command": "prop.set", "params": {"path": "transform.opacity"}}
    assert _one("effectcraft", "execute_command", generic, root) == generic
    queue = {"command": "renderQueue.add", "params": {"output": "a.mp4"}}
    assert _one("effectcraft", "execute_command", queue, root)["params"]["output"] == (
        os.path.join(out, "a.mp4")
    )
    with pytest.raises(CapabilityError):
        _one("effectcraft", "execute_command", {"params": {"path": "../../a.mp4"}}, root)


def test_lightcraft_import_cannot_move_files(project):
    root = str(Path(project).resolve())
    with pytest.raises(CapabilityError, match = "does not take mode"):
        _one("lightcraft", "import", {"paths": ["a.jpg"], "mode": "move"}, root)
    with pytest.raises(CapabilityError, match = "needs a path"):
        _one("lightcraft", "export", {}, root)


@needs_apps
def test_motion_layout_and_photo_apps_make_files_and_keep_their_work(project):
    for app in ("effectcraft", "designcraft", "lightcraft"):
        name = install.PINNED[app]["assets"][("linux", "x86_64")][0]
        install.install(app, archive = os.path.join(ARCHIVES, app, name))
        assert suite.probe(app, install.verify(app)["cli"])["tools"]
    root = str(Path(project).resolve())
    photo = Path(root, "assets", "source", "photo.jpg")
    photo.parent.mkdir(parents = True, exist_ok = True)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x480:d=1"]
        + ["-frames:v", "1", str(photo)],
        check = True,
    )
    original = photo.read_bytes()

    def run(app, *steps, **extra):
        calls = [{"tool": t, "arguments": a} for t, a in steps]
        answer = suite.tool({"app": app, "action": "run", "steps": calls, **extra}, root)
        assert not answer.startswith("Error"), answer
        return json.loads(answer)

    comp = {"name": "M", "width": 320, "height": 180, "frameRate": 25, "duration": 1}
    fade = [{"time": 0, "value": 0}, {"time": 0.5, "value": 100}]
    film = run(
        "effectcraft",
        ("execute_command", {"command": "comp.new", "params": comp}),
        ("execute_command", {"command": "layer.newText", "params": {"text": "Ciao"}}),
        ("add_keyframe", {"layer": 1, "path": "transform.opacity", "keys": fade}),
        ("render_video", {"path": "title.mp4"}),
    )
    assert f"{suite.OUTPUT}/title.mp4" in film["files"] and "view_image" in film["check"]
    assert "Ciao" in str(run("effectcraft", ("get_comp", {}), project = film["project"])["steps"])

    from PIL import Image

    big = {"text": "5", "name": "five", "size": 100, "fill": "#ffffff"}
    time = {"layers": ["five"], "in": 0.2, "out": 0.9}
    pop = [{"time": 0, "value": 0}, {"time": 0.5, "value": 100}]
    for extra, middle in (({}, (160, 90)), ({"at": [80, 60]}, (80, 60))):
        shown = run(
            "effectcraft",
            (
                "execute_command",
                {"command": "comp.new", "params": {**comp, "background": "#000000"}},
            ),
            ("execute_command", {"command": "layer.newText", "params": big}),
            ("center_layers", {"layers": ["five"], **extra}),
            ("add_keyframe", {"layer": "five", "path": "transform/opacity", "keys": pop}),
            ("execute_command", {"command": "layer.timing", "params": time}),
            ("get_layer", {"layer": "five", "depth": 1}),
            ("render_preview", {"time": 0.8, "max_side": 0}),
        )
        assert '"in": 0.2' in shown["steps"][-2]["result"], shown["steps"][-2]
        picture = Image.open(os.path.join(root, shown["steps"][-1]["preview"])).convert("L")
        left, top, right, bottom = picture.point(lambda v: 255 * (v > 90)).getbbox()
        assert abs((left + right) / 2 - middle[0]) <= 2, (left, right)
        assert abs((top + bottom) / 2 - middle[1]) <= 2, (top, bottom)

    page = run(
        "designcraft",
        ("new_document", {"width": 400, "height": 300}),
        ("place_image", {"path": "assets/source/photo.jpg", "x": 50, "y": 50, "width": 100}),
        ("execute", {"command": "file.exportPdf", "params": {"path": "flyer.pdf"}}),
    )
    assert f"{suite.OUTPUT}/flyer.pdf" in page["files"] and "view_image" in page["check"]
    assert run("designcraft", ("inspect_document", {}), project = page["project"])["ok"]

    shot = run(
        "lightcraft",
        ("import", {"paths": ["assets/source/photo.jpg"]}),
        ("set_develop", {"values": {"light.exposure": 0.7}}),
        ("export", {"path": "bright.jpg"}),
    )
    assert f"{suite.OUTPUT}/bright.jpg" in shot["files"] and shot["project"] is None
    later = run("lightcraft", ("query_photos", {}))["steps"][0]["result"]
    assert "photo.jpg" in later and '"edited": true' in later, later
    assert photo.read_bytes() == original


def test_a_command_named_as_a_tool_runs_and_the_other_way_round(project):
    root = str(Path(project).resolve())
    for app, runner, key in (
        ("soundcraft", "execute", "command"),
        ("photocraft", "command_run", "id"),
        ("effectcraft", "execute_command", "command"),
    ):
        steps = [{"tool": "track.new", "arguments": {"name": "Voce"}}]
        assert suite.check_steps(app, steps, root) == [
            (runner, {key: "track.new", "params": {"name": "Voce"}})
        ]
    swapped = [
        {"tool": "execute", "arguments": {"command": "new_document", "params": {"width": 9}}},
        {"tool": "execute", "arguments": {"id": "frame.create"}},
    ]
    assert suite.check_steps("designcraft", swapped, root) == [
        ("new_document", {"width": 9}),
        ("execute", {"command": "frame.create", "params": {}}),
    ]
    with pytest.raises(CapabilityError):  # a path in it is still checked
        suite.check_steps(
            "photocraft", [{"tool": "file.save", "arguments": {"path": "../../x.png"}}], root
        )


def test_a_command_of_the_tips_is_known_by_its_last_name(project):
    root = str(Path(project).resolve())
    for name in ("exportPdf", "export_pdf", "file.exportPdf"):
        ((tool, arguments),) = suite.check_steps(
            "designcraft", [{"tool": name, "arguments": {"path": "volantino.pdf"}}], root
        )
        assert tool == "execute" and arguments["command"] == "file.exportPdf"
        assert arguments["params"]["path"] == os.path.join(
            root, *suite.OUTPUT.split("/"), "volantino.pdf"
        )
    # A path outside is refused under any name.
    with pytest.raises(CapabilityError):
        suite.check_steps(
            "designcraft", [{"tool": "exportPdf", "arguments": {"path": "/etc/x.pdf"}}], root
        )
    for app in suite.APPS:
        for told in suite._commands_told(app).values():
            assert not told.endswith((".pdf", ".png", ".wav", ".mp4")), told


def test_a_refused_step_is_corrected_alone_and_nothing_is_lost(project, monkeypatch):
    # Seen live: one wrong name among the steps of a flyer, then "no failed call is waiting", and all of it again.
    root = str(Path(project).resolve())
    ran = []

    class _Session:
        def close(self):
            pass

    def run_steps(app, session, workdir, directory, checked, target, project_name):
        ran.append([name for name, _ in checked])
        return {"app": app, "ok": True, "failed": None, "project": target, "steps": []}

    monkeypatch.setattr(suite, "_cli", lambda app: "")
    monkeypatch.setattr(suite, "open_session", lambda *a, **k: _Session())
    monkeypatch.setattr(suite, "_run_steps", run_steps)
    first = {"tool": "new_document", "arguments": {"width": 595, "height": 842}}
    last = {"tool": "render_page", "arguments": {"page": 1}}
    wrong = {"tool": "print_it", "arguments": {}}
    with pytest.raises(
        CapabilityError, match = "step 2: .*no tool 'print_it'.*Nothing was run.*'fix'"
    ):
        suite.run("designcraft", "run", root, steps = [first, wrong, last], project = "volantino")
    # Wrong again: still nothing is lost.
    with pytest.raises(CapabilityError, match = "step 2"):
        suite.run("designcraft", "fix", root, steps = [wrong])
    assert ran == []
    right = {"tool": "exportPdf", "arguments": {"path": "volantino.pdf"}}
    suite.run("designcraft", "fix", root, steps = [right])
    assert ran == [["new_document", "execute", "render_page"]]
    with pytest.raises(CapabilityError, match = "no failed designcraft call"):
        suite.run("designcraft", "fix", root, steps = [right])


def test_a_search_with_several_words_finds_the_commands_of_each():
    listed = [
        {"id": "mix.volume", "label": "Volume", "params": "{track, db}"},
        {"id": "edit.fades_create", "label": "Create Fades", "params": "{}"},
        {"id": "view.zoom", "label": "Zoom", "params": "volume of nothing"},
    ]
    found = suite._matches(listed, "gain volume fade")["commands"]
    assert [c["id"] for c in found[:2]] == ["mix.volume", "edit.fades_create"]
    assert suite._matches(listed, "")["families"] == {"mix": 1, "edit": 1, "view": 1}


@needs_apps
def test_a_failed_step_says_what_the_command_takes(project):
    root = str(Path(project).resolve())
    for app in suite.APPS:
        name = install.PINNED[app]["assets"][("linux", "x86_64")][0]
        install.install(app, archive = os.path.join(ARCHIVES, app, name))
        runner, key = suite._runner(app)
        steps = [{"tool": runner, "arguments": {key: "file.nothing_like_this", "params": {}}}]
        answer = suite.tool({"app": app, "action": "run", "steps": steps}, root)
        assert "similar ones: " in answer and "file." in answer.split("similar ones")[1], answer
    wrong = {"command": "swatch.create", "params": {"name": "a", "value": "#fff"}}
    steps = [{"tool": "new_document"}, {"tool": "execute", "arguments": wrong}]
    answer = suite.tool({"app": "designcraft", "action": "run", "steps": steps}, root)
    assert "swatch.create takes: " in answer and "color" in answer, answer


@needs_apps
def test_styled_text_and_boxes_on_any_page(project):
    name = install.PINNED["designcraft"]["assets"][("linux", "x86_64")][0]
    install.install("designcraft", archive = os.path.join(ARCHIVES, "designcraft", name))
    root = str(Path(project).resolve())
    lines = [
        {"text": "Città & caffè — più buono", "size": 30, "color": "#aa2211", "bold": True},
        {"text": "Espresso", "right": "€ 1,20", "leader": ".", "size": 12},
        "una riga semplice",
        {"text": "in fondo", "align": "center", "italic": True, "color": "#aa2211"},
    ]
    steps = [
        {
            "tool": "new_document",
            "arguments": {"width": 420, "height": 595, "pages": 3, "margins": [9, 9, 9, 9]},
        },
        {"tool": "box", "arguments": {"page": 3, "rect": [0, 0, 420, 200], "color": "#ffeecc"}},
        {
            "tool": "text_block",
            "arguments": {"page": 3, "rect": [40, 40, 380, 260], "paragraphs": lines},
        },
        {"tool": "text_block", "arguments": {"rect": [40, 40, 90, 50], "paragraphs": lines}},
        {"tool": "render_page", "arguments": {"page": 3}},
    ]
    answer = suite.tool({"app": "designcraft", "action": "run", "steps": steps}, root)
    assert not answer.startswith("Error"), answer
    done = json.loads(answer)["steps"]
    assert "does_not_fit" not in done[2]["result"] and "warnings" not in done[2]["result"], done[2]
    assert "does_not_fit" in done[3]["result"]
    from PIL import Image

    page = Image.open(os.path.join(root, done[4]["preview"])).convert("RGB")
    edge = page.getpixel((page.width // 2, round(page.height * 200 / 595) - 1))
    assert min(edge) > 180, edge  # no outline around a box
    steps = [
        steps[0],
        {"tool": "box", "arguments": {"page": 9, "rect": [0, 0, 9, 9], "color": "#fff000"}},
    ]
    answer = suite.tool({"app": "designcraft", "action": "run", "steps": steps}, root)
    assert "there is no page 9" in answer and "box takes" in answer, answer
    first = {"rect": [40, 40, 380, 90], "page": 2, "paragraphs": ["prima", "seconda"]}
    bad = {"rect": [0, 0, 99, 99], "paragraphs": [{"text": "a", "color": "verde"}]}
    steps = [steps[0], *({"tool": "text_block", "arguments": a} for a in (first, bad))]
    call = {"app": "designcraft", "action": "run", "steps": steps, "project": "again"}
    answer = json.loads(suite.tool(call, root).removeprefix("Error: "))
    block = json.loads(answer["steps"][1]["result"])["id"]
    swap = {"id": block, "paragraphs": [{"text": "nuova", "font": "Georgia"}]}
    steps = [{"tool": "text_block", "arguments": swap}, {"tool": "inspect_document"}]
    answer = json.loads(suite.tool({**call, "steps": steps}, root))
    assert "replacement is fine" in answer["steps"][0]["result"]
    document = answer["steps"][1]["result"]
    over = {"page": 2, "rect": [50, 60, 300, 120], "paragraphs": ["sopra"]}
    crossed = suite.tool({**call, "steps": [{"tool": "text_block", "arguments": over}]}, root)
    assert "overlap by 30 pt" in crossed, crossed
    assert document.count('"<text frame>"') <= 1 and f'"id": {block},' not in document


@needs_apps
def test_a_picture_goes_where_it_is_told_like_a_box(project):
    # Seen live: "unknown argument `page` for `place_image`", and the flyer of a whole call stopped there.
    from PIL import Image

    name = install.PINNED["designcraft"]["assets"][("linux", "x86_64")][0]
    install.install("designcraft", archive = os.path.join(ARCHIVES, "designcraft", name))
    root = str(Path(project).resolve())
    source = Path(root, "assets", "source", "red.png")
    source.parent.mkdir(parents = True, exist_ok = True)
    Image.new("RGB", (100, 200), "#d02020").save(source)
    new = {"tool": "new_document", "arguments": {"width": 400, "height": 600, "pages": 3}}
    path = "assets/source/red.png"
    # A picture twice as high as wide, in a square: 100 to 200 points, in the middle of it.
    for where in (
        {"page": 2, "rect": [50, 100, 250, 300]},
        {"page": 2, "x": 100, "y": 100, "width": 100},
    ):
        steps = [new, {"tool": "place_image", "arguments": {"path": path, **where}}]
        steps.append({"tool": "render_page", "arguments": {"page": 2}})
        answer = suite.tool({"app": "designcraft", "action": "run", "steps": steps}, root)
        assert not answer.startswith("Error"), answer
        page = Image.open(os.path.join(root, json.loads(answer)["steps"][2]["preview"])).convert(
            "RGB"
        )
        k = page.width / 400

        def red(x, y):
            r, g, _ = page.getpixel((round(x * k), round(y * k)))
            return r > 150 and g < 90

        assert red(150, 200) and red(106, 106) and red(194, 294)
        assert not red(90, 200) and not red(210, 200) and not red(150, 90) and not red(150, 310)
    steps = [new, {"tool": "place_image", "arguments": {"path": path, "page": 9}}]
    answer = suite.tool({"app": "designcraft", "action": "run", "steps": steps}, root)
    assert "there is no page 9" in answer, answer


def test_arguments_are_described_with_their_shape():
    schema = {
        "properties": {
            "center": {
                "type": ["array", "null"],
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
            },
            "mode": {"enum": ["area", "onPath"]},
            "color": {
                "anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "number"}}]
            },
            "fit": {"type": ["boolean", "null"], "description": "Place at a centred size."},
        },
        "required": ["mode"],
    }
    assert suite._describe({"name": "a", "inputSchema": schema})["arguments"] == {
        "center": "list of 2 number",
        "mode*": "area|onPath",
        "color": "string or list of number",
        "fit": "boolean",
    }
    full = suite._describe({"name": "a", "inputSchema": schema}, full = True)["arguments"]
    assert full["fit"] == "boolean: Place at a centred size."


def test_the_sound_app_says_it_can_play_written_notes():
    app = suite.APPS["soundcraft"]
    assert "note by note" in app["about"]
    for word in ("midi.new_clip", "midi.note_add", "drum_synth", "960"):
        assert word in app["tips"]


@needs_apps
def test_notes_written_as_the_tips_say_are_the_notes_heard(project):
    name = install.PINNED["soundcraft"]["assets"][("linux", "x86_64")][0]
    install.install("soundcraft", archive = os.path.join(ARCHIVES, "soundcraft", name))
    root = str(Path(project).resolve())
    melody = (72, 76, 79, 84)
    bell = {"osc1_wave": 2, "osc2_wave": 2, "osc_mix": 0, "amp_attack": 1, "amp_sustain": 100}

    def execute(command, **params):
        return {"tool": "execute", "arguments": {"command": command, "params": params}}

    answer = suite.tool(
        {
            "app": "soundcraft",
            "action": "run",
            "project": "campane",
            "steps": [
                {"tool": "new_session", "arguments": {}},
                execute("event.tempo", bpm = 60),
                execute("track.new", kind = "instrument", name = "Campane"),
                *(
                    execute("mix.instrument_param", track = 1, param = k, value = v)
                    for k, v in bell.items()
                ),
                execute("midi.new_clip", track = 1, start = 0, end = 4 * 48000),
                {
                    "tool": "batch",
                    "arguments": {
                        "calls": [
                            {
                                "command": "midi.note_add",
                                "params": {
                                    "clip": 2,
                                    "pitch": pitch,
                                    "start_ticks": beat * 960,
                                    "length_ticks": 900,
                                    "velocity": 100,
                                },
                            }
                            for beat, pitch in enumerate(melody)
                        ]
                    },
                },
                {"tool": "bounce_mix", "arguments": {"path": "campane.wav"}},
            ],
        },
        root,
    )
    assert not answer.startswith("Error"), answer
    assert f"{suite.OUTPUT}/campane.wav" in json.loads(answer)["files"]
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", os.path.join(root, suite.OUTPUT, "campane.wav")]
        + ["-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
        check = True,
        capture_output = True,
    ).stdout
    sound = np.frombuffer(raw, np.float32)
    heard = []
    for beat in range(len(melody)):
        piece = sound[beat * 48000 + 4800 : beat * 48000 + 38400]
        top = np.argmax(np.abs(np.fft.rfft(piece * np.hanning(len(piece))))) * 48000 / len(piece)
        heard.append(round(69 + 12 * np.log2(top / 440)))
    assert tuple(heard) == melody


class _Engine:
    """SoundCraft's answer to engine.plugins, as version 0.21.0 gives it."""

    def call(self, name, arguments, timeout):
        assert (name, arguments["command"]) == ("execute", "engine.plugins")
        ratio = {"id": "ratio", "min": 1.0, "max": 100.0, "default": 4.0, "unit": "Ratio"}
        wave = {
            "id": "osc1_wave",
            "min": 0.0,
            "max": 1.0,
            "default": 0.0,
            "choices": ["Saw", "Sine"],
        }
        return [
            {
                "id": "compressor",
                "name": "Compressor/Limiter",
                "category": "Dynamics",
                "params": [ratio],
            },
            {
                "id": "subtractive_synth",
                "name": "Subtractive Synth",
                "category": "Instrument",
                "instrument": True,
                "params": [wave],
            },
        ], []


def test_an_effect_is_found_though_it_is_not_a_command():
    found = suite._plugins(_Engine(), "compressor")["plugins"]
    assert [item["id"] for item in found] == ["compressor"]
    assert found[0]["use"].startswith("mix.insert")
    assert found[0]["params"] == {"ratio": "1 to 100 Ratio, usually 4"}
    synth = suite._plugins(_Engine(), "synth")["plugins"][0]
    assert (
        synth["use"].startswith("mix.instrument")
        and synth["params"]["osc1_wave"] == "0 Saw, 1 Sine"
    )
    assert suite._plugins(_Engine(), "") == {"plugins": ["compressor", "subtractive_synth"]}
    assert suite._plugins(_Engine(), "marker") == {}


@needs_apps
def test_the_real_app_offers_its_compressor_to_a_search(project):
    name = install.PINNED["soundcraft"]["assets"][("linux", "x86_64")][0]
    install.install("soundcraft", archive = os.path.join(ARCHIVES, "soundcraft", name))
    root = str(Path(project).resolve())
    answer = json.loads(
        suite.tool({"app": "soundcraft", "action": "commands", "query": "compressor"}, root)
    )
    compressor = next(item for item in answer["plugins"] if item["id"] == "compressor")
    assert compressor["params"]
    added = suite.tool(
        {
            "app": "soundcraft",
            "action": "run",
            "steps": [
                {"tool": "new_session", "arguments": {}},
                {"tool": "execute", "arguments": {"command": "track.new", "params": {}}},
                {
                    "tool": "execute",
                    "arguments": {
                        "command": "mix.insert",
                        "params": {"track": 1, "plugin": "compressor"},
                    },
                },
            ],
        },
        root,
    )
    assert not added.startswith("Error"), added
