# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M3: the desktop bridge. The server and the device program are the real ones
over a real connection (tests/test_ganjalf_devices.py's harness); the app on the "desktop" is a small
stand-in that speaks FilmCraft's control protocol and checks its key, or FilmCraft itself in a virtual
display where GANJALF_TEST_FILMCRAFT_ARCHIVE and Xvfb are there.

Unsigned or replayed link messages are refused by the link itself, for every order kind:
tests/test_ganjalf_devices.py (test_a_request_that_is_forged_or_played_again_is_refused,
test_the_device_believes_only_the_ganjalf_it_was_paired_with).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_ganjalf_devices import Laptop, _until, quick, server  # noqa: E402,F401

from core.creative import assets, layout, otio, protect  # noqa: E402
from core.creative.apps import contract, service  # noqa: E402
from core.creative.apps.desktop import FilmCraftDesktop, describe  # noqa: E402
from core.devices import ganjalf_device as program, links  # noqa: E402
from storage import creative_db, studio_db  # noqa: E402
from utils.account_context import AccountContext, bind_account, reset_account  # noqa: E402

PROJECT = "creative-desktop-p1"
ARCHIVE = os.environ.get("GANJALF_TEST_FILMCRAFT_ARCHIVE", "")

STAND_IN = textwrap.dedent('''\
    """A stand-in for FilmCraft's window: its control protocol, its key, a log of what it was asked."""
    import json, os, socket, sys

    args = sys.argv[1:]
    port = int(args[args.index("--control") + 1])
    project = args[-1] if args[-1].endswith(".fcproj") else ""
    token = os.environ["FILMCRAFT_CONTROL_TOKEN"]
    log = os.environ["STAND_IN_LOG"]
    state = {"path": project, "clips": 0, "titles": []}
    PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d4944415478da63f8cf"
                        "c0f01f00050001ffa7d0ba7f0000000049454e44ae426082")

    def answer(method, params):
        if method == "ui.inspect":
            return {"control": {"listening": True, "port": port}}
        if method == "ui.screenshot":
            big = os.path.exists(log + ".big")  # a large screen
            open(params["path"], "wb").write(PNG + (b"\\0" * (21 * 1024 * 1024) if big else b""))
            return {"path": params["path"]}
        if method == "app.quit":
            raise SystemExit
        if method != "engine.execute":
            raise ValueError("unknown method")
        command, p = params["command"], params.get("params") or {}
        with open(log, "a") as handle:
            handle.write(json.dumps({"command": command, "params": p}) + "\\n")
        if command == "project.inspect":
            return {"path": state["path"], "dirty": False}
        if command == "file.import":
            state["clips"] = 3
            return {"documents": [{"offlineMedia": []}]}
        if command == "sequence.inspect":
            items = [{"clip": 10 + i, "start": i * 254016000000, "startFrame": i * 30, "durationFrames": 30}
                     for i in range(state["clips"])]
            return {"video": [{"items": items}], "settings": {"width": 640, "height": 360,
                                                              "frame_rate": {"num": 30, "den": 1}}}
        if command in ("file.saveAs", "file.save"):
            state["path"] = p.get("path") or state["path"]
            open(state["path"], "w").write(json.dumps({"clips": state["clips"], "titles": state["titles"]}))
            return {"path": state["path"]}
        if command == "graphics.newText":
            state["titles"].append(p["text"])
            return {"clip": 99}
        if command == "file.exportFrame" and p.get("target") not in ("source", "program"):
            raise ValueError("target must be source or program")
        if command in ("file.exportFrame", "file.exportMedia", "file.exportOtio"):
            open(p["path"], "wb").write(PNG)
            return {"path": p["path"]}
        return {}

    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", port))
    server.listen(16)
    while True:
        conn, _ = server.accept()
        with conn, conn.makefile("rw") as stream:
            request = json.loads(stream.readline())
            if request.get("token") != token:
                stream.write(json.dumps({"ok": False, "error": "control authentication failed"}) + "\\n")
                continue
            try:
                result = answer(request["method"], request.get("params") or {})
                stream.write(json.dumps({"id": request.get("id"), "ok": True, "result": result}) + "\\n")
            except SystemExit:
                stream.write(json.dumps({"ok": True, "result": {}}) + "\\n")
                stream.flush()
                break
            except Exception as exc:
                stream.write(json.dumps({"ok": False, "error": str(exc)}) + "\\n")
''')


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def owner():
    """The device harness pairs under the owner account; the adapter checks the link is the caller's."""
    from auth.storage import ensure_default_admin

    ensure_default_admin()
    yield


@pytest.fixture
def desktop(server, tmp_path, monkeypatch, owner):  # noqa: F811
    """A laptop with the device program, a creative project in one of its allowed folders (the same
    machine: Ganjalf's project folder is the desktop's), and a stand-in FilmCraft."""
    stand_in = tmp_path / "filmcraft"
    stand_in.write_text(f"#!{sys.executable}\n" + STAND_IN)
    stand_in.chmod(0o755)
    log = tmp_path / "asked.jsonl"
    monkeypatch.setenv("STAND_IN_LOG", str(log))
    laptop = Laptop(server, tmp_path / "laptop")
    laptop.connect()
    root = laptop.root / "promo"
    root.mkdir()
    with studio_db.get_connection() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO chat_projects (id, name, created_at, updated_at) VALUES (?, ?, 1, 1)",
            (PROJECT, PROJECT),
        )
        conn.commit()
    doc, sha, _ = layout.init(str(root), "Promo")
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"original")
    assets.import_files(str(root), doc, [str(clip)])
    layout.write(str(root), doc, expect = sha)
    creative_db.register(PROJECT, os.path.realpath(root))
    protect.forget_cache()
    raw = {
        "output": "renders/main.mp4",
        "size": "640x360",
        "fps": 30,
        "clips": [{"file": "assets/source/a.mp4", "end": 2, "text": "Hello"}],
    }
    otio.write(str(root / "timeline" / "main.otio"), otio.from_media(raw, {}))
    (link_root,) = links.live(laptop.id).roots
    creative_db.set_desktop(PROJECT, laptop.id, link_root["id"], "promo")
    port = _free_port()
    yield {"laptop": laptop, "root": root, "stand_in": stand_in, "log": log, "port": port}
    with __import__("contextlib").suppress(Exception):
        FilmCraftDesktop(str(root), PROJECT).stop()
    laptop.stop()
    with studio_db.get_connection() as conn:
        for table in ("creative_desktop", "creative_snapshots", "creative_projects"):
            conn.execute(f"DELETE FROM {table} WHERE project_id = ?", (PROJECT,))
        conn.commit()
    protect.forget_cache()


def _bridge(
    desktop,
    program_path = None,
    port = None,
):
    """``bridge on filmcraft`` on the laptop; program_path False leaves the program for it to find."""
    laptop = desktop["laptop"]
    named = [] if program_path is False else ["--program", str(program_path or desktop["stand_in"])]
    done = laptop.run("bridge", "on", "filmcraft", *named, "--port", str(port or desktop["port"]))
    assert done.returncode == 0, done.stdout + done.stderr
    _until(lambda: "filmcraft" in (links.live(laptop.id) or type("x", (), {"bridge": []})).bridge)


def _asked(desktop) -> list[dict]:
    path = desktop["log"]
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _raw(desktop, **order):
    """An order straight to the device, past the server's own checks: what the device alone allows."""
    link = links.live(desktop["laptop"].id)
    place = creative_db.desktop(PROJECT)
    return link.ask(
        {
            "do": "app",
            "app": "filmcraft",
            "root": place["root"],
            "folder": place["folder"],
            **order,
        },
        seconds = 60,
    )


# --- off by default --------------------------------------------------------------------------------


def test_the_bridge_is_off_until_the_user_turns_it_on_there(desktop):
    assert describe(PROJECT)["ready"] is False
    adapter = FilmCraftDesktop(str(desktop["root"]), PROJECT)
    with pytest.raises(contract.CapabilityError, match = "bridge for filmcraft is off"):
        adapter.start(None)
    # Even past the server's check, the device itself refuses.
    with pytest.raises(links.DeviceError, match = "off on this device"):
        _raw(desktop, method = "app.start")
    _bridge(desktop)
    assert describe(PROJECT)["ready"] is True
    desktop["laptop"].run("bridge", "off", "filmcraft")
    _until(lambda: not links.live(desktop["laptop"].id).bridge)
    with pytest.raises(links.DeviceError, match = "off on this device"):
        _raw(desktop, method = "app.status")


def test_only_the_app_turned_on_and_only_its_safe_methods(desktop):
    _bridge(desktop)
    with pytest.raises(links.DeviceError, match = "does not know the app"):
        _raw(desktop, method = "app.status", app = "blender")
    FilmCraftDesktop(str(desktop["root"]), PROJECT).start(None)
    for order, words in [
        ({"method": "ui.click", "params": {"id": "menu.file.exportMedia"}}, "does not pass"),
        ({"method": "ui.type", "params": {"text": "x"}}, "does not pass"),
        (
            {"method": "engine.execute", "command": "shell.run", "params": {}},
            "not a command the bridge knows",
        ),
        (
            {"method": "engine.execute", "command": "prefs.reset", "params": {}},
            "needs your confirmation",
        ),
        (
            {
                "method": "engine.execute",
                "command": "file.saveAs",
                "params": {"path": "../outside.fcproj"},
            },
            "leaves the folder",
        ),
        (
            {
                "method": "engine.execute",
                "command": "file.saveAs",
                "params": {"path": "/tmp/outside.fcproj"},
            },
            "must be relative",
        ),
        (
            {
                "method": "engine.execute",
                "command": "file.exportMedia",
                "params": {"path": "assets/source/a.mp4"},
            },
            "originals",
        ),
        (
            {
                "method": "engine.execute",
                "command": "graphics.set",
                "params": {"props": {"image": "/etc/passwd"}},
            },
            "outside the project",
        ),
    ]:
        with pytest.raises(links.DeviceError, match = words):
            _raw(desktop, **order)
    assert not [a for a in _asked(desktop) if a["command"] not in ("project.inspect",)]
    assert (desktop["root"] / "assets" / "source" / "a.mp4").read_bytes() == b"original"


def test_an_order_carried_out_once_is_not_carried_out_again(tmp_path, monkeypatch):
    monkeypatch.setenv("GANJALF_DEVICE_HOME", str(tmp_path / "data"))
    config = program.Config()
    config.values["bridge"] = {"filmcraft": {"on": True, "program": "", "port": 9}}
    bridge = program.Bridge(config, program.Journal())
    order = {"id": "abc", "app": "filmcraft", "method": "app.status"}
    bridge.order(dict(order), str(tmp_path))
    with pytest.raises(program.Refused, match = "already carried out"):
        bridge.order(dict(order), str(tmp_path))


# --- the whole way -------------------------------------------------------------------------------


def test_the_same_capabilities_through_the_bridge(desktop):
    _bridge(desktop)
    root = desktop["root"]
    adapter = FilmCraftDesktop(str(root), PROJECT)
    assert adapter.start(None)["started"]
    run = lambda capability, params: service.run(
        capability, params, str(root), app = "filmcraft-desktop"
    )  # noqa: E731
    imported = run("timeline.import_otio", {})
    assert imported.ok, imported.error
    assert run("timeline.edit", {"ops": [{"op": "title", "clip": 2, "text": "End"}]}).ok
    assert run("frame.render", {"seconds": 1, "out": "qc/f.png"}).ok
    assert run("media.export", {"out": "renders/d.mp4"}).ok
    shot = run("app.screenshot", {"out": "qc/window.png"})
    assert shot.ok and (root / "qc" / "window.png").read_bytes()[:4] == b"\x89PNG"
    # A screenshot larger than the link carries stays in the project, which Ganjalf sees here.
    Path(str(desktop["log"]) + ".big").write_text("")
    big = run("app.screenshot", {"out": "qc/big.png"})
    assert big.ok and big.details["bytes"] > 21 * 1024 * 1024, big.error
    state = run("app.state", {})
    assert state.ok and state.details["open"] == "main.fcproj" and state.details["running"]
    asked = _asked(desktop)
    saved = [a["params"]["path"] for a in asked if a["command"] == "file.saveAs"]
    # Paths arrive as the desktop's own, inside the project's folder there.
    assert saved and all(p == str(root / "apps" / "filmcraft" / "main.fcproj") for p in saved)
    assert {a["command"] for a in asked} >= {
        "file.import",
        "sequence.settings",
        "clip.fitToFrame",
        "graphics.newText",
        "graphics.set",
        "file.exportFrame",
        "file.exportMedia",
    }
    assert json.loads((root / "apps" / "filmcraft" / "main.fcproj").read_text())["titles"] == [
        "Hello",
        "End",
    ]
    refused = run("media.export", {"out": "assets/source/x.mp4"})
    assert not refused.ok and "original" in refused.error
    assert adapter.stop()["stopped"]
    assert not run("app.state", {}).ok


def test_a_desktop_folder_that_is_not_this_project_is_refused(desktop):
    _bridge(desktop)
    doc = json.loads((desktop["root"] / "creative.json").read_text())
    # Ganjalf's copy and the desktop's are the same file here; a different one is simulated.
    adapter = FilmCraftDesktop(str(desktop["root"]), PROJECT)
    monkey = adapter.status
    adapter.status = lambda: {**monkey(), "creativeSha256": "0" * 64}
    with pytest.raises(contract.CapabilityError, match = "does not hold this project"):
        adapter.start(None)
    assert doc["title"] == "Promo"


# --- FilmCraft itself, in a virtual display ------------------------------------------------------


def _xvfb():
    if shutil.which("Xvfb") is None:
        return None
    display = ":%d" % (90 + os.getpid() % 9)
    proc = subprocess.Popen(
        ["Xvfb", display, "-screen", "0", "1600x1000x24"],
        stdout = subprocess.DEVNULL,
        stderr = subprocess.DEVNULL,
    )
    time.sleep(1.5)
    return proc, display


@pytest.mark.skipif(
    not (os.path.isfile(ARCHIVE) and shutil.which("Xvfb") and sys.platform == "linux"),
    reason = "needs GANJALF_TEST_FILMCRAFT_ARCHIVE and Xvfb",
)
def test_filmcraft_on_the_desktop_shows_the_clip_and_the_project_moves_to_headless_and_back(
    desktop, tmp_path, monkeypatch
):
    """Acceptance 1 (Linux): an agent's import shows in the window's screenshot. Completion: the same
    project goes from the window to headless and back by the saved file."""
    from core.creative.apps import install, registry

    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg for a real clip")
    monkeypatch.setenv("GANJALF_APPS_HOME", str(tmp_path / "apps"))
    install.install("filmcraft", archive = ARCHIVE)
    root = desktop["root"]
    original = root / "assets" / "source" / "a.mp4"
    os.chmod(original, 0o644)
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=640x360:r=30:d=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "mp4",
            str(original),
        ],
        check = True,
    )
    doc, sha, _ = layout.read(str(root))
    doc["assets"][0].update(
        sha256 = assets.sha256_of(str(original)),
        bytes = original.stat().st_size,
        mtime_ns = original.stat().st_mtime_ns,
    )
    layout.write(str(root), doc, expect = sha)
    xvfb = _xvfb()
    monkeypatch.setenv("DISPLAY", xvfb[1])
    monkeypatch.setenv("HOME", str(tmp_path / "desk-home"))
    desktop["laptop"].stop()
    desktop["laptop"].start()  # the program starts FilmCraft with this display
    try:
        _bridge(desktop, program_path = False)  # found where Ganjalf installed it
        adapter = FilmCraftDesktop(str(root), PROJECT)
        adapter.start(None)
        run = lambda capability, params: service.run(
            capability, params, str(root), app = "filmcraft-desktop"
        )  # noqa: E731
        imported = run("timeline.import_otio", {})
        assert imported.ok, imported.error
        shot = run("app.screenshot", {"out": "qc/window.png"})
        assert shot.ok and (root / "qc" / "window.png").stat().st_size > 10_000
        frame = run("frame.render", {"seconds": 1, "out": "qc/frame.png"})
        assert frame.ok and (root / "qc" / "frame.png").stat().st_size > 1000, frame.error
        state = run("app.state", {})
        assert state.details["open"] == "main.fcproj" and state.details["dirty"] is False
        adapter.stop()
        found = registry.apps(fresh = True)
        headless = service.run(
            "timeline.edit",
            {"ops": [{"op": "title", "clip": 0, "text": "Headless"}]},
            str(root),
            app = "filmcraft",
            found = found,
        )
        assert headless.ok, headless.error
        assert adapter.start("apps/filmcraft/main.fcproj")["started"]
        assert run("app.state", {}).details["open"] == "main.fcproj"
        assert run("media.export", {"out": "renders/desk.mp4"}).ok
        assert (root / "renders" / "desk.mp4").stat().st_size > 1000
        adapter.stop()
        doc, _, _ = layout.read(str(root))
        assert assets.verify(str(root), doc)["changed"] == []
    finally:
        xvfb[0].terminate()


# --- the API -------------------------------------------------------------------------------------


def test_the_api_links_only_an_allowed_folder_of_a_connected_device(desktop, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import authenticated_via_api_key, get_current_subject
    from routes import creative as creative_routes

    monkeypatch.setattr(
        creative_routes, "_workdir", lambda project_id: os.path.realpath(desktop["root"])
    )
    app = FastAPI()
    app.include_router(creative_routes.router, prefix = "/api/creative")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    http = TestClient(app)
    base = f"/api/creative/projects/{PROJECT}/desktop"
    place = creative_db.desktop(PROJECT)
    assert http.get(base).json()["linked"] is True
    assert http.put(base, json = {"device": None}).json() == {"linked": False}
    assert (
        http.put(
            base, json = {"device": "nobody", "root": place["root"], "folder": "promo"}
        ).status_code
        == 409
    )
    assert (
        http.put(
            base, json = {"device": place["device"], "root": "r9", "folder": "promo"}
        ).status_code
        == 422
    )
    assert (
        http.put(
            base, json = {"device": place["device"], "root": place["root"], "folder": "../x"}
        ).status_code
        == 422
    )
    assert http.post(base + "/start", json = {}).status_code == 409  # not linked
    linked = http.put(
        base, json = {"device": place["device"], "root": place["root"], "folder": "promo"}
    ).json()
    assert linked["online"] is True and linked["ready"] is False
    refused = http.post(base + "/start", json = {})
    assert refused.status_code == 409 and "bridge for filmcraft is off" in refused.json()["detail"]
    _bridge(desktop)
    assert http.get(base).json()["ready"] is True
    assert http.post(base + "/start", json = {"project": "../../x.fcproj"}).status_code == 409
    started = http.post(base + "/start", json = {})
    assert started.status_code == 200 and started.json()["started"], started.text
    assert http.post(base + "/stop").json()["stopped"]
    app.dependency_overrides[authenticated_via_api_key] = lambda: True
    assert http.post(base + "/start", json = {}).status_code == 403
