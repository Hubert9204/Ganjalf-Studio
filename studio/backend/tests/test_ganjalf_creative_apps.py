# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M2 (core/creative/apps): the capability contract, the app registry, the
command classifier, the sandboxed launch with read-only app folders and a revocable GPU grant, the
FilmCraft and FFmpeg adapters, the per-project lock and the creative_app tool.

The tests that run FilmCraft itself need its pinned archive: GANJALF_TEST_FILMCRAFT_ARCHIVE names the
file (filmcraft-0.21.1-linux-x86_64.tar.gz). The ones that run FFmpeg need ffmpeg and ffprobe. Both need
a working bubblewrap. Where any is missing they are skipped and say so.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

import pytest

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from core.creative import assets, layout, otio, protect  # noqa: E402
from core.creative.apps import commands, contract, install, launch, locks, paths, registry, service  # noqa: E402
from core.inference import os_sandbox  # noqa: E402
from core.inference.os_sandbox import SandboxBuildError, ToolLaunchPlan  # noqa: E402
from storage import creative_db, studio_db  # noqa: E402

PROJECT = "creative-apps-p1"
ARCHIVE = os.environ.get("GANJALF_TEST_FILMCRAFT_ARCHIVE", "")


def _bwrap_works() -> bool:
    if sys.platform != "linux" or shutil.which("bwrap") is None:
        return False
    try:
        return (
            subprocess.run(
                ["bwrap", "--ro-bind", "/", "/", "--unshare-user", "true"],
                capture_output = True,
                timeout = 20,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


BWRAP = _bwrap_works()
FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(
    not (BWRAP and FFMPEG), reason = "needs bubblewrap, ffmpeg and ffprobe"
)
needs_filmcraft = pytest.mark.skipif(
    not (BWRAP and FFMPEG and os.path.isfile(ARCHIVE)),
    reason = "needs bubblewrap, ffmpeg and GANJALF_TEST_FILMCRAFT_ARCHIVE",
)


def _clip(path: Path, source: str) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"{source}=s=640x360:r=30:d=4",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check = True,
    )


@pytest.fixture
def apps_home(tmp_path, monkeypatch):
    home = tmp_path / "apps"
    monkeypatch.setenv("GANJALF_APPS_HOME", str(home))
    registry.forget()
    yield home
    registry.forget()
    with studio_db.get_connection() as conn:
        conn.execute("DELETE FROM creative_app_grants")
        conn.execute("DELETE FROM creative_app_grant_log")
        conn.commit()


@pytest.fixture
def project(tmp_path, apps_home):
    root = tmp_path / "promo"
    root.mkdir()
    with studio_db.get_connection() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO chat_projects (id, name, created_at, updated_at) VALUES (?, ?, 1, 1)",
            (PROJECT, PROJECT),
        )
        conn.commit()
    doc, sha, _ = layout.init(str(root), "Promo")
    creative_db.register(PROJECT, os.path.realpath(root))
    protect.forget_cache()
    if FFMPEG:
        source = tmp_path / "in"
        source.mkdir()
        _clip(source / "a.mp4", "testsrc2")
        _clip(source / "b.mp4", "smptebars")
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=orange:s=200x100",
                "-frames:v",
                "1",
                str(source / "logo.png"),
            ],
            check = True,
        )
        assets.import_files(
            str(root), doc, [str(source / n) for n in ("a.mp4", "logo.png", "b.mp4")]
        )
        layout.write(str(root), doc, expect = sha)
        raw = {
            "output": "renders/main.mp4",
            "size": "640x360",
            "fps": 30,
            "clips": [
                {"file": "assets/source/a.mp4", "start": 1, "end": 3, "text": "Ganjalf"},
                {"file": "assets/source/logo.png"},
                {"file": "assets/source/b.mp4", "start": 0, "end": 2},
            ],
        }
        otio.write(str(root / "timeline" / "main.otio"), otio.from_media(raw, {}))
    yield root
    with studio_db.get_connection() as conn:
        conn.execute("DELETE FROM creative_snapshots WHERE project_id = ?", (PROJECT,))
        conn.execute("DELETE FROM creative_projects WHERE project_id = ?", (PROJECT,))
        conn.commit()
    protect.forget_cache()


# --- the contract --------------------------------------------------------------------------------


def test_the_contract_checks_its_parameters():
    assert contract.check("media.export", {})["out"] == "renders/main.mp4"
    assert (
        contract.check("timeline.edit", {"ops": [{"op": "title", "clip": 0, "text": " Hi "}]})[
            "ops"
        ][0]["text"]
        == "Hi"
    )
    for capability, params, words in [
        ("nope", {}, "unknown capability"),
        ("timeline.edit", {"ops": []}, "1 to 100"),
        ("timeline.edit", {"ops": [{"op": "zoom", "clip": 0, "text": "x"}]}, "must be one of"),
        (
            "timeline.edit",
            {"ops": [{"op": "title", "clip": 0, "text": "x", "style": {}}]},
            "unknown parameters",
        ),
        (
            "timeline.edit",
            {"ops": [{"op": "title", "clip": 0, "text": "x", "title_style": "bad"}]},
            "title_style",
        ),
        ("frame.render", {"out": "a.jpg"}, ".png"),
        ("media.export", {"format": "gif"}, "format"),
        ("media.export", {"bogus": 1}, "unknown parameters"),
        ("timeline.export_otio", {}, "otio is the"),
    ]:
        with pytest.raises(contract.CapabilityError, match = words):
            contract.check(capability, params)


# --- the classifier --------------------------------------------------------------------------------


def test_commands_are_judged_by_their_arguments_too(project, tmp_path):
    w = str(project)
    assert commands.classify(
        "file.exportMedia", {"path": str(project / "renders" / "a.mp4")}, w
    ).allowed
    into_originals = commands.classify("file.exportMedia", {"path": "assets/source/a.mp4"}, w)
    assert not into_originals.allowed and "original" in into_originals.reason
    outside = commands.classify("file.saveAs", {"path": str(tmp_path / "elsewhere.fcproj")}, w)
    assert not outside.allowed and "outside the project" in outside.reason
    sneaky = commands.classify("file.saveAs", {"path": "renders/../../escape.fcproj"}, w)
    assert not sneaky.allowed
    hidden = commands.classify(
        "graphics.set", {"props": {"image": str(tmp_path / "secret.png")}}, w
    )
    assert not hidden.allowed and "not granted" in hidden.reason
    assert not commands.classify("totally.new", {}, w).allowed
    destructive = commands.classify("prefs.reset", {}, w)
    assert not destructive.allowed and "confirmation" in destructive.reason
    assert commands.classify("prefs.reset", {}, w, confirmed = True).allowed
    assert commands.classify("graphics.newText", {"text": "Hi / there ../ ~", "time": 0}, w).allowed


def test_a_granted_folder_is_for_reading_only(project, tmp_path):
    library = tmp_path / "library"
    library.mkdir()
    (library / "music.wav").write_bytes(b"x")
    w = str(project)
    assert not commands.classify("file.import", {"paths": [str(library / "music.wav")]}, w).allowed
    creative_db.set_grants("filmcraft", outside_project = [str(library)])
    read = commands.classify("file.import", {"paths": [str(library / "music.wav")]}, w)
    assert read.allowed and read.reads_outside == [str(library / "music.wav")]
    assert not commands.classify("file.exportMedia", {"path": str(library / "out.mp4")}, w).allowed
    assert not commands.classify(
        "file.import", {"paths": [str(library / "music.wav")]}, w, app = "ffmpeg"
    ).allowed


# --- the sandbox launch ----------------------------------------------------------------------------


def test_read_only_folders_must_be_safe(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    for bad in (
        "relative/dir",
        str(work),
        str(work / "sub"),
        str(tmp_path),
        str(tmp_path / "missing"),
    ):
        if bad == str(work / "sub"):
            (work / "sub").mkdir()
        with pytest.raises(SandboxBuildError):
            os_sandbox.checked_read_only_paths(
                ToolLaunchPlan(argv = ("true",), workdir = str(work), env = {}, read_only_paths = (bad,))
            )


@pytest.mark.skipif(not BWRAP, reason = "needs bubblewrap")
def test_the_app_folder_is_read_only_and_the_gpu_only_when_granted(tmp_path, monkeypatch):
    from core.inference import sandbox_linux

    app = tmp_path / "app"
    app.mkdir()
    (app / "tool.sh").write_text("echo ran\n")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(sandbox_linux, "gpu_device_paths", lambda: ("/dev/null",))
    for gpu in (False, True):
        prepared = sandbox_linux.prepare(
            ToolLaunchPlan(
                argv = ("/bin/sh", "-c", f"sh {app}/tool.sh; echo x > {app}/tool.sh; echo $?"),
                workdir = str(work),
                env = {"PATH": "/usr/bin:/bin"},
                requested_mode = "required",
                read_only_paths = (str(app),),
                gpu = gpu,
            )
        )
        try:
            argv = list(prepared.argv)
            granted = [argv[i : i + 3] for i, a in enumerate(argv) if a == "--dev-bind-try"]
            assert granted == ([["--dev-bind-try", "/dev/null", "/dev/null"]] if gpu else [])
            assert ("gpu_devices_granted" in prepared.launch_limitations) is gpu
            done = subprocess.run(
                prepared.argv,
                pass_fds = prepared.pass_fds,
                capture_output = True,
                text = True,
                timeout = 60,
                cwd = prepared.workdir,
                env = prepared.env,
            )
        finally:
            prepared.cleanup()
        assert done.stdout.splitlines()[0] == "ran"
        assert (app / "tool.sh").read_text() == "echo ran\n"


def test_gpu_grants_start_off_can_be_revoked_and_are_logged(apps_home):
    assert creative_db.grants("filmcraft")["gpu"] is False
    creative_db.set_grants("filmcraft", gpu = True)
    assert creative_db.grants("filmcraft")["gpu"] is True
    creative_db.set_grants("filmcraft", gpu = False)
    assert creative_db.grants("filmcraft")["gpu"] is False
    assert [entry["gpu"] for entry in creative_db.grant_log("filmcraft")] == [False, True]
    assert creative_db.grants("ffmpeg")["gpu"] is False


@needs_ffmpeg
def test_an_app_cannot_write_outside_the_project_even_past_the_checks(project, tmp_path):
    """Acceptance 3: the classifier refuses first; if it were wrong, the sandbox still refuses: the
    file never reaches the host, wherever outside the project it is aimed."""
    targets = [tmp_path / "escaped.png", Path.home() / f".ganjalf-m2-escape-{os.getpid()}.png"]
    try:
        for target in targets:
            launch.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=red:s=16x16",
                    "-frames:v",
                    "1",
                    str(target),
                ],
                str(project),
                app = "ffmpeg",
                timeout = 60,
            )
            assert not target.exists(), target
        made = launch.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=16x16",
                "-frames:v",
                "1",
                "renders/inside.png",
            ],
            str(project),
            app = "ffmpeg",
            timeout = 60,
        )
        assert made[0] == 0 and (project / "renders" / "inside.png").exists()
    finally:
        for target in targets:
            target.unlink(missing_ok = True)


# --- install and registry --------------------------------------------------------------------------


def test_install_refuses_a_wrong_hash_and_a_tar_that_leaves_its_folder(
    apps_home, tmp_path, monkeypatch
):
    fake = tmp_path / "fake.tar.gz"
    with tarfile.open(fake, "w:gz") as tf:
        data = b"#!/bin/sh\n"
        info = tarfile.TarInfo("../../evil")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    monkeypatch.setattr(install, "host", lambda: ("linux", "x86_64"))
    with pytest.raises(install.InstallError, match = "not the pinned"):
        install.install("filmcraft", archive = str(fake))
    name, _ = install.PINNED["filmcraft"]["assets"][("linux", "x86_64")]
    pins = {
        **install.PINNED["filmcraft"]["assets"],
        ("linux", "x86_64"): (name, install._sha256(str(fake))),
    }
    monkeypatch.setitem(install.PINNED["filmcraft"], "assets", pins)
    with pytest.raises(install.InstallError, match = "does not unpack"):
        install.install("filmcraft", archive = str(fake))
    assert not (tmp_path / "evil").exists() and install.installed("filmcraft") is None


def _found(
    commands_list,
    tools_list = ("command_run", "sequence_inspect", "render_frame"),
    version = "0.21.1",
):
    return lambda cli: {
        "version": version,
        "commands": list(commands_list),
        "tools": list(tools_list),
    }


def test_the_registry_turns_off_a_capability_whose_command_is_missing(apps_home, monkeypatch):
    monkeypatch.setattr(registry, "filmcraft_cli", lambda: ("/usr/bin/filmcraft-cli", "system"))
    everything = {c for needs in registry.FILMCRAFT_NEEDS.values() for c in needs[0]}
    full = registry.filmcraft(_found(everything))
    assert (
        all(entry["ok"] for entry in full["capabilities"].values()) and full["version"] == "0.21.1"
    )
    missing = registry.filmcraft(_found(everything - {"file.exportMedia"}))
    assert missing["capabilities"]["media.export"] == {
        "ok": False,
        "reason": "FilmCraft 0.21.1 lacks file.exportMedia",
    }
    assert missing["capabilities"]["timeline.import_otio"]["ok"]
    no_render = registry.filmcraft(_found(everything, ("command_run", "sequence_inspect")))
    assert not no_render["capabilities"]["frame.render"]["ok"]
    newer = registry.filmcraft(_found(everything, version = "0.22.0"))
    assert (
        not newer["available"]
        and "outside the versions" in newer["capabilities"]["timeline.edit"]["reason"]
    )
    found = {
        "filmcraft": missing,
        "ffmpeg": {"capabilities": {c: {"ok": True, "reason": ""} for c in contract.CAPABILITIES}},
    }
    assert service.choose("media.export", str(apps_home), found = found) == "ffmpeg"
    with pytest.raises(contract.CapabilityError, match = "lacks file.exportMedia"):
        service.choose("media.export", str(apps_home), "filmcraft", found)


def test_the_version_range():
    assert registry.in_range("filmcraft-cli 0.21.1", ">=0.21.0,<0.22.0")
    assert not registry.in_range("0.22.0", ">=0.21.0,<0.22.0")
    assert not registry.in_range("nightly", ">=0.21.0,<0.22.0")


# --- the lock --------------------------------------------------------------------------------------


def test_two_tasks_on_one_project_file_take_turns(tmp_path):
    """Acceptance 4: the second waits for the first, they never overlap."""
    target = tmp_path / "main.fcproj"
    target.write_text("{}")
    inside, overlap, waits = [], [], []

    def task(name):
        with locks.hold(str(target)) as waited:
            waits.append(waited)
            if inside:
                overlap.append(name)
            inside.append(name)
            time.sleep(0.3)
            inside.remove(name)

    threads = [threading.Thread(target = task, args = (n,)) for n in ("a", "b")]
    for t in threads:
        t.start()
    time.sleep(0.05)
    assert (
        locks.waiting(str(tmp_path / "." / "main.fcproj")) == 1
    )  # another spelling, the same lock
    for t in threads:
        t.join()
    assert not overlap and max(waits) >= 0.2


# --- the adapters ----------------------------------------------------------------------------------


def _frames(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output = True,
        text = True,
        check = True,
    ).stdout
    return round(float(out), 1)


CALLS = [
    ("timeline.import_otio", {}),
    ("timeline.edit", {"ops": [{"op": "title", "clip": 2, "text": "Fine"}]}),
    ("frame.render", {"seconds": 1.0, "out": "qc/{app}.png"}),
    ("media.export", {"out": "renders/{app}.mp4"}),
    ("timeline.export_otio", {"otio": "timeline/{app}.otio"}),
]


def _same_cut(project: Path, app: str, found: dict) -> None:
    for capability, params in CALLS:
        given = {k: (v.format(app = app) if isinstance(v, str) else v) for k, v in params.items()}
        result = service.run(capability, given, str(project), app = app, found = found)
        assert result.ok, (capability, result.error)
    assert _frames(project / "renders" / f"{app}.mp4") == 8.0
    assert (project / "qc" / f"{app}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    back = otio.to_media(otio.read(str(project / "timeline" / f"{app}.otio")))
    assert [c["file"] for c in back["clips"]] == [
        "assets/source/a.mp4",
        "assets/source/logo.png",
        "assets/source/b.mp4",
    ]
    doc, _, _ = layout.read(str(project))
    assert assets.verify(str(project), doc)["ok"] == [
        "assets/source/a.mp4",
        "assets/source/logo.png",
        "assets/source/b.mp4",
    ]


@needs_ffmpeg
def test_the_test_cut_with_ffmpeg(project):
    found = {"filmcraft": {"capabilities": {}}, "ffmpeg": registry.ffmpeg()}
    _same_cut(project, "ffmpeg", found)
    saved = json.loads((project / "apps" / "ffmpeg" / "main.json").read_text())
    assert saved["clips"][0]["text"] == "Ganjalf" and saved["clips"][2]["text"] == "Fine"


@needs_filmcraft
def test_the_same_cut_with_filmcraft_installed_by_ganjalf(project):
    """Acceptance 1: the caller's calls are the same; only the app changes."""
    manifest = install.install("filmcraft", archive = ARCHIVE)
    assert install.verify("filmcraft")["intact"] and manifest["version"] == "0.21.1"
    found = registry.apps(fresh = True)
    assert found["filmcraft"]["version"] == "0.21.1" and found["filmcraft"]["available"]
    _same_cut(project, "filmcraft", found)
    _same_cut(project, "ffmpeg", found)


@needs_filmcraft
def test_filmcraft_does_not_save_over_a_project_changed_meanwhile(project, monkeypatch):
    install.install("filmcraft", archive = ARCHIVE)
    found = registry.apps(fresh = True)
    assert service.run("timeline.import_otio", {}, str(project), app = "filmcraft", found = found).ok
    from core.creative.apps import filmcraft as fc

    real = fc.FilmCraft._add_titles

    def meanwhile(self, session, titles):
        (project / "apps" / "filmcraft" / "main.fcproj").write_text("edited by hand")
        return real(self, session, titles)

    monkeypatch.setattr(fc.FilmCraft, "_add_titles", meanwhile)
    result = service.run(
        "timeline.edit",
        {"ops": [{"op": "title", "clip": 0, "text": "X"}]},
        str(project),
        app = "filmcraft",
        found = found,
    )
    assert not result.ok and "changed by someone else" in result.error
    assert (project / "apps" / "filmcraft" / "main.fcproj").read_text() == "edited by hand"


@needs_ffmpeg
def test_ffmpeg_does_not_save_over_a_project_changed_meanwhile(project, monkeypatch):
    found = {"filmcraft": {"capabilities": {}}, "ffmpeg": registry.ffmpeg()}
    assert service.run("timeline.import_otio", {}, str(project), app = "ffmpeg", found = found).ok
    from core.creative.apps import ffmpeg as ff

    real = ff.Ffmpeg._load

    def meanwhile(self, path):
        raw = real(self, path)
        Path(path).write_text(Path(path).read_text().replace("Ganjalf", "Mine"))
        return raw

    monkeypatch.setattr(ff.Ffmpeg, "_load", meanwhile)
    result = service.run(
        "timeline.edit",
        {"ops": [{"op": "title", "clip": 0, "text": "X"}]},
        str(project),
        app = "ffmpeg",
        found = found,
    )
    assert not result.ok and "changed by someone else" in result.error
    assert "Mine" in (project / "apps" / "ffmpeg" / "main.json").read_text()


@needs_ffmpeg
def test_two_edits_at_once_both_land(project, monkeypatch):
    """Acceptance 4 with the adapter: in turn, so the second reads what the first saved."""
    found = {"filmcraft": {"capabilities": {}}, "ffmpeg": registry.ffmpeg()}
    assert service.run("timeline.import_otio", {}, str(project), app = "ffmpeg", found = found).ok
    from core.creative.apps import ffmpeg as ff

    real = ff.Ffmpeg._load

    def slow(self, path):
        raw = real(self, path)
        time.sleep(0.4)  # a window in which, without the lock, the other edit would be lost
        return raw

    monkeypatch.setattr(ff.Ffmpeg, "_load", slow)
    results = []

    def edit(clip, text):
        results.append(
            service.run(
                "timeline.edit",
                {"ops": [{"op": "title", "clip": clip, "text": text}]},
                str(project),
                app = "ffmpeg",
                found = found,
            )
        )

    threads = [threading.Thread(target = edit, args = a) for a in ((1, "Logo"), (2, "Fine"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(r.ok for r in results), [r.error for r in results]
    assert max(r.details["waited"] for r in results) >= 0.3
    saved = json.loads((project / "apps" / "ffmpeg" / "main.json").read_text())
    assert [c.get("text") for c in saved["clips"]] == ["Ganjalf", "Logo", "Fine"]


@needs_ffmpeg
def test_an_export_into_the_originals_is_refused(project):
    found = {"filmcraft": {"capabilities": {}}, "ffmpeg": registry.ffmpeg()}
    assert service.run("timeline.import_otio", {}, str(project), app = "ffmpeg", found = found).ok
    result = service.run(
        "media.export", {"out": "assets/source/a.mp4"}, str(project), app = "ffmpeg", found = found
    )
    assert not result.ok and "original" in result.error


# --- the tool and permissions ----------------------------------------------------------------------


def test_the_tool_is_offered_only_in_creative_projects(project, tmp_path):
    assert service.offered(str(project))
    plain = tmp_path / "plain"
    plain.mkdir()
    assert not service.offered(str(plain))
    assert "not a Creative Studio project" in service.tool(
        {"capability": "media.export"}, str(plain)
    )


def test_in_ask_mode_an_export_asks_first():
    """Acceptance 3: Ask asks before every creative_app call, the export included."""
    from state.tool_policy import needs_tool_confirmation

    export = {"capability": "media.export", "params": {"out": "renders/a.mp4"}}
    assert needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = "ask",
        name = "creative_app",
        arguments = export,
    )
    assert needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = "auto",
        name = "creative_app",
        arguments = export,
    )


def test_creative_app_counts_as_a_writing_tool_for_the_users_edits():
    from core.creative import changes
    assert "creative_app" in changes.WRITING_TOOLS


# --- over HTTP -------------------------------------------------------------------------------------


@pytest.fixture
def http(project, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import authenticated_via_api_key, get_current_subject
    from routes import creative as creative_routes

    monkeypatch.setattr(creative_routes, "_workdir", lambda project_id: os.path.realpath(project))
    app = FastAPI()
    app.include_router(creative_routes.router, prefix = "/api/creative")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    return TestClient(app), app


def test_grants_over_http_are_checked_and_logged(http, tmp_path):
    from auth.authentication import authenticated_via_api_key

    client, app = http
    assert client.get("/api/creative/apps/filmcraft/grants").json()["gpu"] is False
    assert client.get("/api/creative/apps/blender/grants").status_code == 404
    on = client.put("/api/creative/apps/filmcraft/grants", json = {"gpu": True}).json()
    assert on["gpu"] is True and on["log"][0]["gpu"] is True
    off = client.put("/api/creative/apps/filmcraft/grants", json = {"gpu": False}).json()
    assert off["gpu"] is False and [e["gpu"] for e in off["log"]] == [False, True]
    for too_broad in ("/", str(Path.home()), "relative", str(tmp_path / "missing")):
        assert (
            client.put(
                "/api/creative/apps/filmcraft/grants", json = {"outsideProject": [too_broad]}
            ).status_code
            == 422
        )
    library = tmp_path / "library"
    library.mkdir()
    ok = client.put("/api/creative/apps/filmcraft/grants", json = {"outsideProject": [str(library)]})
    assert ok.json()["outsideProject"] == [os.path.realpath(library)]
    app.dependency_overrides[authenticated_via_api_key] = lambda: True
    assert client.put("/api/creative/apps/filmcraft/grants", json = {"gpu": True}).status_code == 403
    assert client.post("/api/creative/apps/filmcraft/install").status_code == 403


def settled(client, **params):
    """The list once every app has answered: the page asks again until then."""
    listed = client.get("/api/creative/apps", params = params).json()
    until = time.monotonic() + 60
    while any(a.get("checking") for a in listed["apps"].values()) and time.monotonic() < until:
        time.sleep(0.05)
        listed = client.get("/api/creative/apps").json()
    return listed


def test_the_app_list_answers_at_once_and_fills_in(http, monkeypatch):
    client, _ = http
    go_on = threading.Event()
    calls = []

    def slow():
        calls.append(1)
        go_on.wait(30)
        return {"app": "ffmpeg", "available": True, "problems": [], "capabilities": {}}

    monkeypatch.setattr(registry, "filmcraft_cli", lambda: (None, "system"))
    monkeypatch.setattr(registry, "ffmpeg", slow)
    registry.forget()
    started = time.monotonic()
    first = client.get("/api/creative/apps").json()["apps"]
    second = client.get("/api/creative/apps").json()["apps"]  # another browser, meanwhile
    assert time.monotonic() - started < 10
    assert first["ffmpeg"]["checking"] and second["ffmpeg"]["checking"]
    assert list(first) == list(second) and "gamekit" in first
    go_on.set()
    done = settled(client)["apps"]
    assert done["ffmpeg"]["available"] and not done["ffmpeg"].get("checking")
    assert len(calls) == 1


def _no_check_left() -> None:
    """A sweep still going would write its answers into the next test."""
    until = time.monotonic() + 30
    while registry._pending and time.monotonic() < until:
        time.sleep(0.02)
    with registry._sweep:
        pass


def test_an_app_that_hangs_does_not_hold_the_agents(monkeypatch):
    from core.creative.apps import service
    from core.creative.pipeline import specialists

    go_on = threading.Event()
    answer = {
        "app": "ffmpeg",
        "available": True,
        "problems": [],
        "capabilities": {"render": {"ok": True}},
    }
    hung = {"now": True}

    def slow():
        if hung["now"]:
            go_on.wait(30)
        return answer

    monkeypatch.setattr(service, "offered", lambda _workdir: True)
    monkeypatch.setattr(registry, "_checks", lambda fresh, prober = None: {"ffmpeg": slow})
    monkeypatch.setattr(registry, "_latest", {})
    registry.forget()
    known = registry.known
    monkeypatch.setattr(registry, "known", lambda: known(0.3))
    started = time.monotonic()
    first = specialists.capabilities_text("/x")
    assert time.monotonic() - started < 5
    assert "still being checked: ffmpeg" in first
    go_on.set()
    until = time.monotonic() + 10
    while "still being checked" in specialists.capabilities_text("/x") and time.monotonic() < until:
        time.sleep(0.05)
    # The answer is old and the app hangs again: the last one serves, at once.
    go_on.clear()
    registry._cache["apps"] = (time.monotonic() - 999, registry._cache["apps"][1])
    started = time.monotonic()
    again = specialists.capabilities_text("/x")
    assert time.monotonic() - started < 0.25 and "still being checked" not in again
    go_on.set()
    _no_check_left()


def test_an_operation_waits_only_for_the_app_it_uses(tmp_path, monkeypatch):
    from core.creative.apps import service

    go_on = threading.Event()
    can = {c: {"ok": True} for c in service.PIPELINE_CAPABILITIES}
    ready = {"app": "ffmpeg", "available": True, "problems": [], "capabilities": can}

    def silent():
        go_on.wait(30)
        return {"app": "vectorcraft", "available": False, "problems": [], "capabilities": {}}

    checks = {"filmcraft": lambda: {**ready, "capabilities": {}}, "ffmpeg": lambda: ready}
    monkeypatch.setattr(
        registry, "_checks", lambda fresh, prober = None: {**checks, "vectorcraft": silent}
    )
    monkeypatch.setattr(registry, "_latest", {})
    # A sweep another test left going writes in its own places, not in these.
    monkeypatch.setattr(registry, "_cache", {})
    monkeypatch.setattr(registry, "_pending", set())
    monkeypatch.setattr(registry, "_sweep", threading.Lock())
    registry.forget()
    try:
        started = time.monotonic()
        assert service.choose("media.export", str(tmp_path)) == "ffmpeg"
        assert service.choose("media.export", str(tmp_path), "ffmpeg") == "ffmpeg"
        assert time.monotonic() - started < 5
        # The silent one is waited for only by who asks for it, and not for ever.
        started = time.monotonic()
        assert registry.of("vectorcraft", wait = 0.3)["vectorcraft"]["checking"]
        assert time.monotonic() - started < 5
    finally:
        go_on.set()
        _no_check_left()


@pytest.mark.parametrize("ask", [lambda: registry.of("ffmpeg"), lambda: registry.known()])
def test_an_app_that_answers_while_it_is_looked_for_is_not_taken_for_missing(monkeypatch, ask):
    """One run in twelve: the answer came after it was read as blank and before the question of who is missing."""
    ready = {"app": "ffmpeg", "available": True, "problems": [], "capabilities": {"x": {}}}
    blank = {"available": False, "problems": [], "capabilities": {}}
    monkeypatch.setattr(registry, "_latest", {})
    rounds = []

    def now():
        rounds.append(1)
        if len(rounds) > 1:
            return {"ffmpeg": {**ready, "checking": False}}
        registry._latest["ffmpeg"] = ready
        return {"ffmpeg": {"app": "ffmpeg", **blank, "checking": True}}

    monkeypatch.setattr(registry, "apps_now", now)
    assert ask()["ffmpeg"]["available"] is True and len(rounds) == 2


def test_apps_over_http(http, monkeypatch):
    client, _ = http
    everything = {c for needs in registry.FILMCRAFT_NEEDS.values() for c in needs[0]}
    monkeypatch.setattr(registry, "filmcraft_cli", lambda: ("/usr/bin/filmcraft-cli", "system"))
    monkeypatch.setattr(registry, "_probe_filmcraft", _found(everything - {"file.exportOtio"}))
    listed = settled(client, fresh = True)
    caps = listed["apps"]["filmcraft"]["capabilities"]
    assert (
        listed["contract"] == contract.VERSION
        and not caps["timeline.export_otio"]["ok"]
        and caps["media.export"]["ok"]
    )
    assert client.post("/api/creative/apps/ffmpeg/install").status_code == 409


@pytest.mark.parametrize("available", [True, False])
def test_ffmpeg_listing_includes_current_permissions(http, monkeypatch, tmp_path, available):
    from core.media import tools as media_tools

    client, _ = http
    monkeypatch.setattr(registry, "filmcraft_cli", lambda: (None, "system"))
    monkeypatch.setattr(media_tools, "available", lambda: available)
    library = tmp_path / "library"
    library.mkdir()
    listed = settled(client)["apps"]
    for entry in (listed["filmcraft"], listed["ffmpeg"]):
        assert entry["grants"]["app"] == entry["app"]
        assert entry["grants"]["gpu"] is False
        assert entry["grants"]["outsideProject"] == []
    assert listed["ffmpeg"]["available"] is available
    grant = client.put(
        "/api/creative/apps/ffmpeg/grants",
        json = {"gpu": True, "outsideProject": [str(library)]},
    )
    assert grant.status_code == 200
    updated = settled(client)["apps"]
    assert updated["ffmpeg"]["grants"]["gpu"] is True
    assert updated["ffmpeg"]["grants"]["outsideProject"] == [os.path.realpath(library)]
    assert updated["filmcraft"]["grants"] == listed["filmcraft"]["grants"]


@needs_ffmpeg
def test_a_capability_over_http(http, project):
    client, _ = http
    done = client.post(
        f"/api/creative/projects/{PROJECT}/apps/run",
        json = {"capability": "timeline.import_otio", "app": "ffmpeg"},
    ).json()
    assert (
        done["ok"]
        and done["outputs"] == ["apps/ffmpeg/main.json"]
        and done["contract"] == contract.VERSION
    )
    refused = client.post(
        f"/api/creative/projects/{PROJECT}/apps/run",
        json = {"capability": "media.export", "app": "ffmpeg", "params": {"out": "../x.mp4"}},
    ).json()
    assert not refused["ok"] and "outside the project" in refused["error"]


@needs_filmcraft
def test_an_export_with_the_gpus_encoder_takes_its_turn_on_the_gpu(project, monkeypatch):
    """M4: FilmCraft gets the GPU only for an export with the GPU's encoder, where the user granted it,
    and only in its turn (gpu_coordinator): here the chat is unloaded to make room and comes back.
    Every other FilmCraft session runs without the GPU's devices."""
    from core.inference import gpu_coordinator as gc

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gpu_stand_ins import Card, Models

    install.install("filmcraft", archive = ARCHIVE)
    found = registry.apps(fresh = True)
    assert service.run("timeline.import_otio", {}, str(project), app = "filmcraft", found = found).ok
    card = Card()
    models = Models(card, chat = 7600)
    coordinator = gc.Coordinator(meter = card, residents = models)
    gc.reset_for_tests(coordinator)
    seen = []
    from core.creative.apps import launch

    real_start = launch.start
    monkeypatch.setattr(
        launch, "start", lambda *a, **k: seen.append(k.get("gpu")) or real_start(*a, **k)
    )
    try:
        cpu = service.run(
            "media.export", {"out": "renders/cpu.mp4"}, str(project), app = "filmcraft", found = found
        )
        assert cpu.ok and seen[-1] is False and models.log == []
        assert "not granted" in " ".join(
            service.run(
                "media.export",
                {"out": "renders/nogrant.mp4", "hardware_encoding": True},
                str(project),
                app = "filmcraft",
                found = found,
            ).warnings
        )
        assert seen[-1] is False
        creative_db.set_grants("filmcraft", gpu = True)
        gpu = service.run(
            "media.export",
            {"out": "renders/gpu.mp4", "hardware_encoding": True},
            str(project),
            app = "filmcraft",
            found = found,
        )
        assert gpu.ok, gpu.error
        assert seen[-1] is True
        assert gpu.details["gpu"]["unloaded"] == ["chat: Qwen3.6-35B-A3B"]
        assert gpu.details["gpu"]["state"] == "done"
        _wait(lambda: ("reload", "chat") in models.log)
        assert coordinator.status()["recent"][0]["label"].startswith("reload")
        # No room at all: it encodes on the CPU and says so.
        card.used = 8188 - 50
        models.mib.clear()
        squeezed = service.run(
            "media.export",
            {"out": "renders/squeezed.mp4", "hardware_encoding": True},
            str(project),
            app = "filmcraft",
            found = found,
        )
        assert (
            squeezed.ok
            and "no room on the GPU" in " ".join(squeezed.warnings)
            and seen[-1] is False
        )
    finally:
        gc.reset_for_tests(None)


def _wait(check, seconds = 10.0):
    import time

    ends = time.monotonic() + seconds
    while time.monotonic() < ends:
        if check():
            return
        time.sleep(0.05)
    raise AssertionError("it did not happen in time")


# --- timeline.inspect (contract 2, M6) -------------------------------------------------------------

LONG_TITLE = "A very long title that will certainly not fit in the frame at all, really"


def _inspect_after_titles(project: Path, app: str, found: dict) -> dict:
    assert service.run("timeline.import_otio", {}, str(project), app = app, found = found).ok
    edited = service.run(
        "timeline.edit",
        {"ops": [{"op": "title", "clip": 2, "text": LONG_TITLE}]},
        str(project),
        app = app,
        found = found,
    )
    assert edited.ok, edited.error
    result = service.run("timeline.inspect", {}, str(project), app = app, found = found)
    assert result.ok, result.error
    return result.details["timeline"]


def _check_layout(seen: dict) -> None:
    assert seen["seconds"] == pytest.approx(8.0, abs = 0.05) and seen["size"] == [640, 360]
    assert [round(c["duration"], 1) for c in seen["clips"]] == [2.0, 4.0, 2.0]
    by_clip = {t["clip"]: t for t in seen["titles"]}
    short, long = by_clip[0], by_clip[2]
    assert short["text"] == "Ganjalf" and long["text"] == LONG_TITLE
    # The short title is inside the frame; the long one runs past its right edge.
    assert 0 <= short["bounds"][0] and short["bounds"][2] <= 640
    assert long["bounds"][2] > 640
    assert seen["audio"], "the clips' own sound is on the timeline"


@needs_ffmpeg
def test_inspect_reads_the_titles_where_ffmpeg_draws_them(project):
    found = {"filmcraft": {"capabilities": {}}, "ffmpeg": registry.ffmpeg()}
    seen = _inspect_after_titles(project, "ffmpeg", found)
    _check_layout(seen)
    assert seen["measured"] in ("font", "estimated")


@needs_filmcraft
def test_inspect_reads_the_titles_where_filmcraft_draws_them(project):
    install.install("filmcraft", archive = ARCHIVE)
    found = registry.apps(fresh = True)
    assert found["filmcraft"]["capabilities"]["timeline.inspect"]["ok"]
    seen = _inspect_after_titles(project, "filmcraft", found)
    _check_layout(seen)
    assert seen["measured"] == "app"


def test_inspect_takes_no_parameters_but_the_project():
    assert contract.check("timeline.inspect", {}) == {"project": None}
    with pytest.raises(contract.CapabilityError, match = "unknown parameters"):
        contract.check("timeline.inspect", {"seconds": 1})
    assert contract.VERSION == 3 and contract.CAPABILITIES["timeline.inspect"][1] == "read"


@needs_filmcraft
def test_filmcraft_takes_the_timelines_volumes_as_clip_gain(project):
    """Live (M6): a quality-control fix raised the volumes in the timeline and the film did not get
    louder, because FilmCraft does not read Ganjalf's metadata in the OTIO."""
    import math

    install.install("filmcraft", archive = ARCHIVE)
    found = registry.apps(fresh = True)
    raw = {
        "output": "renders/main.mp4",
        "size": "640x360",
        "fps": 30,
        "clips": [
            {"file": "assets/source/a.mp4", "start": 1, "end": 3, "volume": 2.0},
            {"file": "assets/source/b.mp4", "start": 0, "end": 2},
        ],
    }
    otio.write(str(project / "timeline" / "main.otio"), otio.from_media(raw, {}))
    result = service.run(
        "timeline.import_otio", {"replace": True}, str(project), app = "filmcraft", found = found
    )
    assert result.ok, result.error
    from core.creative.apps.filmcraft import FilmCraft

    fc = service.adapter("filmcraft", str(project))
    session = fc._session(str(project / "apps" / "filmcraft" / "main.fcproj"))
    try:
        seq, _ = session.call("sequence_inspect", {})
    finally:
        session.close()
    gains = [
        item["gainDb"] for item in sorted(seq["audio"][0]["items"], key = lambda c: c["startFrame"])
    ]
    assert gains[0] == pytest.approx(20 * math.log10(2.0), abs = 0.05) and gains[1] == 0


def test_filmcraft_titles_have_high_contrast_and_separate_layers(project, monkeypatch):
    from core.creative.apps import filmcraft

    adapter = filmcraft.FilmCraft(str(project), "unused")
    monkeypatch.setattr(
        adapter,
        "_picture_clips",
        lambda session: (
            [{"start": 0, "durationFrames": 60}, {"start": 60, "durationFrames": 60}],
            {"settings": {"width": 1280, "height": 720}},
        ),
    )
    calls = []

    def command(session, name, params):
        calls.append((name, params))
        assert commands.classify(name, params, str(project)).allowed
        if name == "graphics.newText":
            return {"clip": len(calls), "layer": 0}
        return {}

    monkeypatch.setattr(adapter, "_command", command)
    assert adapter._add_titles(None, [(0, "A", "outline"), (1, "B", "contrast")]) == []
    assert [name for name, _ in calls] == ["graphics.newText", "graphics.set"] * 2
    for new, style in ((calls[0][1], calls[1][1]), (calls[2][1], calls[3][1])):
        assert new["newClip"] is True
        assert style["props"]["stroke"] and style["props"]["stroke_color"] == "#000000"
        assert style["props"]["fill_color"] == "#ffffff"
        assert style["props"]["stroke_width"] >= 4
    assert calls[1][1]["clip"] != calls[3][1]["clip"]
    assert not calls[1][1]["props"].get("background")
    assert calls[3][1]["props"]["background"] is True
    assert calls[3][1]["props"]["background_opacity"] == 65
    assert calls[3][1]["props"]["stroke_width"] >= 6


def test_title_style_survives_otio_and_changes_ffmpeg_render():
    from core.media import project as media

    raw = {
        "output": "renders/a.mp4",
        "clips": [
            {"file": "assets/source/a.png", "end": 2, "text": "A", "title_style": "contrast"},
            {"file": "assets/source/b.png", "end": 2, "text": "B"},
        ],
    }
    restored = otio.to_media(otio.from_media(raw, {}))
    parsed = media.parse(restored)
    assert [c.title_style for c in parsed.clips] == ["contrast", "outline"]
    facts = {c.file: {"seconds": 2, "audio": False, "video": True} for c in parsed.clips}
    cmd = media.command(parsed, facts, {0: "a.txt", 1: "b.txt"}, "renders/m.mp4")
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert graph.count("box=1:boxcolor=black@0.65") == 1
    assert (
        contract.check(
            "timeline.edit",
            {"ops": [{"op": "title", "clip": 0, "text": "A", "title_style": "contrast"}]},
        )["ops"][0]["title_style"]
        == "contrast"
    )
    raw["clips"][0]["title_style"] = "bad"
    with pytest.raises(media.ProjectError, match = "title_style"):
        media.parse(raw)


def test_desktop_adapter_uses_same_contrast_style(monkeypatch):
    from core.creative.apps import desktop, filmcraft

    adapter = object.__new__(desktop.FilmCraftDesktop)
    monkeypatch.setattr(
        adapter,
        "_picture_clips",
        lambda: (
            [{"start": 0, "durationFrames": 60}],
            {"settings": {"width": 1280, "height": 720}},
        ),
    )
    calls = []

    def command(name, params):
        calls.append((name, params))
        return {"clip": 1, "layer": 0} if name == "graphics.newText" else {}

    monkeypatch.setattr(adapter, "command", command)
    assert adapter._add_titles([(0, "A", "contrast")]) == []
    assert calls[-1] == (
        "graphics.set",
        {"clip": 1, "layer": 0, "props": filmcraft.title_appearance(720, "contrast")},
    )


@pytest.mark.skipif(not FFMPEG, reason = "needs ffmpeg")
def test_contrast_style_darkens_bright_pixels_in_real_ffmpeg_render(tmp_path):
    from PIL import Image
    from core.media import project as media

    filters = subprocess.run(
        ["ffmpeg", "-hide_banner", "-filters"], capture_output = True, check = True
    )
    if b"drawtext" not in filters.stdout:
        pytest.skip("needs ffmpeg with drawtext")
    Image.new("RGB", (640, 360), "white").save(tmp_path / "bright.png")
    (tmp_path / "title.txt").write_text("Contrast")
    for style in ("outline", "contrast"):
        raw = {
            "output": f"{style}.mp4",
            "size": "640x360",
            "fps": 10,
            "clips": [{"file": "bright.png", "end": 1, "text": "Contrast", "title_style": style}],
        }
        args = media.command(
            media.parse(raw),
            {"bright.png": {"video": True, "audio": False, "seconds": 1}},
            {0: "title.txt"},
            f"{style}.mp4",
        )
        subprocess.run(args, cwd = tmp_path, check = True, capture_output = True)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                "0.5",
                "-i",
                f"{style}.mp4",
                "-frames:v",
                "1",
                f"{style}.png",
            ],
            cwd = tmp_path,
            check = True,
            capture_output = True,
        )
    before = Image.open(tmp_path / "outline.png").convert("L")
    after = Image.open(tmp_path / "contrast.png").convert("L")
    assert sum(a >= 220 and b <= 150 for a, b in zip(before.tobytes(), after.tobytes())) > 500


def test_timeline_inspection_tool_exposes_structured_read_only_evidence(project, monkeypatch):
    timeline = {"seconds": 6, "width": 720, "height": 1280, "clips": [{"title": "QA"}]}
    monkeypatch.setattr(
        service,
        "run",
        lambda *args, **kwargs: contract.Result(
            True, "timeline.inspect", "filmcraft", details = {"timeline": timeline}
        ),
    )
    said = service.tool({"capability": "timeline.inspect"}, str(project))
    assert said.startswith("timeline.inspect done with filmcraft.")
    assert json.loads(said.split("\nTimeline: ", 1)[1]) == timeline
    # Export/GPU/process metadata is not exposed indiscriminately.
    result = contract.Result(True, "media.export", "ffmpeg", details = {"private": "not output"})
    assert result.text() == "media.export done with ffmpeg."


# --- M9c: specialty adapters ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "capability, params",
    [
        ("audio.mix", {"name": "mix", "seconds": 1, "tracks": [{"file": "a.wav", "gain_db": 100}]}),
        ("audio.mix", {"name": "../x", "seconds": 1, "tracks": [{"file": "a.wav"}]}),
        ("audio.mix", {"name": "mix", "seconds": 1, "tracks": [{"file": "a.wav", "at": 1}]}),
        ("photo.sharpen", {"name": "photo", "file": "a.png", "out": "assets/source/a.png"}),
        ("graphics.title_card", {"name": "title", "text": "QA", "width": 100000}),
        ("graphics.title_card", {"name": "title", "text": "QA", "command": "file.import"}),
        ("graphics.title_card", {"name": "title", "text": "QA", "register_asset": "false"}),
    ],
)
def test_specialty_contract_refuses_unbounded_or_arbitrary_commands(capability, params):
    with pytest.raises(contract.CapabilityError):
        contract.check(capability, params)


@pytest.mark.parametrize(
    "banner,version",
    [
        ("soundcraft-cli 0.21.0 (linux x86_64)\n", "0.21.0"),
        ("PhotoCraft CLI v0.24.6 (build 2026-12-10)", "0.24.6"),
        ("effectcraft-cli 0.27.0", "0.27.0"),
        ("0.27.0\n", "0.27.0"),
        ("soundcraft-cli 0.21.0-rc.1 (linux x86_64)", "0.21.0-rc.1"),
        ("photocraft-cli 0.24.60 (build 2026-12-10)", "0.24.60"),
        ("effectcraft-cli 0.27.0+custom", "0.27.0+custom"),
        ("unknown build 2026-12-10", ""),
        ("soundcraft-cli malformed 0.21.0.1", ""),
    ],
)
def test_specialty_reports_complete_version_from_vendor_banner(banner, version):
    from core.creative.apps import specialty
    assert specialty._reported_version(banner) == version


@pytest.mark.parametrize(
    "app,banner,exit_code",
    [
        ("soundcraft", "soundcraft-cli 0.21.0-rc.1", 0),
        ("photocraft", "PhotoCraft CLI 0.24.60 (2026-12-10)", 0),
        ("effectcraft", "effectcraft-cli 0.27.0", 1),
    ],
)
def test_specialty_probe_still_rejects_wrong_version_or_exit(
    apps_home, monkeypatch, app, banner, exit_code
):
    from core.creative.apps import specialty

    monkeypatch.setattr(specialty.launch, "run", lambda *args, **kwargs: (exit_code, banner, ""))

    def unexpected(*args, **kwargs):
        pytest.fail("unvalidated binary reached the media operation")

    monkeypatch.setattr(specialty, "execute", unexpected)
    with pytest.raises(contract.CapabilityError, match = "expected version"):
        specialty.probe(app, "/fake/cli")


@pytest.mark.parametrize(
    "app,capability",
    [
        ("soundcraft", "audio.mix"),
        ("photocraft", "photo.sharpen"),
        ("effectcraft", "graphics.title_card"),
    ],
)
def test_specialty_is_not_ready_without_successful_sandbox_probe(
    apps_home, monkeypatch, app, capability
):
    from core.creative.apps import specialty

    entry = registry.specialty_app(app)
    assert not entry["available"] and not entry["installed"]
    assert entry["restricted"] and not entry["capabilities"][capability]["ok"]
    assert capability not in registry.ffmpeg()["capabilities"]
    monkeypatch.setattr(install, "installed", lambda name: {"cli": "cli"})
    monkeypatch.setattr(
        install, "verify", lambda name: {"intact": True, "cli": "/fake/cli", "sha256": "a" * 64}
    )

    def fail(*args):
        raise RuntimeError("actual render failed")

    monkeypatch.setattr(specialty, "probe", fail)
    entry = registry.specialty_app(app, fresh = True)
    assert entry["installed"] and not entry["available"]
    assert "actual render failed" in entry["capabilities"][capability]["reason"]
    calls = []

    def ok(*args):
        calls.append(args)
        return {"version": install.PINNED[app]["version"], "evidence": {"sample": True}}

    monkeypatch.setattr(specialty, "probe", ok)
    entry = registry.specialty_app(app, fresh = True)
    assert entry["available"] and entry["capabilities"][capability]["ok"]
    assert registry.specialty_app(app)["available"] and len(calls) == 1
    assert service.choose(capability, str(apps_home), found = {app: entry}) == app


def test_specialty_bundle_commands_use_fixed_paths_and_preserve_sources(tmp_path, monkeypatch):
    from PIL import Image
    from core.creative.apps import specialty
    import wave

    root = tmp_path / "creative"
    root.mkdir()
    layout.init(str(root), "Specialty QA")
    source = root / "assets/source/photo.png"
    specialty._fixture_png(source)
    audio = root / "assets/source/tone.wav"
    with wave.open(str(audio), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(b"\x01\x02" * 16000)
    before = {p: p.read_bytes() for p in (source, audio)}
    calls = []

    class FakeSession:
        def __init__(self, app, target):
            self.app, self.target = app, target

        def tools(self):
            return specialty.NEEDS[self.app]

        def call(self, tool, args, timeout):
            calls.append((self.app, tool, args))
            if tool in ("save_session", "save_project", "doc_save"):
                Path(args["path"]).write_text("editable")
            elif tool == "bounce_mix":
                with wave.open(args["path"], "wb") as w:
                    w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    w.writeframes(b"\x01\x02" * int(args["end"]["seconds"] * 16000))
                return {"peak_db": -6.0}, []
            elif tool == "doc_export":
                Image.new("RGB", (32, 32)).save(args["path"])
            elif tool == "render_frame":
                Image.new("RGBA", (320, 160)).save(args["path"])
            return {}, []

        def close(self):
            pass

    monkeypatch.setattr(
        specialty, "_session", lambda cli, workdir, app, target: FakeSession(app, target)
    )
    requests = {
        "audio.mix": {
            "name": "a",
            "seconds": 1,
            "tracks": [{"file": "assets/source/tone.wav", "gain_db": -9}],
        },
        "photo.sharpen": {"name": "p", "file": "assets/source/photo.png", "amount": 30},
        "graphics.title_card": {"name": "g", "text": "QA", "width": 320, "height": 160},
    }
    for capability, params in requests.items():
        app = specialty.CAPABILITY_APPS[capability]
        checked = contract.check(capability, params)
        result = specialty.execute(app, "/fake/cli", str(root), checked)
        assert result.ok and all((root / p).is_file() for p in result.outputs)
        assert all(p.startswith("assets/generated/" + app + "-") for p in result.outputs)
        with pytest.raises(contract.CapabilityError, match = "already exists"):
            specialty.execute(app, "/fake/cli", str(root), checked)
    assert any(
        tool == "execute" and args.get("params", {}).get("db") == -9 for _, tool, args in calls
    )
    assert any(
        tool == "command_run" and args["id"] == "filter.sharpen.smartSharpen"
        for _, tool, args in calls
    )
    assert any(tool == "render_frame" and args["transparent"] is True for _, tool, args in calls)
    assert all(p.read_bytes() == old for p, old in before.items())
    assert layout.read(str(root))[0]["assets"] == []  # registration is opt-in

    from core.creative.pipeline import human_review, state

    doc, sha, _ = layout.read(str(root))
    assets.adopt_unknown(str(root), doc)
    layout.write(str(root), doc, expect = sha)
    approved_structure = state.fingerprint(doc)
    old_production = human_review.production_digest(doc)
    old_assets = list(doc["assets"])
    for capability, params in requests.items():
        app = specialty.CAPABILITY_APPS[capability]
        checked = contract.check(
            capability, {**params, "name": params["name"] + "-registered", "register_asset": True}
        )
        result = specialty.execute(app, "/fake/cli", str(root), checked)
        assert result.ok and "asset_id" in result.details
        latest, _, _ = layout.read(str(root))
        entry = state.asset_by_id(latest, result.details["asset_id"])
        assert entry["path"] == result.outputs[1]
        assert entry["sha256"] == assets.sha256_of(str(root / result.outputs[1]))
        assert entry["processing"]["editable_sha256"] == assets.sha256_of(
            str(root / result.outputs[0])
        )
        assert entry["processing"]["app"] == app
        assert entry["processing"]["capability"] == capability
        assert entry["processing"]["version"] == install.PINNED[app]["version"]
        assert entry["processing"]["editable"] == result.outputs[0]
        if app != "effectcraft":
            original = next(a for a in old_assets if a["kind"] == entry["kind"])
            assert entry["processing"]["inputs"] == [
                {k: original[k] for k in ("id", "path", "sha256")}
            ]
        else:
            assert entry["processing"]["inputs"] == []
        assert state.fingerprint(latest) == approved_structure
        assert latest["assets"][: len(old_assets)] == old_assets
        assert latest["scenes"] == doc["scenes"]
        assert latest["phases"] == doc["phases"]
        assert latest["timeline"] == doc["timeline"]
        assert human_review.production_digest(latest) != old_production
    assert all(p.read_bytes() == old for p, old in before.items())
    assert len(latest["assets"]) == len(old_assets) + 3
    # No approved storyboard or main timeline is touched.
    assert not (root / "timeline/main.otio").exists()
    with pytest.raises(contract.CapabilityError):
        specialty.execute(
            "photocraft",
            "/fake/cli",
            str(root),
            contract.check(
                "photo.sharpen", {"name": "outside", "file": str(tmp_path / "elsewhere.png")}
            ),
        )
    if os.name != "nt":
        link = root / "assets/generated/alias.png"
        link.symlink_to(source)
        with pytest.raises(contract.CapabilityError):
            specialty.execute(
                "photocraft",
                "/fake/cli",
                str(root),
                contract.check(
                    "photo.sharpen", {"name": "linked", "file": "assets/generated/alias.png"}
                ),
            )


def test_specialty_registration_refuses_untracked_inputs_and_derived_voice(tmp_path, monkeypatch):
    from core.creative.apps import specialty

    root = tmp_path / "creative"
    root.mkdir()
    doc, sha, _ = layout.init(str(root), "Registration guard")
    source = root / "assets/generated/voice.wav"
    source.write_bytes(b"synthetic stand-in")
    params = contract.check(
        "audio.mix",
        {
            "name": "mix",
            "seconds": 1,
            "tracks": [{"file": "assets/generated/voice.wav"}],
            "register_asset": True,
        },
    )

    def unexpected(*args, **kwargs):
        pytest.fail("unvalidated inputs reached the media operation")

    monkeypatch.setattr(specialty, "_session", unexpected)
    with pytest.raises(contract.CapabilityError, match = "uniquely registered"):
        specialty.execute("soundcraft", "/fake/cli", str(root), params)
    doc["assets"].append(
        {
            "id": "voice",
            "path": "assets/generated/voice.wav",
            "kind": "audio",
            "origin": "generated",
            "sha256": assets.sha256_of(str(source)),
            "generation": {"route": "local", "params": {"voice": "saved:QA"}},
        }
    )
    layout.write(str(root), doc, expect = sha)
    with pytest.raises(contract.CapabilityError, match = "consent-aware lineage"):
        specialty.execute("soundcraft", "/fake/cli", str(root), params)
    assert not (root / "assets/generated/soundcraft-mix").exists()


def test_specialty_registration_refuses_changed_input(tmp_path):
    from core.creative.apps import specialty

    root = tmp_path / "creative"
    root.mkdir()
    doc, sha, _ = layout.init(str(root), "Registration guard")
    source = root / "assets/source/photo.png"
    specialty._fixture_png(source)
    entry = {
        "id": "photo",
        "path": "assets/source/photo.png",
        "kind": "image",
        "origin": "source",
        "sha256": assets.sha256_of(str(source)),
    }
    doc["assets"].append(entry)
    layout.write(str(root), doc, expect = sha)
    inputs = specialty._registered_inputs(str(root), "photocraft", [str(source)])
    source.write_bytes(b"changed")
    out = root / "assets/generated/photocraft-test"
    out.mkdir()
    (out / "image.pcraft").write_bytes(b"project")
    specialty._fixture_png(out / "image.png")
    result = contract.Result(
        True,
        "photo.sharpen",
        "photocraft",
        outputs = [
            "assets/generated/photocraft-test/image.pcraft",
            "assets/generated/photocraft-test/image.png",
        ],
    )
    with pytest.raises(contract.CapabilityError, match = "input changed during operation"):
        specialty._register_result(
            str(root),
            result,
            {"name": "test", "file": entry["path"], "register_asset": True},
            inputs,
        )
    assert layout.read(str(root))[0]["assets"] == [entry]


def test_specialty_launch_uses_both_sandbox_and_narrow_mcp_roots(tmp_path, monkeypatch):
    from core.creative.apps import specialty

    output = tmp_path / "output"
    output.mkdir()
    captured = []

    class FakeLaunch:
        def close(self):
            captured.append("closed")

    launch_handle = FakeLaunch()

    def start(args, workdir, **kwargs):
        captured.append((args, workdir, kwargs))
        return launch_handle

    monkeypatch.setattr(launch, "start", start)
    monkeypatch.setattr(
        specialty.mcp, "Session", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("init failed"))
    )
    with pytest.raises(RuntimeError, match = "init failed"):
        specialty._session("/fake/effectcraft-cli", str(tmp_path), "effectcraft", output)
    args, workdir, kw = captured[0]
    assert args == [
        "/fake/effectcraft-cli",
        "mcp",
        "--headless",
        "--automation-read-root",
        str(tmp_path),
        "--automation-write-root",
        str(output),
    ]
    assert kw["gpu"] is False and kw["read_only"]
    assert captured[-1] == "closed"


def test_specialty_install_endpoint_owner_and_pinned_names(http, monkeypatch):
    from auth.authentication import authenticated_via_api_key

    client, app = http
    calls = []
    monkeypatch.setattr(
        install,
        "install",
        lambda name: calls.append(name) or {"version": install.PINNED[name]["version"]},
    )
    monkeypatch.setattr(install, "verify", lambda name: {"intact": True})
    for name in ("soundcraft", "effectcraft", "photocraft"):
        assert client.post(f"/api/creative/apps/{name}/install").status_code == 200
        assert client.get(f"/api/creative/apps/{name}/grants").status_code == 404
    assert calls == ["soundcraft", "effectcraft", "photocraft"]
    assert client.post("/api/creative/apps/unrecognized/install").status_code == 404
    app.dependency_overrides[authenticated_via_api_key] = lambda: True
    assert client.post("/api/creative/apps/soundcraft/install").status_code == 403
    assert len(calls) == 3


def test_specialty_install_manifest_cannot_point_outside_pinned_folder(
    apps_home, tmp_path, monkeypatch
):
    monkeypatch.setattr(install, "host", lambda: ("linux", "x86_64"))
    app = "soundcraft"
    root = Path(install.folder(app))
    root.mkdir(parents = True)
    cli = tmp_path / "soundcraft-cli"
    cli.write_bytes(b"not an executable")
    name, digest = install.PINNED[app]["assets"][install.host()]
    manifest = {
        "app": app,
        "version": install.PINNED[app]["version"],
        "archive": name,
        "archiveSha256": digest,
        "cli": os.path.relpath(cli, root),
        "cliSha256": install._sha256(str(cli)),
    }
    (root / install.MANIFEST).write_text(json.dumps(manifest))
    assert install.installed(app) is None
    local = root / "soundcraft-cli"
    local.write_bytes(cli.read_bytes())
    manifest["cli"] = local.name
    (root / install.MANIFEST).write_text(json.dumps(manifest))
    assert install.verify(app)["intact"]
    manifest["archiveSha256"] = "0" * 64
    (root / install.MANIFEST).write_text(json.dumps(manifest))
    assert install.installed(app) is None


@pytest.mark.parametrize("app", ["soundcraft", "effectcraft", "photocraft"])
def test_specialty_real_sandbox_probe_if_archive_is_provided(apps_home, app):
    archive = os.environ.get("GANJALF_TEST_" + app.upper() + "_ARCHIVE", "")
    if not BWRAP or not os.path.isfile(archive):
        pytest.skip("needs working bubblewrap and the official pinned release archive")
    install.install(app, archive = archive)
    report = registry.specialty_app(app, fresh = True)
    assert report["available"], report["problems"]


@pytest.mark.parametrize(
    "framing,command_id", [("contain", "clip.fitToFrame"), ("cover", "clip.fillFrame")]
)
@pytest.mark.parametrize("engine", ["headless", "desktop"])
def test_filmcraft_import_uses_requested_framing(project, monkeypatch, framing, command_id, engine):
    from types import SimpleNamespace
    from core.creative.apps import desktop, filmcraft

    raw = {
        "output": "renders/a.mp4",
        "size": "720x1280",
        "framing": framing,
        "clips": [{"file": "assets/source/a.png", "end": 1}],
    }
    timeline = otio.from_media(raw, {})
    otio.write(str(project / "timeline/main.otio"), timeline)
    calls = []

    def call(name, params):
        assert commands.classify(name, params, str(project)).allowed
        calls.append((name, params))
        return {}

    if engine == "headless":
        adapter = filmcraft.FilmCraft(str(project), "unused")
        monkeypatch.setattr(adapter, "_session", lambda: SimpleNamespace(close = lambda: None))
        monkeypatch.setattr(adapter, "_command", lambda session, name, params: call(name, params))
        monkeypatch.setattr(adapter, "_picture_clips", lambda session: ([{"clip": 7}], {}))
        monkeypatch.setattr(adapter, "_add_titles", lambda *args: [])
        monkeypatch.setattr(adapter, "_apply_volumes", lambda *args: [])
    else:
        adapter = object.__new__(desktop.FilmCraftDesktop)
        adapter.workdir = str(project)
        monkeypatch.setattr(adapter, "command", call)
        monkeypatch.setattr(adapter, "_picture_clips", lambda: ([{"clip": 7}], {}))
        monkeypatch.setattr(adapter, "_add_titles", lambda *args: [])
        monkeypatch.setattr(adapter, "check_same_project", lambda: {})
        monkeypatch.setattr(adapter, "_save", lambda *args: None)
    monkeypatch.setattr(
        adapter,
        "_result",
        lambda *args, **kwargs: contract.Result(True, "timeline.import_otio", adapter.name),
    )
    result = adapter.import_otio(
        {"otio": "timeline/main.otio", "project": "apps/filmcraft/framing.fcproj", "replace": False}
    )
    assert result.ok
    assert [(name, params) for name, params in calls if name.startswith("clip.")] == [
        (command_id, {"clips": [7]})
    ]
    assert ("sequence.settings", {"width": 720, "height": 1280, "fps": 30.0}) in calls


@pytest.mark.skipif(not FFMPEG, reason = "needs ffmpeg")
def test_centre_crop_fills_vertical_picture_in_real_ffmpeg_render(tmp_path):
    from PIL import Image, ImageDraw
    from core.media import project as media

    picture = Image.new("RGB", (640, 360), "red")
    ImageDraw.Draw(picture).rectangle((220, 0, 420, 359), fill = "green")
    picture.save(tmp_path / "source.png")
    raw = {
        "output": "renders/a.mp4",
        "size": "180x320",
        "fps": 10,
        "clips": [{"file": "source.png", "end": 1}],
    }
    for framing in ("contain", "cover"):
        raw["framing"] = framing
        restored = otio.to_media(otio.from_media(raw, {}))
        parsed = media.parse(restored)
        assert parsed.framing == framing
        cmd = media.command(
            parsed,
            {"source.png": {"video": True, "audio": False, "seconds": 1}},
            {},
            f"{framing}.mp4",
        )
        subprocess.run(cmd, cwd = tmp_path, check = True, capture_output = True)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                "0.5",
                "-i",
                f"{framing}.mp4",
                "-frames:v",
                "1",
                f"{framing}.png",
            ],
            cwd = tmp_path,
            check = True,
            capture_output = True,
        )
    fitted = Image.open(tmp_path / "contain.png").convert("RGB")
    cropped = Image.open(tmp_path / "cover.png").convert("RGB")
    assert fitted.size == cropped.size == (180, 320)
    assert max(fitted.getpixel((90, 8))) < 20
    # The green central portion fills the top and bottom; the red sides are cropped.
    for x, y in ((90, 8), (90, 310), (90, 160), (10, 160), (170, 160)):
        r, g, b = cropped.getpixel((x, y))
        assert g > 80 and r < 30 and b < 30


def test_invalid_framing_is_rejected_by_both_media_and_otio():
    from core.media import project as media
    raw = {"output": "a.mp4", "clips": [{"file": "a.png", "end": 1}]}
    for invalid in ("stretch", None, [], {}, 1):
        with pytest.raises(media.ProjectError, match = "framing"):
            media.parse({**raw, "framing": invalid})
        timeline = otio.from_media(raw, {})
        timeline["metadata"][otio.KEY]["media"]["framing"] = invalid
        with pytest.raises(otio.OtioError, match = "framing"):
            otio.to_media(timeline)


def test_answers_that_arrive_together_are_all_read(tmp_path):
    """An app on a busy machine writes a notice and its answer at once. The second line stayed in
    Python's buffer, where select() does not look, and every such call waited until its deadline."""
    from core.creative.apps import mcp

    app = tmp_path / "app.py"
    app.write_text(
        "import json, os, sys\nsize = 10\n"
        "for line in sys.stdin:\n"
        "    asked = json.loads(line)\n"
        "    if 'id' not in asked:\n"
        "        continue\n"
        "    notice = {'jsonrpc': '2.0', 'method': 'notifications/message', 'params': {}}\n"
        "    answer = {'jsonrpc': '2.0', 'id': asked['id'],\n"
        "              'result': {'tools': [{'name': 'a'}], 'big': 'x' * size}}\n"
        "    os.write(1, (json.dumps(notice) + '\\n').encode() + (json.dumps(answer) + '\\n').encode())\n",
        encoding = "utf-8",
    )
    proc = subprocess.Popen(
        [sys.executable, str(app)],
        stdin = subprocess.PIPE,
        stdout = subprocess.PIPE,
        stderr = subprocess.PIPE,
    )

    class Launched:
        def __init__(self):
            self.proc = proc

        def close(self):
            proc.kill()
            proc.wait()

    started = time.monotonic()
    session = mcp.Session(Launched(), timeout = 20)
    try:
        assert session.tools() == ["a"] and session.tools() == ["a"]
    finally:
        session.close()
    assert time.monotonic() - started < 15


def test_music_made_here_can_be_mixed_into_a_new_asset_and_a_voice_cannot_pass_for_it(project):
    """Seen live: a tune and the crackling of a fire, both made here, could not become one soundtrack."""
    from core.creative.apps import specialty
    from core.creative.pipeline import approvals

    root = Path(project)
    tune = root / "assets/generated/music/tune.wav"
    voice = root / "assets/generated/voice/line.wav"
    for file, content in ((tune, b"a tune"), (voice, b"somebody speaking")):
        file.parent.mkdir(parents = True, exist_ok = True)
        file.write_bytes(content)
    doc, sha, _ = layout.read(str(root))
    for name, file in (("tune", tune), ("voice", voice)):
        doc["assets"].append(
            {
                "id": name,
                "path": str(file.relative_to(root)),
                "kind": "audio",
                "origin": "generated",
                "sha256": assets.sha256_of(str(file)),
                # The project file says music of both: it can be written by an agent.
                "generation": {"route": "local", "model": "music", "params": {"prompt": "calm"}},
            }
        )
    layout.write(str(root), doc, expect = sha)

    def inputs(file):
        return specialty._registered_inputs(str(root), "soundcraft", [str(file)])

    with pytest.raises(contract.CapabilityError, match = "music made here"):
        inputs(tune)
    approvals.record_music(str(root), assets.sha256_of(str(tune)))
    assert [item["id"] for item in inputs(tune)] == ["tune"]
    with pytest.raises(contract.CapabilityError, match = "consent-aware lineage"):
        inputs(voice)
    # Other bytes under the name of the tune are not the tune.
    tune.write_bytes(voice.read_bytes())
    with pytest.raises(contract.CapabilityError):
        inputs(tune)
