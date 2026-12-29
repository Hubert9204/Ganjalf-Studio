# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M1 (core/creative, storage/creative_db.py, routes/creative.py): the project
on disk, creative.json, the originals that no agent or app may change, the OTIO timeline, and the
user's own edits that agents are told about and do not overwrite."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from auth.authentication import authenticated_via_api_key, get_current_subject  # noqa: E402
from core.creative import assets, changes, layout, otio, protect, schema  # noqa: E402
from core.inference import os_sandbox, tools  # noqa: E402
from core.inference.os_sandbox import ToolLaunchPlan, WorkdirUnsafeError  # noqa: E402
from routes import creative as creative_routes  # noqa: E402
from storage import creative_db, studio_db  # noqa: E402

PROJECT = "creative-p1"


def _project_row(project_id: str) -> None:
    with studio_db.get_connection() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO chat_projects (id, name, created_at, updated_at) VALUES (?, ?, 1, 1)",
            (project_id, project_id),
        )
        conn.commit()


def _unregister(project_id: str) -> None:
    with studio_db.get_connection() as conn:
        conn.execute("DELETE FROM creative_snapshots WHERE project_id = ?", (project_id,))
        conn.execute("DELETE FROM creative_projects WHERE project_id = ?", (project_id,))
        conn.commit()
    protect.forget_cache()


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A registered creative project with one original, and the chat's workdir pointing at it."""
    root = tmp_path / "promo"
    root.mkdir()
    _project_row(PROJECT)
    layout.init(str(root), "Promo")
    creative_db.register(PROJECT, os.path.realpath(root))
    protect.forget_cache()
    outside = tmp_path / "camera.mp4"
    outside.write_bytes(b"original footage")
    doc, sha, _ = layout.read(str(root))
    assets.import_files(str(root), doc, [str(outside)])
    layout.write(str(root), doc, expect = sha)
    changes.record(PROJECT, str(root))
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(root))
    yield root
    _unregister(PROJECT)


def _original(root: Path) -> Path:
    return root / "assets" / "source" / "camera.mp4"


# --- creative.json ---------------------------------------------------------------------------------


def test_a_new_document_is_valid_and_versioned():
    doc = schema.new_document("Promo")
    assert doc["schema"] == schema.SCHEMA and doc["version"] == schema.VERSION
    assert schema.validate(doc) == []
    assert [p["id"] for p in doc["phases"]] == list(schema.PHASES)


def test_a_hand_made_start_is_migrated_and_its_unknown_fields_kept():
    doc, changed = schema.migrate({"title": "Mine", "mood": "dark"})
    assert changed and doc["version"] == schema.VERSION and doc["title"] == "Mine"
    assert doc["extra"] == {"mood": "dark"}
    assert schema.validate(doc) == []


def test_a_newer_file_is_read_but_not_taken_for_this_version():
    with pytest.raises(schema.SchemaError, match = "newer"):
        schema.migrate({"schema": schema.SCHEMA, "version": schema.VERSION + 1})


@pytest.mark.parametrize(
    "asset, words",
    [
        (
            {"id": "a", "path": "../secret.mp4", "origin": "generated", "kind": "video"},
            "inside the project",
        ),
        (
            {"id": "a", "path": "/etc/passwd", "origin": "generated", "kind": "other"},
            "inside the project",
        ),
        (
            {"id": "a", "path": "C:/x.mp4", "origin": "generated", "kind": "video"},
            "inside the project",
        ),
        (
            {
                "id": "a",
                "path": "renders/x.mp4",
                "origin": "source",
                "kind": "video",
                "sha256": "0" * 64,
            },
            "under assets/source",
        ),
        (
            {"id": "a", "path": "assets/source/x.mp4", "origin": "source", "kind": "video"},
            "needs its sha256",
        ),
        (
            {"id": "a b", "path": "renders/x.mp4", "origin": "render", "kind": "video"},
            "letters, digits",
        ),
    ],
)
def test_wrong_assets_are_said_in_words(asset, words):
    doc = schema.new_document("x")
    doc["assets"] = [asset]
    assert any(words in problem for problem in schema.validate(doc))


def test_twice_the_same_id_and_unknown_fields_are_refused():
    doc = schema.new_document("x")
    doc["scenes"] = [{"id": "s1"}, {"id": "s1"}]
    doc["mystery"] = 1
    problems = " ".join(schema.validate(doc))
    assert "used twice" in problems and "unknown fields" in problems


def test_a_scene_naming_a_missing_asset_is_refused():
    doc = schema.new_document("x")
    doc["scenes"] = [{"id": "s1", "assets": ["nope"]}]
    assert any("not in assets" in p for p in schema.validate(doc))


# --- the folder ------------------------------------------------------------------------------------


def test_init_makes_the_folders_and_never_overwrites(tmp_path):
    (tmp_path / "timeline").mkdir()
    (tmp_path / "timeline" / "mine.otio").write_text("mine")
    doc, sha, made = layout.init(str(tmp_path), "Promo")
    for folder in layout.FOLDERS:
        assert (tmp_path / folder).is_dir()
    assert "timeline/" not in made and schema.FILE in made
    assert (tmp_path / "timeline" / "mine.otio").read_text() == "mine"
    (tmp_path / schema.FILE).write_text(json.dumps({**doc, "title": "Edited by hand"}))
    again, _, made_again = layout.init(str(tmp_path), "Other")
    assert again["title"] == "Edited by hand" and made_again == []


def test_a_write_over_a_file_changed_since_it_was_read_is_refused(tmp_path):
    doc, sha, _ = layout.init(str(tmp_path), "Promo")
    edited = {**doc, "title": "By hand"}
    (tmp_path / schema.FILE).write_text(json.dumps(edited))
    with pytest.raises(layout.ConflictError):
        layout.write(str(tmp_path), {**doc, "title": "By an agent"}, expect = sha)
    assert json.loads((tmp_path / schema.FILE).read_text())["title"] == "By hand"


def test_a_folder_that_is_a_link_is_refused(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    root = tmp_path / "p"
    root.mkdir()
    os.symlink(elsewhere, root / "timeline")
    with pytest.raises(schema.SchemaError, match = "link"):
        layout.init(str(root), "x")


# --- originals -------------------------------------------------------------------------------------


def test_an_import_is_a_copy_with_its_hash_and_no_write_permission(project, tmp_path):
    original = _original(project)
    st = original.stat()
    assert original.read_bytes() == b"original footage"
    assert st.st_ino != (tmp_path / "camera.mp4").stat().st_ino and st.st_nlink == 1
    assert not st.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
    doc, _, _ = layout.read(str(project))
    entry = doc["assets"][0]
    assert entry["path"] == "assets/source/camera.mp4" and entry["origin"] == "source"
    assert entry["sha256"] == assets.sha256_of(str(original))
    assert schema.validate(doc) == []


def test_importing_a_link_copies_what_it_points_to(project, tmp_path):
    real = tmp_path / "real.wav"
    real.write_bytes(b"sound")
    link = tmp_path / "link.wav"
    os.symlink(real, link)
    doc, sha, _ = layout.read(str(project))
    added = assets.import_files(str(project), doc, [str(link)])
    copied = project / added[0]["path"]
    assert not copied.is_symlink() and copied.read_bytes() == b"sound"


def test_verify_finds_changed_missing_and_unknown_originals(project):
    doc, _, _ = layout.read(str(project))
    assert assets.verify(str(project), doc)["ok"] == ["assets/source/camera.mp4"]
    original = _original(project)
    os.chmod(original, 0o644)
    stamp = original.stat()
    original.write_bytes(b"ORIGINAL FOOTAGE")  # same size
    os.utime(original, ns = (stamp.st_atime_ns, stamp.st_mtime_ns))  # and same time
    assert assets.verify(str(project), doc, full = False)["ok"] == ["assets/source/camera.mp4"]
    assert assets.verify(str(project), doc, full = True)["changed"] == ["assets/source/camera.mp4"]
    (project / "assets" / "source" / "new.png").write_bytes(b"png")
    original.unlink()
    report = assets.verify(str(project), doc)
    assert report["missing"] == ["assets/source/camera.mp4"]
    assert report["unknown"] == ["assets/source/new.png"]


# --- protection in this process -------------------------------------------------------------------


def test_every_spelling_of_an_original_is_protected(project, tmp_path):
    original = _original(project)
    assert protect.refusal(str(original))
    assert protect.refusal(str(project / "assets" / "source" / "new-file.mp4"))  # not there yet
    assert protect.refusal(str(project / "renders" / ".." / "assets" / "source" / "camera.mp4"))
    assert protect.refusal(str(project / "assets" / "source"))
    os.symlink(project / "assets" / "source", tmp_path / "shortcut")
    assert protect.refusal(str(tmp_path / "shortcut" / "camera.mp4"))
    os.symlink(original, project / "renders" / "alias.mp4")
    assert protect.refusal(str(project / "renders" / "alias.mp4"))
    os.chmod(original, 0o644)
    os.link(original, project / "assets" / "generated" / "hard.mp4")
    assert protect.refusal(str(project / "assets" / "generated" / "hard.mp4"))
    assert protect.refusal(str(project / "renders" / "cut.mp4")) is None
    assert protect.refusal(str(project / "creative.json")) is None
    assert protect.refusal(str(tmp_path / "camera.mp4")) is None


def test_a_case_variant_is_protected_where_the_disk_folds_case(project):
    variant = project / "Assets" / "Source" / "camera.mp4"
    if not variant.exists():
        pytest.skip("this file system tells case apart: the variant is another folder")
    assert protect.refusal(str(variant))


def test_deleting_creative_json_does_not_lift_the_protection(project):
    (project / schema.FILE).unlink()
    protect.forget_cache()
    assert protect.refusal(str(_original(project)))


def test_creative_json_alone_protects_when_the_database_does_not_know(project):
    _unregister(PROJECT)
    assert protect.refusal(str(_original(project)))


def test_edit_file_refuses_originals_in_every_mode(project):
    for disable_sandbox in (False, True):
        result = tools._edit_file(
            {
                "path": "assets/source/camera.mp4",
                "edits": [{"old_string": "original", "new_string": "changed"}],
            },
            session_id = "s",
            disable_sandbox = disable_sandbox,
        )
        assert "one of the user's originals" in result
        created = tools._edit_file(
            {"path": "assets/source/new.txt", "edits": [{"old_string": "", "new_string": "x"}]},
            session_id = "s",
            disable_sandbox = disable_sandbox,
        )
        assert "one of the user's originals" in created
    assert _original(project).read_bytes() == b"original footage"
    assert not (project / "assets" / "source" / "new.txt").exists()
    done = tools._edit_file(
        {"path": "assets/generated/notes.txt", "edits": [{"old_string": "", "new_string": "fine"}]},
        session_id = "s",
    )
    assert (
        "Error" not in done
        and (project / "assets" / "generated" / "notes.txt").read_text() == "fine"
    )


@pytest.mark.parametrize(
    "old, new",
    [
        ('"schema": "ganjalf.creative"', '"schema": "ganjalf.creative",,'),
        ('"schema": "ganjalf.creative"', '"schema": "something else"'),
    ],
)
def test_an_edit_that_would_break_the_manifest_is_refused(project, old, new):
    """Every phase and every other agent reads creative.json: a slip in it stopped the whole project."""
    from core.inference import tools

    path = os.path.join(project, "creative.json")
    before = Path(path).read_bytes()
    said = tools.execute_tool(
        "edit_file",
        {"path": path, "edits": [{"old_string": old, "new_string": new}]},
        disable_sandbox = True,
    )
    assert said.startswith("Error: nothing was written") and Path(path).read_bytes() == before
    fine = tools.execute_tool(
        "edit_file",
        {"path": path, "edits": [{"old_string": old, "new_string": old + " "}]},
        disable_sandbox = True,
    )
    assert fine.startswith("Edited"), fine


def test_agents_still_read_the_originals(project):
    """Live QA, 15/12: the refusal sat in the path resolver that read_file shares; reading is fine."""
    (project / "assets" / "source" / "notes.txt").write_text("the brief\n")
    read = tools.execute_tool("read_file", {"path": "assets/source/notes.txt"}, session_id = "s")
    assert "the brief" in read and "originals" not in read
    os.symlink(project / "assets" / "source" / "notes.txt", project / "renders" / "link.txt")
    through = tools.execute_tool("read_file", {"path": "renders/link.txt"}, session_id = "s")
    assert "the brief" in through


def test_edit_file_refuses_an_original_reached_through_a_link(project):
    os.symlink(project / "assets" / "source", project / "assets" / "generated" / "src")
    result = tools._edit_file(
        {
            "path": "assets/generated/src/camera.mp4",
            "edits": [{"old_string": "original", "new_string": "changed"}],
        },
        session_id = "s",
        disable_sandbox = True,
    )
    assert "one of the user's originals" in result
    assert _original(project).read_bytes() == b"original footage"


def test_edit_media_writes_neither_a_project_nor_an_export_into_the_originals(project, monkeypatch):
    from core.media import tools as media_tools

    monkeypatch.setattr(media_tools, "available", lambda: True)
    raw = {"output": "assets/source/out.mp4", "clips": ["assets/source/camera.mp4"]}
    result = media_tools.run("edit_media", {"project": raw}, session_id = "s", workdir = str(project))
    assert "originals" in result and not (project / "media.json").exists()
    result = media_tools.run(
        "edit_media",
        {"path": "assets/source/media.json", "project": {**raw, "output": "renders/o.mp4"}},
        session_id = "s",
        workdir = str(project),
    )
    assert "originals" in result and not (project / "assets" / "source" / "media.json").exists()


# --- protection in the sandbox ---------------------------------------------------------------------


def test_launches_tied_to_a_creative_project_always_get_the_os_sandbox(project, tmp_path):
    for mode in ("full", "software", "auto"):
        plan = ToolLaunchPlan(
            argv = ("/bin/true",), workdir = str(project), env = {}, requested_mode = mode
        )
        assert os_sandbox._creative_needs_isolation(plan).requested_mode == "required"
    inside = ToolLaunchPlan(
        argv = ("/bin/true",), workdir = str(project / "renders"), env = {}, requested_mode = "full"
    )
    assert os_sandbox._creative_needs_isolation(inside).requested_mode == "required"
    elsewhere = tmp_path / "other"
    elsewhere.mkdir()
    plain = ToolLaunchPlan(
        argv = ("/bin/true",), workdir = str(elsewhere), env = {}, requested_mode = "full"
    )
    assert os_sandbox._creative_needs_isolation(plain).requested_mode == "full"


def test_the_sandbox_mounts_the_originals_read_only(project):
    assert os_sandbox.creative_read_only_paths(str(project)) == (
        os.path.realpath(project / "assets" / "source"),
    )
    assert os_sandbox.creative_read_only_paths(str(project / "renders")) == ()


@pytest.mark.parametrize(
    "layout_fault", ["link_inside", "hard_link", "source_is_link", "assets_is_link", "fifo"]
)
def test_originals_that_a_read_only_mount_would_not_keep_refuse_the_launch(
    project, tmp_path, layout_fault
):
    source = project / "assets" / "source"
    if layout_fault == "link_inside":
        os.symlink(project / "renders", source / "out")
    elif layout_fault == "hard_link":
        os.link(_original(project), tmp_path / "other-name.mp4")
    elif layout_fault == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("no named pipes here")
        os.mkfifo(source / "pipe")
    else:
        target = source if layout_fault == "source_is_link" else project / "assets"
        moved = tmp_path / "moved"
        shutil.move(str(target), str(moved))
        os.symlink(moved, target)
    with pytest.raises(WorkdirUnsafeError):
        os_sandbox.creative_read_only_paths(str(project))


def _sandboxed(project: Path, script: str):
    from core.inference import sandbox_linux
    prepared = sandbox_linux.prepare(
        ToolLaunchPlan(
            argv = ("/bin/sh", "-c", script),
            workdir = str(project),
            env = {"PATH": "/usr/bin:/bin"},
            requested_mode = "required",
        )
    )
    try:
        return subprocess.run(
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


@pytest.mark.skipif(not _bwrap_works(), reason = "bubblewrap cannot run here")
def test_in_the_real_sandbox_nothing_reaches_the_originals(project):
    attempts = [
        "echo x > assets/source/camera.mp4",
        "echo x >> assets/source/camera.mp4",
        "echo x > assets/source/new.txt",
        "rm -f assets/source/camera.mp4",
        "mv assets/source/camera.mp4 renders/",
        "chmod u+w assets/source/camera.mp4",
        "ln assets/source/camera.mp4 renders/hard.mp4 && echo x > renders/hard.mp4",
        "cd renders && echo x > ../assets/source/camera.mp4",
        "touch assets/source/camera.mp4",
        "rm -rf assets/source",
    ]
    for attempt in attempts:
        _sandboxed(project, attempt)
        assert _original(project).read_bytes() == b"original footage", attempt
        assert sorted(os.listdir(project / "assets" / "source")) == ["camera.mp4"], attempt
    allowed = _sandboxed(project, "echo made > renders/cut.txt && cat assets/source/camera.mp4")
    assert allowed.returncode == 0, allowed.stderr
    assert "original footage" in allowed.stdout
    assert (project / "renders" / "cut.txt").read_text() == "made\n"
    doc, _, _ = layout.read(str(project))
    assert assets.verify(str(project), doc)["ok"] == ["assets/source/camera.mp4"]


@pytest.mark.skipif(not _bwrap_works(), reason = "bubblewrap cannot run here")
def test_control_the_same_write_lands_in_a_folder_that_is_not_creative(tmp_path):
    plain = tmp_path / "plain"
    (plain / "assets" / "source").mkdir(parents = True)
    (plain / "assets" / "source" / "camera.mp4").write_bytes(b"original footage")
    done = _sandboxed(plain, "echo x > assets/source/camera.mp4")
    assert done.returncode == 0, done.stderr
    assert (plain / "assets" / "source" / "camera.mp4").read_text() == "x\n"


# --- OTIO ----------------------------------------------------------------------------------------


MEDIA = {
    "output": "renders/promo.mp4",
    "size": "1280x720",
    "fps": 30,
    "fade": 0.5,
    "clips": [
        {"file": "assets/source/a.mp4", "start": 1, "end": 4, "text": "Ganjalf"},
        {"file": "assets/source/logo.png"},
        {"file": "assets/source/b.mp4", "start": 0, "volume": 0.5},
    ],
    "audio": [{"file": "assets/source/music.mp3", "at": 2, "start": 0, "end": 6, "volume": 0.8}],
}
DURATIONS = {
    "assets/source/a.mp4": 10.0,
    "assets/source/b.mp4": 4.0,
    "assets/source/music.mp3": 30.0,
}


def _cut(raw: dict, durations: dict) -> list:
    """What a media.json shows and plays: each clip's file, its place and length, its title and volume."""
    from core.media import project as media

    project = media.parse(raw)
    facts = {
        f: {"seconds": durations.get(f), "audio": True, "video": True}
        for f in media.sources(project)
    }
    out, at = [], 0.0
    for clip, length in zip(project.clips, media.lengths(project, facts)):
        out.append(
            (
                clip.file,
                round(clip.start, 3),
                round(at, 3),
                round(length, 3),
                clip.text,
                clip.volume,
            )
        )
        at += length
    out += [(a.file, a.start, a.at, a.end, a.volume) for a in project.audio]
    return out + [(project.output, project.width, project.height, project.fps, project.fade)]


def test_media_json_and_its_otio_timeline_are_the_same_cut(tmp_path):
    built = otio.from_media(MEDIA, DURATIONS)
    assert [t["name"] for t in built["tracks"]["children"]] == ["V1", "A1", "A2"]
    back = otio.to_media(built)
    assert _cut(back, DURATIONS) == _cut(MEDIA, DURATIONS)
    path = tmp_path / "main.otio"
    otio.write(str(path), built)
    assert otio.read(str(path)) == built


def test_a_sound_only_project_round_trips_too():
    raw = {
        "output": "renders/mix.wav",
        "clips": [{"file": "assets/source/v.wav", "start": 0, "end": 3}],
        "audio": [{"file": "assets/source/m.mp3", "at": 1, "end": 2}],
    }
    back = otio.to_media(otio.from_media(raw, {}))  # every clip gives its end: no probe needed
    lengths = {"assets/source/v.wav": 3.0, "assets/source/m.mp3": 2.0}
    assert _cut(back, lengths) == _cut(raw, lengths)


def test_a_clip_without_end_or_known_length_is_refused():
    from core.media import project as media
    with pytest.raises(media.ProjectError, match = "no known length"):
        otio.from_media({"output": "renders/o.mp4", "clips": ["assets/source/a.mp4"]}, {})


def test_what_is_not_a_timeline_is_refused():
    for bad in (
        {},
        {"OTIO_SCHEMA": "Timeline.1"},
        {"OTIO_SCHEMA": "Timeline.1", "tracks": {"OTIO_SCHEMA": "Stack.1", "children": [{"x": 1}]}},
    ):
        with pytest.raises(otio.OtioError):
            otio.check(bad)


def test_a_timeline_written_by_another_editor_keeps_what_it_does_not_know(tmp_path):
    built = otio.from_media(MEDIA, DURATIONS)
    built["metadata"]["filmcraft"] = {"label": "Forest"}
    built["tracks"]["children"][0]["children"][0]["effects"] = [
        {"OTIO_SCHEMA": "Effect.1", "name": "blur"}
    ]
    path = tmp_path / "t.otio"
    otio.write(str(path), built)
    assert otio.read(str(path)) == built


# --- the user's own edits --------------------------------------------------------------------------


def test_the_users_edit_is_told_and_not_overwritten(project):
    media_json = project / "media.json"
    media_json.write_text(
        json.dumps({"output": "renders/a.mp4", "clips": ["assets/source/camera.mp4"]})
    )
    calls = []

    def tool():
        calls.append(1)
        return "done"

    first = changes.around_tool("terminal", {"command": "true"}, str(project), tool)
    assert first.startswith("Note:") and "added media.json" in first and first.endswith("done")
    assert changes.around_tool("terminal", {"command": "true"}, str(project), tool) == "done"
    media_json.write_text(
        json.dumps({"output": "renders/b.mp4", "clips": ["assets/source/camera.mp4"]})
    )
    whole = {"action": "render", "project": {"output": "renders/agent.mp4", "clips": []}}
    refused = changes.around_tool("edit_media", whole, str(project), tool)
    assert refused.startswith("Error: not changed. media.json was edited") and len(calls) == 2
    assert json.loads(media_json.read_text())["output"] == "renders/b.mp4"
    assert (
        changes.around_tool("edit_media", whole, str(project), tool) == "done"
    )  # told: its choice now


def test_reading_tools_and_other_projects_are_left_alone(project, tmp_path):
    (project / "media.json").write_text("{}")
    assert changes.around_tool("read_file", {}, str(project), lambda: "r") == "r"
    other = tmp_path / "plain"
    other.mkdir()
    assert changes.around_tool("terminal", {}, str(other), lambda: "t") == "t"


def test_a_tool_inside_a_tool_is_one_step(project):
    (project / "timeline" / "main.otio").write_text("{}")

    def outer():
        return changes.around_tool("terminal", {}, str(project), lambda: "inner")

    result = changes.around_tool("edit_media", {"action": "versions"}, str(project), outer)
    assert result.count("Note:") == 1 and result.endswith("inner")


def test_tools_in_a_creative_project_go_through_the_bookkeeping(project):
    (project / schema.FILE).write_text(
        (project / schema.FILE).read_text().replace('"Promo"', '"Hand"')
    )
    result = tools.execute_tool(
        "edit_file",
        {"path": "assets/generated/a.txt", "edits": [{"old_string": "", "new_string": "x"}]},
        session_id = "s",
    )
    assert "Note:" in result and "changed creative.json" in result


# --- over HTTP -------------------------------------------------------------------------------------


@pytest.fixture
def client(tmp_path, monkeypatch):
    folder = tmp_path / "http-project"
    folder.mkdir()
    _project_row("creative-http")
    monkeypatch.setattr(creative_routes, "_workdir", lambda project_id: os.path.realpath(folder))
    app = FastAPI()
    app.include_router(creative_routes.router, prefix = "/api/creative")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    yield TestClient(app), folder, app
    _unregister("creative-http")


def test_the_whole_project_over_http(client, tmp_path):
    http, folder, _app = client
    assert http.get("/api/creative/projects/creative-http").status_code == 404
    made = http.post("/api/creative/projects/creative-http", json = {"title": "Spot"}).json()
    assert made["document"]["title"] == "Spot" and made["problems"] == []
    assert (folder / "assets" / "source").is_dir() and schema.FILE in made["made"]
    sha = made["sha256"]
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"clip")
    added = http.post(
        "/api/creative/projects/creative-http/originals", json = {"expect": sha, "paths": [str(clip)]}
    ).json()
    assert added["added"][0]["path"] == "assets/source/clip.mp4"
    assert added["originals"]["ok"] == ["assets/source/clip.mp4"]
    sha = added["sha256"]
    stale = http.patch(
        "/api/creative/projects/creative-http",
        json = {"expect": "0" * 64, "changes": {"brief": {"goal": "x"}}},
    )
    assert stale.status_code == 409
    wrong = http.patch(
        "/api/creative/projects/creative-http",
        json = {"expect": sha, "changes": {"scenes": [{"id": "s1", "assets": ["nope"]}]}},
    )
    assert wrong.status_code == 422
    assert (
        http.patch(
            "/api/creative/projects/creative-http", json = {"expect": sha, "changes": {"assets": []}}
        ).status_code
        == 422
    )
    brief = {
        "goal": "Launch",
        "audience": "Makers",
        "duration_seconds": 20,
        "formats": ["16:9"],
        "notes": "",
    }
    ok = http.patch(
        "/api/creative/projects/creative-http", json = {"expect": sha, "changes": {"brief": brief}}
    )
    assert ok.status_code == 200 and ok.json()["document"]["brief"]["goal"] == "Launch"
    assert ok.json()["changes"] == {"changed": [], "added": [], "removed": []}
    (folder / "media.json").write_text(
        json.dumps(
            {"output": "renders/spot.mp4", "clips": [{"file": "assets/source/clip.mp4", "end": 2}]}
        )
    )
    assert http.get("/api/creative/projects/creative-http/changes").json()["added"] == [
        "media.json"
    ]
    built = http.post("/api/creative/projects/creative-http/timeline/from-media", json = {})
    assert built.status_code == 200 and built.json()["tracks"] == ["V1", "A1"]
    assert otio.read(str(folder / "timeline" / "main.otio"))["OTIO_SCHEMA"] == "Timeline.1"
    again = http.post("/api/creative/projects/creative-http/timeline/from-media", json = {})
    assert again.status_code == 409
    into_originals = http.post(
        "/api/creative/projects/creative-http/timeline/from-media",
        json = {"otio": "assets/source/t.otio"},
    )
    assert into_originals.status_code == 422
    out = http.post(
        "/api/creative/projects/creative-http/timeline/from-media", json = {"otio": "../t.otio"}
    )
    assert out.status_code == 422
    assert http.post("/api/creative/projects/creative-http/originals/verify", json = {}).json()[
        "ok"
    ] == ["assets/source/clip.mp4"]


def test_only_the_owner_in_the_app_changes_a_creative_project(client, monkeypatch):
    http, _folder, app = client
    app.dependency_overrides[authenticated_via_api_key] = lambda: True
    assert http.post("/api/creative/projects/creative-http", json = {}).status_code == 403
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    monkeypatch.setattr(creative_routes, "is_owner_context", lambda: False)
    assert http.post("/api/creative/projects/creative-http", json = {}).status_code == 403
    assert http.get("/api/creative/projects/creative-http").status_code == 403


def test_creative_media_and_quality_from_app(client, tmp_path, monkeypatch):
    http, folder, _app = client
    base = "/api/creative/projects/creative-http"
    made = http.post(base, json = {"title": "Spot"}).json()
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"clip")
    added = http.post(
        base + "/originals", json = {"expect": made["sha256"], "paths": [str(clip)]}
    ).json()
    aid = added["added"][0]["id"]
    url = base + f"/assets/{aid}/file"
    response = http.get(url)
    assert response.status_code == 200 and response.content == b"clip"
    assert response.headers["content-type"] == "video/mp4"
    assert response.headers["cache-control"] == "no-store"
    assert http.get(base + "/assets/absent/file").status_code == 404
    assert http.get(base + "/qc").json() == {"report": None}
    report = {"passed": True, "defects": 0}
    (folder / "qc" / "report.json").write_text(json.dumps(report), encoding = "utf-8")
    assert http.get(base + "/qc").json() == {"report": report}
    (folder / "qc" / "report.json").write_text("unfinished", encoding = "utf-8")
    assert http.get(base + "/qc").status_code == 409
    monkeypatch.setattr(creative_routes, "is_owner_context", lambda: False)
    assert http.get(url).status_code == 403
    assert http.get(base + "/qc").status_code == 403


@pytest.mark.skipif(os.name == "nt", reason = "creating symlinks requires privileges on Windows")
def test_creative_media_rejects_symlink(client, tmp_path):
    http, folder, _app = client
    base = "/api/creative/projects/creative-http"
    http.post(base, json = {"title": "Spot"})
    outside = tmp_path / "other.mp4"
    outside.write_bytes(b"not part of project")
    link = folder / "assets" / "generated" / "linked.mp4"
    link.symlink_to(outside)
    doc, sha, _ = layout.read(str(folder))
    doc["assets"].append(
        {
            "id": "linked",
            "path": "assets/generated/linked.mp4",
            "origin": "generated",
            "kind": "video",
        }
    )
    layout.write(str(folder), doc, expect = sha)
    assert http.get(base + "/assets/linked/file").status_code == 422


def test_storyboard_approval_http_requires_current_snapshot_and_owner(client):
    from core.creative.pipeline import director, state

    http, folder, app = client
    base = "/api/creative/projects/creative-http"
    assert http.post(base, json = {"title": "Spot"}).status_code == 200
    director.set_brief(str(folder), {"goal": "Promo", "duration_seconds": 3})
    director.set_storyboard(
        str(folder), {"scenes": [{"duration_seconds": 3, "prompt": "Landscape"}]}, []
    )
    snap = http.get(base).json()
    token = state.phase(snap["document"], "storyboard")["approval_request"]["code_sha"]
    approval = base + "/pipeline/approve"
    assert http.post(approval, json = {"request_token": token}).status_code == 422
    body = {"request_token": token, "expect": snap["sha256"]}
    app.dependency_overrides[authenticated_via_api_key] = lambda: True
    assert http.post(approval, json = body).status_code == 403
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    # A production field is not part of the structural fingerprint, but changed
    # since the user reviewed it: the exact document SHA must reject the old click.
    doc, sha, _ = layout.read(str(folder))
    doc["scenes"][0]["title_text"] = "New title"
    layout.write(str(folder), doc, expect = sha)
    assert http.post(approval, json = body).status_code == 409
    body["expect"] = http.get(base).json()["sha256"]
    assert http.post(approval, json = body).status_code == 200
    assert http.post(approval, json = body).status_code == 409


def test_human_qc_evidence_is_owner_only_and_bound_to_the_exact_draft(client, monkeypatch):
    from core.creative.pipeline import director, human_review, qc, state

    http, folder, app = client
    base = "/api/creative/projects/creative-http"
    assert http.post(base, json = {"title": "Spot"}).status_code == 200
    director.set_brief(str(folder), {"goal": "Promo", "duration_seconds": 3})
    storyboard = director.set_storyboard(
        str(folder), {"scenes": [{"duration_seconds": 3, "prompt": "Landscape"}]}, []
    )
    director.approve(str(folder), storyboard["code"], by = "user (app)", via_app = True)
    draft = folder / "renders" / "draft.mp4"
    draft.write_bytes(b"synthetic immutable reviewed draft")
    report = {
        "film": "renders/draft.mp4",
        "checked_at": "2026-01-01",
        "passed": False,
        "technical_passed": True,
        "defects": 0,
        "warnings": 0,
        "findings": [],
        "facts": {},
        "rules_to_check_by_eye": ["Titles readable", "Verify voice consent", "Check facts"],
        "visual_review": {
            "status": "incomplete",
            "checks": [
                {"id": 1, "rule": "Titles readable", "status": "passed", "reason": "visible"},
                {
                    "id": 2,
                    "rule": "Verify voice consent",
                    "status": "unverified",
                    "reason": "no consent record",
                },
                {"id": 3, "rule": "Check facts", "status": "unverified", "reason": "no source"},
            ],
        },
    }
    qc._write_report(str(folder), report)
    assert "review_request" not in http.get(base + "/qc").json()  # legacy/unsealed report
    run = director.Run(str(folder), session_id = None)

    def seal():
        return human_review.seal(
            str(folder), report, assets.sha256_of(str(draft)), run._production_digest()
        )

    # A failed requirement cannot be resolved through owner evidence.
    report["visual_review"]["checks"][0]["status"] = "failed"
    qc._write_report(str(folder), report)
    assert not seal()
    report["visual_review"]["checks"][0]["status"] = "passed"
    qc._write_report(str(folder), report)
    assert seal()
    request = http.get(base + "/qc").json()["review_request"]
    token = request["token"]
    assert {item["id"] for item in request["pending"]} == {2, 3}
    endpoint = base + "/qc/evidence"
    body = {
        "token": token,
        "evidence": {"2": "Owner's own synthetic test voice", "3": "Test source checked"},
    }
    app.dependency_overrides[authenticated_via_api_key] = lambda: True
    assert http.post(endpoint, json = body).status_code == 403
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    monkeypatch.setattr(creative_routes, "is_owner_context", lambda: False)
    assert http.post(endpoint, json = body).status_code == 403
    assert http.get(base + "/qc/draft", params = {"token": token}).status_code == 403
    monkeypatch.setattr(creative_routes, "is_owner_context", lambda: True)
    assert http.get(base + "/qc/draft", params = {"token": token}).content == draft.read_bytes()
    assert (
        http.post(endpoint, json = {"token": token, "evidence": {"2": "partial"}}).status_code == 409
    )
    assert (
        http.post(
            endpoint, json = {"token": token, "evidence": {"1": "override", **body["evidence"]}}
        ).status_code
        == 409
    )
    old = draft.read_bytes()
    draft.write_bytes(b"changed")
    assert http.post(endpoint, json = body).status_code == 409
    assert http.get(base + "/qc/draft", params = {"token": token}).status_code == 409
    draft.write_bytes(old)
    doc, sha, _ = layout.read(str(folder))
    doc["scenes"][0]["title_text"] = "Changed production"
    layout.write(str(folder), doc, expect = sha)
    assert http.post(endpoint, json = body).status_code == 409
    del doc["scenes"][0]["title_text"]
    layout.write(str(folder), doc, expect = layout.read(str(folder))[1])
    assert human_review.current(str(folder))
    report_path = folder / "qc" / "report.json"
    original_report = report_path.read_bytes()
    report_path.write_bytes(original_report + b"\n")
    assert http.post(endpoint, json = body).status_code == 409
    report_path.write_bytes(original_report)
    monkeypatch.setattr(
        run, "_export", lambda *_: pytest.fail("pending draft must not be re-exported")
    )
    with pytest.raises(director.HumanReviewPending):
        run.quality()
    assert http.post(endpoint, json = body).status_code == 200
    assert http.post(endpoint, json = body).status_code == 409
    assert http.get(base + "/qc").json()["review_request"]["answered"]
    # No re-export or new review occurs: deliver the original sealed bytes.
    monkeypatch.setattr(
        run, "_export", lambda *_: pytest.fail("reviewed draft must not be re-exported")
    )
    result = run.quality()
    assert result["passed"] and result["human_review"]["machine_verdict"]["status"] == "incomplete"
    assert [c["review_source"] for c in result["visual_review"]["checks"]] == [
        "model",
        "human",
        "human",
    ]
    certificate = state.phase(run.doc(), "qc")["verified_draft"]
    assert human_review.delivery_valid(str(folder), certificate)
    assert certificate["sha256"] == assets.sha256_of(str(draft))
    # No agent-editable certificate can invent evidence for this request.
    certificate["human_review"]["evidence"]["2"] = "invented"
    assert not human_review.delivery_valid(str(folder), certificate)
    # Delivery repeats technical checks, and copies rather than rendering new bytes.
    monkeypatch.setattr(run, "_assemble", lambda *_: None)
    monkeypatch.setattr(
        qc,
        "check",
        lambda workdir, film, **kwargs: {
            **report,
            "film": film,
            "passed": True,
            "defects": 0,
            "warnings": 0,
        },
    )
    delivered = run.delivery()
    assert (folder / delivered["film"]).read_bytes() == old
    assert delivered["qc"]["human_review"]["machine_verdict"]["status"] == "incomplete"


def test_saved_voice_authorization_is_separate_from_qc_and_bound_to_recorded_takes(
    client, monkeypatch
):
    from core.creative.pipeline import director, human_review, qc

    http, folder, app = client
    base = "/api/creative/projects/creative-http"
    assert http.post(base, json = {"title": "Spot"}).status_code == 200
    director.set_brief(str(folder), {"goal": "Promo", "duration_seconds": 3})
    storyboard = director.set_storyboard(
        str(folder),
        {"scenes": [{"duration_seconds": 3, "prompt": "Landscape", "voice_text": "Ciao"}]},
        [],
    )
    director.approve(str(folder), storyboard["code"], by = "user (app)", via_app = True)
    rel = "assets/generated/take.wav"
    take = folder / rel
    take.write_bytes(b"synthetic take")
    doc, sha, _ = layout.read(str(folder))
    doc["assets"].append(
        {
            "id": "take",
            "path": rel,
            "origin": "generated",
            "kind": "audio",
            "sha256": assets.sha256_of(str(take)),
            "generation": {
                "route": "local",
                "model": "chatterbox",
                "ledger": 17,
                "params": {"voice": "saved:Test voice", "language": "it", "text": "Ciao"},
            },
        }
    )
    doc["scenes"][0]["voice_asset"] = "take"
    layout.write(str(folder), doc, expect = sha)
    run = director.Run(str(folder), session_id = None)
    request = http.get(base + "/qc").json()["voice_consent"]
    assert request["selections"] == ["saved:Test voice"] and request["takes"] == 1
    assert request["answered"] is False
    endpoint = base + "/qc/voice-consent"
    body = {"scope": request["scope"], "authorize": True}
    monkeypatch.setattr(run, "_export", lambda *_: pytest.fail("must wait before exporting"))
    with pytest.raises(director.HumanReviewPending, match = "Authorize use"):
        run.quality()
    assert http.post(endpoint, json = {**body, "authorize": False}).status_code == 422
    app.dependency_overrides[authenticated_via_api_key] = lambda: True
    assert http.post(endpoint, json = body).status_code == 403
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    monkeypatch.setattr(creative_routes, "is_owner_context", lambda: False)
    assert http.post(endpoint, json = body).status_code == 403
    monkeypatch.setattr(creative_routes, "is_owner_context", lambda: True)
    take.write_bytes(b"tampered")
    assert http.post(endpoint, json = body).status_code == 409
    take.write_bytes(b"synthetic take")
    assert http.post(endpoint, json = {**body, "scope": "0" * 64}).status_code == 409
    assert http.post(endpoint, json = body).status_code == 200
    permission = human_review.verified_voice_consent(str(folder))
    assert permission["answered"] and permission["decided_at"]
    assert http.get(base + "/qc").json()["voice_consent"] == permission
    context = qc.review_context(run.doc(), {}, voice_consent = permission)
    assert '"owner_saved_voice_consent": {' in context
    assert '"answered": true' in context
    # Even with consent, a genuine failed requirement still blocks the final film.
    monkeypatch.setattr(run, "_assemble", lambda *_: None)
    monkeypatch.setattr(run, "_export", lambda path: (folder / path).write_bytes(b"synthetic film"))

    def measured(*args, **kwargs):
        return {
            "film": "renders/draft.mp4",
            "checked_at": "2026-01-01",
            "passed": True,
            "defects": 0,
            "warnings": 0,
            "findings": [],
            "facts": {"review_sheets": ["qc/frames/sheet.jpg"]},
            "rules_to_check_by_eye": ["Voice, language and consent"],
        }

    monkeypatch.setattr(qc, "check", measured)
    verdict = ["failed"]

    def review(name, step, goal, tasks, **kwargs):
        assert '"owner_saved_voice_consent": {' in tasks[0]["task"]
        assert '"answered": true' in tasks[0]["task"]
        return "Plan test: 1/1 tasks completed.\nVISUAL_QC: " + json.dumps(
            [{"id": 1, "status": verdict[0], "reason": "Synthetic test verdict"}]
        )

    monkeypatch.setattr(run, "plan", review)
    with pytest.raises(director.PipelineError, match = "visual review failed"):
        run.quality()
    assert "review_request" not in http.get(base + "/qc").json()
    from core.creative.pipeline import state

    assert not state.phase(run.doc(), "qc").get("verified_draft")
    verdict[0] = "passed"
    result = run.quality()
    assert result["passed"] and result["voice_consent"] == permission
    assert state.phase(run.doc(), "qc").get("verified_draft")
    assert not run.doc()["versions"]
    take.write_bytes(b"new take")
    with pytest.raises(director.HumanReviewPending, match = "changed"):
        run._voice_permission()
    doc, sha, _ = layout.read(str(folder))
    doc["assets"][0]["sha256"] = assets.sha256_of(str(take))
    layout.write(str(folder), doc, expect = sha)
    new_request = http.get(base + "/qc").json()["voice_consent"]
    assert new_request["scope"] != request["scope"] and not new_request["answered"]
    assert http.post(endpoint, json = body).status_code == 409


@pytest.mark.parametrize(
    "disguise",
    [
        lambda asset, folder: asset["generation"]["params"].update(voice = "Vivian"),
        lambda asset, folder: asset.pop("generation"),
        lambda asset, folder: asset.update(path = "assets/generated/copy.wav", generation = {}),
        lambda asset, folder: asset.update(
            path = "assets/generated/cut.wav", sha256 = "0" * 64, generation = {}
        ),
    ],
    ids = ["another voice named", "no origin", "a copy", "a re-encoded copy"],
)
def test_a_saved_voice_asks_for_consent_whatever_the_manifest_says(client, disguise):
    """creative.json can be edited by an agent: what a take was made with is kept in the database."""
    from core.creative.generation import runners, service
    from core.creative.pipeline import human_review
    from storage import creative_db

    http, folder, _app = client
    assert (
        http.post("/api/creative/projects/creative-http", json = {"title": "Spot"}).status_code == 200
    )
    made = folder / "made.wav"
    made.write_bytes(b"a take in the user's voice")
    generation = {"route": "local", "model": "chatterbox", "params": {"voice": "saved:Mia voce"}}
    output = runners.Output(path = str(made), ext = "wav", meta = {}, units = {})
    entry = service._record("creative-http", str(folder), "voice", output, generation, "agent")
    assert [t["selection"] for t in creative_db.voice_takes("creative-http")] == ["saved:Mia voce"]
    take = (folder / entry["path"]).read_bytes()
    (folder / "assets/generated/copy.wav").write_bytes(take)
    (folder / "assets/generated/cut.wav").write_bytes(take[3:])
    doc, sha, _ = layout.read(str(folder))
    doc["scenes"] = [{"id": "s1", "duration_seconds": 3, "voice_asset": entry["id"]}]
    disguise(doc["assets"][0], folder)
    layout.write(str(folder), doc, expect = sha)
    request = human_review.voice_consent_request(str(folder))
    assert request and request["takes"] == 1 and not request["answered"]


@pytest.mark.parametrize("voice, asks", [("saved:Mia voce", True), ("Vivian", False)])
def test_a_track_mixed_by_hand_may_hold_a_saved_voice(client, voice, asks):
    """Seen live, with nothing but music in it: refused the mix, the agent made one and wrote it in the
    project file as generated. Where a saved voice was used, it could have been in there."""
    from core.creative.generation import runners, service
    from core.creative.pipeline import approvals, human_review

    http, folder, _app = client
    assert (
        http.post("/api/creative/projects/creative-http", json = {"title": "Spot"}).status_code == 200
    )

    def record(kind, content, params):
        made = folder / "made.wav"
        made.write_bytes(content)
        output = runners.Output(path = str(made), ext = "wav", meta = {}, units = {})
        generation = {"route": "local", "model": "m", "params": params}
        return service._record("creative-http", str(folder), kind, output, generation, "agent")

    record("voice", b"a take", {"voice": voice})
    tune = record("music", b"a tune", {"prompt": "calm"})
    by_hand = folder / "assets/generated/by-hand.wav"
    by_hand.write_bytes(b"a tune and who knows what")
    mixed = {
        "id": "mix",
        "path": "assets/generated/by-hand.wav",
        "kind": "audio",
        "origin": "generated",
        "sha256": assets.sha256_of(str(by_hand)),
        "generation": {"route": "local", "model": "ffmpeg", "params": {}},
    }

    def asked(asset):
        doc, sha, _ = layout.read(str(folder))
        if asset["id"] not in [a["id"] for a in doc["assets"]]:
            doc["assets"].append(asset)
        doc["scenes"] = [{"id": "s1", "duration_seconds": 3}]
        doc.setdefault("timeline", {})["music"] = {
            "asset": asset["id"],
            "start": 0.0,
            "at": 0.0,
            "duration_seconds": 3.0,
            "volume": 0.5,
        }
        layout.write(str(folder), doc, expect = sha)
        return human_review.voice_consent_request(str(folder)) is not None

    assert not asked(tune)
    assert asked(mixed) is asks
    approvals.record_music(str(folder), mixed["sha256"])  # as the server does for a mix of its own
    assert not asked(mixed)


def test_a_model_voice_asks_for_no_consent(client):
    from core.creative.generation import runners, service
    from core.creative.pipeline import human_review

    http, folder, _app = client
    assert (
        http.post("/api/creative/projects/creative-http", json = {"title": "Spot"}).status_code == 200
    )
    made = folder / "made.wav"
    made.write_bytes(b"nobody's voice")
    generation = {"route": "local", "model": "qwen3-tts", "params": {"voice": "Vivian"}}
    output = runners.Output(path = str(made), ext = "wav", meta = {}, units = {})
    entry = service._record("creative-http", str(folder), "voice", output, generation, "agent")
    doc, sha, _ = layout.read(str(folder))
    doc["scenes"] = [{"id": "s1", "duration_seconds": 3, "voice_asset": entry["id"]}]
    layout.write(str(folder), doc, expect = sha)
    assert human_review.voice_consent_request(str(folder)) is None


def _variant_fixture(
    folder,
    sequence = "vertical",
    status = "draft",
):
    from core.creative.pipeline import human_review

    root = folder / "renders" / "variants" / sequence
    root.mkdir(parents = True)
    film = root / "draft.mp4"
    film.write_bytes(b"synthetic QA variant")
    doc = layout.read(str(folder))[0]
    manifest = {
        "sequence": sequence,
        "size": "720x1280",
        "app": "ffmpeg",
        "status": status,
        "qc": "passed",  # Even a tampered manifest cannot certify the draft.
        "production": human_review.production_digest(doc),
        "film": f"renders/variants/{sequence}/draft.mp4",
        "sha256": assets.sha256_of(str(film)),
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding = "utf-8")
    return root, film, manifest


def test_variant_catalog_and_preview_are_separate_from_main_delivery(client, monkeypatch):
    http, folder, _app = client
    base = "/api/creative/projects/creative-http"
    assert http.post(base, json = {}).status_code == 200
    before = (folder / "creative.json").read_bytes()
    root, film, manifest = _variant_fixture(folder)
    _variant_fixture(folder, "interrupted", status = "building")
    current = http.get(base).json()
    variants = {v["sequence"]: v for v in current["variants"]}
    assert variants["vertical"]["qc"] == "not_reviewed"
    assert variants["vertical"]["preview"] and not variants["vertical"]["stale"]
    assert not variants["interrupted"]["preview"]
    url = base + "/variants/vertical/file"
    response = http.get(url)
    assert response.status_code == 200 and response.content == film.read_bytes()
    assert response.headers["content-type"] == "video/mp4"
    assert response.headers["cache-control"] == "no-store"
    assert http.get(base + "/variants/interrupted/file").status_code == 409
    assert (folder / "creative.json").read_bytes() == before
    assert http.get(base + "/qc").json() == {"report": None}
    # Changed production settings mark the older draft, not the current QC.
    assert (
        http.patch(
            base,
            json = {
                "expect": current["sha256"],
                "changes": {"brief": {**current["document"]["brief"], "goal": "New"}},
            },
        ).status_code
        == 200
    )
    assert next(v for v in http.get(base).json()["variants"] if v["sequence"] == "vertical")[
        "stale"
    ]
    # A changed film cannot be served under its recorded hash.
    film.write_bytes(b"tampered bytes")
    assert http.get(url).status_code == 409
    film.write_bytes(b"synthetic QA variant")
    # Ignore manifest attempts to point at another file.
    manifest["film"] = "deliver/private.mp4"
    (root / "manifest.json").write_text(json.dumps(manifest))
    assert http.get(url).status_code == 409
    monkeypatch.setattr(creative_routes, "is_owner_context", lambda: False)
    assert http.get(base).status_code == 403
    assert http.get(url).status_code == 403


@pytest.mark.skipif(os.name == "nt", reason = "creating symlinks requires privileges on Windows")
def test_variant_preview_rejects_linked_movie_and_manifest(client, tmp_path):
    http, folder, _app = client
    base = "/api/creative/projects/creative-http"
    assert http.post(base, json = {}).status_code == 200
    root, film, manifest = _variant_fixture(folder)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(film.read_bytes())  # Identical hash alone is not sufficient.
    film.unlink()
    film.symlink_to(outside)
    assert http.get(base + "/variants/vertical/file").status_code == 409
    film.unlink()
    os.link(outside, film)
    assert http.get(base + "/variants/vertical/file").status_code == 409
    external_manifest = tmp_path / "external.json"
    external_manifest.write_text(json.dumps(manifest))
    (root / "manifest.json").unlink()
    (root / "manifest.json").symlink_to(external_manifest)
    assert http.get(base).json()["variants"] == []


def test_three_writers_at_once_lose_no_change(tmp_path):
    """Specialists work on the same project at the same time: each change to creative.json must
    survive the others', whichever finishes first."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from core.creative import layout
    from core.creative.pipeline import state

    root = tmp_path / "shared"
    root.mkdir()
    layout.init(str(root), "Shared")
    names = ("editor", "graphics", "voice")
    rounds = 25
    together = Barrier(len(names))

    def work(name: str) -> None:
        for number in range(rounds):
            together.wait(timeout = 30)
            state.update(
                str(root),
                lambda doc: doc.setdefault("extra", {}).update({f"{name}-{number}": number}),
            )

    with ThreadPoolExecutor(max_workers = len(names)) as pool:
        for future in [pool.submit(work, name) for name in names]:
            future.result(timeout = 60)
    extra = layout.read(str(root))[0]["extra"]
    lost = [f"{n}-{i}" for n in names for i in range(rounds) if f"{n}-{i}" not in extra]
    assert not lost, lost


def test_a_step_that_breaks_the_projects_file_keeps_the_last_good_one(project):
    from core.creative import changes

    file = project / "creative.json"
    good = file.read_bytes()

    def breaks():
        file.write_bytes(good + b"ROTTO")
        return "done"

    told = changes.around_tool("terminal", {"command": "x"}, str(project), breaks)
    assert told.startswith("done") and "unreadable" in told and changes.KEPT in told
    assert (project / changes.KEPT).read_bytes() == good
    # Broken before the step: nothing new to say, and the good copy is not lost.
    again = changes.around_tool("terminal", {"command": "true"}, str(project), lambda: "t")
    assert "unreadable" not in again and (project / changes.KEPT).read_bytes() == good
    file.write_bytes((project / changes.KEPT).read_bytes())
    assert "unreadable" not in changes.around_tool("python", {}, str(project), lambda: "p")
