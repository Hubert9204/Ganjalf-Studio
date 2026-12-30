# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M6: quality checks, the director's gated pipeline and the specialists.

The quality checks run the real FFmpeg (and FilmCraft, with GANJALF_TEST_FILMCRAFT_ARCHIVE) on a small
test cut; the pipeline's agents are replaced by stand-ins where a model would run.
"""

from __future__ import annotations

import io
import subprocess
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.creative import assets as creative_assets, layout  # noqa: E402
from core.creative.apps import registry, service  # noqa: E402
from core.creative.pipeline import assemble, qc  # noqa: E402
from test_ganjalf_creative_apps import (  # noqa: E402,F401 - fixtures
    ARCHIVE,
    PROJECT,
    apps_home,
    needs_ffmpeg,
    needs_filmcraft,
    project,
)

LONG_TITLE = "A very long title that will certainly not fit in the frame at all, really"


def _ffmpeg_found() -> dict:
    return {"filmcraft": {"capabilities": {}}, "ffmpeg": registry.ffmpeg()}


def _cut(
    root: Path,
    app: str,
    found: dict,
    *,
    title: str = "Fine",
) -> None:
    for capability, params in (
        ("timeline.import_otio", {}),
        ("timeline.edit", {"ops": [{"op": "title", "clip": 2, "text": title}]}),
        ("media.export", {"out": "renders/main.mp4"}),
    ):
        result = service.run(capability, params, str(root), app = app, found = found)
        assert result.ok, (capability, result.error)


def _brief(root: Path, **brief) -> None:
    doc, sha, _ = layout.read(str(root))
    doc["brief"].update(brief)
    layout.write(str(root), doc, expect = sha)


def test_a_storyboard_film_closes_with_a_fade_the_check_does_not_call_black(project, monkeypatch):
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("needs FFmpeg and ffprobe")
    found = _ffmpeg_found()
    monkeypatch.setattr(registry, "apps", lambda fresh = False, prober = None: found)
    monkeypatch.setattr(registry, "of", lambda *names, **kwargs: found)
    monkeypatch.setattr(registry, "known", lambda wait = 0: found)
    assert assemble.closing_fade(str(project)) == 0.0
    timeline = project / "timeline" / "main.media.json"
    timeline.parent.mkdir(exist_ok = True)
    # A hand-made length cannot push the check's last frame far from the end.
    timeline.write_text(json.dumps({"fade_out": 10}))
    assert assemble.closing_fade(str(project)) == assemble.CLOSING_FADE
    _cut(project, "ffmpeg", found)
    report = qc.check(str(project), app = "ffmpeg")
    last = report["frames"][-1] if "frames" in report else report["facts"]["frames"][-1]
    assert last["name"] == "end"
    assert last["seconds"] == pytest.approx(
        8.0 - assemble.CLOSING_FADE - 2 * qc.EDGE_SECONDS, abs = 0.1
    )


def test_style_rules_are_read_as_measures_or_left_for_the_eye():
    rules, by_eye = qc.rules_of(
        {
            "rules": [
                "loudness: -14 LUFS",
                "title_safe = 8%",
                "max_title_chars: 30",
                "Warm colours only",
            ]
        }
    )
    assert rules["loudness"] == -14 and rules["title_safe"] == 8 and rules["max_title_chars"] == 30
    assert rules["loudness_tolerance"] == qc.RULES["loudness_tolerance"]
    assert by_eye == ["Warm colours only"]


@needs_ffmpeg
def test_the_check_finds_a_cut_title_and_passes_once_it_is_fixed(project, monkeypatch):
    """Acceptance 3, the measuring part: a title made too long on purpose is found, with the
    specialist who fixes it; once shortened, the film passes."""
    found = _ffmpeg_found()
    monkeypatch.setattr(registry, "apps", lambda fresh = False, prober = None: found)
    monkeypatch.setattr(registry, "of", lambda *names, **kwargs: found)
    monkeypatch.setattr(registry, "known", lambda wait = 0: found)
    _brief(project, duration_seconds = 8)
    doc, sha, _ = layout.read(str(project))
    doc["style"]["rules"] = ["loudness: -20", "loudness_tolerance: 10"]
    layout.write(str(project), doc, expect = sha)
    _cut(project, "ffmpeg", found, title = LONG_TITLE)
    report = qc.check(str(project), app = "ffmpeg")
    cut = [f for f in report["findings"] if f["check"] == "titles" and "is cut" in f["message"]]
    assert not report["passed"] and cut and cut[0]["owner"] == qc.GRAPHICS
    assert cut[0]["severity"] == "defect" and cut[0]["clip"] == 2
    # Fixed by the graphics specialist: a shorter title on the same clip.
    assert service.run(
        "timeline.edit",
        {"ops": [{"op": "title", "clip": 2, "text": "Fine"}]},
        str(project),
        app = "ffmpeg",
        found = found,
    ).ok
    assert service.run(
        "media.export", {"out": "renders/main.mp4"}, str(project), app = "ffmpeg", found = found
    ).ok
    again = qc.check(str(project), app = "ffmpeg")
    assert again["passed"], again["findings"]
    facts = again["facts"]
    assert facts["film_seconds"] == pytest.approx(8.0, abs = 0.1)
    assert isinstance(facts["loudness_lufs"], float)
    names = [f["name"] for f in facts["frames"]]
    assert names == ["start", "cut1-before", "cut1-after", "cut2-before", "cut2-after", "end"]
    assert all((project / f["path"]).is_file() for f in facts["frames"])
    saved = json.loads((project / "qc" / "report.json").read_text())
    assert saved["passed"] and (project / "qc" / "report.md").read_text().startswith(
        "# Quality check"
    )


@needs_ffmpeg
def test_the_check_measures_length_sound_and_black_frames(project, monkeypatch):
    found = _ffmpeg_found()
    monkeypatch.setattr(registry, "apps", lambda fresh = False, prober = None: found)
    monkeypatch.setattr(registry, "of", lambda *names, **kwargs: found)
    monkeypatch.setattr(registry, "known", lambda wait = 0: found)
    _brief(project, duration_seconds = 15)
    _cut(project, "ffmpeg", found)
    report = qc.check(str(project), app = "ffmpeg")
    by_check = {f["check"]: f for f in report["findings"] if f["severity"] == "defect"}
    assert "8.0 s and the brief asks for 15 s" in by_check["length"]["message"]
    assert by_check["length"]["owner"] == qc.EDITOR
    # The test clips' sine tone is far from -16 LUFS: a loudness defect, for the editor.
    assert by_check["sound"]["owner"] == qc.EDITOR and "LUFS" in by_check["sound"]["message"]
    # A black frame at a cut is a defect: the measuring is shown with a frame made black.
    from PIL import Image

    black = project / "qc" / "black.png"
    Image.new("RGB", (64, 36)).save(black)
    assert qc._luma(str(black)) < qc.BLACK_LUMA


@needs_filmcraft
def test_the_check_reads_filmcrafts_own_layout(project):
    from core.creative.apps import install

    install.install("filmcraft", archive = ARCHIVE)
    found = registry.apps(fresh = True)
    _cut(project, "filmcraft", found, title = LONG_TITLE)
    result = service.run("timeline.inspect", {}, str(project), app = "filmcraft", found = found)
    report = qc.check(str(project), inspected = result.details["timeline"])
    cut = [f for f in report["findings"] if f["check"] == "titles" and "is cut" in f["message"]]
    assert cut and cut[0]["clip"] == 2 and cut[0]["severity"] == "defect"


def test_the_check_says_when_there_is_nothing_to_check(project):
    with pytest.raises(qc.QcError, match = "no exported film"):
        qc.check(str(project))
    assert qc.tool({}, str(project)).startswith("Error: there is no exported film")


# --- the director -------------------------------------------------------------------------------

import wave  # noqa: E402

from core.creative.pipeline import director, specialists, state  # noqa: E402
from utils.account_context import AccountContext, OWNER, run_as  # noqa: E402


def _add_asset(root: Path, rel: str, kind: str, data: bytes, **extra) -> str:
    from core.creative import assets as creative_assets

    path = root / rel
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(data)

    def apply(doc: dict) -> str:
        asset_id = creative_assets._asset_id(doc, path.name)
        st = path.stat()
        doc["assets"].append(
            {
                "id": asset_id,
                "path": rel,
                "origin": "generated",
                "kind": kind,
                "sha256": creative_assets.sha256_of(str(path)),
                "bytes": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "added": state.now(),
                "by": "test",
                **extra,
            }
        )
        return asset_id

    return state.update(str(root), apply)


def _png() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (320, 180), (40, 120, 200)).save(buffer, "PNG")
    return buffer.getvalue()


def _wav(seconds: float) -> bytes:
    import math as _math

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        frames = bytearray()
        for i in range(int(24000 * seconds)):
            frames += int(9000 * _math.sin(2 * _math.pi * 220 * i / 24000)).to_bytes(
                2, "little", signed = True
            )
        handle.writeframes(bytes(frames))
    return buffer.getvalue()


class Specialists:
    """Stand-ins for the specialists' plans: each does with the real tools what its task asks."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.calls: list = []
        self.fail_once: set = set()
        self.sees_wrong = ""

    def __call__(
        self,
        arguments,
        *,
        session_id,
        cancel_event,
        plan_id = None,
        **kw,
    ):
        tasks = arguments.get("tasks") or [{"id": "resumed", "agent": "?", "task": ""}]
        self.calls.append((plan_id or arguments.get("resume"), [t["id"] for t in tasks], arguments))
        for task in tasks:
            if task["id"] in self.fail_once:
                self.fail_once.discard(task["id"])
                raise RuntimeError("the model was ejected")
            getattr(self, task["id"].replace("-", "_"))(task)
        if any(t["id"] == "by-eye" for t in tasks):
            asked = re.findall(r"^(\d+)\. (.*)", tasks[0]["task"], re.M)
            verdict = [
                {
                    "id": int(i),
                    "status": "failed" if self.sees_wrong and self.sees_wrong in rule else "passed",
                    "reason": "test stand-in",
                }
                for i, rule in asked
            ]
            return (
                "Plan test: 1/1 tasks completed.\nVISUAL_QC: "
                + json.dumps(verdict)
                + "\nRESULT: done"
            )
        return "Plan done."

    def _scenes(self) -> list:
        return layout.read(str(self.root))[0]["scenes"]

    def pictures(self, task):
        for scene in self._scenes():
            if scene.get("prompt") and not scene.get("asset"):
                asset = _add_asset(
                    self.root, f"assets/generated/images/{scene['id']}.png", "image", _png()
                )
                assert specialists.scene_tool(
                    {"scene": scene["id"], "asset": asset}, str(self.root)
                ).startswith("Scene changed")

    def timing(self, task):
        for scene in self._scenes():
            if scene["id"] == "s1":
                specialists.change_scene(
                    str(self.root), {"scene": "s1", "start": 0.5}, by = specialists.EDITOR
                )

    def voice(self, task):
        for scene in self._scenes():
            if scene.get("voice_text"):
                asset = _add_asset(
                    self.root,
                    f"assets/generated/voice/{scene['id']}.wav",
                    "audio",
                    _wav(1.5),
                    generation = {"output": {"seconds": 1.5}},
                )
                specialists.change_scene(
                    str(self.root),
                    {"scene": scene["id"], "voice_asset": asset},
                    by = specialists.VOICE,
                )

    def fix_graphics(self, task):
        assert "the project allows" in task["task"] and "scene s3" in task["task"]
        specialists.change_scene(
            str(self.root), {"scene": "s3", "title_text": "Ganjalf Studio"}, by = specialists.GRAPHICS
        )

    def by_eye(self, task):
        pass


@pytest.fixture
def storyboard_project(request, monkeypatch):
    """Pure director tests use real image assets without depending on FFmpeg or bubblewrap."""
    import test_ganjalf_creative_apps as app_tests
    from PIL import Image

    monkeypatch.setattr(app_tests, "FFMPEG", False)
    root = request.getfixturevalue("project")
    source = root.parent / "storyboard-fixtures"
    source.mkdir()
    for name, colour in (("a.png", "blue"), ("logo.png", "orange")):
        Image.new("RGB", (200, 100), colour).save(source / name)
    doc, sha, _ = layout.read(str(root))
    creative_assets.import_files(str(root), doc, [str(source / n) for n in ("a.png", "logo.png")])
    layout.write(str(root), doc, expect = sha)
    return root


def _brief_and_storyboard(
    root: Path,
    title3: str = LONG_TITLE,
    music = None,
) -> str:
    director.set_brief(
        str(root),
        {
            "goal": "A short promo of Ganjalf",
            "duration_seconds": 8,
            "formats": ["640x360"],
            "language": "it",
            "style": {"rules": ["loudness: -20", "loudness_tolerance: 40", "Blue tones"]},
        },
    )
    doc = layout.read(str(root))[0]
    ids = {a["path"].rsplit("/", 1)[-1]: a["id"] for a in doc["assets"]}
    made = director.set_storyboard(
        str(root),
        {
            "scenes": [
                {
                    "id": "s1",
                    "title": "Opening",
                    "description": "the test pattern",
                    "duration_seconds": 3,
                    "asset": ids["a.mp4"] if "a.mp4" in ids else ids["a.png"],
                    "title_text": "Ganjalf",
                    "voice_text": "Benvenuti",
                },
                {
                    "id": "s2",
                    "title": "Picture",
                    "description": "a generated sky",
                    "duration_seconds": 2,
                    "prompt": "a blue sky",
                },
                {
                    "id": "s3",
                    "title": "End",
                    "description": "the logo",
                    "duration_seconds": 3,
                    "asset": ids["logo.png"],
                    "title_text": title3,
                },
            ],
            "music": music,
        },
        [{"role": "user", "content": "make the storyboard"}],
    )
    return made["code"]


def _user_says(text: str) -> list:
    return [
        {"role": "user", "content": "make the storyboard"},
        {"role": "assistant", "content": "..."},
        {"role": "user", "content": text},
    ]


def test_the_storyboard_stops_the_pipeline_until_the_user_approves_it(storyboard_project):
    """Acceptance 1: from the brief to the storyboard the pipeline stops and asks; without the user's
    approval nothing is built, and the model cannot approve in the user's place."""
    project = storyboard_project
    code = _brief_and_storyboard(project)
    doc = layout.read(str(project))[0]
    assert state.phase(doc, "storyboard")["status"] == "waiting_approval"
    assert (project / "storyboard.md").read_text().startswith("# Storyboard")
    with pytest.raises(director.PipelineError, match = "not approved"):
        director.run(str(project), session_id = None, plan_runner = Specialists(project))
    tool = lambda branch: director.tool(
        {"action": "approve", "code": code}, str(project), conversation_branch = branch
    )  # noqa: E731
    # The model saying it, or the user saying something else, or the code in the same turn: refused.
    assert "only the user approves" in tool(_user_says("ok, go on"))
    assert "new message" in tool([{"role": "user", "content": "make the storyboard"}])
    assert "not the code" in director.tool(
        {"action": "approve", "code": "AAAAAA"},
        str(project),
        conversation_branch = _user_says(f"approvo {code}"),
    )
    api = AccountContext(OWNER.account_id, OWNER.username, OWNER.role, via_api_key = True)
    assert "API key" in run_as(api, tool, _user_says(f"approvo {code}"))
    assert state.phase(layout.read(str(project))[0], "storyboard")["status"] == "waiting_approval"
    assert tool(_user_says(f"Approvo {code.lower()}, perfetto")).startswith("Storyboard approved")
    doc = layout.read(str(project))[0]
    board = state.phase(doc, "storyboard")
    assert board["status"] == "done" and board["approved"]["by"] == "user (chat)"
    assert all(s["status"] == "approved" for s in doc["scenes"])


@needs_ffmpeg
def test_the_pipeline_builds_checks_fixes_and_delivers(project, monkeypatch):
    """Acceptance 3 end to end with stand-ins for the specialists: the title made too long on purpose
    is measured as cut, sent to graphics, shortened, and the film passes and is delivered."""
    found = _ffmpeg_found()
    monkeypatch.setattr(registry, "apps", lambda fresh = False, prober = None: found)
    monkeypatch.setattr(registry, "of", lambda *names, **kwargs: found)
    monkeypatch.setattr(registry, "known", lambda wait = 0: found)
    song = _add_asset(project, "assets/generated/music.wav", "audio", _wav(10))
    code = _brief_and_storyboard(
        project, music = {"asset": song, "start": 1, "duration_seconds": 8, "volume": 0.15}
    )
    director.approve(str(project), code, by = "user (chat)", user_text = f"approvo {code}")
    team = Specialists(project)
    result = director.run(str(project), session_id = None, plan_runner = team, app = "ffmpeg")
    assert result.get("done"), result
    asked = [ids for _, ids, _ in team.calls]
    # Three specialists with work that does not depend on each other: one plan, so they can overlap.
    assert asked == [["pictures", "timing", "voice"], ["fix-graphics"], ["by-eye"]]
    assert {t["agent"] for t in team.calls[0][2]["tasks"]} == {
        specialists.GRAPHICS,
        specialists.EDITOR,
        specialists.VOICE,
    }
    assert not any(t.get("depends_on") for t in team.calls[0][2]["tasks"])
    doc = layout.read(str(project))[0]
    assert [state.phase(doc, p)["status"] for p in state.PHASES] == ["done"] * 6
    film = result["delivery"]["film"]
    assert film == "deliver/ganjalf-v1.mp4" and (project / film).is_file()
    assert result["delivery"]["qc"]["passed"]
    # Recorded: the delivered film as an asset and a version, with what changed after the approval.
    assert any(a["path"] == film and a["origin"] == "render" for a in doc["assets"])
    version = doc["versions"][-1]
    changed = {(c["scene"], c["by"]) for c in version["changed_after_approval"]}
    assert ("s3", specialists.GRAPHICS) in changed and ("s2", "specialist") in changed
    qc_history = [h["event"] for h in state.phase(doc, "qc")["history"]]
    assert "measured" in qc_history and "measured again after fix 1" in qc_history
    timeline = json.loads((project / "timeline" / "main.media.json").read_text())
    assert [c.get("text") for c in timeline["clips"]] == ["Ganjalf", None, "Ganjalf Studio"]
    # The first shot is a copy of that part of the video, coming in from black.
    assert timeline["clips"][0]["file"].startswith("renders/look/")
    assert timeline["clips"][0]["start"] == 0.0 and timeline["audio"][0]["at"] == 0.0
    assert timeline["audio"][1] == {
        "file": "assets/generated/music.wav",
        "start": 1,
        "end": 9,
        "at": 0,
        "volume": 0.15,
    }
    # Done means done: a second run does nothing again.
    again = director.run(str(project), session_id = None, plan_runner = team, app = "ffmpeg")
    assert again["done"] and len(team.calls) == 3

    # Something changed after the delivery: seen live, "run" did nothing and the model reset the phases in
    # creative.json by hand. Only the change is made again, in a new version beside the first.
    said = specialists.scene_tool({"scene": "s3", "title_text": "A presto"}, str(project))
    assert "creative_pipeline run makes a new version" in said
    calls = [ids for _, ids, _ in team.calls]
    third = director.run(str(project), session_id = None, plan_runner = team, app = "ffmpeg")
    assert third["delivery"]["film"] == "deliver/ganjalf-v2.mp4", third
    assert (project / "deliver" / "ganjalf-v1.mp4").is_file()
    assert [ids for _, ids, _ in team.calls][len(calls) :] == [["by-eye"]]
    timeline = json.loads((project / "timeline" / "main.media.json").read_text())
    assert timeline["clips"][2]["text"] == "A presto"


@needs_ffmpeg
def test_a_film_without_rules_is_looked_at_with_real_frames_until_its_delivery(
    project, monkeypatch
):
    """The first live film was delivered with no word about the look at it: its frames were put on a sheet
    only for films with rules, and the check of the delivered copy wrote the report again without it."""
    found = _ffmpeg_found()
    monkeypatch.setattr(registry, "apps", lambda fresh = False, prober = None: found)
    monkeypatch.setattr(registry, "of", lambda *names, **kwargs: found)
    monkeypatch.setattr(registry, "known", lambda wait = 0: found)
    director.set_brief(
        str(project),
        {"goal": "A walk", "duration_seconds": 4, "formats": ["640x360"], "language": "it"},
    )
    from PIL import Image

    def picture(name, colour):
        made = io.BytesIO()
        Image.new("RGB", (640, 360), colour).save(made, "PNG")
        return _add_asset(project, f"assets/generated/{name}.png", "image", made.getvalue())

    ids = {"s1": picture("red", (200, 30, 30)), "s2": picture("blue", (30, 30, 200))}
    scenes = [
        {
            "id": f"s{i}",
            "title": "Walk",
            "description": "the test pattern",
            "duration_seconds": 2,
            "asset": ids[f"s{i}"],
            "transition": "dissolve",
        }
        for i in (1, 2)
    ]
    code = director.set_storyboard(str(project), {"scenes": scenes}, _user_says("fai"))["code"]
    director.approve(str(project), code, by = "user (chat)", user_text = f"approvo {code}")
    team = Specialists(project)
    team.sees_wrong = "Scene s2 shows"
    result = director.run(str(project), session_id = None, plan_runner = team, app = "ffmpeg")
    assert result.get("done"), result
    asked = next(call[2]["tasks"][0]["task"] for call in team.calls if call[1] == ["by-eye"])
    sheet = re.search(r"qc/frames/review-1\.jpg", asked)
    assert sheet and (project / sheet[0]).is_file()
    # Each scene is shown when it is there, not while the one before still dissolves into it.
    with Image.open(project / sheet[0]) as opened:
        first, second = (opened.convert("RGB").getpixel((x, 150)) for x in (256, 768))
    assert first[0] > 4 * first[2] and second[2] > 2 * second[0], (first, second)
    report = json.loads((project / "qc" / "report.json").read_text(encoding = "utf-8"))
    assert report["film"].startswith("deliver/") and report["look"]["status"] == "failed"
    assert "Tell the user" in qc.look_text(str(project))


@needs_ffmpeg
def test_a_stopped_run_goes_on_without_redoing_what_is_done(project, monkeypatch):
    """Acceptance 2 (stand-ins): the model ejected when the voice begins, with the pictures and the cuts
    done. The next run asks only for the voice, and the project stays consistent."""
    found = _ffmpeg_found()
    monkeypatch.setattr(registry, "apps", lambda fresh = False, prober = None: found)
    monkeypatch.setattr(registry, "of", lambda *names, **kwargs: found)
    monkeypatch.setattr(registry, "known", lambda wait = 0: found)
    code = _brief_and_storyboard(project, title3 = "Fine")
    director.approve(str(project), code, by = "user (chat)", user_text = f"approvo {code}")
    team = Specialists(project)
    team.fail_once.add("voice")
    first = director.run(str(project), session_id = None, plan_runner = team, app = "ffmpeg")
    assert first["stopped_at"] == "build" and "ejected" in first["reason"]
    doc = layout.read(str(project))[0]
    assert state.phase(doc, "build")["status"] == "failed"
    assert all(s.get("asset") for s in doc["scenes"] if s.get("prompt"))
    second = director.run(str(project), session_id = None, plan_runner = team, app = "ffmpeg")
    assert second.get("done"), second
    asked = [ids for _, ids, _ in team.calls]
    assert asked[:2] == [["pictures", "timing", "voice"], ["voice"]]
    doc = layout.read(str(project))[0]
    history = [h["event"] for h in state.phase(doc, "build")["history"]]
    assert "resumed" not in history[:1] and any(e.startswith("stopped") for e in history)


def test_a_stopped_plan_is_resumed_not_started_again(project, monkeypatch):
    from storage import agent_work_db

    run = director.Run(str(project), session_id = None, plan_runner = None)
    seen = []
    run.plan_runner = lambda arguments, **kw: seen.append((arguments, kw.get("plan_id"))) or "ok"
    run.plan(
        "build",
        "pictures",
        "goal",
        [{"id": "pictures", "agent": specialists.GRAPHICS, "task": "t"}],
    )
    first_id = seen[0][1]
    assert first_id.startswith("cs-") and "tasks" in seen[0][0]
    monkeypatch.setattr(
        agent_work_db,
        "get_run",
        lambda rid: {
            "status": "interrupted",
            "tasks": [{"key": "pictures", "agent": specialists.GRAPHICS, "content": "t"}],
        }
        if rid == first_id
        else None,
    )
    run.plan(
        "build",
        "pictures",
        "goal",
        [{"id": "pictures", "agent": specialists.GRAPHICS, "task": "t"}],
    )
    assert seen[1] == ({"resume": first_id}, None)


@needs_ffmpeg
def test_approved_soundtrack_persists_in_every_assembly(storyboard_project):
    from core.creative import otio
    from core.creative.pipeline import assemble

    root = storyboard_project
    song = _add_asset(root, "assets/generated/song.wav", "audio", _wav(12))
    voice = _add_asset(root, "assets/generated/narration.wav", "audio", _wav(2))
    music = {"asset": song, "start": 2, "at": 1, "duration_seconds": 6, "volume": 0.18}
    code = _brief_and_storyboard(root, title3 = "Fine", music = music)
    assert song == director.status(str(root))["music"]["asset"]
    assert "Music: assets/generated/song.wav" in (root / "storyboard.md").read_text()
    director.approve(str(root), code, by = "user (chat)", user_text = f"approvo {code}")

    def picture_and_voice(doc):
        doc["scenes"][1]["asset"] = doc["scenes"][0]["asset"]
        doc["scenes"][0]["voice_asset"] = voice

    state.update(str(root), picture_and_voice)
    doc = layout.read(str(root))[0]
    for _ in range(2):
        made = assemble.write_timeline(str(root), doc)
        assert len(made["audio"]) == 2
        expected = {
            "file": "assets/generated/song.wav",
            "start": 2,
            "end": 8,
            "at": 1,
            "volume": 0.18,
        }
        assert made["audio"][1] == expected
        saved = otio.to_media(otio.read(str(root / assemble.OTIO)))
        assert all(saved["audio"][1][k] == v for k, v in expected.items())
    assert not director.status(str(root))["storyboard_changed_since_approval"]

    # Asked for in the chat, "a bit lower" is a matter of the mix: no second approval, seen live.
    said = specialists.scene_tool({"scene": "music", "volume": 0.12}, str(root))
    assert said.startswith("Music changed") and '"volume": 0.12' in said
    assert specialists.scene_tool({"scene": "music", "volume": 0.1}, str(root)).startswith("Music")
    doc = layout.read(str(root))[0]
    assert assemble.write_timeline(str(root), doc)["audio"][1]["volume"] == 0.1
    assert not director.status(str(root))["storyboard_changed_since_approval"]
    for wrong in ({"volume": 0.1, "asset": voice}, {"start": 0}, {"volume": "low"}, {"volume": 0}):
        assert specialists.scene_tool({"scene": "music", **wrong}, str(root)).startswith("Error")
    with pytest.raises(specialists.SceneError, match = "only when the user asks"):
        specialists.change_scene(str(root), {"scene": "music", "volume": 1}, by = "qc-mix")

    def another_place(doc):
        doc["timeline"]["music"]["start"] = 3

    state.update(str(root), another_place)
    assert director.status(str(root))["storyboard_changed_since_approval"]
    state.update(str(root), lambda doc: doc["timeline"]["music"].update(start = 2))

    def louder(doc):
        doc["timeline"]["music"]["volume"] = 0.5
        state.phase(doc, "storyboard").pop(state.MUSIC_VOLUME)

    state.update(str(root), louder)
    assert director.status(str(root))["storyboard_changed_since_approval"]
    with pytest.raises(director.PipelineError, match = "changed since the user approved"):
        director.run(str(root), session_id = None, plan_runner = Specialists(root))


@needs_ffmpeg
def test_the_soundtrack_is_audible_only_in_its_timeline_range(storyboard_project):
    """Render the media command with synthetic inputs, independently of the OS sandbox."""
    import math
    import struct
    import subprocess

    from core.creative.pipeline import assemble
    from core.media import project as media

    root = storyboard_project
    song = _add_asset(root, "assets/generated/song.wav", "audio", _wav(5))
    _brief_and_storyboard(
        root,
        title3 = "Fine",
        music = {"asset": song, "start": 1, "at": 3, "duration_seconds": 2, "volume": 0.4},
    )

    def pictures(doc):
        doc["scenes"][1]["asset"] = doc["scenes"][0]["asset"]

    state.update(str(root), pictures)
    doc = layout.read(str(root))[0]
    raw = assemble.media_project(str(root), doc)
    project = media.parse(raw)
    facts = {c.file: {"seconds": None, "video": True, "audio": False} for c in project.clips}
    facts[project.audio[0].file] = {"seconds": 5, "video": False, "audio": True}
    out = root / "renders" / "soundtrack.mp4"
    subprocess.run(
        media.command(project, facts, {}, str(out)), cwd = root, check = True, capture_output = True
    )
    decoded = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(out),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "8000",
            "-f",
            "s16le",
            "-",
        ]
    )
    samples = [v[0] for v in struct.iter_unpack("<h", decoded)]

    def rms(second):
        window = samples[int(second * 8000) : int((second + 0.5) * 8000)]
        return math.sqrt(sum(v * v for v in window) / len(window))

    assert rms(1) < 10
    assert rms(3.2) > 500
    assert rms(6) < 10


@pytest.mark.parametrize(
    "bad",
    [
        {"asset": "missing", "duration_seconds": 3},
        {"duration_seconds": 0},
        {"duration_seconds": 8, "at": 1},
        {"duration_seconds": 3, "volume": float("nan")},
        {"duration_seconds": 3, "start": -1},
    ],
)
def test_soundtrack_is_validated_before_approval(storyboard_project, bad):
    root = storyboard_project
    song = _add_asset(root, "assets/generated/song.wav", "audio", _wav(10))
    with pytest.raises(director.PipelineError, match = "music"):
        _brief_and_storyboard(root, music = {"asset": song, "duration_seconds": 3, **bad})
    assert director.status(str(root))["phases"][1]["status"] == "pending"


def test_a_storyboard_changed_by_hand_after_the_approval_is_asked_again(storyboard_project):
    project = storyboard_project
    code = _brief_and_storyboard(project, title3 = "Fine")
    director.approve(str(project), code, by = "user (chat)", user_text = f"approvo {code}")

    def longer(doc):
        doc["scenes"][1]["duration_seconds"] = 4

    state.update(str(project), longer)
    with pytest.raises(director.PipelineError, match = "changed since the user approved"):
        director.run(str(project), session_id = None, plan_runner = Specialists(project))
    assert director.status(str(project))["storyboard_changed_since_approval"]


def test_the_storyboard_is_checked_before_it_is_shown(project):
    director.set_brief(str(project), {"goal": "x", "duration_seconds": 10})
    with pytest.raises(director.PipelineError, match = "add up"):
        director.set_storyboard(
            str(project), {"scenes": [{"id": "a", "duration_seconds": 3, "prompt": "p"}]}, []
        )
    with pytest.raises(director.PipelineError, match = "asset .* a prompt"):
        director.set_storyboard(str(project), {"scenes": [{"id": "a", "duration_seconds": 10}]}, [])
    with pytest.raises(director.PipelineError, match = "no picture asset"):
        director.set_storyboard(
            str(project), {"scenes": [{"id": "a", "duration_seconds": 10, "asset": "nope"}]}, []
        )


def test_a_scene_that_names_a_clip_must_have_it(storyboard_project):
    # A new clip was in the words of the opening and not in the scene: its card came out on black.
    root = storyboard_project
    clip = _add_asset(root, "assets/generated/snow-1280x720.png", "image", b"x")
    plain = _add_asset(root, "assets/generated/shop.png", "image", b"y")
    director.set_brief(str(root), {"goal": "x", "duration_seconds": 5})

    def ask(described, **more):
        scene = {"id": "s1", "duration_seconds": 5, "card": {"title": "Snow"}, **more}
        director.set_storyboard(str(root), {"scenes": [{**scene, "description": described}]}, [])

    with pytest.raises(director.PipelineError, match = f"speaks of {clip}.*has no .asset"):
        ask(f"Snow falls at the window ('{clip}', the first 5 s).")
    # An id that is also a word, one inside a longer name, and a scene that has its clip are left alone.
    for described, more in (
        (f"The door of the {plain}.", {}),
        (f"Not {clip}-old.", {}),
        (f"Snow falls ({clip}).", {"asset": clip}),
    ):
        try:
            ask(described, **more)
        except director.PipelineError as exc:
            assert "speaks of" not in str(exc), described


# --- the specialists ----------------------------------------------------------------------------


def test_the_specialists_are_offered_in_creative_projects_only(project, tmp_path):
    from core.plugins import agent_toolset, agents as agents_module
    from core.plugins.supervisor import is_read_only

    listed = {a["id"]: a for a in agents_module.available_agents(str(project))}
    for name in (specialists.EDITOR, specialists.GRAPHICS, specialists.VOICE, specialists.QC):
        assert name in listed
        assert ("creative_app capabilities" in listed[name]["body"]) == (name != specialists.QC)
        assert is_read_only(listed[name]) == (name == specialists.QC)
    assert specialists.EDITOR not in {
        a["id"] for a in agents_module.available_agents(str(tmp_path))
    }
    assert specialists.EDITOR not in {a["id"] for a in agents_module.available_agents()}
    tools = lambda aid: [
        t["function"]["name"] for t in agent_toolset.creative_tools(listed[aid], str(project))
    ]  # noqa: E731
    assert tools(specialists.GRAPHICS) == ["creative_generate", "creative_scene"]
    assert tools(specialists.EDITOR) == ["creative_scene"]
    assert tools(specialists.QC) == []
    assert tools(specialists.VOICE) == ["creative_generate", "creative_scene"]
    assert "creative_scene" not in tools(specialists.QC)


def test_a_specialist_changes_only_what_the_approval_leaves_to_it(storyboard_project):
    project = storyboard_project
    code = _brief_and_storyboard(project, title3 = "Fine")
    for bad, message in (
        ({"scene": "s1", "duration_seconds": 5}, "cannot be changed here"),
        ({"scene": "s1", "description": "x"}, "cannot be changed here"),
        ({"scene": "zz", "title_text": "x"}, "no scene"),
        ({"scene": "s1", "asset": "nope"}, "no asset"),
        ({"scene": "s1", "volume": 9}, "between"),
    ):
        assert message in specialists.scene_tool(bad, str(project))
    director.approve(str(project), code, by = "user (chat)", user_text = f"approvo {code}")
    before = state.fingerprint(layout.read(str(project))[0])
    assert specialists.scene_tool({"scene": "s1", "title_text": "Ciao"}, str(project)).startswith(
        "Scene changed"
    )
    doc = layout.read(str(project))[0]
    # A production change keeps what the user approved, and is written in the history.
    assert state.scene_by_id(doc, "s1")["title_text"] == "Ciao" and state.fingerprint(doc) == before
    assert any(
        h["event"] == "scene changed after the approval" and h["scene"] == "s1"
        for p in doc["phases"]
        for h in p.get("history") or []
    )


def test_an_agent_follows_the_model_server_when_a_generation_loads_it_back(monkeypatch):
    """M5 in a plan: a specialist's image generation unloads Qwen and loads it back on another port;
    the specialist's next turn goes to the new port, not the old one."""
    import routes.inference as inference
    from core.plugins import agents as agents_module

    class Backend:
        is_loaded = True
        base_url = "http://127.0.0.1:41001"
        _auth_headers = {"Authorization": "Bearer x"}

    backend = Backend()
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: backend)
    assert agents_module._local_server("http://127.0.0.1:41001", {}) == (
        "http://127.0.0.1:41001",
        {},
    )
    backend.base_url = "http://127.0.0.1:41777"
    assert agents_module._local_server("http://127.0.0.1:41001", {}) == (
        "http://127.0.0.1:41777",
        {"Authorization": "Bearer x"},
    )
    backend.is_loaded = False  # being loaded back: the old address, and the turn says what is wrong
    assert agents_module._local_server("http://127.0.0.1:41001", {})[0] == "http://127.0.0.1:41001"


def test_a_changed_title_is_measured_at_once(storyboard_project):
    """Live (M6): the graphics specialist checked its shorter title with timeline.inspect, which still
    showed the old one until the director loaded the timeline again; creative_scene now measures it."""
    project = storyboard_project
    _brief_and_storyboard(project, title3 = "Fine")
    said = specialists.scene_tool({"scene": "s3", "title_text": LONG_TITLE}, str(project))
    assert "does NOT fit" in said and "Shorten it to about" in said
    assert "The title fits" in specialists.scene_tool(
        {"scene": "s3", "title_text": "Ganjalf Studio"}, str(project)
    )


def test_quality_reloads_current_scene_settings_before_measuring(storyboard_project, monkeypatch):
    """The editor can be stale after a restart; the first QC export must use creative.json."""
    root = storyboard_project
    code = _brief_and_storyboard(root, title3 = "Fine")
    director.approve(str(root), code, by = "user (chat)", user_text = f"approvo {code}")
    specialists.change_scene(
        str(root), {"scene": "s1", "voice_volume": 2.04}, by = specialists.EDITOR
    )
    runner = director.Run(str(root), session_id = None)
    calls = []

    def assemble_current(workdir, doc):
        calls.append(("timeline", doc["scenes"][0]["voice_volume"]))

    def load_current(workdir, app):
        calls.append(("load", app))
        return {"app": "fake"}

    def export_current(path):
        calls.append(("export", path))

    monkeypatch.setattr(director.assemble, "write_timeline", assemble_current)
    monkeypatch.setattr(director.assemble, "load_into_app", load_current)
    monkeypatch.setattr(runner, "_export", export_current)
    monkeypatch.setattr(qc, "check", lambda *a, **k: {"passed": True, "defects": 0, "warnings": 0})
    assert runner.quality()["passed"]
    assert calls == [("timeline", 2.04), ("load", None), ("export", "renders/draft.mp4")]


def test_a_film_without_rules_is_looked_at_and_what_is_wrong_is_told(
    storyboard_project, monkeypatch
):
    """Two real films were delivered with nobody having looked at them: only their numbers were checked."""
    root = storyboard_project
    code = _brief_and_storyboard(root, title3 = "Fine")
    director.approve(str(root), code, by = "user (chat)", user_text = f"approvo {code}")
    team = Specialists(root)
    team.sees_wrong = "Scene s2 shows"
    runner = director.Run(str(root), session_id = None, plan_runner = team)
    monkeypatch.setattr(runner, "_assemble", lambda name, event: None)
    monkeypatch.setattr(runner, "_export", lambda path: None)
    report = {
        "film": "renders/draft.mp4",
        "checked_at": "now",
        "passed": True,
        "defects": 0,
        "warnings": 0,
        "findings": [],
        "rules_to_check_by_eye": [],
        "facts": {"review_sheets": ["qc/frames/sheet-1.jpg"]},
    }
    monkeypatch.setattr(qc, "check", lambda *a, **k: json.loads(json.dumps(report)))
    done = runner.quality()
    assert done["passed"] and done["look"]["status"] == "failed"
    told = qc.look_text(str(root))
    assert "a generated sky" in told and "Tell the user" in told
    assert "Ganjalf Studio" not in told  # what is right is not listed
    team.sees_wrong = ""
    assert runner.quality()["look"]["status"] == "passed"
    assert "match the storyboard" in qc.look_text(str(root))
    # Nobody could look: the answer may not say that somebody did.
    runner.plan_runner = None
    assert runner.quality()["look"]["status"] == "incomplete"
    assert "do not say they were" in qc.look_text(str(root))


def test_delivery_requires_a_review_certificate_before_creating_a_final_file(
    storyboard_project, monkeypatch
):
    root = storyboard_project
    code = _brief_and_storyboard(root)
    director.approve(str(root), code, by = "user (chat)", user_text = f"approvo {code}")
    runner = director.Run(str(root), session_id = None)
    calls = []
    monkeypatch.setattr(runner, "_assemble", lambda name, event: calls.append(("assemble", name)))

    def fail_export(path):
        calls.append(("export", path))
        raise director.PipelineError("export failed")

    monkeypatch.setattr(runner, "_export", fail_export)
    with pytest.raises(director.PipelineError, match = "certificate missing"):
        runner.delivery()
    assert calls == [("assemble", "delivery")]
    assert not layout.read(str(root))[0].get("versions")


def test_app_approval_is_bound_to_the_displayed_request(storyboard_project):
    project = str(storyboard_project)
    _brief_and_storyboard(storyboard_project)
    doc, _, _ = layout.read(project)
    old = state.phase(doc, "storyboard")["approval_request"]["code_sha"]
    _brief_and_storyboard(storyboard_project)
    current = state.phase(layout.read(project)[0], "storyboard")["approval_request"]["code_sha"]
    assert current != old
    with pytest.raises(director.PipelineError, match = "request changed"):
        director.approve(project, "", by = "user (app)", via_app = True, request_token = old)
    with pytest.raises(director.PipelineError, match = "not the code"):
        director.approve(project, "", by = "user (chat)", request_token = current)
    api = AccountContext(OWNER.account_id, OWNER.username, OWNER.role, via_api_key = True)
    with pytest.raises(director.PipelineError, match = "API key"):
        run_as(
            api, director.approve, project, "", by = "user (app)", via_app = True, request_token = current
        )
    result = director.approve(project, "", by = "user (app)", via_app = True, request_token = current)
    assert result["by"] == "user (app)"
    with pytest.raises(director.PipelineError, match = "no storyboard"):
        director.approve(project, "", by = "user (app)", via_app = True, request_token = current)


def _visual_verdict(status = "passed"):
    return "Plan test: 1/1 tasks completed.\nVISUAL_QC: " + json.dumps(
        [{"id": 1, "status": status, "reason": "observed the end frame"}]
    )


@pytest.mark.parametrize(
    "reply,expected",
    [
        (_visual_verdict(), "passed"),
        (_visual_verdict("failed"), "failed"),
        (_visual_verdict("unverified"), "incomplete"),
        ("Plan test: 0/1 tasks completed.\n" + _visual_verdict(), "incomplete"),
        ("Plan test: 1/1 tasks completed.\nRESULT: done", "incomplete"),
        ('Plan test: 1/1 tasks completed.\nVISUAL_QC: [{"id": 2}]', "incomplete"),
    ],
)
def test_visual_review_requires_a_specific_complete_verdict(reply, expected):
    assert qc.visual_result(reply, ["Readable title"])["status"] == expected


def test_contact_sheets_contain_frames_from_the_export(project):
    from PIL import Image

    frames = []
    for i, name in enumerate(("start", "cut1-after", "end")):
        path = f"qc/frames/{name}.png"
        (project / path).parent.mkdir(parents = True, exist_ok = True)
        Image.new("RGB", (512, 288), (200, 20 * i, 50)).save(project / path)
        frames.append({"name": name, "seconds": i, "path": path})
    assert qc.review_sheets(str(project), frames) == ["qc/frames/review-1.jpg"]
    with Image.open(project / "qc/frames/review-1.jpg") as sheet:
        assert sheet.size == (1024, 624)
        assert sheet.getpixel((256, 150))[0] > 170
        assert sheet.getpixel((768, 150))[0] > 170


@pytest.mark.parametrize(
    "size, sheet_size, width",
    [((1080, 1920), (1024, 1260), 341), ((1080, 1080), (1024, 1608), 512)],
)
def test_an_upright_film_is_shown_as_large_as_a_wide_one(project, size, sheet_size, width):
    """Seen live: the frames of a vertical film were 162 pixels wide on the sheet, and the reviewer failed
    the captions of a different scene each time."""
    from PIL import Image

    frames = []
    for name in ("scene a", "scene b", "scene c", "scene d", "scene e"):
        path = f"qc/frames/{name}.png"
        (project / path).parent.mkdir(parents = True, exist_ok = True)
        Image.new("RGB", size, (200, 40, 50)).save(project / path)
        frames.append({"name": name, "scene": name[-1], "seconds": 1, "path": path})
    [rel] = qc.review_sheets(str(project), frames)
    with Image.open(project / rel) as sheet:
        assert sheet.size == sheet_size
        first = [x for x in range(width) if sheet.getpixel((x, 200))[0] > 150]
        assert len(first) > width * 0.98


@pytest.mark.parametrize("status", ["failed", "unverified", "passed"])
def test_visual_gate_and_delivery_of_exact_reviewed_bytes(storyboard_project, monkeypatch, status):
    root = storyboard_project
    code = _brief_and_storyboard(root)
    director.approve(str(root), code, by = "user (chat)", user_text = f"approvo {code}")
    runner = director.Run(str(root), session_id = None, app = "ffmpeg")
    monkeypatch.setattr(runner, "_assemble", lambda *a: None)
    export_calls = []

    def export(path):
        export_calls.append(path)
        (root / path).write_bytes(b"the measured and reviewed film")

    def measured(*a, **k):
        return {
            "passed": True,
            "defects": 0,
            "warnings": 0,
            "findings": [],
            "facts": {"review_sheets": ["qc/frames/review-1.jpg"]},
            "rules_to_check_by_eye": ["Readable title"],
        }

    monkeypatch.setattr(runner, "_export", export)
    monkeypatch.setattr(qc, "check", measured)
    monkeypatch.setattr(runner, "plan", lambda *a, **k: _visual_verdict(status))
    monkeypatch.setattr(qc, "_write_report", lambda *a: None)
    if status != "passed":
        with pytest.raises(director.PipelineError, match = "visual review"):
            runner.quality()
        assert not state.phase(runner.doc(), "qc").get("verified_draft")
        assert (root / "renders/draft.mp4").exists()
        return
    assert runner.quality()["passed"]
    assert state.phase(runner.doc(), "qc")["verified_draft"]["visual_review"]["status"] == "passed"
    assert state.phase(runner.doc(), "qc")["verified_draft"]["app"] == "ffmpeg"
    state.update(str(root), lambda doc: doc["extra"].update(apps = {"engine": "filmcraft"}))
    runner.app = "filmcraft"  # simulate a resumed run under a different preference
    runner.delivery()
    assert runner.app == "ffmpeg"
    assert export_calls == ["renders/draft.mp4"]
    assert (
        next((root / "deliver").glob("*.mp4")).read_bytes()
        == (root / "renders/draft.mp4").read_bytes()
    )
    (root / "renders/draft.mp4").write_bytes(b"changed")
    with pytest.raises(director.PipelineError, match = "draft changed"):
        runner.delivery()


def test_voice_must_fit_the_scene_and_changing_text_invalidates_take(storyboard_project):
    root = storyboard_project
    _brief_and_storyboard(root)
    too_long = _add_asset(root, "assets/generated/audio/long.wav", "audio", _wav(3.4))
    with pytest.raises(specialists.SceneError, match = "must fit"):
        specialists.change_scene(
            str(root), {"scene": "s1", "voice_asset": too_long}, by = specialists.VOICE
        )
    fits = _add_asset(root, "assets/generated/audio/short.wav", "audio", _wav(2.5))
    specialists.change_scene(str(root), {"scene": "s1", "voice_asset": fits}, by = specialists.VOICE)
    changed = specialists.change_scene(
        str(root), {"scene": "s1", "voice_text": "New words"}, by = specialists.VOICE
    )
    assert changed["voice_asset"] is None


def test_subagent_view_image_promotes_actual_pixels(project):
    from core.inference.mcp_images import count_image_parts, split_images
    from core.inference.view_image import view_image
    from core.plugins.agents import _wire_messages

    path = "qc/frame.png"
    (project / path).write_bytes(_png())
    result, pixels = split_images(view_image(path, str(project)))
    assert pixels
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "test",
                    "type": "function",
                    "function": {"name": "view_image", "arguments": json.dumps({"path": path})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "test", "content": result, "_agent_image": (path, pixels)},
    ]
    wire, seen = _wire_messages(messages, True)
    assert count_image_parts(wire, "image_url") == 1 and seen == {path}
    wire, seen = _wire_messages(messages, False)
    assert count_image_parts(wire, "image_url") == 0 and not seen


@pytest.mark.parametrize("vision", [True, False])
def test_visual_specialist_sends_pixels_to_the_model_or_refuses(project, monkeypatch, vision):
    from types import SimpleNamespace
    from core.inference import tools
    from core.inference.mcp_images import count_image_parts
    from core.plugins import agents
    import routes.inference as inference

    path = "qc/review.png"
    (project / path).write_bytes(_png())
    monkeypatch.setattr(tools, "_get_workdir", lambda *a: str(project))
    monkeypatch.setattr(
        inference,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(
            is_loaded = True,
            is_vision = vision,
            base_url = "http://localhost:12345",
            _auth_headers = {},
            context_length = 32768,
            model_identifier = "mock",
        ),
    )
    calls = []

    def post(url, headers, payload, **kw):
        calls.append(payload)
        if len(calls) == 1:
            assert "view_image" in [t["function"]["name"] for t in payload["tools"]]
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "image",
                        "type": "function",
                        "function": {"name": "view_image", "arguments": json.dumps({"path": path})},
                    }
                ],
            }
        assert count_image_parts(payload["messages"], "image_url") == 1
        return {"content": "RESULT: done", "tool_calls": []}

    monkeypatch.setattr(agents, "_post", post)
    record = agents.AgentRecord()
    reply = agents.run_agent(
        {"agent": specialists.QC, "task": f"Look at {path}"}, session_id = None, record = record
    )
    if vision:
        assert len(calls) == 2 and record.viewed_images == {path}
        assert "RESULT: done" in reply
        assert "__MCP_IMAGES__" not in repr(record.calls)
    else:
        assert not calls and not record.viewed_images
        assert "needs an active vision model" in reply


def test_visual_specialist_reserves_a_tool_free_verdict(project, monkeypatch):
    from types import SimpleNamespace
    from core.inference import tools
    from core.inference.mcp_images import count_image_parts
    from core.plugins import agents
    import routes.inference as inference

    paths = ["qc/frames/review-1.jpg", "qc/frames/review-2.jpg", "qc/frames/start.png"]
    for path in paths:
        target = project / path
        target.parent.mkdir(parents = True, exist_ok = True)
        target.write_bytes(_png())
    monkeypatch.setattr(tools, "_get_workdir", lambda *a: str(project))
    monkeypatch.setattr(
        inference,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(
            is_loaded = True,
            is_vision = True,
            base_url = "http://localhost:12345",
            _auth_headers = {},
            context_length = 32768,
            model_identifier = "mock",
        ),
    )
    calls = []

    def post(url, headers, payload, **kw):
        calls.append(payload)
        if len(calls) <= 2:
            assert [t["function"]["name"] for t in payload["tools"]] == ["view_image"]
            chosen = paths[:2] if len(calls) == 1 else paths[2:]
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"image-{path}",
                        "type": "function",
                        "function": {"name": "view_image", "arguments": json.dumps({"path": path})},
                    }
                    for path in chosen
                ],
            }
        assert len(calls) == 3 and "tools" not in payload and "tool_choice" not in payload
        assert count_image_parts(payload["messages"], "image_url") == 3
        assert "VISUAL_QC" in payload["messages"][-1]["content"]
        return {"content": "VISUAL_QC: []\nRESULT: done", "tool_calls": []}

    monkeypatch.setattr(agents, "_post", post)
    record = agents.AgentRecord()
    result = agents.run_agent(
        {"agent": specialists.QC, "task": "Inspect " + ", ".join(paths[:2])},
        session_id = None,
        record = record,
    )
    assert len(calls) == 3 and record.viewed_images == set(paths) and record.status == "completed"
    assert "VISUAL_QC" in result


@pytest.mark.parametrize("old_plan", ["different-defect", "fallback-agent", "legacy", "fresh"])
def test_director_never_resumes_an_obsolete_specialist_plan(
    storyboard_project, monkeypatch, old_plan
):
    from storage import agent_work_db

    root = storyboard_project
    seen = []
    runner = director.Run(
        str(root),
        session_id = None,
        plan_runner = lambda arguments, **kw: seen.append((arguments, kw.get("plan_id"))) or "ok",
    )
    task = {"id": "fix-voice", "agent": specialists.VOICE, "task": "Shorten scene s1"}
    first = (
        {"id": "fix-editor", "agent": specialists.EDITOR, "task": "Adjust loudness"}
        if old_plan == "different-defect"
        else task
    )
    runner.plan("qc", "fix1", "Repair draft", [first])
    first_id = seen[-1][1]
    if old_plan == "legacy":
        state.update(str(root), lambda doc: state.phase(doc, "qc").pop("plan_signatures"))
    monkeypatch.setattr(
        agent_work_db,
        "get_run",
        lambda rid: {
            "status": "cancelled",
            "tasks": [
                {
                    "key": first["id"],
                    "agent": "general-purpose" if old_plan == "fallback-agent" else first["agent"],
                    "content": first["task"],
                }
            ],
        },
    )
    runner.plan("qc", "fix1", "Repair draft", [task], fresh = old_plan == "fresh")
    assert seen[-1][1] != first_id
    assert seen[-1][0] == {"goal": "Repair draft", "tasks": [task]}


def test_qc_uses_a_fresh_plan_for_each_new_report_and_stops_without_a_fix(
    storyboard_project, monkeypatch
):
    root = storyboard_project
    _brief_and_storyboard(root)
    runner = director.Run(str(root), session_id = None)
    calls = []
    monkeypatch.setattr(runner, "plan", lambda *a, **k: calls.append((a, k)) or "unchanged")
    report = {
        "findings": [
            {
                "severity": "defect",
                "owner": specialists.VOICE,
                "check": "voice_duration",
                "message": "Voice too long",
                "clip": 0,
            }
        ]
    }
    with pytest.raises(director.PipelineError, match = "did not change any scene"):
        runner._fix("qc", 1, report)
    assert calls[0][1]["fresh"] is True
    assert calls[0][0][3][0]["agent"] == specialists.VOICE


def test_status_requires_new_qc_for_an_old_unverified_delivery(storyboard_project):
    root = storyboard_project
    code = _brief_and_storyboard(root)
    director.approve(str(root), code, by = "user (chat)", user_text = f"approvo {code}")

    def prior(doc):
        for name in ("build", "sound", "qc"):
            state.phase(doc, name)["status"] = "done"
        state.phase(doc, "delivery")["status"] = "failed"

    state.update(str(root), prior)
    result = director.status(str(root))
    assert result["next"].endswith("next phase qc")
    assert next(p for p in result["phases"] if p["phase"] == "qc")["status"] == "pending"


@pytest.mark.parametrize(
    "brief_voice, prior_voice, expected",
    [
        (None, "saved:Original narrator", "Use voice 'saved:Original narrator'"),
        ("approved-speaker", "saved:Original narrator", "Use voice 'approved-speaker'"),
        (None, None, "Do not pick a different saved voice"),
    ],
)
def test_qc_voice_repair_preserves_the_existing_speaker(
    storyboard_project, monkeypatch, brief_voice, prior_voice, expected
):
    root = storyboard_project
    _brief_and_storyboard(root)
    take = _add_asset(
        root,
        "assets/generated/voice/old.wav",
        "audio",
        _wav(3.4),
        generation = {"params": {"voice": prior_voice, "language": "it"}},
    )

    def previous(doc):
        doc["scenes"][0]["voice_asset"] = take
        if brief_voice:
            doc["brief"]["voice"] = brief_voice

    state.update(str(root), previous)
    runner = director.Run(str(root), session_id = None)
    calls = []
    monkeypatch.setattr(runner, "plan", lambda *a, **k: calls.append(a[3][0]["task"]))
    report = {
        "findings": [
            {
                "severity": "defect",
                "owner": specialists.VOICE,
                "check": "voice_duration",
                "message": "Voice too long",
                "clip": 0,
            }
        ]
    }
    with pytest.raises(director.PipelineError, match = "did not change any scene"):
        runner._fix("qc", 1, report)
    assert expected in calls[0]
    assert "language 'it'" in calls[0]


def test_mix_rules_are_technical_constraints_and_recover_the_previous_mix():
    rules, review = qc.rules_of(
        {
            "rules": [
                "Video originale a volume 0.08-0.12, narrazione 1.0, musica 0.35",
                "Voice in Italian",
            ]
        }
    )
    assert review == ["Voice in Italian"]
    assert {key: rules[key] for key in qc.MIX_FIELDS} == {
        "video_gain_min": 0.08,
        "video_gain_max": 0.12,
        "voice_gain": 1.0,
        "music_gain": 0.35,
    }
    doc = {
        "assets": [{"id": "clip", "kind": "video"}, {"id": "picture", "kind": "image"}],
        "scenes": [
            {
                "id": "s1",
                "asset": "clip",
                "volume": 0.224,
                "voice_asset": "take",
                "voice_volume": 2.24,
            },
            {"id": "s2", "asset": "picture", "volume": 0.8},
            {"id": "s3", "asset": "clip", "volume": 0.08},
        ],
        "timeline": {"music": {"volume": 0.35}},
        "phases": [
            {
                "id": "qc",
                "history": [
                    {
                        "scene": "s1",
                        "changes": {
                            "volume": {"from": 0.1, "to": 0.224},
                            "voice_volume": {"from": 1.0, "to": 2.24},
                        },
                    }
                ],
            }
        ],
    }
    assert qc.mix_corrections(doc, rules) == [{"scene": "s1", "volume": 0.1, "voice_volume": 1.0}]
    assert qc.mix_findings(doc, rules)[0]["check"] == "mix"
    doc["scenes"][0].update(volume = 0.1, voice_volume = 1)
    assert not qc.mix_corrections(doc, rules)
    assert not qc.mix_findings(doc, rules)
    doc["timeline"]["music"]["volume"] = 0.7
    assert qc.mix_findings(doc, rules)[0]["owner"] == "director"


def test_invalid_or_conflicting_mix_constraints_do_not_get_overridden():
    for style in (
        ["video_gain_min: 0.5", "video_gain_max: 0.1"],
        ["voice_gain: 1", "voice_gain: 2"],
        ["music_gain: -1"],
    ):
        with pytest.raises(qc.QcError):
            qc.rules_of({"rules": style})
    # Ambiguous prose is still presented to the reviewer, never silently dropped.
    assert qc.rules_of({"rules": ["Keep speech above music"]})[1] == ["Keep speech above music"]


def test_reviewer_distinguishes_generation_provenance_from_sensory_evidence():
    doc = {
        "scenes": [{"id": "s1", "voice_asset": "take", "voice_text": "Ciao"}],
        "assets": [
            {
                "id": "take",
                "generation": {
                    "ledger": 12,
                    "route": "local",
                    "model": "chatterbox",
                    "params": {"language": "it", "text": "Ciao", "voice": "saved:Test voice"},
                },
            }
        ],
    }
    context = qc.review_context(doc, {"facts": {}})
    assert '"voice_generation_ledger": 12' in context
    assert '"voice_language": "it"' in context
    assert '"voice_text_generated": "Ciao"' in context
    assert "not proof of explicit consent" in context
    assert "intelligibility" in context


def test_master_audio_keeps_video_and_corrects_only_the_combined_audio(tmp_path):
    """Real FFmpeg on a generated test signal, not the user's assets or a sandbox integration test."""
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    from core.media.project import quoted

    root = tmp_path
    output = root / "draft.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x90:r=15:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-shortest",
            str(output),
        ],
        check = True,
    )

    def run(command, seconds):
        result = subprocess.run(
            command, cwd = root, shell = True, capture_output = True, text = True, timeout = seconds
        )
        return (
            ("Exit code " + str(result.returncode) + ": " if result.returncode else "")
            + result.stdout
            + result.stderr
        )

    def video_hash():
        return run(
            quoted(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    "draft.mp4",
                    "-map",
                    "0:v:0",
                    "-c",
                    "copy",
                    "-f",
                    "hash",
                    "-",
                ]
            ),
            30,
        )

    before = video_hash()
    rules = {**qc.RULES, "loudness": -16.0, "loudness_tolerance": 1.0}
    result = qc.master_audio(str(root), "draft.mp4", rules, runner = run)
    assert result and result["master_gain"] > 1
    assert abs(result["after_lufs"] - rules["loudness"]) <= rules["loudness_tolerance"]
    assert video_hash() == before
    assert qc.master_audio(str(root), "draft.mp4", rules, runner = run) is None
    assert not list(root.glob(".master-*"))
    # Failed mastering never replaces the draft.
    original = output.read_bytes()

    def failed(command, seconds):
        if "alimiter" in command:
            return "Exit code 1: forced failure"
        return run(command, seconds)

    with pytest.raises(qc.QcError, match = "mastering failed"):
        qc.master_audio(str(root), "draft.mp4", {**rules, "loudness": -24.0}, runner = failed)
    assert output.read_bytes() == original
    assert not list(root.glob(".master-*"))


def test_quality_restores_explicit_mix_before_assembly_without_new_storyboard(
    storyboard_project, monkeypatch
):
    root = storyboard_project
    code = _brief_and_storyboard(root, title3 = "Fine")
    director.approve(str(root), code, by = "user (chat)", user_text = f"approvo {code}")
    # Generated audio associated with scene; no real inference for this unit test.
    voice = _add_asset(root, "assets/generated/voice.wav", "audio", _wav(1))

    def explicit_mix(doc):
        doc["style"]["rules"].append("voice_gain: 1")

    state.update(str(root), explicit_mix)
    specialists.change_scene(str(root), {"scene": "s1", "voice_asset": voice, "voice_volume": 2.24})
    runner = director.Run(str(root), session_id = None)
    before = state.fingerprint(runner.doc())
    calls = []
    monkeypatch.setattr(
        runner, "_assemble", lambda *a: calls.append(runner.doc()["scenes"][0]["voice_volume"])
    )
    monkeypatch.setattr(runner, "_export", lambda path: None)
    monkeypatch.setattr(qc, "check", lambda *a, **k: {"passed": True, "defects": 0, "warnings": 0})
    assert runner.quality()["passed"]
    assert calls == [1.0]
    assert state.fingerprint(runner.doc()) == before
    assert runner.doc()["scenes"][0]["voice_asset"] == voice


@needs_ffmpeg
def test_contrast_title_style_persists_across_qc_rebuild_without_reapproval(storyboard_project):
    from core.creative import otio
    from core.creative.pipeline import assemble, human_review

    root = storyboard_project
    code = _brief_and_storyboard(root, title3 = "Fine")
    director.approve(str(root), code, by = "user (chat)", user_text = f"approvo {code}")
    state.update(str(root), lambda doc: doc["scenes"][1].update(asset = doc["scenes"][0]["asset"]))
    before = layout.read(str(root))[0]
    with pytest.raises(specialists.SceneError, match = "title_style"):
        specialists.change_scene(str(root), {"scene": "s1", "title_style": "invalid"})
    specialists.change_scene(str(root), {"scene": "s1", "title_style": "contrast"})
    after = layout.read(str(root))[0]
    assert state.fingerprint(before) == state.fingerprint(after)
    assert human_review.production_digest(before) != human_review.production_digest(after)
    assert not director.status(str(root))["storyboard_changed_since_approval"]
    for _ in range(2):
        made = assemble.write_timeline(str(root), layout.read(str(root))[0])
        assert made["clips"][0]["title_style"] == "contrast"
        assert "title_style" not in made["clips"][2]
        restored = otio.to_media(otio.read(str(root / assemble.OTIO)))
        assert restored["clips"][0]["title_style"] == "contrast"
        assert "title_style" not in restored["clips"][2]


def _engine_registry(missing = None):
    return {
        name: {
            "capabilities": {
                cap: {
                    "ok": not (name == "filmcraft" and cap == missing),
                    "reason": "missing command",
                }
                for cap in service.PIPELINE_CAPABILITIES
            }
        }
        for name in ("filmcraft", "ffmpeg")
    }


def test_complete_engine_selection_and_strict_per_project_preference(storyboard_project):
    from core.creative import schema

    root = str(storyboard_project)
    found = _engine_registry("media.export")
    assert service.choose_timeline(root, found = found) == "ffmpeg"
    assert service.choose("timeline.import_otio", root, found = found) == "ffmpeg"
    assert service.choose("media.export", root, found = found) == "ffmpeg"
    assert service.choose_timeline(root, found = _engine_registry()) == "filmcraft"

    def engine(value):
        state.update(root, lambda doc: doc["extra"].update(apps = {"engine": value}))

    engine("filmcraft")
    with pytest.raises(service.CapabilityError, match = "media.export"):
        service.choose_timeline(root, found = found)
    with pytest.raises(service.CapabilityError, match = "missing command"):
        service.choose("media.export", root, found = found)
    engine("ffmpeg")
    assert service.choose_timeline(root, found = _engine_registry()) == "ffmpeg"
    assert service.choose("timeline.import_otio", root, found = _engine_registry()) == "ffmpeg"
    with pytest.raises(schema.SchemaError, match = "extra.apps.engine"):
        engine("some-other-engine")


def test_director_pins_import_engine_for_subsequent_assemblies(storyboard_project, monkeypatch):
    root = str(storyboard_project)
    runner = director.Run(root, session_id = None)
    calls = []
    monkeypatch.setattr(director.assemble, "write_timeline", lambda *a: None)

    def load(workdir, app):
        calls.append(app)
        return {"app": app or "ffmpeg"}

    monkeypatch.setattr(director.assemble, "load_into_app", load)
    runner._assemble("build", "initial")
    state.update(root, lambda doc: doc["extra"].update(apps = {"engine": "filmcraft"}))
    runner._assemble("qc", "rebuild")
    assert calls == [None, "ffmpeg"]
    assert runner.app == "ffmpeg"


def _variant_storyboard(root):
    director.set_brief(
        str(root),
        {
            "goal": "three formats",
            "duration_seconds": 3,
            "formats": ["16:9", "9:16", "1:1", "vertical 9:16"],
        },
    )
    doc = layout.read(str(root))[0]
    asset = next(a for a in doc["assets"] if a["kind"] == "image")
    return director.set_storyboard(
        str(root),
        {"scenes": [{"duration_seconds": 3, "asset": asset["id"], "title_text": "Format test"}]},
        [],
    )["code"]


@needs_ffmpeg
def test_independent_variant_drafts_do_not_change_main_or_approval(storyboard_project, monkeypatch):
    from core.creative import otio
    from core.creative.apps.contract import Result
    from core.creative.pipeline import variants

    root = storyboard_project
    code = _variant_storyboard(root)
    with pytest.raises(variants.VariantError, match = "approve"):
        variants.render(str(root), "vertical", "9:16")
    director.approve(str(root), code, by = "user (chat)", user_text = f"approvo {code}")
    doc = layout.read(str(root))[0]
    assert director.assemble.frame_sizes(doc) == [(1280, 720), (720, 1280), (1080, 1080)]
    assert director.assemble.frame_size(doc) == (1280, 720)
    manifest_before = (root / "creative.json").read_bytes()
    main_before = (
        (root / "timeline/main.otio").read_bytes()
        if (root / "timeline/main.otio").exists()
        else None
    )
    calls = []
    monkeypatch.setattr(service, "choose_timeline", lambda *a, **k: "ffmpeg")

    def serve(capability, params, workdir, *, app):
        calls.append((capability, params, app))
        if capability == "media.export":
            (root / params["out"]).write_bytes(b"fixture video")
        return Result(True, capability, app)

    monkeypatch.setattr(service, "run", serve)
    for name, fmt, size, framing in (
        ("vertical", "9:16", "720x1280", "contain"),
        ("square", "1:1", "1080x1080", "contain"),
        ("vertical-fill", "9:16", "720x1280", "cover"),
        # Asked for once the film is done: the brief, and with it the approval, stay as they are.
        ("not-in-the-brief", "1080x1920", "1080x1920", "contain"),
    ):
        result = variants.render(str(root), name, fmt, framing)
        assert result["framing"] == framing
        assert result["status"] == "draft" and result["qc"] == "not_reviewed"
        assert result["size"] == size
        roundtrip = otio.to_media(
            otio.read(str(root / result["timeline"])), otio_dir = f"renders/variants/{name}"
        )
        assert roundtrip.get("framing", "contain") == framing
        own = next(a["path"] for a in doc["assets"] if a["id"] == doc["scenes"][0]["asset"])
        shown = roundtrip["clips"][0]["file"]
        # Shown whole in another shape, it is on a blurred copy of itself; the original is not touched.
        assert roundtrip["size"] == size
        assert shown == own if framing == "cover" else shown.startswith("renders/look/")
        assert (root / result["film"]).is_file()
        with pytest.raises(qc.QcError, match = "independent quality control"):
            qc.check(str(root), film = result["film"])
        assert calls[-2][1]["project"] == calls[-1][1]["project"] == result["project"]
        assert calls[-2][2] == calls[-1][2] == "ffmpeg"
    entries = {item["sequence"]: item for item in variants.catalog(str(root), doc)}
    assert entries["vertical-fill"]["framing"] == "cover"
    # Previously published drafts did not have this field.
    old_manifest = root / "renders/variants/vertical/manifest.json"
    old = json.loads(old_manifest.read_text())
    old.pop("framing")
    old_manifest.write_text(json.dumps(old))
    assert (
        next(item for item in variants.catalog(str(root), doc) if item["sequence"] == "vertical")[
            "framing"
        ]
        == "contain"
    )
    with pytest.raises(variants.VariantError, match = "framing"):
        variants.render(str(root), "bad-framing", "9:16", "stretch")
    assert not (root / "renders/variants/bad-framing").exists()
    with pytest.raises(variants.VariantError, match = "already exists"):
        variants.render(str(root), "vertical", "9:16")
    for wrong in ("vertical", "1080", "", None, "1080x1920; rm -rf"):
        with pytest.raises(variants.VariantError, match = "format must be a frame size"):
            variants.render(str(root), "other", wrong)
    with pytest.raises(variants.VariantError, match = "even"):
        variants.render(str(root), "other", "1081x1921")
    with pytest.raises(variants.VariantError, match = "4096"):
        variants.render(str(root), "other", "9000x9000")
    assert not (root / "renders/variants/other").exists()
    with pytest.raises(variants.VariantError, match = "sequence must be"):
        variants.render(str(root), "../escape", "9:16")
    assert (root / "creative.json").read_bytes() == manifest_before
    if main_before is not None:
        assert (root / "timeline/main.otio").read_bytes() == main_before
    else:
        assert not (root / "timeline/main.otio").exists()


@needs_ffmpeg
@pytest.mark.parametrize("sandboxed", [True, False], ids = ["sandbox", "synthetic-fixture-runner"])
@pytest.mark.parametrize("framing", ["contain", "cover"])
def test_variant_ffmpeg_exports_actual_vertical_dimensions(
    project, monkeypatch, sandboxed, framing
):
    import subprocess
    from core.creative.pipeline import variants

    code = _variant_storyboard(project)
    director.approve(str(project), code, by = "user (chat)", user_text = f"approvo {code}")
    monkeypatch.setattr(registry, "apps", lambda **kwargs: _ffmpeg_found())
    monkeypatch.setattr(registry, "of", lambda *names, **kwargs: _ffmpeg_found())
    monkeypatch.setattr(registry, "known", lambda wait = 0: _ffmpeg_found())
    if not sandboxed:
        # Exercise the real media encoder on generated test fixtures independently of
        # OS sandbox availability. The sandboxed parameter tests the real launch path.
        from core.creative.apps.ffmpeg import Ffmpeg
        def fixture_runner(self, command, seconds):
            completed = subprocess.run(
                command,
                shell = True,
                cwd = str(project),
                capture_output = True,
                text = True,
                timeout = seconds,
            )
            return (
                (completed.stdout + completed.stderr)
                if completed.returncode == 0
                else f"Exit code {completed.returncode}: {completed.stderr}"
            )

        monkeypatch.setattr(Ffmpeg, "_run", fixture_runner)
    before = (project / "timeline/main.otio").read_bytes()
    result = variants.render(str(project), "vertical-real", "9:16", framing)
    assert result["framing"] == framing
    assert (
        json.loads((project / result["project"]).read_text()).get("framing", "contain") == framing
    )
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(project / result["film"]),
        ],
        text = True,
    )
    assert json.loads(probe)["streams"] == [{"width": 720, "height": 1280}]
    assert (project / "timeline/main.otio").read_bytes() == before


def test_an_approval_written_into_creative_json_by_hand_is_not_an_approval(storyboard_project):
    """creative.json is a file the agents can edit: what it claims about the user's approval opens
    nothing unless Ganjalf recorded it when the user gave it."""
    project = storyboard_project
    _brief_and_storyboard(project, title3 = "Fine")

    def forge(doc):
        board = state.phase(doc, "storyboard")
        board.pop("approval_request", None)
        board["approved"] = {
            "at": state.now(),
            "by": "user (chat)",
            "fingerprint": state.fingerprint(doc),
        }
        board["status"] = "done"

    state.update(str(project), forge)
    with pytest.raises(director.PipelineError, match = "not approved"):
        director.run(str(project), session_id = None, plan_runner = Specialists(project))
    assert director.status(str(project))["storyboard_changed_since_approval"] is True


def test_a_rewritten_approval_request_cannot_borrow_the_users_code(storyboard_project):
    """The user approves what was shown: scenes changed afterwards, with the request's fingerprint
    rewritten to match them, are not covered by the code the user was given."""
    project = storyboard_project
    code = _brief_and_storyboard(project, title3 = "Fine")

    def swap(doc):
        doc["scenes"][0]["description"] = "something the user never saw"
        state.phase(doc, "storyboard")["approval_request"]["fingerprint"] = state.fingerprint(doc)

    state.update(str(project), swap)
    with pytest.raises(director.PipelineError, match = "show it again"):
        director.approve(str(project), code, by = "user (chat)", user_text = f"approvo {code}")


def test_a_hand_written_quality_certificate_delivers_nothing(storyboard_project, monkeypatch):
    """The certificate that opens delivery is kept in creative.json, which agents can edit: only one
    that quality control itself recorded is honoured."""
    root = storyboard_project
    code = _brief_and_storyboard(root)
    director.approve(str(root), code, by = "user (chat)", user_text = f"approvo {code}")
    runner = director.Run(str(root), session_id = None, app = "ffmpeg")
    monkeypatch.setattr(runner, "_assemble", lambda *a: None)
    monkeypatch.setattr(qc, "_write_report", lambda *a: None)
    monkeypatch.setattr(qc, "check", lambda *a, **k: {"passed": True, "facts": {}})
    (root / "renders").mkdir(exist_ok = True)
    (root / "renders/draft.mp4").write_bytes(b"a film nobody measured or looked at")
    certificate = {
        "sha256": creative_assets.sha256_of(str(root / "renders/draft.mp4")),
        "manifest": runner._production_digest(),
        "visual_review": {"status": "passed", "checks": []},
    }
    state.update(str(root), lambda doc: state.phase(doc, "qc").update(verified_draft = certificate))
    with pytest.raises(director.PipelineError, match = "run quality control again"):
        runner.delivery()
    assert not list((root / "deliver").glob("*.mp4"))


def test_asking_for_changes_withdraws_the_recorded_approval(storyboard_project):
    """Putting the old creative.json back afterwards does not bring the approval back."""
    project = storyboard_project
    code = _brief_and_storyboard(project, title3 = "Fine")
    director.approve(str(project), code, by = "user (chat)", user_text = f"approvo {code}")
    saved = (project / "creative.json").read_bytes()
    director.ask_changes(str(project), "shorter, please")
    (project / "creative.json").write_bytes(saved)
    with pytest.raises(director.PipelineError, match = "not approved"):
        director.run(str(project), session_id = None, plan_runner = Specialists(project))


def test_a_long_film_is_split_into_tasks_a_specialist_can_finish():
    """30 scenes are four independent tasks, none over the per-task size, none lost or repeated."""
    lines = [f"- scene s{n}" for n in range(1, 31)]
    tasks = director._tasks("pictures", specialists.GRAPHICS, "Do these:\n", lines)  # noqa: SLF001
    assert [t["id"] for t in tasks] == ["pictures", "pictures-2", "pictures-3", "pictures-4"]
    assert not any("depends_on" in t for t in tasks)
    given = [line for t in tasks for line in t["task"].split("\n")[1:]]
    assert given == lines
    assert max(len(t["task"].split("\n")) - 1 for t in tasks) == director.SCENES_PER_TASK
    short = director._tasks("voice", specialists.VOICE, "Do these:\n", lines[:3])  # noqa: SLF001
    assert [t["id"] for t in short] == ["voice"]


def test_a_variant_cut_short_is_not_shown_as_still_rendering(storyboard_project):
    project = storyboard_project
    _brief_and_storyboard(project, title3 = "Fine")
    folder = project / "renders" / "variants" / "broken"
    folder.mkdir(parents = True)
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "sequence": "broken",
                "size": "640x360",
                "app": "ffmpeg",
                "status": "building",
                "qc": "not_reviewed",
                "production": "0" * 64,
                "media": "renders/variants/broken/timeline.media.json",
                "timeline": "renders/variants/broken/timeline.otio",
                "project": "renders/variants/broken/edit.json",
            }
        ),
        encoding = "utf-8",
    )
    doc, _, _ = layout.read(str(project))
    (item,) = director.variants.catalog(str(project), doc)
    assert item["status"] == "failed" and "interrupted" in item["error"]


def test_three_specialists_editing_at_once_keep_each_others_work(storyboard_project):
    """M9: editor, graphics and voice change the same project at the same moment, through the very
    function their tool uses."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    project = str(storyboard_project)
    _brief_and_storyboard(storyboard_project, title3 = "Fine")
    together = Barrier(3)
    edits = [
        ("s1", specialists.EDITOR, "volume", [0.1 * n for n in range(1, 13)]),
        ("s2", specialists.GRAPHICS, "title_text", [f"Title {n}" for n in range(1, 13)]),
        ("s3", specialists.VOICE, "voice_text", [f"Line {n}" for n in range(1, 13)]),
    ]

    def work(scene: str, agent: str, key: str, values: list) -> None:
        for value in values:
            together.wait(timeout = 30)
            specialists.change_scene(project, {"scene": scene, key: value}, by = agent)
            # Its own last change is still there, whatever the others wrote meanwhile.
            current = state.scene_by_id(layout.read(project)[0], scene)
            assert current[key] == value

    with ThreadPoolExecutor(max_workers = 3) as pool:
        for future in [pool.submit(work, *edit) for edit in edits]:
            future.result(timeout = 60)
    doc = layout.read(project)[0]
    for scene, _, key, values in edits:
        assert state.scene_by_id(doc, scene)[key] == values[-1]


@needs_ffmpeg
@pytest.mark.parametrize(
    "extra, expected",
    [
        ({}, "warning"),
        ({"voice_text": "Benvenuti"}, "defect"),
    ],
    ids = ["nothing to hear in the storyboard", "a voice line was approved"],
)
@pytest.mark.parametrize("track", ["silent track", "no track"])
def test_silence_is_a_defect_only_when_the_storyboard_has_sound(project, track, extra, expected):
    """Found on the user's PC: a film approved without voice or music failed quality control for being
    silent, and the voice specialist then tried to invent spoken lines for it."""
    picture = _add_asset(project, "assets/generated/images/a.png", "image", _png())

    def apply(doc: dict) -> None:
        doc["scenes"] = [{"id": "s1", "duration_seconds": 2.0, "asset": picture, **extra}]
        doc.setdefault("timeline", {}).pop("music", None)

    state.update(str(project), apply)
    sound = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"] if track == "silent track" else []
    (project / "renders").mkdir(exist_ok = True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=30:d=2"]
        + sound
        + ["-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p"]
        + (["-c:a", "aac"] if sound else [])
        + [str(project / "renders" / "draft.mp4")],
        check = True,
    )

    report = qc.check(str(project), film = "renders/draft.mp4", inspected = {"seconds": 2.0})

    said = [f for f in report["findings"] if f["check"] == "sound"]
    assert [f["severity"] for f in said] == [expected], said


@needs_ffmpeg
def test_an_hdr_video_is_cut_from_a_normal_range_copy(project):
    """Found on the user's PC: iPhone footage (HLG) was laid out as it was, so the film came out pale
    with burnt skies. HLG puts reference white at 75% of the signal: the filmic curve keeps it a light
    grey, with room above it for skies and highlights."""
    from core.creative.apps.ffmpeg import Ffmpeg
    from core.creative.pipeline import assemble

    clip = project / "assets" / "source" / "phone.mov"
    clip.parent.mkdir(parents = True, exist_ok = True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0xBFBFBF:s=320x180:r=30:d=1"]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p10le", "-color_primaries", "bt2020"]
        + ["-color_trc", "arib-std-b67", "-colorspace", "bt2020nc", str(clip)],
        check = True,
    )
    hdr = _add_asset(project, "assets/source/phone.mov", "video", clip.read_bytes())
    doc = state.update(
        str(project),
        lambda doc: doc.update(scenes = [{"id": "s1", "duration_seconds": 1.0, "asset": hdr}]),
    )
    doc = layout.read(str(project))[0]
    before = clip.read_bytes()
    run = Ffmpeg(str(project))._run

    used = assemble.media_project(str(project), doc, run = run)["clips"][0]["file"]

    assert used.startswith("renders/sdr/") and clip.read_bytes() == before
    made = project / used
    transfer = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"]
        + ["stream=color_transfer", "-of", "default=nw=1:nk=1", str(made)],
        capture_output = True,
        text = True,
        check = True,
    ).stdout.strip()
    assert transfer == "bt709"
    pixel = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(made), "-frames:v", "1", "-vf", "crop=2:2:100:100"]
        + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output = True,
        check = True,
    ).stdout
    assert 175 <= pixel[0] <= 205, pixel[0]
    stamp = made.stat().st_mtime_ns
    assert assemble.media_project(str(project), doc, run = run)["clips"][0]["file"] == used
    assert made.stat().st_mtime_ns == stamp  # made once


def test_an_indented_visual_verdict_is_read():
    """Found on the user's PC: the local reviewer pretty-printed its array and was not understood."""
    from core.creative.pipeline import qc

    head = "Plan cs-1: 1/1 tasks completed.\n\nIts report:\nVISUAL_QC: "
    verdict = '[\n  {\n    "id": 1,\n    "status": "passed",\n    "reason": "cut1"\n  }\n]'

    assert qc.visual_result(head + verdict + "\nRESULT: done", ["r"])["status"] == "passed"
    assert qc.visual_result(head + verdict + " but not really", ["r"])["status"] == "incomplete"
    assert qc.visual_result(head + verdict[:-1] + "\nRESULT: done", ["r"])["status"] == "incomplete"


@pytest.mark.parametrize(
    ("lengths", "wanted", "left"),
    [
        ([5, 6, 5, None], 20, 4),
        ([5, None, 5, None], 20, None),  # two of them: nobody can tell
        ([10, 10, None], 20, None),  # nothing left
        ([2, None], 60, None),  # a minute for one scene is not what was meant
        ([5, "6", None], 20, None),
    ],
)
def test_the_one_scene_without_a_length_gets_what_is_left(lengths, wanted, left):
    scenes = [{} if n is None else {"duration_seconds": n} for n in lengths]
    assert director._the_rest(scenes, wanted) == ({} if left is None else {"seconds": left})


def _only_music(root, volume, song):
    doc = layout.read(str(root))[0]
    ids = {a["path"].rsplit("/", 1)[-1]: a["id"] for a in doc["assets"]}
    scenes = [
        {"id": "s1", "duration_seconds": 4, "prompt": "a blue sky"},
        {"id": "s2", "duration_seconds": 4, "asset": ids["logo.png"], "title_text": "Fine"},
    ]
    music = {"asset": song, "start": 0, "at": 0, "duration_seconds": 8, "volume": volume}
    made = director.set_storyboard(
        str(root),
        {"scenes": scenes, "music": music},
        [{"role": "user", "content": "make the storyboard"}],
    )
    code = made["code"]
    director.approve(str(root), code, by = "user (chat)", user_text = f"approvo {code}")

    def picture(doc):
        doc["scenes"][0]["asset"] = ids["logo.png"]

    state.update(str(root), picture)


@needs_ffmpeg
def test_music_asked_lower_is_lower_in_the_film(storyboard_project):
    """Seen live: with nothing but music in the film, the levelling at the end gave back what was taken."""
    import subprocess

    root = storyboard_project
    song = _add_asset(root, "assets/generated/song.wav", "audio", _wav(12))
    _brief_and_storyboard(root, title3 = "Fine")

    def target():
        return qc.rules_for(layout.read(str(root))[0])[0]["loudness"]

    _only_music(root, 0.9, song)
    usual = target()
    assert usual == -20  # what this project's own rules ask for
    # Written again in the storyboard, or changed on the approved one: the same film, that much lower.
    _only_music(root, 0.6, song)
    assert target() == pytest.approx(usual - 3.5)
    assert specialists.scene_tool({"scene": "music", "volume": 0.45}, str(root)).startswith("Music")
    assert target() == pytest.approx(usual - 6)

    def run(command, timeout):
        said = subprocess.run(command, shell = True, cwd = root, capture_output = True, text = True)
        return said.stdout + said.stderr

    (root / "renders").mkdir(exist_ok = True)
    subprocess.run(
        "ffmpeg -v error -y -f lavfi -i color=c=blue:s=320x180:d=8 -f lavfi -i "
        "sine=frequency=440:duration=8 -shortest renders/film.mp4",
        shell = True,
        cwd = root,
        check = True,
    )
    rules = qc.rules_for(layout.read(str(root))[0])[0]
    rules["loudness_tolerance"] = 0.5
    qc.master_audio(str(root), "renders/film.mp4", rules, runner = run)
    assert qc._loudness("renders/film.mp4", run) == pytest.approx(usual - 6, abs = 0.5)

    # A clip with no sound of its own, as the generated ones are, is a picture; one that may be heard is not.
    for name, sound, wanted in (
        ("mute", "", usual - 6),
        ("wind", "-f lavfi -i anoisesrc=d=4", usual),
    ):
        path = f"assets/generated/{name}.mp4"
        run(f"ffmpeg -v error -y -f lavfi -i color=c=red:s=320x180:d=4 {sound} {path}", 60)
        clip = _add_asset(root, path, "video", (root / path).read_bytes())
        state.update(str(root), lambda doc, clip = clip: doc["scenes"][0].update(asset = clip))
        doc = layout.read(str(root))[0]
        assert qc.rules_for(doc, run)[0]["loudness"] == pytest.approx(wanted)
        assert qc.rules_for(doc)[0]["loudness"] == usual  # not looked at: not assumed
    ids = {a["path"].rsplit("/", 1)[-1]: a["id"] for a in doc["assets"]}
    state.update(str(root), lambda doc: doc["scenes"][0].update(asset = ids["logo.png"]))

    # With a voice in the film the balance changes, not how loud the film is.
    voice = _add_asset(root, "assets/generated/narration.wav", "audio", _wav(2))
    state.update(str(root), lambda doc: doc["scenes"][0].update(voice_asset = voice))
    assert target() == usual
    state.update(str(root), lambda doc: doc["scenes"][0].pop("voice_asset"))
    # Asked for the impossible, it stops where a film is still heard and is not distorted.
    specialists.scene_tool({"scene": "music", "volume": 8}, str(root))
    assert target() == qc.MUSIC_LUFS[1]
    specialists.scene_tool({"scene": "music", "volume": 0.001}, str(root))
    assert target() == qc.MUSIC_LUFS[0]
    # Another music starts from the usual loudness.
    other = _add_asset(root, "assets/generated/other.wav", "audio", _wav(12))
    _only_music(root, 0.3, other)
    assert target() == usual


def test_a_new_film_can_do_without_the_voice_of_the_one_before(storyboard_project):
    root = str(storyboard_project)
    film = {"goal": "a shop", "duration_seconds": 10}
    assert director.set_brief(root, {**film, "voice": "ready:F2"})["voice"] == "ready:F2"
    assert director.set_brief(root, film)["voice"] == "ready:F2"
    assert "voice" not in director.set_brief(root, {**film, "voice": ""})


@pytest.mark.parametrize(
    "said, told",
    [
        ("le scritte che entrano animate anche sopra le foto", True),
        ("I want animated titles", True),
        ("un video che racconti l'anima della bottega, con gli animali", False),
    ],
)
def test_moving_words_asked_for_are_not_left_still(storyboard_project, monkeypatch, said, told):
    """Seen live: asked twice, the captions stood still and the user was told they were animated."""
    from core.creative.apps import cards

    monkeypatch.setattr(cards, "available", lambda: None)
    root = str(storyboard_project)
    director.set_brief(root, {"goal": "a shop", "duration_seconds": 8})
    scenes = [
        {"id": "s1", "duration_seconds": 4, "prompt": "a window", "title_text": "Di notte"},
        {"id": "s2", "duration_seconds": 4, "prompt": "a candle", "card": {"title": "Lume"}},
    ]
    branch = [{"role": "user", "content": said}]
    out = director.set_storyboard(root, {"scenes": scenes}, branch)
    assert ("moving_words" in out) is told
    if told:
        assert "title_text of s1 stands still" in out["moving_words"]
        scenes[0].pop("title_text")
        scenes[0]["card"] = {"title": "Di notte", "place": "bottom"}
        assert "moving_words" not in director.set_storyboard(root, {"scenes": scenes}, branch)
        # Where cards cannot be made, there is nothing to send the model back for.
        monkeypatch.setattr(cards, "available", lambda: "not installed")
        still = [{"id": "s1", "duration_seconds": 8, "prompt": "x", "title_text": "Di notte"}]
        assert "moving_words" not in director.set_storyboard(root, {"scenes": still}, branch)
