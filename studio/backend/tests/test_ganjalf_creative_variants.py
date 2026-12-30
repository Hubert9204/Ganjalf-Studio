# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio: a film in another shape is followed, measured, looked at and delivered by
itself. Real FFmpeg; the reviewer that sees pictures is replaced by one that reads the pixels."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.creative import assets as creative_assets, layout  # noqa: E402
from core.creative.apps import registry  # noqa: E402
from core.creative.pipeline import (  # noqa: E402
    approvals,
    director,
    human_review,
    look,
    qc,
    subjects,
    variants,
)
from test_ganjalf_creative_apps import apps_home, project  # noqa: E402,F401 - fixtures
from test_ganjalf_creative_pipeline import _ffmpeg_found  # noqa: E402

needs_tools = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason = "needs FFmpeg and ffprobe"
)


def test_a_clip_is_looked_at_more_than_once_and_a_picture_once():
    assert subjects.moments("image", 9) == [0.0]
    assert subjects.moments("video", 2) == [0.0, 1.9]
    assert len(subjects.moments("video", 60)) == 5 and subjects.moments("video", 60)[-1] == 59.9


def test_the_answer_is_read_by_tile_and_what_is_wrong_is_left_out():
    shown = [
        {"tile": 1, "scene": "a", "seconds": 0.0},
        {"tile": 2, "scene": "a", "seconds": 2.0},
        {"tile": 3, "scene": "b", "seconds": 0.0},
    ]
    said = (
        "Plan x: 1/1 tasks completed.\n**SUBJECTS:** "
        '[{"tile": 1, "x": 2, "y": 4}, {"tile": 2, "x": 8, "y": 4.2}, {"tile": 3, "x": 40, "y": 1},'
        ' {"tile": 9, "x": 1, "y": 1}, "no"]\nRESULT: done'
    )
    assert subjects.answer(said, shown) == {"a": [(0.0, 0.2, 0.4), (2.0, 0.8, 0.4)]}
    assert subjects.answer("SUBJECTS: nothing", shown) == {}
    assert subjects.answer(None, shown) == {}


def _movie(path: Path, position: str) -> None:
    """A red square on grey: ``position`` is its x in the 640 wide frame."""
    graph = f"color=gray:s=640x360:d=3:r=30[b];color=red:s=60x60:d=3:r=30[r];[b][r]overlay=x='{position}':y=150[v]"
    subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-y", "-filter_complex", graph),
            *("-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-map", "[v]", "-map", "0:a"),
            *("-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)),
        ],
        check = True,
    )


def _red(picture) -> float | None:
    """The middle of what is red, 0 to 1 across; None when there is none."""
    picture = picture.convert("RGB")
    found = [
        x
        for x in range(0, picture.width, 2)
        for y in range(0, picture.height, 4)
        if (lambda p: p[0] > 150 and p[1] < 90 and p[2] < 90)(picture.getpixel((x, y)))
    ]
    return sum(found) / len(found) / picture.width if found else None


def _shot(film: Path, at: float):
    import io

    from PIL import Image

    data = subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-ss", str(at), "-i", str(film), "-frames:v", "1"),
            *("-f", "image2pipe", "-c:v", "png", "-"),
        ],
        check = True,
        capture_output = True,
    ).stdout
    return Image.open(io.BytesIO(data))


@needs_tools
def test_the_cut_follows_a_subject_that_crosses_the_picture(tmp_path):
    _movie(tmp_path / "a.mp4", "20+180*t")
    crop = look.following([(0.0, 0.08, 0.5), (2.9, 0.9, 0.5)], (720, 1280))
    subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-y", "-i", str(tmp_path / "a.mp4")),
            *("-vf", f"{crop},scale=180:320", str(tmp_path / "b.mp4")),
        ],
        check = True,
    )
    for at in (0.1, 1.0, 2.0, 2.8):
        place = _red(_shot(tmp_path / "b.mp4", at))
        assert place is not None and 0.05 < place < 0.95, at


@pytest.fixture
def film(project, monkeypatch):
    """An approved storyboard of a picture and a clip whose subjects are far from the middle."""
    from PIL import Image, ImageDraw

    found = _ffmpeg_found()
    monkeypatch.setattr(registry, "apps", lambda fresh = False, prober = None: found)
    monkeypatch.setattr(registry, "of", lambda *names, **kwargs: found)
    monkeypatch.setattr(registry, "known", lambda wait = 0: found)
    source = project.parent / "subjects"
    source.mkdir()
    picture = Image.new("RGB", (1280, 720), "gray")
    ImageDraw.Draw(picture).rectangle((60, 300, 200, 440), fill = "red")
    picture.save(source / "left.png")
    _movie(source / "walk.mp4", "20+180*t")
    doc, sha, _ = layout.read(str(project))
    names = ("left.png", "walk.mp4")
    creative_assets.import_files(str(project), doc, [str(source / n) for n in names])
    layout.write(str(project), doc, expect = sha)
    ids = {a["path"].rsplit("/", 1)[-1]: a["id"] for a in layout.read(str(project))[0]["assets"]}
    director.set_brief(
        str(project),
        {
            "goal": "two shapes",
            "title": "Il quadrato rosso",
            "duration_seconds": 6,
            "formats": ["16:9", "9:16"],
        },
    )
    scenes = [
        {"id": "s1", "duration_seconds": 3, "asset": ids["left.png"], "motion": "still"},
        {"id": "s2", "duration_seconds": 3, "asset": ids["walk.mp4"], "transition": "cut"},
    ]
    code = director.set_storyboard(str(project), {"scenes": scenes, "opening": "cut"}, [])["code"]
    director.approve(str(project), code, by = "user (chat)", user_text = f"approvo {code}")
    return project


def _reviewer(
    root: Path,
    seen: list,
    verdict: str = "passed",
):
    """Reads the red square from the tiles it is given, as a model that sees would."""

    def plan(self, name, step, goal, tasks, **_):
        task = tasks[0]["task"]
        seen.append(step)
        if step != "subjects":
            rules = len(re.findall(r"^\d+\. ", task, re.M))
            checks = [
                {"id": i, "status": verdict, "reason": "frame cut1-after"}
                for i in range(1, rules + 1)
            ]
            return "Plan x: 1/1 tasks completed.\nVISUAL_QC: " + json.dumps(checks)
        doc = layout.read(str(root))[0]
        shown = subjects.sheets(str(root), doc, (720, 1280))
        from PIL import Image

        said = []
        for entry in shown:
            sheet = Image.open(root / entry["sheet"])
            (width, height), margin = subjects._TILE, subjects._MARGIN
            place = (entry["tile"] - 1) % subjects.PER_SHEET
            box = (margin, place * (height + 2 * margin) + margin)
            tile = sheet.crop((*box, box[0] + width, box[1] + height))
            said.append({"tile": entry["tile"], "x": round(_red(tile) * 10, 1), "y": 5})
        return "Plan x: 1/1 tasks completed.\nSUBJECTS: " + json.dumps(said)

    return plan


@needs_tools
@pytest.mark.parametrize("verdict", ["passed", "failed", "unverified"])
def test_a_variant_is_judged_and_delivered_by_itself(film, monkeypatch, verdict):
    seen: list = []
    monkeypatch.setattr(director.Run, "plan", _reviewer(film, seen, verdict))
    main = film / "qc" / "report.json"
    before = main.read_bytes() if main.exists() else None
    made = director.Run(str(film), session_id = None).variant("vertical", "9:16", "cover")
    assert seen == ["subjects", "variant-vertical"]
    assert made["follows"] == ["s1", "s2"] and made["size"] == "720x1280"
    for at in (1.0, 3.2, 4.0, 4.9):  # both the still subject and the one that walks
        place = _red(_shot(film / made["film"], at))
        assert place is not None and 0.05 < place < 0.95, at
    report = json.loads((film / "renders/variants/vertical/qc/report.json").read_text("utf-8"))
    assert report["film"] == made["film"] and report["facts"]["frames"]
    assert (main.read_bytes() if main.exists() else None) == before
    [entry] = variants.catalog(str(film), layout.read(str(film))[0])
    assert not entry["stale"]
    if verdict == "passed":
        assert made["qc"] == entry["qc"] == "passed"
        assert made["delivered"] == "deliver/variants/il-quadrato-rosso-720x1280-v1.mp4"
        assert (film / made["delivered"]).read_bytes() == (film / made["film"]).read_bytes()
    else:
        assert made["qc"] == entry["qc"] == ("failed" if verdict == "failed" else "incomplete")
        assert "delivered" not in made and not (film / "deliver" / "variants").exists()
        with pytest.raises(variants.VariantError, match = "no valid quality control"):
            variants.deliver(str(film), "vertical", "x")


@needs_tools
def test_an_unfinished_review_is_taken_up_again_without_a_new_render(film, monkeypatch):
    seen: list = []
    monkeypatch.setattr(director.Run, "plan", _reviewer(film, seen, "unverified"))
    run = director.Run(str(film), session_id = None)
    run.variant("vertical", "9:16", "cover")
    first = (film / "renders/variants/vertical/draft.mp4").stat().st_mtime_ns
    monkeypatch.setattr(director.Run, "plan", _reviewer(film, seen))
    again = run.variant("vertical", "9:16", "cover")
    assert again["qc"] == "passed" and seen.count("subjects") == 1
    assert (film / "renders/variants/vertical/draft.mp4").stat().st_mtime_ns == first


@needs_tools
def test_what_passed_and_has_not_changed_is_not_judged_again(film, monkeypatch):
    """Seen live: with only the closing card changed, two scenes that nobody had touched were failed, and
    the model made them darker for no reason of the user's."""
    seen: list = []
    asked: list = []
    answers = _reviewer(film, seen)

    def plan(self, name, step, goal, tasks, **kwargs):
        if step != "subjects":
            asked.append(tasks[0]["task"])
        return answers(self, name, step, goal, tasks, **kwargs)

    monkeypatch.setattr(director.Run, "plan", plan)
    run = director.Run(str(film), session_id = None)
    assert run.variant("first", "9:16", "cover")["qc"] == "passed"
    assert "Pixel for pixel" not in asked[-1]
    darker = [{"id": "s2", "look": {"brightness": -0.4}}]
    assert run.variant("second", "9:16", "cover", darker)["qc"] == "passed"
    assert re.findall(r"passed this rule: ([^.]*)\.", asked[-1]) == ["scene s1"]


def _held(film, sequence: str) -> dict:
    path = film / "renders/variants" / sequence / "qc/report.json"
    shown = json.loads(path.read_text("utf-8"))["facts"]["on_sheets"]
    return {
        name: approvals.already_seen(str(film), digest, variants.WHOLE_SUBJECT)
        for name, digest in qc.frames_digests(str(film), shown).items()
    }


@needs_tools
@pytest.mark.parametrize(
    "named, held",
    [
        (["scene s2"], {"scene s1": True, "scene s2": False}),
        # Without the names, or with one that is not on the sheet, nothing is taken as good.
        (None, {"scene s1": False, "scene s2": False}),
        (["scene s9"], {"scene s1": False, "scene s2": False}),
        ("scene s2", {"scene s1": False, "scene s2": False}),
    ],
)
def test_a_failure_says_which_frames_and_the_others_hold(film, monkeypatch, named, held):
    def failing(names):
        def plan(self, name, step, goal, tasks, **_):
            if step == "subjects":
                return "Plan x: 1/1 tasks completed.\nSUBJECTS: []"
            check = {"id": 1, "status": "failed", "reason": "cut", "frames": names}
            return "Plan x: 1/1 tasks completed.\nVISUAL_QC: " + json.dumps([check])

        return plan

    monkeypatch.setattr(director.Run, "plan", failing(named))
    run = director.Run(str(film), session_id = None)
    assert run.variant("first", "9:16", "cover")["qc"] == "failed"
    assert _held(film, "first") == held
    if not held["scene s1"]:
        return
    # The next one is failed for a frame that is the same, pixel for pixel, as one that passed; then
    # for one that changed.
    darker = [{"id": "s2", "look": {"brightness": -0.4}}]
    monkeypatch.setattr(director.Run, "plan", failing(["scene s1", "scene s2"]))
    assert run.variant("second", "9:16", "cover", darker)["qc"] == "failed"
    monkeypatch.setattr(director.Run, "plan", failing(["scene s1"]))
    lighter = [{"id": "s2", "look": {"brightness": -0.2}}]
    assert run.variant("third", "9:16", "cover", lighter)["qc"] == "passed"


def test_a_frame_is_known_by_its_label_its_scene_or_its_file():
    shown = [
        {"name": "scene s1", "scene": "s1", "path": "qc/frames/scene-1.png"},
        {"name": "scene 2", "scene": "2", "path": "qc/frames/scene-2.png"},
    ]
    for said in ("scene s1", "scene s1  3s", "Scene s1 (3.5s)", "s1", "scene-1.png", "scene-1"):
        assert qc.frame_names([said], shown) == ["scene s1"], said
    assert qc.frame_names(["scene 2", "scene 2 14s", "2"], shown) == ["scene 2"]
    assert qc.frame_names(["scene s1", "the third one"], shown) == []


@needs_tools
def test_the_cut_of_a_scene_nobody_touched_stays_where_it_was(film, monkeypatch):
    """Seen live: the place of the subjects was asked again for every draft, and came a little different:
    every scene had new pixels, so none of those that had passed was recognised."""
    answers = _reviewer(film, [])
    asked: list = []
    moved = {"by": 0.0}

    def plan(self, name, step, goal, tasks, **kwargs):
        said = answers(self, name, step, goal, tasks, **kwargs)
        if step != "subjects":
            return said
        asked.append(sorted(set(re.findall(r"scene (s\d)", tasks[0]["task"]))))
        head, _, places = said.partition("SUBJECTS: ")
        places = [{**p, "x": min(10, p["x"] + moved["by"])} for p in json.loads(places)]
        return f"{head}SUBJECTS: {json.dumps(places)}"

    monkeypatch.setattr(director.Run, "plan", plan)
    run = director.Run(str(film), session_id = None)
    run.variant("first", "9:16", "cover")
    moved["by"] = 0.7
    run.variant("second", "9:16", "cover", [{"id": "s2", "look": {"brightness": -0.4}}])
    assert asked == [["s1", "s2"]]

    def pixels(sequence):
        path = film / "renders/variants" / sequence / "qc/report.json"
        shown = json.loads(path.read_text("utf-8"))["facts"]["on_sheets"]
        return qc.frames_digests(str(film), shown)

    first, second = pixels("first"), pixels("second")
    assert first["scene s1"] == second["scene s1"] and first["scene s2"] != second["scene s2"]
    # Another shape is another cut; one found wrong is looked for again, and only that one.
    doc = layout.read(str(film))[0]
    assert variants.known_focus(str(film), doc, (1080, 1080)) == {}
    variants.note_cut(str(film), "second", ["scene s2"])
    assert set(variants.known_focus(str(film), doc, (720, 1280))) == {"s1"}
    # Another picture in the scene is another place too.
    doc["scenes"][0]["start"] = 1.0
    assert variants.known_focus(str(film), doc, (720, 1280)) == {}
    variants.note_cut(str(film), "second", None)
    doc["scenes"][0].pop("start")
    assert variants.known_focus(str(film), doc, (720, 1280)) == {}


@needs_tools
def test_a_certificate_written_by_hand_delivers_nothing(film, monkeypatch):
    seen: list = []
    monkeypatch.setattr(director.Run, "plan", _reviewer(film, seen, "failed"))
    director.Run(str(film), session_id = None).variant("vertical", "9:16", "cover")
    path = film / "renders/variants/vertical/manifest.json"
    manifest = json.loads(path.read_text("utf-8"))
    doc = layout.read(str(film))[0]
    manifest.update(
        qc = "passed",
        certificate = {
            "sha256": manifest["sha256"],
            "manifest": human_review.production_digest(doc),
            "visual_review": {"status": "passed", "checks": []},
        },
    )
    path.write_text(json.dumps(manifest), encoding = "utf-8")
    [entry] = variants.catalog(str(film), doc)
    assert entry["qc"] == "not_reviewed"
    with pytest.raises(variants.VariantError, match = "no valid quality control"):
        variants.deliver(str(film), "vertical", "x")


@needs_tools
def test_the_whole_picture_needs_nobody_to_follow_it(film, monkeypatch):
    seen: list = []
    monkeypatch.setattr(director.Run, "plan", _reviewer(film, seen))
    made = director.Run(str(film), session_id = None).variant("bars", "9:16", "contain")
    assert "subjects" not in seen and made["follows"] is None
    assert made["qc"] == "passed", made["findings"]
    assert qc.newest_film(str(film)) is None  # never taken for the film


# --- captions and shapes ---------------------------------------------------------------------------


def test_a_caption_breaks_where_its_author_put_a_pause():
    from core.media.project import title_lines

    upright, wide = (720, 1280), (1280, 720)
    assert title_lines("Lettura ad alta voce · Il sabato ore 16", *upright) == [
        "Lettura ad alta voce",
        "Il sabato ore 16",
    ]
    assert title_lines("Lettura ad alta voce · Il sabato ore 16", *wide) == [
        "Lettura ad alta voce · Il sabato ore 16"
    ]
    assert title_lines("Vieni a trovarci il sabato pomeriggio", *upright) == [
        "Vieni a trovarci il",
        "sabato pomeriggio",
    ]
    # What cannot fit even so is left as it is: the check then says that it is cut.
    assert title_lines("x" * 90, *upright) == ["x" * 90]
    assert title_lines("parola " * 40, *upright) == [("parola " * 40).strip()]


@needs_tools
def test_a_long_caption_and_an_upright_picture_fill_the_film(film, monkeypatch):
    """Live: the caption of the vertical film ran out of the frame, and the upright pictures of the wide
    one stood between two black bars."""
    from PIL import Image

    doc, sha, _ = layout.read(str(film))
    tall = film.parent / "tall.png"
    Image.new("RGB", (720, 1280), (200, 120, 40)).save(tall)
    creative_assets.import_files(str(film), doc, [str(tall)])
    layout.write(str(film), doc, expect = sha)
    doc = layout.read(str(film))[0]
    asset = next(a["id"] for a in doc["assets"] if a["path"].endswith("tall.png"))
    from core.creative.apps.ffmpeg import Ffmpeg
    from core.creative.pipeline import assemble

    doc["scenes"] = [
        {
            "id": "s1",
            "duration_seconds": 2.0,
            "asset": asset,
            "motion": "still",
            "title_text": "Lettura ad alta voce · Il sabato ore 16",
        }
    ]
    run = variants.Ffmpeg(str(film))._run
    wide = assemble.media_project(str(film), doc, size = (1280, 720), run = run)
    frame = _shot(film / wide["clips"][0]["file"], 1.0).convert("RGB")
    assert frame.size == (1280, 720)
    edge, middle = frame.getpixel((40, 360)), frame.getpixel((640, 360))
    assert min(edge[0], middle[0]) > 120, (edge, middle)  # the picture's own colour, not black
    assert wide["clips"][0]["text"] == "Lettura ad alta voce · Il sabato ore 16"
    upright = assemble.media_project(str(film), doc, size = (720, 1280), run = run)
    assert upright["clips"][0]["text"] == "Lettura ad alta voce\nIl sabato ore 16"
    from core.creative.apps.ffmpeg import _title_bounds

    box = _title_bounds(upright["clips"][0]["text"], 720, 1280)
    assert box[0] > 36 and box[2] < 684 and box[3] <= 1280 * 0.78 + 1


@needs_tools
def test_pictures_of_another_shape_are_told_before_the_approval(film):
    from PIL import Image

    doc, sha, _ = layout.read(str(film))
    tall = film.parent / "tall.png"
    Image.new("RGB", (720, 1280), "orange").save(tall)
    creative_assets.import_files(str(film), doc, [str(tall)])
    layout.write(str(film), doc, expect = sha)
    asset = next(
        a["id"] for a in layout.read(str(film))[0]["assets"] if a["path"].endswith("tall.png")
    )
    scenes = [{"id": "s1", "duration_seconds": 6, "asset": asset}]
    made = director.set_storyboard(str(film), {"scenes": scenes}, [])
    assert "1280x720" in made["shapes"] and "s1" in made["shapes"]
    told = director.tool({"action": "storyboard", "scenes": scenes}, str(film))
    assert "To decide first: The pictures of s1" in told and "approvo" in told


@needs_tools
def test_a_variant_gets_a_name_by_itself(film):
    assert variants.name_for(str(film), "mine", "9:16", "cover") == "mine"
    assert variants.name_for(str(film), None, "9:16", "cover") == "vertical"
    assert variants.name_for(str(film), None, "1:1", "cover") == "square"
    (film / "renders" / "variants" / "vertical").mkdir(parents = True)
    assert variants.name_for(str(film), None, "720x1280", "cover") == "vertical-2"


# --- the user's own words ----------------------------------------------------------------------------

ASKED = [
    {
        "role": "user",
        "content": "ho una piccola libreria, Il Riccio, a Perugia: un video di 6 secondi",
    }
]


def _judge(film, monkeypatch, *points) -> list:
    tasks: list = []

    def plan(self, name, step, goal, given, **_):
        tasks.append(given[0])
        items = [{"id": i, **p} for i, p in enumerate(points, 1)]
        return "Plan x: 1/1 tasks completed.\nVERDICT: " + json.dumps(items) + "\nRESULT: done"

    monkeypatch.setattr(director.Run, "plan", plan)
    return tasks


WRONG = {"asked": "una libreria", "status": "failed", "reason": "s1 dice Biblioteca"}


def _storyboard(film, conversation) -> str:
    asset = next(a["id"] for a in layout.read(str(film))[0]["assets"] if a["kind"] == "image")
    scene = {
        "id": "s1",
        "duration_seconds": 6,
        "asset": asset,
        "title_text": "Biblioteca Il Riccio",
    }
    return director.tool(
        {"action": "storyboard", "scenes": [scene]},
        str(film),
        session_id = "chat",
        conversation_branch = conversation,
    )


@needs_tools
def test_a_storyboard_that_says_something_else_is_sent_back_once(film, monkeypatch):
    tasks = _judge(film, monkeypatch, WRONG)
    told = _storyboard(film, ASKED)
    assert "do NOT show it yet" in told and "s1 dice Biblioteca" in told and "approvo" not in told
    assert "una piccola libreria" in tasks[0]["task"] and "Biblioteca Il Riccio" in tasks[0]["task"]
    # Still so at the second attempt: the user is shown it, and told.
    told = _storyboard(film, ASKED)
    assert "approvo" in told and "Tell the user what is still not as they asked" in told
    # Another message of the user, another chance to get it right.
    more = [*ASKED, {"role": "user", "content": "cambia la prima scena, per favore"}]
    assert "do NOT show it yet" in _storyboard(film, more)
    assert (
        "una piccola libreria" in tasks[-1]["task"] and "cambia la prima scena" in tasks[-1]["task"]
    )


@needs_tools
def test_a_storyboard_as_asked_is_shown(film, monkeypatch):
    _judge(film, monkeypatch, {**WRONG, "status": "passed"}, {**WRONG, "status": "unverified"})
    told = _storyboard(film, ASKED)
    assert "approvo" in told and "still not as they asked" not in told


# --- a film nobody checked ---------------------------------------------------------------------------


@needs_tools
def test_a_draft_copied_among_the_deliveries_is_called_a_draft(film):
    from core.creative import changes, unchecked
    from storage import creative_db

    assert creative_db.project_for_workdir(str(film))
    (film / "renders").mkdir(exist_ok = True)
    (film / "renders" / "draft.mp4").write_bytes(b"a draft")

    def copy() -> str:
        (film / "deliver").mkdir(exist_ok = True)
        shutil.copyfile(film / "renders" / "draft.mp4", film / "deliver" / "storie.mp4")
        return "done"

    told = changes.around_tool("terminal", {"command": "cp"}, str(film), copy)
    assert "deliver/storie.mp4" in told and "NOT passed quality control" in told
    assert changes.around_tool("terminal", {"command": "ls"}, str(film), lambda: "x") == "x"

    # The pipeline's own delivery is in the manifest with its hash.
    def certified(doc: dict) -> None:
        sha = creative_assets.sha256_of(str(film / "deliver" / "storie.mp4"))
        doc["assets"].append(
            {
                "id": "d1",
                "path": "deliver/storie.mp4",
                "kind": "video",
                "origin": "render",
                "sha256": sha,
                "by": "director",
            }
        )

    from core.creative.pipeline import state

    state.update(str(film), certified)
    assert unchecked.note(str(film), {}) == ""


@needs_tools
@pytest.mark.parametrize("size, together", [((720, 1280), 3), ((2400, 600), 1)])
def test_the_tiles_never_stand_beside_each_other_on_the_side_that_is_cut(film, size, together):
    """In a two column sheet a real model gave the place of the subject in the sheet."""
    from PIL import Image

    doc = layout.read(str(film))[0]
    shown = subjects.sheets(str(film), doc, size)
    by_sheet: dict = {}
    for entry in shown:
        by_sheet.setdefault(entry["sheet"], []).append(entry["tile"])
    assert len(shown) >= 3 and max(map(len, by_sheet.values())) == together
    for sheet, tiles in by_sheet.items():
        with Image.open(film / sheet) as opened:
            assert opened.width == subjects._TILE[0] + subjects._MARGIN
            assert opened.height == len(tiles) * (subjects._TILE[1] + 2 * subjects._MARGIN)


def test_frames_already_looked_at_are_not_judged_twice(project, monkeypatch):
    """Seen live: with only the music lowered, the reviewer failed a title it had passed an hour before."""
    from PIL import Image

    frames = project / "qc" / "frames"
    frames.mkdir(parents = True, exist_ok = True)
    sheet = "qc/frames/review-1.jpg"

    def draw(colour):
        Image.new("RGB", (64, 64), colour).save(project / sheet)

    asked: list = []
    verdicts = {}

    def plan(self, name, step, goal, tasks, **_):
        rules = re.findall(r"^\d+\. (.+)$", tasks[0]["task"], re.M)
        asked.append(rules)
        checks = [
            {"id": i, "status": verdicts.get(rule, "passed"), "reason": "seen"}
            for i, rule in enumerate(rules, 1)
        ]
        return "Plan x: 1/1 tasks completed.\nVISUAL_QC: " + json.dumps(checks)

    monkeypatch.setattr(director.Run, "plan", plan)
    monkeypatch.setattr(director.qc, "review_context", lambda *a, **k: "")
    run = director.Run(str(project), session_id = None)
    title, mix = director.qc.TITLE_LEGIBILITY, "The music is never louder than the voice"

    def look(rules):
        return run._by_eye("qc", "x", {"facts": {"review_sheets": [sheet]}}, rules, None)

    draw("red")
    assert look([title, mix])["status"] == "passed" and asked == [[title, mix]]
    # The same frames: only what is not about the pixels alone is asked again, and keeps its place.
    verdicts[title] = verdicts[mix] = "failed"
    again = look([title, mix])
    assert asked[-1] == [mix] and again["status"] == "failed"
    assert [(c["id"], c["status"]) for c in again["checks"]] == [(1, "passed"), (2, "failed")]
    # Other frames are looked at, and a failure is not kept.
    draw("blue")
    assert look([title])["status"] == "failed" and look([title])["status"] == "failed"
    assert asked[-2:] == [[title], [title]]
    draw("red")
    before = len(asked)
    assert look([title])["checks"][0]["status"] == "passed" and len(asked) == before


# --- what one shape alone has different -----------------------------------------------------------------


@needs_tools
def test_what_only_the_vertical_film_needs_stays_in_it(film):
    """Seen live: a darker last card for the vertical film changed the main one, which was then made again."""
    before = (film / "creative.json").read_bytes()
    name = layout.read(str(film))[0]["scenes"][0]["id"]
    darker = [{"id": name, "look": {"brightness": -0.5}, "motion": "still"}]
    plain = variants.render(str(film), "plain", "9:16", "cover")
    dark = variants.render(str(film), "dark", "9:16", "cover", scenes = darker)

    def light(made):
        from PIL import ImageStat
        return ImageStat.Stat(_shot(film / made["film"], 0.5).convert("L")).mean[0]

    assert light(dark) < light(plain) - 15
    assert (film / "creative.json").read_bytes() == before
    _, only = variants.adjusted(layout.read(str(film))[0], darker)
    assert only[name]["motion"] == "still"
    # The same draft is found again only for the same changes.
    assert variants.finished(str(film), "dark", "720x1280", "cover", only)
    assert variants.finished(str(film), "dark", "720x1280", "cover") is None
    assert variants.finished(str(film), "plain", "720x1280", "cover", only) is None


@pytest.mark.parametrize(
    "given, why",
    [
        ({"id": "nope", "motion": "still"}, "no scene 'nope'"),
        ({"id": "s1", "title_text": "Other"}, "not title_text"),
        ({"id": "s1", "asset": "x"}, "not asset"),
        ({"id": "s1"}, "can change only"),
        ({"id": "s1", "card": {"title": "Other"}}, "the user approved"),
        ({"id": "s1", "card": {"place": "nowhere"}}, "place is one of"),
        ({"id": "s2", "card": {"place": "top"}}, "not a title card"),
        ("s1", "no scene"),
    ],
)
def test_a_variant_changes_neither_the_words_nor_the_pictures(given, why):
    doc = {"scenes": [{"id": "s1", "card": {"title": "Lume"}}, {"id": "s2"}]}
    with pytest.raises(variants.VariantError, match = re.escape(why)):
        variants.adjusted(doc, [given])
    changed, only = variants.adjusted(
        doc, [{"id": "s1", "card": {"title": "Lume", "place": "top"}}]
    )
    assert only["s1"]["card"]["place"] == "top" and "place" not in doc["scenes"][0]["card"]
    assert changed["scenes"][0]["card"]["title"] == "Lume"


def test_a_card_can_be_on_a_plain_colour_in_one_shape_alone():
    """Seen live: asked for a dark red closing card in the vertical film only. The card had a picture behind
    it, which hides its background, and there was no way to say so without changing the main film."""
    doc = {
        "scenes": [
            {"id": "s1", "card": {"title": "Lume"}, "asset": "a1", "prompt": "candles"},
            {"id": "s2", "asset": "a2"},
        ]
    }
    red = {"id": "s1", "asset": "", "card": {"background": "#4a0e0e"}}
    changed, only = variants.adjusted(doc, [red])
    scene = changed["scenes"][0]
    assert not scene["asset"] and not scene["prompt"]
    assert scene["card"]["background"] == "#4a0e0e" and scene["card"]["title"] == "Lume"
    assert only["s1"]["asset"] is None
    assert doc["scenes"][0]["asset"] == "a1"
    # Only a card can do without its picture, and no picture takes the place of another.
    for given, why in (
        ({"id": "s2", "asset": ""}, "not asset"),
        ({"id": "s1", "asset": "a2"}, "not asset"),
    ):
        with pytest.raises(variants.VariantError, match = why):
            variants.adjusted(doc, [given])


def test_the_tool_says_a_shape_can_have_a_look_of_its_own():
    """Asked for a dark red card "only in the vertical one", the model changed the main film and ran
    it again, three times: nothing in the tool said there was another way."""
    from core.creative.pipeline import director

    said = director.TOOL["function"]
    assert "variant (format, framing, scenes)" in said["description"]
    assert "never change the main film's scenes" in said["description"]
    assert "asset: ''" in said["description"]
    assert "variant" in said["parameters"]["properties"]["scenes"]["description"]
