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
            place = (entry["tile"] - 1) % subjects.PER_SHEET
            wide, high = 512 + 22, 288 + 44
            box = ((place % 2) * wide + 22, (place // 2) * high + 22)
            tile = sheet.crop((*box, box[0] + 512, box[1] + 288))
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
