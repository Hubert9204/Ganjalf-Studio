# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: endings. Animated cards, sound that fades, and the colour of a film's scenes."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from core.creative import assets, layout  # noqa: E402
from core.creative.apps import cards, install, service, suite  # noqa: E402
from core.creative.apps.contract import CapabilityError  # noqa: E402
from core.creative.apps.ffmpeg import Ffmpeg  # noqa: E402
from core.creative.pipeline import (  # noqa: E402
    assemble,
    director,
    look,
    qc,
    specialists,
    state,
    variants,
)
from test_ganjalf_creative_apps import ARCHIVE, apps_home, needs_ffmpeg, project  # noqa: E402,F401
from test_ganjalf_creative_suite import ARCHIVES, needs_apps  # noqa: E402

LOGO = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300">'
    '<circle cx="150" cy="150" r="140" fill="#e0a030"/></svg>'
)


def _ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check = True)


def _level(film: Path, start: float, seconds: float) -> float:
    said = subprocess.run(
        ["ffmpeg", "-hide_banner", "-ss", str(start), "-t", str(seconds), "-i", str(film)]
        + ["-af", "volumedetect", "-f", "null", "-"],
        capture_output = True,
        text = True,
        check = True,
    ).stderr
    return float(re.search(r"mean_volume: (-?[\d.]+) dB", said).group(1))


def _length(film: Path) -> float:
    ask = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "csv=p=0",
        str(film),
    ]
    return float(subprocess.run(ask, capture_output = True, text = True, check = True).stdout)


def _frame(film: Path, at: float):
    from PIL import Image

    out = film.with_suffix(f".{at}.png")
    _ff("-ss", str(at), "-i", str(film), "-frames:v", "1", str(out))
    return Image.open(out).convert("RGB")


def _spread(picture) -> int:
    """How far the lightest and darkest greys are: near 0 on a bare background."""
    low, high = picture.convert("L").getextrema()
    return high - low


def test_a_card_can_be_read_and_is_checked():
    card = cards.clean({"title": " Luna ", "background": "#FAF5E6", "color": "#ffffff"})
    assert card["title"] == "Luna" and card["color"] == "#141414"  # white on cream is not text
    assert cards.clean({"title": "x"})["color"] == "#ffffff"
    for bad in ({}, {"line": "x"}, {"title": "x", "size": 3}, {"title": "x", "color": "red"}):
        with pytest.raises(CapabilityError):
            cards.clean(bad)
    with pytest.raises(CapabilityError):
        cards.clean({"title": "x", "logo": "film.mp4"})


def test_looks_are_names_corrections_or_both():
    assert look.clean("natural") is None and look.clean({"warmth": 0}) is None
    assert look.clean("Black and white") == {"name": "black_and_white"}
    assert look.clean({"name": "warm", "brightness": 0.2}) == {"name": "warm", "brightness": 0.2}
    for bad in ("sepia", {"warmth": 3}, {"warmth": True}, {"gamma": 1}, {"warmth": float("nan")}):
        with pytest.raises(look.LookError):
            look.clean(bad)


def _install() -> None:
    name = install.PINNED["effectcraft"]["assets"][("linux", "x86_64")][0]
    install.install("effectcraft", archive = os.path.join(ARCHIVES, "effectcraft", name))


def _run(root: Path, *steps, **extra) -> dict:
    calls = [{"tool": t, "arguments": a} for t, a in steps]
    answer = suite.tool({"app": "effectcraft", "action": "run", "steps": calls, **extra}, str(root))
    assert not answer.startswith("Error"), answer
    return json.loads(answer)


@needs_apps
def test_a_spot_ends_with_its_card_and_the_music_fades(project):
    _install()
    root = Path(project).resolve()
    made = root / "assets" / "generated"
    made.mkdir(parents = True, exist_ok = True)
    _ff("-f", "lavfi", "-i", "sine=f=330:d=20", str(made / "song.wav"))
    _ff("-f", "lavfi", "-i", "testsrc2=s=640x360:d=1", "-frames:v", "1", str(made / "shot.png"))
    (made / "logo.svg").write_text(LOGO)
    comp = {"name": "Spot", "width": 640, "height": 360, "frameRate": 25, "duration": 3}
    files = [f"assets/generated/{n}" for n in ("song.wav", "shot.png")]
    first = _run(
        root,
        ("execute_command", {"command": "comp.new", "params": comp}),
        ("execute_command", {"command": "file.import", "params": {"paths": files}}),
        ("execute_command", {"command": "layer.addItem", "params": {"item": "song.wav"}}),
        ("execute_command", {"command": "layer.addItem", "params": {"item": "shot.png"}}),
        ("execute_command", {"command": "comp.new", "params": {**comp, "name": "Other"}}),
        ("render_video", {"path": "spot.mp4", "comp": "Spot"}),
    )
    assert "closing" in first["steps"][-1]["result"]
    film = root / suite.OUTPUT / "spot.mp4"
    assert _level(film, 0.5, 0.5) - _level(film, 2.8, 0.2) > 20

    card = {"title": "Lume Lento", "line": "Ai mercatini fino al 24", "seconds": 4}
    card["logo"] = "assets/generated/logo.svg"
    for title, seconds in (("Lume Lento", 4), ("Lume Lento, candele artigianali", 5)):
        step = _run(
            root,
            ("closing", {**card, "title": title, "seconds": seconds}),
            ("render_video", {"path": "spot.mp4"}),
            project = first["project"],
        )
        said = json.loads(step["steps"][0]["result"])
        assert said["film_ends"] == 3 and said["duration"] == 3 + seconds
        assert said["sound_fades"] == ["song.wav"]
        # The fade of the shorter version is gone: the music plays through to the new end.
        assert abs(_level(film, 0.5, 0.5) - _level(film, 3.2, 0.5)) < 1
        assert _level(film, 0.5, 0.5) - _level(film, 2.8 + seconds, 0.2) > 20
        assert _spread(_frame(film, 3 + seconds * 0.65)) > 150
        assert max(_frame(film, 2.96 + seconds).convert("L").getextrema()) < 12


@needs_apps
def test_a_film_scene_can_be_a_card_in_every_format(project):
    root = Path(project).resolve()
    storyboard = {
        "scenes": [
            {"id": "a", "duration_seconds": 2, "prompt": "x"},
            {"id": "end", "duration_seconds": 3, "card": {"title": "Fine", "line": "Grazie"}},
        ]
    }
    director.set_brief(str(root), {"goal": "x", "duration_seconds": 5, "formats": ["640x360"]})
    with pytest.raises(director.PipelineError, match = "EffectCraft"):
        director.set_storyboard(str(root), storyboard, None)
    _install()
    out = director.set_storyboard(str(root), storyboard, None)
    assert "ending" not in out and "Fine / Grazie" in (root / "storyboard.md").read_text()
    without = {"scenes": [{**storyboard["scenes"][0], "id": i} for i in "ab"]}
    without["scenes"][1]["duration_seconds"] = 3
    assert "closing card" in director.set_storyboard(str(root), without, None)["ending"]
    card = out["scenes"][1]["card"]
    for size in ((640, 360), (360, 640)):
        rel = cards.film(str(root), card, size, 3.0)
        assert cards.film(str(root), card, size, 3.0) == rel
        shown = _frame(root / rel, 2)
        assert shown.size == size and _spread(shown) > 150
        left, _, right, _ = shown.convert("L").point(lambda v: 255 * (v > 100)).getbbox()
        assert abs((left + right) / 2 - size[0] / 2) <= 3


@needs_ffmpeg
def test_a_look_changes_a_copy_and_only_the_part_shown(project):
    root = Path(project).resolve()
    outside = root.parent / "looks"
    outside.mkdir()
    grey = "color=0x808080:s=320x180"
    _ff("-f", "lavfi", "-i", f"{grey}:d=4:r=25", "-pix_fmt", "yuv420p", str(outside / "grey.mp4"))
    _ff("-f", "lavfi", "-i", grey, "-frames:v", "1", str(outside / "still.png"))
    doc, sha, _ = layout.read(str(root))
    clip, still = assets.import_files(
        str(root), doc, [str(outside / "grey.mp4"), str(outside / "still.png")]
    )
    doc["scenes"] = [
        {"id": "a", "duration_seconds": 1, "asset": clip["id"], "start": 2, "look": {"warmth": 1}},
        {"id": "b", "duration_seconds": 1, "asset": still["id"], "look": {"brightness": -0.8}},
        {"id": "c", "duration_seconds": 1, "asset": clip["id"], "start": 2},
    ]
    layout.write(str(root), doc, expect = sha)
    before = (root / clip["path"]).read_bytes()
    raw = assemble.media_project(str(root), doc, run = Ffmpeg(str(root))._run)
    warm, dark, plain = raw["clips"]
    assert warm["file"].startswith(look.DIR) and (warm["start"], warm["end"]) == (0, 1)
    assert plain["file"] == clip["path"] and plain["start"] == 2
    red, _, blue = _frame(root / warm["file"], 0.5).getpixel((160, 90))
    assert red - blue > 40
    assert _frame(root / dark["file"], 0).getpixel((160, 90))[0] < 100
    assert (root / clip["path"]).read_bytes() == before
    changed = specialists.change_scene(str(root), {"scene": "c", "look": "cinematic"})
    assert changed["look"] == {"name": "cinematic"}
    with pytest.raises(specialists.SceneError, match = "not a title card"):
        specialists.change_scene(str(root), {"scene": "c", "card": {"title": "x"}})


def test_an_approval_given_before_cards_still_holds():
    scene = {"id": "a", "title": "A", "duration_seconds": 1}
    plain = {"brief": {"goal": "x"}, "scenes": [scene]}
    assert state.fingerprint(plain) == state.fingerprint(
        {**plain, "scenes": [{**scene, "look": {"name": "warm"}}]}
    )


@needs_apps
@needs_ffmpeg
@pytest.mark.parametrize("app", ["ffmpeg", "filmcraft"])
def test_a_directors_film_is_graded_and_ends_with_its_card(project, app):
    if app == "filmcraft":
        if not (ARCHIVE and os.path.isfile(ARCHIVE)):
            pytest.skip("needs GANJALF_TEST_FILMCRAFT_ARCHIVE")
        install.install("filmcraft", archive = ARCHIVE)
    _install()
    root = Path(project).resolve()
    outside = root.parent / "film"
    outside.mkdir()
    _ff("-f", "lavfi", "-i", "color=0x808080:s=640x360", "-frames:v", "1", str(outside / "g.png"))
    doc, sha, _ = layout.read(str(root))
    (still,) = assets.import_files(str(root), doc, [str(outside / "g.png")])
    layout.write(str(root), doc, expect = sha)
    director.set_brief(str(root), {"goal": "x", "duration_seconds": 6, "formats": ["640x360"]})
    scenes = [
        {"id": "a", "duration_seconds": 3, "asset": still["id"]},
        {"id": "end", "duration_seconds": 3, "card": {"title": "Fine", "background": "#000000"}},
    ]
    director.set_storyboard(str(root), {"look": {"warmth": 1}, "scenes": scenes}, None)
    made = assemble.write_timeline(str(root), layout.read(str(root))[0])
    assert [clip["end"] for clip in made["clips"]] == [3, 3]
    assemble.load_into_app(str(root), app)
    out = service.run("media.export", {"out": "renders/film.mp4"}, str(root), app = app)
    assert out.ok, out.error
    film = root / "renders" / "film.mp4"
    red, _, blue = _frame(film, 1.5).getpixel((320, 180))
    assert red - blue > 25
    assert _spread(_frame(film, 4.4)) > 150
    report = qc.check(str(root), app = app)
    assert not [f for f in report["findings"] if "black" in f["message"]], report["findings"]


@needs_ffmpeg
def test_still_pictures_move_slowly_and_the_film_comes_in_from_black(project):
    from PIL import Image, ImageChops, ImageStat

    root = Path(project).resolve()
    outside = root.parent / "moving"
    outside.mkdir()
    _ff("-f", "lavfi", "-i", "testsrc2=s=1280x720", "-frames:v", "1", str(outside / "wide.png"))
    Image.new("RGB", (300, 600), "teal").save(outside / "tall.png")
    doc, sha, _ = layout.read(str(root))
    wide, tall = assets.import_files(
        str(root), doc, [str(outside / "wide.png"), str(outside / "tall.png")]
    )
    layout.write(str(root), doc, expect = sha)
    director.set_brief(str(root), {"goal": "x", "duration_seconds": 8, "formats": ["640x360"]})
    scenes = [
        {"id": "a", "asset": wide["id"]},
        {"id": "b", "asset": wide["id"]},
        {"id": "c", "asset": wide["id"], "motion": "still"},
        {"id": "d", "asset": tall["id"]},
    ]
    scenes = [{**scene, "duration_seconds": 2} for scene in scenes]
    out = director.set_storyboard(str(root), {"scenes": scenes}, None)
    assert [s["motion"] for s in out["scenes"]] == ["zoom_in", "right", "still", "left"]
    doc = layout.read(str(root))[0]
    run = Ffmpeg(str(root))._run
    first, second, still, upright = assemble.media_project(str(root), doc, run = run)["clips"]
    # A picture of the film's shape is used as it is; an upright one stands on itself blurred, not on
    # black bars, and is left whole in the middle.
    assert still["file"] == wide["path"] and upright["file"].startswith("renders/look/")
    stood = _frame(root / upright["file"], 1)
    assert stood.size == (640, 360) and stood.convert("L").getpixel((4, 180)) > 20
    assert max(_frame(root / first["file"], 0).convert("L").getextrema()) < 20
    for clip in (first, second):
        film = root / clip["file"]
        early, late = _frame(film, 1), _frame(film, 1.9)
        assert early.size == (640, 360)
        assert ImageStat.Stat(ImageChops.difference(early, late).convert("L")).mean[0] > 1
    with pytest.raises(director.PipelineError, match = "motion"):
        director.set_storyboard(str(root), {"scenes": [{**scenes[0], "motion": "spin"}]}, None)


@needs_apps
@needs_ffmpeg
def test_a_title_can_be_over_a_moving_picture(project):
    _install()
    root = Path(project).resolve()
    outside = root.parent / "titled"
    outside.mkdir()
    _ff("-f", "lavfi", "-i", "color=0x3060c0:s=1280x720", "-frames:v", "1", str(outside / "b.png"))
    doc, sha, _ = layout.read(str(root))
    (blue,) = assets.import_files(str(root), doc, [str(outside / "b.png")])
    layout.write(str(root), doc, expect = sha)
    brief = {"title": "Sotto la neve", "goal": "x", "duration_seconds": 3, "formats": ["640x360"]}
    assert director.set_brief(str(root), brief)["title"] == "Sotto la neve"
    scene = {"id": "a", "duration_seconds": 3, "asset": blue["id"], "card": {"title": "Neve"}}
    director.set_storyboard(str(root), {"scenes": [scene]}, None)
    doc = layout.read(str(root))[0]
    (clip,) = assemble.media_project(str(root), doc, run = Ffmpeg(str(root))._run)["clips"]
    assert clip["file"].startswith(cards.CARDS_DIR) and (clip["start"], clip["end"]) == (0, 3)
    film = root / clip["file"]
    assert max(_frame(film, 0).convert("L").getextrema()) < 20
    shown = _frame(film, 2.5)
    red, _, corner = shown.getpixel((20, 20))
    assert corner - red > 40 and max(shown.convert("L").getextrema()) > 220
    # Another shape can have the same card on a plain colour: the background alone is behind the picture.
    red_card = {"id": "a", "card": {"background": "#5a1010"}}
    for given, is_red in ((red_card, False), ({**red_card, "asset": ""}, True)):
        changed, _ = variants.adjusted(doc, [given])
        made = assemble.media_project(
            str(root), changed, size = (360, 640), run = Ffmpeg(str(root))._run
        )
        shown = _frame(root / made["clips"][0]["file"], 2)
        red, green, blue_part = shown.getpixel((20, 20))
        assert (red > 70 and max(green, blue_part) < 40) == is_red
        assert max(shown.convert("L").getextrema()) > 200


@needs_apps
@needs_ffmpeg
@pytest.mark.parametrize("behind", ["0xf4f7fa", "0x101830"])
@pytest.mark.parametrize("ink", [{}, {"background": "#f0f0f0", "color": "#101010"}])
def test_words_can_be_read_over_snow_and_over_the_night(project, behind, ink):
    _install()
    root = Path(project).resolve()
    rel = "assets/generated/shot.mp4"
    (root / rel).parent.mkdir(parents = True, exist_ok = True)
    _ff(
        "-f",
        "lavfi",
        "-i",
        f"color={behind}:s=640x360:d=3:r=30",
        "-pix_fmt",
        "yuv420p",
        str(root / rel),
    )
    card = cards.clean({"title": "FINE", **ink})
    film = root / cards.film(str(root), card, (640, 360), 3, under = rel)
    paper = "#%02x%02x%02x" % _frame(film, 2.5).getpixel((320, 60))
    assert cards._contrast(card["color"], paper) >= 4.2


def test_style_rules_keep_their_numbers_however_they_are_written(project):
    given = {"goal": "x", "duration_seconds": 5}
    for rules in (
        {"music_gain": 1, "video_gain_min": 0.9},
        ["music_gain: 1", "video_gain_min: 0.9"],
        [{"music_gain": 1}, {"video_gain_min": 0.9}],
    ):
        director.set_brief(str(project), {**given, "style": {"rules": rules, "palette": "blue"}})
        style = layout.read(str(project))[0]["style"]
        values, by_eye = qc.rules_of(style)
        assert (values["music_gain"], values["video_gain_min"], by_eye) == (1, 0.9, [])
        assert style["palette"] == ["blue"]
    director.set_brief(str(project), {**given, "style": {"rules": []}})
    assert layout.read(str(project))[0]["style"]["rules"] == []
    assert qc.rules_of({"rules": ["music_gain", "Blue tones"]})[1] == ["Blue tones"]


def test_a_film_is_named_after_itself():
    doc = {"title": "Project", "brief": {}, "scenes": [{"title_text": "Inverno"}]}
    assert director._film_name(doc) == "Inverno"
    assert director._film_name({**doc, "brief": {"title": "Neve"}}) == "Neve"
    assert director._film_name({"title": "Project", "scenes": [{}]}) == "Project"


@needs_ffmpeg
def test_scenes_dissolve_without_moving_anything(project):
    from PIL import Image

    root = Path(project).resolve()
    outside = root.parent / "dissolves"
    outside.mkdir()
    for name, colour in (("red", "#c02020"), ("blue", "#2020c0")):
        Image.new("RGB", (640, 360), colour).save(outside / f"{name}.png")
    source = ["-f", "lavfi", "-i", "color=0x20a020:s=320x320:d=6:r=25"]
    tone = ["-f", "lavfi", "-i", "sine=f=440:d=6"]
    _ff(*source, *tone, "-pix_fmt", "yuv420p", "-shortest", str(outside / "green.mp4"))
    doc, sha, _ = layout.read(str(root))
    names = ("red.png", "blue.png", "green.mp4")
    red, blue, green = assets.import_files(str(root), doc, [str(outside / n) for n in names])
    layout.write(str(root), doc, expect = sha)
    director.set_brief(str(root), {"goal": "x", "duration_seconds": 12, "formats": ["640x360"]})
    scenes = [
        {"id": "a", "duration_seconds": 4, "asset": red["id"], "motion": "still"},
        {"id": "b", "duration_seconds": 4, "asset": blue["id"]},
        {"id": "c", "duration_seconds": 4, "asset": green["id"], "start": 1},
    ]
    out = director.set_storyboard(str(root), {"scenes": scenes}, None)
    assert [s.get("transition") for s in out["scenes"]] == [None, "dissolve", "dissolve"]
    run = Ffmpeg(str(root))._run
    doc = layout.read(str(root))[0]
    clips = assemble.media_project(str(root), doc, run = run)["clips"]
    assert [round(c["end"] - c.get("start", 0), 3) for c in clips] == [4, 4, 4]
    second, third = (root / c["file"] for c in clips[1:])
    middle = _frame(second, 0.35).getpixel((320, 180))
    assert middle[0] > 60 and middle[2] > 60
    done = _frame(second, 2).getpixel((320, 180))
    assert done[0] < 50 and done[2] > 150
    assert _frame(third, 0.05).getpixel((320, 180))[2] > 120
    assert _level(third, 1, 1) > -40  # the video keeps its sound
    assert abs(_length(second) - 4) < 0.05
    quick = [{**s, "duration_seconds": 2} for s in scenes]
    director.set_brief(str(root), {"goal": "x", "duration_seconds": 6, "formats": ["640x360"]})
    out = director.set_storyboard(str(root), {"scenes": quick}, None)
    assert out["scenes"][1]["transition"] == "cut"


@needs_ffmpeg
@pytest.mark.parametrize("app", ["ffmpeg", "filmcraft"])
def test_a_caption_fits_an_upright_film(project, app, monkeypatch):
    if app == "filmcraft":
        if not (ARCHIVE and os.path.isfile(ARCHIVE)):
            pytest.skip("needs GANJALF_TEST_FILMCRAFT_ARCHIVE")
        install.install("filmcraft", archive = ARCHIVE)
    root = Path(project).resolve()
    outside = root.parent / "upright"
    outside.mkdir()
    grey = "color=0x606060:s=540x960"
    _ff("-f", "lavfi", "-i", grey, "-frames:v", "1", str(outside / "g.png"))
    doc, sha, _ = layout.read(str(root))
    (still,) = assets.import_files(str(root), doc, [str(outside / "g.png")])
    layout.write(str(root), doc, expect = sha)
    director.set_brief(str(root), {"goal": "x", "duration_seconds": 3, "formats": ["540x960"]})
    scene = {
        "id": "a",
        "duration_seconds": 3,
        "asset": still["id"],
        "title_text": "Zucchero Filato",
    }
    director.set_storyboard(str(root), {"scenes": [{**scene, "title_style": "contrast"}]}, None)
    assemble.write_timeline(str(root), layout.read(str(root))[0])
    assemble.load_into_app(str(root), app)
    out = service.run("media.export", {"out": "renders/film.mp4"}, str(root), app = app)
    assert out.ok, out.error
    shown = _frame(root / "renders" / "film.mp4", 1.3).convert("L")
    if os.environ.get("GANJALF_TEST_KEEP"):
        shown.save(os.path.join(os.environ["GANJALF_TEST_KEEP"], f"{app}.png"))
    left, top, right, bottom = shown.point(lambda v: 255 * (v > 200)).getbbox()
    assert left > 540 * 0.04 and right < 540 * 0.96, (left, right)
    assert right - left > 540 * 0.4 and bottom < 960 * 0.82, (left, top, right, bottom)
    assert not [f for f in qc.check(str(root), app = app)["findings"] if f["check"] == "titles"]


def test_music_against_the_briefs_own_rule_is_said_before_the_approval(project):
    import wave

    root = Path(project).resolve()
    tune = root.parent / "tune.wav"
    with wave.open(str(tune), "wb") as handle:
        handle.setparams((1, 2, 8000, 0, "NONE", ""))
        handle.writeframes(bytes(16000 * 4))
    doc, sha, _ = layout.read(str(root))
    (song,) = assets.import_files(str(root), doc, [str(tune)])
    layout.write(str(root), doc, expect = sha)
    brief = {"goal": "x", "duration_seconds": 4, "style": {"rules": {"music_gain": 0.5}}}
    director.set_brief(str(root), brief)
    scenes = [{"id": "a", "duration_seconds": 4, "prompt": "x"}]
    music = {"asset": song["id"], "duration_seconds": 4}
    for wrong in ({**music, "volume": 0.9}, None):
        with pytest.raises(director.PipelineError, match = "music_gain 0.5"):
            director.set_storyboard(str(root), {"scenes": scenes, "music": wrong}, None)
    out = director.set_storyboard(str(root), {"scenes": scenes, "music": music}, None)
    assert out["music"]["volume"] == 0.5
    assert "sound" not in out and "Sound: none" not in (root / "storyboard.md").read_text()
    # A film nobody will hear is said to be one before the approval: music was asked for, could not be made
    # at the first try, and the storyboard was approved without a word about it.
    director.set_brief(str(root), {"goal": "x", "duration_seconds": 4})
    out = director.set_storyboard(str(root), {"scenes": scenes, "music": None}, None)
    assert "no sound at all" in out["sound"]
    assert "Sound: none" in (root / "storyboard.md").read_text()
    spoken = [{**scenes[0], "voice_text": "Buonasera."}]
    assert "sound" not in director.set_storyboard(str(root), {"scenes": spoken}, None)


def test_the_volumes_of_one_film_do_not_bind_the_next(project):
    given = {"goal": "x", "duration_seconds": 5}
    rules = ["music_gain: 0.5", "voice_gain = 1", "Blue tones", "loudness: -16"]
    director.set_brief(str(project), {**given, "style": {"rules": rules}})
    assert layout.read(str(project))[0]["style"]["rules"] == rules
    director.set_brief(str(project), given)
    assert layout.read(str(project))[0]["style"]["rules"] == ["Blue tones", "loudness: -16"]


@needs_ffmpeg
def test_a_generated_clip_of_nearly_the_films_shape_fills_it(project):
    root = Path(project).resolve()
    made = root / "assets" / "generated" / "video"
    made.mkdir(parents = True)
    clips = {"near": "832x480", "exact": "1280x720", "upright": "480x832"}
    doc, sha, _ = layout.read(str(root))
    for name, size in clips.items():
        source = f"color=0xc0c0c0:s={size}:d=2:r=16"
        _ff("-f", "lavfi", "-i", source, "-pix_fmt", "yuv420p", str(made / f"{name}.mp4"))
        entry = {"id": name, "path": f"assets/generated/video/{name}.mp4", "kind": "video"}
        doc["assets"].append({**entry, "origin": "generated", "sha256": name})
    doc["scenes"] = [{"id": n, "asset": n, "duration_seconds": 1} for n in clips]
    raw = assemble.media_project(str(root), doc, run = Ffmpeg(str(root))._run)["clips"]
    near, exact, upright = (clip["file"] for clip in raw)
    assert exact.endswith("exact.mp4")
    # Too far from the film's shape to be cropped: whole in the middle, over itself blurred.
    stood = _frame(root / upright, 0.5)
    assert stood.size == (1280, 720)
    assert stood.getpixel((640, 360))[0] > 180 and 20 < stood.getpixel((4, 360))[0]
    shown = _frame(root / near, 0.5)
    assert shown.size == (1280, 720) and min(shown.getpixel((1, 360))) > 150


def test_the_films_name_on_the_first_scene_is_its_title(monkeypatch):
    monkeypatch.setattr(cards, "available", lambda: None)

    def first(text, name = "La Quercia Vecchia"):
        scenes = [
            {"id": "a", "duration_seconds": 5, "title_text": text, "title_style": "contrast"},
            {"id": "b", "duration_seconds": 4, "card": {"title": name}},
        ]
        director._title_scene({"brief": {}}, scenes)
        return scenes[0]

    assert first("la quercia vecchia")["card"]["title"] == "la quercia vecchia"
    assert "title_text" not in first("La Quercia Vecchia")
    assert first("Umbria, ore 7")["title_text"] == "Umbria, ore 7"
    monkeypatch.setattr(cards, "available", lambda: "no EffectCraft")
    assert "card" not in first("La Quercia Vecchia")


@needs_apps
@pytest.mark.parametrize("title", ["LA LUCE DI SAN VIGILI", "PROSSIMAMENTE"])
def test_a_long_title_stays_inside_every_format(project, title):
    """In the square film of 29 December the name of the film was cut on both sides."""
    _install()
    card = cards.clean({"title": title, "background": "#0a0e14"})
    for size in ((1920, 1080), (1080, 1920), (1080, 1080)):
        frame = _frame(project / cards.film(str(project), card, size, 3.0), 2.5)
        left, _, right, _ = frame.convert("L").point(lambda v: 255 if v > 90 else 0).getbbox()
        assert left > size[0] * 0.05 and right < size[0] * 0.95, (size, left, right)


def test_the_width_of_a_title_is_measured_from_where_it_begins():
    """EffectCraft writes a new text centred on its own origin: the middle of it is at 0, not at half its width."""
    words = {"justify": "center", "anchor": 0.0}

    class Session:
        def call(
            self,
            tool,
            arguments,
            timeout = 0,
        ):
            if tool == "get_property":
                return [{"value": [words["anchor"], -45.0, 0.0]}]
            command, params = arguments["command"], arguments["params"]
            if command == "layer.setText":
                words["justify"] = params["justify"]
            elif command == "layer.centerAnchor":
                words["anchor"] = 531.0 if words["justify"] == "left" else 1.4
            return [{"layer": 7}]

    _, scale, _ = cards._words(
        Session(), "PROSSIMAMENTE", "closing title", 124.2, "#ffffff", "", 885.6
    )
    assert scale == pytest.approx(885.6 / 1062, abs = 0.001)


def test_a_card_says_where_its_words_stand():
    assert cards.clean({"title": "Lume di Cera", "place": "Bottom"})["place"] == "bottom"
    assert "place" not in cards.clean({"title": "Lume di Cera"})
    with pytest.raises(cards.CapabilityError, match = "top, middle, bottom"):
        cards.clean({"title": "x", "place": "left"})


def test_the_place_of_a_plain_card_is_obeyed(monkeypatch):
    """ "The name of the shop at the bottom": it came out in the middle, with no way to say otherwise."""

    class Session:
        def __init__(self):
            self.at = {}

        def call(
            self,
            tool,
            arguments,
            timeout = 0,
        ):
            if tool == "add_keyframe" and arguments["path"] == "transform/position":
                self.at[arguments["layer"]] = arguments["keys"][-1]["value"][1]
            if tool == "get_property":
                return ({"value": [100, 0]},)
            return ({"layer": len(self.at) + 1},)

    def heights(place):
        session = Session()
        card = cards.clean({"title": "Lume di Cera", **({"place": place} if place else {})})
        cards.draw(session, card, (1280, 720), 0.0, 4.0, over = False, goes_out = False)
        return list(session.at.values())

    middle, top, low = heights(""), heights("top"), heights("bottom")
    assert heights("middle") == middle
    assert max(top) < 720 * 0.35 and min(low) > 720 * 0.65
    assert all(abs(y - 360) < 120 for y in middle)


@pytest.mark.parametrize(
    "text, width, said",
    [
        # Seen in a vertical film: "18" alone under its line.
        ("Aperti la vigilia fino alle 18", 28, "Aperti la vigilia\nfino alle 18"),
        ("Neve piano, luce calda", 14, "Neve piano,\nluce calda"),
        ("Lume di Cera", 14, "Lume di Cera"),
        ("Precipitevolissimevolmente", 14, "Precipitevolissimevolmente"),
        ("", 14, ""),
    ],
)
def test_no_word_is_left_alone_on_the_last_line(text, width, said):
    assert cards._wrap(text, width) == said
