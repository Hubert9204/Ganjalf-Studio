"""Ganjalf: media projects (core/media). FFmpeg, ffprobe, the terminal and the files are real."""

from __future__ import annotations

import array
import json
import shutil
import subprocess
import wave

import pytest
from PIL import Image

from core.inference import tools
from core.media import project as media_project, render, tools as media_tools
from core.media.project import ProjectError, parse
from core.plugins import agent_toolset, agents

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason = "needs FFmpeg and ffprobe"
)


def make(path, *args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, str(path)], check = True)


@pytest.fixture
def studio(tmp_path, monkeypatch):
    """A film with a tone, a silent one of another size, a picture and some music."""
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(tmp_path))
    make(tmp_path / "a clip.mp4", "-f", "lavfi", "-i", "testsrc=s=320x240:r=25:d=3",
         "-f", "lavfi", "-i", "sine=440:d=3", "-pix_fmt", "yuv420p")  # fmt: skip
    make(
        tmp_path / "b.mp4",
        "-f",
        "lavfi",
        "-i",
        "smptebars=s=200x300:r=30:d=2",
        "-pix_fmt",
        "yuv420p",
    )
    make(tmp_path / "p.png", "-f", "lavfi", "-i", "color=red:s=500x500", "-frames:v", "1")
    make(tmp_path / "music.wav", "-f", "lavfi", "-i", "sine=220:d=20")
    return tmp_path


def call(name = "edit_media", **arguments):
    return tools.execute_tool(name, arguments, session_id = "s")


FILM = {
    "output": "out/film.mp4",
    "size": "640x360",
    "fade": 0.5,
    "clips": [
        {"file": "a clip.mp4", "start": 0.5, "end": 2.5, "text": 'It\'s 100% "ours": \\n; [x]'},
        {"file": "p.png", "seconds": 1.5},
        {"file": "b.mp4"},
    ],
    "audio": [{"file": "music.wav", "at": 1, "volume": 0.3}],
}


@needs_ffmpeg
def test_a_film_is_cut_checked_and_kept(studio):
    said = call(action = "render", project = FILM)
    if said.startswith("Error") and "Blocked" in said:
        pytest.skip(said)
    assert "Version 1 of media.json. out/film.mp4: 5.50 s, 640x360 h264" in said, said
    assert media_tools.CHECKED in said
    assert json.loads((studio / "media.json").read_text()) == FILM
    facts = render.probe("out/film.mp4", lambda c, t: call("terminal", command = c))
    assert facts["audio"]["channels"] == 2 and facts["video"]["fps"] == 30
    assert not list(studio.glob("out/*.part*")) and not list(studio.glob(".ganjalf/media/title*"))
    # Changed and made again: both versions are there, and the first can be had back.
    shorter = {**FILM, "clips": FILM["clips"][:1]}
    assert "Version 2" in call(action = "render", project = shorter)
    assert call(action = "versions").splitlines() == [
        "1. out/film.mp4 (3 clips)",
        "2. out/film.mp4 (1 clips)",
    ]
    assert "version 1 again" in call(action = "restore", version = 1)
    assert json.loads((studio / "media.json").read_text()) == FILM
    assert "5.50 s" in call(action = "render")


@needs_ffmpeg
@pytest.mark.parametrize(
    "output,codec", [("v.webm", "vp9"), ("s.wav", "pcm_s16le"), ("s.mp3", "mp3")]
)
def test_other_kinds_of_files(studio, output, codec):
    clips = [{"file": "a clip.mp4", "end": 1}, {"file": "a clip.mp4", "start": 2}]
    said = call(action = "render", project = {"output": output, "clips": clips, "size": "160x120"})
    # An encoder fills its last frame, so a little over two seconds is right.
    assert f"{output}: 2.0" in said and codec in said and media_tools.CHECKED in said, said


@needs_ffmpeg
def test_a_closing_fade_ends_in_black_and_quiet_without_opening_from_black(studio):
    clips = [{"file": "p.png", "seconds": 4}]
    film = {"output": "out/end.mp4", "size": "160x120", "clips": clips, "fade_out": 1.5}
    film["audio"] = [{"file": "music.wav", "end": 4}]
    said = call(action = "render", project = film)
    if said.startswith("Error") and "Blocked" in said:
        pytest.skip(said)
    assert media_tools.CHECKED in said, said

    def red(at):
        make(studio / "f.png", "-ss", str(at), "-i", str(studio / "out/end.mp4"), "-frames:v", "1")
        return Image.open(studio / "f.png").convert("RGB").getpixel((80, 60))[0]

    assert red(0.05) > 200 and red(2.0) > 200 and red(3.9) < 40

    def loudness(at):
        make(studio / "f.wav", "-ss", str(at), "-t", "0.1", "-i", str(studio / "out/end.mp4"))
        with wave.open(str(studio / "f.wav")) as sound:
            frames = sound.readframes(sound.getnframes())
        return max(abs(value) for value in array.array("h", frames))

    assert loudness(3.85) < loudness(2.0) / 4


@needs_ffmpeg
def test_a_broken_black_or_silent_file_is_not_called_right(studio):
    whole = (studio / "a clip.mp4").read_bytes()
    (studio / "cut.mp4").write_bytes(whole[: len(whole) // 2])
    assert "cannot be read as a media file" in call(
        "check_media", path = "cut.mp4"
    ) or "NOT right" in call("check_media", path = "cut.mp4")
    make(
        studio / "black.mp4", "-f", "lavfi", "-i", "color=black:s=64x64:d=3", "-pix_fmt", "yuv420p"
    )
    assert "NOT right" in call("check_media", path = "black.mp4")
    make(studio / "still.wav", "-f", "lavfi", "-i", "anullsrc", "-t", "1")
    assert "it is silent" in call("check_media", path = "still.wav")
    assert media_tools.CHECKED in call("check_media", path = "a clip.mp4")


@needs_ffmpeg
def test_a_result_that_is_not_what_was_asked_does_not_replace_the_last_one(studio, monkeypatch):
    small = {"output": "f.mp4", "clips": ["b.mp4"], "size": "160x120"}
    assert "Version 1" in call(action = "render", project = small)
    before = (studio / "f.mp4").read_bytes()
    real = media_project.command

    def shorter(*args):
        made = real(*args)
        made[made.index("-t", made.index("-filter_complex")) + 1] = "0.5"
        return made

    monkeypatch.setattr(render, "command", shorter)
    said = call(action = "render")
    assert said.startswith("Error: not exported. Version 2") and "the project makes 2.00 s" in said
    assert (studio / "f.mp4").read_bytes() == before and not (studio / "f.part.mp4").exists()


@needs_ffmpeg
def test_what_the_files_do_not_have_is_said(studio):
    def said(**project):
        return call(action = "render", project = {"output": "x.mp4", **project})

    assert "is 3.0" in said(clips = [{"file": "a clip.mp4", "start": 9}])
    assert "not in the project: none.mp4" in said(clips = ["none.mp4"])
    assert "has no sound" in said(clips = ["b.mp4"], audio = [{"file": "b.mp4"}])
    assert "there is no project" in call(action = "render", path = "other.json")
    (studio / "fake.mp4").write_text("#EXTM3U\n#EXTINF:1,\n/etc/passwd\n")
    assert said(clips = ["fake.mp4"]).startswith("Error")
    (studio / "link.mp4").symlink_to("/etc/hostname")
    assert "leads out of the project" in said(clips = ["link.mp4"])


@pytest.mark.parametrize(
    "raw,problem",
    [
        ({"output": "a.mp4", "clips": []}, "nothing to show"),
        ({"output": "a.exe", "clips": ["b.mp4"]}, "not a kind of file"),
        ({"output": "../a.mp4", "clips": ["b.mp4"]}, "in the project folder"),
        ({"output": "a.mp4", "clips": ["/etc/b.mp4"]}, "in the project folder"),
        ({"output": "a.mp4", "clips": ["http://x/b.mp4"]}, "in the project folder"),
        ({"output": "a.mp4", "clips": ["$(reboot).mp4"]}, "cannot be in a file name"),
        ({"output": "a.mp4", "clips": ["-i.mp4"]}, "cannot be in a file name"),
        ({"output": "a.mp4", "clips": ["a.mp4"]}, "one of the files it is made from"),
        (
            {"output": "a.mp4", "clips": [{"file": "b.mp4", "start": 3, "end": 2}]},
            "before it starts",
        ),
        ({"output": "a.mp4", "clips": ["b.mp4"], "size": "big"}, "size must be like"),
        ({"output": "a.mp4", "clips": ["b.mp4"], "music": []}, "unknown field: music"),
        ({"output": "a.mp4", "clips": ["b.mp4"], "fps": "fast"}, "not a number"),
    ],
)
def test_a_project_that_makes_no_sense_is_refused_before_anything_runs(raw, problem):
    with pytest.raises(ProjectError, match = problem):
        parse(raw)


def test_only_work_about_media_has_the_tools(tmp_path, monkeypatch):
    monkeypatch.setattr(media_tools, "available", lambda: True)
    built = {agent["id"]: agent for agent in agents.BUILT_IN_AGENTS}

    def names(agent, task):
        found = agent_toolset.media_tools(built[agent], task, str(tmp_path))
        return [tool["function"]["name"] for tool in found]

    assert names("general-purpose", "Fix the login") == []
    assert names("general-purpose", "Monta il video con la musica") == ["edit_media", "check_media"]
    assert (
        names("reviewer", "Review the video") == ["check_media"] and names("explore", "video") == []
    )
    (tmp_path / "media.json").write_text("{}")
    assert names("general-purpose", "Make it shorter") == ["edit_media", "check_media"]
    monkeypatch.setattr(media_tools, "available", lambda: False)
    assert names("general-purpose", "Cut the video") == []
    assert tools.is_potentially_unsafe_tool_call("edit_media", {"action": "render"})
    assert not tools.is_potentially_unsafe_tool_call("check_media", {"path": "a.mp4"})


def test_a_chat_about_a_film_is_offered_them(tmp_path, monkeypatch):
    from models.inference import ChatCompletionRequest
    from routes import inference

    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(tmp_path))
    monkeypatch.setattr(media_tools, "available", lambda: True)

    def offered(text):
        payload = ChatCompletionRequest(model = "m", messages = [{"role": "user", "content": text}])
        return [tool["function"]["name"] for tool in inference._media_tools(payload)]

    assert offered("Cut the three clips into one film, please") == ["edit_media", "check_media"]
    assert offered("Why does this loop never end?") == []


def test_concurrent_exports_have_separate_title_files(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    (tmp_path / "source.png").write_bytes(b"fixture")
    barrier = Barrier(2)
    observed = {}
    monkeypatch.setattr(render, "probe", lambda *a: {})
    monkeypatch.setattr(render, "lengths", lambda *a: None)

    def command(project, facts, texts, partial):
        # Both exports wrote their title files before either reads them.
        barrier.wait(timeout = 10)
        observed[project.output] = (texts[0][0], (tmp_path / texts[0][0]).read_text())
        (tmp_path / partial).write_bytes(b"fixture render")
        barrier.wait(timeout = 10)
        return ["fixture"]

    monkeypatch.setattr(render, "command", command)
    monkeypatch.setattr(render, "check", lambda *a: {"passed": True, "facts": {}, "problems": []})

    def one(name):
        raw = {"output": f"{name}.mp4", "clips": [{"file": "source.png", "text": name}]}
        return render.render(parse(raw), raw, f"{name}.json", str(tmp_path), lambda *_: "")

    with ThreadPoolExecutor(max_workers = 2) as pool:
        results = list(pool.map(one, ["first", "second"]))
    assert all(r["passed"] for r in results)
    assert observed["first.mp4"][0] != observed["second.mp4"][0]
    assert observed["first.mp4"][1] == "first"
    assert observed["second.mp4"][1] == "second"
    assert not list(tmp_path.glob("*.part-*"))
    assert not list(tmp_path.glob(".ganjalf/media/title-*"))
