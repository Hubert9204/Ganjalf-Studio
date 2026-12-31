# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a song asked for in an ordinary chat (core/creative/song.py)."""

from __future__ import annotations

import math
import shutil
import struct
import threading
import wave
from pathlib import Path

import pytest

from core.creative import song
from core.creative.generation import runners, service
from core.inference import chat_media_swap, made_files, tools
from state.tool_policy import needs_tool_confirmation, tool_call_may_prompt


@pytest.mark.parametrize(
    "text",
    [
        "mio nonno compie 80 anni domenica, mi fai una canzoncina di auguri?",
        "componi una ninna nanna per la mia bambina che si chiama Ada",
        "vorrei un jingle di 15 secondi per il mio bar",
        "fammi una musica rilassante senza parole",
        "write a birthday song for my sister",
        "Can you make some lo-fi music?",
        "Escribe una canción para mi abuela",
        "Écris une chanson pour mon mariage",
        "Schreib mir ein Lied für meine Oma",
        "напиши песню на день рождения",
        "母の誕生日の歌を作って",
        "帮我写一首生日歌",
        "노래 하나 만들어 줘",
        "اكتب أغنية لعيد ميلاد أمي",
    ],
)
def test_who_asks_for_a_song(text):
    assert song.wanted(text)


@pytest.mark.parametrize(
    "text",
    [
        "di chi è la canzone Volare?",
        "scrivi uno script python che ordina le mie canzoni",
        "fammi una playlist di canzoni per correre",
        "mi scrivi solo il testo di una canzone?",
        "scrivi gli accordi per una canzone in sol",
        "make a music player in html",
        "mi fai un video di 20 secondi per instagram con la musica?",  # a film: Creative Studio
        "che ore sono a Tokyo?",
        "fammi un riassunto di questo capitolo",
    ],
)
def test_who_does_not(text):
    assert not song.wanted(text)


def _sound(
    path: Path,
    loud: float = 0.5,
    seconds: float = 1.0,
) -> None:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(2), audio.setsampwidth(2), audio.setframerate(8000)
        audio.writeframes(
            b"".join(
                struct.pack("<hh", *(2 * [int(32767 * loud * math.sin(n / 5))]))
                for n in range(int(8000 * seconds))
            )
        )


@pytest.fixture
def studio(monkeypatch, tmp_path):
    """A computer with a music model that may set the chat aside; ``asked`` is what the model was given."""
    asked: list = []
    loud = {"now": 0.5}

    def made(kind, params, model, *, ctx, **rest):
        asked.append((kind, params, model, rest))
        path = Path(ctx.scratch) / "clip.wav"
        _sound(path, loud["now"])
        return runners.Output(path = str(path), ext = "wav", meta = {"seconds": 31.6, "seed": 7}), {}

    monkeypatch.setattr(
        runners, "audio_model_downloaded", lambda model: model == service.DEFAULT_MUSIC_MODEL
    )
    monkeypatch.setattr(chat_media_swap, "other_loader", lambda: (True, None))
    monkeypatch.setattr(chat_media_swap, "_credential_can_swap", lambda account: True)
    monkeypatch.setattr(service, "_run_local", made)
    monkeypatch.setattr(tools, "_get_workdir", lambda *a, **k: str(tmp_path))
    return asked, loud, tmp_path


GIVEN = {
    "prompt": "cheerful Italian folk song, accordion, warm male voice",
    "lyrics": "[verse]\nNonno Berto soffia piano\n[chorus]\nOttanta candeline",
    "seconds": 30,
    "title": "Auguri, nonno Berto!",
}


def test_the_song_is_a_file_of_the_chat_and_is_offered_to_be_played(studio):
    asked, _, folder = studio
    result = tools.execute_tool(
        "generate_music",
        dict(GIVEN),
        session_id = "s1",
        host_access_approved = True,
        cancel_event = threading.Event(),
    )
    ((kind, params, model, rest),) = asked
    assert (kind, model) == ("music", service.DEFAULT_MUSIC_MODEL)
    assert params == {
        "prompt": GIVEN["prompt"],
        "lyrics": GIVEN["lyrics"],
        "duration_seconds": 30.0,
        "instrumental": False,
    }
    assert rest["in_turn"] is True  # the chat's model comes back before the answer goes on
    ending = "mp3" if shutil.which("ffmpeg") else "wav"
    name = f"auguri-nonno-berto.{ending}"
    assert (folder / name).stat().st_size > 500
    assert f'Made "{name}": 32 seconds, sung, seed 7' in result and "you cannot" in result
    assert made_files.offered(result, str(folder), 0) == [name]
    assert "__FILES__" in result
    # Another take is another file.
    again = tools.execute_tool(
        "generate_music", dict(GIVEN), session_id = "s1", host_access_approved = True
    )
    assert f"auguri-nonno-berto-2.{ending}" in again


def test_without_words_it_is_an_instrumental_of_a_length_that_can_be(studio):
    asked, _, folder = studio
    song.run({"prompt": "calm piano", "seconds": 9999}, workdir = str(folder), approved = True)
    song.run({"prompt": "calm piano", "seconds": "x"}, workdir = str(folder), approved = True)
    assert [one[1]["duration_seconds"] for one in asked] == [song.MOST_SECONDS, song.USUAL_SECONDS]
    assert all(one[1]["instrumental"] and "lyrics" not in one[1] for one in asked)


def test_silence_is_not_a_song(studio):
    asked, loud, folder = studio
    loud["now"] = 0.0
    said = song.run(dict(GIVEN), workdir = str(folder), approved = True)
    assert said.startswith("Error:") and "silent" in said and list(folder.iterdir()) == []


def _asks(mode):
    return needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = mode,
        name = "generate_music",
        arguments = GIVEN,
        session_id = "s1",
    )


def test_the_chat_is_not_set_aside_without_a_yes(studio):
    asked, _, folder = studio
    assert all(_asks(mode) for mode in ("ask", "auto", "off"))
    assert tool_call_may_prompt(
        confirm_tool_calls = False,
        bypass_permissions = True,
        permission_mode = "off",
        name = "generate_music",
    )
    said = song.run(dict(GIVEN), workdir = str(folder))
    assert said.startswith("Error:") and "not agreed" in said and asked == []


def test_where_it_cannot_work_nobody_is_asked_and_the_answer_can_say_where(studio, monkeypatch):
    asked, _, folder = studio
    monkeypatch.setattr(chat_media_swap, "other_loader", lambda: (False, None))
    said = song.run(dict(GIVEN), workdir = str(folder), approved = True)
    assert "Audio page" in said and not _asks("auto")
    monkeypatch.setattr(runners, "audio_model_downloaded", lambda model: False)
    said = song.run(dict(GIVEN), workdir = str(folder), approved = True)
    assert "ACE-Step 1.5" in said and "only the words" in said and not _asks("auto")
    assert asked == []


def test_the_chat_that_asks_is_given_the_tool(monkeypatch):
    from types import SimpleNamespace

    from routes import inference

    def chat(*said, tool_names = ()):
        message = lambda text: SimpleNamespace(  # noqa: E731
            role = "user", model_dump = lambda include: {"role": "user", "content": text}
        )
        return SimpleNamespace(messages = [message(text) for text in said], session_id = "s1")

    asked = chat("mi fai una canzoncina per il nonno?", "e la copertina?")
    assert [tool["function"]["name"] for tool in inference._song_tool(asked, [])] == [
        "generate_music"
    ]
    assert inference._song_tool(asked, [{"a": "creative project"}]) == []
    assert inference._song_tool(chat("quanto fa 2+2?"), []) == []
