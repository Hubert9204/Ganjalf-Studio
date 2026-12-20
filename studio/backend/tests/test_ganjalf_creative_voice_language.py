# SPDX-License-Identifier: AGPL-3.0-only
"""Regression: use the Audio page's saved voice without exposing an ID to the director."""

import pytest
from core.creative.generation import runners
from core.inference import audio_voices
from .test_audio_cpp_clone_requests import _clone


@pytest.mark.parametrize("language", ["Italian", "it", "it-IT", "IT_it"])
def test_chatterbox_reads_iso_language_codes(language):
    _, body = _clone("chatterbox", language = language)
    assert body["language"] == "it"


def test_chatterbox_auto_omits_language():
    _, body = _clone("chatterbox", language = "Auto")
    assert "language" not in body


def test_qwen_clone_still_needs_a_language_name():
    _, body = _clone("qwen3", language = "it")
    assert body["language"] == "Italian"


def test_saved_voice_names_resolve_explicitly_and_do_not_mutate_input(monkeypatch):
    monkeypatch.setattr(audio_voices, "list_voices", lambda: [{"name": "My voice", "id": "voice1"}])
    params = {"voice": "saved:My voice", "text": "Ciao", "language": "it"}
    assert runners._resolve_saved_voice(params) == {**params, "voice": "voice1"}
    assert params["voice"] == "saved:My voice"
    assert runners._resolve_saved_voice({"voice": "My voice"}) == {"voice": "My voice"}


@pytest.mark.parametrize(
    "voices, problem",
    [
        ([], "not found"),
        ([{"name": "My voice", "id": "a"}, {"name": "My voice", "id": "b"}], "not unique"),
    ],
)
def test_missing_or_ambiguous_saved_voice_stops_before_generation(monkeypatch, voices, problem):
    monkeypatch.setattr(audio_voices, "list_voices", lambda: voices)
    with pytest.raises(runners.RunnerError, match = problem):
        runners._resolve_saved_voice({"voice": "saved:My voice"})
