# SPDX-License-Identifier: AGPL-3.0-only
"""A Creative Studio local-only speech request must not weaken API model-switch policy."""

import asyncio

import pytest
from fastapi import HTTPException

from core.inference.chat_media_swap import _in_process_request
from routes import inference
from .test_openai_auto_switch import _FakeBackend, _wired

VOICE = "audio-cpp/audio.cpp-gguf/Chatterbox-GGUF"


def test_creative_voice_missing_from_cache_refuses_without_switch_hint(monkeypatch):
    backend, recorder = _wired(monkeypatch, _FakeBackend("unsloth/A-GGUF"), None, enabled = False)
    monkeypatch.setattr(inference, "_audio_cpp_switch_target", lambda model: None)
    request = _in_process_request()
    inference.allow_model_switch_for_request(request.scope)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            inference._maybe_auto_switch_model(VOICE, request, "tester", require_speech = True)
        )
    assert exc.value.headers["X-Unsloth-Problem"].startswith("needs_download kind=tts")
    assert "Switch model by request" not in str(exc.value.detail)
    assert recorder.calls == [] and backend.model_identifier == "unsloth/A-GGUF"


def test_public_voice_switch_off_is_still_refused_as_speech(monkeypatch):
    backend, recorder = _wired(monkeypatch, _FakeBackend("unsloth/A-GGUF"), None, enabled = False)
    request = _in_process_request()
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            inference._maybe_auto_switch_model(VOICE, request, "tester", require_speech = True)
        )
    assert exc.value.headers["X-Unsloth-Problem"].startswith("not_loaded kind=tts")
    assert "Switch model by request" in str(exc.value.detail)
    assert recorder.calls == [] and backend.model_identifier == "unsloth/A-GGUF"
