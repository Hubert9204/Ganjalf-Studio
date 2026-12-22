# SPDX-License-Identifier: AGPL-3.0-only

"""Ganjalf: a llama-server that keeps crashing is not restarted forever."""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import pytest

import core.inference.llama_cpp as llama_cpp
from routes import inference

from .test_llama_cpp_gpu_oom_respawn import (
    INTENT,
    OTHER_CRASH,
    READY,
    _crashed_backend,
    _studio_home,
)

__all__ = ["_studio_home"]


def _crash_until_refused(backend):
    for _ in range(llama_cpp._RESPAWN_BREAKER_LIMIT):
        assert backend._respawn_if_dead()
        # The last restart is running: nothing to report yet.
        assert backend.recovery_blocked_reason() is None
    assert not backend._respawn_if_dead()


def test_restarts_stop_after_the_limit_and_resume_after_the_window(monkeypatch):
    backend, loads = _crashed_backend([READY, *OTHER_CRASH], INTENT)
    clock = [1000.0]
    monkeypatch.setattr(llama_cpp.time, "monotonic", lambda: clock[0])
    # Every replacement child is already dead, as in a crash loop.
    _crash_until_refused(backend)
    assert len(loads) == llama_cpp._RESPAWN_BREAKER_LIMIT
    assert "was not restarted" in backend.recovery_blocked_reason()
    assert "/m.gguf" not in backend.recovery_blocked_reason()
    assert backend._healthy is False
    clock[0] += llama_cpp._RESPAWN_BREAKER_WINDOW_S + 1
    assert backend._respawn_if_dead()
    assert backend.recovery_blocked_reason() is None


def test_another_load_is_not_blocked_by_the_old_one_s_crashes():
    backend, loads = _crashed_backend([READY, *OTHER_CRASH], INTENT)
    for _ in range(llama_cpp._RESPAWN_BREAKER_LIMIT):
        backend._note_respawn(INTENT)
    backend._last_load_intent = llama_cpp.GgufLoadIntent(
        gguf_path = "/m.gguf", model_identifier = "m", n_ctx = 8192
    )
    assert backend._respawn_if_dead()
    assert len(loads) == 1


@pytest.fixture
def refused(monkeypatch):
    """The routes' view of a backend whose server was left down."""
    backend, _ = _crashed_backend([READY, *OTHER_CRASH], INTENT)
    _crash_until_refused(backend)
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: backend)
    return backend.recovery_blocked_reason()


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ConnectError("refused"),
        RuntimeError("Lost connection to llama-server"),
    ],
    ids = ["transport", "lost-connection"],
)
def test_a_lost_connection_names_the_crash_loop(refused, exc):
    assert inference._friendly_error(exc) == refused
    assert inference._friendly_error(RuntimeError(refused)) == refused


def test_no_model_loaded_names_the_crash_loop(refused):
    assert inference._no_model_loaded_detail("No model loaded.") == refused


def test_messages_are_unchanged_without_a_crash_loop(monkeypatch):
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: MagicMock())
    assert inference._friendly_error(httpx.ConnectError("x")) == inference._LOST_CONNECTION_MSG
    assert inference._no_model_loaded_detail("No model loaded.").startswith("No model loaded.")


def test_no_model_loaded_says_it_is_restarting(monkeypatch):
    backend, _ = _crashed_backend([READY, *OTHER_CRASH], INTENT)
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: backend)
    seen = []

    def slow_load(intent):
        # What a request arriving during the restart is told.
        seen.append(inference._no_model_loaded_detail("No model loaded."))
        return True

    backend.load_model = slow_load
    assert backend._respawn_if_dead()
    assert "restarting" in seen[0]
    assert not backend.recovering
