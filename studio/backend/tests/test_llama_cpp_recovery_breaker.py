# SPDX-License-Identifier: AGPL-3.0-only

"""Ganjalf: a llama-server that keeps crashing is not restarted forever."""

from __future__ import annotations

import core.inference.llama_cpp as llama_cpp

from .test_llama_cpp_gpu_oom_respawn import (
    INTENT,
    OTHER_CRASH,
    READY,
    _crashed_backend,
    _studio_home,
)

__all__ = ["_studio_home"]


def test_restarts_stop_after_the_limit_and_resume_after_the_window(monkeypatch):
    backend, loads = _crashed_backend([READY, *OTHER_CRASH], INTENT)
    clock = [1000.0]
    monkeypatch.setattr(llama_cpp.time, "monotonic", lambda: clock[0])
    # Every replacement child is already dead, as in a crash loop.
    for _ in range(llama_cpp._RESPAWN_BREAKER_LIMIT):
        assert backend.recovery_blocked_reason() is None
        assert backend._respawn_if_dead()
    assert not backend._respawn_if_dead()
    assert len(loads) == llama_cpp._RESPAWN_BREAKER_LIMIT
    assert "not being restarted" in backend.recovery_blocked_reason()
    assert backend._healthy is False
    clock[0] += llama_cpp._RESPAWN_BREAKER_WINDOW_S + 1
    assert backend.recovery_blocked_reason() is None
    assert backend._respawn_if_dead()


def test_another_load_is_not_blocked_by_the_old_one_s_crashes():
    backend, _ = _crashed_backend([READY, *OTHER_CRASH], INTENT)
    for _ in range(llama_cpp._RESPAWN_BREAKER_LIMIT):
        backend._note_respawn(INTENT)
    assert backend.recovery_blocked_reason()
    backend._last_load_intent = llama_cpp.GgufLoadIntent(
        gguf_path = "/m.gguf", model_identifier = "m", n_ctx = 8192
    )
    assert backend.recovery_blocked_reason() is None
