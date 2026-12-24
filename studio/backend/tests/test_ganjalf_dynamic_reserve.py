"""Ganjalf: what a chat with tools holds of the shared context (routes/inference.py)."""

from __future__ import annotations

import pytest

from core.inference.llama_admission import LlamaAdmissionConfig, LlamaAdmissionQueue
from routes.inference import _tool_loop_reservation as held

WINDOW = 128_000


def _held(
    prompt,
    output = 1024,
    *,
    slots = 2,
    can_yield = True,
):
    return held(prompt, output, budget = WINDOW, capacity = slots, can_yield = can_yield)


def test_a_small_chat_holds_what_it_fills_and_some_room():
    assert _held(6_000) == 6_000 + 1_024 + 8_192
    assert _held(40_000) == 40_000 + 1_024 + 10_000  # a longer one grows by longer steps
    # Never more than before: up to the slot's share, and beyond only what is needed now.
    assert _held(60_000) == 64_000
    assert _held(90_000) == 91_024
    assert _held(200_000) == WINDOW
    assert all(_held(p) <= max(64_000, p + 1_024) for p in range(0, 120_000, 5_000))


def test_the_share_stays_where_a_grown_chat_could_not_step_aside(monkeypatch):
    assert _held(6_000, can_yield = False) == 64_000
    assert _held(6_000, slots = 1) == WINDOW
    monkeypatch.setenv("GANJALF_TOOL_RESERVE", "share")
    assert _held(6_000) == 64_000


@pytest.mark.parametrize("dynamic", [True, False])
def test_a_small_chat_works_beside_a_big_job(monkeypatch, dynamic):
    """A game of 80,000 tokens at work, and a question in another chat that has tools at hand."""
    if not dynamic:
        monkeypatch.setenv("GANJALF_TOOL_RESERVE", "share")
    queue = LlamaAdmissionQueue("test")
    config = LlamaAdmissionConfig()

    async def ask(tokens):
        return queue.reserve(capacity = 2, config = config, tokens = tokens, budget = WINDOW)

    import asyncio

    async def both():
        job = await ask(_held(80_000))
        chat = await ask(_held(6_000))
        assert job.lease_nowait() is not None
        return chat.lease_nowait() is not None

    assert asyncio.run(both()) is dynamic
