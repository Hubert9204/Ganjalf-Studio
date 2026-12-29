# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a long answer is read back while the user reads it (core/inference/read_ahead.py)."""

from __future__ import annotations

import contextlib
import json
import sys
import threading
import time
from pathlib import Path

import pytest

from core.inference import exact_history, read_ahead

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llama_cpp_tool_loop import _done, _make_backend, _sse  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "python", "parameters": {"type": "object"}}}]


@pytest.fixture(autouse = True)
def _nothing_running(monkeypatch):
    exact_history.clear_for_tests()
    monkeypatch.setattr(read_ahead, "_running", None)
    monkeypatch.setattr(read_ahead, "_others_busy", lambda: False)
    yield
    if read_ahead._running is not None:
        read_ahead._running.stop.set()
        read_ahead._running.done.wait(5)
    exact_history.clear_for_tests()


def _answer(text, reasoning, tokens):
    end = {
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": tokens,
            "total_tokens": 100 + tokens,
        },
    }
    return [
        _sse({"reasoning_content": reasoning}),
        _sse({"content": text}),
        f"data: {json.dumps(end)}\n",
        _done(),
    ]


def _chat(
    monkeypatch,
    streams,
    window = 16_000,
):
    """The real loop on a fake engine whose requests with nothing to write are kept apart."""
    payloads, read = [], []
    backend = _make_backend(monkeypatch, streams, payloads)
    backend._supports_preserve_thinking = True
    backend._effective_context_length = window
    answers = backend._stream_with_retry
    gate = threading.Event()
    gate.set()

    @contextlib.contextmanager
    def engine(client, url, payload, stop, **kwargs):
        if payload.get("max_tokens") != 0:
            with answers(client, url, payload, stop, **kwargs) as response:
                yield response
            return
        read.append(payload)

        class Response:
            status_code = 200

            def iter_raw(self):
                while not gate.wait(0.02):
                    if stop.is_set():
                        return
                yield b"data: [DONE]\n"

        yield Response()

    monkeypatch.setattr(backend, "_stream_with_retry", engine)
    return backend, payloads, read, gate


def _turn(
    backend,
    messages,
    thread = "chat",
):
    return list(
        backend.generate_chat_completion_with_tools(
            messages = messages, tools = TOOLS, max_tool_iterations = 4, thread_id = thread
        )
    )


FIRST = [{"role": "system", "content": "S"}, {"role": "user", "content": "write it"}]
NEXT = [*FIRST, {"role": "assistant", "content": "code"}, {"role": "user", "content": "and now?"}]


def _finished():
    assert read_ahead._running is not None and read_ahead._running.done.wait(5)


def test_what_is_read_back_is_what_the_next_message_starts_with(monkeypatch):
    backend, payloads, read, _gate = _chat(
        monkeypatch, [_answer("code", "I think.", 5000), _answer("ok", "Yes.", 10)]
    )
    _turn(backend, FIRST)
    _finished()
    (sent,) = read
    assert sent["max_tokens"] == 0 and sent["messages"][-1] == {"role": "user", "content": "."}
    _turn(backend, NEXT)
    following = payloads[1]
    # Everything but the message still to come, the thoughts of the answer included.
    assert following["messages"][:-1] == sent["messages"][:-1]
    assert sent["messages"][-2]["reasoning_content"] == "I think."
    for same in ("tools", "chat_template_kwargs", "tool_choice"):
        assert following.get(same) == sent.get(same)


def test_when_the_old_thoughts_are_to_go_a_short_answer_is_read_back_too(monkeypatch):
    """Without them the whole chat changes: three minutes at the next message, seen live, while nobody was asking."""
    backend, payloads, read, _gate = _chat(
        monkeypatch, [_answer("code", "I think.", 10), _answer("ok", "Yes.", 10)], window = 200
    )
    _turn(backend, FIRST)
    _finished()
    (sent,) = read
    assert sent["chat_template_kwargs"]["preserve_thinking"] is False
    _turn(backend, NEXT)
    following = payloads[1]
    assert following["messages"][:-1] == sent["messages"][:-1]
    assert not (following.get("chat_template_kwargs") or {}).get("preserve_thinking")
    assert len(read) == 1, "they are gone already: only the last answer changes"


def test_the_next_message_waits_for_the_rest_of_its_own_reading(monkeypatch):
    backend, payloads, _read, gate = _chat(
        monkeypatch, [_answer("code", "I think.", 5000), _answer("ok", "Yes.", 10)]
    )
    gate.clear()
    _turn(backend, FIRST)
    second = threading.Thread(target = _turn, args = (backend, NEXT))
    second.start()
    time.sleep(0.4)
    assert len(payloads) == 1 and not read_ahead._running.stop.is_set()
    gate.set()
    second.join(5)
    assert len(payloads) == 2 and not second.is_alive()


def test_another_chat_stops_it_at_once(monkeypatch):
    backend, payloads, _read, gate = _chat(
        monkeypatch, [_answer("code", "I think.", 5000), _answer("ok", "Yes.", 10)]
    )
    gate.clear()
    _turn(backend, FIRST)
    began = time.monotonic()
    _turn(backend, [{"role": "user", "content": "something else"}], thread = "other")
    assert len(payloads) == 2 and time.monotonic() - began < 2
    _finished()


@pytest.mark.parametrize("why", ["short", "off", "fixed seed", "picture"])
def test_when_there_is_nothing_to_gain_nothing_is_read(monkeypatch, why):
    if why == "off":
        monkeypatch.setenv("GANJALF_READ_AHEAD", "0")
    sent = {"messages": [{"role": "user", "content": "hi"}]}
    if why == "fixed seed":
        sent["cache_prompt"] = False
    if why == "picture":
        sent["messages"][0]["content"] = [{"type": "image_url", "image_url": {"url": "data:,"}}]
    payload = read_ahead.payload_for(sent, {"role": "assistant", "content": "code"}, None)
    assert (payload is None) == (why in ("fixed seed", "picture"))
    assert not read_ahead.start(object(), "http://x", payload, 100 if why == "short" else 5000)


def test_an_engine_that_goes_away_is_nobody_s_problem(monkeypatch):
    backend, _payloads, _read, _gate = _chat(monkeypatch, [])

    @contextlib.contextmanager
    def gone(*_args, **_kwargs):
        raise RuntimeError("connection refused")
        yield

    monkeypatch.setattr(backend, "_stream_with_retry", gone)
    payload = read_ahead.payload_for(
        {"messages": [{"role": "user", "content": "hi"}]},
        {"role": "assistant", "content": "x"},
        None,
    )
    assert read_ahead.start(backend, "http://x", payload, 5000)
    _finished()
