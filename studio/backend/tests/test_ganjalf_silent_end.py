# SPDX-License-Identifier: AGPL-3.0-only
"""A flyer was drawn, looked at, and thought over: "let me rewrite the whole file". There the turn closed, with
nothing done and nothing written. The model is sent back once."""

import pytest

from .test_llama_cpp_tool_loop import (
    _backend_and_payloads,
    _done,
    _finish,
    _record_tool_calls,
    _run_tool_loop,
    _sse,
    _structured_tool_call,
    _web_search_tool,
)

# Longer than what the nudge for a short plan looks at, and going somewhere all the time.
THOUGHT = (
    " ".join(f"Line {n} goes to {n * 7 % 210} mm, in colour {n * 37 % 99}." for n in range(90))
    + " Rewrite the whole file."
)


def _thought(text = THOUGHT, reason = "stop"):
    return [_sse({"reasoning_content": text}), _finish(reason), _done()]


def _said(text):
    return [_sse({"content": text}), _finish("stop"), _done()]


def _run(monkeypatch, streams, **options):
    backend, payloads = _backend_and_payloads(monkeypatch, streams)
    backend._effective_context_length = 32_768
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *_a, **_k: 900)
    calls = _record_tool_calls(monkeypatch, "found")
    options = {"thread_id": "t1", "max_tool_iterations": 5, "nudge_tool_calls": True, **options}
    events = _run_tool_loop(
        backend, [{"role": "user", "content": "un volantino"}], [_web_search_tool()], **options
    )
    texts = [event["text"] for event in events if event["type"] == "content"]
    return payloads, calls, texts[-1] if texts else ""


def _search(n):
    return _structured_tool_call("web_search", {"query": f"q{n}"}, f"c{n}")


def test_a_turn_closed_on_a_thought_goes_on_once(monkeypatch):
    streams = [_search(1), _thought(), _search(2), _said("Il volantino è pronto.")]
    payloads, calls, answer = _run(monkeypatch, streams)
    assert len(calls) == 2 and answer.endswith("Il volantino è pronto.")
    told = payloads[2]["messages"]
    assert told[-1]["role"] == "user" and "the user has read nothing" in told[-1]["content"]
    assert "Rewrite the whole file." in told[-2]["content"]


def test_it_is_sent_back_only_once(monkeypatch):
    streams = [_search(1), _thought(), _thought(THOUGHT.replace("goes", "went"))]
    payloads, calls, _ = _run(monkeypatch, streams)
    assert len(payloads) == 3 and len(calls) == 1


@pytest.mark.parametrize(
    "streams, options",
    [
        # It answered.
        (lambda: [_search(1), [_sse({"reasoning_content": THOUGHT}), *_said("Fatto.")]], {}),
        # No tool was used: what it thought is shown as the answer, as before.
        (lambda: [_thought()], {}),
        # A program asked, not a chat of the page.
        (lambda: [_search(1), _thought()], {"thread_id": None}),
        (lambda: [_search(1), _thought()], {"nudge_tool_calls": False}),
    ],
)
def test_nobody_is_sent_back_otherwise(monkeypatch, streams, options):
    streams = streams()
    rounds = len(streams)
    payloads, _, _ = _run(monkeypatch, streams, **options)
    assert len(payloads) == rounds
