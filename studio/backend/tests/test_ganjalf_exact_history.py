"""Ganjalf: a chat's next turn starts from what the model really read (core/inference/exact_history.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from core.inference import exact_history

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llama_cpp_tool_loop import (  # noqa: E402
    _done,
    _make_backend,
    _record_tool_calls,
    _sse,
    _structured_tool_call,
)

TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
    for name in ("python", "terminal")
]


@pytest.fixture(autouse = True)
def _empty():
    exact_history.clear_for_tests()
    yield
    exact_history.clear_for_tests()


def _answer(
    text,
    reasoning = "",
    used = 600,
):
    chunks = [_sse({"reasoning_content": reasoning})] if reasoning else []
    end = {
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": used, "completion_tokens": 5, "total_tokens": used + 5},
    }
    return [*chunks, _sse({"content": text}), f"data: {json.dumps(end)}\n", _done()]


def _first_turn(
    monkeypatch,
    *,
    used = 600,
    more = (),
):
    """A tool that prints nothing, then the answer. Returns the backend, its requests and the events."""
    payloads: list[dict] = []
    backend = _make_backend(
        monkeypatch,
        [
            _structured_tool_call("python", {"code": "save()"}, "call_0"),
            _answer("Saved.", "It worked, I say so.", used),
            *more,
        ],
        payloads,
    )
    backend._supports_preserve_thinking = True
    backend._effective_context_length = 4096
    _record_tool_calls(monkeypatch, "")
    events = _turn(
        backend, [{"role": "system", "content": "S"}, {"role": "user", "content": "save it"}]
    )
    return backend, payloads, events


def _turn(backend, messages, **options):
    return list(
        backend.generate_chat_completion_with_tools(
            messages = messages,
            tools = TOOLS,
            max_tool_iterations = 4,
            thread_id = options.pop("thread_id", "chat"),
            **{"preserve_thinking": False, **options},
        )
    )


def _as_the_page_sends_it(
    *after,
    answer = "Saved.",
    said = "save it",
    result = '{"result":""}',
):
    """Without the reasoning, and with an empty result the way a chat request can carry it."""
    call = {
        "id": "call_0",
        "type": "function",
        "function": {"name": "python", "arguments": '{"code": "save()"}'},
    }
    return [
        {"role": "system", "content": "S"},
        {"role": "user", "content": said},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "name": "python", "tool_call_id": "call_0", "content": result},
        {"role": "assistant", "content": answer},
        *(after or ({"role": "user", "content": "and now?"},)),
    ]


def test_the_next_turn_begins_with_the_very_messages_of_the_last_one(monkeypatch):
    """Measured on the user's PC: 989 tokens read again for a small chat, 47,727 for a game; 20 when
    nothing differs."""
    backend, payloads, _ = _first_turn(monkeypatch, more = [_answer("Nothing.")])
    _turn(backend, _as_the_page_sends_it())
    before, after = payloads[1]["messages"], payloads[2]["messages"]
    assert after[: len(before)] == before
    answer, asked = after[len(before) :]
    assert (answer["content"], answer["reasoning_content"]) == ("Saved.", "It worked, I say so.")
    assert asked["content"] == "and now?"
    assert payloads[2]["chat_template_kwargs"]["preserve_thinking"] is True


def test_a_third_turn_follows_the_second(monkeypatch):
    backend, payloads, _ = _first_turn(monkeypatch, more = [_answer("Two."), _answer("Three.")])
    _turn(backend, _as_the_page_sends_it())
    asked = _as_the_page_sends_it(
        {"role": "user", "content": "and now?"},
        {"role": "assistant", "content": "Two."},
        {"role": "user", "content": "go on"},
    )
    _turn(backend, asked)
    assert payloads[3]["messages"][: len(payloads[2]["messages"])] == payloads[2]["messages"]


def test_past_half_the_window_the_old_thoughts_go(monkeypatch):
    backend, payloads, _ = _first_turn(monkeypatch, used = 2500, more = [_answer("Nothing.")])
    _turn(backend, _as_the_page_sends_it())
    assert payloads[2]["chat_template_kwargs"]["preserve_thinking"] is False


@pytest.mark.parametrize(
    "asked, thread",
    [
        (_as_the_page_sends_it(said = "save it twice"), "chat"),  # the user edited the question
        (_as_the_page_sends_it(answer = "Not saved."), "chat"),  # another answer: a retry, a branch
        (_as_the_page_sends_it()[:2], "chat"),  # the first question asked again
        (_as_the_page_sends_it(), "another chat"),
        (_as_the_page_sends_it(), None),
    ],
)
def test_a_chat_that_may_have_changed_is_taken_as_the_page_sends_it(monkeypatch, asked, thread):
    backend, payloads, _ = _first_turn(monkeypatch, more = [_answer("Nothing.")])
    _turn(backend, asked, thread_id = thread)
    said = [m.get("content") for m in payloads[2]["messages"] if m["role"] != "tool"]
    assert said == [m["content"] for m in asked if m["role"] != "tool"]
    assert not any(m.get("reasoning_content") for m in payloads[2]["messages"])


def test_an_empty_result_reads_the_same_when_the_page_sends_it_back(monkeypatch):
    backend, payloads, _ = _first_turn(monkeypatch, more = [_answer("Nothing.")])
    exact_history.clear_for_tests()  # after a restart only the page remembers
    _turn(backend, _as_the_page_sends_it())
    live = [m["content"] for m in payloads[1]["messages"] if m["role"] == "tool"]
    replayed = [m["content"] for m in payloads[2]["messages"] if m["role"] == "tool"]
    assert live == replayed == ["(no output)"]


def test_a_note_of_the_guards_is_told_to_the_page(monkeypatch):
    from core.inference import stall_guards

    monkeypatch.setattr(
        stall_guards.StallGuard, "note_result", lambda self, *_a, **_k: "\n[look before you go on]"
    )
    _backend, payloads, events = _first_turn(monkeypatch)
    given = next(m["content"] for m in payloads[1]["messages"] if m["role"] == "tool")
    notes = [e for e in events if e.get("type") == "tool_model_note"]
    assert given == "(no output)" + notes[0]["suffix"] and "look before" in notes[0]["suffix"]


def test_only_the_last_chats_are_kept(monkeypatch):
    monkeypatch.setattr(exact_history, "MAX_CHARS", 1000)
    sent = [{"role": "user", "content": "x" * 400}]
    for chat in "abc":
        exact_history.remember(chat, "m", sent, sent, "done", "")
    back = [*sent, {"role": "assistant", "content": "done"}, {"role": "user", "content": "more"}]
    assert exact_history.recall("a", "m", back) is None
    assert exact_history.recall("c", "m", back) is not None
    assert exact_history.recall("c", "another model", back) is None
