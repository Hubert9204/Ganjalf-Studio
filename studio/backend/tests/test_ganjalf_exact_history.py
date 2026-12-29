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
def _empty(monkeypatch):
    # The fake engine has only the answers a test gives it (test_ganjalf_read_ahead.py has its own).
    monkeypatch.setenv("GANJALF_READ_AHEAD", "0")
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


def test_old_thoughts_once_gone_do_not_come_back(monkeypatch):
    """Without them the chat is under half the window again: they came back, and had it all read, turn after turn."""
    more = [_answer("Two.", "Short now.", used = 900), _answer("Three.")]
    backend, payloads, _ = _first_turn(monkeypatch, used = 2500, more = more)
    _turn(backend, _as_the_page_sends_it())
    _turn(
        backend,
        _as_the_page_sends_it(
            {"role": "user", "content": "and now?"},
            {"role": "assistant", "content": "Two."},
            {"role": "user", "content": "go on"},
        ),
    )
    assert [p["chat_template_kwargs"]["preserve_thinking"] for p in payloads[2:]] == [False, False]


def test_after_a_model_load_the_thoughts_are_there_from_the_first_message(monkeypatch):
    """Else the second message brought them back, and 25,866 tokens of 37,700 were read twice."""
    backend, payloads, _ = _first_turn(monkeypatch, more = [_answer("Two."), _answer("Three.")])
    exact_history.clear_for_tests()
    _turn(backend, _as_the_page_sends_it())
    _turn(
        backend,
        _as_the_page_sends_it(
            {"role": "user", "content": "and now?"},
            {"role": "assistant", "content": "Two."},
            {"role": "user", "content": "go on"},
        ),
    )
    first, second = payloads[2], payloads[3]
    assert first["chat_template_kwargs"]["preserve_thinking"] is True
    assert second["chat_template_kwargs"] == first["chat_template_kwargs"]
    assert second["messages"][: len(first["messages"])] == first["messages"]


@pytest.mark.parametrize(
    "asked, options",
    [
        (_as_the_page_sends_it(said = "long " * 2000), {}),  # past half the window
        (_as_the_page_sends_it(), {"enable_thinking": False}),
        (_as_the_page_sends_it()[:2], {}),  # nothing thought yet
    ],
)
def test_after_a_model_load_the_thoughts_stay_out_where_they_should(monkeypatch, asked, options):
    backend, payloads, _ = _first_turn(monkeypatch, more = [_answer("Two.")])
    exact_history.clear_for_tests()
    _turn(backend, asked, **options)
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


# --- the project's notes and the tools' pictures -----------------------------------------------------

PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


def _notes(text: str) -> str:
    """The instructions of a chat whose project notes say ``text``."""
    from core.inference import project_memory

    note = f"{project_memory.RULE}\n\nYour notes so far (.ganjalf/memory/MEMORY.md):\n{text}"
    if note not in project_memory._given:
        project_memory._given.append(note)
    return f"Be kind.\n\n{note}\n\nMore rules."


def _keep(system: str, sent_system: str | None = None) -> None:
    asked = [{"role": "system", "content": system}, {"role": "user", "content": "make the film"}]
    sent = [
        {"role": "system", "content": sent_system or system},
        asked[1],
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "view_image"}}]},
        {"role": "tool", "content": "[image returned]"},
        {"role": "user", "content": [{"type": "text", "text": "Image from the tool"}, PICTURE]},
    ]
    exact_history.remember("c", "m", asked, sent, "Done.", "I saw it.", 900)


def _back(system: str, new: object = "thanks") -> list[dict]:
    """The same chat as the route sends it at the next message, the picture shown again."""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "make the film"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "view_image"}}]},
        {"role": "tool", "content": "[image returned]"},
        {"role": "user", "content": [{"type": "text", "text": "shown again"}, dict(PICTURE)]},
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": new},
    ]


def test_a_turn_with_a_picture_is_recognised():
    """Live, the chat of a whole film was read again from its first word: the turn that shows a tool's
    picture was counted among the user's own."""
    _keep("S")
    messages, tokens = exact_history.recall("c", "m", _back("S"))
    assert tokens == 900 and messages[4]["content"][0]["text"] == "Image from the tool"
    assert messages[5]["reasoning_content"] == "I saw it." and messages[-1]["content"] == "thanks"
    # The pictures the loop may drop are the ones that are really in the conversation.
    [part] = exact_history.tool_pictures(messages)
    assert part is messages[4]["content"][1]
    mine = [{"role": "user", "content": [{"type": "text", "text": "look"}, PICTURE]}]
    assert exact_history.tool_pictures(mine) == []


@pytest.mark.parametrize("new", ["thanks", [{"type": "text", "text": "thanks"}]])
def test_a_note_saved_meanwhile_does_not_change_the_first_page(new):
    before, now = _notes("- shop: Il Riccio"), _notes("- shop: Il Riccio\n- voice: ready:F1")
    _keep(before)
    messages, _ = exact_history.recall("c", "m", _back(now, new))
    assert messages[0]["content"] == before
    last = json.dumps(messages[-1]["content"])
    assert "thanks" in last and "voice: ready:F1" in last and "shop: Il Riccio" not in last
    # Told once: at the message after, nothing is new.
    exact_history.remember("c", "m", _back(now, new), messages, "Fine.", "", 950)
    again = [
        *_back(now, new),
        {"role": "assistant", "content": "Fine."},
        {"role": "user", "content": "bye"},
    ]
    messages, _ = exact_history.recall("c", "m", again)
    assert messages[0]["content"] == before and messages[-1]["content"] == "bye"


def test_a_note_taken_away_is_told_too():
    _keep(_notes("- a\n- b"))
    messages, _ = exact_history.recall("c", "m", _back(_notes("- a")))
    assert "(removed) - b" in messages[-1]["content"]


def test_other_instructions_that_change_are_the_new_ones():
    """A permission, a skill, a date: what the server says now is what the model must read."""
    _keep(_notes("- a"))
    changed = _notes("- a").replace("Be kind.", "Never delete files.")
    messages, _ = exact_history.recall("c", "m", _back(changed))
    assert messages[0]["content"] == changed and messages[-1]["content"] == "thanks"


def _stopped_turn(
    monkeypatch,
    *deltas,
    more = (),
):
    """A tool, then an answer the user stops after ``deltas``; the next message is still to come."""
    import threading

    payloads: list[dict] = []
    streams = [
        _structured_tool_call("python", {"code": "save()"}, "call_0"),
        [_sse(delta) for delta in deltas],
        *more,
    ]
    backend = _make_backend(monkeypatch, streams, payloads)
    backend._supports_preserve_thinking = True
    backend._effective_context_length = 4096
    _record_tool_calls(monkeypatch, "")
    stop = threading.Event()
    cancellable = backend._iter_text_cancellable

    def stopped_at_the_end(
        response,
        cancel_event = None,
        **kwargs,
    ):
        yield from cancellable(response, cancel_event, **kwargs)
        if len(payloads) == 2:
            stop.set()

    monkeypatch.setattr(backend, "_iter_text_cancellable", stopped_at_the_end)
    _turn(
        backend,
        [{"role": "system", "content": "S"}, {"role": "user", "content": "save it"}],
        cancel_event = stop,
    )
    assert stop.is_set() and len(payloads) == 2
    return backend, payloads


THOUGHT = {"reasoning_content": "It worked, I say so."}


@pytest.mark.parametrize(
    "page_has", ["Saved, and then I", "Saved, and then I went"], ids = ["late words", "the same"]
)
def test_a_stopped_answer_is_not_read_again(monkeypatch, page_has):
    """Measured: 61 s before the first word of the message after a Stop, 16,000 tokens read again."""
    backend, payloads = _stopped_turn(
        monkeypatch,
        THOUGHT,
        {"content": "Saved, and then I"},
        {"content": " went"},
        more = [_answer("Nothing.")],
    )
    _turn(backend, _as_the_page_sends_it(answer = page_has))
    before, after = payloads[1]["messages"], payloads[2]["messages"]
    assert after[: len(before)] == before
    answer, asked = after[len(before) :]
    assert answer["content"] == "Saved, and then I went"
    assert answer["reasoning_content"] == "It worked, I say so."
    assert asked["content"] == "and now?"
    assert payloads[2]["chat_template_kwargs"]["preserve_thinking"] is True


def test_a_thought_stopped_half_way_is_not_read_again(monkeypatch):
    backend, payloads = _stopped_turn(monkeypatch, THOUGHT, more = [_answer("Nothing.")])
    page = _as_the_page_sends_it()
    del page[4]  # nothing was written: after the tool there is no answer
    _turn(backend, page)
    before, after = payloads[1]["messages"], payloads[2]["messages"]
    assert after[: len(before)] == before
    assert after[len(before)]["reasoning_content"] == "It worked, I say so."
    assert [m["role"] for m in after[len(before) :]] == ["assistant", "user"]


def test_a_stopped_answer_that_was_changed_is_sent_as_the_page_has_it(monkeypatch):
    backend, payloads = _stopped_turn(
        monkeypatch, THOUGHT, {"content": "Saved, and"}, more = [_answer("Nothing.")]
    )
    _turn(backend, _as_the_page_sends_it(answer = "I wrote this myself"))
    sent = payloads[2]["messages"]
    assert [m["content"] for m in sent if m["role"] == "assistant"][-1] == "I wrote this myself"
    assert "It worked, I say so." not in json.dumps(sent)


def test_the_turns_before_one_that_cannot_be_the_same_still_are(monkeypatch):
    backend, payloads, _ = _first_turn(monkeypatch, more = [_answer("Nothing.")])
    _turn(
        backend,
        _as_the_page_sends_it(
            {"role": "user", "content": "and now?"},
            {"role": "assistant", "content": "an answer of another model"},
            {"role": "user", "content": "go on"},
        ),
    )
    before, after = payloads[1]["messages"], payloads[2]["messages"]
    assert after[: len(before)] == before
    assert after[len(before)]["reasoning_content"] == "It worked, I say so."
    assert [m["content"] for m in after[-3:]] == ["and now?", "an answer of another model", "go on"]


def test_a_tool_s_picture_is_not_shown_twice_after_a_stop():
    picture = {
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}],
    }
    call = {"id": "c", "type": "function", "function": {"name": "python", "arguments": "{}"}}
    turn = [
        {"role": "user", "content": "draw"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c", "content": "done"},
        picture,
    ]
    heard = exact_history.listen("chat", "m", turn[:1], turn)
    heard.thoughts.append("Nice.")
    messages, tokens = exact_history.recall("chat", "m", [*turn, {"role": "user", "content": "ok"}])
    assert messages.count(picture) == 1 and tokens >= 1000
    assert [m["role"] for m in messages[-3:]] == ["user", "assistant", "user"]


def test_past_midnight_the_chat_is_not_read_again(monkeypatch):
    """39,000 tokens and 150 s for a new date at the top of the first page."""
    from utils.current_date_prompt_settings import CURRENT_DATE_PROMPT_PREFIX as SAID

    day = f"S. {SAID}{{}}. Be kind."
    payloads: list[dict] = []
    backend = _make_backend(
        monkeypatch, [_answer("Saved."), _answer("Two."), _answer("Three.")], payloads
    )
    backend._effective_context_length = 4096
    chat = [{"role": "user", "content": "save it"}]
    _turn(backend, [{"role": "system", "content": day.format("2026-12-28")}, *chat])
    chat += [{"role": "assistant", "content": "Saved."}, {"role": "user", "content": "and now?"}]
    _turn(backend, [{"role": "system", "content": day.format("2026-12-29")}, *chat])
    first, second = payloads[0]["messages"], payloads[1]["messages"]
    assert second[: len(first)] == first
    assert second[-1]["content"].startswith("and now?") and "2026-12-29" in second[-1]["content"]
    # The day after that began goes on as any other.
    chat += [{"role": "assistant", "content": "Two."}, {"role": "user", "content": "go on"}]
    _turn(backend, [{"role": "system", "content": day.format("2026-12-29")}, *chat])
    third = payloads[2]["messages"]
    assert third[: len(second)] == second and third[-1]["content"] == "go on"


def _in_pieces(code, call_id):
    """A call the way llama-server streams it: its card begins before the server knows it is a repeat."""
    whole = json.dumps({"code": code})
    call = {"index": 0, "id": call_id, "type": "function"}
    return [
        _sse({"tool_calls": [{**call, "function": {"name": "python", "arguments": ""}}]}),
        *(
            _sse({"tool_calls": [{"index": 0, "function": {"arguments": whole[at : at + 40]}}]})
            for at in range(0, len(whole), 40)
        ),
        _done(),
    ]


def test_a_repeated_call_that_was_not_run_does_not_read_the_chat_again(monkeypatch):
    """Its card had begun, so the page closes it empty and sends it back; the model never had a result."""
    code = "save(" + "1, " * 200 + ")"
    payloads: list[dict] = []
    rounds = [_in_pieces(code, f"call_{n}") for n in range(3)]
    backend = _make_backend(monkeypatch, [*rounds, _answer("Saved."), _answer("Then.")], payloads)
    backend._effective_context_length = 40960
    _record_tool_calls(monkeypatch, "done")
    asked = [{"role": "system", "content": "S"}, {"role": "user", "content": "save it"}]
    ended = [e for e in _turn(backend, asked) if e.get("type") == "tool_end"]
    ran = exact_history._tool_names(payloads[-1]["messages"])
    assert len(ended) > len(ran), "every card was a call that ran: nothing to test"
    page = list(asked)
    for event in ended:
        call = {
            "id": event["tool_call_id"],
            "type": "function",
            "function": {"name": "python", "arguments": json.dumps({"code": code})},
        }
        said = event["result"] or '{"result":""}'
        page += [
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "name": "python", "tool_call_id": call["id"], "content": said},
        ]
    page += [{"role": "assistant", "content": "Saved."}, {"role": "user", "content": "and then?"}]
    before = payloads[-1]["messages"]
    _turn(backend, page)
    now = payloads[-1]["messages"]
    assert now[: len(before)] == before
    assert exact_history._tool_names(now) == ran


def test_a_turn_out_of_tool_rounds_is_remembered_too(monkeypatch):
    """The answer is then asked for in a pass of its own, which left nothing behind."""
    codes = [f"step({n})" for n in range(4)]
    payloads: list[dict] = []
    rounds = [
        _structured_tool_call("python", {"code": code}, f"call_{n}") for n, code in enumerate(codes)
    ]
    backend = _make_backend(monkeypatch, [*rounds, _answer("Four."), _answer("Then.")], payloads)
    backend._effective_context_length = 40960
    _record_tool_calls(monkeypatch, "done")
    asked = [{"role": "system", "content": "S"}, {"role": "user", "content": "go"}]
    _turn(backend, asked)
    before = payloads[-1]["messages"]
    assert payloads[-1].get("tool_choice") == "none", "the rounds did not run out: nothing to test"
    page = list(asked)
    for n, code in enumerate(codes):
        function = {"name": "python", "arguments": json.dumps({"code": code})}
        call = {"id": f"call_{n}", "type": "function", "function": function}
        page += [
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "name": "python", "tool_call_id": call["id"], "content": "done"},
        ]
    page += [{"role": "assistant", "content": "Four."}, {"role": "user", "content": "and then?"}]
    _turn(backend, page)
    assert payloads[-1]["messages"][: len(before)] == before
