# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a full window shortens old tool results first, and a second refusal ends the rounds."""

import json
import uuid

from core.inference.context_window import RESULT_STUB_PREFIX, compact_completed_tool_results
from core.inference.tool_loop_controller import ToolLoopController


def _thread(results):
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "analizza"}]
    for n, text in enumerate(results):
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": f"c{n}", "function": {"name": "read_file", "arguments": "{}"}}
                ],
            }
        )
        messages.append(
            {"role": "tool", "name": "read_file", "tool_call_id": f"c{n}", "content": text}
        )
    return messages


def test_older_results_are_shortened_and_the_newest_kept():
    big = ["line one of file %d\n" % n + "x" * 5000 for n in range(6)]
    messages = _thread(big + ["small"])
    out, shortened = compact_completed_tool_results(messages, keep_last = 3, protect_last = 1)
    tools = [m["content"] for m in out if m["role"] == "tool"]
    assert shortened == 3  # 7 results: the newest is protected, the 3 before it are kept
    assert all(t.startswith(RESULT_STUB_PREFIX) for t in tools[:3])
    assert "'line one of file 0'" in tools[0] and "5019 chars" in tools[0]
    assert tools[3:] == [big[3], big[4], big[5], "small"]
    # The stored thread is untouched, and a second pass finds nothing more to do.
    assert messages[3]["content"] == big[0]
    assert compact_completed_tool_results(out, keep_last = 3, protect_last = 1) == (out, 0)
    # Short results are left alone.
    assert compact_completed_tool_results(_thread(["ok"] * 8))[1] == 0


def test_a_second_refusal_in_a_row_ends_the_tool_rounds():
    tool = {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}
    controller = ToolLoopController(tools = [tool], session_id = str(uuid.uuid4()))
    assert controller.note_context_refusal() is False
    decision = controller.prepare_call(
        {"id": "a", "function": {"name": "read_file", "arguments": {"path": "x"}}}
    )
    controller.record_result(decision, "ok")  # it ran: the count starts again
    assert controller.note_context_refusal() is False
    assert not controller.force_final_answer
    assert controller.note_context_refusal() is True
    assert controller.force_final_answer


def _harness():
    import os
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    import test_llama_cpp_tool_loop as harness

    return harness


def _read_history(count, size):
    history = [{"role": "user", "content": "Analizza il server"}]
    for n in range(count):
        call = {
            "id": f"call_read_{n}",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "config/%d.ini"}' % n},
        }
        history.append({"role": "assistant", "content": "Leggo.", "tool_calls": [call]})
        history.append(
            {
                "role": "tool",
                "tool_call_id": f"call_read_{n}",
                "name": "read_file",
                "content": f"config {n}\n" + "k = v\n" * (size // 6),
            }
        )
    return history


def test_a_full_window_shortens_old_results_and_the_next_read_runs(monkeypatch):
    """L2Radianza-try6: 174 reads filled 245k of 261k and every later call was refused."""
    h = _harness()
    streams = [
        h._structured_tool_call("read_file", {"path": "config/next.ini"}, "call_next"),
        [h._sse({"content": "Ecco l'analisi."}), h._done()],
    ]
    backend, payloads = h._backend_and_payloads(monkeypatch, streams)
    monkeypatch.setattr(backend, "count_chat_tokens", h._count_from_size)
    executed = []
    monkeypatch.setattr(
        "core.inference.tools.execute_tool",
        lambda name, arguments, **kwargs: executed.append(name) or "next = 1",
    )
    events = h._run_tool_loop(
        backend,
        _read_history(6, 3000),
        [{"type": "function", "function": {"name": "read_file"}}],
        max_tool_iterations = 2,
        max_tokens = 512,
    )
    assert executed == ["read_file"], [e.get("type") for e in events]
    replayed = json.dumps(payloads[-1]["messages"], default = str)
    assert replayed.count(RESULT_STUB_PREFIX) >= 3
    assert "config 5" in replayed  # the newest results stay whole


def test_two_refusals_in_a_row_end_the_rounds_with_an_answer(monkeypatch):
    h = _harness()
    from core.inference.tool_loop_controller import CONTEXT_FULL_FINAL

    streams = [
        h._structured_tool_call("read_file", {"path": "LoginServer.ini"}, "call_a"),
        h._structured_tool_call("read_file", {"path": "LoginServer.ini"}, "call_b"),
        [h._sse({"content": "Ecco cosa ho trovato finora."}), h._done()],
        [h._sse({"content": "mai"}), h._done()],
    ]
    backend, payloads = h._backend_and_payloads(monkeypatch, streams)
    monkeypatch.setattr(backend, "count_chat_tokens", h._count_from_size)
    executed = []
    monkeypatch.setattr(
        "core.inference.tools.execute_tool",
        lambda name, arguments, **kwargs: executed.append(name) or "x",
    )
    events = h._run_tool_loop(
        backend,
        [{"role": "user", "content": "leggi tutto: " + "u" * 40000}],
        [{"type": "function", "function": {"name": "read_file"}}],
        max_tool_iterations = 10,
        max_tokens = 512,
    )
    assert executed == []
    refusals = [
        e["result"]
        for e in events
        if e.get("type") == "tool_end" and "Not enough context" in str(e.get("result"))
    ]
    assert len(refusals) == 2
    assert CONTEXT_FULL_FINAL not in refusals[0] and refusals[1].endswith(CONTEXT_FULL_FINAL)
    # The third request is the answer: tool_choice none, and the fourth stream is never asked for.
    assert len(payloads) == 3 and payloads[-1].get("tool_choice") == "none"
