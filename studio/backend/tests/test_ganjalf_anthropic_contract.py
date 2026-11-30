# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: cache_control, context_management, thinking signatures and stop sequences on
/v1/messages for a local engine (core/inference/anthropic_contract.py)."""

import asyncio
import json
import os
import sys

import pytest

from core.inference import anthropic_contract as contract
from core.inference.anthropic_compat import AnthropicPassthroughEmitter, AnthropicStreamEmitter


def _events(lines):
    out = []
    for line in lines:
        for part in line.split("\n\n"):
            if part.startswith("event:"):
                out.append(json.loads(part.split("data: ", 1)[1]))
    return out


# -- cache_control -------------------------------------------------------------------------------


def _cached(text, ttl = None):
    block = {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}
    if ttl:
        block["cache_control"]["ttl"] = ttl
    return block


def test_breakpoints_follow_anthropics_rules():
    system = [_cached("s" * 100, "1h")]
    messages = [{"role": "user", "content": [_cached("u" * 100)]}]
    assert contract.cache_breakpoint_problem(system, [], messages) is None
    five = [{"role": "user", "content": [_cached("x") for _ in range(5)]}]
    assert "maximum of 4" in contract.cache_breakpoint_problem(None, [], five)
    wrong_order = [{"role": "user", "content": [_cached("a", "5m"), _cached("b", "1h")]}]
    assert "1h cache_control entry must come before" in contract.cache_breakpoint_problem(
        None, [], wrong_order
    )
    assert "must be '5m' or '1h'" in contract.cache_breakpoint_problem([_cached("a", "2h")], [], [])


def test_the_usage_split_follows_the_last_breakpoint():
    system = [_cached("s" * 300)]
    messages = [{"role": "user", "content": [{"type": "text", "text": "u" * 100}]}]
    share = contract.cache_breakpoint_share(system, [], messages)
    assert 0.6 < share < 0.85
    # First call: nothing reused, the cached prefix is written.
    assert contract.split_prompt_tokens(1000, 0, 0.75) == (250, 750, 0)
    # Next call: llama-server reused the prefix.
    assert contract.split_prompt_tokens(1000, 750, 0.75) == (250, 0, 750)
    # Reused past the breakpoint still counts as read; no breakpoint keeps the old behaviour.
    assert contract.split_prompt_tokens(1000, 900, 0.75) == (100, 0, 900)
    assert contract.split_prompt_tokens(1000, 400, None) == (600, 0, 400)
    assert sum(contract.split_prompt_tokens(997, 123, 0.31)) == 997


def test_message_delta_reports_cache_creation_with_breakpoints():
    from core.inference.anthropic_compat import _message_delta_usage

    contract.begin_request()["cache_share"] = 0.5
    usage = _message_delta_usage({"prompt_tokens": 100, "completion_tokens": 1})
    assert usage["cache_creation_input_tokens"] == 50 and usage["input_tokens"] == 50
    contract.begin_request()


# -- context_management --------------------------------------------------------------------------


def _conversation(results = 6, size = 2000):
    messages = [{"role": "user", "content": "go"}]
    for n in range(results):
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": f"step {n}", "signature": "x"},
                    {
                        "type": "tool_use",
                        "id": f"t{n}",
                        "name": "Read" if n % 2 else "Bash",
                        "input": {"n": n},
                    },
                ],
            }
        )
        messages.append(
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": f"t{n}", "content": "r" * size}],
            }
        )
    return messages


def test_clear_thinking_keeps_the_last_turns():
    edits = {
        "edits": [
            {"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns", "value": 2}}
        ]
    }
    out, applied, trigger = contract.apply_context_management(_conversation(), edits)
    thinking = [
        m
        for m in out
        if m["role"] == "assistant" and any(b["type"] == "thinking" for b in m["content"])
    ]
    assert len(thinking) == 2 and applied[0]["cleared_thinking_turns"] == 4 and trigger is None
    # keep "all" changes nothing.
    out, applied, _ = contract.apply_context_management(
        _conversation(), {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}
    )
    assert applied == []


def test_clear_tool_uses_needs_its_trigger_and_keeps_the_newest():
    conversation = _conversation()
    edit = {
        "type": "clear_tool_uses_20250919",
        "trigger": {"type": "input_tokens", "value": 1000},
        "keep": {"type": "tool_uses", "value": 2},
        "exclude_tools": ["Read"],
    }
    out, applied, _ = contract.apply_context_management(conversation, {"edits": [edit]})
    results = [
        b
        for m in out
        if m["role"] == "user" and isinstance(m["content"], list)
        for b in m["content"]
    ]
    cleared = [b["tool_use_id"] for b in results if b["content"] == contract.CLEARED_TOOL_RESULT]
    # Bash calls are t0, t2, t4: the newest two (t2, t4) stay, Read calls are excluded.
    assert cleared == ["t0"] and applied[0]["cleared_tool_uses"] == 1
    assert conversation[2]["content"][0]["content"] == "r" * 2000  # the request itself is untouched
    # Below the trigger, or clearing less than clear_at_least: nothing.
    high = {**edit, "trigger": {"type": "input_tokens", "value": 10**9}}
    assert contract.apply_context_management(conversation, {"edits": [high]})[1] == []
    least = {**edit, "clear_at_least": {"type": "input_tokens", "value": 10**6}}
    assert contract.apply_context_management(conversation, {"edits": [least]})[1] == []


def test_compact_edit_hands_its_trigger_to_studio_compaction():
    _out, applied, trigger = contract.apply_context_management(
        _conversation(1),
        {
            "edits": [
                {"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 80000}}
            ]
        },
    )
    assert applied == [] and trigger == 80000


# -- thinking signatures -------------------------------------------------------------------------


def test_streamed_thinking_blocks_end_with_a_signature():
    emitter = AnthropicStreamEmitter()
    lines = emitter.start("msg_1", "m", input_tokens = 7)
    lines += emitter.feed({"type": "content", "text": "<think>plan it</think>Hi"})
    lines += emitter.finish("end_turn")
    events = _events(lines)
    signatures = [e for e in events if e.get("delta", {}).get("type") == "signature_delta"]
    assert len(signatures) == 1
    index = signatures[0]["index"]
    stop = [e for e in events if e["type"] == "content_block_stop" and e["index"] == index]
    assert events.index(signatures[0]) + 1 == events.index(stop[0])
    assert contract.thinking_signature_valid("plan it", signatures[0]["delta"]["signature"])


def test_passthrough_thinking_is_signed_too():
    emitter = AnthropicPassthroughEmitter(reasoning_as_thinking = True)
    lines = list(emitter.start("msg_1", "m", input_tokens = 1))
    lines += emitter.feed_chunk({"choices": [{"delta": {"reasoning_content": "abc"}}]})
    lines += emitter.feed_chunk({"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]})
    lines += emitter.finish()
    signed = [e for e in _events(lines) if e.get("delta", {}).get("type") == "signature_delta"]
    assert signed and contract.thinking_signature_valid("abc", signed[0]["delta"]["signature"])


def test_non_streaming_thinking_blocks_are_signed():
    from models.inference import AnthropicResponseThinkingBlock

    block = AnthropicResponseThinkingBlock(thinking = "why")
    assert contract.thinking_signature_valid("why", block.signature)
    assert not contract.thinking_signature_valid("other", block.signature)


# -- stop sequences on the client-tool path ------------------------------------------------------


def test_a_stop_sequence_cuts_the_text_and_drops_a_later_tool_call():
    stops = contract.StopFilter(["END"])
    first = contract.stop_filter_chunk({"choices": [{"delta": {"content": "hello E"}}]}, stops)
    assert first["choices"][0]["delta"]["content"] == "hello"
    second = contract.stop_filter_chunk(
        {"choices": [{"delta": {"content": "ND more", "tool_calls": [{"id": "c"}]}}]}, stops
    )
    assert stops.hit == "END"
    assert (
        second["choices"][0]["delta"].get("content") == " "
        and "tool_calls" not in second["choices"][0]["delta"]
    )
    assert second["choices"][0]["finish_reason"] == "stop_sequence"
    # No stop seen: the held tail comes out with the finish.
    stops = contract.StopFilter(["END"])
    contract.stop_filter_chunk({"choices": [{"delta": {"content": "ab EN"}}]}, stops)
    last = contract.stop_filter_chunk({"choices": [{"delta": {}, "finish_reason": "stop"}]}, stops)
    assert last["choices"][0]["delta"]["content"] == "EN"


def test_non_streaming_cut_names_the_stop():
    data = {
        "choices": [
            {
                "message": {"content": "abc STOP def", "tool_calls": [{"id": "x"}]},
                "finish_reason": "tool_calls",
            }
        ]
    }
    cut, hit = contract.stop_cut_completion(data, ["STOP"])
    assert hit == "STOP" and cut["choices"][0]["message"] == {"content": "abc "}
    assert cut["choices"][0]["finish_reason"] == "stop_sequence"
    assert contract.stop_cut_completion(data, ["nope"]) == (data, None)


# -- the route -----------------------------------------------------------------------------------


def _route_helpers():
    sys.path.insert(0, os.path.dirname(__file__))
    import test_anthropic_messages as helpers
    return helpers


def test_the_route_rejects_five_breakpoints_and_applies_edits(monkeypatch):
    h = _route_helpers()
    from fastapi import HTTPException

    from routes.inference import anthropic_messages

    h._mock_backend(monkeypatch)
    too_many = h._basic_payload(
        messages = [{"role": "user", "content": [_cached(f"x{n}") for n in range(5)]}]
    )
    with pytest.raises(HTTPException) as caught:
        h._drive(anthropic_messages(too_many, request = h._HeaderRequest({}), current_subject = "t"))
    assert caught.value.status_code == 400

    seen = {}
    backend = h._mock_backend(monkeypatch)

    def _gen_plain(**kwargs):
        seen["messages"] = kwargs["messages"]
        yield "ok"

    backend.generate_chat_completion = _gen_plain
    conversation = _conversation(4)
    conversation.append({"role": "assistant", "content": [{"type": "text", "text": "done"}]})
    conversation.append({"role": "user", "content": "and now?"})
    payload = h._basic_payload(
        messages = conversation,
        context_management = {
            "edits": [
                {
                    "type": "clear_tool_uses_20250919",
                    "trigger": {"type": "input_tokens", "value": 10},
                    "keep": {"type": "tool_uses", "value": 1},
                }
            ]
        },
    )
    response = h._drive(
        anthropic_messages(payload, request = h._HeaderRequest({}), current_subject = "t")
    )
    body = json.loads(response.body)
    assert body["context_management"]["applied_edits"][0]["cleared_tool_uses"] == 3
    sent = json.dumps(seen.get("messages"), default = str)
    assert sent.count(contract.CLEARED_TOOL_RESULT) == 3
