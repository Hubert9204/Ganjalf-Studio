# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: nine-section summaries, /compact focus, PreCompact instructions, anti-thrash, and a
single tool call from managed engines when parallel_tool_calls is false."""

import uuid

from core.inference import cloud_compaction


def test_the_summary_prompt_has_nine_sections():
    headings = [
        line
        for line in cloud_compaction.SUMMARY_SYSTEM_PROMPT.split("\n")
        if line.startswith("## ")
    ]
    assert headings == [
        "## Goal",
        "## Instructions",
        "## Key concepts",
        "## Files and code",
        "## Errors and fixes",
        "## Key facts",
        "## Work so far",
        "## Current work",
        "## Open items",
    ]


def test_focus_and_hook_instructions_reach_the_summary_request():
    messages = [{"role": "user", "content": "build it"}, {"role": "assistant", "content": "ok"}]
    request = cloud_compaction.summary_request_messages(
        None, messages, focus = "the database schema", extra_instructions = "Keep every SQL statement."
    )
    text = request[-1]["content"]
    assert "focus on: the database schema" in text
    assert "Additional instructions for this summary:\nKeep every SQL statement." in text
    plain = cloud_compaction.summary_request_messages(None, messages)[-1]["content"]
    assert "focus on" not in plain and "Additional instructions" not in plain


def test_automatic_summaries_that_come_back_every_turn_stop_for_a_while(monkeypatch):
    monkeypatch.setattr(cloud_compaction, "_remember", lambda *a, **k: None)
    monkeypatch.setattr(
        "storage.studio_db.save_chat_thread_summary", lambda *a, **k: None, raising = False
    )
    thread = str(uuid.uuid4())
    for _ in range(cloud_compaction.THRASH_LIMIT - 1):
        cloud_compaction.save_summary(thread, covered = [], summary = "s", model = "m", manual = False)
    assert not cloud_compaction.summarising_thrashes(thread)
    cloud_compaction.save_summary(thread, covered = [], summary = "s", model = "m", manual = True)
    assert not cloud_compaction.summarising_thrashes(thread)  # /compact does not count
    cloud_compaction.save_summary(thread, covered = [], summary = "s", model = "m", manual = False)
    assert cloud_compaction.summarising_thrashes(thread)
    # The window passes.
    import time

    assert not cloud_compaction.summarising_thrashes(
        thread, now = time.monotonic() + cloud_compaction.THRASH_WINDOW_S + 1
    )


def test_pre_compact_hooks_add_instructions_or_block(monkeypatch):
    from core.plugins import hooks

    monkeypatch.setattr(hooks, "has_hooks", lambda event: event == "PreCompact")
    seen = {}

    def fake_run_event(event, payload, **kwargs):
        seen.update(payload)
        outcome = hooks.Outcome()
        outcome.context.append("[demo] Keep the migration plan.")
        return outcome

    monkeypatch.setattr(hooks, "run_event", fake_run_event)
    monkeypatch.setattr(hooks, "workdir_for", lambda session_id: "/tmp")
    text, blocked = hooks.pre_compact_instructions("s1", "manual", "the plan")
    assert (text, blocked) == ("Keep the migration plan.", False)
    assert seen["custom_instructions"] == "the plan" and seen["trigger"] == "manual"

    def blocking(event, payload, **kwargs):
        outcome = hooks.Outcome()
        outcome.blocked = True
        return outcome

    monkeypatch.setattr(hooks, "run_event", blocking)
    assert hooks.pre_compact_instructions("s1", "auto")[1] is True
    monkeypatch.setattr(hooks, "has_hooks", lambda event: False)
    assert hooks.pre_compact_instructions("s1") == ("", False)


def test_a_streamed_reply_keeps_one_tool_call_when_asked():
    import json

    from routes.inference import _normalize_openai_passthrough_sse_line

    line = "data: " + json.dumps(
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "a"}, {"index": 1, "id": "b"}]}}]}
    )
    capped = json.loads(
        _normalize_openai_passthrough_sse_line(line, cap_parallel_tool_calls = True)[6:]
    )
    assert [c["id"] for c in capped["choices"][0]["delta"]["tool_calls"]] == ["a"]
