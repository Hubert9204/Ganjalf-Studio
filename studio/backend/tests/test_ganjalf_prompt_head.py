# SPDX-License-Identifier: AGPL-3.0-only
"""The log says which tool or which part of the instructions made a chat be read again."""

import pytest

from core.inference import prompt_head


@pytest.fixture(autouse = True)
def _nothing_seen(monkeypatch):
    monkeypatch.setattr(prompt_head, "_last", type(prompt_head._last)())


def _tool(name, text = "does it"):
    return {"type": "function", "function": {"name": name, "description": text}}


def _said(system, *more):
    return [{"role": "system", "content": system}, *more]


CHAT = ("someone", "chat")


def test_the_same_head_says_nothing_however_long_the_chat_gets():
    tools = [_tool("a"), _tool("b")]
    assert prompt_head.changed(CHAT, tools, _said("be kind")) is None
    longer = _said("be kind", {"role": "user", "content": "more"})
    assert prompt_head.changed(CHAT, list(tools), longer) is None


def test_what_changed_is_named():
    prompt_head.changed(CHAT, [_tool("a"), _tool("b"), _tool("c")], _said("be kind today"))
    said = prompt_head.changed(
        CHAT, [_tool("b"), _tool("a", "does more"), _tool("d")], _said("be kind now")
    )
    assert (said["added"], said["removed"], said["reworded"]) == (["d"], ["c"], ["a"])
    assert said["moved"] is True
    assert said["instructions_at"] == len("be kind ")


def test_another_chat_is_another_head_and_no_text_is_written():
    prompt_head.changed(CHAT, [_tool("a")], _said("a private instruction"))
    assert prompt_head.changed(("someone", "other"), [], _said("x")) is None
    said = prompt_head.changed(CHAT, [_tool("a", "secret words")], _said("a private matter"))
    assert "private" not in repr(said) and "secret" not in repr(said)


def test_only_so_many_chats_are_kept():
    for n in range(prompt_head._MOST_CHATS + 5):
        prompt_head.changed(("someone", n), [], [])
    assert len(prompt_head._last) == prompt_head._MOST_CHATS


def test_a_chat_without_a_name_is_not_kept():
    assert prompt_head.changed(None, [], []) is None
    prompt_head.note(None, None, None)
    prompt_head.note(CHAT, None, None)
