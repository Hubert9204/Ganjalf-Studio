# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: what the model really read in a chat's last turn, for the next one.

The page keeps a chat to show it, and sends it back almost as the model read it: the reasoning of past
rounds only when asked, an empty result as ``{"result":""}``, without the notes and the hidden turns the
loop added. Every difference makes llama-server read again all that follows it, and a hybrid model
cannot go back but to a checkpoint: 47,727 tokens, two minutes, at a new message on a real game, and 20
where nothing differed. So the server remembers the messages it sent, in memory, for the last chats.

Used only when the chat that comes back is surely that one: the same user messages, the same tools in
the same order, the same last answer. An edit, a retry, a cut or compacted history: the page's version
stands, as before.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional

MAX_CHATS = 8
MAX_CHARS = 48_000_000  # pictures included, as base64

_lock = threading.Lock()
_turns: "OrderedDict[tuple, _Turn]" = OrderedDict()


@dataclass
class _Turn:
    messages: list[dict]  # as sent, the system message left out, the last answer included
    users: list[str]
    tools: list[str]
    answer: str
    tokens: int
    chars: int


def _text(content: Any) -> str:
    if isinstance(content, list):
        content = "\n".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") in ("text", "input_text")
        )
    return " ".join(str(content or "").split())


def _of(messages: list, role: str) -> list[dict]:
    return [m for m in messages if isinstance(m, dict) and m.get("role") == role]


def _tool_names(messages: list) -> list[str]:
    return [
        str((call.get("function") or {}).get("name") or "")
        for message in _of(messages, "assistant")
        for call in message.get("tool_calls") or []
        if isinstance(call, dict)
    ]


def _size(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return sum(_size(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_size(v) for v in value)
    return 8


def _key(chat: Optional[str], model: Any) -> Optional[tuple]:
    if not chat:
        return None
    from utils.account_context import current_account_id
    return (current_account_id(), str(chat), str(model))


def remember(
    chat: Optional[str],
    model: Any,
    asked: list[dict],
    sent: list[dict],
    answer: str,
    reasoning: str,
    tokens: int = 0,
) -> None:
    """After a turn: ``asked`` is what the page sent, ``sent`` the last request's messages."""
    key = _key(chat, model)
    if key is None or not answer.strip():
        return
    last: dict = {"role": "assistant", "content": answer}
    if reasoning.strip():
        last["reasoning_content"] = reasoning
    messages = [m for m in sent if m.get("role") != "system"] + [last]
    turn = _Turn(
        messages = messages,
        users = [_text(m.get("content")) for m in _of(asked, "user")],
        tools = _tool_names(messages),
        answer = _text(answer),
        tokens = int(tokens or 0),
        chars = _size(messages),
    )
    with _lock:
        _turns.pop(key, None)
        _turns[key] = turn
        while _turns and (
            len(_turns) > MAX_CHATS or sum(t.chars for t in _turns.values()) > MAX_CHARS
        ):
            _turns.popitem(last = False)


def forget(chat: Optional[str], model: Any) -> None:
    key = _key(chat, model)
    if key is not None:
        with _lock:
            _turns.pop(key, None)


def recall(chat: Optional[str], model: Any, asked: list[dict]) -> Optional[tuple[list[dict], int]]:
    """``asked`` with everything up to its last answer as the model read it, and the tokens it had
    then; None when it is not surely the same chat."""
    key = _key(chat, model)
    if key is None:
        return None
    with _lock:
        turn = _turns.get(key)
        if turn is not None:
            _turns.move_to_end(key)
    if turn is None:
        return None
    system = [m for m in asked if m.get("role") == "system"]
    rest = [m for m in asked if m.get("role") != "system"]
    ends = max((i for i, m in enumerate(rest) if m.get("role") == "assistant"), default = -1)
    before, after = rest[: ends + 1], rest[ends + 1 :]
    if ends < 0 or not after or any(m.get("role") != "user" for m in after):
        return None
    users = [_text(m.get("content")) for m in _of(before, "user")]
    # A message sent with something added for the model (a skill, a reminder) comes back without it.
    if len(users) != len(turn.users) or any(
        now not in then for now, then in zip(users, turn.users)
    ):
        return None
    if _text(before[-1].get("content")) != turn.answer or _tool_names(before) != turn.tools:
        return None
    return [*system, *turn.messages, *after], turn.tokens


def clear_for_tests() -> None:
    with _lock:
        _turns.clear()
