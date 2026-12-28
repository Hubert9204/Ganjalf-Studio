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

The instructions stay the ones it read, too, when all that changed in them is the project's own notes: the
model saves one while it works, and the next message found another first page and read the whole chat again
(26,461 tokens, seen live). What changed in the notes is told with the new message instead.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional

from loggers import get_logger

from . import project_memory

logger = get_logger(__name__)

MAX_CHATS = 8
MAX_CHARS = 48_000_000  # pictures included, as base64

_lock = threading.Lock()
_turns: "OrderedDict[tuple, _Turn]" = OrderedDict()


@dataclass
class _Turn:
    messages: list[dict]  # as sent, the system message left out, the last answer included
    system_asked: list[str]  # the instructions as the chat was asked with, and as they were sent
    system_sent: list[dict]
    notes: str  # the project's notes the model knows of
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


def _has_picture(message: dict) -> bool:
    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_image")
        for part in content
    )


def _split_users(messages: list) -> tuple[list[dict], list[dict]]:
    """(what the user wrote, the turns that only show the model a tool's pictures). The second kind
    follows a tool's result; the page never sends it, the route makes it again from the result."""
    wrote, shown, after_tool = [], [], False
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "user" and after_tool and _has_picture(message):
            shown.append(message)
            continue
        after_tool = message.get("role") == "tool"
        if message.get("role") == "user":
            wrote.append(message)
    return wrote, shown


def tool_pictures(messages: list) -> list[dict]:
    """The parts of the pictures tools made: the ones that may be dropped when there are too many."""
    return [
        part
        for message in _split_users(messages)[1]
        for part in message["content"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]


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


def answer_turn(answer: str, reasoning: str) -> dict:
    turn: dict = {"role": "assistant", "content": answer}
    if reasoning.strip():
        turn["reasoning_content"] = reasoning
    return turn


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
    messages = [m for m in sent if m.get("role") != "system"] + [answer_turn(answer, reasoning)]
    system = _systems(asked)
    turn = _Turn(
        messages = messages,
        system_asked = system,
        system_sent = _of(sent, "system"),
        notes = project_memory.given("\n".join(system)),
        users = [_text(m.get("content")) for m in _split_users(asked)[0]],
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


def _systems(messages: list) -> list[str]:
    return [m["content"] for m in _of(messages, "system") if isinstance(m.get("content"), str)]


def _changed(before: str, now: str) -> str:
    """What to tell of the project's notes that changed since the instructions were written."""
    old, new = before.splitlines(), now.splitlines()
    added = [line for line in new if line.strip() and line not in old]
    gone = [
        line for line in old if line.strip() and line not in new and not line.endswith("so far.")
    ]
    if not added and not gone:
        return ""
    text = "\n".join([*added, *(f"(removed) {line}" for line in gone)])
    if len(text) > 1500:
        text = text[:1500] + "\n[more: read .ganjalf/memory/MEMORY.md]"
    return (
        "\n\n[Not from the user. The project notes in your instructions have changed since; what is new in "
        f"them:\n{text}]"
    )


def _with_text(message: dict, text: str) -> dict:
    content = message.get("content")
    if isinstance(content, list):
        return {**message, "content": [*content, {"type": "text", "text": text}]}
    return {**message, "content": f"{content or ''}{text}"}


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
    users = [_text(m.get("content")) for m in _split_users(before)[0]]
    # A message sent with something added for the model (a skill, a reminder) comes back without it.
    differs = (
        "what the user wrote"
        if len(users) != len(turn.users)
        or any(now not in then for now, then in zip(users, turn.users))
        else "the last answer"
        if _text(before[-1].get("content")) != turn.answer
        else "the tools used"
        if _tool_names(before) != turn.tools
        else ""
    )
    if differs:
        logger.info("chat history: sent as the page has it, %s is not the same", differs)
        return None
    asked_now = _systems(asked)
    if asked_now != turn.system_asked and len(asked_now) == len(turn.system_asked):
        then = project_memory.given("\n".join(turn.system_asked))
        now = project_memory.given("\n".join(asked_now))
        if then and now and [s.replace(now, then) for s in asked_now] == turn.system_asked:
            news = _changed(turn.notes, now)
            if news:
                after = [*after[:-1], _with_text(after[-1], news)]
            with _lock:
                turn.notes = now
            asked_now = turn.system_asked
    if asked_now == turn.system_asked and turn.system_sent:
        system = turn.system_sent
    logger.info("chat history: sent as the model read it (%d messages)", len(turn.messages))
    return [*system, *turn.messages, *after], turn.tokens


def clear_for_tests() -> None:
    with _lock:
        _turns.clear()
