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

An answer stopped half way is kept too, as far as the model got (``listen``): a Stop is mostly followed by a
correction, and that one read the turn again, a minute for 16,000 tokens. Where the last turn cannot be the
same, the ones before it still are.
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional

from loggers import get_logger

from . import project_memory

logger = get_logger(__name__)

MAX_CHATS = 8
MAX_CHARS = 48_000_000  # pictures included, as base64
# After a Stop the server may have a few words the page never got.
_LATE_CHARS = 200

# How an empty result comes back: as the page writes it, or as a request's messages are made ready.
_EMPTY = ("", '{"result":""}', "(no output)")

_lock = threading.Lock()
_turns: "OrderedDict[tuple, _Turn]" = OrderedDict()
# The request each chat has in hand, or had when it was stopped.
_open: "OrderedDict[tuple, Listening]" = OrderedDict()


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
    without_thoughts: bool = (
        False  # the model no longer read what it had thought in the turns before
    )


class Listening:
    """One request to the model while it answers."""

    def __init__(self, asked: list[dict], sent: list[dict]):
        self.asked, self.sent = asked, sent
        self.words: list[str] = []
        self.thoughts: list[str] = []

    def turn(self) -> _Turn:
        return _turn(self.asked, self.sent, "".join(self.words), "".join(self.thoughts), 0)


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
    without_thoughts: bool = False,
) -> None:
    """After a turn: ``asked`` is what the page sent, ``sent`` the last request's messages."""
    key = _key(chat, model)
    if key is None:
        return
    with _lock:
        _open.pop(key, None)
    if not answer.strip():
        return
    turn = _turn(asked, sent, answer, reasoning, tokens)
    turn.without_thoughts = without_thoughts
    with _lock:
        _turns.pop(key, None)
        _turns[key] = turn
        while _turns and (
            len(_turns) > MAX_CHATS or sum(t.chars for t in _turns.values()) > MAX_CHARS
        ):
            _turns.popitem(last = False)


def listen(
    chat: Optional[str], model: Any, asked: list[dict], sent: list[dict]
) -> Optional[Listening]:
    """A request begins: what comes back is told to what this returns, and is there if it is stopped."""
    key = _key(chat, model)
    if key is None:
        return None
    heard = Listening(asked, list(sent))
    with _lock:
        _open.pop(key, None)
        _open[key] = heard
        while len(_open) > MAX_CHATS:
            _open.popitem(last = False)
    return heard


def _turn(asked: list[dict], sent: list[dict], answer: str, reasoning: str, tokens: int) -> _Turn:
    messages = [m for m in sent if m.get("role") != "system"] + [answer_turn(answer, reasoning)]
    system = _systems(asked)
    return _Turn(
        messages = messages,
        system_asked = system,
        system_sent = _of(sent, "system"),
        notes = project_memory.given("\n".join(system)),
        users = [_text(m.get("content")) for m in _split_users(asked)[0]],
        tools = _tool_names(messages),
        answer = _text(answer),
        tokens = int(tokens or 0) or _tokens_about(messages),
        chars = _size(messages),
    )


def _tokens_about(messages: list) -> int:
    """Three characters a token, a thousand tokens a picture: only to know if there is room to spare."""
    pictures = sum(
        1
        for m in messages
        if isinstance(m.get("content"), list)
        for part in m["content"]
        if isinstance(part, dict) and part.get("type") not in ("text", "input_text")
    )
    words = sum(
        len(_text(m.get("content")))
        + len(str(m.get("reasoning_content") or ""))
        + _size(m.get("tool_calls") or [])
        for m in messages
    )
    return words // 3 + 1000 * pictures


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
            _open.pop(key, None)


def _date_in(systems: list[str]) -> str:
    """The sentence that tells the model today's date; "" when none does."""
    from utils.current_date_prompt_settings import CURRENT_DATE_PROMPT_PREFIX

    found = re.search(
        re.escape(CURRENT_DATE_PROMPT_PREFIX) + r"\d{4}-\d\d-\d\d\.", "\n".join(systems)
    )
    return found[0] if found else ""


def _difference(turn: _Turn, before: list[dict]) -> str:
    """What the page's messages have that the remembered ones have not; "" when they are the same."""
    users = [_text(m.get("content")) for m in _split_users(before)[0]]
    # A message sent with something added for the model (a skill, a reminder) comes back without it.
    if len(users) != len(turn.users) or any(
        now not in then for now, then in zip(users, turn.users)
    ):
        return "what the user wrote"
    shown = _tool_names(before)
    # A repeated call is not run and the model's history has no trace of it, but its card had begun: the page
    # closes it empty and sends it back.
    if shown != turn.tools and _tool_names(_without_unrun(before, turn)) != turn.tools:
        return f"the tools used ({_unlike(shown, turn.tools)})"
    return ""


def _without_unrun(before: list[dict], turn: _Turn) -> list[dict]:
    """``before`` without the calls that came back empty and that the model's history does not know."""
    known = {call.get("id") for m in turn.messages for call in m.get("tool_calls") or []}
    empty = {
        m.get("tool_call_id")
        for m in _of(before, "tool")
        if _text(m.get("content")) in _EMPTY and m.get("tool_call_id") not in known
    }
    return [
        {**m, "tool_calls": [c for c in m["tool_calls"] if c.get("id") not in empty]}
        if m.get("tool_calls")
        else m
        for m in before
    ]


def _unlike(page: list[str], model: list[str]) -> str:
    """Where two lists of tools part, by name: a chat of 69,000 tokens was read again for three minutes and the log
    did not say which call the page had lost."""
    at = next(
        (n for n, (a, b) in enumerate(zip(page, model)) if a != b), min(len(page), len(model))
    )
    said = lambda names: ", ".join(names[at : at + 3]) or "nothing"
    return (
        f"{len(page)} on the page, {len(model)} read; from number {at + 1} the page has {said(page)} "
        f"and the model {said(model)}"
    )


def _stopped(turn: _Turn, before: list[dict]) -> Optional[list[dict]]:
    """The messages of a turn that was stopped, if ``before`` is the page's version of it."""
    last = next((m for m in reversed(before) if m.get("role") != "user"), None)
    if last is None or _difference(turn, before):
        return None
    said = _text(last.get("content")) if last.get("role") == "assistant" else ""
    if last.get("tool_calls"):
        return None
    if turn.answer:
        if not said or not turn.answer.startswith(said):
            return None
        if len(turn.answer) - len(said) > _LATE_CHARS:
            return None
        return turn.messages
    # Stopped while it thought: the page has nothing to show, or a line of its own that says so.
    if len(said) > _LATE_CHARS or not turn.messages[-1].get("reasoning_content"):
        return None
    return [*turn.messages[:-1], {**turn.messages[-1], "content": said}]


def recall(chat: Optional[str], model: Any, asked: list[dict]) -> Optional[tuple[list[dict], int]]:
    """``asked`` with everything up to its last answer as the model read it, and the tokens it had
    then; None when it is not surely the same chat."""
    key = _key(chat, model)
    if key is None:
        return None
    with _lock:
        turn, heard = _turns.get(key), _open.get(key)
        if turn is not None:
            _turns.move_to_end(key)
    system = [m for m in asked if m.get("role") == "system"]
    rest = [m for m in asked if m.get("role") != "system"]
    new = len(rest)
    shown = {id(m) for m in _split_users(rest)[1]}
    while new and rest[new - 1].get("role") == "user" and id(rest[new - 1]) not in shown:
        new -= 1
    messages = None
    if heard is not None and 0 < new < len(rest):
        # Stopped, or a second window asks while the first is still answered: then the texts differ.
        stopped = heard.turn()
        messages = _stopped(stopped, rest[:new])
        if messages is not None:
            turn, after = stopped, rest[new:]
    if messages is None:
        if turn is None:
            return None
        differs = "the last answer"
        for ends in range(len(rest) - 1, 0, -1):
            message = rest[ends - 1]
            if message.get("role") != "assistant" or rest[ends].get("role") != "user":
                continue
            if _text(message.get("content")) == turn.answer:
                differs = _difference(turn, rest[:ends])
                if not differs:
                    messages, after = turn.messages, rest[ends:]
                    break
        if messages is None:
            logger.info("chat history: sent as the page has it, %s is not the same", differs)
            return None
    asked_now = _systems(asked)
    # Past midnight the date is all that changed: 39,000 tokens read again, 150 s, seen live.
    told, today = _date_in(turn.system_asked), _date_in(asked_now)
    if told and today and told != today:
        asked_now = [s.replace(today, told) for s in asked_now]
        after = [
            *after[:-1],
            _with_text(after[-1], f"\n\n[Not from the user. A new day has begun. {today}]"),
        ]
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
    logger.info(
        "chat history: sent as the model read it (%d messages, %d as the page has them)",
        len(messages),
        len(after),
    )
    # Turns after the remembered one count too.
    later = _tokens_about(after) if any(m.get("role") != "user" for m in after) else 0
    return [*system, *messages, *after], turn.tokens + later


def without_thoughts(chat: Optional[str], model: Any) -> bool:
    """Whether the old thoughts were already left out of this chat. Then they stay out: without them it is short
    enough to have them again, and each time the whole chat was read again, to and fro."""
    with _lock:
        turn = _turns.get(_key(chat, model) or ())
    return turn is not None and turn.without_thoughts


def clear_for_tests() -> None:
    with _lock:
        _open.clear()
        _turns.clear()
