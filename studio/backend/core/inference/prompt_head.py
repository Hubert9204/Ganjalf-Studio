# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: says in the log when the head of a chat's prompt is not the one of the message before.

The tools and the instructions come before the conversation: when one of them changes the engine reads the whole
chat again, minutes on a long one, and nothing said which. Only names and lengths are written, never a text.
"""

from __future__ import annotations

import threading
from collections import OrderedDict

from loggers import get_logger

_log = get_logger(__name__)
_MOST_CHATS = 64
_lock = threading.Lock()
_last: "OrderedDict[tuple, tuple]" = OrderedDict()


def _named(tools: list) -> list[tuple[str, int]]:
    return [
        ((tool.get("function") or {}).get("name") or "?", hash(repr(tool)))
        for tool in tools
        if isinstance(tool, dict)
    ]


def _system(messages: list) -> str:
    first = messages[0] if messages else None
    text = first.get("content") if isinstance(first, dict) and first.get("role") == "system" else ""
    return text if isinstance(text, str) else repr(text)


def _first_difference(one: str, two: str) -> int:
    for at, (a, b) in enumerate(zip(one, two)):
        if a != b:
            return at
    return min(len(one), len(two))


def changed(chat: "tuple | None", tools: list, messages: list) -> dict | None:
    """What is different from the last time ``chat`` was here; None when nothing is, or it is new."""
    if not chat:
        return None
    named, system = _named(tools), _system(messages)
    with _lock:
        before = _last.pop(chat, None)
        _last[chat] = (named, system)
        while len(_last) > _MOST_CHATS:
            _last.popitem(last = False)
    if before is None or before == (named, system):
        return None
    old, old_system = before
    was, now = dict(old), dict(named)
    return {
        "added": [name for name, _ in named if name not in was],
        "removed": [name for name, _ in old if name not in now],
        "reworded": [name for name, text in named if name in was and was[name] != text],
        "moved": [n for n, _ in old if n in now] != [n for n, _ in named if n in was],
        "instructions_at": None if system == old_system else _first_difference(old_system, system),
        "instructions": [len(old_system), len(system)],
    }


def note(chat: "tuple | None", tools: list, messages: list) -> None:
    try:
        said = changed(chat, tools, messages)
        if said is not None:
            _log.info("prompt_head_changed", **said)
    except Exception:  # noqa: BLE001 - a note in the log never stops an answer
        pass
