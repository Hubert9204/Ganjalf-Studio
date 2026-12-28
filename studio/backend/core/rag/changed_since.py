# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Passages read earlier in a chat that its documents no longer hold.

A document was replaced with a new version and the question asked again in the same chat: the model answered
from the passages it had already read, with the values of the old version, and said they were the right ones.
Told so in its instructions it did the same: the old text and its own first answer were nearer. So the passages
that are not true any more are taken out of what it is given, and the note stands beside the question.
"""

from __future__ import annotations

import html
import re
from typing import Any

_CHUNK = re.compile(
    r'<chunk id="\d+" source=("[^"\n]*"|\'[^\'\n]*\')([^>\n]*)>\n(.*?)\n</chunk>', re.DOTALL
)
_MOST_CHUNKS = 200
_GONE = "(This document was changed or removed after it was read here, so this passage is not shown any more.)"
_NOTE = "\n\n[Ganjalf: since they were read in this conversation, these documents were changed or removed: "


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
    return ""


def read_last(messages: list | None) -> dict[str, list[str]]:
    """For each document, the passages of the last result that holds some of it."""
    found: dict[str, list[str]] = {}
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        here: dict[str, list[str]] = {}
        for source, more, text in _CHUNK.findall(_text(message.get("content"))):
            # A turn of the conversation, not a document.
            if " turn=" not in more:
                here.setdefault(html.unescape(source[1:-1]), []).append(text)
        found.update(here)
    return found


def changed(messages: list | None, rag_scope: dict | None) -> list[str]:
    """The names of the documents read in this chat whose passages are not in them any more."""
    read = read_last(messages)
    if not read or not rag_scope:
        return []
    from core.rag.tool import _inside, scope_to_search
    from storage import rag_db

    from .store import _scopes

    gone: list[str] = []
    conn = rag_db.get_metadata_connection()
    try:
        scope = scope_to_search(
            conn, rag_scope.get("kb_id"), rag_scope.get("thread_id"), rag_scope.get("project_id")
        )
        scopes = _scopes(scope) if scope else []
        for name, passages in read.items():
            ids = {
                row["id"]: row["scope"]
                for row in conn.execute(
                    "SELECT id, scope FROM documents WHERE filename=? AND status='completed'",
                    (name,),
                )
            }
            here = [i for i, of in ids.items() if of in scopes]
            if ids and not here:
                # Another project or knowledge base was chosen: the file itself did not change.
                continue
            missing = {" ".join(text.split()) for text in passages[:_MOST_CHUNKS]}
            for document in here:
                for row in conn.execute("SELECT text FROM chunks WHERE document_id=?", (document,)):
                    now = " ".join(_inside(row["text"]).split())
                    missing = {text for text in missing if text not in now}
                    if not missing:
                        break
            if missing:
                gone.append(name)
    finally:
        conn.close()
    return gone


def strip_note(text: str) -> str:
    """The question as the user wrote it."""
    return text.split(_NOTE, 1)[0]


def _noted(content: Any, note: str) -> Any:
    if isinstance(content, str):
        return content + note
    if isinstance(content, list):
        return [*content, {"type": "text", "text": note}]
    return content


def without(messages: list, names: list[str]) -> list:
    """The conversation without the old passages of these documents, and a note by the last question."""
    if not names:
        return messages

    def gone(found: re.Match) -> str:
        source, more, _ = found.groups()
        whole, start = found.group(0), found.start()
        if " turn=" in more or html.unescape(source[1:-1]) not in names:
            return whole
        return whole[: found.start(3) - start] + _GONE + whole[found.end(3) - start :]

    given = []
    for message in messages:
        content = message.get("content")
        if message.get("role") == "tool" and isinstance(content, str):
            message = {**message, "content": _CHUNK.sub(gone, content)}
        elif message.get("role") == "tool" and isinstance(content, list):
            parts = [
                {**p, "text": _CHUNK.sub(gone, p["text"])}
                if isinstance(p, dict) and isinstance(p.get("text"), str)
                else p
                for p in content
            ]
            message = {**message, "content": parts}
        given.append(message)
    listed = ", ".join(
        '"' + " ".join(name.split()).replace('"', "'")[:120] + '"' for name in names[:5]
    )
    if len(names) > 5:
        listed += f" and {len(names) - 5} more"
    note = (
        f"{_NOTE}{listed}. What was said about them above may not be true any more: call "
        "search_knowledge_base again before answering about them, and tell the user what is different.]"
    )
    for index in range(len(given) - 1, -1, -1):
        if given[index].get("role") == "user":
            given[index] = {**given[index], "content": _noted(given[index].get("content"), note)}
            break
    return given
