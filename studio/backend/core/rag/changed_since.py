# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Passages read earlier in a chat that its documents no longer hold.

A document was replaced with a new version and the question asked again in the same chat: the model answered
from the passages it had already read, with the values of the old version, and said they were the right ones.
Nothing had told it that the file was another one.
"""

from __future__ import annotations

import html
import re
from typing import Any

_CHUNK = re.compile(
    r'<chunk id="\d+" source=("[^"\n]*"|\'[^\'\n]*\')([^>\n]*)>\n(.*?)\n</chunk>', re.DOTALL
)
_MOST_CHUNKS = 200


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
