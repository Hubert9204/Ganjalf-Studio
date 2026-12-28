# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Passages read earlier in a chat that its documents no longer hold.

A document was replaced with a new version and the question asked again in the same chat: the model answered
from the passages it had already read, with the values of the old version, and said they were the right ones.
Told so in its instructions it did the same: the old text and its own first answer were nearer. So the passages
that are not true any more are taken out of what it is given, and the note stands beside the question.

Each passage is judged on its own, and so is each page that was opened: a later search that finds a part that did not
change says nothing of the part that did. The conversation of the user is never touched, only what the model is given.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any

_CHUNK = re.compile(
    r'<chunk id="\d+" source=("[^"\n]*"|\'[^\'\n]*\')([^>\n]*)>\n(.*?)\n</chunk>', re.DOTALL
)
# What view_document_page writes (page_view.py): its head, the text of the page, then notes for the model.
_OPENED = re.compile(
    r"\A([^\n]+), page (\d+)(?:\. (?:Its text, as far|This page is too heavy)| \(text only)[^\n]*\n(.*)\Z",
    re.DOTALL,
)
_NOTES = re.compile(
    r"(?:\A|\n)\[(?:Roots of this page|Copy formulas|Do not give a formula|Document version)\b.*",
    re.DOTALL,
)
_PAGE = re.compile(r' page="(\d+)"')
_PICTURE = "[Copy formulas from the picture"
_VERSION = re.compile(r"\n\[Document version (\w+)\.\]")
_GONE = "(This document was changed or removed after it was read here, so this passage is not shown any more.)"
_GONE_PAGE = re.compile(r"\A([^\n]+), page \d+\. " + re.escape(_GONE))
_NOTE = "\n\n[Ganjalf: since they were read in this conversation, these documents were changed or removed: "


@dataclass(frozen = True)
class Read:
    name: str
    text: str
    # Where it was read: what is on another page now does not confirm it. None: the document had no pages.
    page: int | None = None
    # The whole page, opened; a search gives a piece of any length.
    opened: bool = False
    version: str = ""


def _plain(text: str) -> str:
    return " ".join(text.replace("\u221a(see the roots below)", "\u221a").split())


def opened(text: str) -> Read | None:
    found = _OPENED.match(text)
    if not found:
        return None
    name, page, rest = found.groups()
    version = _VERSION.search(rest)
    body = _NOTES.sub("", rest).strip()
    return Read(
        name,
        "" if body == "(none)" else body,
        int(page),
        True,
        version.group(1) if version else "",
    )


class _Documents:
    """The documents the chat reads, asked once for each name."""

    def __init__(self, conn, scopes: list[str]):
        self.conn, self.scopes = conn, scopes
        self.known: dict[str, list] = {}
        self.chunks: dict[str, list[tuple[int | None, str]]] = {}

    def named(self, name: str) -> list:
        """Those of that name that this chat reads; where it reads none, those of the account.

        Another project or knowledge base can have been chosen since: the file itself did not change."""
        if name not in self.known:
            rows = self.conn.execute(
                "SELECT id, scope, sha256 FROM documents d WHERE filename=? AND status='completed' "
                # As the search does: not the last version of a file that left a linked folder.
                "AND NOT EXISTS (SELECT 1 FROM linked_folder_retired_scopes r WHERE r.scope=d.scope) "
                "AND (linked_folder_id IS NULL OR EXISTS "
                "(SELECT 1 FROM linked_folder_files f WHERE f.document_id=d.id))",
                (name,),
            ).fetchall()
            self.known[name] = [row for row in rows if row["scope"] in self.scopes] or rows
        return self.known[name]

    def pieces(self, document: str) -> list[tuple[int | None, str]]:
        """Its passages with their page, and each page in one: a change before a passage moves where the passages are cut."""
        if document not in self.chunks:
            from .tool import _drop_chunk_overlap, _inside

            found, pages, end, number = [], {}, {}, {}
            for row in self.conn.execute(
                "SELECT text, page_number, source_page_index, page_char_start, page_char_end FROM chunks "
                "WHERE document_id=? ORDER BY chunk_index",
                (document,),
            ):
                text, page = row["text"] or "", row["source_page_index"]
                start, before = row["page_char_start"], end.get(page)
                found.append((row["page_number"], text))
                number.setdefault(page, row["page_number"])
                if start is None or row["page_char_end"] is None:
                    continue
                rest = _drop_chunk_overlap(text, start, before)
                gap = " " if before is None or start > before else ""
                pages[page] = pages.get(page, "") + gap + rest
                end[page] = max(row["page_char_end"], before or 0)
            whole = [(number[page], text) for page, text in pages.items()]
            self.chunks[document] = [(at, _plain(_inside(text))) for at, text in (*found, *whole)]
        return self.chunks[document]

    def still_there(self, read: Read) -> bool:
        here = self.named(read.name)
        if not read.opened:
            from .tool import _inside
            wanted = _plain(_inside(read.text))
            return any(
                wanted in piece and read.page in (None, at)
                for one in here
                for at, piece in self.pieces(one["id"])
            )
        from .page_view import text_of_page

        for one in here:
            now = text_of_page(self.conn, one["id"], read.page).strip()
            if _plain(now) != _plain(read.text):
                continue
            # A page that is only a picture: the text is the same, none, and the version tells.
            if now or not read.version or str(one["sha256"]).startswith(read.version):
                return True
        return False

    def same_picture(self, read: Read) -> bool:
        """A drawing can change under the same words. Read before versions were written: nothing tells."""
        return not read.version or any(
            str(one["sha256"]).startswith(read.version) for one in self.named(read.name)
        )


def documents(rag_scope: dict | None, conn) -> _Documents | None:
    from .store import _scopes
    from .tool import scope_to_search

    given = rag_scope or {}
    scope = scope_to_search(
        conn, given.get("kb_id"), given.get("thread_id"), given.get("project_id")
    )
    return _Documents(conn, _scopes(scope)) if scope else None


def _get(one: Any, name: str) -> Any:
    return one.get(name) if isinstance(one, dict) else getattr(one, name, None)


def _with(one: Any, **changes: Any) -> Any:
    return {**one, **changes} if isinstance(one, dict) else one.model_copy(update = changes)


def _cleaned(text: str, there: _Documents) -> str:
    page = opened(text)
    if page:
        # The picture of the page follows its text, and goes with it.
        if there.still_there(page) and (_PICTURE not in text or there.same_picture(page)):
            return text
        return f"{page.name}, page {page.page}. {_GONE}"

    def piece(found: re.Match) -> str:
        source, more, passage = found.groups()
        whole, start = found.group(0), found.start()
        at = _PAGE.search(more)
        # " turn=" is a turn of the conversation, not a document.
        if (
            " turn=" in more
            or passage == _GONE
            or there.still_there(
                Read(html.unescape(source[1:-1]), passage, int(at.group(1)) if at else None)
            )
        ):
            return whole
        return whole[: found.start(3) - start] + _GONE + whole[found.end(3) - start :]

    return _CHUNK.sub(piece, text)


def without(messages: list, rag_scope: dict | None) -> list:
    """The messages without the passages that are not in the documents any more. The same list where all are."""
    if not rag_scope or not any(_get(one, "role") == "tool" for one in messages or []):
        return messages
    from storage import rag_db

    conn = rag_db.get_metadata_connection()
    try:
        there = documents(rag_scope, conn)
        if there is None:
            return messages
        given, changed = [], False
        for message in messages:
            content = _get(message, "content")
            new = content
            if _get(message, "role") != "tool":
                pass
            elif isinstance(content, str):
                new = _cleaned(content, there)
            elif isinstance(content, list):
                texts = [_get(part, "text") for part in content]
                kept = [_cleaned(text, there) if isinstance(text, str) else text for text in texts]
                if kept != texts:
                    page = any(isinstance(text, str) and _GONE_PAGE.match(text) for text in kept)
                    new = [
                        part if text is None else _with(part, text = text)
                        for part, text in zip(content, kept)
                        if text is not None or not page
                    ]
            changed = changed or new is not content and new != content
            given.append(message if new == content else _with(message, content = new))
        return given if changed else messages
    finally:
        conn.close()


def _texts(message: Any) -> list[str]:
    content = _get(message, "content")
    parts = content if isinstance(content, list) else []
    found = [content] if isinstance(content, str) else [_get(part, "text") for part in parts]
    return [text for text in found if isinstance(text, str)]


def noted(messages: list) -> list:
    """The note beside the last question, where passages were taken out."""
    gone: dict[str, int] = {}
    shown: dict[str, int] = {}
    for at, message in enumerate(messages or []):
        if _get(message, "role") != "tool":
            continue
        for text in _texts(message):
            page, taken = opened(text), _GONE_PAGE.match(text)
            if page or taken:
                (shown if page else gone)[page.name if page else taken.group(1)] = at
                continue
            for source, more, passage in _CHUNK.findall(text):
                if " turn=" not in more:
                    name = html.unescape(source[1:-1])
                    (gone if passage == _GONE else shown)[name] = at
    if not gone:
        return messages
    names = list(gone)
    listed = ", ".join('"' + " ".join(n.split()).replace('"', "'")[:120] + '"' for n in names[:5])
    if len(names) > 5:
        listed += f" and {len(names) - 5} more"
    again = all(shown.get(name, -1) > at for name, at in gone.items())
    note = f"{_NOTE}{listed}. What was said about them above may not be true any more: " + (
        "answer about them only from the passages still shown, and call search_knowledge_base again for what "
        "is not in those.]"
        if again
        else "call search_knowledge_base again before answering about them, and tell the user what is different.]"
    )
    given = list(messages)
    for index in range(len(given) - 1, -1, -1):
        if _get(given[index], "role") == "user":
            given[index] = _with(given[index], content = _noted(_get(given[index], "content"), note))
            break
    return given


def strip_note(text: str) -> str:
    """The question as the user wrote it."""
    return text.split(_NOTE, 1)[0]


def _noted(content: Any, note: str) -> Any:
    if isinstance(content, str):
        return content + note
    if isinstance(content, list):
        return [*content, {"type": "text", "text": note}]
    return content
