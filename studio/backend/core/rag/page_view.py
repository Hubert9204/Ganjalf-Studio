# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the page of a document as it is printed, for what a PDF's text does not carry.

A formula read out of a PDF comes in pieces ("1 + [R][2]", a fraction on six lines), and a wrong formula gives a
wrong design. The search says which passages have one, and this shows the page: to a model that sees, its picture."""

from __future__ import annotations

import json
import os
import re

from core.inference.document_page_tool import VIEW_DOCUMENT_PAGE
from storage import rag_db

from . import config, page_drawing

_SMALL_SIDE = 1024  # for a chat with little room left: about 700 tokens instead of 1,700
_ROOMY_TOKENS = 6_000

# Letters of the mathematical alphabets, and the marks pymupdf4llm leaves around a raised or lowered letter.
_MATH = re.compile("[\U0001d400-\U0001d7ff]|\\]\\[|_\\[|\\[[^\\]\\s]{1,3}\\](?=\\s|$)|[∫∑∏√∂∇]")
_FEWEST_MARKS = 3


def broken_formulas(text: str) -> bool:
    return len(_MATH.findall(text or "")) >= _FEWEST_MARKS


def formulas_note(sources: list[dict]) -> str:
    """Said once after the passages, naming those whose formulas are not to be trusted."""
    named = [
        f"{source['citationId']} ({source['filename']}, page {source['page']})"
        for source in sources
        if source.get("page") and broken_formulas(source.get("text") or "")
    ]
    if not named:
        return ""
    return (
        f"\n\n[The formulas of these passages were read badly from the PDF: {'; '.join(named)}. Before using "
        f"one, open its page with {VIEW_DOCUMENT_PAGE}. If you cannot see it clearly, say so.]"
    )


def _last_part(filename: str) -> str:
    return filename.replace("\\", "/").rsplit("/", 1)[-1].lower()


# "Unit07_300215.pdf", "Unit07_300215", "dispense.pdf": a word that can only be the name of a file.
_FILE_WORD = re.compile(r"[\w.()-]*(?:\d[\w()-]*|\w\.[a-z]{2,4})\b", re.IGNORECASE)
_FEWEST_LETTERS = 5
_MOST_NAMED = 5


def named_note(conn, scopes: list[str], query: str) -> str:
    """The search reads what the documents say, not how they are called. Asked for a page of a file by its name,
    Qwen found nothing and answered that the file did not exist."""
    words = {
        os.path.splitext(word)[0].lower()
        for word in _FILE_WORD.findall(query)
        if len(word) >= _FEWEST_LETTERS
    }
    if not words or not scopes:
        return ""
    rows = conn.execute(
        f"SELECT filename FROM documents WHERE scope IN ({','.join('?' * len(scopes))}) "
        "AND status='completed' ORDER BY filename",
        scopes,
    )
    named = [
        row["filename"]
        for row in rows
        if any(word in _last_part(row["filename"]) for word in words)
    ][:_MOST_NAMED]
    if not named:
        return ""
    return (
        f"\n\n[There is a document with the name asked for: {'; '.join(named)}. The search does not read names: to read "
        f"it, open its pages with {VIEW_DOCUMENT_PAGE}, or search again with that name in 'within'.]"
    )


def _find(conn, scopes: list[str], wanted: str) -> tuple[dict | None, str]:
    rows = [
        dict(row)
        for row in conn.execute(
            f"SELECT id, filename, stored_path, linked_folder_id, sha256 FROM documents WHERE scope IN "
            f"({','.join('?' * len(scopes))}) AND status='completed'",
            scopes,
        )
    ]
    name = wanted.strip().replace("\\", "/").lower()
    last = _last_part(name)
    same = (
        [row for row in rows if row["filename"].lower() == name]
        or [row for row in rows if _last_part(row["filename"]) == last]
        or [row for row in rows if os.path.splitext(_last_part(row["filename"]))[0] == last]
    )
    if len(same) == 1:
        return same[0], ""
    if same:
        names = ", ".join(sorted(row["filename"] for row in same)[:10])
        return None, f"Error: more than one document has that name: {names}. Give the whole name."
    return None, f"Error: there is no document named {wanted!r} here. Use the source of a search."


def _file_of(document: dict) -> str | None:
    from utils.paths import rag_uploads_root

    path = document["stored_path"] or ""
    uploads = os.path.realpath(str(rag_uploads_root()))
    if os.path.realpath(path).startswith(uploads + os.sep):
        return path if os.path.isfile(path) else None
    if document["linked_folder_id"]:
        from .folder_sync import linked_original
        return linked_original(document["id"])
    return None


def text_of_page(conn, document_id: str, number: int) -> str:
    rows = conn.execute(
        "SELECT text FROM chunks WHERE document_id=? AND page_number=? ORDER BY chunk_index",
        (document_id, number),
    )
    return "\n".join(row["text"] for row in rows)[: config.CHUNK_TOKENS * 8]


def view_document_page(
    arguments: dict,
    rag_scope: dict | None,
    room_tokens: int | None = None,
) -> str:
    from .tool import _resolve_scope, scope_to_search

    scope = rag_scope or {}
    scopes = _resolve_scope(scope.get("kb_id"), scope.get("thread_id"), scope.get("project_id"))
    if not scopes:
        return "Error: no documents are attached to this chat."
    wanted = arguments.get("document")
    try:
        number = int(arguments.get("page"))
    except (TypeError, ValueError):
        return "Error: 'page' must be a number, from 1."
    if not isinstance(wanted, str) or not wanted.strip():
        return "Error: 'document' must be the document's name."
    if not rag_db.RAG_AVAILABLE:
        return "Error: the documents are unavailable on this server."
    conn = rag_db.get_connection()
    try:
        scopes = scope_to_search(
            conn, scope.get("kb_id"), scope.get("thread_id"), scope.get("project_id")
        )
        document, error = _find(conn, [scopes] if isinstance(scopes, str) else scopes, wanted)
        if document is None:
            return error
        body = text_of_page(conn, document["id"], number)
    finally:
        conn.close()
    head = f"{document['filename']}, page {number}"
    # What core/rag/changed_since.py knows a page by when it has no text.
    version = f"[Document version {str(document['sha256'])[:8]}.]"
    path = _file_of(document)
    if path is None or not path.lower().endswith(".pdf"):
        if not body:
            return f"Error: {document['filename']} has no page {number} that can be shown."
        return f"{head} (text only: this document has no printed pages here)\n{body}\n{version}"
    small = room_tokens is not None and room_tokens < _ROOMY_TOKENS
    drawn = page_drawing.draw(path, number, _SMALL_SIDE if small else page_drawing.MAX_SIDE)
    if "pages" in drawn:
        return (
            f"Error: {document['filename']} has {drawn['pages']} pages: there is no page {number}."
        )
    if "picture" not in drawn:
        return (
            f"{head}. This page is too heavy to be drawn, or its file is damaged: there is no picture of it. Its text, "
            "as far as it could be read, in which signs, exponents, fractions and roots are lost:\n"
            f"{body or '(none)'}\n[Do not give a formula of this page as certain.]\n{version}"
        )
    from core.inference.mcp_images import SENTINEL

    # Out of time after the picture: then none is measured.
    roots = _roots_note(drawn.get("roots") or ([], [""] * body.count("√")))
    if roots:
        body = body.replace("√", "√(see the roots below)")
    return (
        f"{head}. Its text, as far as it could be read (signs, exponents, fractions and roots are lost in it):\n"
        f"{body or '(none)'}\n{roots}[Copy formulas from the picture of the page: every sign, what is an exponent, what is "
        "under the line of a root. Then check that they agree with each other and with their units. Say which "
        "part you cannot see clearly: do not call a formula verified unless you compared it.]\n"
        f"{version}\n"
        + SENTINEL
        + json.dumps([{"data": drawn["picture"], "mimeType": "image/png"}])
    )


def _roots_note(roots) -> str:
    """What was measured and what was not, told apart: the text gives both the same sign."""
    measured, others = roots
    if not measured and not others:
        return ""
    parts = []
    if measured:
        parts.append(
            "MEASURED on their printed line, only what is inside the brackets is under the root: "
            + ", ".join(f'"{one}"' for one in measured)
            + "."
        )
    after = ", ".join(f'"{hint}"' for hint in dict.fromkeys(others) if hint)
    parts.append(
        "NOT MEASURED: "
        + (
            f"{len(others)} more" + (f" (after {after})" if after else "")
            if others
            else "any other"
        )
        + ". How far these reach is only in the picture: do not take it from the text or from the measured ones, "
        "and if you cannot see it there, say so."
    )
    return f"[Roots of this page. {' '.join(parts)}]\n"


_CONTENT_WORD = re.compile(r"[^\W\d_]{4,}")


def nothing_found_note(query: str, sources: list[dict]) -> str:
    """The nearest passages are returned whatever is asked: with none of the question's words in them, the
    model must hear that the documents may not have the answer, or it presents them as one."""
    from storage.word_stems import italian_stem

    asked = {italian_stem(word) for word in _CONTENT_WORD.findall(query)} - _ASKING
    if not asked or not sources:
        return ""
    there = {
        italian_stem(word)
        for source in sources
        for word in _CONTENT_WORD.findall(source.get("text") or "")
    }
    if any(word in there or word.rstrip("s") in there or word + "s" in there for word in asked):
        return ""
    return (
        "\n\n[None of the words of this search are in these passages: they are only the nearest ones. If they "
        "do not answer the question, say that the documents do not, and do not cite them.]"
    )


# Words of the asking, not of the subject.
_ASKING = {
    "come", "cosa", "qual", "quant", "quand", "dov", "perch", "spieg", "trov", "cerc", "document", "dispens",
    "what", "which", "when", "where", "explain", "about", "find", "search", "does", "sono", "dell", "dall",
}  # fmt: skip
