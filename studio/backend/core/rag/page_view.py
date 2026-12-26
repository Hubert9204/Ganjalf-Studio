# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the page of a document as it is printed, for what a PDF's text does not carry.

A formula read out of a PDF comes in pieces ("1 + [R][2]", a fraction on six lines), and a wrong formula gives a
wrong design. The search says which passages have one, and this shows the page: to a model that sees, its picture."""

from __future__ import annotations

import base64
import json
import logging
import os
import re

from core.inference.document_page_tool import VIEW_DOCUMENT_PAGE
from storage import rag_db

from . import config

logger = logging.getLogger(__name__)

# A minus or an exponent of a note set in 10 points needs this much; the picture is sent as drawn (AS_TAKEN_TOOLS).
_DPI = 170
_MAX_SIDE = 1600
_SMALL_SIDE = 1024  # for a chat with little room left: about 700 tokens instead of 1,700
_ROOMY_TOKENS = 6_000
_MARGIN = 12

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


def _find(conn, scopes: list[str], wanted: str) -> tuple[dict | None, str]:
    rows = [
        dict(row)
        for row in conn.execute(
            f"SELECT id, filename, stored_path, linked_folder_id FROM documents WHERE scope IN "
            f"({','.join('?' * len(scopes))}) AND status='completed'",
            scopes,
        )
    ]
    name = wanted.strip().replace("\\", "/").lower()
    same = [row for row in rows if row["filename"].lower() == name] or [
        row for row in rows if row["filename"].rsplit("/", 1)[-1].lower() == name.rsplit("/", 1)[-1]
    ]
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
        texts = [
            row["text"]
            for row in conn.execute(
                "SELECT text FROM chunks WHERE document_id=? AND page_number=? ORDER BY chunk_index",
                (document["id"], number),
            )
        ]
    finally:
        conn.close()
    head = f"{document['filename']}, page {number}"
    body = "\n".join(texts)[: config.CHUNK_TOKENS * 8]
    path = _file_of(document)
    if path is None or not path.lower().endswith(".pdf"):
        if not texts:
            return f"Error: {document['filename']} has no page {number} that can be shown."
        return f"{head} (text only: this document has no printed pages here)\n{body}"
    small = room_tokens is not None and room_tokens < _ROOMY_TOKENS
    picture = _picture(path, number, _SMALL_SIDE if small else _MAX_SIDE)
    if isinstance(picture, int):
        return f"Error: {document['filename']} has {picture} pages: there is no page {number}."
    from core.inference.mcp_images import SENTINEL

    roots = _roots(path, number)
    if roots:
        body = body.replace("√", "√(how far it reaches is written below)")
    return (
        f"{head}. Its text, as far as it could be read (signs, exponents, fractions and roots are lost in it):\n"
        f"{body or '(none)'}\n{roots}[Copy formulas from the picture of the page: every sign, what is an exponent, what is "
        "under the line of a root. Then check that they agree with each other and with their units. Say which "
        "part you cannot see clearly: do not call a formula verified unless you compared it.]\n"
        + SENTINEL
        + json.dumps([{"data": picture, "mimeType": "image/png"}])
    )


def _picture(
    path: str,
    number: int,
    side: int = _MAX_SIDE,
) -> "str | int":
    """The page as base64 PNG, or how many pages there are when it is not one of them."""
    from .parsers import mupdf_serialized

    @mupdf_serialized
    def draw() -> "bytes | int":
        import pymupdf
        with pymupdf.open(path) as pdf:
            if not 1 <= number <= pdf.page_count:
                return pdf.page_count
            page = pdf[number - 1]
            clip = _printed_part(page)
            longest = max(clip.width, clip.height) / 72
            dpi = min(_DPI, int(side / longest)) if longest else _DPI
            return page.get_pixmap(dpi = max(36, dpi), clip = clip, alpha = False).tobytes("png")

    drawn = draw()
    return drawn if isinstance(drawn, int) else base64.b64encode(drawn).decode("ascii")


def _roots(path: str, number: int) -> str:
    from .page_roots import roots_of
    from .parsers import mupdf_serialized

    @mupdf_serialized
    def measure() -> list[str]:
        import pymupdf
        with pymupdf.open(path) as pdf:
            return roots_of(pdf[number - 1])

    try:
        found = measure()
    except Exception:  # noqa: BLE001 -- the page is worth showing without them
        logger.debug("roots of a page not measured", exc_info = True)
        return ""
    if not found:
        return ""
    return (
        "[Roots of this page, measured on their printed line. Only what is inside the brackets is under the root: "
        + " ; ".join(found)
        + "]\n"
    )


def _printed_part(page):
    """The page without its empty margins: what is printed comes out larger for the same tokens."""
    import pymupdf

    whole = page.rect
    # Handwritten notes and form fields are not in the list of what is printed.
    if page.rotation or page.first_annot or page.first_widget:
        return whole
    boxes = [box for _, box in page.get_bboxlog()]
    if not boxes:
        return whole
    left, top, right, bottom = zip(*boxes)
    printed = pymupdf.Rect(
        min(left) - _MARGIN, min(top) - _MARGIN, max(right) + _MARGIN, max(bottom) + _MARGIN
    )
    printed &= whole
    # A page of two lines keeps its shape, and one whose content cannot be measured stays whole.
    if printed.is_empty or printed.width < whole.width / 2 or printed.height < whole.height / 3:
        return whole
    return printed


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
