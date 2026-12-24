# SPDX-License-Identifier: AGPL-3.0-only
"""A page of the user's documents shown as printed, and the search that says when a passage is not to be trusted."""

from __future__ import annotations

import base64
import json

import pytest

from core.inference.mcp_images import SENTINEL
from core.rag import page_view, store, tool

pymupdf = pytest.importorskip("pymupdf")

from .test_rag_ocr_fallback import _ingest  # noqa: E402

BROKEN = "f3dB = [GBW][R]\n1 + [R][2] R1 and I = 1 _[−]_ _[V][th]_ [2]"


@pytest.fixture
def notes(rag_conn, stub_embeddings):
    from utils.paths import ensure_dir, rag_uploads_root

    path = ensure_dir(rag_uploads_root()) / "opamp.pdf"
    with pymupdf.open() as pdf:
        for number in (1, 2, 3):
            page = pdf.new_page()
            page.insert_textbox(
                pymupdf.Rect(60, 60, 540, 300),
                f"Page {number}. The slew rate limits the full power bandwidth of the amplifier. "
                * 4,
            )
        pdf.save(str(path))
    _ingest(rag_conn, "t1", path.name, path)
    return {"thread_id": "t1"}


def test_the_page_comes_with_its_text_and_its_picture(notes):
    said = page_view.view_document_page({"document": "OPAMP.pdf", "page": 2}, notes)
    text, images = said.split(SENTINEL)
    assert text.startswith("opamp.pdf, page 2.") and "Page 2. The slew rate" in text
    (image,) = json.loads(images)
    assert base64.b64decode(image["data"]).startswith(b"\x89PNG")


def test_a_page_or_a_document_that_is_not_there_is_an_error(notes):
    view = page_view.view_document_page
    assert "has 3 pages: there is no page 40" in view({"document": "opamp.pdf", "page": 40}, notes)
    assert "no document named 'other.pdf'" in view({"document": "other.pdf", "page": 1}, notes)
    assert view({"document": "opamp.pdf", "page": "two"}, notes).startswith("Error")
    # Another chat's documents, and no documents at all.
    assert "no document named" in view({"document": "opamp.pdf", "page": 1}, {"thread_id": "t2"})
    assert view({"document": "opamp.pdf", "page": 1}, None).startswith("Error")


def test_two_documents_of_one_name_are_told_apart(rag_conn):
    for number, folder in enumerate(("2025", "2026")):
        store.create_document(
            rag_conn,
            scope = store.kb_scope("k"),
            filename = f"{folder}/lesson1.pdf",
            sha256 = str(number),
            status = "completed",
        )
    said = page_view.view_document_page({"document": "lesson1.pdf", "page": 1}, {"kb_id": "k"})
    assert "2025/lesson1.pdf, 2026/lesson1.pdf" in said


def test_passages_with_ruined_formulas_are_named():
    sources = [
        {
            "citationId": 1,
            "filename": "a.pdf",
            "page": 3,
            "text": "Plain words [1] and a list [2].",
        },
        {"citationId": 2, "filename": "a.pdf", "page": 7, "text": BROKEN},
        {"citationId": 3, "filename": "b.txt", "page": None, "text": BROKEN},
    ]
    note = page_view.formulas_note(sources)
    assert "2 (a.pdf, page 7)" in note and "a.pdf, page 3" not in note and "b.txt" not in note
    assert page_view.formulas_note(sources[:1]) == ""


def test_the_search_says_when_nothing_was_asked_for_is_there(notes):
    found, _ = tool.search_knowledge_base_with_sources(
        query = "what limits the bandwidth", scope_thread_id = "t1"
    )
    assert "None of the words" not in found
    other, sources = tool.search_knowledge_base_with_sources(
        query = "photosynthesis chlorophyll", scope_thread_id = "t1"
    )
    assert "None of the words of this search are in these passages" in other and sources


@pytest.mark.parametrize(
    ("query", "text", "said"),
    [
        ("resistenze di carico", "La resistenza di carico vale 1 k.", False),
        ("spiegami la fotosintesi", "La resistenza di carico vale 1 k.", True),
        ("amplifiers", "An amplifier with gain.", False),
        ("e?", "An amplifier with gain.", False),
    ],
)
def test_the_forms_of_a_word_count_as_the_word(query, text, said):
    assert bool(page_view.nothing_found_note(query, [{"text": text}])) is said
