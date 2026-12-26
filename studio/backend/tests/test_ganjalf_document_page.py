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


def _a4(body = 110, size = 10):
    pdf = pymupdf.open()
    page = pdf.new_page(width = 595, height = 842)
    page.insert_textbox((110, 150, 480, 700), "testo di prova abc " * body, fontsize = size)
    page.insert_text((290, 760), "96")
    return pdf, page


def _what_the_model_gets(result: str, tool_name: str = "view_document_page"):
    import io

    from core.inference import mcp_images
    from PIL import Image

    _, images = mcp_images.split_images(result)
    (part,) = mcp_images.content_parts(mcp_images.mark_as_taken(images, tool_name))
    url = part["image_url"]["url"]
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


def _page_result(path, **kwargs):
    drawn = page_view._picture(str(path), 1, **kwargs)
    return "page\n" + SENTINEL + json.dumps([{"data": drawn, "mimeType": "image/png"}])


def test_the_page_reaches_the_model_as_large_as_it_was_drawn(tmp_path):
    """Sent at 1,024 a side it had 87 dots an inch, and "Int(r/S) - Z" was copied as "+ Z"."""
    pdf, _ = _a4()
    pdf.save(str(tmp_path / "a.pdf"))
    seen = _what_the_model_gets(_page_result(tmp_path / "a.pdf"))
    printed_inches = 633 / 72  # from the first line to the page number, with the margin left around
    assert max(seen.size) / printed_inches >= 160
    assert max(seen.size) <= page_view._MAX_SIDE
    # Any other tool's picture is still made smaller.
    assert max(_what_the_model_gets(_page_result(tmp_path / "a.pdf"), "view_image").size) == 1024


def test_little_room_gives_a_smaller_page(tmp_path, notes, monkeypatch):
    sides = []
    monkeypatch.setattr(
        page_view, "_picture", lambda path, number, side: sides.append(side) or "aGk="
    )
    for room in (None, 100_000, 2_000):
        page_view.view_document_page({"document": "opamp.pdf", "page": 1}, notes, room)
    assert sides == [page_view._MAX_SIDE, page_view._MAX_SIDE, page_view._SMALL_SIDE]


@pytest.mark.parametrize("cropped", [False, True])
def test_only_empty_margins_are_left_out(cropped):
    pdf, page = _a4()
    if cropped:
        page.set_cropbox(pymupdf.Rect(50, 60, 560, 800))
    part = page_view._printed_part(page)
    assert part.width < page.rect.width * 0.8
    whole = page.get_pixmap(dpi = 72)
    ink = [
        (x, y)
        for y in range(whole.height)
        for x in range(whole.width)
        if whole.pixel(x, y)[0] < 128
    ]
    assert ink and all(part.x0 <= x + 1 and x <= part.x1 for x, _ in ink)
    assert all(part.y0 <= y + 1 and y <= part.y1 for _, y in ink)


def test_a_page_with_handwriting_turned_or_nearly_empty_stays_whole():
    pdf, page = _a4()
    page.add_ink_annot([[(20, 20), (60, 40)]])
    assert page_view._printed_part(page) == page.rect
    pdf, page = _a4()
    page.set_rotation(90)
    assert page_view._printed_part(page) == page.rect
    pdf, page = _a4(body = 1)
    page = pdf.new_page()
    assert page_view._printed_part(page) == page.rect
    page.insert_text((100, 100), "one line")
    assert page_view._printed_part(page) == page.rect


def test_the_model_is_told_to_copy_from_the_picture(notes):
    said = page_view.view_document_page({"document": "opamp.pdf", "page": 1}, notes)
    assert "Copy formulas from the picture" in said.split(SENTINEL)[0]
