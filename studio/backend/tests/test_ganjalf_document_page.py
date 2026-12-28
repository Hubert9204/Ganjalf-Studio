# SPDX-License-Identifier: AGPL-3.0-only
"""A page of the user's documents shown as printed, and the search that says when a passage is not to be trusted."""

from __future__ import annotations

import base64
import json

import pytest

from core.inference.mcp_images import SENTINEL
from core.rag import page_drawing, page_view, store, tool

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


def test_a_document_asked_for_by_its_name_is_found(rag_conn, stub_embeddings):
    """Asked for page 4 of a lesson by the name of its file, the search found passages of other lessons, and the
    answer was that the file did not exist."""
    from utils.paths import ensure_dir, rag_uploads_root

    folder = ensure_dir(rag_uploads_root())
    for name in ("Unit07_300215.pdf", "Unit06_300208.pdf"):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text(
                (60, 60), "Photolithography and the mask set of the process."
            )
            pdf.save(str(folder / name))
        _ingest(rag_conn, "t1", name, folder / name)

    def search(query):
        return tool.search_knowledge_base_with_sources(query = query, scope_thread_id = "t1")[0]

    for query in ("Unit07_300215.pdf page 4", "pagina 4 di unit07_300215", "Unit07_300215"):
        said = search(query)
        assert "document with the name asked for: Unit07_300215.pdf. " in said, query
        assert page_view.VIEW_DOCUMENT_PAGE in said
    # A year, a quantity or a common word is not the name of a file, and neither is one that is not there.
    for query in (
        "the mask set in 3002",
        "photolithography",
        "1.5 kΩ at 10 kHz",
        "Unit99_300101.pdf",
    ):
        assert "name asked for" not in search(query), query
    opened = page_view.view_document_page(
        {"document": "Unit07_300215", "page": 1}, {"thread_id": "t1"}
    )
    assert opened.startswith("Unit07_300215.pdf, page 1")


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
    drawn = page_drawing.draw(str(path), 1, **kwargs)["picture"]
    return "page\n" + SENTINEL + json.dumps([{"data": drawn, "mimeType": "image/png"}])


def test_the_page_reaches_the_model_as_large_as_it_was_drawn(tmp_path):
    """Sent at 1,024 a side it had 87 dots an inch, and "Int(r/S) - Z" was copied as "+ Z"."""
    pdf, _ = _a4()
    pdf.save(str(tmp_path / "a.pdf"))
    seen = _what_the_model_gets(_page_result(tmp_path / "a.pdf"))
    printed_inches = 633 / 72  # from the first line to the page number, with the margin left around
    assert max(seen.size) / printed_inches >= 160
    assert max(seen.size) <= page_drawing.MAX_SIDE
    # Any other tool's picture is still made smaller.
    assert max(_what_the_model_gets(_page_result(tmp_path / "a.pdf"), "view_image").size) == 1024


def test_little_room_gives_a_smaller_page(tmp_path, notes, monkeypatch):
    sides = []
    monkeypatch.setattr(
        page_drawing, "draw", lambda path, number, side: sides.append(side) or {"picture": "aGk="}
    )
    for room in (None, 100_000, 2_000):
        page_view.view_document_page({"document": "opamp.pdf", "page": 1}, notes, room)
    assert sides == [page_drawing.MAX_SIDE, page_drawing.MAX_SIDE, page_view._SMALL_SIDE]


@pytest.mark.parametrize("cropped", [False, True])
def test_only_empty_margins_are_left_out(cropped):
    pdf, page = _a4()
    if cropped:
        page.set_cropbox(pymupdf.Rect(50, 60, 560, 800))
    part = page_drawing.printed_part(page)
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
    assert page_drawing.printed_part(page) == page.rect
    pdf, page = _a4()
    page.set_rotation(90)
    assert page_drawing.printed_part(page) == page.rect
    pdf, page = _a4(body = 1)
    page = pdf.new_page()
    assert page_drawing.printed_part(page) == page.rect
    page.insert_text((100, 100), "one line")
    assert page_drawing.printed_part(page) == page.rect


def test_the_model_is_told_to_copy_from_the_picture(notes):
    said = page_view.view_document_page({"document": "opamp.pdf", "page": 1}, notes)
    assert "Copy formulas from the picture" in said.split(SENTINEL)[0]


def _root(
    page,
    x,
    y,
    under,
    after = "",
    *,
    size = 11,
    index = "",
    nested = False,
):
    """A root as a typesetter prints it: the sign, a line from its right end over what it covers, the rest."""
    if index:
        page.insert_text(
            (x + 0.2 * size, y - 0.5 * size), index, fontname = "tiit", fontsize = size * 0.6
        )
    page.insert_text((x, y), "\u221a", fontname = "china-s", fontsize = size)
    start = x + size  # that font gives every sign a square
    end = start + pymupdf.get_text_length(under, "tiit", size)
    page.draw_line((start, y - 0.85 * size), (end, y - 0.85 * size), width = 0.4)
    if nested:
        page.draw_line((start + 1, y - 0.3 * size), (end - 1, y - 0.3 * size), width = 0.4)
    page.insert_text((start, y), under, fontname = "tiit", fontsize = size)
    page.insert_text((end + 0.2, y), after, fontname = "tiit", fontsize = size)


@pytest.mark.parametrize(
    ("under", "after", "extra", "said"),
    [
        ("mn", "RC", {}, (["√(mn)RC"], [])),
        ("mnRC", "", {}, (["√(mnRC)"], [])),
        ("ab", "c", {"index": "3"}, (["[root of index 3](ab)c"], [])),
        ("ab", "c", {"nested": True}, ([], [""])),
    ],
)
def test_a_root_reaches_as_far_as_its_line(under, after, extra, said):
    """The text of both first pages is the same: "√ mnRC"."""
    from core.rag.page_roots import roots_of

    page = pymupdf.open().new_page()
    _root(page, 100, 200, under, after, **extra)
    assert roots_of(page) == said


def test_a_sign_without_a_line_is_not_measured():
    from core.rag.page_roots import roots_of

    page = pymupdf.open().new_page()
    page.insert_text((100, 200), "\u221a", fontname = "china-s", fontsize = 11)
    page.insert_text((110, 200), "mn", fontname = "tiit", fontsize = 11)
    page.draw_line((60, 150), (400, 150), width = 0.4)
    assert roots_of(page) == ([], [""])
    assert roots_of(pymupdf.open().new_page()) == ([], [])


def _mixed_page(page):
    """One root that can be measured, and one over a fraction, which cannot."""
    page.insert_text((60, 100), "The frequency of the filter is one over two pi times this:")
    _root(page, 100, 200, "mn", "RC")
    page.insert_text((60, 260), "v =", fontname = "tiit", fontsize = 11)
    _root(page, 78, 260, "2Em", "t", nested = True)


def _ingest_page(rag_conn, name, draw):
    from utils.paths import ensure_dir, rag_uploads_root

    path = ensure_dir(rag_uploads_root()) / name
    with pymupdf.open() as pdf:
        draw(pdf.new_page())
        pdf.save(str(path))
    _ingest(rag_conn, "t1", path.name, path)
    return {"document": name, "page": 1}, {"thread_id": "t1"}


def test_measured_roots_are_told_from_those_to_be_read_in_the_picture(rag_conn, stub_embeddings):
    """Every "√" of the text used to say that its length was written below, also those that were not there."""
    ask, scope = _ingest_page(rag_conn, "filter.pdf", _mixed_page)
    said = page_view.view_document_page(ask, scope).split(SENTINEL)[0]
    assert said.count("√(see the roots below)") == 2
    measured, others = said.split("NOT MEASURED: ")
    assert '"√(mn)RC"' in measured.split("MEASURED on their printed line")[1]
    assert "2Em" not in measured.split("MEASURED on their printed line")[1]
    assert others.startswith('1 more (after "v ="). How far these reach is only in the picture')


def test_with_nothing_measured_no_length_is_promised(rag_conn, stub_embeddings):
    ask, scope = _ingest_page(
        rag_conn, "speed.pdf", lambda page: _root(page, 100, 200, "2Em", "t", nested = True)
    )
    said = page_view.view_document_page(ask, scope).split(SENTINEL)[0]
    assert "[Roots of this page. NOT MEASURED: 1 more" in said and "MEASURED on" not in said


def test_measured_roots_do_not_vouch_for_one_that_was_not_seen():
    """A root of the text that the page's own characters do not have, as after an OCR."""
    note = page_view._roots_note((["√(mn)RC"], []))
    assert "NOT MEASURED: any other." in note
    assert page_view._roots_note(([], [])) == ""


def test_roots_that_did_not_come_in_time_are_not_measured(rag_conn, stub_embeddings, monkeypatch):
    ask, scope = _ingest_page(rag_conn, "filter.pdf", _mixed_page)
    monkeypatch.setattr(page_drawing, "draw", lambda *a: {"picture": "aGk="})
    said = page_view.view_document_page(ask, scope)
    assert "[Roots of this page. NOT MEASURED: 2 more. " in said and SENTINEL in said


def _full_of_lines(path, count, length):
    """A page with many strokes: a map has short ones, and only a page made on purpose has them page-long."""
    import random

    pick = random.Random(1).random
    strokes = []
    for _ in range(count):
        x, y = pick() * 595, pick() * 842
        strokes.append(
            f"{x:.1f} {y:.1f} m {x + (pick() - 0.5) * length:.1f} {y + (pick() - 0.5) * length:.1f} l S"
        )
    with pymupdf.open() as pdf:
        page = pdf.new_page(width = 595, height = 842)
        stream = pdf.get_new_xref()
        pdf.update_object(stream, "<<>>")
        pdf.update_stream(stream, "\n".join(strokes).encode())
        page.set_contents(stream)
        pdf.save(str(path))


def test_a_dense_but_honest_page_is_still_drawn(tmp_path):
    _full_of_lines(tmp_path / "map.pdf", 100_000, 6)
    drawn = page_drawing.draw(str(tmp_path / "map.pdf"), 1)
    assert drawn["picture"] and drawn["roots"] == [[], []]


def test_a_page_too_heavy_to_draw_stops_and_the_others_do_not_wait(tmp_path):
    import threading
    import time

    _full_of_lines(tmp_path / "heavy.pdf", 200_000, 1600)
    drawn = []
    worker = threading.Thread(
        target = lambda: drawn.append(page_drawing.draw(str(tmp_path / "heavy.pdf"), 1, seconds = 2))
    )
    started = last = time.monotonic()
    longest = 0.0
    worker.start()
    while worker.is_alive():
        time.sleep(0.01)
        now = time.monotonic()
        longest, last = max(longest, now - last), now
    assert drawn == [{}] and last - started < 15
    assert longest < 5, "the server's other threads waited for the page"


def test_a_page_that_cannot_be_drawn_says_so_and_gives_its_text(notes, monkeypatch):
    monkeypatch.setattr(page_drawing, "draw", lambda *a: {})
    said = page_view.view_document_page({"document": "opamp.pdf", "page": 2}, notes)
    assert "there is no picture of it" in said and "Page 2. The slew rate" in said
    assert "Do not give a formula of this page as certain" in said and SENTINEL not in said


def test_a_damaged_file_or_a_missing_python_gives_no_picture(tmp_path, monkeypatch):
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
    assert page_drawing.draw(str(tmp_path / "bad.pdf"), 1) == {}
    monkeypatch.setattr(page_drawing.sys, "executable", str(tmp_path / "none"))
    assert page_drawing.draw(str(tmp_path / "bad.pdf"), 1) == {}


def test_the_memory_limit_on_windows_is_set_from_outside(monkeypatch):
    """With stand-ins for the calls of Windows: nothing here says that Windows itself was tried."""
    from core.inference import tools
    from core.rag import page_drawing

    asked = []

    class Job:
        def __init__(self, works = True):
            self.works = works

        def set_memory_limit(self, limit):
            asked.append(limit)
            return self.works

    child = object()
    assert page_drawing._limit_memory_on_windows(child) is None and not asked
    monkeypatch.setattr(page_drawing, "sys", type("Sys", (), {"platform": "win32"}))
    for job in (Job(), Job(works = False), None):
        monkeypatch.setattr(
            tools, "_windows_job_capture", lambda proc, job = job: proc is child and job
        )
        assert page_drawing._limit_memory_on_windows(child) is job
    assert asked == [2 * 1024**3] * 2
    monkeypatch.setattr(tools, "_windows_job_capture", lambda proc: 1 / 0)
    assert page_drawing._limit_memory_on_windows(child) is None
