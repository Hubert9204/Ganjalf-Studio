# SPDX-License-Identifier: AGPL-3.0-only
"""Pages written by hand, or saved as drawings: found, read when nobody works, and written in the index."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pymupdf = pytest.importorskip("pymupdf")

from core.rag import captioner, embeddings, ingestion, page_reading, parsers, retrieval, store

SCOPE = "kb_a"
PRINTED = "The threshold voltage falls when the channel is short and the drain voltage is high. "


def _ink(page, lines = range(80, 700, 28)) -> None:
    for y in lines:
        for x in range(60, 520, 14):
            page.draw_bezier((x, y), (x + 4, y - 9), (x + 8, y + 9), (x + 12, y), width = 1)


def _notes(path, footer = "Integrated systems technology   2"):
    """1 printed, 2 by hand with a printed footer, 3 blank, 4 a title over a coloured background, 5 a scan."""
    with pymupdf.open() as doc:
        doc.new_page().insert_textbox((50, 50, 500, 700), PRINTED * 8)
        page = doc.new_page()
        _ink(page)
        page.insert_text((60, 820), footer)
        doc.new_page()
        page = doc.new_page()
        page.draw_rect(page.rect, fill = (0.1, 0.2, 0.5))
        page.insert_text((60, 300), "Chapter four")
        picture = doc[1].get_pixmap(dpi = 60)
        page = doc.new_page()
        page.insert_image(page.rect, pixmap = picture)
        doc.save(str(path))
    return str(path)


def _all_ink(path):
    with pymupdf.open() as doc:
        for _ in range(2):
            _ink(doc.new_page())
        doc.save(str(path))
    return str(path)


@pytest.fixture
def model(monkeypatch):
    """A llama-server that reads every page the same way, and can be told to be slow or to fail."""
    seen: list[dict] = []
    way = {
        "pause": 0.0,
        "status": 200,
        "left": 0,
        "text": "Copper lines and tungsten vias, by hand.",
        # What ends the answer: a reason, or None for a stream that just stops.
        "finish": "stop",
    }

    class Answer(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(way["status"])
            self.end_headers()
            if way["status"] != 200:
                return
            if not seen[-1].get("stream"):
                choice = {"message": {"content": way["text"]}, "finish_reason": way["finish"]}
                self.wfile.write(json.dumps({"choices": [choice]}).encode())
                return
            try:
                for word in way["text"].split(" "):
                    chunk = {"choices": [{"delta": {"content": word + " "}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(way["pause"])
                if way["finish"]:
                    end = {"choices": [{"delta": {}, "finish_reason": way["finish"]}]}
                    self.wfile.write(f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode())
            except OSError:
                way["left"] += 1

    server = ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    loaded = {"on": True}
    address = (f"http://127.0.0.1:{server.server_address[1]}", "local")
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: address if loaded["on"] else None)
    monkeypatch.setattr(captioner, "_vision_auth_headers", lambda: None)
    monkeypatch.setattr(page_reading, "_QUIET_SECONDS", 0.0)
    monkeypatch.setattr(page_reading, "_chat_busy", lambda: False)
    yield type("Model", (), {"seen": seen, "way": way, "loaded": loaded})
    server.shutdown()


@pytest.fixture
def words(monkeypatch):
    names = ["copper", "tungsten", "threshold", "chapter"]

    def encode(texts, **_):
        return [[float(t.lower().count(n)) + 0.01 for n in names] for t in texts]

    monkeypatch.setattr(embeddings, "encode", encode)
    monkeypatch.setattr(embeddings, "encode_with_identity", lambda t, **_: (encode(t), "words"))
    monkeypatch.setattr(embeddings, "embedding_identity", lambda *_: "words")
    monkeypatch.setattr(embeddings, "dim", lambda *_: len(names))
    monkeypatch.setattr(embeddings, "max_tokens", lambda *_: None)
    monkeypatch.setattr(embeddings, "token_counter", lambda *_: lambda text: max(1, len(text) // 4))
    monkeypatch.setattr(embeddings, "warm", lambda *_: None)


def _index(
    path,
    conn,
    name = "notes.pdf",
):
    document_id, job_id = ingestion.start_ingestion(SCOPE, None, None, name, path)[:2]
    for worker in list(ingestion._workers.values()):
        worker.join(60)
    return document_id


def _reader():
    return next(iter(page_reading._jobs.values()), None)


def _wait(seconds = 60):
    job = _reader()
    if job is not None:
        job.thread.join(seconds)
        assert not job.thread.is_alive()


@pytest.fixture(autouse = True)
def _alone(monkeypatch):
    """No reader but this test's own: conftest.py turns them off everywhere else."""
    monkeypatch.setattr(page_reading.config, "READ_PAGES", True)
    page_reading._jobs.clear()
    yield
    for job in list(page_reading._jobs.values()):
        job.stop.set()
        job.thread.join(20)
    page_reading._jobs.clear()


def test_the_pages_that_are_drawings(tmp_path):
    assert page_reading.drawn_pages(_notes(tmp_path / "a.pdf")) == [2, 5]
    assert page_reading.drawn_pages(_all_ink(tmp_path / "b.pdf")) == [1, 2]
    assert page_reading.drawn_pages(str(tmp_path / "none.pdf")) == []


def test_a_diagram_among_sentences_is_not_one(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        _ink(page, range(400, 700, 28))
        page.insert_textbox((50, 50, 500, 380), PRINTED * 5)
        doc.save(str(tmp_path / "a.pdf"))
    assert page_reading.drawn_pages(str(tmp_path / "a.pdf")) == []


def test_sentences_and_what_ocr_makes_of_handwriting():
    assert page_reading.reads_well(PRINTED * 2)
    assert page_reading.reads_well(
        "La tensione di soglia diminuisce quando il canale è corto e la tensione di drain è alta. "
        * 2
    )
    assert not page_reading.reads_well(
        "ae wO ~: Ve Th 4 | tn 9k _~ rr LL oO 5 =) xX Ti 0 ; J v ~~ wv | 7 l_ Py " * 4
    )
    assert not page_reading.reads_well("Lecture 12")


@pytest.mark.parametrize("enough", [3, 500])
def test_what_tesseract_makes_of_handwriting_is_read_again(
    tmp_path, rag_conn, words, model, monkeypatch, enough
):
    """Words that look like words, as found in the index of a real course: no other page has them. What is right
    stays, and in a library too small to tell, everything does."""
    good = "Fabrication without a mask is fast but not for production"
    bad = "~ Fast Paorory frre _ not Fok Prowuerior! cecal bey"
    monkeypatch.setattr(page_reading, "_ENOUGH_PASSAGES", enough)
    model.loaded["on"] = False
    for n in range(3):
        with pymupdf.open() as doc:
            doc.new_page().insert_textbox((50, 50, 500, 700), f"{good}, says page {n}. " * 6)
            doc.save(str(tmp_path / f"{n}.pdf"))
        _index(str(tmp_path / f"{n}.pdf"), rag_conn, f"{n}.pdf")

    def tesseract(pages, *_, **__):
        # OCR goes wrong in another way on every page.
        heard = [
            f"{good}\n{wrong}\n{good} too"
            for wrong in (bad, bad.replace("r", "n").replace("e", "o"))
        ]
        return [parsers.Page(text, p.page_number, len(text)) for p, text in zip(pages, heard)], {
            1,
            2,
        }

    monkeypatch.setattr(ingestion, "_ocr_scanned_pages", tesseract)
    document_id = _index(_all_ink(tmp_path / "x.pdf"), rag_conn)
    model.loaded["on"] = True
    _again()
    texts = [
        r["text"]
        for r in rag_conn.execute("SELECT text FROM chunks WHERE document_id=?", (document_id,))
    ]
    odd = [t for t in texts if "Paorory" in t or "Paonony" in t]
    read = [t for t in texts if "tungsten" in t]
    assert len(odd) == len(read) == 2 and all(good in t for t in read)
    if enough == 500:
        assert odd == read
    else:
        # Neither lost, as a rare term would be, nor beside what is known to be on the page.
        assert all(t.startswith(page_reading._OCR_HEAD) and good not in t for t in odd)


def test_a_long_scan_that_reads_well_is_left_as_it_is():
    numbers = list(range(1, 101))
    kept = page_reading._worth_reading(numbers, lambda n: "~ Ve 9k" if n == 7 else PRINTED * 2)
    assert kept == [7]
    assert page_reading._worth_reading(numbers[:20], lambda n: PRINTED * 2) == numbers[:20]


def test_the_shortest_first(tmp_path, rag_conn, words, model, monkeypatch):
    model.loaded["on"] = False
    short = _index(_all_ink(tmp_path / "a.pdf"), rag_conn, "a.pdf")
    with pymupdf.open() as doc:
        for _ in range(3):
            _ink(doc.new_page(), range(90, 700, 28))
        doc.save(str(tmp_path / "b.pdf"))
    long = _index(str(tmp_path / "b.pdf"), rag_conn, "b.pdf")
    order = []
    monkeypatch.setattr(
        page_reading, "_write", lambda conn, document, pages: order.append(document["id"]) or True
    )
    model.loaded["on"] = True
    page_reading.start()
    _wait()
    assert order == [short, long]


def test_a_lesson_all_by_hand_comes_before_slides_with_fewer_pages_left(
    tmp_path, rag_conn, words, model, monkeypatch
):
    model.loaded["on"] = False
    with pymupdf.open() as doc:
        for _ in range(3):
            doc.new_page().insert_textbox((50, 50, 500, 700), PRINTED * 8)
        _ink(doc.new_page())
        doc.save(str(tmp_path / "slides.pdf"))
    slides = _index(str(tmp_path / "slides.pdf"), rag_conn, "slides.pdf")
    lesson = _index(_all_ink(tmp_path / "lesson.pdf"), rag_conn, "lesson.pdf")
    order = []
    monkeypatch.setattr(
        page_reading, "_write", lambda conn, document, pages: order.append(document["id"]) or True
    )
    model.loaded["on"] = True
    page_reading.start()
    _wait()
    assert order == [lesson, slides]


def test_what_the_model_read_at_once_is_kept(tmp_path, rag_conn, words, model):
    _index(_all_ink(tmp_path / "x.pdf"), rag_conn)
    _wait()
    assert (
        len(model.seen) == 2
        and rag_conn.execute("SELECT count(*) FROM page_readings").fetchone()[0] == 2
    )


def test_read_when_quiet_and_found_by_the_search(tmp_path, rag_conn, words, model, monkeypatch):
    monkeypatch.setattr(ingestion, "_ocr_scanned_pages", lambda pages, *_, **__: (pages, {5}))
    path = _notes(tmp_path / "notes.pdf")
    before = open(path, "rb").read()
    model.loaded["on"] = False
    document_id = _index(path, rag_conn)

    row = store.get_document(rag_conn, document_id)
    assert row["status"] == "completed" and json.loads(row["pages_to_read"]) == [2, 5]
    assert row["error"] == "Pages still to read from their picture, when no chat is working: 2, 5"
    assert not page_reading.start(), "no model that sees"

    model.loaded["on"] = True
    assert page_reading.start()
    _wait()

    row = store.get_document(rag_conn, document_id)
    assert row["pages_to_read"] == "[]" and row["error"] is None
    hits = retrieval.retrieve_hybrid(rag_conn, SCOPE, "copper and tungsten", k = 2)
    rows = store.chunks_by_id(rag_conn, [h.chunk_id for h in hits])
    assert {r["page_number"] for r in rows.values()} == {2, 5}
    assert all("[Read from the picture of the page]" in r["text"] for r in rows.values())
    assert any(
        "Integrated systems technology" in r["text"] for r in rows.values()
    ), "the footer stays"
    assert row["num_chunks"] == rag_conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    assert row["num_chunks"] == rag_conn.execute("SELECT count(*) FROM chunks_fts").fetchone()[0]
    assert row["num_chunks"] == rag_conn.execute("SELECT count(*) FROM chunks_vec").fetchone()[0]
    assert open(path, "rb").read() == before
    assert len(model.seen) == 2
    assert model.seen[0]["messages"][0]["content"][0]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )


def test_a_file_seen_again_is_not_read_again(tmp_path, rag_conn, words, model, monkeypatch):
    monkeypatch.setattr(ingestion, "_ocr_scanned_pages", lambda pages, *_, **__: (pages, {5}))
    path = _notes(tmp_path / "notes.pdf")
    first = _index(path, rag_conn)
    _wait()
    assert len(model.seen) == 2
    store.delete_document(rag_conn, first)

    again = _index(path, rag_conn)
    _wait()

    assert len(model.seen) == 2
    row = store.get_document(rag_conn, again)
    assert row["pages_to_read"] == "[]" and row["error"] is None
    texts = [
        r["text"] for r in rag_conn.execute("SELECT text FROM chunks WHERE document_id=?", (again,))
    ]
    assert sum("tungsten" in text for text in texts) == 2


def test_documents_indexed_before_are_looked_at(tmp_path, rag_conn, words, model, monkeypatch):
    monkeypatch.setattr(ingestion, "_ocr_scanned_pages", lambda pages, *_, **__: (pages, {5}))
    model.loaded["on"] = False
    document_id = _index(_notes(tmp_path / "notes.pdf"), rag_conn)
    rag_conn.execute("UPDATE documents SET pages_to_read=NULL, error=NULL")
    rag_conn.commit()
    model.loaded["on"] = True

    page_reading.start()
    _wait()

    assert store.get_document(rag_conn, document_id)["pages_to_read"] == "[]"
    assert len(model.seen) == 2


def test_notes_all_by_hand_wait_under_their_name(tmp_path, rag_conn, words, model):
    model.loaded["on"] = False
    document_id = _index(_all_ink(tmp_path / "x.pdf"), rag_conn, "Course/Lesson 7.pdf")
    row = store.get_document(rag_conn, document_id)
    assert row["status"] == "completed" and json.loads(row["pages_to_read"]) == [1, 2]
    text = rag_conn.execute("SELECT text FROM chunks").fetchone()["text"]
    assert "Lesson 7" in text and "not read yet" in text

    model.loaded["on"] = True
    page_reading.start()
    _wait()
    texts = [r["text"] for r in rag_conn.execute("SELECT text FROM chunks")]
    assert len(texts) == 2 and all("tungsten" in t and "not read yet" not in t for t in texts)


def test_a_chat_stops_the_page_and_it_is_read_after(tmp_path, rag_conn, words, model, monkeypatch):
    busy = {"on": False}
    monkeypatch.setattr(page_reading, "_chat_busy", lambda: busy["on"])
    model.way["pause"] = 0.4
    model.loaded["on"] = False
    document_id = _index(_all_ink(tmp_path / "x.pdf"), rag_conn)
    model.loaded["on"] = True
    page_reading.start()
    until = time.monotonic() + 20
    while not model.seen and time.monotonic() < until:
        time.sleep(0.05)

    busy["on"] = True
    started = time.monotonic()
    while not model.way["left"] and time.monotonic() < until:
        time.sleep(0.05)
    assert time.monotonic() - started < 3, "the model is left within a moment"
    assert (
        page_reading.readings(rag_conn, store.get_document(rag_conn, document_id)["sha256"]) == {}
    )
    asked = len(model.seen)
    time.sleep(1.5)
    assert len(model.seen) == asked, "nothing is asked while the chat works"

    busy["on"], model.way["pause"] = False, 0.0
    _wait()
    assert store.get_document(rag_conn, document_id)["pages_to_read"] == "[]"


def _state(conn):
    rows = conn.execute("SELECT page, text, complete, tries FROM page_readings ORDER BY page")
    return [(row["page"], row["text"], bool(row["complete"]), row["tries"]) for row in rows]


def _indexed(tmp_path, conn, model):
    """Two pages by hand, indexed with no model and waiting for one."""
    model.loaded["on"] = False
    document_id = _index(_all_ink(tmp_path / "x.pdf"), conn)
    model.loaded["on"] = True
    return document_id


def _again():
    """As after a restart: nothing is remembered but the database."""
    _wait()
    page_reading._jobs.clear()
    page_reading.start()
    _wait()


def test_a_model_that_fails_is_left_alone_and_nothing_is_lost(tmp_path, rag_conn, words, model):
    model.way["status"] = 500
    document_id = _indexed(tmp_path, rag_conn, model)
    _again()
    assert len(model.seen) == 2, "an error is not repeated at once"
    row = store.get_document(rag_conn, document_id)
    assert row["status"] == "completed" and json.loads(row["pages_to_read"]) == [1, 2]

    model.way["status"] = 200
    _again()
    row = store.get_document(rag_conn, document_id)
    assert row["pages_to_read"] == "[]" and row["error"] is None


def test_three_pages_failing_in_a_row_are_the_fault_of_the_model(tmp_path, rag_conn, words, model):
    model.way["status"], model.loaded["on"] = 500, False
    with pymupdf.open() as doc:
        for _ in range(4):
            _ink(doc.new_page())
        doc.save(str(tmp_path / "x.pdf"))
    _index(str(tmp_path / "x.pdf"), rag_conn)
    model.loaded["on"] = True
    for _ in range(5):
        _again()
    assert len(model.seen) == 15, "three a time, and no page gives up its tries"
    assert all(tries == 0 for *_, tries in _state(rag_conn))


@pytest.mark.parametrize("finish", ["length", None])
def test_an_answer_cut_short_is_a_part_and_is_tried_again(tmp_path, rag_conn, words, model, finish):
    """max_tokens reached, or a stream that stops without an end."""
    model.way["finish"] = finish
    document_id = _indexed(tmp_path, rag_conn, model)
    path = store.get_document(rag_conn, document_id)["stored_path"]
    _again()

    assert len(model.seen) == 2 * page_reading._MAX_TRIES
    lengths = [asked["max_tokens"] for asked in model.seen]
    assert lengths == [2048, 2048, 4096, 4096, 8192, 8192], "each try may be longer"
    assert [(page, complete) for page, _, complete, _ in _state(rag_conn)] == [
        (1, False),
        (2, False),
    ]
    row = store.get_document(rag_conn, document_id)
    assert row["error"] == "Pages read only in part: 1, 2"
    texts = [r["text"] for r in rag_conn.execute("SELECT text FROM chunks")]
    assert len(texts) == 2 and all(
        "only in part" in t and "tungsten" in t for t in texts
    ), "the words are used"

    asked = len(model.seen)
    for _ in range(3):
        _again()
    assert len(model.seen) == asked, "and it ends there, restarts included"

    model.way["finish"] = "stop"
    store.delete_document(rag_conn, document_id)
    again = _index(path, rag_conn)
    _again()
    row = store.get_document(rag_conn, again)
    assert (
        row["error"] is None and row["pages_to_read"] == "[]"
    ), "the file given again has its tries again"
    assert all(complete for _, _, complete, _ in _state(rag_conn))


def test_the_time_that_ends_leaves_a_part_that_a_later_try_completes(
    tmp_path, rag_conn, words, model, monkeypatch
):
    monkeypatch.setattr(page_reading, "_PAGE_SECONDS", 1.5)
    model.way["pause"] = (
        0.4  # 7 words: 2.8 seconds, more than the first time and less than the second
    )
    document_id = _indexed(tmp_path, rag_conn, model)
    kept = []
    real = page_reading._keep

    def watched(
        conn,
        sha256,
        page,
        text,
        complete,
        tries = 1,
    ):
        kept.append((page, complete, len(text.split())))
        real(conn, sha256, page, text, complete, tries)

    monkeypatch.setattr(page_reading, "_keep", watched)
    _again()
    assert [(page, complete) for page, complete, _ in kept] == [
        (1, False),
        (2, False),
        (1, True),
        (2, True),
    ]
    assert all(0 < words_ < 7 for _, complete, words_ in kept if not complete)
    row = store.get_document(rag_conn, document_id)
    assert row["error"] is None and row["pages_to_read"] == "[]"
    texts = [r["text"] for r in rag_conn.execute("SELECT text FROM chunks")]
    assert all(t.endswith("by hand.") and "only in part" not in t for t in texts)


def test_no_answer_is_not_a_blank_page(tmp_path, rag_conn, words, model):
    model.way["text"] = ""
    document_id = _indexed(tmp_path, rag_conn, model)
    _again()
    _again()
    assert len(model.seen) == 2 * page_reading._MAX_TRIES
    row = store.get_document(rag_conn, document_id)
    assert row["error"] == "Pages that could not be read: 1, 2"
    assert "not read yet" in rag_conn.execute("SELECT text FROM chunks").fetchone()["text"]


def test_a_shorter_part_never_takes_the_place_of_a_longer_one(rag_conn):
    for text, complete in (
        ("one two three", False),
        ("one", False),
        ("all", True),
        ("one two three four", False),
    ):
        page_reading._keep(rag_conn, "f", 1, text, complete)
        if text == "one":
            assert _state(rag_conn) == [(1, "one two three", False, 2)]
    assert _state(rag_conn) == [(1, "all", True, 4)]


def test_a_page_not_drawn_this_time_is_read_later(tmp_path, rag_conn, words, model, monkeypatch):
    real, asked = page_reading.page_drawing.draw, []

    def draw(
        path,
        number,
        side = 1600,
        seconds = 25,
    ):
        asked.append((number, seconds))
        return {} if len(asked) <= 2 else real(path, number, side, seconds)

    monkeypatch.setattr(page_reading.page_drawing, "draw", draw)
    document_id = _indexed(tmp_path, rag_conn, model)
    _again()
    assert asked == [(1, 25), (2, 25), (1, 50), (2, 50)]
    row = store.get_document(rag_conn, document_id)
    assert row["pages_to_read"] == "[]" and row["error"] is None and len(model.seen) == 2


def test_a_page_never_drawn_is_said_and_not_tried_forever(
    tmp_path, rag_conn, words, model, monkeypatch
):
    asked = []
    monkeypatch.setattr(page_reading.page_drawing, "draw", lambda *a, **k: asked.append(a) or {})
    document_id = _indexed(tmp_path, rag_conn, model)
    for _ in range(3):
        _again()
    assert len(asked) == 2 * page_reading._MAX_TRIES and not model.seen
    row = store.get_document(rag_conn, document_id)
    assert row["error"] == "Pages that could not be read: 1, 2"


def test_stopped_between_two_tries_goes_on_after_a_restart(
    tmp_path, rag_conn, words, model, monkeypatch
):
    model.way["finish"] = "length"
    document_id = _indexed(tmp_path, rag_conn, model)
    monkeypatch.setattr(page_reading, "_MAX_TRIES", 1)  # the server goes off after the first pass
    page_reading.start()
    _wait()
    monkeypatch.setattr(page_reading, "_MAX_TRIES", 3)
    page_reading.remember(rag_conn, document_id, [1, 2])
    assert "still to read" in store.get_document(rag_conn, document_id)["error"]

    model.way["finish"] = "stop"
    _again()
    assert [(complete, tries) for _, _, complete, tries in _state(rag_conn)] == [
        (True, 2),
        (True, 2),
    ]
    assert store.get_document(rag_conn, document_id)["error"] is None


def test_what_the_first_version_kept_is_read_again(tmp_path, rag_conn, words, model):
    """It could not tell a page cut short from a whole one."""
    from storage import rag_db

    document_id = _indexed(tmp_path, rag_conn, model)
    sha256 = store.get_document(rag_conn, document_id)["sha256"]
    rag_conn.executescript(
        "DROP TABLE page_readings; CREATE TABLE page_readings(sha256 TEXT NOT NULL, page INTEGER NOT NULL, "
        "text TEXT NOT NULL, PRIMARY KEY(sha256, page)); UPDATE documents SET pages_to_read='[]', error=NULL"
    )
    rag_conn.execute("INSERT INTO page_readings VALUES(?, 1, 'Copper lines and')", (sha256,))
    rag_conn.commit()
    rag_db._ensure_schema(rag_conn)
    assert store.get_document(rag_conn, document_id)["pages_to_read"] is None
    _again()
    assert [(page, complete) for page, _, complete, _ in _state(rag_conn)] == [(1, True), (2, True)]


def test_a_page_cut_while_the_document_is_indexed_is_read_again(tmp_path, rag_conn, words, model):
    model.way["finish"] = "length"
    model.loaded["on"] = True
    real_start, page_reading.start = page_reading.start, lambda: False
    try:
        document_id = _index(_all_ink(tmp_path / "x.pdf"), rag_conn)
    finally:
        page_reading.start = real_start
    assert [(complete, tries) for _, _, complete, tries in _state(rag_conn)] == [
        (False, 0),
        (False, 0),
    ]
    assert json.loads(store.get_document(rag_conn, document_id)["pages_to_read"]) == [1, 2]
    model.way["finish"] = "stop"
    _again()
    assert store.get_document(rag_conn, document_id)["error"] is None


def test_a_document_deleted_or_changed_meanwhile_is_not_written(tmp_path, rag_conn, words, model):
    from core.rag import config

    document_id = _indexed(tmp_path, rag_conn, model)
    row = store.get_document(rag_conn, document_id)
    before = store.page_chunks(rag_conn, document_id, [1, 2]) | {2: []}
    chunks = ingestion.chunking.chunk_pages(
        [parsers.Page("copper", 1), parsers.Page("copper", 2)], max_tokens = 100, overlap = 0, count = len
    )
    vectors = [[1.0, 0.0, 0.0, 0.0]] * len(chunks)
    now = config.effective_embedding_model()

    def write(
        document = row,
        known = before,
        identity = "words",
    ):
        return store.replace_pages(rag_conn, document, known, chunks, vectors, identity, now)

    assert not write(document = {**row, "sha256": "other"})
    assert not write(identity = "another")
    assert not write(known = {1: [], 2: []}), "somebody wrote those pages first"
    assert write() and not write()
    store.delete_document(rag_conn, document_id)
    assert not write()
    assert rag_conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0


# ---- what a reading must leave alone (independent review of aae20d7) --------------------------------------------------

SCANNED = "Good scanned sentence about yield and redundancy of the memories, line {n}."
FIGURE = "TEXT: gain versus frequency [dB]\nSUMMARY: a low pass curve"


@pytest.fixture
def mixed(tmp_path, rag_conn, words, model, monkeypatch):
    """1 printed with a described figure, 2 a scan Tesseract read well over many lines, 3 by hand with a footer,
    4 printed. Page 3 is the only one left to read."""
    scan = "\n".join(SCANNED.format(n = n) for n in range(40))

    def tesseract(pages, *_, **__):
        return [parsers.Page(scan, 2, len(scan)) if p.page_number == 2 else p for p in pages], {2}

    monkeypatch.setattr(ingestion, "_ocr_scanned_pages", tesseract)
    monkeypatch.setattr(ingestion.captioner, "caption_images", lambda *a, **k: {1: [FIGURE]})
    monkeypatch.setattr(parsers, "pages_with_figures", lambda *a, **k: [1])
    monkeypatch.setattr(parsers, "render_pdf_figure_tiles", lambda *a, **k: [object()])
    monkeypatch.setattr(page_reading, "drawn_pages", lambda path: [3])
    # Passages short enough for a page to have several, which overlap.
    monkeypatch.setattr(embeddings, "chunk_tokens", lambda *_: 120)
    real, page_reading.start = page_reading.start, lambda: False
    try:
        with pymupdf.open() as doc:
            for text in (
                PRINTED * 8,
                "",
                "",
                "The last page is about chapter five and nothing else.",
            ):
                page = doc.new_page()
                page.insert_textbox((50, 50, 500, 700), text)
            _ink(doc[2])
            doc[2].insert_text((60, 820), "Integrated systems technology   2")
            doc.save(str(tmp_path / "m.pdf"))
        ids = ingestion.start_ingestion(
            SCOPE, None, None, "m.pdf", str(tmp_path / "m.pdf"), caption = True
        )
        for worker in list(ingestion._workers.values()):
            worker.join(60)
    finally:
        page_reading.start = real
    return ids[0]


def _rows(conn):
    return {
        row["id"]: (row["page_number"], row["text"], row["embedding"])
        for row in conn.execute(
            "SELECT c.id, c.page_number, c.text, v.embedding FROM chunks c JOIN chunks_vec v ON v.chunk_id=c.id"
        )
    }


def test_reading_one_page_leaves_ocr_and_figures_of_the_others(mixed, rag_conn, model, monkeypatch):
    before = _rows(rag_conn)
    assert sum(page == 2 for page, *_ in before.values()) > 2
    embedded = []
    real = embeddings.encode_with_identity
    monkeypatch.setattr(
        embeddings,
        "encode_with_identity",
        lambda texts, **k: embedded.extend(texts) or real(texts, **k),
    )
    _again()

    after = _rows(rag_conn)
    others = {key: row for key, row in before.items() if row[0] != 3}
    assert {
        key: row for key, row in after.items() if row[0] != 3
    } == others, "same ids, words and vectors"
    assert (
        len(embedded) == 1 and "tungsten" in embedded[0]
    ), "only the page that was read is embedded"
    third = [(key, text) for key, (page, text, _) in after.items() if page == 3]
    assert len(third) == 1 and "Integrated systems technology" in third[0][1]
    assert third[0][0] in before, "a citation of the page still opens it"

    for asked, page in (("yield redundancy memories", 2), ("low pass curve", 1), ("tungsten", 3)):
        hits = retrieval.retrieve_lexical(rag_conn, SCOPE, asked, 3)
        found = store.chunks_by_id(rag_conn, [hit.chunk_id for hit in hits])
        assert found[hits[0].chunk_id]["page_number"] == page
    counted = store.get_document(rag_conn, mixed)["num_chunks"]
    for table in ("chunks", "chunks_fts", "chunks_vec"):
        assert rag_conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == counted
    whole = [row["page_number"] for row in store.all_chunks_for_scope(rag_conn, SCOPE)]
    assert whole == sorted(whole), "a document read from end to end keeps its order"


def test_a_page_read_again_keeps_its_own_figure_and_what_ocr_read(mixed, rag_conn, words):
    """All on the page that is read: print, a description, sentences the model skipped and one it has too."""
    row = store.get_document(rag_conn, mixed)
    text = (
        "Integrated systems technology 2\nThe yield of the redundant memories grows.\nCopper lines and tungsten "
        f"vias\n12.5 13.5 14.5\n~ | 4 _\n\n[Figure on page 3: {FIGURE}]"
    )
    (chunk,) = ingestion.chunking.chunk_pages(
        [parsers.Page(text, 3)], max_tokens = 900, overlap = 0, count = len
    )
    old = store.page_chunks(rag_conn, mixed, [3])
    from core.rag import config

    assert store.replace_pages(
        rag_conn,
        row,
        {3: old[3]},
        [chunk],
        [[1.0, 0, 0, 0]],
        "words",
        config.effective_embedding_model(),
    )

    def page():
        return page_reading._page_text(store.page_chunks(rag_conn, mixed, [3])[3])

    page_reading._keep(rag_conn, row["sha256"], 3, "Copper lines and", False)
    assert page_reading._write(rag_conn, row, [3])
    part = page()
    for kept in (
        "Integrated systems",
        "redundant memories grows",
        "12.5 13.5",
        FIGURE.split("\n")[1],
    ):
        assert part.count(kept) == 1
    assert "only in part" in part

    page_reading._keep(rag_conn, row["sha256"], 3, "Copper lines and tungsten vias, by hand.", True)
    for _ in range(2):  # the second time there is nothing to do
        assert page_reading._write(rag_conn, row, [3])
        whole = page()
        assert whole.count("Read from the picture") == 1 and "only in part" not in whole
        assert whole.lower().count("tungsten") == 1, "said once"
        for kept in (
            "Integrated systems",
            "redundant memories grows",
            "12.5 13.5",
            FIGURE.split("\n")[1],
        ):
            assert whole.count(kept) == 1
        assert "~ |" not in whole


def test_a_page_is_put_together_again_from_its_passages(mixed, rag_conn):
    scan = "\n".join(SCANNED.format(n = n) for n in range(40))
    rows = store.page_chunks(rag_conn, mixed, [2])[2]
    assert len(rows) > 2 and page_reading._page_text(rows).split() == scan.split()
    old = [{**row, "page_char_start": None, "page_char_end": None} for row in rows]
    assert page_reading._page_text(old).split() == scan.split(), "also before the offsets were kept"


def test_a_part_that_reads_well_is_still_a_part_in_a_long_scan(
    tmp_path, rag_conn, words, model, monkeypatch
):
    """Sixty-one pages: OCR that reads well is trusted there, a reading that was begun is not."""
    monkeypatch.setattr(
        ingestion,
        "_ocr_scanned_pages",
        lambda pages, *_, **__: ([parsers.Page(PRINTED * 3, p.page_number) for p in pages], set()),
    )
    model.loaded["on"] = False
    with pymupdf.open() as doc:
        for _ in range(61):
            _ink(doc.new_page(), range(80, 700, 60))
        doc.save(str(tmp_path / "book.pdf"))
    document_id = _index(str(tmp_path / "book.pdf"), rag_conn)
    row = store.get_document(rag_conn, document_id)
    assert row["pages_to_read"] == "[]"

    page_reading._keep(rag_conn, row["sha256"], 8, PRINTED * 4, False, tries = 0)
    assert page_reading._write(rag_conn, row, [8])
    rag_conn.execute("UPDATE documents SET pages_to_read=NULL")  # as the migration does
    rag_conn.commit()
    assert page_reading._look_at(rag_conn, store.get_document(rag_conn, document_id)) == [8]
    model.loaded["on"] = True
    _again()
    assert len(model.seen) == 1
    assert [(page, complete) for page, _, complete, _ in _state(rag_conn)] == [(8, True)]
    row = store.get_document(rag_conn, document_id)
    assert row["pages_to_read"] == "[]" and row["error"] is None

    # The same when the file is given again, and only as many times as the limit says.
    rag_conn.execute("UPDATE page_readings SET complete=0, tries=0")
    rag_conn.commit()
    pages = parsers.parse(row["stored_path"])
    assert page_reading.look(rag_conn, row["sha256"], row["stored_path"], pages)[1] != []
    model.way["finish"] = "length"
    rag_conn.execute("UPDATE documents SET pages_to_read=NULL")
    rag_conn.commit()
    model.seen.clear()
    for _ in range(3):
        _again()
    assert len(model.seen) == page_reading._MAX_TRIES
    assert store.get_document(rag_conn, document_id)["error"] == "Pages read only in part: 8"


def test_notes_of_others_stay_beside_ours(tmp_path, rag_conn, words, model):
    document_id = _indexed(tmp_path, rag_conn, model)
    sha256 = store.get_document(rag_conn, document_id)["sha256"]

    def note(error = None, missing = ()):
        if error is not None:
            rag_conn.execute("UPDATE documents SET error=?", (error or None,))
        page_reading.remember(rag_conn, document_id, missing)
        return store.get_document(rag_conn, document_id)["error"]

    page_reading._keep(rag_conn, sha256, 1, "", False, tries = 3)
    assert note("Pages not read: 8") == "Pages not read: 8. Pages that could not be read: 1"
    assert (
        note() == "Pages not read: 8. Pages that could not be read: 1"
    ), "said once, however often"
    assert note(missing = [2]) == (
        "Pages not read: 8. Pages still to read from their picture, when no chat is working: 2. "
        "Pages that could not be read: 1"
    )
    page_reading._keep(rag_conn, sha256, 1, "a part", False)
    assert note() == "Pages not read: 8. Pages read only in part: 1"
    page_reading._keep(rag_conn, sha256, 1, "all of it", True)
    assert note() == "Pages not read: 8", "read at last: ours goes, the other stays"

    assert note("Something else. Pages not read: 7, 8", [7]).startswith(
        "Something else. Pages not read: 8. Pages still"
    )
    page_reading._keep(rag_conn, sha256, 7, "all of it", True)
    page_reading._keep(rag_conn, sha256, 8, "all of it", True)
    assert note() == "Something else"
    assert note("Pages not read: 7, 8") is None, "pages the model read are read"


def test_the_note_of_the_indexing_and_ours_in_one_run(
    tmp_path, rag_conn, words, model, monkeypatch
):
    """Page 5, a scan Tesseract could not read, and page 2 by hand; then the model reads both."""
    monkeypatch.setattr(ingestion, "_ocr_scanned_pages", lambda pages, *_, **__: (pages, set()))
    model.loaded["on"] = False
    with pymupdf.open(_notes(tmp_path / "a.pdf")) as doc:
        for _ in range(12):
            doc.new_page().insert_textbox((50, 50, 500, 700), PRINTED * 4)
        doc.save(str(tmp_path / "b.pdf"))
    document_id = _index(str(tmp_path / "b.pdf"), rag_conn)
    assert store.get_document(rag_conn, document_id)["error"] == (
        "Pages still to read from their picture, when no chat is working: 2, 5"
    )
    model.loaded["on"] = True
    _again()
    row = store.get_document(rag_conn, document_id)
    assert row["error"] is None and row["pages_to_read"] == "[]"


def test_off_switch(tmp_path, monkeypatch, rag_conn, model):
    monkeypatch.setattr(page_reading.config, "READ_PAGES", False)
    pages = [parsers.Page("", 1, 0)]
    path = _all_ink(tmp_path / "x.pdf")
    assert page_reading.look(rag_conn, "x", path, pages) == (set(), [])
    assert page_reading.with_readings(rag_conn, "x", path, pages) is pages
    assert not page_reading.start()


@pytest.fixture
def datasheet(tmp_path, monkeypatch):
    """1 printed values among a drawing, 2 a scan with a rare term, 3 print and nothing else."""
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((60, 40), "Resistance R = 47 kOhm")
        page.insert_text((60, 60), "Gate voltage -5 V")
        _ink(page)
        _ink(doc.new_page())
        doc.new_page().insert_textbox((50, 50, 500, 700), PRINTED * 8)
        doc.save(str(tmp_path / "sheet.pdf"))
    scan = "Fowler-Nordheim tunnelling through the oxide\nBias current 3 nA"

    def tesseract(pages, *_, **__):
        return [parsers.Page(scan, 2, len(scan)) if p.page_number == 2 else p for p in pages], {2}

    monkeypatch.setattr(ingestion, "_ocr_scanned_pages", tesseract)
    # The threshold voltage is all this index knows: every other word is a rare one.
    monkeypatch.setattr(page_reading, "_ENOUGH_PASSAGES", 1)
    return str(tmp_path / "sheet.pdf")


WRONG = (
    "Resistance R = 4.7 kOhm\nGate voltage 5 V\nBias current 3 uA\nCopper lines and tungsten vias."
)


def test_a_wrong_reading_never_takes_the_place_of_what_is_printed(
    datasheet, rag_conn, words, model
):
    """From the PDF to what the chat is given: both values are found, each says where it comes from, and the user
    is told which page to look at."""
    from core.rag import tool

    before = open(datasheet, "rb").read()
    model.loaded["on"], model.way["text"] = False, WRONG
    document_id = _index(datasheet, rag_conn, "sheet.pdf")
    model.loaded["on"] = True
    _again()
    assert open(datasheet, "rb").read() == before
    row = store.get_document(rag_conn, document_id)
    assert row["pages_to_read"] == "[]"
    assert row["error"] == "Pages where the reading of the picture and the printed text differ: 1"

    def found(asked):
        text, sources = tool.search_knowledge_base_with_sources(
            query = asked, scope_kb_id = SCOPE.removeprefix("kb_"), top_k = 1, mode = "lexical"
        )
        assert len(sources) == 1, text
        return text

    for asked in ("Resistance 47 kOhm", "Resistance 4.7 kOhm", "Gate voltage -5 V"):
        text = found(asked)
        assert "sheet.pdf" in text
        print_, reading = text.split("[Read from the picture of the page", 1)
        assert "Resistance R = 47 kOhm" in print_ and "Gate voltage -5 V" in print_
        assert "4.7" not in print_
        assert "4.7 kOhm [the printed text says: Resistance R = 47 kOhm" in reading
        assert "voltage 5 V [the printed text says: Gate voltage -5 V" in reading
    # A term no other page has, and a value nobody can vouch for.
    text = found("Fowler Nordheim")
    assert page_reading._OCR_HEAD in text and "Bias current 3 nA" in text
    assert "3 uA [OCR read: Bias current 3 nA" in found("tungsten Bias current 3 uA")


def test_pages_written_by_the_version_that_dropped_print_are_put_right(
    datasheet, rag_conn, words, model, monkeypatch
):
    model.loaded["on"], model.way["text"] = False, WRONG
    document_id = _index(datasheet, rag_conn, "sheet.pdf")
    model.loaded["on"] = True
    _again()
    row = store.get_document(rag_conn, document_id)
    good = _rows(rag_conn)
    asked = len(model.seen)

    # As that version left page 1: the reading alone, with no comparison written down.
    old = store.page_chunks(rag_conn, document_id, [1])
    text = f"[Read from the picture of the page]\n{WRONG}"
    (chunk,) = page_reading.passages([parsers.Page(text, 1)], max_tokens = 900, overlap = 0, count = len)
    from core.rag import config

    model_name = config.effective_embedding_model()
    vectors = [[1.0, 0, 0, 0]]
    assert store.replace_pages(rag_conn, row, old, [chunk], vectors, "words", model_name)
    rag_conn.execute("ALTER TABLE page_readings DROP COLUMN differs")
    rag_conn.execute("UPDATE documents SET error=NULL")
    rag_conn.commit()
    from storage import rag_db

    rag_db._ensure_schema(rag_conn)
    assert "47 kOhm\n" not in page_reading._page_text(
        store.page_chunks(rag_conn, document_id, [1])[1]
    )

    _again()
    assert len(model.seen) == asked, "the model is not asked again"
    now = _rows(rag_conn)
    assert {key: value[:2] for key, value in now.items()} == {k: v[:2] for k, v in good.items()}
    error = store.get_document(rag_conn, document_id)["error"]
    assert error == "Pages where the reading of the picture and the printed text differ: 1"
    _again()
    assert _rows(rag_conn) == now


def test_between_two_pages_with_no_chat_there_is_nothing_to_wait_for(
    tmp_path, rag_conn, words, model, monkeypatch
):
    """The quiet is waited for once: after every page it was a third of the time of a course of slides."""
    monkeypatch.setattr(page_reading, "_QUIET_SECONDS", 2.0)
    model.loaded["on"] = False
    _index(_all_ink(tmp_path / "x.pdf"), rag_conn)
    model.loaded["on"] = True
    started = time.monotonic()
    page_reading.start()
    _wait()
    took = time.monotonic() - started
    assert len(model.seen) == 2 and 2.0 <= took < 4.0


def test_a_chat_in_between_makes_the_next_page_wait_again(monkeypatch):
    busy = {"on": False}
    monkeypatch.setattr(page_reading, "_chat_busy", lambda: busy["on"])
    monkeypatch.setattr(page_reading, "_QUIET_SECONDS", 1.5)
    job = page_reading._Job()
    job.quiet_since -= 10
    page_reading._wait_for_quiet(job)
    busy["on"] = True
    assert job.chat_busy(), "seen while the model reads a page"
    busy["on"] = False
    started = time.monotonic()
    page_reading._wait_for_quiet(job)
    assert time.monotonic() - started >= 1.4


def test_a_model_loaded_goes_on_with_the_pages_left(tmp_path, rag_conn, words, model):
    """After a restart they waited for somebody to search."""
    from core.inference.llama_cpp import chat_load_in_flight

    model.loaded["on"] = False
    document_id = _index(_all_ink(tmp_path / "x.pdf"), rag_conn)
    with pytest.raises(RuntimeError), chat_load_in_flight():
        raise RuntimeError("the load failed")
    assert _reader() is None or not _reader().thread.is_alive()
    with chat_load_in_flight():
        model.loaded["on"] = True
    _wait()
    assert store.get_document(rag_conn, document_id)["pages_to_read"] == "[]"


def test_a_model_loaded_by_one_reads_for_everybody_one_at_a_time(monkeypatch):
    """Loaded by the owner after a restart, it left a guest's pages unread until the guest searched."""
    from utils.account_context import OWNER, AccountContext, current_account, run_as

    alice, bob, carla = (AccountContext(f"{n}-id", n) for n in ("alice", "bob", "carla"))
    monkeypatch.setattr(page_reading.captioner, "vision_endpoint", lambda *a, **k: ("http://x", {}))
    monkeypatch.setattr(page_reading, "job_accounts", lambda: [OWNER, alice, bob, carla])
    monkeypatch.setattr(
        page_reading, "_has_pages_to_read", lambda: current_account().username != "carla"
    )
    read, now = [], []

    def run(job):
        now.append(1)
        assert len(now) == 1, "two at a time on one engine"
        time.sleep(0.05)
        read.append(current_account().username)
        now.pop()

    monkeypatch.setattr(page_reading, "_run", run)
    run_as(bob, page_reading.start_everybody)
    run_as(bob, page_reading.start_everybody)  # another load meanwhile starts no second round
    page_reading._round.join(20)
    assert read == ["bob", OWNER.username, "alice"]


def test_who_waits_for_the_turn_sees_the_pages(tmp_path, rag_conn, words, model, monkeypatch):
    """One account waited hours behind another's thousand pages, and "Lavori" said nothing."""
    model.loaded["on"] = False
    _index(_all_ink(tmp_path / "x.pdf"), rag_conn)
    monkeypatch.setattr(page_reading, "_round", None)
    assert page_reading.progress() == {"reading": False, "documents": 0, "pages": 0}
    ended = threading.Event()
    others = threading.Thread(target = ended.wait, daemon = True)
    others.start()
    monkeypatch.setattr(page_reading, "_round", others)
    assert page_reading.progress() == {"reading": False, "documents": 1, "pages": 2}
    ended.set()


def test_an_account_without_documents_gets_no_archive(monkeypatch, tmp_path):
    monkeypatch.setattr(page_reading.storage_roots, "rag_db_path", lambda: tmp_path / "rag.db")
    assert page_reading._has_pages_to_read() is False
    assert not (tmp_path / "rag.db").exists()


def test_the_pages_left_go_down_while_a_long_document_is_read(tmp_path, rag_conn, words, model):
    """The number stood still for half an hour: a document's list is written when all of it is read."""
    model.loaded["on"] = False
    document_id = _index(_all_ink(tmp_path / "x.pdf"), rag_conn)
    sha256 = store.get_document(rag_conn, document_id)["sha256"]
    assert page_reading.left_to_read(rag_conn) == {"documents": 1, "pages": 2}
    page_reading._keep(rag_conn, sha256, 1, "read", True)
    assert page_reading.left_to_read(rag_conn) == {"documents": 1, "pages": 1}
    page_reading._keep(rag_conn, sha256, 2, "a part", False)
    assert page_reading.left_to_read(rag_conn)["pages"] == 1, "a part is still to read"


def test_the_slower_the_engine_looks_the_longer_it_waits_for_quiet(
    tmp_path, rag_conn, words, model, monkeypatch
):
    """Half a minute for a picture on a processor, and a message that comes then waits for all of it: twenty seconds
    after an answer it began, while the answer was being read."""
    monkeypatch.setattr(page_reading, "_looking_seconds", 0.0)
    model.loaded["on"] = False
    _index(_all_ink(tmp_path / "x.pdf"), rag_conn)
    model.loaded["on"] = True
    page_reading.start()
    _wait()
    assert 0 < page_reading._looking_seconds < 5, "measured on the page just read"
    monkeypatch.setattr(page_reading, "_QUIET_SECONDS", 20.0)
    for looking, quiet in ((0.0, 20.0), (2.0, 20.0), (33.0, 198.0), (90.0, 300.0)):
        monkeypatch.setattr(page_reading, "_looking_seconds", looking)
        assert page_reading.quiet_seconds() == quiet


def test_who_begins_to_write_stops_the_page_under_way(
    tmp_path, rag_conn, words, model, monkeypatch
):
    monkeypatch.setattr(page_reading, "_writing_until", 0.0)
    monkeypatch.setattr(page_reading, "_WRITING_SECONDS", 1.5)
    model.way.update(pause = 0.3, text = "copper " * 40)
    model.loaded["on"] = False
    document_id = _index(_all_ink(tmp_path / "x.pdf"), rag_conn)
    model.loaded["on"] = True
    page_reading.start()
    until = time.monotonic() + 10
    while not model.seen and time.monotonic() < until:
        time.sleep(0.05)
    began, seen = time.monotonic(), len(model.seen)
    page_reading.somebody_writes()
    while not model.way["left"] and time.monotonic() < until:
        time.sleep(0.05)
    assert model.way["left"] == 1 and time.monotonic() - began < 1.5
    assert len(model.seen) == seen, "no other page is begun meanwhile"
    model.way.update(pause = 0.0)
    _wait()
    assert time.monotonic() - began >= 1.5
    assert (
        store.get_document(rag_conn, document_id)["pages_to_read"] == "[]"
    ), "and it is read after"
