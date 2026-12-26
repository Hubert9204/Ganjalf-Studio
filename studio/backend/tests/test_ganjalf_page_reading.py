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


def test_what_tesseract_makes_of_handwriting_is_read_again(
    tmp_path, rag_conn, words, model, monkeypatch
):
    """Words that look like words: as found in the index of a real course."""
    heard = (
        "MASK LESS FABRICATION ~ Fast Paorory frre _ not Fok Prowuerior! EBL cecal SD bey mf WAFER EBL "
        * 2
    )

    def tesseract(pages, *_, **__):
        return [parsers.Page(heard, p.page_number, len(heard)) for p in pages], {1, 2}

    monkeypatch.setattr(ingestion, "_ocr_scanned_pages", tesseract)
    _index(_all_ink(tmp_path / "x.pdf"), rag_conn)
    _wait()
    texts = [r["text"] for r in rag_conn.execute("SELECT text FROM chunks")]
    assert len(texts) == 2 and all("tungsten" in t and "Paorory" not in t for t in texts)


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
        page_reading, "_rewrite", lambda conn, document: order.append(document["id"]) or True
    )
    model.loaded["on"] = True
    page_reading.start()
    _wait()
    assert order == [short, long]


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
    model.loaded["on"] = False
    document_id = _index(_all_ink(tmp_path / "x.pdf"), rag_conn)
    row = store.get_document(rag_conn, document_id)
    pages = parsers.parse(row["stored_path"])
    chunks = ingestion.chunking.chunk_pages(
        [page_reading._with_reading(p, "copper", True) for p in pages],
        max_tokens = 100,
        overlap = 0,
        count = len,
    )
    vectors = [[1.0, 0.0, 0.0, 0.0]] * len(chunks)
    from core.rag import config

    now = config.effective_embedding_model()
    changed = {**row, "sha256": "other"}
    assert not store.replace_document_text(rag_conn, changed, chunks, vectors, "words", now)
    assert not store.replace_document_text(rag_conn, row, chunks, vectors, "another", now)
    store.delete_document(rag_conn, document_id)
    assert not store.replace_document_text(rag_conn, row, chunks, vectors, "words", now)
    assert rag_conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0


def test_off_switch(tmp_path, monkeypatch, rag_conn, model):
    monkeypatch.setattr(page_reading.config, "READ_PAGES", False)
    pages = [parsers.Page("", 1, 0)]
    assert page_reading.add_readings(rag_conn, "x", _all_ink(tmp_path / "x.pdf"), pages) == (
        pages,
        [],
    )
    assert not page_reading.start()
