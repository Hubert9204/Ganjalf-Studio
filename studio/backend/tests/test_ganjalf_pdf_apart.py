# SPDX-License-Identifier: AGPL-3.0-only
"""A heavy PDF does not stop the server, and is read as it was before."""

import os
import threading
import time

import pytest

pymupdf = pytest.importorskip("pymupdf")

from core.rag import config, parsers, pdf_apart, pdf_ocr, plain_errors  # noqa: E402


@pytest.fixture
def out(monkeypatch):
    monkeypatch.setenv(pdf_apart.SWITCH, "1")


@pytest.fixture(scope = "module")
def paper(tmp_path_factory):
    path = tmp_path_factory.mktemp("pdf") / "due pagine è.pdf"
    doc = pymupdf.open()
    first = doc.new_page()
    first.insert_text((60, 80), "Rapporto", fontsize = 20)
    first.insert_textbox((60, 110, 500, 300), "La portata è 4,2 m³/h.\nIl codice è KR-5519.")
    second = doc.new_page()
    pixels = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 60, 60), False)
    pixels.set_rect(pixels.irect, (200, 30, 30))
    second.insert_image((60, 60, 460, 460), pixmap = pixels)
    doc.save(path)
    return str(path)


def _both(monkeypatch, call):
    monkeypatch.setenv(pdf_apart.SWITCH, "0")
    here = call()
    monkeypatch.setenv(pdf_apart.SWITCH, "1")
    return here, call()


def test_the_answers_are_the_same(monkeypatch, paper):
    data = open(paper, "rb").read()
    for call in (
        lambda: parsers.parse(paper),
        lambda: parsers.parse(paper, want_images = True),
        lambda: parsers.parse_pdf_bytes(data, max_pages = 1),
        lambda: parsers.pages_with_figures(paper, exclude_pages = {1}),
        lambda: parsers.render_pdf_pages(paper, iter([2, 1, 9]), dpi = 40),
        lambda: parsers.render_pdf_figure_tiles(paper, [2], dpi = 40),
        lambda: pdf_ocr.ocr_image_blocks(paper),
    ):
        here, there = _both(monkeypatch, call)
        assert here == there and type(here) is type(there)
        assert here


def test_the_settings_in_use_are_the_ones_followed(monkeypatch, out, paper):
    monkeypatch.setattr(config, "PDF_MARKDOWN", True)
    assert parsers.parse(paper)[0].text.startswith("#")
    monkeypatch.setattr(config, "PDF_MARKDOWN", False)
    assert parsers.parse(paper)[0].text.startswith("Rapporto")


def test_the_others_go_on_while_a_heavy_page_is_read(out, tmp_path):
    path = tmp_path / "heavy.pdf"
    doc = pymupdf.open()
    writer = pymupdf.TextWriter(doc.new_page().rect)
    for row in range(90):
        writer.append((20, 20 + row * 8), "abcdefghij klmnopq rstuvwx " * 18, fontsize = 2)
    writer.write_text(doc[0])
    doc.save(path)
    longest, stop = 0.0, threading.Event()

    def beat():
        nonlocal longest
        last = time.perf_counter()
        while not stop.wait(0.01):
            now = time.perf_counter()
            longest, last = max(longest, now - last), now

    watcher = threading.Thread(target = beat)
    watcher.start()
    started = time.perf_counter()
    pages = parsers.parse(str(path))
    took = time.perf_counter() - started
    stop.set()
    watcher.join()
    assert pages[0].char_count > 40_000
    # In the server the longest stop was nearly the whole of it.
    assert longest < max(0.5, took / 3)


def test_a_file_that_cannot_be_read_says_why(out, tmp_path):
    broken = tmp_path / "accounts" / "x.pdf"
    broken.parent.mkdir()
    broken.write_bytes(b"\0" * 3000)
    with pytest.raises(ValueError, match = "damaged") as caught:
        parsers.parse(str(broken))
    assert plain_errors.reason(caught.value) == plain_errors.DAMAGED
    # These never raise.
    assert parsers.pages_with_figures(str(broken)) == []
    assert parsers.render_pdf_pages(str(broken), [1]) == {}
    locked = tmp_path / "locked.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(locked, encryption = pymupdf.PDF_ENCRYPT_AES_256, user_pw = "a", owner_pw = "b")
    with pytest.raises(ValueError, match = "encrypted PDF requires a password"):
        parsers.parse(str(locked))


def test_it_ends_with_its_time(monkeypatch, out, paper):
    slept = pdf_apart.subprocess.Popen

    def slow(command, **options):
        return slept([command[0], "-c", "import time; time.sleep(60)"], **options)

    monkeypatch.setattr(pdf_apart.subprocess, "Popen", slow)
    started = time.monotonic()
    with pytest.raises(pdf_apart.TookTooLong):
        pdf_apart._ask("core.rag.parsers:_pdf", (paper, False), {}, 0.5)
    assert time.monotonic() - started < 20


def test_a_reader_that_dies_is_an_error_and_not_an_empty_document(monkeypatch, out, paper):
    real = pdf_apart.subprocess.Popen
    monkeypatch.setattr(
        pdf_apart.subprocess,
        "Popen",
        lambda command, **o: real([command[0], "-c", "import os; os._exit(9)"], **o),
    )
    with pytest.raises(ValueError, match = "ended"):
        parsers.parse(paper)


def test_where_no_process_can_start_the_server_reads_it(monkeypatch, out, paper):
    def refused(*_args, **_options):
        raise OSError("no more processes")

    monkeypatch.setattr(pdf_apart.subprocess, "Popen", refused)
    assert "KR-5519" in parsers.parse(paper)[0].text


def test_the_secrets_of_the_server_stay_with_it(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setenv("SOME_PASSWORD", "secret")
    given = pdf_apart._env()
    assert "secret" not in "".join(given.values())
    assert given["PATH"] == os.environ["PATH"] and given["RAG_OCR_LANGUAGE"]
