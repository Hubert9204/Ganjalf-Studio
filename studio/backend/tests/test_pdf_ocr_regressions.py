# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from pathlib import Path
import time

import pymupdf
import pytest

from core.rag import captioner, chunking, config, ingestion, parsers, pdf_ocr, store
from storage import rag_db
from .test_pdf_local_ocr import local_ocr, scanned_pdf  # noqa: F401  (fixture)
from .test_rag_ocr_fallback import _ingest


def test_short_digital_title_with_logo_needs_no_ocr(tmp_path):
    path = tmp_path / "logo.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 35), "Report")
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20))
        pix.clear_with(150)
        page.insert_image(pymupdf.Rect(40, 70, 60, 90), pixmap = pix)
        doc.save(path)
    page = parsers.parse(str(path))[0]
    assert not page.needs_ocr
    assert "Report" in page.text


def test_selectable_overlay_header_does_not_hide_scan(tmp_path):
    path = tmp_path / "overlay.pdf"
    scanned_pdf(path)
    with pymupdf.open(path) as doc:
        doc[0].insert_text((40, 75), "A selectable header inside the image rectangle")
        doc.saveIncr()
    assert parsers.parse(str(path))[0].needs_ocr


def test_blank_page_does_not_displace_scan_from_budget(
    rag_conn, stub_embeddings, tmp_path, monkeypatch, local_ocr
):
    path = tmp_path / "blank-first.pdf"
    scanned_pdf(path)
    with pymupdf.open(path) as doc:
        doc.new_page(pno = 0)
        doc.saveIncr()
    monkeypatch.setattr(config, "OCR_MAX_PAGES", 1)
    result = _ingest(rag_conn, "blank-first", path.name, path)
    assert result["status"] == "completed", result["error"]
    assert local_ocr == [2]


@pytest.mark.parametrize(
    "fullpage, cap, failed_image, expected",
    [
        (False, 1, None, "failed"),
        (False, 4, None, "completed"),
        (False, 4, 2, "failed"),
        (True, 1, None, "completed"),
        (True, 2, 1, "failed"),
    ],
)
def test_only_complete_caption_coverage_resolves_a_scan(
    rag_conn, stub_embeddings, tmp_path, monkeypatch, fullpage, cap, failed_image, expected
):
    path = tmp_path / "captions.pdf"
    scanned_pdf(path)
    monkeypatch.setattr(config, "OCR_SCANNED", False)
    monkeypatch.setattr(config, "CAPTION_IMAGES", True)
    monkeypatch.setattr(config, "FIGURE_FULLPAGE", fullpage)
    monkeypatch.setattr(config, "FIGURE_TILE_ROWS", 2)
    monkeypatch.setattr(config, "FIGURE_TILE_COLS", 2)
    monkeypatch.setattr(config, "CAPTION_MAX_IMAGES", cap)
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://unused", "vision"))
    calls = []

    def caption(*args):
        calls.append(1)
        return None if len(calls) == failed_image else "A transcribed page region"

    monkeypatch.setattr(captioner, "_caption_one", caption)
    result = _ingest(rag_conn, "captions", path.name, path)
    assert result["status"] == expected, result["error"]
    if expected == "failed":
        assert "scanned PDF pages: 1" in result["error"]
        assert result["num_chunks"] == 0


@pytest.mark.parametrize("phase", ["ocr", "chunking"])
def test_empty_result_cannot_fail_job_after_lease_reclaim(
    rag_conn, stub_embeddings, tmp_path, monkeypatch, phase
):
    path = tmp_path / "reclaimed.pdf"
    scanned_pdf(path)
    monkeypatch.setattr(config, "CAPTION_IMAGES", False)
    monkeypatch.setattr(config, "OCR_SCANNED", True)
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: None)

    def reclaim():
        conn = rag_db.get_connection()
        try:
            conn.execute(
                "UPDATE rag_job_leases SET owner_id=? WHERE job_id=?", ("successor", job_id)
            )
            conn.commit()
        finally:
            conn.close()

    def empty_ocr(*args, **kwargs):
        reclaim()
        return {}

    def empty_chunks(*args, **kwargs):
        reclaim()
        return []

    if phase == "ocr":
        monkeypatch.setattr(pdf_ocr, "ocr_pages", empty_ocr)
    else:
        monkeypatch.setattr(pdf_ocr, "ocr_pages", lambda *a, **k: {1: "Readable page text"})
        monkeypatch.setattr(chunking, "chunk_pages", empty_chunks)
    scope = store.thread_scope("reclaim")
    doc_id = store.create_document(
        rag_conn,
        scope = scope,
        thread_id = "reclaim",
        filename = path.name,
        sha256 = phase,
        stored_path = str(path),
    )
    job_id = ingestion._new_job(rag_conn, doc_id, scope)
    events = []
    monkeypatch.setattr(ingestion, "_emit", lambda job, event: events.append(event))
    ingestion._run(job_id, doc_id, scope, str(path), None)
    assert store.get_document(rag_conn, doc_id)["status"] == "pending"
    assert ingestion.get_job_status(job_id)["status"] == "running"
    assert (
        rag_conn.execute(
            "SELECT owner_id FROM rag_job_leases WHERE job_id=?", (job_id,)
        ).fetchone()[0]
        == "successor"
    )
    assert any(event and event["type"] == "progress" for event in events)
    assert not any(event and event["type"] in {"error", "complete"} for event in events)


def _slow_extraction(path, *args):
    Path(path).with_suffix(".started").write_text("worker started")
    time.sleep(60)
    return "late output"
