# SPDX-License-Identifier: AGPL-3.0-only
"""A knowledge base of Italian notes: words found in any form, tables of LaTeX documents whole, scanned books read
to the end."""

from __future__ import annotations

import pytest

from core.rag import captioner, config, parsers, pdf_ocr, store
from storage.word_stems import MARK, is_italian, italian_stem, stems_of

from .test_rag_ocr_fallback import _image_only_pdf, _ingest
from .test_rag_store import _add_doc

NOTES = [
    "La resistenza di carico dei transistori in zona attiva è il parametro che si usa per il guadagno.",
    "Il rumore termico delle resistenze cresce con la temperatura, come per ogni conduttore.",
    "The gain of the operational amplifier is limited by the bandwidth of its first stage.",
]


@pytest.mark.parametrize(
    "forms",
    [
        ("resistenza", "resistenze"),
        ("transistore", "transistori"),
        ("analogico", "analogica", "analogici", "analogiche"),
        ("carico", "carichi"),
        ("energia", "energie"),
        ("capacità", "capacita"),
    ],
)
def test_the_forms_of_an_italian_word_have_one_stem(forms):
    assert len({italian_stem(form) for form in forms}) == 1


def test_only_italian_texts_get_stems():
    assert is_italian(NOTES[0]) and stems_of(NOTES[0]).startswith(MARK)
    assert not stems_of(NOTES[2])
    assert not stems_of(
        "La casa de la mujer que tiene un coche rojo y azul en el garaje de su padre."
    )
    assert not stems_of("int main(void) { return 0; }")


def test_a_word_is_found_in_its_other_forms(rag_conn):
    _add_doc(rag_conn, "kb_a", "d1", "dispensa.pdf", "h1", NOTES)
    found = lambda query: [cid for cid, _ in store.search_lexical(rag_conn, "kb_a", query, 10)]
    assert set(found("resistenze")) == {"d1:0", "d1:1"}
    assert found("resistenze")[0] == "d1:1"  # the very word comes first
    assert found("transistore") == ["d1:0"]
    assert found("amplifier") == ["d1:2"]
    # What the model and the user read has no mark in it.
    text = rag_conn.execute("SELECT text FROM chunks WHERE id='d1:0'").fetchone()[0]
    assert text == NOTES[0]


def test_an_index_made_before_the_stems_gets_them(rag_conn):
    from storage import rag_db

    _add_doc(rag_conn, "kb_a", "d1", "dispensa.pdf", "h1", NOTES)
    for number, text in enumerate(NOTES):
        rag_conn.execute("UPDATE chunks_fts SET text=? WHERE chunk_id=?", (text, f"d1:{number}"))
    rag_conn.execute("PRAGMA user_version = 1")
    rag_conn.commit()
    assert store.search_lexical(rag_conn, "kb_a", "transistore", 10) == []
    rag_db.reset_schema_state_for_tests()
    conn = rag_db.get_connection()
    try:
        assert [c for c, _ in store.search_lexical(conn, "kb_a", "transistore", 10)] == ["d1:0"]
    finally:
        conn.close()


def test_words_with_a_ligature_are_whole_in_tables():
    class Page:
        def get_text(self):
            return "Coefficiente di diffusione\nOffset\nfinale\nfila\nEfficienza affidabile"

    markdown = "Testo Ofset\n|Coefciente di difusione|Ofset|\n|Efcienza afdabile|fila fnale|"
    assert parsers._with_ligatures(markdown, {0: Page()}, 0) == (
        "Testo Ofset\n|Coefficiente di diffusione|Offset|\n|Efficienza affidabile|fila finale|"
    )


def test_a_scanned_book_is_read_to_the_last_page(rag_conn, stub_embeddings, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "OCR_SCANNED", True)
    monkeypatch.setattr(config, "OCR_MAX_PAGES", 3)
    asked = []
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://x", "local"))
    monkeypatch.setattr(captioner, "_ocr_one", lambda *a: asked.append(1) or "letta dal modello")
    monkeypatch.setattr(
        pdf_ocr, "_ocr_page", lambda path, number: "" if number == 7 else f"pagina numero {number}"
    )
    book = tmp_path / "libro.pdf"
    _image_only_pdf(book, pages = 25)
    doc = _ingest(rag_conn, "t1", book.name, book)
    assert doc["status"] == "completed", doc["error"]
    text = "\n".join(r[0] for r in rag_conn.execute("SELECT text FROM chunks"))
    assert "pagina numero 25" in text and "pagina numero 1\n" in text + "\n"
    # The model is asked only for the page Tesseract could not read.
    assert len(asked) == 1 and "letta dal modello" in text


def test_one_ruined_page_does_not_cost_the_book(rag_conn, stub_embeddings, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "OCR_SCANNED", True)
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: None)
    monkeypatch.setattr(
        pdf_ocr, "_ocr_page", lambda path, number: "" if number in (4, 9) else f"pagina {number}"
    )
    book = tmp_path / "libro.pdf"
    _image_only_pdf(book, pages = 25)
    doc = _ingest(rag_conn, "t1", book.name, book)
    assert doc["status"] == "completed" and doc["error"] == "Pages not read: 4, 9"


def test_scans_are_read_in_the_computers_language(monkeypatch, tmp_path):
    (tmp_path / "ita.traineddata").write_bytes(b"")
    for name in ("RAG_OCR_LANGUAGE", "LC_ALL", "LC_MESSAGES"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("TESSDATA_PREFIX", str(tmp_path))
    for language, expected in (("it_IT.UTF-8", "ita+eng"), ("de_DE.UTF-8", "eng"), ("C", "eng")):
        monkeypatch.setenv("LANG", language)
        pdf_ocr.ocr_languages.cache_clear()
        assert pdf_ocr.ocr_languages() == expected
    monkeypatch.setenv("RAG_OCR_LANGUAGE", "fra")
    pdf_ocr.ocr_languages.cache_clear()
    assert pdf_ocr.ocr_languages() == "fra"
    pdf_ocr.ocr_languages.cache_clear()
