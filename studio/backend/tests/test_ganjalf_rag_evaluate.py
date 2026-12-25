# SPDX-License-Identifier: AGPL-3.0-only
"""The measure of the search: right page, right document, and nothing counted that was not found."""

from __future__ import annotations

import json

import pytest

from core.rag import embeddings, evaluate, store
from core.rag.chunking import Chunk

PAGES = {
    ("Elettronica/opamp.pdf", 3): "Lo slew rate limita la banda di potenza dell'amplificatore.",
    ("Elettronica/opamp.pdf", 9): "La tensione di offset in ingresso.",
    ("Analisi/serie.pdf", 3): "Il criterio del rapporto per le serie numeriche.",
}


@pytest.fixture
def base(rag_conn, stub_embeddings):
    kb = store.create_kb(rag_conn, name = "Corsi")
    scope = store.kb_scope(kb)
    documents: dict[str, str] = {}
    for number, ((name, page), text) in enumerate(PAGES.items()):
        if name not in documents:
            documents[name] = store.create_document(
                rag_conn, scope = scope, filename = name, sha256 = name, status = "completed"
            )
        chunk = Chunk(text, 9, page, page - 1, number, 0, len(text))
        vectors = embeddings.encode([text], normalize = True)
        store.add_chunks(rag_conn, scope, documents[name], [chunk], vectors)
    rag_conn.commit()
    return rag_conn, scope


def test_only_the_right_page_of_the_right_document_counts(base):
    conn, scope = base
    asked = [
        {"question": "slew rate banda", "document": "opamp.pdf", "pages": [3]},
        {"question": "slew rate banda", "document": "opamp.pdf", "pages": [9]},
        {"question": "slew rate banda", "document": "serie.pdf", "pages": [3]},
        {"question": "slew rate banda", "document": "Elettronica/opamp.pdf", "pages": []},
    ]
    said = evaluate.measure(conn, scope, asked, k = 1, modes = ["lexical"])["modes"]["lexical"]
    assert (said["found"], said["found_percent"], said["mean_reciprocal_rank"]) == (2, 50.0, 0.5)


def test_from_the_command_line(base, tmp_path, capsys):
    path = tmp_path / "q.json"
    path.write_text(
        json.dumps([{"question": "criterio del rapporto", "document": "serie.pdf", "page": 3}]),
        encoding = "utf-8",
    )
    out = tmp_path / "out.json"
    assert evaluate.main([str(path), "--kb", "Corsi", "--json", str(out)]) == 0
    said = json.loads(out.read_text(encoding = "utf-8"))
    assert set(said["modes"]) == {"lexical", "dense", "hybrid"} and said["embedding_model"]
    assert said["modes"]["hybrid"]["found"] == 1 and said["missed"] == []
    assert evaluate.main([str(path), "--kb", "Altro"]) == 2
    assert "Corsi" in capsys.readouterr().err


@pytest.mark.parametrize(
    "given", [[], {}, [{"question": "x"}], [{"question": "x", "document": "d", "page": "3"}]]
)
def test_a_wrong_file_is_refused(tmp_path, given):
    path = tmp_path / "q.json"
    path.write_text(json.dumps(given), encoding = "utf-8")
    assert evaluate.main([str(path), "--kb", "Corsi"]) == 2
