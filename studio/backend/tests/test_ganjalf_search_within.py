# SPDX-License-Identifier: AGPL-3.0-only
"""A search kept to one subject of a large archive: by the words of a folder or a document name."""

from __future__ import annotations

import pytest

from core.inference.tools import _search_knowledge_base
from core.rag import store, tool
from core.rag.chunking import Chunk

DOCS = {
    "Elettronica Analogica/opamp.pdf": "Lo slew rate limita la banda di potenza.",
    "Elettronica Analogica/Università/caffè.pdf": "Il transistor in saturazione.",
    "Analisi 2/serie.pdf": "Lo slew rate qui è solo un esempio di limite.",
    "indice.txt": "Lo slew rate compare in più corsi.",
}


@pytest.fixture
def archive(rag_conn, stub_embeddings):
    scope = store.kb_scope("k")
    for number, (name, text) in enumerate(DOCS.items()):
        document = store.create_document(
            rag_conn, scope = scope, filename = name, sha256 = str(number), status = "completed"
        )
        chunk = Chunk(text, 9, 1, 0, 0, 0, len(text))
        from core.rag import embeddings

        vectors = embeddings.encode([text], normalize = True)
        store.add_chunks(rag_conn, scope, document, [chunk], vectors)
    rag_conn.execute("UPDATE documents SET num_chunks = 1")
    rag_conn.commit()
    return rag_conn


def _names(
    within,
    query = "slew rate",
    mode = "hybrid",
):
    _text, sources = tool.search_knowledge_base_with_sources(
        query = query, scope_kb_id = "k", within = within, mode = mode
    )
    return {s["filename"] for s in sources}


@pytest.mark.parametrize("mode", ["hybrid", "lexical", "dense"])
def test_only_the_named_folder_is_searched(archive, mode):
    everywhere = _names(None, mode = mode)
    assert {"Elettronica Analogica/opamp.pdf", "Analisi 2/serie.pdf"} <= everywhere
    inside = _names("elettronica", mode = mode)
    assert "Elettronica Analogica/opamp.pdf" in inside
    assert all(name.startswith("Elettronica") for name in inside)
    assert _names("analisi serie", mode = mode) == {"Analisi 2/serie.pdf"}


def test_case_and_accents_do_not_matter(archive):
    scope = store.kb_scope("k")
    assert len(store.documents_named(archive, scope, "UNIVERSITA caffe")) == 1
    assert store.documents_named(archive, scope, "  ") == []
    # Another base's documents are never named.
    assert store.documents_named(archive, store.kb_scope("other"), "opamp") == []


def test_a_wrong_name_says_what_there_is_instead_of_searching(archive):
    said, sources = tool.search_knowledge_base_with_sources(
        query = "slew rate", scope_kb_id = "k", within = "Chimica"
    )
    assert sources == [] and "nothing was searched" in said
    assert "Elettronica Analogica (2)" in said and "Analisi 2 (1)" in said


def test_the_model_reaches_it(archive):
    said = _search_knowledge_base({"query": "slew rate", "within": "analisi"}, {"kb_id": "k"})
    assert "serie.pdf" in said and "opamp.pdf" not in said


def test_the_folders_are_told_when_the_names_do_not_all_fit(archive, monkeypatch):
    import asyncio

    from routes import inference as chat_prompting

    monkeypatch.setattr(chat_prompting, "_RAG_ROSTER_MAX_NAMES", 2)
    said = asyncio.run(chat_prompting._rag_roster_sentence({"kb_id": "k"}))
    assert '"Elettronica Analogica" (2)' in said and "and 2 more" in said
    monkeypatch.setattr(chat_prompting, "_RAG_ROSTER_MAX_NAMES", 40)
    assert "Their folders" not in asyncio.run(chat_prompting._rag_roster_sentence({"kb_id": "k"}))
