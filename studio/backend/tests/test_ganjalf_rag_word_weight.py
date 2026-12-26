# SPDX-License-Identifier: AGPL-3.0-only
"""How much a passage found by its words counts next to one found by meaning."""

import pytest

from core.rag import retrieval, store
from core.rag.chunking import Chunk

SCOPE = "kb_a"
# Pages of another course that say what every question says.
CHAT = [
    f"Che cosa succede quando si usano insieme le due parti del corso {n}, e in che modo si possono scegliere?"
    for n in range(12)
]
ENGLISH = [
    f"The queue number {n} moves one item between tasks and copies its content." for n in range(12)
]
TARGET = "Yield rises with redundancy; combined with error correction it stays high for many faulty cells."
REGISTER = "Il registro CNTL_7 azzera il conteggio quando il periodo e' scaduto."


@pytest.fixture
def library(rag_conn):
    pages = [*CHAT, *ENGLISH, TARGET, REGISTER, *(f"Pagina di riempimento {n}." for n in range(40))]
    for n, text in enumerate(pages):
        store.create_document(
            rag_conn, scope = SCOPE, filename = f"{n}.pdf", sha256 = str(n), document_id = f"d{n}"
        )
        chunk = Chunk(
            text = text,
            token_count = 10,
            page_number = 1,
            source_page_index = 0,
            chunk_index = 0,
            page_char_start = 0,
            page_char_end = len(text),
        )
        store.add_chunks(rag_conn, SCOPE, f"d{n}", [chunk], [[1.0, 0.0]])
    return {text: f"d{n}:0" for n, text in enumerate(pages)}


def _by_meaning(monkeypatch, found: list[str]) -> None:
    monkeypatch.setattr(
        retrieval,
        "retrieve_dense",
        lambda *_, **__: [
            retrieval.Hit(c, 1 - n / 100, dense_score = 1 - n / 100) for n, c in enumerate(found)
        ],
    )


def test_common_words_do_not_push_out_what_was_found_by_meaning(library, rag_conn, monkeypatch):
    ranked = [library[ENGLISH[0]], library[ENGLISH[1]], library[TARGET], library[ENGLISH[2]]]
    _by_meaning(monkeypatch, ranked)
    question = (
        "Che cosa succede alla resa quando si usano insieme ridondanza e codici, e in che modo?"
    )

    hits = [h.chunk_id for h in retrieval.retrieve_hybrid(rag_conn, SCOPE, question, k = 4)]

    assert hits == ranked


def test_a_name_is_found_by_its_word_alone(library, rag_conn, monkeypatch):
    _by_meaning(monkeypatch, [library[t] for t in ENGLISH])

    hits = retrieval.retrieve_hybrid(
        rag_conn, SCOPE, "che cosa fa di preciso CNTL_7 e in che modo?", k = 5
    )

    assert library[REGISTER] in [h.chunk_id for h in hits][:2]


def test_the_share_counts_rare_words_and_italian_endings(library, rag_conn):
    texts = {
        "all": "I registri azzerano il conteggio",
        "common": "che cosa in che modo",
        "none": "queue",
    }
    shares = store.words_covered(rag_conn, "in che modo il registro azzera il conteggio?", texts)
    assert shares["none"] == 0
    assert shares["common"] < 0.3 < shares["all"] <= 1


def test_words_no_page_has_lower_the_share(library, rag_conn):
    text = {"p": REGISTER}
    alone = store.words_covered(rag_conn, "registro conteggio", text)["p"]
    lost = store.words_covered(rag_conn, "registro conteggio fotolitografia annealing", text)["p"]
    assert alone == pytest.approx(1) and lost < 0.6


def test_nothing_to_weigh_counts_in_full(rag_conn):
    assert store.words_covered(rag_conn, "", {"a": "x"}) == {"a": 1.0}
    assert store.words_covered(rag_conn, "alpha", {"a": "alpha"}) == {"a": 1.0}
