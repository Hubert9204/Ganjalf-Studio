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


def test_names():
    asked = "Quanto costa in energia una transazione Bitcoin? Come si usa INT8 in OpenCL con malloc e CNTL_7?"
    assert store._NAME.findall(asked) == ["Bitcoin", "INT8", "OpenCL", "CNTL_7"]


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


ITALIAN_PAGE = "La pagina {n} del corso dice che cosa sono i segnali e come si usano nella pratica della misura."
ENGLISH_PAGE = (
    "Page {n} of the course says what the tasks are and how they can be used with the kernel."
)
ANSWER = "The mutex is released with osMutexRelease and it returns osErrorISR when it is called from an ISR."
QUESTION = "Che cosa restituisce il rilascio di un mutex quando viene chiamato dentro una routine di interrupt?"


@pytest.fixture
def two_languages(rag_conn):
    pages = [
        *(ITALIAN_PAGE.format(n = n) for n in range(25)),
        *(ENGLISH_PAGE.format(n = n) for n in range(25)),
        ANSWER,
    ]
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
    # As measured by an embedder that prefers the language of the question.
    score = {f"d{n}:0": 0.60 - n / 1000 for n in range(25)}
    score |= {f"d{25 + n}:0": 0.50 - n / 1000 for n in range(25)}
    score["d50:0"] = 0.57
    return sorted(score.items(), key = lambda kv: -kv[1])


def _dense(monkeypatch, scores):
    monkeypatch.setattr(
        retrieval,
        "retrieve_dense",
        lambda conn, scope, query, k, **_: [
            retrieval.Hit(c, s, dense_score = s) for c, s in scores[:k]
        ],
    )


def test_the_page_that_answers_in_the_other_language_comes_first(
    two_languages, rag_conn, monkeypatch
):
    _dense(monkeypatch, two_languages)
    assert [c for c, _ in two_languages].index("d50:0") > 20
    hits = [h.chunk_id for h in retrieval.retrieve_hybrid(rag_conn, SCOPE, QUESTION, k = 5)]
    assert hits[0] == "d50:0"
    # Pages nothing in particular recommends do not take the place of the question's own language.
    assert any(int(h[1:-2]) < 25 for h in hits)


def test_a_library_in_one_language_is_left_as_ranked(two_languages, rag_conn):
    own = [retrieval.Hit(c, s, dense_score = s) for c, s in two_languages if int(c[1:-2]) < 25]
    assert retrieval._without_language_bias(rag_conn, QUESTION, own) == own


def test_what_answers_in_the_language_of_the_question_stays_first(two_languages, rag_conn):
    scores = [("d3:0", 0.72), *((c, s) for c, s in two_languages if c not in ("d3:0", "d50:0"))]
    hits = [retrieval.Hit(c, s, dense_score = s) for c, s in scores]
    assert retrieval._without_language_bias(rag_conn, QUESTION, hits)[0].chunk_id == "d3:0"


def test_a_translation_is_searched_beside_the_question(two_languages, rag_conn, monkeypatch):
    asked = []
    english = "return value of mutex release called from an ISR"

    def dense(conn, scope, query, k, **_):
        asked.append(query)
        # The Italian question misses the page altogether; the English one has it fourth.
        others = [c for c, _ in two_languages if c != "d50:0"]
        ranked = (
            others if query != english else [*others[25:28], "d50:0", *others[28:], *others[:25]]
        )
        return [
            retrieval.Hit(c, 0.6 - n / 1000, dense_score = 0.6 - n / 1000)
            for n, c in enumerate(ranked)
        ][:k]

    monkeypatch.setattr(retrieval, "retrieve_dense", dense)
    hits = retrieval.retrieve_hybrid(rag_conn, SCOPE, QUESTION, k = 5, translation = english)
    assert asked == [QUESTION, english]
    assert hits[0].chunk_id == "d50:0"
    alone = retrieval.retrieve_hybrid(rag_conn, SCOPE, "Che cosa restituisce il rilascio?", k = 5)
    assert "d50:0" not in [h.chunk_id for h in alone]
    asked.clear()
    retrieval.retrieve_hybrid(rag_conn, SCOPE, QUESTION, k = 5, translation = f" {QUESTION.upper()} ")
    assert asked == [QUESTION]


def test_languages():
    assert retrieval.language_of(QUESTION) == "it" and retrieval.language_of(ANSWER) == "en"
    assert retrieval.language_of("V_TH = 0.3 V") is None and retrieval.language_of("") is None


def test_the_model_can_give_the_translation(monkeypatch):
    from core.inference import tools
    from core.rag import tool

    seen = {}
    monkeypatch.setattr("storage.rag_db.RAG_AVAILABLE", True)
    monkeypatch.setattr(
        tool, "search_knowledge_base_with_sources", lambda **given: seen.update(given) or ("x", [])
    )
    tools._search_knowledge_base({"query": "resa", "translation": "yield"}, {"kb_id": "a"})
    assert seen["translation"] == "yield"
    tools._search_knowledge_base({"query": "resa"}, {"kb_id": "a"})
    assert seen["translation"] is None
    # Seen with a real model: "translation optional", and never given. A call without it still works.
    asked = tools.SEARCH_KNOWLEDGE_BASE_TOOL["function"]["parameters"]
    assert asked["required"] == ["query", "translation"] and "translation" in asked["properties"]
