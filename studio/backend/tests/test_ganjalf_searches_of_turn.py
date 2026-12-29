# SPDX-License-Identifier: AGPL-3.0-only
"""How many times a model may search the documents in one turn."""

from core.inference.searches_of_turn import MOST_SEARCHES, SearchesOfTurn
from core.inference.tool_call_parser import RAG_MAX_SEARCHES_PER_TURN


def _found(*texts: str) -> str:
    return "\n".join(
        f'<chunk id="{i}" source="notes.pdf" page="{i}">\n{text}\n</chunk>'
        for i, text in enumerate(texts, 1)
    )


def test_ten_subjects_are_ten_searches():
    searches = SearchesOfTurn()
    for subject in range(10):
        assert not searches.spent(subject)
        searches.add(_found(*(f"subject {subject}, passage {n}" for n in range(5))), subject)
    assert not searches.spent(10)


def test_the_same_passages_in_other_words_end_the_searches():
    searches = SearchesOfTurn()
    searches.add(_found("a", "b", "c", "d", "e"), 0)
    for step in range(1, RAG_MAX_SEARCHES_PER_TURN + 1):
        assert not searches.spent(step)
        # One passage in five is new: still the same question.
        searches.add(_found("a", "b", "c", "d", f"other {step}"), step)
    assert searches.spent(RAG_MAX_SEARCHES_PER_TURN + 1)


def test_nothing_found_counts_and_a_find_starts_over():
    searches = SearchesOfTurn()
    for step in range(RAG_MAX_SEARCHES_PER_TURN - 1):
        searches.add("No matching chunks were found in the knowledge base.", step)
    searches.add(_found("at last"), RAG_MAX_SEARCHES_PER_TURN)
    searches.add("Error: knowledge base search timed out.", RAG_MAX_SEARCHES_PER_TURN + 1)
    assert not searches.spent(RAG_MAX_SEARCHES_PER_TURN + 2)


def test_questions_asked_together_are_all_answered():
    # A short project: every question finds the same passages, and none was written after seeing them.
    searches = SearchesOfTurn()
    for _ in range(8):
        assert not searches.spent(0)
        searches.add(_found("a", "b", "c", "d", "e"), 0)
    # Asked again one at a time, they end as before.
    for step in range(1, RAG_MAX_SEARCHES_PER_TURN + 1):
        assert not searches.spent(step)
        searches.add(_found("a", "b", "c", "d", "e"), step)
    assert searches.spent(RAG_MAX_SEARCHES_PER_TURN + 1)


def test_the_limit_reached_by_a_question_does_not_refuse_those_beside_it():
    searches = SearchesOfTurn()
    for step in range(RAG_MAX_SEARCHES_PER_TURN):
        searches.add("No matching chunks were found in the knowledge base.", step)
    assert not searches.spent(RAG_MAX_SEARCHES_PER_TURN - 1)
    assert searches.spent(RAG_MAX_SEARCHES_PER_TURN)


def test_there_is_an_end_even_when_every_search_finds_something():
    searches = SearchesOfTurn()
    for n in range(MOST_SEARCHES):
        assert not searches.spent(0)
        searches.add(_found(f"passage {n}"), 0)
    assert searches.spent(0)
