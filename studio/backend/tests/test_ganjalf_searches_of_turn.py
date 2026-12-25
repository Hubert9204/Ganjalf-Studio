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
        assert not searches.spent()
        searches.add(_found(*(f"subject {subject}, passage {n}" for n in range(5))))
    assert not searches.spent()


def test_the_same_passages_in_other_words_end_the_searches():
    searches = SearchesOfTurn()
    searches.add(_found("a", "b", "c", "d", "e"))
    for turn in range(RAG_MAX_SEARCHES_PER_TURN):
        assert not searches.spent()
        # One passage in five is new: still the same question.
        searches.add(_found("a", "b", "c", "d", f"other {turn}"))
    assert searches.spent()


def test_nothing_found_counts_and_a_find_starts_over():
    searches = SearchesOfTurn()
    for _ in range(RAG_MAX_SEARCHES_PER_TURN - 1):
        searches.add("No matching chunks were found in the knowledge base.")
    searches.add(_found("at last"))
    searches.add("Error: knowledge base search timed out.")
    assert not searches.spent()


def test_there_is_an_end_even_when_every_search_finds_something():
    searches = SearchesOfTurn()
    for n in range(MOST_SEARCHES):
        assert not searches.spent()
        searches.add(_found(f"passage {n}"))
    assert searches.spent()
