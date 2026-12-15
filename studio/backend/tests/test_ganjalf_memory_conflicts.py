"""Ganjalf (QA O-008): two confirmed entries that may contradict each other are pointed out."""

import pytest

from storage import project_facts_db as facts


def _f(
    fid,
    text,
    kind = "convention",
    state = "confirmed",
):
    return {"id": fid, "kind": kind, "text": text, "state": state}


@pytest.mark.parametrize(
    "one, two, conflict",
    [
        # The QA campaign's own pair (MEM-01-1).
        (
            "I docstring sono in francese",
            'I docstring sono in inglese, una riga che comincia con un verbo alla terza persona (es. "Returns …")',
            True,
        ),
        ("Docstrings are written in French", "Docstrings are written in English", True),
        ("The API listens on port 8000", "The API listens on port 9000", True),
        (
            "Tests use pytest with the xdist plugin",
            "Constants are uppercase at the top of the module",
            False,
        ),
        ("Costanti in MAIUSCOLO in cima al modulo", "I docstring sono in inglese", False),
        (
            "Docstrings are written in English",
            "Docstrings are written in English.",
            False,
        ),  # the same
    ],
)
def test_entries_about_one_subject_that_differ(one, two, conflict):
    assert facts.may_conflict(_f("a", one), _f("b", two)) is conflict


def test_only_confirmed_entries_of_one_kind_are_flagged():
    listed = facts.with_conflicts(
        [
            _f("a", "Docstrings are written in French"),
            _f("b", "Docstrings are written in English"),
            _f("c", "Docstrings are written in German", state = "superseded"),
            _f("d", "Docstrings are written in Spanish", state = "unverified"),
            _f("e", "Docstrings are written in Dutch", kind = "preference"),
        ]
    )
    by_id = {f["id"]: f["conflictsWith"] for f in listed}
    assert by_id == {"a": ["b"], "b": ["a"], "c": [], "d": [], "e": []}
