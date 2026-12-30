# SPDX-License-Identifier: AGPL-3.0-only
"""The model guessed a name, denied it and guessed another, for thirty lines of what the user reads. The answer is ended
there, the sentence taken back, and the model told what it was doing. The examples are invented."""

import re
import sys
from pathlib import Path

import pytest

from core.inference import second_thoughts

sys.path.insert(0, str(Path(__file__).resolve().parent))

GOOD = "Capitolo 1 — La partenza. Il mugnaio lascia il paese.\n\n"
GUESSES = [
    "Capitolo 2 — La locanda. Qui il mugnaio incontra Ansaldo? No — incontra Berta? In realtà",
    "Capitolo 2 — Il ponte: arriva il fabbro? No, è il sarto. Fermo:",
    # Seen later the same day: the thing begun, dropped after three dots and denied.
    "Capitolo 2 — Il ponte. Arriva il fantasma di Ansaldo... no, di Berta... In realtà",
    "Capitolo 2 — Il ponte: qui il sarto... no, il fabbro... meglio:",
    "Capitolo 2 — Il ponte. La fuga di Ansaldo? No: la sua, e quella del sarto? Meglio:",
    "Capitolo 2 — Il ponte. Arriva il sarto (Ansaldo... no, Berta... no)",
    "Capitolo 2 — Il ponte. Sto scrivendo in modo confuso. Lasciami riscrivere",
    "Capitolo 2 — Il ponte. Correggo: è la locanda. Devo fermarmi",
    "The second chapter: he meets Ansaldo? No, he meets Berta? Actually",
    "Kapitel 2 — Die Brücke: Er trifft Ansaldo? Nein — er trifft Berta? Eigentlich",
    "Chapitre 2 — Le pont : il rencontre Ansaldo ? Non — il rencontre Berta ? En réalité",
]


@pytest.mark.parametrize("line", GUESSES)
def test_guessing_aloud_is_seen_and_the_answer_goes_back_before_it(line):
    start, certain = second_thoughts.find(GOOD + line)
    assert certain and (GOOD + line)[:start].startswith(GOOD)
    assert not re.search("Ansaldo|sarto", (GOOD + line)[:start])


def test_once_in_every_paragraph_is_the_same():
    once = "Capitolo {} — Il ponte? No — è la locanda, dove dorme.\n\n"
    text = GOOD + once.format(2) + once.format(3)
    assert second_thoughts.find(text + "Capitolo 4 — Il mulino. Torna a casa.") == (-1, False)
    start, certain = second_thoughts.find(text + "Capitolo 4 — Il bosco? No — è")
    assert certain and (text + "x")[:start] == text


@pytest.mark.parametrize(
    "fine",
    [
        "**Serve la patente?** No. In realtà basta un documento.",
        "Serve la patente? No.\nServe il bollo? No.\nServe il casco? No, ma conviene.\nServe altro? No.",
        "«Hai fame?» No. «Hai sete?» No. In realtà voleva solo parlare. «Fermo: chi sei?»",
        "MARIO: Vieni? No, aspetta... In realtà non lo so. Correggo: vengo.",
        "— È Berta? No — è Ansaldo? In realtà è tardi. Fermo: ascolta.",
        "Pensò a Berta... No, non sarebbe venuta. Chiuse la porta e aspettò l'alba.",
        "Meglio: il pane di ieri. Il sale? No, quello c'è già.",
        "Uno, due, tre... e così via. No: i numeri pari si saltano.",
        "Il mugnaio era ricco? In realtà aveva solo debiti.",
        "In realtà il mulino è del paese. In realtà lo sanno tutti.",
        'Il programma chiede "è la porta 80? No" e poi "è la 443? No".',
        "```text\nè la porta 80? No — è la 443? No — in realtà\n",
        "Vuoi che lo faccia? No, grazie: non serve.",
        "",
    ],
)
def test_questions_dialogues_and_plain_words_are_left_alone(fine):
    assert not any(second_thoughts.find(fine[: n + 1])[1] for n in range(len(fine)))


def _run(monkeypatch, answers, payloads, **more):
    from test_ganjalf_thought_loops import _slipping_backend
    from test_length_truncated_reasoning_continuation import _run as run

    words = [re.findall(r"\S+\s*", answer) for answer in answers]
    return run(_slipping_backend(monkeypatch, words, payloads), **more)


def test_the_model_is_told_and_goes_on(monkeypatch):
    from test_ganjalf_thought_loops import _shown

    rest = "Capitolo 2 — La locanda: non ricordo chi incontra.\n"
    payloads: list[dict] = []
    events = _run(monkeypatch, [GOOD + GUESSES[0], rest], payloads, thread_id = "t")
    assert len(payloads) == 2
    *_, kept, told = payloads[1]["messages"]
    assert kept["role"] == "assistant" and kept["content"] == GOOD + "Capitolo 2 — La locanda."
    assert told["role"] == "user" and "guessing" in told["content"]
    page = _shown(events)
    assert page.startswith(GOOD.strip()) and page.endswith(rest) and "Berta" not in page


def test_it_ends_and_a_program_that_asks_gets_the_answer_as_it_is(monkeypatch):
    payloads: list[dict] = []
    _run(monkeypatch, [GOOD + GUESSES[0]] * 9, payloads, thread_id = "t")
    assert len(payloads) == second_thoughts.MAX_INTERRUPTIONS + 1
    payloads.clear()
    _run(monkeypatch, [GOOD + GUESSES[0]], payloads)
    assert len(payloads) == 1


def test_a_line_kept_back_and_then_clear_is_shown_whole(monkeypatch):
    from test_ganjalf_thought_loops import _shown
    text = GOOD + "Il fabbro. È Berta? No: è lui."
    assert _shown(_run(monkeypatch, [text], [], thread_id = "t")) == text


def test_the_note_sends_to_the_web_only_where_there_is_one():
    assert "web_search" in second_thoughts.note(True) and "web_search" not in second_thoughts.note(
        False
    )
