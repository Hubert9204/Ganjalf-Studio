"""Ganjalf: a thought that repeats itself is recognised (from a real Qwen3.6 35B-A3B session)."""

import json
import sys
from pathlib import Path

from core.inference import thought_loops

# The length-continuation tests' fake llama-server, reused for the cut thought.
sys.path.insert(0, str(Path(__file__).resolve().parent))

LOOP = (
    "Actually, I think the issue might be that the terrain mesh is being created but the terrain "
    "mesh is not being added to the scene because createTerrainMesh() is failing silently.\n\n"
    "This should work. But maybe the issue is that the terrain mesh is too large and the camera "
    "can't see it.\n\n"
    "OK, I'm going in circles. Let me just check if the 3D rendering is working by adding a "
    "simple colored cube to the scene and seeing if it's visible.\n\n"
)
HONEST = (
    "The error says drawMinimap reads getContext of null. The minimap canvas is created in "
    "initUI, which runs after the constructor asks for it. Moving initUI before the first frame "
    "fixes the order. Then the loop no longer throws, so the 3D scene keeps rendering. "
    "I will read Game.ts around the constructor to confirm where initUI is called from. "
    "If it is called later, I move it up and run check_page again to see the errors gone. "
    "The terrain size is fine at 512 units; the camera far plane is 1000, so it is visible. "
    "Lights are added before the first render, so the scene is lit."
)


def test_the_real_loop_is_caught():
    assert thought_loops.is_looping("Let me look at the scene setup.\n" + LOOP * 5)


def test_a_thought_that_moves_on_is_not():
    assert not thought_loops.is_looping(HONEST * 1)
    assert not thought_loops.is_looping(LOOP)  # once is a thought, not a loop
    # A recap of one earlier line in a long, varied thought is not a loop either.
    varied = " ".join(
        f"Step {i}: change line {i * 7} of Game.ts and rerun the check." for i in range(60)
    )
    assert not thought_loops.is_looping(varied + " " + LOOP)


# From the Gemma 4 26B-A4B answer of 14 December (QA B-024): 30,000 characters of real work, then
# this block, word for word, until the answer was 40,650 characters long.
GEMMA_LOOP = (
    "Wait, I'll check if `r.raw(8)` in the current code might be correct if `fly_run/fly_walk` "
    "are `i32`?\nIf they are `i32` (4 bytes), then 2 * 4 = 8 bytes.\n"
    "And the remaining 4 shorts (8 bytes) would be `r.raw(8)`.\n"
    "Total = 4 (run/walk/swim) + 2 (fly) + 4 (raw) = 4*4 + 2*4 + 8 = 32 bytes.\n"
    "If the server writes 8 shorts (16 bytes), then the `i32` theory is wrong.\n"
    "We read 4 (run/walk/swim) = 8 bytes.\nWe read 2 (fly) = 4 bytes.\nWe need 4 more bytes.\n"
    "`r.raw(4)` is 4 bytes.\n\nYes.\n\nI'll apply the edit.\n\n"
)


def test_a_loop_after_a_long_honest_thought_is_caught():
    long_work = " ".join(
        f"Offset {i * 2} holds field {i} of the packet, read as u16 by line {140 + i} of the parser."
        for i in range(400)
    )
    assert len(long_work) > 30_000
    assert thought_loops.is_looping(long_work + "\n" + GEMMA_LOOP * 8)
    # The same long work alone, or with the block once, is not a loop.
    assert not thought_loops.is_looping(long_work)
    assert not thought_loops.is_looping(long_work + "\n" + GEMMA_LOOP)


def test_the_note_keeps_each_idea_once_and_the_message_asks_for_facts():
    note = thought_loops.loop_progress(LOOP * 6)
    assert note.count("going in circles") == 1
    message = thought_loops.loop_message()
    assert "console.log" in message and "read" in message


def test_the_tool_loop_cuts_the_circling_thought_and_asks_for_action(monkeypatch):
    from test_length_truncated_reasoning_continuation import (
        _done,
        _make_backend,
        _run,
        _sse,
        _texts,
    )

    payloads: list[dict] = []
    # The server would go on for minutes; the loop stops reading once the circle is clear.
    circling = [_sse({"reasoning_content": LOOP}) for _ in range(40)] + [_done()]
    backend = _make_backend(
        monkeypatch,
        [circling, [_sse({"content": "Reading Game.ts now."}), _done()]],
        payloads,
    )

    events = _run(backend)

    assert len(payloads) == 2
    second = json.dumps(payloads[1]["messages"])
    assert "going in circles (the same sentences" in second
    assert payloads[1]["chat_template_kwargs"]["enable_thinking"] is False
    assert "Reading Game.ts now." in "".join(_texts(events, "content"))


# What Qwen4 wrote in the guide to a kitchen garden, on 28 December 2026.
STUTTER = "In pratica si divide l'orto in quattroAI — in quattro_AI. " + "In quattro_AI. " * 30


def test_a_few_words_over_and_over_are_a_loop_too():
    guide = "La scelta delle varietà: pomodori, zucchine e fagioli bastano a una famiglia. "
    asked = "scrivi una guida all'orto familiare"
    assert not thought_loops.is_looping(guide + STUTTER)
    assert thought_loops.answer_is_looping(guide + STUTTER, asked)
    assert thought_loops.answer_is_looping(guide + "la la la, " * 40, asked)


def test_what_only_looks_like_one_is_not():
    for fine in (
        "| a | b |\n" + "| --- | --- |\n" * 40,
        "x = [" + "0.0000, " * 200 + "]",
        "-" * 900,
        "\n".join(f"{n}. La voce numero {n} dell'elenco" for n in range(60)),
        "In quattro aiuole. " * 5,
    ):
        assert not thought_loops.stutters(fine)
    # Asked for: that is the answer.
    lines = "Devo fare i compiti. " * 100
    assert not thought_loops.stutters(lines, "scrivi 100 volte: devo fare i compiti")


def test_the_users_last_words_are_found():
    messages = [
        {"role": "user", "content": "prima"},
        {"role": "assistant", "content": "sì"},
        {"role": "user", "content": [{"type": "text", "text": "dopo"}, {"type": "image_url"}]},
        {"role": "tool", "content": "x"},
    ]
    assert thought_loops.asked_in(messages) == "dopo"
    assert thought_loops.asked_in([]) == ""


def test_a_slip_is_seen_as_it_begins_and_the_answer_goes_back_before_it():
    good = "Primo passo: la terra.\n\nSecondo passo: le aiuole. "
    slipping = good + "Si divide l'orto in quattro" + "_AI. In quattro" * 3
    start, certain = thought_loops.slip(slipping)
    assert start >= len(good) and not certain
    start, certain = thought_loops.slip(
        good + "Si divide l'orto in quattro" + "_AI. In quattro" * 30
    )
    assert certain
    assert thought_loops.before_slip(slipping, start) == good
    # Out of it by itself: nothing is held any more.
    assert thought_loops.slip(slipping + " aiuole")[0] == -1
    for fine in (
        "a = [" + "0, " * 90,
        "| --- " * 90,
        "```\n" + "None, " * 90,
        "```python\na = [\n" + "    None,\n" * 90,
        "```python\na = [\n" + "    [0, 0, 0],\n" * 90,
        "```csv\n" + "mela;pera;fico\n" * 90,
        '{"a": "' + "bla bla " * 90,
        "breve",
        "",
    ):
        assert thought_loops.slip(fine) == (-1, False), fine
    assert thought_loops.slip("Devo studiare. " * 90, "scrivi 90 volte devo studiare") == (
        -1,
        False,
    )


def _slipping_backend(monkeypatch, streams, payloads):
    from test_length_truncated_reasoning_continuation import _done, _make_backend, _sse
    return _make_backend(
        monkeypatch,
        [[_sse({"content": piece}) for piece in pieces] + [_done()] for pieces in streams],
        payloads,
    )


GOOD = "Primo passo: la terra va preparata.\n\nSecondo passo: le aiuole. "
SLIP = ["Si divide l'orto in quattro"] + ["_AI", ". In", " quattro"] * 60


def _shown(events):
    """The page: every new line of rounds is added to what was there."""
    page, part = "", ""
    for event in events:
        if event["type"] == "status" and not event["text"]:
            page, part = page + part, ""
        elif event["type"] == "content" and len(event["text"]) > len(part):
            part = event["text"]
    return page + part


def test_the_answer_goes_on_from_before_the_slip(monkeypatch):
    from test_length_truncated_reasoning_continuation import _run

    payloads: list[dict] = []
    backend = _slipping_backend(
        monkeypatch, [[GOOD, *SLIP], ["Si divide l'orto in quattro aiuole.", " Fine."]], payloads
    )
    events = _run(backend)
    assert len(payloads) == 2
    assert payloads[1]["messages"][-1] == {"role": "assistant", "content": GOOD}
    page = _shown(events)
    assert page.endswith("Si divide l'orto in quattro aiuole. Fine.") and GOOD in page
    assert page.count("_AI") <= 2, page
    assert not [e for e in events if e["type"] == "quote_cut"]


def test_a_program_that_slips_is_closed_and_written_again(monkeypatch):
    """Seen live: "corrente = fine" eighty times, and the answer ended in the middle of a function."""
    from test_length_truncated_reasoning_continuation import _run

    start = "Ecco:\n\n```python\ndef cammino(griglia):\n    passi = []\n"
    whole = "```python\ndef cammino(griglia):\n    return []\n```\n"
    payloads: list[dict] = []
    backend = _slipping_backend(
        monkeypatch, [[start, *["    corrente = fine\n"] * 60], [whole]], payloads
    )
    page = _shown(_run(backend))
    assert len(payloads) == 2
    assert payloads[1]["messages"][-1] == {"role": "assistant", "content": "Ecco:\n\n"}
    assert page.endswith(whole) and page.count("corrente = fine") <= 2
    # What is on the page is closed: the second program does not end up inside the first.
    assert thought_loops.open_code(page)[0] == -1 and page.count("```") == 4


def test_the_code_block_still_open():
    assert thought_loops.open_code("a\n```js\nlet a")[2] == "js"
    assert thought_loops.open_code("a\n```js\nlet a\n```\nb")[0] == -1
    assert thought_loops.open_code("````md\n```js\nlet a\n```\n")[1] == "````"
    assert thought_loops.open_code("")[0] == -1


def test_one_that_keeps_slipping_ends_and_says_so(monkeypatch):
    from test_length_truncated_reasoning_continuation import _run

    payloads: list[dict] = []
    backend = _slipping_backend(monkeypatch, [[GOOD, *SLIP], SLIP, SLIP], payloads)
    events = _run(backend)
    assert len(payloads) == 1 + thought_loops.MAX_SLIP_RESUMES
    # Each try starts from the same good place, not from half of the sentence that slipped.
    assert payloads[2]["messages"][-1] == {"role": "assistant", "content": GOOD}
    assert {"type": "quote_cut", "looped": True} in events
    assert _shown(events).count("_AI") <= 6


def test_an_answer_that_ends_on_a_repeat_is_shown_whole(monkeypatch):
    from test_length_truncated_reasoning_continuation import _run

    payloads: list[dict] = []
    laugh = ["Che bella battuta! "] + ["ahahah "] * 6
    events = _run(_slipping_backend(monkeypatch, [laugh], payloads))
    assert len(payloads) == 1 and _shown(events) == "".join(laugh)


BANNER = "# " + "-" * 49


def _framed(names):
    """A program whose parts stand under framed titles, as many people write them."""
    parts = [
        f'{BANNER}\n# Classe {name}\n{BANNER}\nclass {name}:\n    """Un {name.lower()} della biblioteca."""\n\n'
        f"    def __init__(self, codice, nome):\n        self.codice = codice  # il codice di {name.lower()}\n"
        "        self.nome = nome\n"
        for name in names
    ]
    return "Ecco il programma:\n\n```python\n" + "\n".join(parts)


def test_a_framed_program_is_not_a_loop(monkeypatch):
    """Seen live: a library program was cut in the middle, at 3,009 characters, for its rules of dashes."""
    from test_length_truncated_reasoning_continuation import _run

    program = _framed(["Libro", "Lettore", "Prestito", "Multa", "Biblioteca", "Storico", "Menu"])
    assert len(program) > thought_loops.CHECK_EVERY_CHARS
    assert not thought_loops.answer_is_looping(program)
    assert not thought_loops.answer_is_looping("Titolo\n" + ("=" * 60 + "\n") * 40)
    row = '    <td class="cella vuota"><span class="valore"></span></td>\n'
    page = "```html\n<table>\n" + "".join(
        f'  <tr id="riga-{n}">\n    <th>Riga numero {n} della griglia di gioco</th>\n{row * 4}  </tr>\n'
        for n in range(9)
    )
    assert not thought_loops.answer_repeats(page)
    payloads: list[dict] = []
    pieces = [program[i : i + 40] for i in range(0, len(program), 40)] + ["```\n\nFine."]
    events = _run(_slipping_backend(monkeypatch, [pieces], payloads))
    assert _shown(events) == program + "```\n\nFine." and len(payloads) == 1


def test_a_program_that_goes_round_is_still_one():
    body = (
        "def controlla(griglia, riga, colonna):\n"
        "    if griglia[riga][colonna] is None and riga < len(griglia):\n"
        "        return controlla(griglia, riga + 1, colonna + 1)\n"
    )
    assert thought_loops.answer_repeats("```python\n" + body * 12)
    assert thought_loops.answer_repeats(("```python\n" + body + "```\nAncora.\n") * 12)
    # And what is said around a program is judged as before.
    said = "Adesso riscrivo la funzione da capo, perche' prima mancava un controllo.\n"
    assert thought_loops.answer_repeats("```python\nx = 1\n```\n" + said * 9)
