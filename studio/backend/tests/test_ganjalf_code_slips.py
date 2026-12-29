# SPDX-License-Identifier: AGPL-3.0-only
"""The code of an answer is read before the user copies it. The slips are the ones Qwen4 wrote in Italian."""

import json
import sys
from pathlib import Path

import pytest
from core.inference import code_slips, thought_loops

sys.path.insert(0, str(Path(__file__).resolve().parent))

IBAN = """function validaCodice(testo) {
  const iban = String(testo).replace(/\\s+/g, '').toUpperCase();
  let numerico = '';
  for (const carattere of iban) {
    const codice = carattere.charCodeAt(0);
    if (codice >= 48 && codice <= 57) {
      numerico += carattere;
    } else {
      numerico += (codice - 55).toString();
    }
  }
  return { valido: numerico.length > 0, motivo: `resto ${numerico.length} di ${iban}` };
}
class Coda {
  #dati = [];
  aggiungi(voce, peso = 1) { this.#dati.push({ voce, peso }); return this; }
}
console.log(validaCodice("IT60"), new Coda().aggiungi("a"));"""

SUDOKU = """from collections import deque

def risolvi(griglia):
    \"\"\"Risolve la griglia.\"\"\"
    cella = trova_cella_vuota(griglia)
    if cella is None:
        return griglia
    riga, colonna = cella
    return [riga, colonna, deque()]

def trova_cella_vuota(griglia):
    for riga, valori in enumerate(griglia):
        for colonna, valore in enumerate(valori):
            if valore == 0:
                return riga, colonna
    return None"""


def _answer(language: str, source: str) -> str:
    return f"Ecco il codice:\n\n```{language}\n{source}\n```\n"


@pytest.mark.parametrize(
    "language, source, old, new, line, said",
    [
        (
            "javascript",
            IBAN,
            "if (codice >=",
            "if (code >=",
            6,
            "`code` is used and never defined; `codice` is",
        ),
        ("js", IBAN, "numerico += carattere;", "numerico += caractère;", 7, "`carattere` is"),
        ("python", SUDOKU, "def trova_cella_vuota(", "deftrova_cella_vuota(", 11, "invalid syntax"),
        ("python", SUDOKU, "    if cella is None", "    if .cella is None", 6, "invalid syntax"),
        ("python", SUDOKU, "if valore == 0", "if value == 0", 14, "`value` is used"),
    ],
)
def test_a_slip_is_found(monkeypatch, language, source, old, new, line, said):
    monkeypatch.setattr(code_slips, "_node_says", lambda source: [])
    assert code_slips.find(_answer(language, source)) == []
    assert old in source
    ((_, where, what, row),) = code_slips.find(_answer(language, source.replace(old, new, 1)))
    assert where == line and said in what and new.strip() in row


def test_node_reads_a_script_without_running_it(tmp_path):
    from utils.node_runtime import resolve_node_executable

    if not resolve_node_executable():
        pytest.skip("no node here")
    mark = tmp_path / "ran"
    program = f"import fs from 'fs';\nfs.writeFileSync({json.dumps(str(mark))}, 'x');\nlet a = 1;\nlet b = 2;\nlet c = 3;"
    assert code_slips.find(_answer("js", program)) == [] and not mark.exists()
    # A script that is no module is right too.
    assert (
        code_slips.find(
            _answer("js", "var public = 1;\nvar a = 010;\nvar b = 2;\nvar c = 3;\nvar d = 4;")
        )
        == []
    )
    ((_, line, what, _row),) = code_slips.find(_answer("js", IBAN.replace("= '';", "= ' ;")))
    assert line == 3 and what.startswith("SyntaxError")


@pytest.mark.parametrize(
    "answer",
    [
        # A piece of a program: its other names are elsewhere.
        _answer(
            "python",
            "def salva(dato):\n    dati = carica(FILE)\n    data.append(dato)\n    scrivi(dati)\n    return dati\n",
        ),
        # One and many are two names.
        _answer(
            "python",
            "def somma(righe):\n    totale = 0\n    for riga in righe:\n        totale += riga\n    return totale, item1\nitem2 = 1",
        ),
        # A session, a placeholder, a program shown because it is wrong, a language nobody reads here.
        _answer("python", ">>> x = 1\n>>> def\n>>> a\n>>> b\n>>> c"),
        _answer("python", "chiave = <la tua chiave>\na = 1111\nb = 2222\nc = 3333\nd = 4444"),
        "Il codice sbagliato era questo:\n"
        + _answer("python", "")[17:19]
        + "```python\na b\nxxxx\nyyyy\nzzzz\nkkkk\n```\n",
        _answer("rust", "fn main( {\n a\n b\n c\n d\n"),
        _answer(
            "js", "function App() {\n  return <div>\n    <p>uno</p>\n    <p>due</p>\n  </div>;\n}"
        ),
        "Nessun codice qui.",
    ],
)
def test_nothing_is_said_when_it_may_be_right(answer):
    assert code_slips.find(answer) == []


def test_code_already_seen_or_corrected_below_is_left_alone():
    wrong = SUDOKU.replace("def trova", "deftrova", 1)
    call = {"function": {"name": "python", "arguments": json.dumps({"code": wrong})}}
    ran = code_slips.said_before([{"role": "assistant", "content": None, "tool_calls": [call]}])
    asked = code_slips.said_before([{"role": "user", "content": [{"type": "text", "text": wrong}]}])
    assert code_slips.find(_answer("python", wrong))
    assert code_slips.find(_answer("python", wrong), ran) == []
    assert code_slips.find(_answer("python", wrong), asked) == []
    assert code_slips.find(_answer("python", wrong) + _answer("python", SUDOKU)) == []


def _backend(monkeypatch, answers, payloads):
    from test_length_truncated_reasoning_continuation import (
        _done,
        _finish,
        _make_backend,
        _sse,
    )
    return _make_backend(
        monkeypatch,
        [[_sse({"content": text}), _finish("stop"), _done()] for text in answers],
        payloads,
    )


def test_the_model_corrects_it_once_and_the_page_keeps_both(monkeypatch):
    from test_ganjalf_thought_loops import _shown
    from test_length_truncated_reasoning_continuation import _run

    wrong = _answer("python", SUDOKU.replace("def trova", "deftrova", 1))
    again = "Mancava uno spazio.\n\n```python\ndef trova_cella_vuota(griglia):\n    ...\n```\n"
    payloads: list[dict] = []
    events = _run(_backend(monkeypatch, [wrong, again], payloads), thread_id = "t")
    assert len(payloads) == 2 and "deftrova" in payloads[1]["messages"][-1]["content"]
    assert _shown(events) == wrong + again

    # Still wrong the second time: it ends there.
    payloads.clear()
    _run(_backend(monkeypatch, [wrong, wrong + "\nfine"], payloads), thread_id = "t")
    assert len(payloads) == 2
    # A program that asks, without a chat, gets the answer as it is.
    payloads.clear()
    _run(_backend(monkeypatch, [wrong], payloads))
    assert len(payloads) == 1


def test_the_same_source_at_the_end_of_every_line_is_no_loop():
    """Seen live, cut at the twelfth line: "one per line, with the source of each"."""
    facts = [
        "La vasca grande tiene 340 litri (pag. 8).",
        "La vasca piccola tiene 85 litri (pag. 8).",
        "La pompa assorbe 45 W (pag. 8).",
        "Il filtro si pulisce ogni 15 giorni (pag. 21).",
        "Il riscaldatore parte sotto i 9 gradi (pag. 21).",
        "Nel 2019 il raccolto era 95 kg.",
        "Nel 2021 il raccolto era 125 kg.",
        "R1 vale 47 kohm.",
        "R2 vale 12 kohm.",
        "Il telo regge 25 kg di neve.",
        "La ventola gira a 600 giri al minuto.",
        "La porta resta chiusa di notte.",
    ]
    source = "Fonte: Manuali di prova/Serra_di_quartiere_istruzioni.pdf, pag. 21"
    for shape in (
        "{n}. {fact} — {source}\n",
        "- {fact}\n  {source}\n\n",
        "| {fact} | {source} |\n",
    ):
        answer = "".join(
            shape.format(n = n, fact = fact, source = source) for n, fact in enumerate(facts, 1)
        )
        assert not any(thought_loops.answer_repeats(answer[:i]) for i in range(0, len(answer), 25))
    # What only counts its own attempts, or says the same facts again, does go round.
    again = "Adesso provo a scrivere la risposta completa con tutti i valori richiesti."
    assert thought_loops.answer_repeats("".join(f"Tentativo {n}: {again}\n" for n in range(12)))
    assert thought_loops.answer_repeats("".join(f"- {f} {source}\n" for f in facts[:3]) * 6)
    assert thought_loops.answer_repeats(f"{again} E poi la controllo. " * 12)
