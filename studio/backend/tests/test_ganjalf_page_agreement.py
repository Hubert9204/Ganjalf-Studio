# SPDX-License-Identifier: AGPL-3.0-only
"""Two transcriptions of a page agree only when they give the same values; what is printed is never lost."""

import sqlite3

import pytest

from core.rag import page_agreement, page_reading, parsers

OTHER_VALUES = [
    ("Resistance R = 47 kΩ", "Resistance R = 4.7 kΩ"),
    ("Cutoff frequency = 10 kHz", "Cutoff frequency = 100 kHz"),
    ("Tensione di soglia 0,7 V", "Tensione di soglia 0,1 V"),
    ("Tensione di soglia 10,5 V", "Tensione di soglia 105 V"),
    ("Doping level 10^15 cm^-3", "Doping level 10^18 cm^-3"),
    ("Doping level 10¹⁵ cm⁻³", "Doping level 10^{16} cm^{-3}"),
    ("Doping level 10^15 cm^-3", "Doping level 1015 cm^-3"),
    ("Doping level 10^-6 C", "Doping level 10^6 C"),
    ("Gate voltage −5 V", "Gate voltage 5 V"),
    ("Leakage current 3 nA", "Leakage current 3 µA"),
    ("Clock at 3 MHz", "Clock at 3 mHz"),
    ("Junction temperature 85 °C", "Junction temperature 85 K"),
    ("Yield above 80 %", "Yield above 30 %"),
    ("value x < y holds", "value x > y holds"),
    ("error ± 5 mV", "error 5 mV"),
    ("The stage is not stable", "The stage is stable"),
    ("il circuito non è stabile", "il circuito è stabile"),
    ("R = 47 kΩ", "R = 4.7 kΩ"),
    ("1 2 3 4 5", "1 2 8 4 5"),
]
SAME_VALUES = [
    ("Resistance R = 47 kΩ", "Resistance  R=47kΩ"),
    ("Resistance R = 47 k\u2126", "Resistance R = 47 kΩ"),
    ("Leakage current 3 \u00b5A", "Leakage current 3 \u03bcA"),
    ("Gate voltage −5 V", "Gate voltage -5 V"),
    ("Doping level 10¹⁵ cm⁻³", "Doping level 10^{15} cm^{-3}"),
    ("**Resistance** R = 47 k_Ω_", "Resistance $R = 47 k\\Omega$"),
    ("• threshold V_TH = 0.4 V", "threshold V_{TH} = 0.4 V"),
]


@pytest.fixture
def conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE chunks(id TEXT)")
    yield conn
    conn.close()


def _composed(
    conn,
    own,
    reading,
    printed = "",
    whole = True,
):
    return page_reading._composed(conn, own, reading, whole, printed, [])


@pytest.mark.parametrize("own,reading", OTHER_VALUES)
def test_another_value_is_not_a_repetition(conn, own, reading):
    text, differs = _composed(conn, own, reading, own)
    assert differs and text.startswith(own + "\n"), "print stays, word for word"
    assert f"{reading} [the printed text says: {own}. Look at the page]" in text
    assert "differs from the rest of the page" in text
    # From OCR nobody knows which of the two is right: both stay, and neither passes for print.
    text, differs = _composed(conn, own, reading)
    assert not differs and f"{reading} [OCR read: {own}. Look at the page]" in text
    assert text.endswith(f"{page_reading._OCR_HEAD}\n{own}")


@pytest.mark.parametrize("own,reading", SAME_VALUES)
def test_the_same_written_in_another_way(conn, own, reading):
    text, differs = _composed(conn, own, reading, own)
    assert not differs and text == f"{own}\n\n[Read from the picture of the page]\n{reading}"
    assert _composed(conn, own, reading) == (
        f"[Read from the picture of the page]\n{reading}",
        False,
    )


def test_the_decimal_comma_is_not_a_difference_and_not_dropped(conn):
    text, differs = _composed(conn, "Soglia 0,7 V", "Soglia 0.7 V")
    assert not differs and "differs" not in text and "Soglia 0,7 V" in text


@pytest.mark.parametrize(
    "line,reading",
    [
        ("5 V", "Gate at -5 V"),
        ("x = 10", "x = 10^15"),
        ("è stabile", "il circuito non è stabile"),
        ("47 k", "R = 47 kΩ"),
    ],
)
def test_a_piece_of_a_sentence_is_not_the_sentence(conn, line, reading):
    assert line in _composed(conn, line, reading)[0].replace(reading, "")


def test_a_line_broken_elsewhere_is_said(conn):
    own = "Copper lines and tungsten vias are\nmade in two steps, one\nafter the other"
    reading = "Copper lines and tungsten vias are made in two steps, one after the other."
    assert _composed(conn, own, reading)[0] == f"[Read from the picture of the page]\n{reading}"


def test_another_line_that_agrees_settles_it():
    reading = page_agreement.Text("Resistance R = 4.7 kΩ\nResistance R = 47 kΩ")
    tokens = page_agreement.Text("Resistance R = 47 kΩ").tokens
    assert page_agreement.disagreement(tokens, reading) is None
    about_other = page_agreement.Text("Capacitance C = 10 pF\nBandwidth 5 MHz")
    assert page_agreement.disagreement(tokens, about_other) is None


def test_done_twice_it_is_the_same(conn):
    own = "Resistance R = 47 kΩ\nFigure 3\nBias 2 mA\n[Figure on page 3: TEXT: gain]"
    own = own.replace("\n[Figure", "\n\n[Figure")
    printed = "Resistance R = 47 kΩ\nFigure 3"
    reading = "Resistance R = 4.7 kΩ\nBias 2 A"
    once = _composed(conn, own, reading, printed)
    assert _composed(conn, once[0], reading, printed) == once
    assert once[0].count("[Figure on page 3") == 1 and once[1]
    # A part is compared too, and takes nothing away.
    part, differs = _composed(conn, own, "Resistance R = 4.7 kΩ", printed, whole = False)
    assert differs and "Bias 2 mA" in part and "only in part, it differs" in part
    assert _composed(conn, part, reading, printed) == once


def test_a_reading_that_is_a_piece_of_a_printed_line_does_not_cut_it(conn):
    text, _ = _composed(
        conn, "Resistance R = 47 kΩ at 300 K", "47 kΩ", "Resistance R = 47 kΩ at 300 K"
    )
    assert text.startswith("Resistance R = 47 kΩ at 300 K\n")


def test_print_left_out_by_the_first_versions_comes_back(conn):
    old = "Lecture 12\n\n[Read from the picture of the page]\nResistance R = 4.7 kΩ"
    text, differs = _composed(
        conn, old, "Resistance R = 4.7 kΩ", "Lecture 12\nResistance R = 47 kΩ\n"
    )
    assert differs and text.startswith("Lecture 12\nResistance R = 47 kΩ\n\n[Read")


def test_doubtful_ocr_has_a_passage_of_its_own_with_its_place():
    head = page_reading._OCR_HEAD
    pages = [
        parsers.Page("A page of print.", 1),
        parsers.Page(f"Print.\n\n[Read from the picture of the page]\nSeen.\n\n{head}\nPaorory", 2),
    ]
    out = page_reading.passages(pages, max_tokens = 500, overlap = 50, count = len)
    assert [(c.page_number, c.source_page_index, c.chunk_index) for c in out] == [
        (1, 0, 0),
        (2, 1, 1),
        (2, 1, 2),
    ]
    assert (
        "Seen" in out[1].text and "Paorory" not in out[1].text and out[2].text == f"{head}\nPaorory"
    )
    for chunk in out:
        whole = pages[chunk.source_page_index].text
        assert whole[chunk.page_char_start : chunk.page_char_end] == chunk.text
    rows = [
        {"text": c.text, "page_char_start": c.page_char_start, "page_char_end": c.page_char_end}
        for c in out[1:]
    ]
    assert page_reading._OCR_TEXT.search(page_reading._page_text(rows))[1] == "Paorory"
