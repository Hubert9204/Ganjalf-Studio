# SPDX-License-Identifier: AGPL-3.0-only
"""The formulas of a spreadsheet that was just made are read back from the file."""

import re
from xml.sax.saxutils import escape
import zipfile

import pytest

from core.inference import sheet_check, tools

SPACE = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def book(path, **sheets):
    """``{"A1": "text", "B1": 3, "C1": "=A1", "D1": None}``; None is a cell with a style and nothing in it."""
    with zipfile.ZipFile(path, "w") as out:
        names = "".join(
            f'<sheet name="{name}" sheetId="{i}" r:id="r{i}"/>' for i, name in enumerate(sheets, 1)
        )
        out.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{SPACE}" xmlns:r="{OFFICE}"><sheets>{names}</sheets></workbook>',
        )
        links = "".join(
            f'<Relationship Id="r{i}" Target="/xl/worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        out.writestr("xl/_rels/workbook.xml.rels", f"<Relationships>{links}</Relationships>")
        for i, cells in enumerate(sheets.values(), 1):
            rows = ""
            for at, held in cells.items():
                if held is None:
                    rows += f'<c r="{at}" s="1"/>'
                elif isinstance(held, str) and held.startswith("="):
                    rows += f'<c r="{at}"><f>{escape(held[1:])}</f><v/></c>'
                elif isinstance(held, str):
                    rows += f'<c r="{at}" t="inlineStr"><is><t>{escape(held)}</t></is></c>'
                else:
                    rows += f'<c r="{at}"><v>{held}</v></c>'
            out.writestr(
                f"xl/worksheets/sheet{i}.xml",
                f'<worksheet xmlns="{SPACE}"><sheetData><row r="1">{rows}</row></sheetData></worksheet>',
            )


def said(tmp_path, **sheets) -> list[str]:
    book(tmp_path / "a.xlsx", **sheets)
    return re.findall(r"^- (.*?)\]?$", sheet_check.note(str(tmp_path), ["a.xlsx"]), re.MULTILINE)


def test_the_sheet_that_said_nothing_was_missing(tmp_path):
    cells = {
        "A5": "Persone",
        "B5": 23,
        "A6": "Quota",
        "B6": "=(480+9*B5)/B5",
        "B10": "Nome",
        "D10": "Importo",
    }
    cells |= {f"{column}{row}": None for row in range(11, 36) for column in "BCD"}
    cells |= {"C36": "Raccolto", "D36": "=SUM(D11:D35)", "C37": "Atteso", "D37": "=23*B6"}
    cells |= {"C38": "Differenza", "D38": "=B38-D36"}
    typed, empty = said(tmp_path, Gita = cells)
    assert typed.startswith('D37 "=23*B6"') and "B5" in typed
    assert empty.startswith('D38 "=B38-D36"') and "B38 is empty" in empty
    assert said(tmp_path, Gita = cells | {"D37": "=B5*B6", "D38": "=D37-D36"}) == []


@pytest.mark.parametrize(
    "formula, fault",
    [
        ("=SOMMA(B2:B3)", "written SUM"),
        ("=SE(B2>1,1,2)", "written IF"),
        ("=IF(B2>1;1;2)", 'needs ","'),
        ("=SUM(B2:B9)", "circle"),
        ("=B9+1", "the cell itself"),
        ("=A2*2", "holds text"),
        ("=2*(A2)", "holds text"),
        ("=Prezzi!A1", "no sheet"),
        ("='Altro foglio'!A1+B2", "no sheet"),
        ("=SUM(H20:H30)", "is empty"),
        ("=B2-$H$20", "is empty"),
    ],
)
def test_what_a_program_that_opens_it_would_get_wrong(tmp_path, formula, fault):
    (one,) = said(tmp_path, Uno = {"A2": "Torte", "B2": 4, "B3": 5, "B9": formula})
    assert fault in one


@pytest.mark.parametrize(
    "formula",
    [
        "=SUM(B2:B3)",
        '=IF(H20="","",H20*2)',
        "=IF(ISBLANK(H20),0,H20)",
        '=B2&" ; SE(A2) "&A2',
        "=LOG10(B2)*100/12",
        "=C5*B2",  # beside a label: to be filled in
        "=IFERROR(A2*2,0)",
        "=Due!A1*B2",
        "='L''altro'!B2",
        "=SUM(Due!A1:A9)",
        "=B2*1.22",
        "={1;2}",
        "=[1]Fuori!A1",
    ],
)
def test_what_is_right_is_not_said(tmp_path, formula):
    cells = {"A2": "Torte", "B2": 4, "B3": 5, "B5": "Note", "B9": formula}
    assert said(tmp_path, Uno = cells, Due = {"A1": 3}, **{"L'altro": {"B2": 1}}) == []


def test_a_table_to_fill_in_is_no_fault_with_or_without_a_style(tmp_path):
    cells = {
        "A1": "Sabato",
        "B1": "Fatte",
        "C1": "Vendute",
        "D1": "Resta",
        "F1": "Prezzo",
        "G1": 12,
    }
    cells |= {f"D{row}": f"=C{row}*$G$1-B{row}*4.2-35" for row in range(2, 40)}
    cells["D41"] = "=SUM(D2:D39)"
    assert said(tmp_path, Uno = cells) == []


def test_a_number_of_a_table_is_not_taken_for_a_setting(tmp_path):
    cells = {
        "A1": "Voce",
        "B1": "Pezzi",
        "C1": "Costo",
        "A2": "Viti",
        "B2": 35,
        "C2": "=B3*35",
        "A3": "Dadi",
        "B3": 8,
    }
    assert said(tmp_path, Uno = cells) == []


def test_a_file_that_is_no_sheet_is_not_judged(tmp_path):
    (tmp_path / "a.xlsx").write_bytes(b"PK\x03\x04 broken")
    with zipfile.ZipFile(tmp_path / "b.xlsx", "w") as out:
        out.writestr("xl/_rels/workbook.xml.rels", '<!DOCTYPE a [<!ENTITY b "c">]><Relationships/>')
    assert sheet_check.note(str(tmp_path), ["a.xlsx", "b.xlsx", "gone.xlsx", "a.csv"]) == ""


def test_the_model_hears_it_and_the_page_still_has_its_file(tmp_path):
    before = tools._snapshot_workdir_files(str(tmp_path))
    book(tmp_path / "a.xlsx", Uno = {"A1": "Totale", "B1": "=SOMMA(B2:B3)", "B2": 1, "B3": 2})
    out = tools._created_file_sentinels(str(tmp_path), before)
    note, _, row = out.partition("\n__FILES__:")
    assert "written SUM" in note and '"a.xlsx"' in row
    from core.inference.tool_loop_controller import strip_result_for_model

    assert strip_result_for_model("ok" + out, "python") == "ok" + note
