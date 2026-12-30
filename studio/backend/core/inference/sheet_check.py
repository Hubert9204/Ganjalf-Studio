# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the formulas of a spreadsheet that was just made are read back, cell by cell.

Seen live: a sheet for who has paid, with "=B38-D36" under "Difference". The sum was in D37 and B38 was empty, so it
said that nothing was missing. The program had run, the model had said the sheet was right, and nobody had looked. A
sheet is written without being calculated, so nothing fails: what a formula takes is compared here with what is there.

What is found is said to the model after the program that made the file. An empty cell that is there to be filled in
(it has a style, a label, or a heading over its column) is no fault.
"""

from __future__ import annotations

import os
import re
import zipfile
from dataclasses import dataclass, field
from xml.etree import ElementTree

_MOST_BYTES = 8_000_000
_MOST_CELLS = 40_000
_MOST_FILES = 3
_MOST_SAID = 5
_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_REF = re.compile(
    r"(?<![\w.$!'\]])(?:(?:'((?:[^']|'')+)'|([^\W\d][\w.]*))!)?"
    r"\$?([A-Z]{1,3})\$?([1-9]\d{0,6})(?::\$?([A-Z]{1,3})\$?([1-9]\d{0,6}))?(?![\w(.!])"
)
_NAME = re.compile(r"(?<![\w.])([^\W\d][\w.]*)\(")
_NUMBER = re.compile(r"(?<![\w.$:!'])(\d+(?:\.\d+)?)(?![\w.:%(!])")
# The file holds the English names whatever the language of the program that opens it.
_TRANSLATED = {
    "SOMMA": "SUM",
    "SE": "IF",
    "MEDIA": "AVERAGE",
    "SE.ERRORE": "IFERROR",
    "SOMMA.SE": "SUMIF",
    "SOMMA.PIÙ.SE": "SUMIFS",
    "CONTA.SE": "COUNTIF",
    "CONTA.PIÙ.SE": "COUNTIFS",
    "CONTA.VALORI": "COUNTA",
    "CONTA.NUMERI": "COUNT",
    "CERCA.VERT": "VLOOKUP",
    "CERCA.X": "XLOOKUP",
    "ARROTONDA": "ROUND",
    "OGGI": "TODAY",
    "SI": "IF",
    "SUMA": "SUM",
    "PROMEDIO": "AVERAGE",
    "SOMME": "SUM",
    "MOYENNE": "AVERAGE",
    "SUMME": "SUM",
    "WENN": "IF",
    "MITTELWERT": "AVERAGE",
    "SOMA": "SUM",
}
# Numbers that are what they are: days, months, a percentage.
_USUAL = frozenset({7.0, 10.0, 12.0, 24.0, 30.0, 31.0, 52.0, 60.0, 100.0, 360.0, 365.0, 1000.0})


@dataclass
class _Sheet:
    values: dict[tuple[int, int], object] = field(
        default_factory = dict
    )  # str, float, or None when empty
    formulas: dict[tuple[int, int], str] = field(default_factory = dict)
    taken: set[tuple[int, int]] = field(default_factory = set)  # what a formula takes by itself

    def filled(self, at: tuple[int, int]) -> bool:
        return at in self.formulas or self.values.get(at) is not None

    def to_fill_in(self, at: tuple[int, int]) -> bool:
        """An empty cell that is there for the user: styled, with a label beside it, or in a column with a heading."""
        if at in self.values:
            return True
        column, row = at
        if isinstance(self.values.get((column - 1, row)), str):
            return True
        above = row - 1
        while above > 0 and not self.filled((column, above)):
            if (column, above) not in self.values and (column, above) not in self.taken:
                return False
            above -= 1
        return above > 0


def _column(letters: str) -> int:
    number = 0
    for letter in letters:
        number = number * 26 + ord(letter) - 64
    return number


def _cell(at: tuple[int, int]) -> str:
    column, letters = at[0], ""
    while column:
        column, left = divmod(column - 1, 26)
        letters = chr(65 + left) + letters
    return f"{letters}{at[1]}"


def _part(book: zipfile.ZipFile, name: str) -> ElementTree.Element:
    if book.getinfo(name).file_size > _MOST_BYTES:
        raise ValueError("too large")
    raw = book.read(name)
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise ValueError("not a sheet")
    return ElementTree.fromstring(raw)


def _read(path: str) -> dict[str, _Sheet]:
    sheets: dict[str, _Sheet] = {}
    with zipfile.ZipFile(path) as book:
        places = {
            one.get("Id"): one.get("Target", "")
            for one in _part(book, "xl/_rels/workbook.xml.rels")
        }
        cells = 0
        for entry in _part(book, "xl/workbook.xml").iter(f"{_MAIN}sheet"):
            place = places.get(entry.get(_REL), "")
            name = place.lstrip("/") if place.startswith("/") else f"xl/{place}"
            if "worksheets/" not in name:
                continue  # a chart
            sheet = sheets[entry.get("name", "")] = _Sheet()
            for cell in _part(book, name).iter(f"{_MAIN}c"):
                cells += 1
                if cells > _MOST_CELLS:
                    raise ValueError("too large")
                where = re.fullmatch(r"([A-Z]{1,3})(\d+)", cell.get("r", ""))
                if where is None:
                    continue
                at = (_column(where[1]), int(where[2]))
                formula, value = cell.find(f"{_MAIN}f"), cell.find(f"{_MAIN}v")
                if formula is not None:
                    sheet.formulas[at] = (formula.text or "").strip()
                    continue
                held: object = None
                if cell.get("t") in ("s", "inlineStr", "str"):
                    held = "text"
                elif value is not None and value.text:
                    try:
                        held = float(value.text)
                    except ValueError:
                        held = "text"
                sheet.values[at] = held
    return sheets


def _faults(sheets: dict[str, _Sheet]) -> list[str]:
    found: list[str] = []
    several = len(sheets) > 1
    plain: list[tuple[str, tuple[int, int], str, list[re.Match]]] = []
    for name, sheet in sheets.items():
        for at, formula in sheet.formulas.items():
            text = re.sub(r'"(?:[^"]|"")*"', '""', formula)
            refs = list(_REF.finditer(text))
            plain.append((name, at, text, refs))
            for ref in refs:
                other = sheets.get((ref[1] or "").replace("''", "'") or ref[2] or name)
                if other is not None and not ref[5]:
                    other.taken.add((_column(ref[3]), int(ref[4])))
    for name, at, text, refs in plain:
        sheet = sheets[name]
        here = f"{name}!{_cell(at)}" if several else _cell(at)
        head = f'{here} "={sheet.formulas[at][:80]}"'
        if ";" in re.sub(r"\{[^}]*\}", "", text):
            found.append(f'{head}: the file needs "," between the arguments, not ";".')
            continue
        wrong = next((one for one in _NAME.findall(text) if one.upper() in _TRANSLATED), None)
        if wrong:
            found.append(
                f"{head}: in the file {wrong} is written {_TRANSLATED[wrong.upper()]}, in English; the program "
                "that opens it shows it in the user's language."
            )
            continue
        for ref in refs:
            given = (ref[1] or "").replace("''", "'") or ref[2]
            other = sheets.get(given) if given else sheet
            if other is None:
                found.append(f'{head}: there is no sheet "{given}".')
                break
            first = (_column(ref[3]), int(ref[4]))
            if ref[5]:
                last = (_column(ref[5]), int(ref[6]))
                if other is sheet and first[0] <= at[0] <= last[0] and first[1] <= at[1] <= last[1]:
                    found.append(
                        f"{head}: the range holds the cell itself, so it goes round in a circle."
                    )
                    break
                if (last[0] - first[0] + 1) * (last[1] - first[1] + 1) <= _MOST_CELLS and not any(
                    (column, row) in other.values or (column, row) in other.formulas
                    for column in range(first[0], last[0] + 1)
                    for row in range(first[1], last[1] + 1)
                ):
                    if not other.to_fill_in(first):
                        found.append(f"{head}: {ref[0]} is empty, with no heading or label.")
                        break
                continue
            if other is sheet and first == at:
                found.append(f"{head}: it takes the cell itself.")
                break
            if not other.filled(first):
                bare = re.escape(ref[0])
                expected = re.search(
                    rf'{bare}\s*(?:=|<>)\s*""|""\s*(?:=|<>)\s*{bare}|ISBLANK\({bare}\)', text
                )
                if not expected and not other.to_fill_in(first):
                    found.append(f"{head}: {ref[0]} is empty, with no heading or label.")
                    break
            elif first not in other.formulas and other.values.get(first) == "text":
                before, after = text[: ref.start()].rstrip(" ("), text[ref.end() :].lstrip(" )")
                if (before[-1:] in tuple("+-*/^") or after[:1] in tuple("+-*/^")) and (
                    "IFERROR" not in text.upper()
                ):
                    found.append(f"{head}: {ref[0]} holds text, not a number.")
                    break
        else:
            taken = {(_column(ref[3]), int(ref[4])) for ref in refs}
            for number in _NUMBER.findall(_REF.sub(" ", text)):
                value = float(number)
                if value < 3 or value in _USUAL:
                    continue
                # A figure of its own, with a label before it and nothing after: not one of a table.
                holding = [
                    cell
                    for cell, held in sheet.values.items()
                    if held == value
                    and isinstance(sheet.values.get((cell[0] - 1, cell[1])), str)
                    and not sheet.filled((cell[0] + 1, cell[1]))
                ]
                same = holding[0] if len(holding) == 1 and holding[0] not in taken else None
                if same:
                    found.append(
                        f"{head}: {number} is typed in, and it is what {_cell(same)} holds: if the user changes "
                        f"{_cell(same)}, this does not follow."
                    )
                    break
    return found


def note(workdir: str | None, names: list[str]) -> str:
    """What is wrong in the formulas of the sheets among ``names``, for the model; "" when nothing was found."""
    said: list[str] = []
    for name in [one for one in names if one.lower().endswith((".xlsx", ".xlsm"))][:_MOST_FILES]:
        try:
            path = os.path.join(workdir or "", name)
            if os.path.islink(path) or os.path.getsize(path) > _MOST_BYTES:
                continue
            faults = _faults(_read(path))
        except Exception:  # noqa: BLE001 -- a sheet that cannot be read is not judged
            continue
        if faults:
            more = f"\n- and {len(faults) - _MOST_SAID} more" if len(faults) > _MOST_SAID else ""
            said.append(f"{name}:\n- " + "\n- ".join(faults[:_MOST_SAID]) + more)
    if not said:
        return ""
    return (
        "\n\n[The formulas were read back from the file. Look at these before giving it to the user, and correct "
        "what is wrong:\n" + "\n".join(said) + "]"
    )
