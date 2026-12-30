# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the wires that were checked, as a KiCad schematic, and what KiCad says of it.

The drawing is made from the same list ``check_wiring`` followed the current through, never by the model: what the user
gets is what was checked. Its symbols are inside the file, so that it opens without any library. Where KiCad 8 or newer
is installed it does its own electrical check (ERC), prints the sheet, and reads the wires back: they have to be the ones
of the list, or the drawing is not given.
"""

from __future__ import annotations

import csv
import io
import json
import re
import uuid
from pathlib import Path
from typing import Any, Optional

from . import programs
from .programs import EngineeringError

CLI = "kicad-cli"
APP = "kicad"
_SECONDS = 90
_OLDEST = 8  # the first whose command line checks a schematic
_GRID = 2.54
_FEED, _WALL = 3 * _GRID, 5 * _GRID  # from the box to the end of a wire; half a box
_LETTER = 1.1  # the width of a letter, more or less
# Of the file and not of the circuit: our symbols are in no library, and say no footprint.
_OF_THE_FILE = {
    "lib_symbol_issues",
    "lib_symbol_mismatch",
    "footprint_link_issues",
    "footprint_filter",
}

# What each pin is for KiCad: where it takes its supply, what drives it. What is not here is passive.
_PINS: dict[str, dict[str, str]] = {
    "relay_module": {"VCC": "power_in", "GND": "power_in", "IN": "input"},
    "h_bridge": {"VM": "power_in", "GND": "power_in", "IN1": "input", "IN2": "input", "EN": "input",
                 "OUT1": "output", "OUT2": "output"},
    "regulator": {"IN": "power_in", "GND": "power_in", "OUT": "power_out"},
    "npn": {"B": "input"},
    "nmos": {"G": "input"},
    "module": {"VCC": "power_in", "GND": "power_in"},
}  # fmt: skip
_ORDER = ("supply", "regulator", "board", "module", "button", "resistor", "npn", "nmos", "relay_module", "relay",
          "h_bridge", "diode", "capacitor", "led", "lamp", "motor")  # fmt: skip
# On the right of the box: what comes out of a part.
_RIGHT = {"OUT", "OUT1", "OUT2", "NO", "NC", "COM", "C", "D", "2", "-"}
_UNITS = {"volts": "V", "amps": "A", "ohms": "Ω"}


def _text(value: Any) -> str:
    said = re.sub(r"\s+", " ", str(value)).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{said[:120]}"'


def _name(
    value: str,
    used: set[str],
    ends_in_a_number: bool = False,
) -> str:
    """A name KiCad takes as it is: no blanks, no signs it reads as something else."""
    plain = re.sub(r"[^\w.+\-]", "_", str(value)).strip("_") or "N"
    if ends_in_a_number:
        plain = re.sub(r"[^A-Za-z0-9_]", "_", plain)
        plain = plain if plain[0].isalpha() else f"X{plain}"
        plain = plain if plain[-1].isdigit() else f"{plain}1"
    name, number = plain, 1
    while name.upper() in used:
        number += 1
        name = f"{plain}{'_' if ends_in_a_number else '.'}{number}"
    used.add(name.upper())
    return name


def _size(value: float, unit: str) -> str:
    if unit == "Ω" and value >= 1000:
        return f"{value / 1e6:g} MΩ" if value >= 1e6 else f"{value / 1000:g} kΩ"
    return f"{value * 1000:g} mA" if unit == "A" and value < 0.1 else f"{value:g} {unit}"


def what_it_is(part: dict) -> str:
    """«pump 12 V 0.5 A», for the sheet and for the list of parts. A size the user's own name already says is not said
    twice: "alimentatore 12 V 12 V 2 A" was on the first picture."""
    called = str(part.get("label") or part.get("called") or part["type"]).replace("_", " ")
    said = {
        float(number.replace(",", ".")) * {"k": 1e3, "K": 1e3, "M": 1e6, "m": 1e-3}.get(power, 1)
        for number, power in re.findall(r"(\d+(?:[.,]\d+)?)\s?([kKMm]?)(?![\d])", called)
    }
    values = []
    for key, unit in _UNITS.items():
        value = part.get(key)
        if value in (None, ""):
            continue
        if not isinstance(value, (int, float)):
            values.append(f"{value} {unit}")
        elif not any(abs(value - one) <= 1e-6 * abs(value) for one in said):
            values.append(_size(value, unit))
    return " ".join([called, *values])


def _kind(part: dict, pin: str, outputs: set[str], grounded: set[str]) -> str:
    kind = part["type"]
    if kind == "supply":
        if pin == "+":
            return "power_out"
        # Two supplies with the same ground are no conflict: one of them says it is there.
        wire = part["pins"][pin]
        if wire in grounded:
            return "passive"
        grounded.add(wire)
        return "power_out"
    if kind == "board":
        if pin in ("GND", "VIN"):
            return "power_in"
        if pin == "3V3" or (pin == "5V" and ("VIN" in part["pins"] or part.get("usb"))):
            return "power_out"
        if pin == "5V":
            return "power_in"
        return (
            "output" if pin in outputs else "input" if re.fullmatch(r"[DA]\d+", pin) else "passive"
        )
    return _PINS.get(kind, {}).get(pin, "bidirectional" if kind == "module" else "passive")


class Sheet:
    """The parts in columns, each a box with its pins, and at the end of every pin the name of its wire."""

    def __init__(self, name: str, parts: list[dict], outputs: list[str], fed: set[str]):
        self.name = name
        ends = [wire for part in parts for wire in part["pins"].values()]
        # A supply of the board that nobody uses is not drawn.
        parts = [
            {
                **p,
                "pins": {
                    pin: w
                    for pin, w in p["pins"].items()
                    if ends.count(w) > 1 or pin not in ("5V", "3V3")
                },
            }
            for p in parts
        ]
        self.parts = sorted(parts, key = lambda part: _ORDER.index(part["type"]))
        used: set[str] = set()
        self.refs = {p["ref"]: _name(p["ref"], used, True) for p in self.parts}
        used = set()
        self.wires = {
            wire: _name(wire, used)
            for wire in dict.fromkeys(w for p in self.parts for w in p["pins"].values())
        }
        self.pins = {p["ref"]: list(p["pins"]) for p in self.parts}
        grounded: set[str] = set()
        self.kinds = {
            (p["ref"], pin): _kind(p, pin, set(outputs), grounded)
            for p in self.parts
            for pin in p["pins"]
        }
        self.fed = fed
        self.root = str(uuid.uuid4())

    def nodes(self) -> dict[str, set[tuple[str, str]]]:
        """Every wire with the pins it joins, as KiCad has to read them back."""
        out: dict[str, set[tuple[str, str]]] = {}
        for part in self.parts:
            for number, pin in enumerate(self.pins[part["ref"]], 1):
                wire = self.wires[part["pins"][pin]]
                out.setdefault(wire, set()).add((self.refs[part["ref"]], str(number)))
        return out

    def _flags(self) -> list[str]:
        """Wires that feed a part through a contact, a diode, a resistor: for KiCad only a supply feeds, and it has to be
        told. Said only of those where the calculation found the voltage."""
        by_wire: dict[str, set[str]] = {}
        for part in self.parts:
            for pin, wire in part["pins"].items():
                by_wire.setdefault(wire, set()).add(self.kinds[part["ref"], pin])
        return [
            wire
            for wire, kinds in by_wire.items()
            if "power_in" in kinds and "power_out" not in kinds and wire in self.fed
        ]

    def draw(self) -> str:
        longest = max(len(name) for name in self.wires.values())
        side = _WALL + _FEED + longest * _LETTER + 2 * _GRID
        step = round(2 * side / _GRID) * _GRID
        # The smallest sheet that holds them: the drawing has to be read on paper.
        for paper, wide, most in (('"A4"', 285, 48), ('"A3"', 408, 82), (None, 0, 82)):
            columns = self._columns(most)
            if len(columns) * step <= wide:
                break
        if paper is None:
            paper = f'"User" {len(columns) * step + 40:.2f} 297'
        symbols, placed = [], []
        for at, column in enumerate(columns):
            x = round((13 + side) / _GRID) * _GRID + at * step
            y = _GRID * 11
            for part, left, right, rows in column:
                symbol, instance = self._part(part, left, right, rows, x, y)
                symbols.append(symbol)
                placed.append(instance)
                y += (rows + 5) * _GRID
        flags = self._flags()
        if flags:
            symbols.append(_FLAG)
            down = round((172 if most == 48 else 255) / _GRID) * _GRID
            for i, wire in enumerate(flags):
                placed.append(self._flag(i, wire, (10 + 8 * i) * _GRID, down))
        return "\n".join([
            f"(kicad_sch (version 20230121) (generator ganjalf) (uuid {self.root}) (paper {paper})",
            f"(title_block (title {_text(self.name)}))",
            "(lib_symbols", *symbols, ")", *placed,
            '(sheet_instances (path "/" (page "1"))))', "",
        ])  # fmt: skip

    def _columns(self, most: int) -> list[list[tuple[dict, list[str], list[str], int]]]:
        columns: list[list[tuple[dict, list[str], list[str], int]]] = [[]]
        height = 0
        for part in self.parts:
            pins = self.pins[part["ref"]]
            right = [p for p in pins if p in _RIGHT and part["type"] != "board"]
            if part["type"] == "board":
                right = [p for p in pins if re.fullmatch(r"[DA]\d+", p)]
            left = [p for p in pins if p not in right]
            rows = max(len(left), len(right), 1)
            if height and height + rows + 5 > most:
                columns.append([])
                height = 0
            columns[-1].append((part, left, right, rows))
            height += rows + 5
        return columns

    def _part(self, part, left, right, rows, x, y) -> tuple[str, str]:
        ref = self.refs[part["ref"]]
        number = {pin: i for i, pin in enumerate(self.pins[part["ref"]], 1)}
        value = what_it_is(part)
        drawn = _DRAWN.get(part["type"])
        wall = 2 * _GRID if drawn else _WALL
        inside, wires = [], []
        for pins, way in ((left, -1), (right, 1)):
            for row, pin in enumerate(pins):
                down = row * _GRID
                kind = self.kinds[part["ref"], pin]
                tip = way * (wall + _GRID)
                inside.append(
                    f"(pin {kind} line (at {tip:.2f} {-down:.2f} {180 if way > 0 else 0}) (length {_GRID}) "
                    f"(name {_text(pin)} {_FONT}) (number {_text(number[pin])} {_FONT}))"
                )
                near, far = x + tip, x + way * (_WALL + _FEED)
                wires.append(
                    f"(wire (pts (xy {near:.2f} {y + down:.2f}) (xy {far:.2f} {y + down:.2f})) "
                    f"(stroke (width 0) (type default)) (uuid {uuid.uuid4()}))"
                )
                wires.append(
                    f"(global_label {_text(self.wires[part['pins'][pin]])} (shape passive) "
                    f"(at {far:.2f} {y + down:.2f} {0 if way > 0 else 180}) "
                    f"(effects (font (size 1.27 1.27)) (justify {'left' if way > 0 else 'right'})) (uuid {uuid.uuid4()}))"
                )
        bottom = (rows - 1) * _GRID + _GRID
        body = drawn or (
            f"(rectangle (start {-_WALL:.2f} {_GRID:.2f}) (end {_WALL:.2f} {-bottom:.2f}) "
            "(stroke (width 0.254) (type default)) (fill (type background)))"
        )
        symbol = (
            f'(symbol "ganjalf:{ref}" (pin_numbers hide) (pin_names (offset 1.016){" hide" if drawn else ""}) '
            f"(in_bom yes) (on_board yes)\n"
            f"{_properties(ref, value, 0, _GRID * 2, -bottom - _GRID)}\n"
            f'(symbol "{ref}_0_1" {body})\n'
            f'(symbol "{ref}_1_1" ' + "\n".join(inside) + "))"
        )
        instance = (
            f'(symbol (lib_id "ganjalf:{ref}") (at {x:.2f} {y:.2f} 0) (unit 1) (in_bom yes) (on_board yes) (dnp no) '
            f"(uuid {uuid.uuid4()})\n{_properties(ref, value, x, y - _GRID * 2, y + bottom + _GRID)}\n"
            + " ".join(f'(pin "{n}" (uuid {uuid.uuid4()}))' for n in number.values())
            + f'\n(instances (project {_text(self.name)} (path "/{self.root}" (reference "{ref}") (unit 1)))))'
        )
        return symbol, "\n".join([instance, *wires])

    def _flag(self, i: int, wire: str, x: float, y: float) -> str:
        ref = f"#FLG{i + 1:02d}"
        return (
            f'(symbol (lib_id "ganjalf:PWR_FLAG") (at {x:.2f} {y:.2f} 0) (unit 1) (in_bom no) (on_board no) (dnp no) '
            f"(uuid {uuid.uuid4()})\n{_properties(ref, 'PWR_FLAG', x, y - 2 * _GRID, y - 1.5 * _GRID, ref_hidden = True)}\n"
            f'(pin "1" (uuid {uuid.uuid4()}))\n'
            f'(instances (project {_text(self.name)} (path "/{self.root}" (reference "{ref}") (unit 1)))))\n'
            f"(global_label {_text(self.wires[wire])} (shape passive) (at {x:.2f} {y:.2f} 270) "
            f"(effects (font (size 1.27 1.27)) (justify right)) (uuid {uuid.uuid4()}))"
        )


def _lines(*lines: tuple[tuple[float, float], ...], filled: bool = False) -> str:
    fill = "outline" if filled else "none"
    return "\n".join(
        f"(polyline (pts {' '.join(f'(xy {x} {y})' for x, y in points)}) (stroke (width 0.254) (type default)) "
        f"(fill (type {fill})))"
        for points in lines
    )


def _round(radius: float) -> str:
    return (
        f"(circle (center 0 0) (radius {radius}) (stroke (width 0.254) (type default)) (fill (type background)))\n"
        + _lines(((-5.08, 0), (-radius, 0)), ((radius, 0), (5.08, 0)))
    )


def _mark(said: str, x: float, y: float) -> str:
    return f'(text "{said}" (at {x} {y} 0) (effects (font (size 1.27 1.27))))'


_ENDS = (((-5.08, 0), (-1.27, 0)), ((1.27, 0), (5.08, 0)))
_DIODE = "\n".join([
    _lines(((-1.27, 1.27), (-1.27, -1.27), (1.27, 0), (-1.27, 1.27)), filled = True),
    _lines(((1.27, 1.27), (1.27, -1.27)), *_ENDS),
])  # fmt: skip
_PLUS = _mark("+", -3.81, 1.27)
# What has two wires is drawn as in every schematic, the first pin on the left.
_DRAWN = {
    "resistor": "(rectangle (start -2.54 1.016) (end 2.54 -1.016) (stroke (width 0.254) (type default)) "
    "(fill (type background)))\n" + _lines(((-5.08, 0), (-2.54, 0)), ((2.54, 0), (5.08, 0))),
    "capacitor": _lines(((-0.635, 1.905), (-0.635, -1.905)), ((0.635, 1.905), (0.635, -1.905)),
                        ((-5.08, 0), (-0.635, 0)), ((0.635, 0), (5.08, 0))),
    "diode": _DIODE,
    "led": _DIODE + "\n" + _lines(((0, 1.6), (1.4, 3)), ((0.7, 3), (1.4, 3), (1.4, 2.3)),
                                  ((1.4, 1.6), (2.8, 3)), ((2.1, 3), (2.8, 3), (2.8, 2.3))),
    "button": _lines(((-5.08, 0), (-1.9, 0)), ((1.9, 0), (5.08, 0)), ((-1.9, 0), (1.7, 1.7)),
                     ((1.9, 0.4), (1.9, -0.4))),
    "supply": _lines(((-0.635, 2.54), (-0.635, -2.54)), ((0.635, 1.27), (0.635, -1.27)),
                     ((-5.08, 0), (-0.635, 0)), ((0.635, 0), (5.08, 0))) + "\n" + _PLUS,
    "motor": _round(2.54) + "\n" + _mark("M", 0, 0) + "\n" + _PLUS,
    "lamp": _round(2.54) + "\n" + _lines(((-1.8, 1.8), (1.8, -1.8)), ((-1.8, -1.8), (1.8, 1.8))) + "\n" + _PLUS,
}  # fmt: skip
_FONT = "(effects (font (size 1.27 1.27)))"
_HIDDEN = "(effects (font (size 1.27 1.27)) hide)"


def _properties(
    ref,
    value,
    x,
    y_ref,
    y_value,
    ref_hidden: bool = False,
) -> str:
    return "\n".join([
        f'(property "Reference" {_text(ref)} (at {x:.2f} {y_ref:.2f} 0) {_HIDDEN if ref_hidden else _FONT})',
        f'(property "Value" {_text(value)} (at {x:.2f} {y_value:.2f} 0) {_FONT})',
        f'(property "Footprint" "" (at {x:.2f} {y_ref:.2f} 0) {_HIDDEN})',
        f'(property "Datasheet" "" (at {x:.2f} {y_ref:.2f} 0) {_HIDDEN})',
    ])  # fmt: skip


_FLAG = (
    '(symbol "ganjalf:PWR_FLAG" (power) (pin_numbers hide) (pin_names (offset 0) hide) (in_bom no) (on_board no)\n'
    + _properties("#FLG", "PWR_FLAG", 0, _GRID, _GRID, ref_hidden = True)
    + '\n(symbol "PWR_FLAG_0_1" (polyline (pts (xy 0 0) (xy 0 1.27) (xy -1.016 1.905) (xy 0 2.54) (xy 1.016 1.905) '
    "(xy 0 1.27)) (stroke (width 0) (type default)) (fill (type none))))\n"
    f'(symbol "PWR_FLAG_1_1" (pin power_out line (at 0 0 90) (length 0) (name "pwr" {_FONT}) (number "1" {_FONT}))))'
)


def parts_list(sheet: Sheet) -> str:
    out = io.StringIO()
    rows = csv.writer(out)
    rows.writerow(["ref", "part", "quantity"])
    for part in sheet.parts:
        rows.writerow([sheet.refs[part["ref"]], what_it_is(part), 1])
    return out.getvalue()


# --- KiCad ------------------------------------------------------------------------------------------


def _call(
    arguments: list[str],
    workdir: str,
    cancel_event = None,
) -> tuple[int, str]:
    program, folders = programs.need(CLI, "KiCad")
    # It stops at once where HOME is empty.
    argv = ["/usr/bin/env", f"HOME={workdir}/.ganjalf/apps/{APP}", program, *arguments]
    return programs.run(
        argv, workdir, app = APP, read_only = folders, seconds = _SECONDS, cancel_event = cancel_event
    )


def version(workdir: str, cancel_event = None) -> Optional[str]:
    """The version of the KiCad that is here, None where there is none or it cannot check a schematic."""
    if programs.find(CLI) is None:
        return None
    _, said = _call(["version"], workdir, cancel_event)
    found = re.search(r"^(\d+)\.\d+[\w.\-]*", said.strip(), re.MULTILINE)
    return found.group(0) if found and int(found.group(1)) >= _OLDEST else None


def netlist(text: str) -> dict[str, set[tuple[str, str]]]:
    """The wires in a netlist KiCad wrote: name, and the (part, pin) it joins."""
    nets: dict[str, set[tuple[str, str]]] = {}
    for block in re.split(r"\(net\b(?=\s*\(code)", text)[1:]:
        name = re.search(r'\(name\s+"((?:[^"\\]|\\.)*)"\)', block)
        if name:
            nets[name.group(1)] = set(
                re.findall(r'\(node\s*\(ref\s+"([^"]*)"\)\s*\(pin\s+"([^"]*)"\)', block)
            )
    return nets


def violations(report: str) -> tuple[list[str], list[str]]:
    """(errors, warnings) of a report of KiCad, in its words, with the pins or the parts they are about."""
    try:
        read = json.loads(report)
    except ValueError:
        raise EngineeringError("KiCad left no report that can be read") from None
    found: list[dict] = list(read.get("violations") or [])
    for sheet in read.get("sheets") or []:
        found += sheet.get("violations") or []
    found += read.get("unconnected_items") or []
    found += read.get("schematic_parity") or []
    errors, warnings = [], []
    for one in found:
        if one.get("excluded"):
            continue
        where = "; ".join(str(item.get("description")) for item in (one.get("items") or [])[:4])
        said = f"{one.get('description')}{f' ({where})' if where else ''}"[:400]
        if one.get("severity") == "error":
            errors.append(said)
        elif one.get("type") not in _OF_THE_FILE:
            warnings.append(said)
    return errors, warnings


def make(
    kept: Path,
    workdir: str,
    parts: list[dict],
    outputs: list[str],
    fed: set[str],
    cancel_event = None,
) -> dict:
    """The schematic of these parts in the folder ``kept``, checked by KiCad where there is one."""
    sheet = Sheet(kept.name, parts, outputs, fed)
    programs.remove(kept, "*.kicad_sch", "*.pdf", "parts.csv")
    programs.write(kept / f"{kept.name}.kicad_sch", sheet.draw())
    programs.write(kept / "parts.csv", parts_list(sheet))
    files = [f"{kept.name}.kicad_sch", "parts.csv"]
    answer: dict = {"files": files}
    renamed = {ref: name for ref, name in sheet.refs.items() if ref != name}
    if renamed:
        answer["called_in_the_drawing"] = renamed
    there = version(workdir, cancel_event)
    if there is None:
        answer["kicad"] = (
            "the schematic was not checked by KiCad (ERC): KiCad 8 or newer is not installed on this computer; its "
            "owner can install it (on Fedora and Nobara: sudo dnf install kicad). The file opens in KiCad anywhere"
        )
        return answer
    source = str(kept / f"{kept.name}.kicad_sch")
    report, wires = kept / "erc.json", kept / "netlist.net"
    try:
        for output, arguments in (
            (report, ["sch", "erc", "--format", "json", "--severity-all"]),
            (wires, ["sch", "export", "netlist"]),
            (kept / f"{kept.name}.pdf", ["sch", "export", "pdf"]),
        ):
            code, said = _call([*arguments, "-o", str(output), source], workdir, cancel_event)
            if code or not output.is_file():
                raise EngineeringError(f"KiCad could not read the drawing: {said.strip()[-300:]}")
        errors, warnings = violations(programs.read_text(report) or "")
        back = netlist(programs.read_text(wires) or "")
    finally:
        programs.remove(kept, "erc.json", "netlist.net")
    strange = sorted(_differ(back, sheet.nodes()))
    if strange:
        programs.remove(kept, "*.kicad_sch", "*.pdf", "parts.csv")
        raise EngineeringError(
            f"the drawing has not the wires that were checked: {', '.join(strange)[:300]}"
        )
    files.insert(1, f"{kept.name}.pdf")
    answer["kicad"] = {
        "version": there,
        "erc_errors": errors[:12],
        "erc_warnings": warnings[:8],
        "wires_read_back": "the same that were checked",
    }
    return answer


def _differ(one: dict, two: dict) -> set[str]:
    return {name for name in {*one, *two} if one.get(name) != two.get(name)}
