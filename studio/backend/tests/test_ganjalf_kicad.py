# SPDX-License-Identifier: AGPL-3.0-only
"""The schematic given to the user is drawn from the wires that were checked, and KiCad has to read the same ones back."""

import json
import re
import zipfile
from pathlib import Path

import pytest

from core.engineering import kicad, programs, schematic, service, wiring

from .test_ganjalf_wiring import PUMP, RIGHT, SUPPLY, board, relay

DRIP = [
    {**SUPPLY, "ref": "BATT"},
    {"ref": "SW1", "type": "switch", "pins": {"1": "12V", "2": "12V acceso"}},
    {
        "ref": "U1",
        "type": "board",
        "pins": {"VIN": "12V acceso", "GND": "GND", "5V": "5V", "D7": "r1"},
    },
    relay("K1", "r1", COM = "12V acceso", NO = "p"),
    PUMP,
]


def parts(given):
    read, wrong = wiring._read(given)
    return read, wiring._outputs(read)[0], set(wiring.Circuit(read).node)


class Fake:
    """KiCad as it answers: the wires it reads back are those of the file, unless told otherwise."""

    def __init__(
        self,
        monkeypatch,
        said = "9.0.3",
    ):
        self.errors, self.change, self.said, self.calls = [], None, said, []
        monkeypatch.setattr(schematic, "_call", self.call)
        monkeypatch.setattr(programs, "find", lambda name: (name, ()))

    def call(
        self,
        arguments,
        workdir,
        cancel_event = None,
    ):
        self.calls.append(arguments)
        if arguments == ["version"]:
            return 0, self.said + "\n"
        out, text = Path(arguments[arguments.index("-o") + 1]), Path(arguments[-1]).read_text()
        if arguments[1] in ("erc", "drc"):
            items = [{"description": "Pin 4"}, {"description": "Pin 5"}]
            found = [
                {"description": e, "severity": "error", "type": "x", "items": items}
                for e in self.errors
            ]
            found.append(
                {
                    "description": "no library",
                    "severity": "warning",
                    "type": "lib_symbol_issues",
                    "items": [],
                }
            )
            out.write_text(
                json.dumps(
                    {"sheets": [{"violations": found}]}
                    if arguments[1] == "erc"
                    else {"violations": found}
                )
            )
        elif arguments[2] == "netlist":
            nets = _nets(text)
            if self.change:
                self.change(nets)
            out.write_text("(export (nets " + "".join(
                f'(net (code "{i}") (name "{w}") (class "Default")'
                + "".join(f'(node (ref "{r}") (pin "{n}") (pintype "passive"))' for r, n in pins) + ")"
                for i, (w, pins) in enumerate(nets.items())) + "))")  # fmt: skip
        elif arguments[2] in ("gerbers", "drill"):
            names = (
                ("b-F_Cu.gtl", "b-B_Cu.gbl", "b-Edge_Cuts.gm1")
                if arguments[2] == "gerbers"
                else ("b.drl",)
            )
            for name in names:
                (out / name).write_text("x")
        else:
            out.write_text("Refs,Value\nR1,220\n")
        return 0, ""


def _tree(text):
    """The file as lists of lists."""
    stack = [[]]
    for quoted, sign, word in re.findall(r'"((?:[^"\\]|\\.)*)"|([()])|([^\s()"]+)', text):
        if sign == "(":
            stack.append([])
        elif sign == ")":
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(word or quoted)
    assert len(stack) == 1
    return stack[0][0]


def _all(node, name):
    return [one for one in node if isinstance(one, list) and one and one[0] == name]


def _one(node, name):
    return _all(node, name)[0]


def _nets(text):
    """wire: its (part, pin number), read from where the pins, the wires and the names are on the sheet."""

    def place(node, name = "at"):
        return tuple(round(float(n), 2) for n in _one(node, name)[1:3])

    sheet = _tree(text)
    names = {place(label): label[1] for label in _all(sheet, "global_label")}
    ends = {}
    for wire in _all(sheet, "wire"):
        near, far = (
            tuple(round(float(n), 2) for n in xy[1:]) for xy in _all(_one(wire, "pts"), "xy")
        )
        ends[near] = far
    pins = {
        symbol[1]: [
            (place(pin), _one(pin, "number")[1])
            for unit in _all(symbol, "symbol")
            for pin in _all(unit, "pin")
        ]
        for symbol in _all(_one(sheet, "lib_symbols"), "symbol")
    }
    nets = {}
    for part in _all(sheet, "symbol"):
        lib, (x, y) = _one(part, "lib_id")[1], place(part)
        for (px, py), number in pins[lib] if lib != "ganjalf:PWR_FLAG" else ():
            wire = names[ends[round(x + px, 2), round(y - py, 2)]]
            nets.setdefault(wire, set()).add((lib.split(":")[1], number))
    return nets


@pytest.fixture
def check(tmp_path):
    def run(given, **more):
        return programs.guarded(
            lambda: wiring.simulate({"name": "t", "parts": given, **more}, str(tmp_path))
        )

    run.folder = tmp_path
    return run


@pytest.mark.parametrize("given", [RIGHT, DRIP])
def test_the_sheet_has_the_wires_that_were_checked(given):
    read, outputs, fed = parts(given)
    sheet = schematic.Sheet("t", read, outputs, fed)
    assert _nets(sheet.draw()) == sheet.nodes()


def test_names_kicad_would_read_otherwise():
    used = set()
    assert schematic._name("12V acceso", used) == "12V_acceso"
    assert schematic._name("12V acceso", used) == "12V_acceso.2"
    refs = set()
    named = [schematic._name(ref, refs, True) for ref in ("BATT", "SERVO 1", "1", "batt1")]
    assert named == ["BATT1", "SERVO_1", "X1", "batt1_2"]


def test_only_a_wire_fed_through_a_contact_is_told_to_be_fed():
    read, outputs, fed = parts(DRIP)
    assert schematic.Sheet("t", read, outputs, fed)._flags() == ["12V acceso"]
    assert schematic.Sheet("t", read, outputs, set())._flags() == []


def test_without_kicad_the_file_is_given_and_said_unchecked(check, monkeypatch):
    monkeypatch.setattr(programs, "find", lambda name: None)
    said = check(RIGHT)
    assert said["ok"] and "not checked by KiCad" in said["kicad"]
    assert said["files"] == [
        "wiring/t/wiring.json",
        "wiring/t/t.png",
        "wiring/t/t.kicad_sch",
        "wiring/t/parts.csv",
    ]
    assert (check.folder / "wiring/t/parts.csv").read_text().splitlines()[
        1
    ] == "B1,supply 12 V 2 A,1"


@pytest.mark.parametrize(
    "said, good", [("7.0.11", None), ("8.0.8", "8.0.8"), ("10.0.1-1.fc43", "10.0.1-1.fc43")]
)
def test_a_kicad_that_cannot_check_is_none(monkeypatch, tmp_path, said, good):
    Fake(monkeypatch, said)
    assert schematic.version(str(tmp_path)) == good


def test_what_the_rules_refuse_is_wrong(check, monkeypatch):
    kicad9 = Fake(monkeypatch)
    said = check(DRIP)
    assert said["ok"] and said["kicad"]["erc_errors"] == said["kicad"]["erc_warnings"] == []
    assert "wiring/t/t.pdf" in said["files"] and said["called_in_the_drawing"] == {"BATT": "BATT1"}
    kicad9.errors = ["Pins of type Output and Output are connected"]
    said = check(DRIP)
    assert not said["ok"]
    assert said["wrong"] == [
        "KiCad (ERC): Pins of type Output and Output are connected (Pin 4; Pin 5)"
    ]


def test_a_drawing_with_other_wires_is_not_given(check, monkeypatch):
    Fake(monkeypatch).change = lambda nets: nets.pop("GND")
    said = check(DRIP)
    assert "has not the wires that were checked: GND" in said["kicad"]
    # The picture is of the checked wires themselves: it does not come from KiCad.
    assert said["files"] == ["wiring/t/wiring.json", "wiring/t/t.png"]
    assert {p.name for p in (check.folder / "wiring/t").iterdir()} == {"wiring.json", "t.png"}


def test_a_wrong_wiring_leaves_no_older_drawing(check, monkeypatch):
    monkeypatch.setattr(programs, "find", lambda name: None)
    assert check(RIGHT)["ok"]
    assert not check([SUPPLY, board(D7 = "r1"), PUMP])["ok"]
    assert [p.name for p in (check.folder / "wiring/t").iterdir()] == ["wiring.json"]


BOARD = '(kicad_pcb\n(layers\n(0 "F.Cu" signal)\n(31 "B.Cu" signal)\n(44 "Edge.Cuts" user)\n(49 "F.Fab" user)\n))'


def test_a_board_is_made_only_if_the_rules_allow_it(tmp_path, monkeypatch):
    fake = Fake(monkeypatch)
    (tmp_path / "p").mkdir()
    (tmp_path / "p/b.kicad_pcb").write_text(BOARD)
    ask = {"file": "p/b.kicad_pcb", "manufacture": True}
    fake.errors = ["Missing connection between items"]
    said = kicad.simulate(ask, str(tmp_path))
    assert not said["ok"] and said["files"] == [] and "correct the errors" in said["not_made"]
    fake.errors = []
    said = kicad.simulate(ask, str(tmp_path))
    assert said["ok"] and said["files"] == ["kicad/b/b-gerbers.zip"]
    assert ["F.Cu,B.Cu,Edge.Cuts"] == [c[4] for c in fake.calls if "gerbers" in c]
    with zipfile.ZipFile(tmp_path / said["files"][0]) as archive:
        assert "b.drl" in archive.namelist()
    # Nothing of the copy stays, and the user's folder is as it was.
    assert [p.name for p in (tmp_path / "kicad/b").iterdir()] == ["b-gerbers.zip"]
    assert [p.name for p in (tmp_path / "p").iterdir()] == ["b.kicad_pcb"]


def test_only_a_file_of_the_chat(tmp_path, monkeypatch):
    Fake(monkeypatch)
    outside = tmp_path / "other"
    outside.mkdir()
    (outside / "s.kicad_sch").write_text("(kicad_sch)")
    chat = tmp_path / "chat"
    chat.mkdir()
    (chat / "link.kicad_sch").symlink_to(outside / "s.kicad_sch")
    for given in (
        "../other/s.kicad_sch",
        "link.kicad_sch",
        str(outside / "s.kicad_sch"),
        "",
        "nope.kicad_sch",
    ):
        with pytest.raises(programs.EngineeringError, match = "there is no file"):
            kicad.simulate({"file": given}, str(chat))


def test_without_kicad_it_says_how_to_have_it(tmp_path, monkeypatch):
    monkeypatch.setattr(programs, "find", lambda name: None)
    (tmp_path / "s.kicad_sch").write_text("(kicad_sch)")
    with pytest.raises(
        programs.EngineeringError, match = r"KiCad is not installed.*dnf install kicad\)"
    ):
        kicad.simulate({"file": "s.kicad_sch"}, str(tmp_path))


def test_an_unreadable_report_is_no_pass():
    with pytest.raises(programs.EngineeringError):
        schematic.violations("")


@pytest.mark.parametrize(
    "said, offered",
    [("controlla questo schema KiCad", True), ("mi fai i gerber?", True), ("passa l'ERC?", True),
     ("cerca una ricetta per la mercedes", False), ("che tempo fa domani", False)],
)  # fmt: skip
def test_when_it_is_offered(tmp_path, said, offered):
    names = [
        t["function"]["name"] for t in service.offered(lambda test: bool(test(said)), str(tmp_path))
    ]
    assert ("check_kicad" in names) is offered


def test_it_asks_nothing():
    from core.inference.tools import is_high_risk_tool_call
    assert not is_high_risk_tool_call("check_kicad", {"file": "a.kicad_sch"})


def test_the_real_kicad(check):
    if schematic.version(str(check.folder)) is None:
        pytest.skip("KiCad 8 or newer is not here")
    for given in (RIGHT, DRIP):
        said = check(given)
        assert said["ok"] and said["kicad"]["wires_read_back"]
    said = kicad.simulate({"file": "wiring/t/t.kicad_sch"}, str(check.folder))
    assert said["ok"] and said["wires"]["p"] == "K1.5 — M1.1"
