# SPDX-License-Identifier: AGPL-3.0-only
"""The wires were right and the drawing of them, made by the model with dashes and arrows, was a short circuit. The picture
comes from the checked wires, and an answer that draws its own is told so, once."""

import json
import sys
from pathlib import Path

import pytest

from core.engineering import connections, wiring
from core.inference import hand_drawing

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARTS = [
    {"ref": "B1", "type": "supply", "label": "alimentatore", "volts": 12, "amps": 3, "pins": {"+": "12V", "-": "GND"}},
    {"ref": "U1", "type": "board", "pullups": ["D2"], "pins": {"VIN": "12V", "GND": "GND", "5V": "5V", "D2": "up", "D8": "go"}},
    {"ref": "K1", "type": "relay_module", "active": "LOW", "label": "modulo relè",
     "pins": {"VCC": "5V", "GND": "GND", "IN": "go", "COM": "12V", "NO": "fed"}},
    {"ref": "P1", "type": "pump", "label": "pompa", "volts": 12, "amps": 1.5, "pins": {"+": "fed", "-": "GND"}},
    {"ref": "S1", "type": "button", "label": "galleggiante", "pins": {"1": "up", "2": "GND"}},
]  # fmt: skip
WET = [
    {"name": "acqua", "pins": {"D8": "LOW"}, "expect": {"P1": "on"}},
    {"name": "asciutto", "pins": {"D8": "HIGH"}, "expect": {"P1": "off"}},
]
# As it came: under "exactly these, verified", the minus of the supply goes to the contact of the relay.
DRAWN = """## Schema (esattamente questi, verificati)

```
ALIMENTATORE 12 V                  ARDUINO UNO
 +12V ──┬───────────► VIN (jack)
        └───────────► COM  relè ─┤ D8 ◄── IN
 GND  ──┬───────────► NO ──► Pompa (+)
        ├───────────► GND (Arduino)
        └───────────► GND (relè)
```
"""


def _check(tmp_path, **more):
    return wiring.simulate(
        {"name": "cantina", "parts": PARTS, "states": WET, **more}, str(tmp_path)
    )


def _messages(said):
    return [
        {"role": "user", "content": "x"},
        {"role": "tool", "content": json.dumps(said, ensure_ascii = False)},
    ]


def test_the_picture_joins_what_was_checked_and_nothing_else(tmp_path):
    from PIL import Image

    said = _check(tmp_path)
    assert said["ok"] and said["picture"] in said["files"]
    parts, _ = wiring._read(PARTS)
    joints = connections.picture(parts, tmp_path / "again.png")
    numbers = {wire: i for i, (wire, _) in enumerate(connections.wires(parts), 1)}
    assert {(n, ref, pin) for n, ref, pin, _, _ in joints} == {
        (numbers[wire], p["ref"], pin) for p in PARTS for pin, wire in p["pins"].items()
    }
    sheet = Image.open(tmp_path / "again.png").convert("RGB")
    assert sheet.tobytes() == Image.open(tmp_path / said["picture"]).convert("RGB").tobytes()
    dots = {(x, y) for *_, x, y in joints}
    for x in {x for x, _ in dots}:
        for y in {
            y for _, y in dots
        }:  # a dot where they are joined, a plain crossing everywhere else
            assert (sheet.getpixel((x + 4, y + 5)) != (255, 255, 255)) is ((x, y) in dots)


def test_the_list_has_the_numbers_of_the_picture_and_the_words_of_the_user(tmp_path):
    rows = _check(tmp_path)["table"].splitlines()
    assert rows[2] == (
        "| 1 | 12V | alimentatore 12 V 3 A (B1) **+** — board (U1) **VIN** — modulo relè (K1) **COM** |"
    )
    assert "| fed | modulo relè (K1) **NO** — pompa 12 V 1.5 A (P1) **+** |" in rows[-1]


def test_wires_that_are_wrong_leave_no_picture(tmp_path):
    kept = tmp_path / _check(tmp_path)["picture"]
    assert kept.is_file()
    short = [p if p["ref"] != "K1" else {**p, "pins": {**p["pins"], "NO": "GND"}} for p in PARTS]
    said = _check(tmp_path, parts = short)
    assert not said["ok"] and "picture" not in said and "table" not in said and not kept.exists()


def test_a_state_that_says_only_what_is_read_is_told_what_is_missing(tmp_path):
    said = _check(
        tmp_path, states = [{"name": "acqua", "pins": {"D2": "LOW"}, "expect": {"P1": "on"}}]
    )
    assert said["states"][0]["failed"][0] == "P1 is off, and should be on"
    assert "no level was given for D8" in said["states"][0]["failed"][1]


@pytest.mark.parametrize(
    "part, said",
    [
        ({"type": "supply", "label": "Alimentatore 12 V", "volts": 12, "amps": 2}, "Alimentatore 12 V 2 A"),
        ({"type": "resistor", "label": "Resistenza 10k", "ohms": 10_000}, "Resistenza 10k"),
        ({"type": "resistor", "ohms": 2200}, "resistor 2.2 kΩ"),
        ({"type": "module", "label": "Sensore HC-SR501", "amps": 0.07}, "Sensore HC-SR501 70 mA"),
    ],
)  # fmt: skip
def test_a_size_in_the_users_own_name_is_not_said_twice(part, said):
    assert connections.what_it_is(part) == said


def test_letters_the_font_has_not_are_not_drawn_as_boxes():
    part = {"ref": "P1", "type": "motor", "called": "pump", "label": "水泵", "volts": 12}
    assert (
        connections.title(part) == "水泵 12 V (P1)"
        and connections._written(part) == "pump 12 V (P1)"
    )


MERMAID = "```mermaid\ngraph LR\n A[Arduino D8] --> B[relay IN]\n C[12V] --> D[COM]\n```\n"


@pytest.mark.parametrize("answer", [DRAWN, MERMAID, DRAWN.replace("```\nALI", "```text\nALI")])
def test_a_drawing_beside_the_checked_one_is_seen(tmp_path, answer):
    said = _check(tmp_path)
    assert hand_drawing.find(answer, _messages(said)) == "wiring/cantina/cantina.png"
    assert "wiring/cantina/cantina.png" in hand_drawing.note(said["picture"])
    assert hand_drawing.find(answer, []) is None  # nothing was checked: nothing better to show


TREE = """```
firmware/
├── pump/
│   ├── src/main.cpp   (D8, D2, GND, VIN)
│   └── firmware.hex
└── wiring.json
```
"""
CODE = "```cpp\n// D8 ──► IN\n// GND ──► GND\n// 5V ──► VCC\n// 12V ──► COM\nvoid setup() {}\n```\n"
LIST = "```\nD8 -> IN\nGND -> GND\n5V -> VCC\n```\n"
TABLE = "| filo | da | a |\n|---|---|---|\n| 1 | GND | COM |\n| 2 | D8 | IN |\n"


@pytest.mark.parametrize("answer", [TREE, CODE, LIST, TABLE, "![](wiring/cantina/cantina.png)", ""])
def test_what_is_no_drawing_is_left_alone(tmp_path, answer):
    assert hand_drawing.find(answer, _messages(_check(tmp_path))) is None


def test_the_model_is_told_once(monkeypatch, tmp_path):
    from test_ganjalf_code_slips import _backend
    from test_ganjalf_thought_loops import _shown
    from test_length_truncated_reasoning_continuation import _run

    again = "Non seguire il disegno di sopra.\n\n![](wiring/cantina/cantina.png)\n"
    payloads: list[dict] = []
    monkeypatch.setattr(hand_drawing, "_checked", lambda messages: "wiring/cantina/cantina.png")
    events = _run(_backend(monkeypatch, [DRAWN, again], payloads), thread_id = "t")
    assert len(payloads) == 2 and "short circuit" in payloads[1]["messages"][-1]["content"]
    assert _shown(events) == DRAWN + again
    payloads.clear()
    _run(_backend(monkeypatch, [DRAWN, DRAWN], payloads), thread_id = "t")
    assert len(payloads) == 2
