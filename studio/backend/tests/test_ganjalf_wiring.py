# SPDX-License-Identifier: AGPL-3.0-only
"""Three devices were drawn with confidence and could not work: a window whose motor had +12 V on both wires, a
pump whose relay had no supply, a henhouse whose board nobody powered. Here the current is followed."""

import json

import pytest

from core.engineering import programs, service, wiring

SUPPLY = {"ref": "B1", "type": "supply", "volts": 12, "amps": 2, "pins": {"+": "12V", "-": "GND"}}
MOTOR = {"ref": "M1", "type": "motor", "volts": 12, "amps": 0.5, "pins": {"+": "m1", "-": "m2"}}
PUMP = {**MOTOR, "type": "pump", "pins": {"+": "p", "-": "GND"}}


def board(**pins):
    return {"ref": "U1", "type": "board", "pins": {"VIN": "12V", "GND": "GND", "5V": "5V", **pins}}


def relay(ref, wire, **pins):
    own = {"VCC": "5V", "GND": "GND", "IN": wire, **pins}
    return {"ref": ref, "type": "relay module", "active": "LOW", "pins": own}


def window(first, second):
    """Two relays that turn a motor one way and the other."""
    return [
        SUPPLY,
        board(D7 = "r1", D8 = "r2"),
        relay("K1", "r1", **first),
        relay("K2", "r2", **second),
        MOTOR,
    ]


RIGHT = window({"COM": "m1", "NO": "12V", "NC": "GND"}, {"COM": "m2", "NO": "12V", "NC": "GND"})


@pytest.fixture
def check(tmp_path):
    def run(parts, **more):
        return programs.guarded(
            lambda: wiring.simulate({"name": "t", "parts": parts, **more}, str(tmp_path))
        )

    run.folder = tmp_path
    return run


def test_a_motor_with_the_same_voltage_on_both_wires_never_runs(check):
    said = check(window({"COM": "12V", "NO": "m1"}, {"COM": "12V", "NO": "m2"}))
    assert not said["ok"] and said["wrong"] == [
        "M1 NEVER RUNS, in any state of the pins and of the buttons"
    ]


def test_the_same_motor_well_wired_goes_both_ways(check):
    states = [
        {"name": "opens", "pins": {"D7": "LOW", "D8": "HIGH"}, "expect": {"M1": "forward"}},
        {"name": "closes", "pins": {"D7": "HIGH", "D8": "LOW"}, "expect": {"M1": "reverse"}},
        {"name": "rests", "pins": {"7": "HIGH", "8": "HIGH"}, "expect": {"M1": "off"}},
    ]
    said = check(RIGHT, states = states)
    assert said["ok"] and [s["passed"] for s in said["states"]] == [True] * 3
    assert said["loads"]["M1"]["forward"] == ["D7 LOW, D8 HIGH"]
    assert said["wires"]["m1"] == "K1.COM — M1.+"
    kept = json.loads((check.folder / said["files"][0]).read_text())
    assert kept["states"] == states and kept["parts"] == RIGHT
    wrong = check(RIGHT, states = [{**states[0], "expect": {"M1": "reverse"}}])
    assert not wrong["ok"] and "M1 is forward, and should be reverse" in str(wrong["states"])


def test_a_relay_without_its_supply_is_said_and_moves_nothing(check):
    lame = relay("K1", "r1", COM = "12V", NO = "p")
    del lame["pins"]["VCC"]
    said = check([SUPPLY, board(D7 = "r1"), lame, PUMP])
    assert "K1 (relay module): nothing is connected to VCC" in said["wrong"]
    assert any(w.startswith("M1 NEVER RUNS") for w in said["wrong"])


def test_a_board_nobody_powers_is_said_and_moves_nothing(check):
    alone = board(D7 = "r1")
    del alone["pins"]["VIN"]
    parts = [SUPPLY, alone, relay("K1", "r1", COM = "12V", NO = "p"), PUMP]
    said = check(parts)
    assert said["wrong"][0].startswith("U1 has no supply")
    assert any(w.startswith("M1 NEVER RUNS") for w in said["wrong"])
    # From a USB socket, or with 5 V on its 5V pin, it works.
    assert check([SUPPLY, {**alone, "usb": True}, *parts[2:]])["ok"]
    five = {
        "ref": "V1",
        "type": "buck",
        "volts": 5,
        "amps": 2,
        "pins": {"IN": "12V", "GND": "GND", "OUT": "5V"},
    }
    assert check([*parts, five])["ok"]


def test_a_short_is_seen_in_the_state_that_makes_it(check):
    said = check(
        window({"COM": "m1", "NO": "12V", "NC": "GND"}, {"COM": "GND", "NO": "12V", "NC": "m2"})
    )
    assert any(w.startswith("SHORT across B1, with D7 LOW, D8 LOW") for w in said["wrong"])


def test_a_resistor_given_as_two_wires_is_understood_and_a_diode_is_not():
    """Seen live: a whole check lost for three resistors. Which end of a diode is which has to be said."""
    given = [SUPPLY, {"ref": "R1", "type": "resistor", "ohms": 100, "pins": ["12V", "GND"]}]
    assert wiring._read(given)[0][1]["pins"] == {"1": "12V", "2": "GND"}
    for pins, kind in ((["12V", "GND"], "diode"), (["12V"], "resistor"), (["a", "b", "c"], "ldr")):
        with pytest.raises(programs.EngineeringError):
            wiring._read([{"ref": "X1", "type": kind, "pins": pins}])


@pytest.mark.parametrize(
    "ohms, wrong",
    [
        (None, "D1 gets more than it bears"),
        (100, "U1 pin D9 gives 2"),
        (220, None),
        (1_000_000, "D1 NEVER"),
    ],
)
def test_a_led_wants_its_resistor(check, ohms, wrong):
    pins = {"GND": "GND", "D9": "a" if ohms else "b"}
    parts = [
        {"ref": "U1", "type": "arduino", "usb": True, "pins": pins},
        {"ref": "D1", "type": "led", "pins": {"anode": "b", "cathode": "GND"}},
    ]
    if ohms:
        parts.append({"ref": "R1", "type": "resistor", "ohms": ohms, "pins": {"1": "a", "2": "b"}})
    said = check(parts)
    assert said["ok"] is (wrong is None), said["wrong"]
    assert wrong is None or any(w.startswith(wrong) for w in said["wrong"])


def test_transistors_drivers_and_what_they_need(check):
    fan = {**MOTOR, "ref": "M1", "type": "fan", "pins": {"+": "12V", "-": "d"}}
    gate = {
        "ref": "Q1",
        "type": "mosfet",
        "gate_volts": 4.5,
        "pins": {"G": "g", "D": "d", "S": "GND"},
    }
    said = check([SUPPLY, board(D5 = "g"), gate, fan])
    assert said["ok"] and said["loads"]["M1"] == {"off": ["D5 LOW"], "forward": ["D5 HIGH"]}
    assert "no diode across it" in said["advice"][0]
    diode = {"ref": "D1", "type": "diode", "pins": {"+": "d", "-": "12V"}}
    assert "advice" not in check([SUPPLY, board(D5 = "g"), gate, fan, diode])
    turned = {**diode, "pins": {"+": "12V", "-": "d"}}
    assert any(
        "SHORT" in w or "gives" in w
        for w in check([SUPPLY, board(D5 = "g"), gate, fan, turned])["wrong"]
    )
    driver = {
        "ref": "A1", "type": "motor driver",
        "pins": {"VM": "12V", "GND": "GND", "IN1": "a", "IN2": "b", "OUT1": "m1", "OUT2": "m2"},
    }  # fmt: skip
    assert set(check([SUPPLY, board(D5 = "a", D6 = "b"), driver, MOTOR])["loads"]["M1"]) == {
        "off", "forward", "reverse",
    }  # fmt: skip


def test_a_button_held_by_nothing_and_a_wire_to_nowhere(check):
    button = {"ref": "S1", "type": "button", "pins": {"1": "b", "2": "GND"}}
    parts = [
        SUPPLY,
        board(D7 = "r1", D2 = "b", D4 = "x"),
        relay("K1", "r1", COM = "12V", NO = "p"),
        PUMP,
        button,
    ]
    said = check(parts)
    assert said["wrong"] == ["the wire 'x' goes only to U1.D4: nothing at its other end"]
    assert "D2 is held by nothing while S1 is open" in said["advice"][0]


def test_the_wires_and_the_program_are_about_the_same_pins(check):
    parts = [SUPPLY, board(D7 = "r1", A0 = "s"), relay("K1", "r1", COM = "12V", NO = "p"), PUMP,
             {"ref": "X1", "type": "sensor", "pins": {"VCC": "5V", "GND": "GND", "OUT": "s"}}]  # fmt: skip
    assert check(parts)["ok"]
    assert "no simulated program" in str(check(parts, firmware = "pump")["wrong"])
    place = check.folder / "firmware" / "pump"
    place.mkdir(parents = True, exist_ok = True)
    (place / "pins.json").write_text(json.dumps({"drives": ["D7"], "reads": ["A0"], "i2c": []}))
    assert check(parts, firmware = "pump")["ok"]
    (place / "pins.json").write_text(json.dumps({"drives": ["D8"], "reads": ["A1"], "i2c": []}))
    assert check(parts, firmware = "pump")["wrong"] == [
        "the program drives D8, and nothing is wired to it",
        "the program reads A1, and nothing is wired to it",
        "D7 is wired to be driven, and the program never drives it",
        "A0 is wired, and the program never uses it",
    ]


@pytest.mark.parametrize(
    "parts, said",
    [
        ([], "parts is a list"),
        ([{"ref": "a", "type": "motor"}], "a ref, a type and its pins"),
        ([{"ref": "a", "type": "spaceship", "pins": {}}], "type is one of"),
        ([SUPPLY, SUPPLY], "a ref of its own"),
        ([{**MOTOR, "pins": {"left": "a"}}], "has the pins +, -"),
        ([{**SUPPLY, "volts": "a lot"}], "volts is a number"),
    ],
)
def test_what_cannot_be_read_says_why(check, parts, said):
    assert said in check(parts)["error"]


def test_it_is_offered_with_the_firmware_and_asks_nothing(tmp_path):
    from core.inference.tools import is_high_risk_tool_call

    asked = "vorrei costruire un aggeggio che apre da solo la finestra"
    names = [
        t["function"]["name"] for t in service.offered(lambda about: about(asked), str(tmp_path))
    ]
    assert {"build_firmware", "check_wiring"} <= set(names)
    assert not is_high_risk_tool_call("check_wiring", {"name": "a", "parts": []})
    text = service.tool("check_wiring", {"name": "t", "parts": RIGHT}, str(tmp_path))
    assert json.loads(text)["ok"]


def test_five_volts_on_vin_and_5v_together_is_said(check):
    five = {"ref": "P1", "type": "supply", "volts": 5, "amps": 1, "pins": {"+": "5V", "-": "GND"}}
    lamp = {"ref": "M1", "type": "lamp", "volts": 12, "amps": 0.2, "pins": {"+": "p", "-": "GND"}}
    module = {**relay("K1", "r1", COM = "12V", NO = "p"), "active": "HIGH"}
    both = board(D4 = "r1", VIN = "5V")
    said = check([SUPPLY, five, both, module, lamp])
    assert any(w.startswith("VIN and 5V of U1 are on the same wire") for w in said["wrong"])
    alone = {**both, "pins": {k: v for k, v in both["pins"].items() if k != "VIN"}}
    assert check([SUPPLY, five, alone, module, lamp])["ok"]


def test_a_sensor_on_the_same_ground_as_a_lamp_is_not_driven(check):
    # Seen live: a light sensor between A0 and the ground, a lamp on the same ground. "A0 is wired to be driven", and
    # the model got its yes by leaving the program out of the check.
    five = {"ref": "P1", "type": "supply", "volts": 5, "amps": 1, "pins": {"+": "5V", "-": "GND"}}
    lamp = {"ref": "M1", "type": "lamp", "volts": 12, "amps": 0.2, "pins": {"+": "p", "-": "GND"}}
    module = {**relay("K1", "r1", COM = "12V", NO = "p"), "active": "HIGH"}
    nano = {"ref": "U1", "type": "board", "pins": {"5V": "5V", "GND": "GND", "A0": "s", "D4": "r1"}}
    divider = [
        {"ref": "R1", "type": "resistor", "ohms": 10000, "pins": {"1": "5V", "2": "s"}},
        {"ref": "R2", "type": "resistor", "ohms": 50000, "pins": {"1": "s", "2": "GND"}},
    ]
    place = check.folder / "firmware" / "lucina"
    place.mkdir(parents = True, exist_ok = True)
    (place / "pins.json").write_text(json.dumps({"drives": ["D4"], "reads": ["A0"], "i2c": []}))
    states = [
        {"name": "day", "pins": {"D4": "LOW"}, "expect": {"M1": "off"}},
        {"name": "night", "pins": {"D4": "HIGH"}, "expect": {"M1": "on"}},
    ]
    parts = [SUPPLY, five, nano, module, lamp, *divider]
    said = check(parts, firmware = "lucina", states = states)
    assert said["ok"], said["wrong"]
    assert said["loads"]["M1"] == {"off": ["D4 LOW"], "on": ["D4 HIGH"]}
    # Through its resistor an LED is still driven, whichever way it is turned.
    for plus, minus in (("led", "GND"), ("5V", "led")):
        led = {"ref": "L1", "type": "led", "volts": 2, "pins": {"+": plus, "-": minus}}
        series = {"ref": "R3", "type": "resistor", "ohms": 330, "pins": {"1": "d", "2": "led"}}
        lit = {**nano, "pins": {**nano["pins"], "D5": "d"}}
        wrong = check([SUPPLY, five, lit, module, lamp, *divider, led, series], firmware = "lucina")
        assert wrong["wrong"] == ["D5 is wired to be driven, and the program never drives it"]


def test_a_thing_to_build_asked_in_any_words_can_be_checked(check, tmp_path):
    """Seen live, from the tunnel: "a thing that tells us with a light when the plant is thirsty". No word of the list,
    so the tools were not there, and one of the two versions given could not light its LED."""
    from core.engineering import catalogue
    from core.inference.tools import is_high_risk_tool_call
    from routes.inference import _build_tool_action_nudge

    names = catalogue.TOOL["function"]["parameters"]["properties"]["capability"]["enum"]
    assert {"build_firmware", "check_wiring"} <= set(names)
    # In a chat that has only the tool every chat has.
    terminal = {"type": "function", "function": {"name": "terminal"}}
    nudge = _build_tool_action_nudge(tools = [terminal, catalogue.TOOL], model_name = "Qwen4")
    assert "first build_firmware" in nudge and "then check_wiring" in nudge
    wires = {"name": "t", "parts": RIGHT}
    form = json.loads(service.tool("engineering", {"capability": "check_wiring"}, str(tmp_path)))
    assert "parts" in form["inputs"]["properties"]
    said = service.tool(
        "engineering", {"capability": "check_wiring", "inputs": wires}, str(tmp_path)
    )
    assert json.loads(said)["ok"] and json.loads(said)["picture"] == "wiring/t/t.png"
    # The same rules as the tools by themselves.
    for name in ("build_firmware", "check_wiring"):
        call = {"capability": name, "inputs": wires}
        assert is_high_risk_tool_call("engineering", call) == is_high_risk_tool_call(name, wires)


def test_inputs_made_up_are_answered_with_the_ones_there_are(tmp_path):
    """Seen live: a platform, the hardware and the requirements in words, and "board is one of" three times."""
    made_up = {"piattaforma": "Arduino Nano", "requisiti": "alle otto suona"}
    call = {"capability": "build_firmware", "inputs": made_up}
    said = json.loads(service.tool("engineering", call, str(tmp_path)).removeprefix("Error: "))
    assert not said["ok"] and said["not_an_input"] == ["piattaforma", "requisiti"]
    assert {"board", "files", "tests"} <= set(said["inputs"]["properties"])
    # One deep in the right inputs too: nothing else has said which parts there are.
    call = {
        "capability": "check_wiring",
        "inputs": {"name": "t", "parts": [{"ref": "U1", "tipo": "x"}]},
    }
    said = json.loads(service.tool("engineering", call, str(tmp_path)).removeprefix("Error: "))
    assert said["not_an_input"] == [] and "buzzer" in json.dumps(said["inputs"])


def test_mains_voltage_is_told_first_whatever_the_outcome(check):
    """Seen live: "a little light in the house" came with a relay on 230 V, beside an LED that did it already."""
    socket = {
        "ref": "P1",
        "type": "supply",
        "volts": 230,
        "amps": 10,
        "pins": {"+": "live", "-": "zero"},
    }
    lamp = {
        "ref": "L1",
        "type": "lamp",
        "volts": 230,
        "amps": 0.05,
        "pins": {"+": "lit", "-": "zero"},
    }
    parts = [socket, board(D7 = "r1") | {"usb": True}, relay("K1", "r1", COM = "live", NO = "lit"), lamp]
    said = check(parts)
    assert said["next"].startswith("MAINS VOLTAGE (P1). If the user asked for a small light")
    assert "electrician" in said["next"]
    assert "MAINS" not in check(RIGHT)["next"]
