# SPDX-License-Identifier: AGPL-3.0-only
"""Arithmetic with units: right numbers, and an error where the units do not agree."""

from __future__ import annotations

import json

import pytest

from core.engineering import calculate, programs, service


def _said(*steps, **more):
    return programs.guarded(lambda: calculate.simulate({"steps": list(steps), **more}))


@pytest.mark.parametrize(
    ("step", "result"),
    [
        ("1/(2*pi*4.7 kohm*100 nF) in Hz", "338.628 Hz"),
        ("k_B*300 K/q_e in mV", "25.852 mV"),
        ("0.5 V/us/(2*pi*10 V) in kHz", "7.95775 kHz"),
        ("85 degC + 40 K/W*1.5 W in degC", "145 degC"),
        ("parallel(1 kohm, 2.2 kohm)", "687.5 ohm"),
        ("(12 V)^2/8 ohm", "18 W"),
        ("3 Ah*3.7 V in Wh", "11.1 Wh"),
        ("db(10)", "20"),
        ("dbp(18 W/1 mW)", "42.5527"),
        ("sin(30 deg)", "0.5"),
        ("e24(1.59 kohm) in kohm", "1.6 kohm"),
        ("e12(480 ohm)", "470 ohm"),
        ("e96(4.7 kohm)", "4.75 kohm"),
        ("e12(9.8 kohm)", "10 kohm"),
        ("5% * 3 V", "150 mV"),
        ("4,7 kohm".replace(",", "."), "4.7 kohm"),
        ("10 µF * 5 V", "50 uC"),
        ("2 kΩ * 3 mA", "6 V"),
        ("0.5 * 1.2 kg/m^3 * (30 m/s)^2 in Pa", "540 Pa"),
        ("80 kg*g0 in N", "784.532 N"),
        ("-3 V + 1 V", "-2 V"),
        ("37.5 kNm/(160 MPa) in cm^3", "234.375 cm^3"),
        ("12 kN/m*(5 m)^2/8 in kNm", "37.5 kNm"),
        ("40 mNm*2 in Nmm", "80 Nmm"),
        ("500 nm in um", "0.5 um"),
        ("-5 degC", "268.15 K"),
        ("-5 degC in degC", "-5 degC"),
        ("20 degC - -5 degC", "25 K"),
        ("20 degC - 5 degC", "15 K"),
        ("1/(4.7 kohm*100 nF)", "2127.66 1/s"),
        ("0 V", "0 V"),
        ("1e-14 A", "10 fA"),
        ("2.5 mm^2 in mm^2", "2.5 mm^2"),
        ("9.81 m/s^2", "9.81 m/s^2"),
        ("0.017 ohm*mm^2/m*10 m/1.5 mm^2", "113.333 mohm"),
        ("5 A/mm^2*2.5 mm^2", "12.5 A"),
        ("0.6 W/(m*K)*2 m*10 K", "12 W"),
        ("100 s^-1", "100 1/s"),
        ("5 N*m*10 rad/s", "50 W"),
        ("100 nF*(5 V)^2/2", "1.25 uJ"),
        ("5 V*sqrt(2)", "7.07107 V"),
    ],
)
def test_results(step, result):
    said = _said(f"x = {step}")
    assert said.get("results") == {"x": result}, said


@pytest.mark.parametrize(
    ("step", "why"),
    [
        ("5 V + 3 A", "cannot add V and A"),
        ("exp(0.65 V)", "exp needs a number without unit, not V"),
        ("V^2/220 ohm", "V has no value"),
        ("5 V^2/2 ohm", "read in two ways"),
        ("0.5*100 nF*V^2", "V has no value"),
        ("1/C", "C has no value"),
        ("10k", "write it whole, such as kohm"),
        ("4 V in A", "V cannot be shown in A"),
        ("5 parsec", "unknown unit"),
        ("1/0", "division by zero"),
        ("sqrt(0-4)", "root of a negative"),
        ("9**9**9", "exponent is too large"),
        ("__import__('os').system('id')", "only numbers"),
        ("(1).__class__", "only numbers"),
        ("[1 for x in (1,)]", "cannot be read"),
        ("open('/etc/passwd')", "unknown function open"),
        ("parallel(1 V, 1 A)", "parallel"),
        ("2 **", "cannot be read"),
        ("(" * 300 + "1" + ")" * 300, ""),
        ("1 in open('x')", "is not a unit"),
    ],
)
def test_what_makes_no_sense_is_an_error(step, why):
    said = _said(f"x = {step}")
    assert said["ok"] is False and why in said["error"], said


def test_a_name_of_the_user_wins_over_a_unit_but_not_after_a_number():
    said = _said("C = 100 nF", "Q = C * 5 V", "q = 2 C")
    assert said["results"] == {"C": "100 nF", "Q": "500 nC", "q": "2 C"}
    assert "taken" in _said("pi = 3")["error"]


def test_a_missing_value_is_never_taken_for_a_unit():
    """Seen with a real model: R was given and V was not, and 4.5 mW came back for 655."""
    assert "V has no value" in _said("R = 220 ohm", "P = V^2/R in W")["error"]
    given = _said("V = 12 V", "R1 = 220 ohm", "P = V^2/R1 in mW", "I = 5 V/R1 in mA", "Q = 5 V*V")
    assert given["results"]["Q"].startswith("60 ")
    assert given["results"]["P"] == "654.545 mW" and given["results"]["I"] == "22.7273 mA"


def test_the_worst_cases_come_from_the_corners():
    said = _said("R = 1 kohm", "C = 100 nF", "f = 1/(2*pi*R*C) in Hz", tolerances = {"R": 1, "C": 10})
    assert said["worst_cases"]["f"] == "1432.54 Hz to 1786.25 Hz"
    assert "not one of the names" in _said("a = 1", tolerances = {"b": 5})["error"]


@pytest.mark.parametrize(
    ("text", "offered"),
    [
        ("quanta potenza dissipa una resistenza da 100 ohm con 5 V?", True),
        ("dimensiona un partitore", True),
        # An exercise on a beam was offered the circuit simulator, and worked out in Python with wrong units.
        ("trave appoggiata di 5 m, carico 12 kN/m: momento e reazioni", True),
        ("esercizio di scienza delle costruzioni sulla trave", True),
        ("che cos'è il modulo di resistenza?", True),
        ("pesa 5 kg ed è lungo 3 metri", False),
        ("ci vediamo il 5 a settembre", False),
        ("scrivimi una storia di 3 pagine", False),
        ("un gioco con 10 armi e un boss", False),
    ],
)
def test_offered_where_there_are_quantities(tmp_path, text, offered):
    names = [
        t["function"]["name"]
        for t in service.offered(lambda about: bool(about(text)), str(tmp_path))
    ]
    assert ("calculate" in names) is offered


def test_through_the_tool_and_without_asking_first(tmp_path):
    from core.inference.tools import is_potentially_unsafe_tool_call

    said = json.loads(service.tool("calculate", {"steps": ["P = 5 V * 2 A"]}, str(tmp_path)))
    assert said["results"] == {"P": "10 W"}
    assert is_potentially_unsafe_tool_call("calculate", {"steps": []}) is False
    assert list(tmp_path.iterdir()) == []


def test_steps_that_cannot_be_read_are_all_said_with_what_to_write():
    """Four calls of Qwen for one exercise on a beam: each brought back one error, and none said how to go on."""
    error = _said(
        "M = q*L^2/8 = 12 kN/m * (5 m)^2 / 8", "W = 3 m^3", "Wc = W / 10000 cm^3 per mm^3"
    )["error"]
    assert "step 1" in error and "One = in a step" in error and "step 3" in error
    error = _said("W = 234375 mm^3", "Wc = W/(1 cm*1 cm) in cm^3")["error"]
    assert "'x = value in unit'" in error
    assert _said("W = 234375 mm^3", "Wc = W in cm^3")["results"]["Wc"] == "234.375 cm^3"


def test_a_level_can_be_asked_in_db():
    """Written so by Qwen while it checked a report, and the whole call was lost."""
    said = calculate.simulate(
        {
            "steps": [
                "att = 20*log10(1/sqrt(1+10^2)) in dB",
                "same = db(1/sqrt(1+10^2)) in dB",
                "power = dbp(0.5) in dB",
                "both = att + power in dB",
                "fc = 106 Hz",
                "at100 = 20*log10(1/sqrt(1+(100 Hz/fc)^2)) in dB",
            ],
            "tolerances": {"fc": 10},
        }
    )
    results = said["results"]
    assert results["att"] == results["same"] == "-20.0432 dB"
    assert results["power"] == "-3.0103 dB" and results["both"] == "-23.0535 dB"
    assert said["worst_cases"]["at100"].endswith(" dB")


@pytest.mark.parametrize(
    ("step", "why"),
    [
        ("a = 5 V in dB", "for a result in dB"),
        ("a = 0.1 in dB", "for a result in dB"),
        ("a = 5 V * 3 dB", "cannot be multiplied like a unit"),
        ("a = 3 dB", "cannot be multiplied like a unit"),
        # Said "ok" live, and gave -273 dB for a filter that takes away 13.7.
        ("a = 20*db(1/sqrt(1+4.7^2)) in dB", "leave out the 20"),
        ("a = -20*db(0.5)", "leave out the 20"),
        ("a = dbp(0.5)*10 in dB", "leave out the 10"),
    ],
)
def test_what_is_no_level_is_not_called_one(step, why):
    with pytest.raises(programs.EngineeringError, match = why):
        calculate.simulate({"steps": [step]})


def test_several_equal_stages_are_still_added():
    said = _said("n = 20", "all = n*db(0.5) in dB", "three = 3*db(0.5) in dB")
    assert said["results"]["all"] == "-120.412 dB" and said["results"]["three"] == "-18.0618 dB"


def test_days_are_a_time_and_also_a_count():
    said = calculate.simulate(
        {
            "steps": [
                "battery = 12 V * 40 Ah in Wh",
                "each_day = 60 Wh",
                "lasts = 0.5 * battery / each_day in giorni",
                "power = each_day / 1 day in W",
                "long = 36 h in days",
                "run = 100 L / (240 L/h) in minuti",
            ]
        }
    )["results"]
    assert said == {
        "battery": "480 Wh",
        "each_day": "216 kJ",
        "lasts": "4 giorni",
        "power": "2.5 W",
        "long": "1.5 days",
        "run": "25 minuti",
    }
    with pytest.raises(programs.EngineeringError, match = "cannot be shown in days"):
        calculate.simulate({"steps": ["a = 5 V in days"]})
    # Only what is counted: a plain number is not called volts.
    with pytest.raises(programs.EngineeringError):
        calculate.simulate({"steps": ["a = 5 V / 2 V in V"]})


def test_a_percent_multiplied_by_a_hundred_twice_is_pointed_out():
    said = calculate.simulate(
        {"steps": ["off = 2 mV * 63 / 3.15 V * 100 in %", "right = 2 mV * 63 / 3.15 V in %"]}
    )
    assert said["results"] == {"off": "400 %", "right": "4 %"}
    assert said["note"].startswith("off: 'in %' already multiplies by 100")
    assert "note" not in calculate.simulate(
        {"steps": ["a = 3 V / 100 V in %", "b = 2 * 100", "c = 3 V * 1000 / 5 V in %"]}
    )
    assert "note" in calculate.simulate({"steps": ["a = 100 * 3 V / 100 V in %"]})


@pytest.mark.parametrize(
    "steps",
    [
        ["fc = 1 / (15 kohm * 100 nF)"],
        ["R = 15 kohm", "C = 100 nF", "f = 1/(R*C) in Hz"],
        ["f = 1/sqrt(10 uH * 100 nF)"],
        ["f0 = sqrt(200 N/m / 0.5 kg)"],
        ["a = 100 ohm / 2 mH in kHz"],
    ],
)
def test_radians_in_a_second_are_not_hertz(steps):
    said = calculate.simulate({"steps": steps})
    assert said["ok"] and "radians per second, not hertz" in said["note"]


@pytest.mark.parametrize(
    "steps",
    [
        ["fc = 1 / (2*pi * 15 kohm * 100 nF) in Hz"],
        ["fc = 1 / (6.2832 * 15 kohm * 100 nF) in Hz"],
        ["w0 = 1/(15 kohm * 100 nF)", "Q = 2"],
        ["a = 1/(15 kohm * 100 nF)", "f = a/(2*pi) in Hz"],
        ["p = 1/(15 kohm * 100 nF) in rad/s"],
        ["band = 1 MHz / 63"],
        ["n = 100 L/min / 2 L"],
        ["tau = 15 kohm * 100 nF"],
        ["i = 100 kHz * 2 nF * 3 V"],
    ],
)
def test_and_nothing_is_said_when_there_is_nothing_to_say(steps):
    assert "note" not in calculate.simulate({"steps": steps})


def test_only_the_first_of_a_row_is_named():
    said = calculate.simulate(
        {"steps": ["fc = 1/(15 kohm*100 nF)", "top = fc/(0.99*0.9)", "low = fc/(1.01*1.1)"]}
    )
    assert said["note"].startswith("fc: ")


def test_values_without_steps_are_answered_with_an_example_that_works():
    with pytest.raises(programs.EngineeringError) as said:
        calculate.simulate({"Av": "10 (adimensionale)", "R1": "4700 ohm"})
    example = json.loads(str(said.value).split("included: ", 1)[1])
    assert calculate.simulate(example)["results"]["R2"] == "42.3 kohm"


@pytest.mark.parametrize(
    "step, value",
    [
        # Seen live: 66.16 degC, without a word.
        ("rise = 1.05 W * 50 degC/W in degC", "52.5 degC"),
        ("rise = 1.05 W * 50 °C/W in °C", "52.5 degC"),
        ("rise = 1.05 W * 50 degC/W", "52.5 K"),
        ("rise = 1.05 W * 50 K/W in degC", "52.5 degC"),
        ("hot = 40 degC + 1.05 W * 50 degC/W in degC", "92.5 degC"),
        ("drop = 60 degC - 40 degC in degC", "20 degC"),
        ("lost = 0.5 W/degC * (60 degC - 40 degC)", "10 W"),
        ("wall = 3 W/(m^2*degC) * 10 m^2 * (20 degC - 5 degC)", "450 W"),
        ("mean = (20 degC + 30 degC)/2 in degC", "25 degC"),
        ("R = (85 degC - 40 degC) / 1.5 W in K/W", "30 K/W"),
    ],
)
def test_a_rise_of_temperature_is_not_a_temperature(step, value):
    said = calculate.simulate({"steps": [step]})
    assert list(said["results"].values()) == [value]
    assert "note" not in said


def test_a_temperature_that_multiplies_is_told():
    said = calculate.simulate({"steps": ["Q = 0.5 W/K * 20 degC", "twice = Q*2"]})
    assert said["note"].startswith("Q: a value in degC was taken as a temperature")
    # An ideal gas wants exactly that: right, and the note says how it was read.
    gas = calculate.simulate(
        {"steps": ["n = 101325 Pa * 1 m^3 / (8.314 J/(mol*K) * 20 degC) in mol"]}
    )
    assert gas["results"]["n"].startswith("41.57")


def test_tolerances_of_a_rise():
    said = calculate.simulate(
        {"steps": ["P = 1 W", "rise = P * 50 degC/W in degC"], "tolerances": {"P": 10}}
    )
    assert said["worst_cases"]["rise"] == "45 degC to 55 degC"


def _last(*steps, **more):
    said = programs.guarded(lambda: calculate.simulate({"steps": list(steps), **more}))
    return list(said["results"].values())[-1] if said["ok"] else said["error"]


@pytest.mark.parametrize(
    "steps, value",
    [
        # Kelvin given alone and asked in degrees: these came back as 300, 273.15 and 0 degC.
        (["T = 300 K in degC"], "26.85 degC"),
        (["T = 273.15 K in degC"], "0 degC"),
        (["T = 0 K in degC"], "-273.15 degC"),
        (["T = 300 K", "t = T in °C"], "26.85 degC"),
        (["T = 27 degC in K"], "300.15 K"),
        (["T = -40 degC in K"], "233.15 K"),
        (["T = -40 degC in degC"], "-40 degC"),
        # One in kelvin, one in degrees: only a difference makes sense of it, or only a temperature.
        (["T = 300 K", "temp = 20 degC", "delta = T - temp in degC"], "6.85 degC"),
        (["T = 300 K", "temp = 20 degC", "delta = temp - T in degC"], "-6.85 degC"),
        (["hot = 85 degC + 10 K in degC"], "95 degC"),
        (["a = 5 K", "b = 10 K", "hot = 20 degC + a + b in degC"], "35 degC"),
        (["hot = 20 degC + (60 degC - 40 degC) in degC"], "40 degC"),
        (["a = 60 degC - 40 degC", "b = 30 degC - 25 degC", "both = a + b in degC"], "25 degC"),
        (["m = (-10 degC + 20 degC)/2 in degC"], "5 degC"),
        (["m = (10 degC + 20 degC + 60 degC)/3 in degC"], "30 degC"),
        (["m = 0.25*20 degC + 0.75*60 degC in degC"], "50 degC"),
        (["m = (20 degC + 30 degC)/2", "d = m - 20 degC in degC"], "5 degC"),
        (["R = 2 K/W", "hot = 25 degC + 3 W * R in degC"], "31 degC"),
        (["R = 2 degC/W", "rise = 3 W * R in degC"], "6 degC"),
        (["q = 10 W/(5 W/(m^2*degC) * 1 m^2) in degC"], "2 degC"),
        (["hot = 25 degC + 10 W/(5 W/(m^2*K) * 1 m^2) in degC"], "27 degC"),
        (["R = 45 K/1.5 W in degC/W"], "30 degC/W"),
        (["r = sqrt((3 K/W*1 W)^2 + (4 K/W*1 W)^2) in degC"], "5 degC"),
        (["top = max(20 degC, 35 degC) in degC"], "35 degC"),
        (["off = abs(20 degC - 35 degC) in degC"], "15 degC"),
        (["down = -5 K in degC"], "-5 degC"),
        (["T = 20 degC", "T2 = T*3 W/(1 W) - T*2 W/(1 W) in degC"], "20 degC"),
        (["x = 5 V", "T = 300 K", "same = x*T/x in degC"], "26.85 degC"),
        (["a = 300 K", "b = a - a in degC"], "0 degC"),
        (["k = 5 mK", "warm = 20 degC + k in degC"], "20.005 degC"),
        (["T = 293.15 K * 1 W / (1 W) in degC"], "20 degC"),
    ],
)
def test_a_temperature_and_a_difference_are_told_apart(steps, value):
    assert _last(*steps) == value


@pytest.mark.parametrize(
    "steps, kelvin, temperature, difference",
    [
        # The units alone do not say which: both are given, and never one of them as if it were sure.
        (["d = 350 K - 300 K in degC"], "50", "-223.15", "50"),
        (["m = (300 K + 350 K)/2 in degC"], "325", "51.85", "325"),
        (["x = 60 degC - 10 K in degC"], "323.15", "50", "323.15"),
        (["x = 300 K * 2 in degC"], "600", "326.85", "600"),
        (["q = 10 W/(5 W/(m^2*K) * 1 m^2) in degC"], "2", "-271.15", "2"),
        (["n = 1 mol", "T = 2494.2 J/(n * 8.314 J/(mol*K)) in degC"], "300", "26.85", "300"),
        (["E = 300 K * k_B", "T = E/k_B in degC"], "300", "26.85", "300"),
    ],
)
def test_what_can_be_either_is_said_to_be_either(steps, kelvin, temperature, difference):
    said = calculate.simulate({"steps": steps})
    assert _last(*steps) == (
        f"{kelvin} K: as a temperature {temperature} degC, as a difference {difference} degC"
    )
    assert "temperature or a difference" in said["note"]


def test_two_temperatures_added_are_refused():
    for step in ("s = 20 degC + 30 degC in degC", "s = 20 degC + 30 degC + 5 K in degC"):
        assert "their mean or their difference" in _last(step)
    # As a passage to a mean it is fine, and in kelvin it is only a number, with a note.
    assert _last("s = 20 degC + 30 degC", "m = s/2 in degC") == "25 degC"


def test_kelvin_alone_says_how_it_was_read():
    said = calculate.simulate({"steps": ["T = 300 K in degC"]})
    assert "read as a temperature" in said["note"]
    assert "note" not in calculate.simulate({"steps": ["hot = 85 degC + 10 K in degC"]})


def test_an_absolute_temperature_that_is_scaled_is_told():
    said = calculate.simulate({"steps": ["T1 = 20 degC", "T2 = T1 * 1.2 in degC"]})
    assert said["results"]["T2"] == "78.63 degC" and said["note"].startswith("T2: a value in degC")


def test_a_percent_of_a_temperature_is_refused():
    given = ["T = 20 degC", "R = 2 K/W", "hot = T + 3 W * R in degC"]
    assert "both ends" in _last(*given, tolerances = {"T": 5})
    said = calculate.simulate({"steps": given, "tolerances": {"R": 50}})
    assert said["worst_cases"]["hot"] == "23 degC to 29 degC"
    said = calculate.simulate({"steps": ["T = 300 K in degC"], "tolerances": {"T": 1}})
    assert said["worst_cases"]["T"] == "23.85 degC to 29.85 degC"


def test_the_list_of_steps_is_read_under_another_name():
    # Seen live: "passi", the name translated, refused twice.
    lines = ["P = 2 W", "t = 11 h", "E = P * t * 365 in kWh"]
    right = calculate.simulate({"steps": lines})["results"]
    assert right["E"].startswith("8.03")
    for given in ({"passi": lines}, {"passi": lines, "name": "lucina", "tags": ["energia"]}):
        assert calculate.simulate(given)["results"] == right
    for given in ({}, {"passi": []}, {"a": lines, "b": lines}, {"note": ["una riga", "un'altra"]}):
        with pytest.raises(programs.EngineeringError, match = "steps is a list"):
            calculate.simulate(given)
