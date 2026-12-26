# SPDX-License-Identifier: AGPL-3.0-only
"""How long something stays hot, against the exponential law and plain energy balances."""

from __future__ import annotations

import json
import math

import pytest

from core.engineering import catalogue, programs, storage

HEATER = {
    "volume": "80 L",
    "start_temperature": "60 degC",
    "room_temperature": "20 degC",
    "insulation": "polyurethane_foam",
    "insulation_thickness": "30 mm",
}


def _keeps(workdir, **inputs):
    call = {"capability": "keeps_hot_or_cold", "inputs": inputs, "name": "heater"}
    return programs.guarded(lambda: catalogue.simulate(call, str(workdir)))


def _after(answer, hours = 8):
    return answer["results"][f"after_{hours}_hours_degC"]


def test_a_water_heater_switched_off_for_the_night(tmp_path):
    answer = _keeps(tmp_path, **HEATER)
    after = _after(answer)
    assert answer["ok"] and after["from"] < after["expected"] < after["to"]
    assert 55 < after["expected"] < 58
    lost = -answer["results"]["energy_gained_or_lost_by_the_contents_kWh"]
    assert lost == pytest.approx(80 * 0.99 * 4186 * (60 - after["expected"]) / 3.6e6, rel = 0.03)


def test_the_loss_of_a_day_is_of_the_right_size(tmp_path):
    """About a kilowatt hour a day for 80 litres: an order of magnitude, not a measure of one heater."""
    day = _keeps(tmp_path, **{**HEATER, "start_temperature": "65 degC"}, duration = "1 h")
    lost = -24 * day["results"]["energy_gained_or_lost_by_the_contents_kWh"]
    assert 0.9 < lost < 1.8


def test_switching_off_saves_only_what_the_cooler_water_does_not_lose(tmp_path):
    """Qwen, in Python: off eight hours in twenty-four, a third saved. The heat has to be put back."""
    heater = {**HEATER, "start_temperature": "65 degC", "room_temperature": "8 degC"}
    results = (answer := _keeps(tmp_path, **heater))["results"]
    day = results["to_keep_it_at_the_start_temperature_kWh_per_day"]
    back = results["to_warm_it_up_again_after_8_hours_off_kWh"]
    saved = results["saved_by_8_hours_off_kWh"]
    assert 1.2 < day["from"] < day["expected"] < day["to"] < 3
    assert 0 < saved["from"] < saved["expected"] < saved["to"] < 0.05 * day["to"]
    # Against the exponential law: over a time t the water loses C dT (1 - e^-kt), kept hot it loses C dT k t.
    hold, apart = 80 * 0.99 * 4186 / 3.6e6, 65 - 8
    rate = day["expected"] / 24 / (hold * apart)
    assert back["expected"] == pytest.approx(hold * apart * (1 - math.exp(-8 * rate)), rel = 0.02)
    assert saved["expected"] == pytest.approx(
        day["expected"] / 3 - hold * apart * (1 - math.exp(-8 * rate)), rel = 0.25
    )
    assert "put back" in answer["notes"][0]
    share = results["saved_by_8_hours_off_percent_of_a_day"]["expected"]
    assert share == pytest.approx(100 * saved["expected"] / day["expected"], rel = 0.02)
    assert not any(name.startswith("a_night") for name in results)
    # Off for a month it is another matter.
    month = _keeps(tmp_path, **heater, duration = "720 h")["results"]
    assert month["saved_by_720_hours_off_kWh"]["expected"] > 0.85 * 30 * day["expected"]
    # Whatever time is asked for, the night is there.
    assert month["a_night_saved_by_8_hours_off_kWh"] == saved


def test_a_heater_with_a_thermostat(tmp_path):
    """As Qwen gave it: 1500 W and the temperature it has already. "The water would boil" was the answer, twice."""
    plain = _keeps(tmp_path, **HEATER, duration = "12 h")
    held = _keeps(
        tmp_path, **HEATER, duration = "12 h", heating_power = "1500 W", wanted_temperature = "60 degC"
    )
    assert held["ok"] and held["results"] == plain["results"]
    assert "thermostat" in held["notes"][0] and "thermostat" not in plain["notes"][0]
    # Asked for more than it has, it is warming up.
    warmer = _keeps(
        tmp_path, **HEATER, duration = "1 h", heating_power = "1500 W", wanted_temperature = "65 degC"
    )
    assert "hours_to_the_wanted_temperature" in warmer["results"]
    boils = _keeps(tmp_path, **HEATER, duration = "12 h", heating_power = "1500 W")
    assert not boils["ok"] and "leave heating_power out" in boils["error"]


def test_no_saving_where_nothing_is_kept_hot(tmp_path):
    cold = {"start_temperature": "5 degC", "room_temperature": "25 degC"}
    for given in ({"heating_power": "1200 W", "duration": "1 h"}, cold):
        answer = _keeps(tmp_path, **{**HEATER, **given})
        assert answer["ok"] and not any("saved" in name for name in answer["results"])


def test_thick_insulation_follows_the_exponential(tmp_path):
    """Where the insulation is nearly all of the resistance, the temperature falls as an exponential."""
    given = {**HEATER, "insulation_thickness": "300 mm", "surface": "1 m^2"}
    answer = _keeps(tmp_path, **given, duration = "100 h")
    wide = (2 * 0.08 / math.pi) ** (1 / 3)
    through = 0.028 * 1.15 * (1 + 0.6 / wide) / 0.3
    hold = 0.08 * 990 * 4186
    slowest = 20 + 40 * math.exp(-through * 360000 / hold)
    # The air outside adds a little resistance: never colder than without it, and close.
    assert slowest - 0.2 < _after(answer, 100)["expected"] < slowest + 0.8


def test_warming_up(tmp_path):
    answer = _keeps(
        tmp_path,
        **{**HEATER, "start_temperature": "15 degC"},
        heating_power = "1500 W",
        wanted_temperature = "60 degC",
        duration = "3 h",
    )
    # Without any loss.
    least = 0.08 * 990 * 4186 * 45 / 1500 / 3600
    hours = answer["results"]["hours_to_the_wanted_temperature"]
    assert answer["ok"] and least < hours["expected"] < least * 1.05
    assert hours["from"] <= hours["expected"] <= hours["to"]


def test_cold_drinks_and_no_insulation(tmp_path):
    bare = {
        **HEATER,
        "volume": "1.5 L",
        "start_temperature": "5 degC",
        "room_temperature": "30 degC",
    }
    bare |= {"insulation": "none", "insulation_thickness": None}
    alone = _keeps(tmp_path, **bare, wanted_temperature = "15 degC", duration = "2 h")
    covered = _keeps(
        tmp_path,
        **{**bare, "insulation": "polystyrene_or_neoprene", "insulation_thickness": "5 mm"},
        wanted_temperature = "15 degC",
        duration = "2 h",
    )
    first, second = (
        a["results"]["hours_to_the_wanted_temperature"]["expected"] for a in (alone, covered)
    )
    assert alone["ok"] and covered["ok"] and 0.3 < first < 2 and second > 1.3 * first


def test_a_temperature_never_reached(tmp_path):
    answer = _keeps(tmp_path, **HEATER, wanted_temperature = "10 degC")
    assert answer["results"]["hours_to_the_wanted_temperature"]["expected"] == "not within 160"
    json.dumps(answer, allow_nan = False)


@pytest.mark.parametrize(
    ("inputs", "said"),
    [
        ({"insulation_thickness": None}, "how thick the insulation is"),
        ({"start_temperature": "110 degC"}, "freezing or boiling"),
        ({"heating_power": "3 kW", "duration": "20 h"}, "would boil"),
        ({"insulation": "vacuum"}, "one of"),
    ],
)
def test_what_cannot_be_worked_out(tmp_path, inputs, said):
    answer = _keeps(tmp_path, **{**HEATER, **inputs})
    assert not answer["ok"] and said in answer["error"]
    assert not list(tmp_path.iterdir())


def test_two_methods_that_do_not_agree_are_not_a_result(tmp_path, monkeypatch):
    right = storage._again
    monkeypatch.setattr(storage, "_again", lambda *args: right(*args) + 0.5)
    assert _keeps(tmp_path, **HEATER)["ok"] is False
