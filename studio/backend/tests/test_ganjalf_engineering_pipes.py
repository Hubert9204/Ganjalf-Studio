# SPDX-License-Identifier: AGPL-3.0-only
"""Water and air in pipes, against tables, the exact laminar law and the Colebrook relation solved here again."""

from __future__ import annotations

import json
import math

import pytest

from core.engineering import catalogue, pipe, programs

HOSE = {"length": "30 m", "inner_diameter": "12.5 mm", "wall": "garden_hose", "pressure": "2 bar"}


def _pipe(workdir, **inputs):
    call = {"capability": "pipe_flow", "inputs": inputs, "name": "hose"}
    return programs.guarded(lambda: catalogue.simulate(call, str(workdir)))


@pytest.mark.parametrize(
    ("degrees", "density", "viscosity"),
    [(0, 999.84, 1.792e-3), (20, 998.2, 1.002e-3), (60, 983.2, 0.466e-3), (100, 958.4, 0.282e-3)],
)
def test_water_as_in_the_tables(degrees, density, viscosity):
    found = pipe._water(degrees + 273.15)
    assert found[0] == pytest.approx(density, rel = 2e-3)
    assert found[1] == pytest.approx(viscosity, rel = 0.03)


def test_air_as_in_the_tables():
    density, viscosity = pipe._air(293.15)
    assert density == pytest.approx(1.204, rel = 2e-3)
    assert viscosity == pytest.approx(1.81e-5, rel = 0.01)


@pytest.mark.parametrize(
    ("reynolds", "rough", "friction"),
    # Read on the Moody chart: smooth, and with a roughness of a thousandth and of a hundredth.
    [
        (1e5, 0, 0.0180),
        (1e5, 1e-3, 0.0222),
        (1e6, 1e-3, 0.0199),
        (1e5, 1e-2, 0.0385),
        (1000, 0, 0.064),
    ],
)
def test_the_friction_of_the_moody_chart(reynolds, rough, friction):
    assert pipe._colebrook(reynolds, rough) == pytest.approx(friction, rel = 0.01)
    assert pipe._churchill(reynolds, rough) == pytest.approx(friction, rel = 0.03)


def test_oil_in_a_small_pipe_follows_the_exact_law(tmp_path):
    answer = _pipe(
        tmp_path,
        length = "10 m",
        inner_diameter = "10 mm",
        fluid = "other",
        density = "900 kg/m^3",
        viscosity = "0.1 Pa*s",
        pressure = "1 bar",
        other_losses = 0,
    )
    exact = math.pi * 0.01**4 * 1e5 / (128 * 0.1 * 10)
    assert answer["ok"]
    assert answer["results"]["flow_L_per_min"]["expected"] == pytest.approx(exact * 6e4, rel = 5e-3)
    assert answer["results"]["kind_of_flow"].startswith("calm")


def test_a_garden_hose_against_colebrook_solved_here(tmp_path):
    from scipy.optimize import brentq

    answer = _pipe(tmp_path, **HOSE)
    density, viscosity, d = 999.1, 1.138e-3, 0.0125

    def lost(speed):
        reynolds = density * speed * d / viscosity
        f = brentq(
            lambda f: 1 / math.sqrt(f)
            + 2 * math.log10(1e-5 / d / 3.7 + 2.51 / reynolds / math.sqrt(f)),
            1e-3,
            1,
        )
        return (f * 30 / d + 1) * density * speed**2 / 2

    speed = brentq(lambda s: lost(s) - 2e5, 0.5, 20)
    assert answer["ok"]
    assert answer["results"]["speed_m_per_s"] == pytest.approx(speed, rel = 0.01)
    flow = speed * math.pi * d**2 / 4 * 6e4
    assert answer["results"]["flow_L_per_min"]["expected"] == pytest.approx(flow, rel = 0.01)
    assert answer["results"]["minutes_for_100_litres"]["expected"] == pytest.approx(
        100 / flow, rel = 0.01
    )


def test_the_flow_found_costs_the_pressure_given(tmp_path):
    first = _pipe(tmp_path, **HOSE, climb = "5 m", bends = 4)
    flow = first["results"]["flow_L_per_min"]["expected"]
    back = _pipe(tmp_path, **{**HOSE, "pressure": None}, climb = "5 m", bends = 4, flow = f"{flow} L/min")
    assert back["results"]["pressure_bar"]["expected"] == pytest.approx(2, rel = 0.01)
    power = back["results"]["pump_power_W"]["given_to_the_fluid"]
    assert power == pytest.approx(2e5 * flow / 6e4, rel = 0.01)


def test_whether_it_is_enough_and_which_diameter_would_be(tmp_path):
    answer = _pipe(tmp_path, **HOSE, flow = "40 L/min")
    assert answer["results"]["enough"].startswith("no, not even")
    wide = answer["results"]["inner_diameter_that_is_enough_mm"]
    for more, said in ((1.02, "yes"), (0.97, "uncertain")):
        got = _pipe(tmp_path, **{**HOSE, "inner_diameter": f"{wide * more} mm"}, flow = "40 L/min")
        assert got["results"]["enough"].startswith(said)


def test_the_diameter_is_enough_for_the_whole_range(tmp_path):
    given = {**HOSE, "pressure": "2..3 bar", "length": "20..30 m", "flow": "10..15 L/min"}
    wide = _pipe(tmp_path, **given)["results"]["inner_diameter_that_is_enough_mm"]
    alone = {**HOSE, "pressure": "2 bar", "length": "30 m", "flow": "15 L/min"}
    assert wide == _pipe(tmp_path, **alone)["results"]["inner_diameter_that_is_enough_mm"]


def test_too_high_for_the_pressure(tmp_path):
    answer = _pipe(tmp_path, **HOSE, climb = "25 m", flow = "10 L/min")
    results = answer["results"]
    assert answer["ok"] and results["flow_L_per_min"]["expected"] == 0
    assert results["reaches_the_end"].startswith("no: the climb alone takes 2.45 bar")
    assert (
        results["enough"].startswith("no") and "none" in results["inner_diameter_that_is_enough_mm"]
    )
    json.dumps(answer, allow_nan = False)


def test_between_the_two_regimes_it_is_said_and_no_flow_is_skipped(tmp_path):
    answer = _pipe(tmp_path, length = "50 m", inner_diameter = "10 mm", flow = "1.6 L/min")
    assert answer["ok"] and "may jump" in answer["results"]["kind_of_flow"]
    steps = [pipe._colebrook(r, 1e-3) * r**2 for r in range(500, 8000, 10)]
    assert steps == sorted(steps)


@pytest.mark.parametrize(
    ("inputs", "said"),
    [
        ({"length": "3 m", "inner_diameter": "10 mm"}, "give the pressure there is"),
        ({**HOSE, "fluid": "other"}, "give density and viscosity"),
        ({**HOSE, "temperature": "-5 degC"}, "between 0 and 100"),
        ({**HOSE, "pressure": "3 m"}, "must be bar"),
        ({**HOSE, "wall": "old_rusty_steel"}, "outside what the formulas hold for"),
    ],
)
def test_a_pipe_that_cannot_be_worked_out(tmp_path, inputs, said):
    answer = _pipe(tmp_path, **inputs)
    assert not answer["ok"] and said in answer["error"]
    assert not list(tmp_path.iterdir())


def test_a_climb_that_pays_for_the_pipe_does_not_hide_a_difference(tmp_path, monkeypatch):
    given = {"length": "10 m", "inner_diameter": "10 mm", "flow": "5 L/min", "climb": "-1.6 m"}
    assert _pipe(tmp_path, **given)["ok"]
    right = pipe._churchill
    monkeypatch.setattr(pipe, "_churchill", lambda *args: 1.1 * right(*args))
    assert not _pipe(tmp_path, **given)["ok"]


def test_what_is_missing_is_asked(tmp_path):
    answer = _pipe(tmp_path, pressure = "3 bar")
    assert set(answer["missing"]) == {"length", "inner_diameter"}


def test_formulas_that_do_not_agree_are_not_a_result(tmp_path, monkeypatch):
    monkeypatch.setattr(pipe, "_churchill", lambda reynolds, rough: 0.1)
    assert _pipe(tmp_path, **HOSE)["ok"] is False


def test_files_and_ranges(tmp_path):
    answer = _pipe(tmp_path, **{**HOSE, "pressure": "2..4 bar", "length": "25..35 m"})
    flow = answer["results"]["flow_L_per_min"]
    assert flow["from"] < flow["expected"] < flow["to"]
    for name in answer["files"]:
        assert (tmp_path / name).stat().st_size > 200
