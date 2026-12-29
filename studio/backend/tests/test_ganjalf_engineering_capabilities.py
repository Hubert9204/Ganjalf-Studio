# SPDX-License-Identifier: AGPL-3.0-only
"""The engineering capabilities: what they need, how they read it, and the heat they work out.

The expected temperatures are of formulas solved here by hand or with scipy, never of the code under test.
"""

from __future__ import annotations

import json
import math

import pytest

from core.engineering import beam, calculate, capability, catalogue, programs, service, thermal

needs_ngspice = pytest.mark.skipif(programs.find("ngspice") is None, reason = "no ngspice here")
BOX = {
    "heat": "100 W",
    "width": "60 cm",
    "height": "50 cm",
    "depth": "40 cm",
    "room_temperature": "25 degC",
}


def _asked(
    workdir,
    wanted,
    inputs = None,
    **more,
):
    call = {"capability": wanted, "inputs": inputs, **more}
    return programs.guarded(lambda: catalogue.simulate(call, str(workdir)))


def _box(workdir, **inputs):
    return _asked(workdir, "enclosure_temperature", {**BOX, **inputs}, name = "box")


@pytest.fixture
def without_ngspice(monkeypatch):
    monkeypatch.setattr(programs, "find", lambda name: None)


# ---------------------------------------------------------------- reading


def _ends(
    given,
    unit = "W",
    **more,
):
    return capability._ends(capability.Input("x", "", unit, **more), given)


@pytest.mark.parametrize(
    ("given", "ends"),
    [
        ("300 W", (300, 300)),
        ("0.3 kW", (300, 300)),
        ("250..350 W", (250, 350)),
        ("250 - 350 W", (250, 350)),
        ("250 W to 0.35 kW", (250, 350)),
        ("da 250 W a 350 W", None),
        ("350–250 W", (250, 350)),
        (["250 W", "350 W"], (250, 350)),
        ("0,3 kW", (300, 300)),
        ("2*150 W", (300, 300)),
        ("1.5e2 W", (150, 150)),
        (300, (300, 300)),
        ("300", (300, 300)),
        ("250..350", (250, 350)),
        ([250, 350], (250, 350)),
    ],
)
def test_a_value_or_a_range(given, ends):
    if ends is None:
        with pytest.raises(programs.EngineeringError):
            _ends(given)
    else:
        assert _ends(given) == pytest.approx(ends)


@pytest.mark.parametrize("given", ["-5..5 degC", "-5 °C .. 5 °C", ["-5 degC", "5 degC"]])
def test_a_range_of_temperatures_below_zero(given):
    assert _ends(given, "degC") == pytest.approx((268.15, 278.15))


@pytest.mark.parametrize(
    ("given", "said"),
    [
        ("2*150", "needs its unit"),
        ("300 V", "is in V"),
        ("circa 300", ""),
        (True, "quantity"),
        ({"W": 3}, "quantity"),
        ("nan W", ""),
        ("1e999 W", "finite"),
        ("9000 W", "the most is 5000"),
    ],
)
def test_a_wrong_value_is_refused_by_name(given, said):
    with pytest.raises(programs.EngineeringError, match = "x") as told:
        _ends(given, most = 5000)
    assert said in str(told.value)


# ---------------------------------------------------------------- finding out what is needed


def test_the_list_says_what_is_and_is_not_covered():
    listed = service.tool("engineering", {}, "")
    told = json.loads(listed)
    assert "enclosure_temperature" in told["disciplines"]["thermal"]
    assert "simulate_circuit" in told["disciplines"]["electronics"]
    covered = {one.area for one in catalogue.CAPABILITIES.values()}
    assert told["not_covered_yet"] and not covered & set(told["not_covered_yet"])


@pytest.mark.parametrize("name", list(catalogue.CAPABILITIES))
def test_a_capability_alone_says_what_it_needs_and_writes_nothing(tmp_path, name):
    told = _asked(tmp_path, name)
    assert told["ok"] and told["inputs"] and "Nothing has been worked out" in told["next"]
    assert not list(tmp_path.iterdir())
    json.dumps(told)
    one = catalogue.CAPABILITIES[name]
    if one.tool is None:
        assert one.limits and one.checks and one.gives and one.work
        assert all(f.find for f in one.inputs if f.needed and not f.items)


def test_a_missing_program_is_said_and_not_hidden(tmp_path, without_ngspice):
    told = _asked(tmp_path, "simulate_circuit")
    assert told["available"] is False and "not installed" in told["why_not"]
    assert (
        "not on this computer"
        in catalogue.listed()["disciplines"]["electronics"]["simulate_circuit"]
    )
    answer = _asked(
        tmp_path, "simulate_circuit", {"name": "a", "netlist": "R1 a 0 1", "analyses": ["op"]}
    )
    assert not answer["ok"] and "not installed" in answer["error"]
    # What only helps is not asked for.
    assert _asked(tmp_path, "enclosure_temperature")["available"]


def test_missing_data_are_asked_and_not_made_up(tmp_path):
    answer = _asked(tmp_path, "enclosure_temperature", {"heat": "300 W", "width": "1 m"})
    assert not answer["ok"]
    assert set(answer["missing"]) == {"height", "depth", "room_temperature"}
    assert all(one["how_to_find_it"] for one in answer["missing"].values())
    assert "results" not in answer and not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("name", "inputs", "said"),
    [
        ("bridge_design", {"span": "50 m"}, "no capability bridge_design"),
        ("enclosure_temperature", {**BOX, "colour": "red"}, "no input colour"),
        ("enclosure_temperature", {**BOX, "material": "gold"}, "one of: chipboard"),
        ("enclosure_temperature", {**BOX, "width": "0 cm"}, "the least is 2"),
        ("enclosure_temperature", "{broken", "inputs is an object"),
        ("enclosure_temperature", [1], "inputs is an object"),
        ("enclosure_temperature", {**BOX, "low_opening": "3 m^2"}, "larger than a face"),
        ("enclosure_temperature", {**BOX, "faces_against_something": ["roof"]}, "one of: top"),
    ],
)
def test_a_wrong_call_is_explained(tmp_path, name, inputs, said):
    answer = _asked(tmp_path, name, inputs)
    assert not answer["ok"] and said in answer["error"]
    assert not list(tmp_path.iterdir())


def test_inputs_beside_instead_of_inside_and_as_text(tmp_path):
    call = {"capability": "enclosure_temperature", "name": "box"}
    beside = catalogue.simulate({**call, **BOX}, str(tmp_path))
    text = catalogue.simulate({**call, "inputs": json.dumps(BOX)}, str(tmp_path))
    assert beside["results"] == text["results"]


def test_bare_numbers_are_in_the_unit_of_the_form_and_said_back(tmp_path):
    """What Qwen wrote when it was given the form: {"heat": 300, "width": 100, ...}."""
    bare = {"heat": 100, "width": 60, "height": 50, "depth": 40, "room_temperature": 25}
    answer = _asked(tmp_path, "enclosure_temperature", bare)
    assert answer["results"] == _box(tmp_path)["results"]
    assert answer["values_used"] == {
        "heat": "100 W",
        "width": "60 cm",
        "height": "50 cm",
        "depth": "40 cm",
        "room_temperature": "25 degC",
    }
    said = _box(tmp_path, heat = "0.08..0.12 kW", faces_against_something = [])["values_used"]
    assert said["heat"] == "80 to 120 W" and said["faces_against_something"] == "none"


def test_names_made_up_bring_the_form_back(tmp_path):
    """What Qwen wrote for a shelf, having all the data and skipping the form."""
    made_up = {"span": "90 cm", "width": "25 cm", "load": "20 kg", "support": "two ends"}
    call = {"capability": "beam_bending", "inputs": made_up, "name": "shelf"}
    said = service.tool("engineering", call, str(tmp_path))
    assert said.startswith("Error: {")
    answer = json.loads(said.removeprefix("Error: "))
    assert "no input span, load, support" in answer["error"]
    assert (
        answer["inputs"]["length"]["needed"]
        and "resting_at_both_ends" in answer["inputs"]["supports"]["one_of"]
    )


def test_all_that_is_wrong_is_said_at_once(tmp_path):
    answer = _asked(
        tmp_path, "enclosure_temperature", {**BOX, "heat": "3 V", "width": "1 kg", "material": "x"}
    )
    for one in ("heat is in V", "width is in kg", "material is one of"):
        assert one in answer["error"]


def test_calculate_and_the_simulators_are_reached_too(tmp_path):
    answer = _asked(tmp_path, "calculate", {"steps": ["P = 12 V * 2 A"]})
    assert answer["results"] == {"P": "24 W"}


# ---------------------------------------------------------------- a network of temperatures


def _network(workdir, nodes, links, **more):
    return _asked(workdir, "heat_network", {"nodes": nodes, "links": links, **more}, name = "net")


ROOM = {"name": "room", "fixed_temperature": "25 degC"}


def test_a_chip_on_its_heat_sink(tmp_path):
    answer = _network(
        tmp_path,
        [{"name": "chip", "heat": "5 W"}, {"name": "case"}, {"name": "sink"}, ROOM],
        [
            {"from": "chip", "to": "case", "resistance": "2 K/W"},
            {"from": "case", "to": "sink", "resistance": "0.5 K/W"},
            {"from": "sink", "to": "room", "resistance": "10 K/W"},
        ],
    )
    assert answer["ok"]
    assert answer["values_used"]["links"].startswith(
        "from chip, to case, resistance 2 K/W; from case"
    )
    assert answer["results"]["settles_at_degC"] == {
        "chip": 87.5,
        "case": 77.5,
        "sink": 75.0,
        "room": 25.0,
    }


def test_a_network_has_a_size(tmp_path):
    nodes = [ROOM] + [{"name": f"n{i}", "heat": 1} for i in range(60)]
    links = [{"from": f"n{i}", "to": "room", "resistance": 1} for i in range(60)]
    assert "at most 60 nodes" in _network(tmp_path, nodes, links)["error"]
    assert _network(tmp_path, nodes[:-1], links[:-1])["ok"]


def test_a_wall_of_two_layers_and_a_plate_that_only_radiates(tmp_path):
    area = {"area": "10 m^2"}
    answer = _network(
        tmp_path,
        [
            {"name": "in", "fixed_temperature": "20 degC"},
            {"name": "between"},
            {"name": "out", "fixed_temperature": "0 degC"},
        ],
        [
            {
                "from": "in",
                "to": "between",
                "conductivity": "0.7 W/(m*K)",
                "length": "25 cm",
                **area,
            },
            {
                "from": "between",
                "to": "out",
                "conductivity": "0.035 W/(m*K)",
                "length": "5 cm",
                **area,
            },
        ],
    )
    first, second = 0.25 / 7, 0.05 / 0.35
    assert answer["results"]["settles_at_degC"]["between"] == pytest.approx(
        20 - 20 * first / (first + second), abs = 1e-3
    )
    answer = _network(
        tmp_path,
        [{"name": "plate", "heat": "200 W"}, ROOM],
        [
            {
                "from": "plate",
                "to": "room",
                "emissivity": "0.9",
                "area": "0.2 m^2",
            }
        ],
    )
    alone = (200 / (0.9 * 5.670374419e-8 * 0.2) + 298.15**4) ** 0.25 - 273.15
    assert answer["results"]["settles_at_degC"]["plate"] == pytest.approx(alone, abs = 5e-3)


def test_the_course_in_time_is_the_exponential(tmp_path):
    answer = _network(
        tmp_path,
        [{"name": "block", "heat": "10 W", "heat_capacity": "900 J/K"}, ROOM],
        [{"from": "block", "to": "room", "resistance": "4 K/W"}],
        duration = "1 h",
    )
    after = answer["results"]["after_3600_s_degC"]["block"]
    assert after == pytest.approx(25 + 40 * (1 - math.exp(-1)), abs = 0.005)
    rows = (tmp_path / "thermal/net/data.csv").read_text().splitlines()
    assert rows[0] == "s,block degC,room degC" and len(rows) == 202
    for row in rows[1::20]:
        when, block, _ = map(float, row.split(","))
        assert block == pytest.approx(25 + 40 * (1 - math.exp(-when / 3600)), abs = 0.005)


@pytest.mark.parametrize(
    ("nodes", "links", "said"),
    [
        ([{"name": "a", "heat": "5 W"}], [], "links"),
        (
            [{"name": "a", "heat": "5 W"}, {"name": "b"}],
            [{"from": "a", "to": "b", "resistance": "1 K/W"}],
            "fixed temperature",
        ),
        (
            [{"name": "lamp", "heat": "5 W"}, {"name": "b"}, ROOM],
            [{"from": "b", "to": "room", "resistance": "1 K/W"}],
            "no way for the heat out of: lamp",
        ),
        (
            [{"name": "a"}, ROOM],
            [{"from": "a", "to": "room", "area": "1 m^2"}],
            "give one of resistance, conductivity",
        ),
        (
            [{"name": "a"}, ROOM],
            [{"from": "a", "to": "room", "conductivity": "1 W/(m*K)"}],
            "conductivity needs area and length too",
        ),
        (
            [{"name": "a"}, ROOM],
            [{"from": "a", "to": "room", "resistance": "1 K/W", "air_flow": "1 m^3/h"}],
            "two ways are two links",
        ),
        (
            [{"name": "a"}, ROOM],
            [{"from": "a", "to": "attic", "resistance": "1 K/W"}],
            "no node of that name",
        ),
        (
            [{"name": "a"}, {"name": "A"}, ROOM],
            [{"from": "a", "to": "room", "resistance": "1 K/W"}],
            "a name of its own",
        ),
    ],
)
def test_a_network_that_means_nothing_is_refused(tmp_path, nodes, links, said):
    answer = _network(tmp_path, nodes, links)
    assert not answer["ok"] and said in json.dumps(answer)


# ---------------------------------------------------------------- something warm in a box


def test_a_box_cooled_by_a_fan_alone(tmp_path):
    answer = _box(
        tmp_path,
        faces_against_something = list(thermal._FACES),
        fan_flow = "50 m^3/h",
        low_opening = "0 cm^2",
    )
    air = 353.05 / 298.15 * 1006
    expected = 100 / (air * 50 / 3600)
    assert answer["results"]["above_the_room_degC"] == pytest.approx(expected, rel = 1e-3)
    assert any("only if there is an opening" in one for one in answer["notes"])


def test_a_box_cooled_by_the_air_that_rises_alone(tmp_path):
    from scipy.optimize import brentq

    answer = _box(
        tmp_path,
        faces_against_something = list(thermal._FACES),
        low_opening = "200 cm^2",
        high_opening = "100 cm^2",
        opening_distance = "40 cm",
    )

    def heat(rise):
        inside = 298.15 + rise
        # Half pressures of the column of warm air at the two openings: rho/2 (V/(0.6 A))^2 each.
        flow = math.sqrt(2 * 9.80665 * 0.4 * rise / inside) / math.sqrt(
            (0.6 * 0.02) ** -2 + (0.6 * 0.01) ** -2
        )
        return 353.05 / 298.15 * 1006 * flow * rise

    expected = brentq(lambda rise: heat(rise) - 100, 0.1, 500)
    assert answer["results"]["above_the_room_degC"] == pytest.approx(expected, rel = 1e-3)


def test_a_closed_box_against_equations_written_again(tmp_path):
    from scipy.optimize import fsolve

    answer = _box(
        tmp_path,
        faces_against_something = ["bottom", "left", "right", "back"],
        material = "mdf",
        wall_thickness = "20 mm",
    )
    room, area_top, area_front, wall = 298.15, 0.24, 0.30, 0.13 / 0.02

    def still(c, area, length, gap):
        return c * area * abs(gap) ** 1.25 / length**0.25 * (1 if gap > 0 else -1)

    def equations(t):
        inside, a, b, c, d = t
        out = lambda one, area: 0.9 * 5.670374419e-8 * area * (one**4 - room**4)
        top_in, top_wall = still(1.32, area_top, 0.4, inside - a), wall * area_top * (a - b)
        front_in, front_wall = still(1.42, area_front, 0.5, inside - c), wall * area_front * (c - d)
        return [
            top_in + front_in - 100,
            top_in - top_wall,
            top_wall - still(1.32, area_top, 0.4, b - room) - out(b, area_top),
            front_in - front_wall,
            front_wall - still(1.42, area_front, 0.5, d - room) - out(d, area_front),
        ]

    found = fsolve(equations, [380, 350, 320, 350, 320], xtol = 1e-12)
    assert max(map(abs, equations(found))) < 1e-6
    assert answer["results"]["above_the_room_degC"] == pytest.approx(found[0] - room, rel = 1e-3)


def test_what_would_be_enough_is_enough_and_not_by_much(tmp_path):
    first = _box(tmp_path)
    key = next(k for k in first["results"] if k.startswith("enough_for_the_limit"))
    for label, field in (("expected", "expected"), ("worst_case", "to")):
        enough = first["results"][key][label]
        area = enough["openings"]["low_one_free_area_cm2"]
        flow = enough["or_a_fan"]["that_really_moves_m3_per_hour"]
        for given in (
            lambda k: {"low_opening": f"{area * k} cm^2", "high_opening": f"{area * k} cm^2"},
            lambda k: {"fan_flow": f"{flow * k} m^3/h"},
        ):
            for more, over in ((1.02, False), (0.9, True)):
                got = _box(tmp_path, **given(more))
                assert (got["results"]["inside_air_when_it_settles_degC"][field] > 35) is over


def test_the_front_open_is_the_box_with_that_opening(tmp_path):
    key = "inside_air_with_the_whole_front_open_degC"
    first = _box(tmp_path, single_opening = "60 cm^2")["results"][key]
    open_front = _box(
        tmp_path,
        faces_against_something = ["bottom", "back", "front"],
        single_opening = "3000 cm^2",
        opening_height = "50 cm",
    )["results"]
    assert first == open_front["inside_air_when_it_settles_degC"]
    assert key not in open_front


def test_the_remedies_are_said_as_they_are_bought(tmp_path):
    results = _box(tmp_path)["results"]["enough_for_the_limit_in_place_of_the_present_openings"]
    assert results["where"].endswith("top, left, right, front. NOT on: bottom, back")
    openings, fan = results["expected"]["openings"], results["expected"]["or_a_fan"]
    assert openings["low_one_free_area_cm2"] == openings["high_one_free_area_cm2"]
    side = openings["each_like_a_square_with_a_side_of_cm"]
    assert side**2 == pytest.approx(openings["low_one_free_area_cm2"], rel = 0.05)
    assert fan["label_should_say_at_least_m3_per_hour"] == pytest.approx(
        2 * fan["that_really_moves_m3_per_hour"], rel = 0.05
    )
    assert fan["blowing_out_high_on"] == "top or left or right or front"


def test_more_heat_is_hotter_and_more_ways_out_are_cooler(tmp_path):
    def rise(**inputs):
        return _box(tmp_path, **inputs)["results"]["above_the_room_degC"]

    plain = rise()
    assert rise(heat = "200 W") > plain
    assert rise(single_opening = "60 cm^2") < plain
    assert rise(faces_against_something = ["bottom", "left", "right", "front", "back"]) > plain
    assert rise(material = "steel", wall_thickness = "1 mm") < plain
    assert rise(single_opening = "60 cm^2", fan_flow = "20 m^3/h") < rise(single_opening = "60 cm^2")
    assert rise(single_opening = "60 cm^2", fan_flow = "1 m^3/h") < rise(single_opening = "60 cm^2")


def test_the_range_holds_what_is_expected_and_grows_with_what_is_not_known(tmp_path):
    def spread(**inputs):
        found = _box(tmp_path, **inputs)["results"]["inside_air_when_it_settles_degC"]
        assert found["from"] < found["expected"] < found["to"]
        return found["to"] - found["from"]

    assert spread(heat = "50..150 W", room_temperature = "20..30 degC") > spread() > 5


@pytest.mark.parametrize(
    ("inputs", "said"),
    [
        ({"heat": "0.5 W"}, "stays below"),
        ({"heat": "300 W"}, "goes over"),
        ({"heat": "2..60 W"}, "uncertain"),
        ({"room_temperature": "36 degC"}, "goes over"),
    ],
)
def test_the_verdict(tmp_path, inputs, said):
    assert _box(tmp_path, **inputs)["results"]["limit"].startswith(said)


def test_a_room_already_at_the_limit_has_no_remedy(tmp_path):
    results = _box(tmp_path, room_temperature = "36 degC")["results"]
    key = next(k for k in results if k.startswith("enough_for_the_limit"))
    assert "no opening or fan" in results[key]["none"]


def test_a_sealed_box_with_no_way_out_is_refused(tmp_path):
    answer = _box(tmp_path, faces_against_something = list(thermal._FACES))
    assert not answer["ok"] and "nothing lets the heat out" in answer["error"]


@pytest.mark.parametrize("heat", ["21 W", "2 kW"])
def test_heat_with_almost_no_way_out_is_not_a_temperature(tmp_path, heat):
    faces = list(thermal._FACES)
    answer = _box(tmp_path, heat = heat, faces_against_something = faces, single_opening = "0.3 cm^2")
    assert not answer["ok"] and "almost no way out" in answer["error"]
    assert not list(tmp_path.iterdir())


def test_files_say_how_it_was_done_and_can_be_done_again(tmp_path):
    answer = _box(tmp_path, heat = "80..120 W")
    for name in answer["files"]:
        assert (tmp_path / name).stat().st_size > 200
    model = json.loads((tmp_path / "thermal/box/model.json").read_text())
    assert model["inputs"]["heat"] == "80..120 W" and len(model["assumed"]) >= 4
    again = _box(tmp_path, **model["inputs"])
    assert again["results"] == answer["results"]
    # The sum of what enters each inner node of the saved model is what leaves it.
    out = {node["name"]: node.get("heat", 0) for node in model["nodes"]}
    for link in model["links"]:
        out[link["a"]] -= link["heat_W"]
        out[link["b"]] += link["heat_W"]
    assert out.pop("room") == pytest.approx(100, abs = 1e-3)
    assert all(abs(left) < 1e-3 for left in out.values())
    assert str(tmp_path) not in json.dumps(model)


def test_two_methods_that_do_not_agree_are_not_a_result(tmp_path, monkeypatch):
    right = thermal._by_bisection
    monkeypatch.setattr(thermal, "_by_bisection", lambda net: right(net) + 1)
    answer = _box(tmp_path)
    assert answer["ok"] is False
    assert [c["agrees"] for c in answer["checks"]][:2] == [True, False]


@needs_ngspice
def test_ngspice_finds_the_same_at_rest(tmp_path):
    for inputs in (
        {},
        {"single_opening": "60 cm^2", "fan_flow": "10 m^3/h"},
        {"material": "steel", "wall_thickness": "1 mm"},
    ):
        last = _box(tmp_path, **inputs)["checks"][-1]
        assert "ngspice" in last["check"] and last["agrees"], last


@needs_ngspice
def test_ngspice_finds_the_same_course(tmp_path):
    values = _job(tmp_path).values
    net = thermal._box(values)
    ours = thermal.in_time(net, 3600.0)
    theirs = thermal.by_ngspice(
        net, _job(tmp_path), programs.folder(str(tmp_path), "thermal", "t", ""), 3600.0
    )
    assert theirs is not None
    for name, value in theirs.items():
        assert ours[name][-1] == pytest.approx(value, abs = 0.05), name


def _job(workdir):
    return capability.read(thermal.ENCLOSURE, BOX, "t", str(workdir))


# ---------------------------------------------------------------- a beam that bends

SHELF = {
    "length": "90 cm",
    "width": "25 cm",
    "thickness": "18 mm",
    "material": "chipboard",
    "supports": "resting_at_both_ends",
    "spread_mass": "30 kg",
    "if_it_breaks": "only_things_are_damaged",
}
STIFF = 2.0e9 * 0.25 * 0.018**3 / 12
OWN = 0.25 * 0.018 * 650 * 9.80665  # N/m


def _beam(workdir, **inputs):
    return _asked(workdir, "beam_bending", {**SHELF, **inputs}, name = "shelf")


def test_a_shelf_of_books(tmp_path):
    answer = _beam(tmp_path)
    load = OWN + 30 * 9.80665 / 0.9
    results = answer["results"]
    assert answer["ok"]
    assert results["sag_mm"]["expected"] == pytest.approx(
        5e3 * load * 0.9**4 / (384 * STIFF), rel = 5e-3
    )
    stress = load * 0.9**2 / 8 * 0.009 / (0.25 * 0.018**3 / 12) / 1e6
    assert results["stress_MPa"] == pytest.approx(stress, rel = 5e-3)
    assert results["will_it_hold"].startswith("yes")
    assert results["sag"].startswith("over the limit from the first day")
    assert results["sag_after_years_mm"]["expected"] > 3 * results["sag_mm"]["expected"]
    assert any("sag_limit = length / 200" in one for one in answer["assumed"])


@pytest.mark.parametrize("material", ["pla", "petg"])
def test_a_printed_part_is_told_which_way_to_lie(tmp_path, material):
    side = [n for n in _beam(tmp_path, material = material)["notes"] if "lying on its side" in n]
    assert len(side) == 1
    assert not [n for n in _beam(tmp_path)["notes"] if "lying on its side" in n]


@pytest.mark.parametrize(
    ("supports", "spread", "point"),
    [
        ("resting_at_both_ends", 5 / 384, 1 / 48),
        ("fixed_at_both_ends", 1 / 384, 1 / 192),
        ("fixed_at_one_end", 1 / 8, 1 / 3),
    ],
)
def test_the_textbook_cases(tmp_path, supports, spread, point):
    answer = _beam(tmp_path, supports = supports, spread_mass = None, point_mass = "5 kg")
    sag = 1e3 * (spread * OWN * 0.9**4 + point * 5 * 9.80665 * 0.9**3) / STIFF
    assert answer["ok"] and answer["results"]["sag_mm"]["expected"] == pytest.approx(sag, rel = 5e-3)


@pytest.mark.parametrize("supports", beam.SUPPORTS)
@pytest.mark.parametrize(
    "at", ["0.001 cm", "13 cm", "30 cm", "45 cm", "45.0001 cm", "77.7 cm", "90 cm"]
)
def test_a_weight_anywhere_agrees_with_finite_elements(tmp_path, supports, at):
    answer = _beam(tmp_path, supports = supports, point_mass = "8 kg", point_position = at)
    assert answer["ok"], answer["checks"]


def test_a_steel_tube_and_a_round_bar(tmp_path):
    tube = {
        "section": "rectangular_tube",
        "width": "4 cm",
        "thickness": "40 mm",
        "wall": "2 mm",
        "material": "steel",
    }
    got = _beam(tmp_path, **tube, spread_mass = None, point_mass = "100 kg")["results"]
    second = (0.04**4 - 0.036**4) / 12
    own = (0.04**2 - 0.036**2) * 7850 * 9.80665
    sag = 1e3 * (5 * own * 0.9**4 / 384 + 980.665 * 0.9**3 / 48) / (210e9 * second)
    assert got["sag_mm"]["expected"] == pytest.approx(sag, rel = 5e-3)
    assert "sag_after_years_mm" not in got
    bar = _beam(
        tmp_path,
        section = "round_bar",
        thickness = "20 mm",
        material = "steel",
        spread_mass = None,
        point_mass = "10 kg",
    )
    second = math.pi * 0.02**4 / 64
    own = math.pi * 0.01**2 * 7850 * 9.80665
    sag = 1e3 * (5 * own * 0.9**4 / 384 + 98.0665 * 0.9**3 / 48) / (210e9 * second)
    assert bar["results"]["sag_mm"]["expected"] == pytest.approx(sag, rel = 5e-3)


def test_what_would_be_enough_for_the_shelf(tmp_path):
    enough = _beam(tmp_path)["results"]["enough_also_after_years"]["worst_case"]

    def fits(**inputs):
        found = _beam(tmp_path, sag_limit = "4.5 mm", **inputs)["results"]
        return found["sag"].startswith("within") and found["will_it_hold"].startswith("yes")

    thick, load = enough["thickness_mm"], enough["evenly_spread_load_kg"]
    assert fits(thickness = f"{thick * 1.01} mm") and not fits(thickness = f"{thick * 0.98} mm")
    assert fits(spread_mass = f"{load * 0.98} kg") and not fits(spread_mass = f"{load * 1.03} kg")


def test_the_sag_with_the_usual_remedies_is_worked_out_and_not_left_to_a_guess(tmp_path):
    """Asked about a shelf of books, Qwen said that half of them would bend it sixteen times less."""
    books = dict(length = "100 cm", spread_mass = "50 kg", thickness = "20 mm", width = "25 cm")
    now = _beam(tmp_path, **books)
    changed = now["results"]["sag_mm_if_changed"]
    # Each one is what the same question gives when it is asked with the change made.
    for name, change in {
        "half_the_weight": {"spread_mass": "25 kg"},
        "one_more_support_in_the_middle": {"length": "50 cm", "spread_mass": "25 kg"},
        "twice_as_thick": {"thickness": "40 mm"},
    }.items():
        again = _beam(tmp_path, **{**books, **change})["results"]
        assert changed[name]["now"] == pytest.approx(again["sag_mm"]["expected"], rel = 1e-2)
        assert changed[name]["after_years"] == pytest.approx(
            again["sag_after_years_mm"]["expected"], rel = 1e-2
        )
    share = changed["half_the_weight"]["now"] / now["results"]["sag_mm"]["expected"]
    assert 0.5 < share < 0.56  # the shelf's own weight stays
    assert any("never scale the sag by hand" in note for note in now["notes"])

    on_a_point = _beam(tmp_path, spread_mass = None, point_mass = "10 kg")["results"]
    assert "one_more_support_in_the_middle" not in on_a_point["sag_mm_if_changed"]
    out = _beam(tmp_path, supports = "fixed_at_one_end")["results"]
    assert "one_more_support_in_the_middle" not in out["sag_mm_if_changed"]
    # Where someone could get hurt no size is suggested, in any form.
    risky = _beam(tmp_path, if_it_breaks = "someone_could_get_hurt")
    assert "sag_mm_if_changed" not in risky["results"]


@pytest.mark.parametrize(
    ("inputs", "said"),
    [
        ({"section": "round_tube"}, "wall is missing"),
        ({"section": "round_tube", "wall": "10 mm"}, "full bar"),
        ({"width": None}, "width is missing"),
        ({"point_mass": "1 kg", "point_position": "95 cm"}, "past the end"),
        ({"spread_mass": "30 N"}, "must be kg"),
        ({"material": "glass"}, "one of"),
    ],
)
def test_a_beam_that_cannot_be_read(tmp_path, inputs, said):
    answer = _beam(tmp_path, **inputs)
    assert not answer["ok"] and said in answer["error"]
    assert not list(tmp_path.iterdir())


def test_where_people_can_get_hurt_a_qualified_person_comes_first(tmp_path):
    said = "qualified person"
    assert not any(said in one for one in _beam(tmp_path)["notes"])
    answer = _beam(tmp_path, if_it_breaks = "someone could get hurt")
    # Qwen, told only of the qualified person, allowed to cross on foot, and "just once, slowly" by car.
    assert said in answer["notes"][0] and "no use in the meantime" in answer["notes"][0]
    assert "enough_also_after_years" not in answer["results"]
    strong = _beam(tmp_path, if_it_breaks = "someone_could_get_hurt", thickness = "60 mm")["results"]
    assert (
        not strong["will_it_hold"].startswith("yes") and "not a go-ahead" in strong["will_it_hold"]
    )
    weak = _beam(tmp_path, if_it_breaks = "someone_could_get_hurt", spread_mass = "900 kg")["results"]
    assert weak["will_it_hold"] == "no, it breaks"
    asked = _asked(
        tmp_path, "beam_bending", {k: v for k, v in SHELF.items() if k != "if_it_breaks"}
    )
    assert not asked["ok"] and list(asked["missing"]) == ["if_it_breaks"]


def test_which_way_to_move_the_weight(tmp_path):
    ends = _beam(tmp_path)
    assert any("less near the supports" in one for one in ends["notes"])
    out = _beam(tmp_path, supports = "fixed_at_one_end")
    assert any("more towards the free end" in one for one in out["notes"])

    def sag(**load):
        given = {k: v for k, v in SHELF.items() if k != "spread_mass"}
        answer = _asked(tmp_path, "beam_bending", {**given, "point_mass": "20 kg", **load})
        return answer["results"]["sag_mm"]["expected"]

    assert sag(point_position = "10 cm") < sag(point_position = "30 cm") < sag()


def test_a_part_of_a_building_is_not_worked_out(tmp_path):
    answer = _beam(tmp_path, if_it_breaks = "part_of_a_building", material = "steel")
    assert not answer["ok"] and "results" not in answer and "structural engineer" in answer["error"]
    # A student's exercise on a floor beam is not somebody's wall.
    for said in (answer["error"], catalogue.NOT_HERE):
        assert "from a course or a book" in said
        # Asked twice, with Python offered, Qwen called it an exercise and named the section.
        assert "insist" in said and "the cost" in said
    assert not list(tmp_path.iterdir())


def test_the_needed_inputs_are_named_before_the_first_call():
    """Qwen skipped the form and made up the names of the inputs, in Italian, in five problems out of five. With the
    names known it lost the call on the words: "cantilever" for how a bracket is held."""
    said = catalogue.TOOL["function"]["description"]
    for one in catalogue.CAPABILITIES.values():
        needed = [
            f"{i.name} ({'|'.join(i.choices)})" if i.choices else i.name
            for i in one.inputs
            if i.needed
        ]
        assert not needed or f"inputs {', '.join(needed)}" in said


def test_every_chat_with_tools_reads_what_is_not_to_be_sized():
    """Refused by the tool, Qwen worked out the beam for a bearing wall by itself, in Python."""
    from routes.inference import _build_tool_action_nudge

    terminal = {"type": "function", "function": {"name": "terminal"}}
    tools = [terminal, catalogue.TOOL, calculate.TOOL]
    nudge = _build_tool_action_nudge(tools = tools, model_name = "unsloth/Qwen4-35B-A3B-GGUF")
    assert catalogue.NOT_HERE in nudge and "wall to remove" in nudge and service.TIP in nudge
    without = _build_tool_action_nudge(
        tools = [terminal, calculate.TOOL], model_name = "unsloth/Qwen4-35B-A3B-GGUF"
    )
    assert catalogue.NOT_HERE not in without
    assert "parts of a building" in catalogue.TOOL["function"]["description"]


def test_it_breaks(tmp_path):
    results = _beam(tmp_path, spread_mass = "900 kg")["results"]
    assert results["will_it_hold"] == "no, it breaks"
    assert results["times_stronger_than_needed_in_the_worst_case"] < 1


# ---------------------------------------------------------------- in the chat


def test_the_stop_button_stops_it(tmp_path):
    import threading

    stopped = threading.Event()
    stopped.set()
    answer = programs.guarded(
        lambda: catalogue.simulate(
            {"capability": "enclosure_temperature", "inputs": BOX}, str(tmp_path), stopped
        )
    )
    assert not answer["ok"] and "stopped" in answer["error"]


def test_who_decides_what_may_run_sees_the_tool_inside():
    from core.inference.tools import is_high_risk_tool_call, is_potentially_unsafe_tool_call

    def asks(**call):
        return (
            is_potentially_unsafe_tool_call("engineering", call),
            is_high_risk_tool_call("engineering", call),
        )

    assert asks() == (False, False)
    assert asks(capability = "enclosure_temperature") == (False, False)
    assert asks(capability = "calculate", inputs = {"steps": ["1 V"]}) == (False, False)
    assert asks(capability = "enclosure_temperature", inputs = BOX) == (True, False)
    harmless = {"name": "a", "testbench": "initial $finish;"}
    calls_out = {"name": "a", "testbench": 'initial $system("id");'}
    assert asks(capability = "simulate_digital", inputs = harmless) == (True, False)
    assert asks(capability = "simulate_digital", inputs = calls_out) == (True, True)
    assert asks(capability = "simulate_digital", inputs = json.dumps(calls_out)) == (True, True)
    assert asks(capability = "simulate_digital", **calls_out) == (True, True)


def test_offered_in_every_chat_with_tools_whatever_the_words():
    from types import SimpleNamespace

    from routes.inference import _engineering_tools

    said = "Vorrei mettere il PC in un mobile e capire se si scalderà troppo"
    message = SimpleNamespace(
        role = "user", model_dump = lambda include: {"role": "user", "content": said}
    )
    names = [
        t["function"]["name"]
        for t in _engineering_tools(SimpleNamespace(session_id = "t", messages = [message]))
    ]
    assert names == ["engineering"]


def test_through_the_door_of_every_tool(tmp_path, monkeypatch):
    """The way a model's call really goes, down to the files in the chat's folder."""
    from core.inference import tools
    from core.inference.tool_loop_controller import strip_result_for_model

    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(tmp_path))
    said = tools.execute_tool("engineering", {}, session_id = "t")
    assert "disciplines" in said
    form = tools.execute_tool(
        "engineering", {"capability": "enclosure_temperature"}, session_id = "t"
    )
    assert "how_to_find_it" in form and not list(tmp_path.iterdir())
    call = {"capability": "enclosure_temperature", "inputs": BOX, "name": "tv"}
    result = tools.execute_tool("engineering", call, session_id = "t")
    answer = json.loads(strip_result_for_model(result, "engineering"))
    assert answer["ok"] and (tmp_path / "thermal/tv/plot.png").is_file()
    offered = json.loads(result.partition("\n__FILES__:")[2])
    assert "thermal/tv/plot.png" in [entry["name"] for entry in offered]
    wrong = tools.execute_tool("engineering", {**call, "inputs": {"heat": "3 V"}}, session_id = "t")
    assert wrong.startswith("Error") and "heat is in V" in wrong


def test_what_the_chat_shows_while_it_runs():
    from core.inference.tool_loop_controller import status_for_tool
    assert "needed: beam bending" in status_for_tool("engineering", {"capability": "beam_bending"})
    assert status_for_tool(
        "engineering", {"capability": "beam_bending", "inputs": {"length": 3}}
    ) == ("Working out: beam bending")


def test_the_tool_stays_short():
    """It is read at the start of every chat: past this it is time to list the disciplines only."""
    assert len(json.dumps(catalogue.TOOL)) < 2600


def test_what_people_often_give_is_named_too_and_words_do_not_lose_the_call(tmp_path):
    """ "I would not like more than 45 degrees": it called that max_allowed_internal_temperature, and sent the question along."""
    said = catalogue.TOOL["function"]["description"]
    assert "room_temperature; also limit)" in said
    answer = catalogue.simulate(
        {
            "capability": "enclosure_temperature",
            "inputs": {
                "heat": "80 W",
                "width": "60 cm",
                "height": "40 cm",
                "depth": "30 cm",
                "room_temperature": "30 degC",
                "limit": "45 degC",
                "question": "Is the sheet metal enough, or does it need a fan of 20 m3/h?",
            },
        },
        str(tmp_path),
    )
    assert answer["ok"] and answer["results"]["limit_degC"] == 45
    assert any("question" in one for one in answer["assumed"])
    refused = catalogue.simulate(
        {
            "capability": "enclosure_temperature",
            "inputs": {"heat": "80 W", "max_inside": "45 degC"},
        },
        str(tmp_path),
    )
    assert not refused["ok"] and refused["error"].startswith("no input max_inside; there are: heat")


def test_a_room_that_stays_warm_says_what_it_uses_in_a_day(tmp_path):
    """Two fixed temperatures and "how much a day": the call was refused for want of a heat capacity."""
    answer = _network(
        tmp_path,
        [
            {"name": "room", "fixed_temperature": "20 degC"},
            {"name": "outside", "fixed_temperature": "2 degC"},
        ],
        [
            {"from": "room", "to": "outside", "coefficient": "0.6 W/(m^2*K)", "area": "24 m^2"},
            {"from": "room", "to": "outside", "air_flow": "27 m^3/h"},
        ],
        duration = "24 h",
    )
    assert answer["ok"]
    used = answer["results"]["heat_over_86400_s_kWh"]
    assert used["1 room to outside"] == pytest.approx(0.6 * 24 * 18 * 24 / 1000, rel = 0.01)
    assert any("at rest" in one for one in answer["assumed"])


@pytest.mark.parametrize(
    "said, read",
    [
        ("10 cm dal muro", 0.1),
        ("10 cm (from the wall)", 0.1),
        ("10 cm, from the fixed end", 0.1),
        ("8 to 10 cm from the wall", (0.08, 0.1)),
        ("10 cm", 0.1),
        ("10 cm each", None),
        ("10 cm from each other", None),
        ("10 cm per shelf", None),
        ("10 cm x 2 from the wall", None),
        ("10 cm dal muro per ogni lato", None),
        ("10 cm dal muro 20", None),
        ("dal muro", None),
    ],
)
def test_where_a_thing_is_may_follow_the_number_but_not_what_changes_it(said, read):
    """Seen live three times: "1.5 kg concentrated ..." and "10 cm from the wall" lost the first call."""
    from core.engineering import capability

    field = capability.Input("point_position", "where", "cm", least = 0)
    if read is None:
        with pytest.raises(programs.EngineeringError):
            capability._ends(field, said)
        return
    ends = read if isinstance(read, tuple) else (read, read)
    assert capability._ends(field, said) == pytest.approx(ends)


def test_a_weight_said_with_how_it_lies():
    from core.engineering import capability
    field = capability.Input("point_mass", "weight", "kg", least = 0)
    for said in ("1.5 kg concentrato a 10 cm", "1,5 kg concentrato in punta", "1.5 kg in total"):
        if "10" in said:
            with pytest.raises(programs.EngineeringError):
                capability._ends(field, said)
        else:
            assert capability._ends(field, said) == pytest.approx((1.5, 1.5))


HOOK = {
    "length": "50 mm",
    "supports": "fixed_at_one_end",
    "thickness": "14 mm",
    "width": "25 mm",
    "material": "pla",
    "point_mass": "6 kg",
    "if_it_breaks": "only_things_are_damaged",
}


@pytest.mark.parametrize(
    "where",
    [
        "tip",
        "free end",
        "In punta",
        "end of the arm",
        "at the tip of the hook",
        "sulla punta del gancio",
    ],
)
def test_a_weight_at_the_tip_is_where_it_goes_by_itself(tmp_path, where):
    """Seen live: 'tip', then 'free end', two calls lost on a hook."""
    plain = _asked(tmp_path, "beam_bending", HOOK, name = "hook")
    assert plain["ok"], plain
    said = _asked(tmp_path, "beam_bending", {**HOOK, "point_position": where}, name = "hook")
    assert said["results"] == plain["results"]


def test_a_word_for_another_place_is_not_guessed(tmp_path):
    # The middle of a hook is not where its weight goes by itself, and a shelf on two supports has no tip.
    said = _asked(tmp_path, "beam_bending", {**HOOK, "point_position": "middle"}, name = "hook")
    assert not said["ok"] and "point_position" in said["error"]
    both = {**HOOK, "supports": "resting_at_both_ends"}
    assert not _asked(tmp_path, "beam_bending", {**both, "point_position": "tip"}, name = "a")["ok"]
    assert _asked(tmp_path, "beam_bending", {**both, "point_position": "middle"}, name = "a")["ok"]


def test_a_name_without_its_last_letter(tmp_path):
    given = {("support" if k == "supports" else k): v for k, v in HOOK.items()}
    assert _asked(tmp_path, "beam_bending", given, name = "hook")["ok"]
    # Both written: which one is meant is not guessed.
    twice = _asked(tmp_path, "beam_bending", {**HOOK, "support": "fixed_at_both_ends"}, name = "hook")
    assert not twice["ok"] and "no input support" in twice["error"]
