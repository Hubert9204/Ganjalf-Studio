# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: how long something stays hot or cold, or takes to warm up: a water heater switched off for the night,
a pot with its lid, a tank, a bottle.

The contents are one temperature, the insulation and the surface let the heat through (the network of
``thermal``); the same course is worked out again with another method that shares only the data.
"""

from __future__ import annotations

import csv
import json
import math
from typing import Any, Optional

from . import programs, thermal
from .capability import Capability, Input, Job, rounded
from .programs import EngineeringError
from .thermal import SIGMA, ZERO, Link, Network, Node

# Density kg/m^3, specific heat J/(kg K).
CONTENTS = {"water": (990.0, 4186.0), "oil": (900.0, 1950.0)}
# Conductivity W/(m K): usual values of dry, new material.
INSULATION = {
    "none": None,
    "polyurethane_foam": 0.028,
    "polystyrene_or_neoprene": 0.038,
    "wool_or_fabric": 0.042,
    "cork_or_wood": 0.10,
}
# (conductivity, exchange with the air, what gets out by lid, pipes and supports): slow, expected and fast loss.
_SLOW, _EXPECTED, _FAST = (0.9, 0.7, 1.0), (1.0, 1.0, 1.15), (1.25, 1.4, 1.5)


def _links(v: dict, way: tuple[float, float, float]) -> tuple[list[Link], float]:
    """The ways of the heat from the contents to the room, and the heat the contents hold per kelvin."""
    density, specific = CONTENTS[v["contents"]]
    # A cylinder twice as tall as it is wide, unless the surface is given.
    wide = (2 * v["volume"] / math.pi) ** (1 / 3)
    inner = v["surface"] or 2.5 * math.pi * wide**2
    thick = v["insulation_thickness"] or 0.0
    # The outer surface of what is insulated is larger: the same solid, thicker all around.
    outer = inner * (1 + 2 * thick / wide) ** 2
    conductivity = INSULATION[v["insulation"]]
    if conductivity is None:
        through = 5000.0 * inner
    else:
        through = conductivity * way[0] * math.sqrt(inner * outer) / thick * way[2]
    tall = 2 * wide + 2 * thick
    links = [
        Link("contents", "surface", "conduction", through),
        Link("surface", "room", "convection", 1.42 * way[1] * outer * tall**-0.25, 1.25),
        Link("surface", "room", "radiation", 0.9 * SIGMA * outer),
    ]
    return links, density * specific * v["volume"]


def _course(
    v: dict,
    way: tuple,
    seconds: float,
    cancel_event: Any = None,
) -> dict:
    links, holds = _links(v, way)
    net = Network(
        (
            Node("contents", v["heating_power"] or 0.0, holds, start = v["start_temperature"]),
            Node("surface", start = v["room_temperature"]),
            Node("room", fixed = v["room_temperature"]),
        ),
        tuple(links),
    )
    return thermal.in_time(net, seconds, cancel_event)


def _lost(v: dict, way: tuple, contents: float) -> float:
    """The heat, W, that the contents at this temperature give to the room, the surface found by halving."""
    (inside, *outside), _ = _links(v, way)
    room = v["room_temperature"]
    low, high = min(contents, room), max(contents, room)
    for _ in range(60):
        middle = (low + high) / 2
        if inside.flow(contents, middle) > sum(k.flow(middle, room) for k in outside):
            low = middle
        else:
            high = middle
    return inside.flow(contents, (low + high) / 2)


def _again(v: dict, way: tuple, seconds: float) -> float:
    """The last temperature by fourth-order steps of one equation."""
    holds = _links(v, way)[1]

    def change(contents: float) -> float:
        return ((v["heating_power"] or 0.0) - _lost(v, way, contents)) / holds

    at, step = v["start_temperature"], seconds / 120
    for _ in range(120):
        a = change(at)
        b = change(at + a * step / 2)
        c = change(at + b * step / 2)
        d = change(at + c * step)
        at += step * (a + 2 * b + 2 * c + d) / 6
    return at


def _switched_off(v: dict, cases: list, ends: list[float], last: float, seconds: float) -> dict:
    """What keeping it hot takes, and what leaving it off for the time given really saves."""

    def of(case: dict, way: tuple, end: float) -> tuple[float, float, float, float]:
        keeping = _lost(case, way, case["start_temperature"])
        # What was lost meanwhile has to be put back.
        back = _links(case, way)[1] * (case["start_temperature"] - end)
        saved = keeping * seconds - back
        return (
            keeping * 86.4e3 / 3.6e6,
            back / 3.6e6,
            saved / 3.6e6,
            100 * saved / (keeping * 86.4e3),
        )

    mine = of(v, _EXPECTED, last)
    all_of = [of(*case, end) for case, end in zip(cases, ends)]
    hours = f"{seconds / 3600:.4g}"
    names = (
        "to_keep_it_at_the_start_temperature_kWh_per_day",
        f"to_warm_it_up_again_after_{hours}_hours_off_kWh",
        f"saved_by_{hours}_hours_off_kWh",
        f"saved_by_{hours}_hours_off_percent_of_a_day",
    )
    return {
        name: {
            "expected": rounded(mine[i], 3),
            "from": rounded(min(one[i] for one in all_of), 3),
            "to": rounded(max(one[i] for one in all_of), 3),
        }
        for i, name in enumerate(names)
    }


def _reaches(course: dict, wanted: float) -> Optional[float]:
    start = course["contents"][0]
    side = math.copysign(1.0, wanted - start) if wanted != start else 0.0
    if not side:
        return 0.0
    for i, value in enumerate(course["contents"][1:], 1):
        if (value - wanted) * side >= 0:
            before, when = course["contents"][i - 1], course["s"][i - 1]
            return when + (course["s"][i] - when) * (wanted - before) / (value - before)
    return None


def _keeps(job: Job) -> dict:
    v = dict(job.values)
    if INSULATION[v["insulation"]] is not None and not v["insulation_thickness"]:
        raise EngineeringError("insulation_thickness is missing: how thick the insulation is")
    if INSULATION[v["insulation"]] is None:
        v["insulation_thickness"] = 0.0
    for name in ("start_temperature", "wanted_temperature"):
        if v[name] is not None and not ZERO < v[name] < ZERO + 100 and v["contents"] == "water":
            raise EngineeringError(f"{name}: water freezing or boiling is not worked out here")
    seconds = v["duration"]
    notes = []
    # A heater asked to hold the temperature it already has is one with a thermostat, not one left on for good.
    held = bool(
        v["heating_power"]
        and v["wanted_temperature"] is not None
        and abs(v["wanted_temperature"] - v["start_temperature"]) < 1
        and v["start_temperature"] > v["room_temperature"] + 1
    )
    off = {"heating_power": None, "wanted_temperature": None} if held else {}
    v.update(off)
    if held:
        notes.append(
            "Read as a heater with a thermostat: the temperatures are those with it switched off for the time given, "
            "and to_keep_it_... is what it takes left on. Its power does not change that energy"
        )
    cases = [
        ({**corner, "insulation_thickness": corner["insulation_thickness"] or 0.0, **off}, way)
        for corner in job.corners()
        for way in (_SLOW, _FAST)
    ]
    best = _course(v, _EXPECTED, seconds, job.cancel_event)
    courses = [_course(c, way, seconds, job.cancel_event) for c, way in cases]
    ends = [c["contents"][-1] for c in courses]
    last = best["contents"][-1]
    if v["contents"] == "water" and max(*ends, last) > ZERO + 100:
        raise EngineeringError(
            "left on all this time the water would boil. For what keeping it hot takes or switching it off saves, leave "
            "heating_power out; to know when it is warm, give the wanted_temperature and a duration just longer than it "
            "takes"
        )
    links, holds = _links(v, _EXPECTED)
    hours = f"{seconds / 3600:.4g}"
    results: dict[str, Any] = {
        f"after_{hours}_hours_degC": {
            "expected": rounded(last - ZERO, 3),
            "from": rounded(min(ends) - ZERO, 3),
            "to": rounded(max(ends) - ZERO, 3),
        },
        "energy_gained_or_lost_by_the_contents_kWh": rounded(
            holds * (last - v["start_temperature"]) / 3.6e6, 3
        ),
    }
    if not v["heating_power"] and v["start_temperature"] > v["room_temperature"] + 1:
        results.update(_switched_off(v, cases, ends, last, seconds))
        night = 8 * 3600.0
        if abs(seconds - night) > 60:
            # Asked about the night, Qwen gave 24 hours and spoke of the night with that saving.
            off = [_course(c, way, night, job.cancel_event)["contents"][-1] for c, way in cases]
            mine = _course(v, _EXPECTED, night, job.cancel_event)["contents"][-1]
            for name, value in _switched_off(v, cases, off, mine, night).items():
                if name.startswith("saved"):
                    results[f"a_night_{name}"] = value
        notes.append(
            "Left off, it does not save the heat of those hours: nearly all of it has to be put back afterwards. The "
            "saving is only saved_by_..._kWh. Cost = kWh x the price on the user's bill: ask for it, or say which one "
            "you assumed. A cheaper night price is another matter. "
            "Work the money out with a tool and look at its size: 0.1 kWh is a few cents"
        )
    wanted = v["wanted_temperature"]
    if wanted is not None:
        # Beyond the time asked for, the answer may still be there: looked for up to twenty times as long.
        def when(course: dict, case: dict, way: tuple) -> Optional[float]:
            found = _reaches(course, wanted)
            return (
                found if found is not None else _reaches(_course(case, way, seconds * 20), wanted)
            )

        times = [when(c, *one) for c, one in zip(courses, cases)]
        own = when(best, v, _EXPECTED)
        never = f"not within {seconds * 20 / 3600:.4g}"
        known = [t for t in times if t is not None]
        results["hours_to_the_wanted_temperature"] = {
            "expected": rounded(own / 3600, 3) if own is not None else never,
            "from": rounded(min(known) / 3600, 3) if known else never,
            "to": rounded(max(known) / 3600, 3) if len(known) == len(times) else never,
        }
    second = _again(v, _EXPECTED, seconds)
    checks = [
        thermal._agrees(
            "one equation in fourth-order steps instead of the network",
            last,
            second,
            v["room_temperature"],
        )
    ]
    # On a small change a tenth of a degree is what matters.
    checks[0]["agrees"] = abs(last - second) < 0.05
    directory = programs.folder(job.workdir, thermal.AREA, job.name, "this case")
    programs.remove(directory, "plot.png", "data.csv", "model.json", "network.cir")
    _save(directory, job, best, courses, links, holds, wanted, checks)
    place = f"{thermal.AREA}/{directory.name}/"
    return {
        "ok": checks[0]["agrees"],
        "results": results,
        "notes": notes,
        "checks": checks,
        "files": [place + n for n in ("model.json", "data.csv", "plot.png")],
        "plot": place + "plot.png",
    }


def _save(directory, job: Job, best, courses, links, holds, wanted, checks) -> None:
    low = [min(row) - ZERO for row in zip(*(c["contents"] for c in courses))]
    high = [max(row) - ZERO for row in zip(*(c["contents"] for c in courses))]
    expected = [value - ZERO for value in best["contents"]]
    hours = [s / 3600 for s in best["s"]]
    with programs.create(directory / "data.csv") as handle:
        table = csv.writer(handle)
        table.writerow(["hours", "expected_degC", "lowest_degC", "highest_degC"])
        for row in zip(hours, expected, low, high):
            table.writerow([f"{value:.5g}" for value in row])
    model = {
        "made_by": "Ganjalf, a preliminary calculation and not a measure",
        "inputs": dict(job.said),
        "assumed": list(job.assumed),
        "contents_hold_J_per_K": rounded(holds, 6),
        "links": [vars(k) for k in links],
        "checks": checks,
    }
    programs.write(directory / "model.json", json.dumps(model, ensure_ascii = False, indent = 1))

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize = (9, 3.8), dpi = 110, layout = "constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.fill_between(hours, low, high, alpha = 0.2, color = "tab:blue", linewidth = 0)
    axis.plot(hours, expected, color = "tab:blue", linewidth = 1.8)
    if wanted is not None:
        axis.axhline(wanted - ZERO, color = "tab:red", linewidth = 1.2, linestyle = "--")
    axis.set_xlabel("h")
    axis.set_ylabel("°C")
    axis.set_xlim(0, hours[-1])
    axis.grid(True, alpha = 0.3)
    axis.set_title(job.name, fontsize = 11)
    with programs.create(directory / "plot.png", "wb") as handle:
        figure.savefig(handle, format = "png")


KEEPS = Capability(
    name = "keeps_hot_or_cold",
    area = "thermal",
    what = "how long water or oil stays hot or cold, or takes to warm up, what keeping it hot "
    "costs and whether to switch it off: water heater, tank, closed pot, bottle",
    kind = "calculation",
    method = "the contents at one temperature, the heat through the insulation, then to the air by natural convection and "
    "radiation. The range has an insulation from 10 % better to 25 % worse, up to half as much again lost by lid, pipes "
    "and supports, and the ends of the values given",
    inputs = (
        Input(
            "volume",
            "how much there is inside",
            "L",
            needed = True,
            least = 0.05,
            most = 1e6,
            find = "written on the plate or the label",
        ),
        Input(
            "start_temperature",
            "of the contents at the start",
            "degC",
            needed = True,
            least = -40,
            most = 250,
            find = "the thermostat; a kitchen thermometer",
        ),
        Input(
            "room_temperature",
            "of the air around",
            "degC",
            needed = True,
            least = -40,
            most = 60,
            find = "a room thermometer",
        ),
        Input(
            "insulation",
            "what is around it. For a water heater polyurethane_foam",
            needed = True,
            choices = tuple(INSULATION),
            find = "none for bare metal, glass or plastic",
        ),
        Input(
            "insulation_thickness",
            "how thick",
            "mm",
            least = 1,
            most = 1000,
            find = "a common water heater has 20 to 40 mm",
        ),
        Input("contents", "what is inside", choices = tuple(CONTENTS), default = "water"),
        Input(
            "surface",
            "of the container, without the insulation; without it, a cylinder twice as tall as wide",
            "m^2",
            least = 0.001,
            most = 1e5,
        ),
        Input(
            "heating_power",
            "of the heater, only to know how long warming up takes: not for what keeping it hot costs",
            "W",
            least = 0,
            most = 1e7,
            find = "on its plate",
        ),
        Input(
            "wanted_temperature",
            "to know when it is reached",
            "degC",
            common = True,
            least = -40,
            most = 250,
        ),
        Input("duration", "how long", "h", default = "8 h", least = 0.01, most = 10000),
    ),
    gives = "the temperature after the given time and when the wanted one is reached, with a range, and the energy; what it "
    "takes a day to keep it hot, and what switching it off for that time saves; model, data and plot",
    checks = "the course again with another equation and other steps",
    limits = (
        "nobody draws water meanwhile: with new cold water it cools far more",
        "an open pot cools much faster, because of the steam; vacuum bottles are not worked out",
        "no freezing, boiling or cooking",
        "not for the safety of food, medicines, baby bottles or against legionella: follow their own rules",
    ),
    work = _keeps,
)
