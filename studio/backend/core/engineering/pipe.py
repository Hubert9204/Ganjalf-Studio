# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: water, air and other fluids in a pipe: how much passes with a given pressure, or how much pressure
and pumping power a flow needs.

The friction comes from the Colebrook relation, solved by itself; the second way is another published formula
(Churchill, one expression for every regime) with another search.
"""

from __future__ import annotations

import csv
import json
import math
from typing import Any, Callable, Optional

from . import programs
from .capability import Capability, Input, Job, rounded
from .programs import EngineeringError

AREA = "fluids"
GRAVITY = 9.80665
# Between these the flow is neither calm nor fully rough, and may jump from one to the other.
_CALM, _ROUGH = 2300.0, 4000.0
# Roughness of the inner wall, m: usual values for new pipes; old iron and steel are many times worse.
WALLS = {
    "plastic_or_copper": 1.5e-6,
    "multilayer_or_pex": 7e-6,
    "new_steel": 4.5e-5,
    "galvanised_steel": 1.5e-4,
    "old_rusty_steel": 1.5e-3,
    "garden_hose": 1e-5,
}
FLUIDS = ("water", "air", "other")


def _water(kelvin: float) -> tuple[float, float]:
    """(density kg/m^3, viscosity Pa s) of liquid water at ordinary pressure, within 1 % from 0 to 100 degC."""
    t = kelvin - 273.15
    density = 999.97 * (1 - (t + 288.94) / (508929 * (t + 68.13)) * (t - 3.98) ** 2)
    return density, 2.414e-5 * 10 ** (247.8 / (kelvin - 140))


def _air(kelvin: float) -> tuple[float, float]:
    return 353.05 / kelvin, 1.716e-5 * (kelvin / 273.15) ** 1.5 * (273.15 + 110.4) / (
        kelvin + 110.4
    )


def _fluid(v: dict) -> tuple[float, float]:
    if v["fluid"] == "other":
        if v["density"] is None or v["viscosity"] is None:
            raise EngineeringError("for another fluid give density and viscosity")
        return v["density"], v["viscosity"]
    if v["fluid"] == "water" and not 273.15 <= v["temperature"] <= 373.15:
        raise EngineeringError("temperature: water is liquid between 0 and 100 degC")
    return (_water if v["fluid"] == "water" else _air)(v["temperature"])


def _colebrook(reynolds: float, rough: float) -> float:
    if reynolds < _CALM:
        return 64 / reynolds
    x = 8.0
    for _ in range(60):
        x = -2 * math.log10(rough / 3.7 + 2.51 * x / reynolds)
    turbulent = 1 / x**2
    if reynolds >= _ROUGH:
        return turbulent
    # In between, from one to the other without a jump, so that a flow can always be found.
    share = (reynolds - _CALM) / (_ROUGH - _CALM)
    return (1 - share) * 64 / _CALM + share * turbulent


def _churchill(reynolds: float, rough: float) -> float:
    a = (2.457 * math.log(1 / ((7 / reynolds) ** 0.9 + 0.27 * rough))) ** 16
    b = (37530 / reynolds) ** 16
    return 8 * ((8 / reynolds) ** 12 + (a + b) ** -1.5) ** (1 / 12)


def _drop(v: dict, flow: float, friction: Callable[[float, float], float]) -> dict[str, float]:
    """What ``flow`` in m^3/s costs along the pipe, without the climb."""
    density, viscosity = _fluid(v)
    d = v["inner_diameter"]
    speed = flow / (math.pi * d**2 / 4)
    reynolds = max(density * speed * d / viscosity, 1e-9)
    f = friction(reynolds, WALLS[v["wall"]] / d)
    along = (f * v["length"] / d + v["bends"] * 0.9 + v["other_losses"]) * density * speed**2 / 2
    return {"pressure": along, "speed": speed, "reynolds": reynolds, "friction": f}


def _climb(v: dict) -> float:
    return _fluid(v)[0] * GRAVITY * v["climb"]


def _flow_for(
    v: dict,
    pressure: float,
    friction: Callable = _colebrook,
    worse: float = 1.0,
) -> float:
    """The flow in m^3/s that uses up the pressure; 0 where it does not even reach the end."""
    left = pressure - _climb(v)
    if left <= 0:
        return 0.0
    low, high = 0.0, math.pi * v["inner_diameter"] ** 2 / 4 * 200.0
    for _ in range(80):
        middle = (low + high) / 2
        if _drop(v, middle, friction)["pressure"] * worse > left:
            high = middle
        else:
            low = middle
    return (low + high) / 2


def _regime(reynolds: float) -> str:
    if reynolds < _CALM:
        return "calm (laminar)"
    if reynolds < _ROUGH:
        return "between calm and turbulent: it may jump, take the result as rough"
    return "turbulent, as in most pipes"


def _pipe(job: Job) -> dict:
    v = dict(job.values)
    pressure, flow = v["pressure"], v["flow"]
    if any(WALLS[v["wall"]] > 0.05 * c["inner_diameter"] for c in job.corners()):
        raise EngineeringError(
            "so narrow a pipe with so rough an inside is outside what the formulas hold for: what is left open "
            "is not known. Give the diameter that is really free, and a smoother wall"
        )
    if pressure is None and flow is None:
        raise EngineeringError(
            "give the pressure there is, to know the flow, or the flow wanted, to know the pressure; or both, "
            "to know whether it is enough"
        )
    results: dict[str, Any] = {}
    notes = []
    corners = job.corners()
    # Friction: 10 % better, or 25 % worse for joints, deposits and a pipe that is not as new.
    ways = (0.9, 1.25)
    if pressure is not None:
        most = _flow_for(v, pressure)
        spread = [_flow_for(c, c["pressure"], worse = k) for c in corners for k in ways]
        second = _flow_for(v, pressure, _churchill)
        shown = {"expected": most, "from": min(spread), "to": max(spread)}
        results["flow_L_per_min"] = {k: rounded(x * 6e4, 3) for k, x in shown.items()}
        if not most:
            results["reaches_the_end"] = (
                f"no: the climb alone takes {rounded(_climb(v) / 1e5, 3)} bar, more than there is"
            )
        elif min(spread) > 0:
            results["minutes_for_100_litres"] = {
                k: rounded(0.1 / x / 60, 3)
                for k, x in (("expected", most), ("at_worst", min(spread)))
            }
        pair = (most * 6e4, second * 6e4, "L_per_min")
        used = most
    else:
        used = flow
        own = _drop(v, flow, _colebrook)["pressure"] + _climb(v)
        spread = [
            _drop(c, c["flow"], _colebrook)["pressure"] * k + _climb(c)
            for c in corners
            for k in ways
        ]
        results["pressure_bar"] = {
            "expected": rounded(own / 1e5, 3),
            "from": rounded(min(spread) / 1e5, 3),
            "to": rounded(max(spread) / 1e5, 3),
        }
        results["pump_power_W"] = {
            "given_to_the_fluid": rounded(max(own, 0) * flow, 3),
            "from_the_socket_with_a_common_small_pump": rounded(max(own, 0) * flow / 0.35, 2),
        }
        pair = (own / 1e5, (_drop(v, flow, _churchill)["pressure"] + _climb(v)) / 1e5, "bar")
    found = _drop(v, used, _colebrook) if used else None
    if found:
        results["speed_m_per_s"] = rounded(found["speed"], 3)
        results["kind_of_flow"] = _regime(found["reynolds"])
        if v["fluid"] == "water" and found["speed"] > 2:
            notes.append(
                "Faster than 2 m/s water is noisy in a house and wears the pipe: a wider one is better."
            )
        if v["fluid"] == "air" and abs(found["pressure"]) > 1e4:
            notes.append(
                "Air loses so much pressure that it expands on the way: this holds only roughly."
            )
    if pressure is not None and flow is not None:
        results["enough"] = (
            "yes, also at the worst"
            if min(spread) >= flow
            else "no, not even at the best"
            if max(spread) < flow
            else "uncertain: it depends on what is not known exactly"
        )
        # Enough also with the least pressure, the longest pipe and the largest flow of the ranges given.
        needed = [_wide_enough(c, c["pressure"], c["flow"], ways[1]) for c in corners]
        wide = max(needed) if all(needed) else None
        results["inner_diameter_that_is_enough_mm"] = (
            rounded(wide * 1e3, 3)
            if wide
            else "none: the pressure does not even make up for the climb"
        )
    between = bool(found) and _CALM * 0.9 < found["reynolds"] < _ROUGH * 1.1
    apart = abs(pair[0] - pair[1])
    # The climb is the same for both: only what is lost along the pipe can differ.
    size = pair[0] if pressure is not None else found["pressure"] / 1e5
    checks = [
        {
            "check": "worked out again with the Churchill formula instead of Colebrook",
            pair[2]: [rounded(pair[0], 5), rounded(pair[1], 5)],
            # Between the two regimes the formulas themselves do not agree: said above, not hidden here.
            "agrees": apart <= (0.5 if between else 0.04) * max(size, 1e-12),
        }
    ]
    directory = programs.folder(job.workdir, AREA, job.name, "the pipe")
    programs.remove(directory, "plot.png", "data.csv", "model.json")
    _save(directory, job, v, max(used, 1e-9), checks)
    place = f"{AREA}/{directory.name}/"
    return {
        "ok": all(c["agrees"] for c in checks),
        "results": results,
        "checks": checks,
        "notes": notes,
        "files": [place + n for n in ("model.json", "data.csv", "plot.png")],
        "plot": place + "plot.png",
    }


def _wide_enough(v: dict, pressure: float, flow: float, worse: float) -> Optional[float]:
    if pressure <= _climb(v):
        return None
    low, high = 1e-4, 5.0
    for _ in range(60):
        middle = (low + high) / 2
        if _flow_for({**v, "inner_diameter": middle}, pressure, worse = worse) >= flow:
            high = middle
        else:
            low = middle
    return high


def _save(directory, job: Job, v: dict, used: float, checks: list) -> None:
    rows = []
    for i in range(1, 61):
        flow = 2 * used * i / 60
        cost = _drop(v, flow, _colebrook)
        rows.append(
            (flow * 6e4, (cost["pressure"] + _climb(v)) / 1e5, cost["speed"], cost["reynolds"])
        )
    with programs.create(directory / "data.csv") as handle:
        table = csv.writer(handle)
        table.writerow(["flow_L_per_min", "pressure_bar", "speed_m_per_s", "reynolds"])
        table.writerows([f"{x:.6g}" for x in row] for row in rows)
    density, viscosity = _fluid(v)
    model = {
        "made_by": "Ganjalf, a preliminary calculation and not a measure",
        "inputs": dict(job.said),
        "assumed": list(job.assumed),
        "fluid": {"density_kg_m3": rounded(density, 6), "viscosity_Pa_s": rounded(viscosity, 6)},
        "roughness_m": WALLS[v["wall"]],
        "loss_factor_of_a_bend": 0.9,
        "checks": checks,
    }
    programs.write(directory / "model.json", json.dumps(model, ensure_ascii = False, indent = 1))

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize = (9, 3.8), dpi = 110, layout = "constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot([r[0] for r in rows], [r[1] for r in rows], color = "tab:blue", linewidth = 1.8)
    at = used * 6e4
    axis.plot(
        [at], [(_drop(v, used, _colebrook)["pressure"] + _climb(v)) / 1e5], "o", color = "tab:red"
    )
    axis.set_xlabel("L/min")
    axis.set_ylabel("bar")
    axis.set_xlim(0)
    axis.grid(True, alpha = 0.3)
    axis.set_title(job.name, fontsize = 11)
    with programs.create(directory / "plot.png", "wb") as handle:
        figure.savefig(handle, format = "png")


PIPE = Capability(
    name = "pipe_flow",
    area = "fluids",
    what = "how much water or air passes in a pipe or hose, how long it takes to fill something, which pump or diameter "
    "is enough",
    kind = "calculation",
    method = "friction along the pipe (Colebrook), bends and other obstacles, the climb. The range has friction 10 % "
    "better to 25 % worse and the ends of the values given",
    inputs = (
        Input(
            "length",
            "length of the pipe",
            "m",
            needed = True,
            least = 0.01,
            most = 100000,
            find = "tape measure, or steps: one is about 70 cm",
        ),
        Input(
            "inner_diameter",
            "INNER diameter. The name in inches is not it: a 1/2 inch steel pipe is about 16 mm "
            "inside, a 1/2 inch hose 12.5, a 16x2 multilayer pipe 12",
            "mm",
            needed = True,
            least = 0.5,
            most = 5000,
            find = "ruler on a cut end; or the name printed on it, outer x wall: inner = outer - 2 walls",
        ),
        Input("wall", "what the inside is like", choices = tuple(WALLS), default = "plastic_or_copper"),
        Input("fluid", "what flows", choices = FLUIDS, default = "water"),
        Input("temperature", "of the fluid", "degC", default = "15 degC", least = -50, most = 300),
        Input("density", "only for another fluid", "kg/m^3", least = 0.01, most = 20000),
        Input("viscosity", "only for another fluid, dynamic", "Pa*s", least = 1e-6, most = 1000),
        Input(
            "pressure",
            "pressure there is between the two ends while it flows; to know the flow. A tank "
            "above gives 0.1 bar for each metre",
            "bar",
            common = True,
            least = 0,
            most = 1000,
            find = "in a house it is usually 2..4 bar with the taps closed; a gauge on a tap reads it",
        ),
        Input(
            "flow",
            "flow wanted; to know the pressure, or whether it is enough",
            "L/min",
            common = True,
            least = 0.0001,
            most = 1e8,
            find = "seconds to fill a 10 litre bucket: 600 divided by them",
        ),
        Input(
            "climb",
            "how much higher the end is than the start; below zero if lower",
            "m",
            default = 0,
            least = -1000,
            most = 1000,
        ),
        Input("bends", "how many 90 degree bends", "", default = 0, least = 0, most = 1000),
        Input(
            "other_losses",
            "sum of the loss factors of taps, valves and filters: an open ball valve 0.1, a common "
            "tap 5..10; 1 is the speed lost at the exit",
            "",
            default = 1,
            least = 0,
            most = 10000,
        ),
    ),
    gives = "flow and time to fill, or pressure and power of the pump; speed; whether it is enough and which inner "
    "diameter would be; model, data and plot",
    checks = "the friction again with another published formula",
    limits = (
        "one pipe of one diameter, full, with a steady flow: no branches, no opening and closing",
        "the pressure of the house drops when others use water: it is not known here",
        "not for fuel gas, steam, fire-fighting or medical gases: a qualified person must work those out",
    ),
    work = _pipe,
)
