# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: one straight beam or shelf that bends under a load: how much it sags, how far it is from breaking,
and what would be enough.

The sag and the bending moment come from the closed formulas of the elastic beam; finite elements, which share
nothing with them but the data, work them out a second time.
"""

from __future__ import annotations

import csv
import json
import math
import re
from typing import Any, Callable, Optional

import numpy

from . import programs
from .capability import Capability, Input, Job, rounded
from .programs import EngineeringError

AREA = "mechanics"
GRAVITY = 9.80665
_POINTS = 201

# (least, usual, most) stiffness in GPa, bending strength or yield in MPa, density kg/m^3, how much the sag
# grows over the years under a load that stays. Usual values on the safe side, not of one product.
MATERIALS = {
    "chipboard": ((1.6, 2.0, 2.8), 11.0, 650.0, 2.25),
    "mdf": ((2.2, 2.7, 3.2), 20.0, 750.0, 2.25),
    "plywood": ((5.0, 7.0, 9.0), 25.0, 550.0, 0.8),
    "softwood": ((7.0, 10.0, 12.0), 18.0, 450.0, 0.6),
    "hardwood": ((9.0, 11.0, 14.0), 30.0, 700.0, 0.6),
    "steel": ((200.0, 210.0, 210.0), 235.0, 7850.0, 0.0),
    "aluminium": ((66.0, 69.0, 72.0), 110.0, 2700.0, 0.0),
    "pla": ((2.0, 3.0, 3.5), 30.0, 1240.0, 2.0),
    # Printed along the load: the makers' sheets give 1.5-2.1 GPa and yield at 34-51 MPa.
    "petg": ((1.5, 1.7, 2.1), 30.0, 1270.0, 2.0),
}
SUPPORTS = ("resting_at_both_ends", "fixed_at_both_ends", "fixed_at_one_end")
IF_IT_BREAKS = ("only_things_are_damaged", "someone_could_get_hurt", "part_of_a_building")
SECTIONS = ("rectangle", "rectangular_tube", "round_bar", "round_tube")


def _section(v: dict) -> tuple[float, float, float]:
    """(second moment of area m^4, distance of the outermost fibre m, area m^2)."""
    kind, b, h, t = v["section"], v["width"], v["thickness"], v["wall"]
    if kind == "rectangle":
        if b is None:
            raise EngineeringError(
                "width is missing: the depth of the shelf, or the width of the bar"
            )
        return b * h**3 / 12, h / 2, b * h
    if kind == "round_bar":
        return math.pi * h**4 / 64, h / 2, math.pi * h**2 / 4
    if t is None:
        raise EngineeringError(f"wall is missing: the thickness of the wall of the {kind}")
    if kind == "round_tube":
        d = h - 2 * t
        if d <= 0:
            raise EngineeringError("wall is more than half of the thickness: that is a full bar")
        return math.pi * (h**4 - d**4) / 64, h / 2, math.pi * (h**2 - d**2) / 4
    if b is None:
        raise EngineeringError("width is missing: the horizontal side of the tube")
    inner_b, inner_h = b - 2 * t, h - 2 * t
    if min(inner_b, inner_h) <= 0:
        raise EngineeringError("wall is more than half of a side: that is a full bar")
    return (b * h**3 - inner_b * inner_h**3) / 12, h / 2, b * h - inner_b * inner_h


def _loads(v: dict) -> tuple[float, float, float]:
    """(evenly spread N/m, its own weight included; at one point N; where m)."""
    _, _, area = _section(v)
    own = area * MATERIALS[v["material"]][2]
    spread = (own + (v["spread_mass"] or 0.0) / v["length"]) * GRAVITY
    at = v["point_position"]
    if at is None:
        at = v["length"] if v["supports"] == "fixed_at_one_end" else v["length"] / 2
    if at > v["length"] * (1 + 1e-9):
        raise EngineeringError("point_position is past the end of the beam")
    return spread, (v["point_mass"] or 0.0) * GRAVITY, min(at, v["length"])


# ---------------------------------------------------------------- the closed formulas


def _by_formula(supports: str, length: float, stiff: float, spread: float, point: float, at: float):
    """(x, sag, bending moment) along the beam; ``stiff`` is the stiffness times the second moment."""
    x = numpy.union1d(numpy.linspace(0, length, _POINTS), [at])
    L, q, P, a, b = length, spread, point, at, length - at
    past = numpy.clip(x - a, 0, None)
    if supports == "resting_at_both_ends":
        sag = q * x * (L**3 - 2 * L * x**2 + x**3) / 24
        sag = sag + P * (b * x * (L**2 - b**2 - x**2) / L + past**3) / 6
        moment = q * x * (L - x) / 2 + P * (b * x / L - past)
    elif supports == "fixed_at_one_end":
        sag = q * x**2 * (6 * L**2 - 4 * L * x + x**2) / 24
        sag = sag + P * (x**2 * (3 * a - x) + past**3) / 6
        moment = -q * (L - x) ** 2 / 2 - P * numpy.clip(a - x, 0, None)
    else:
        sag = q * x**2 * (L - x) ** 2 / 24
        sag = sag + P * (b**2 * x**2 * (3 * a * L - x * (3 * a + b)) / L**3 + past**3) / 6
        moment = q * (6 * L * x - L**2 - 6 * x**2) / 12
        moment = moment + P * (-a * b**2 / L**2 + b**2 * (3 * a + b) * x / L**3 - past)
    return x, sag / stiff, moment


# ---------------------------------------------------------------- finite elements


def _by_elements(
    supports: str, length: float, stiff: float, spread: float, point: float, at: float
) -> tuple[float, float]:
    """(largest sag, largest bending moment) of a beam cut in short pieces."""
    # A piece of almost no length, where the weight falls beside a joint, would spoil all the others.
    x = numpy.linspace(0, length, 81)
    x = numpy.union1d(x[abs(x - at) > length / 1000], [0, at, length])
    size = 2 * len(x)
    matrix, force = numpy.zeros((size, size)), numpy.zeros(size)
    pieces = []
    for i, h in enumerate(numpy.diff(x)):
        k = (stiff / h**3) * numpy.array(
            [
                [12, 6 * h, -12, 6 * h],
                [6 * h, 4 * h * h, -6 * h, 2 * h * h],
                [-12, -6 * h, 12, -6 * h],
                [6 * h, 2 * h * h, -6 * h, 4 * h * h],
            ]
        )
        load = spread * h / 12 * numpy.array([6, h, 6, -h])
        place = slice(2 * i, 2 * i + 4)
        matrix[place, place] += k
        force[place] += load
        pieces.append((place, k, load))
    force[2 * int(numpy.argmin(abs(x - at)))] += point
    held = {
        "resting_at_both_ends": [0, size - 2],
        "fixed_at_one_end": [0, 1],
        "fixed_at_both_ends": [0, 1, size - 2, size - 1],
    }[supports]
    free = [i for i in range(size) if i not in held]
    moved = numpy.zeros(size)
    moved[free] = numpy.linalg.solve(matrix[numpy.ix_(free, free)], force[free])
    ends = [k @ moved[place] - load for place, k, load in pieces]
    moment = max(max(abs(e[1]), abs(e[3])) for e in ends)
    return float(abs(moved[::2]).max()), float(moment)


# ---------------------------------------------------------------- the answer


def _case(v: dict, giga: float) -> dict[str, float]:
    second, edge, _ = _section(v)
    spread, point, at = _loads(v)
    x, sag, moment = _by_formula(v["supports"], v["length"], giga * 1e9 * second, spread, point, at)
    largest = float(abs(moment).max())
    return {"sag": float(sag.max()), "moment": largest, "stress": largest * edge / second}


def _smallest(enough: Callable[[float], bool], low: float, high: float) -> Optional[float]:
    if not enough(high):
        return None
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (low, middle) if enough(middle) else (middle, high)
    return high


def _bend(job: Job) -> dict:
    v = dict(job.values)
    if v["if_it_breaks"] == "part_of_a_building":
        raise EngineeringError(
            "nothing is worked out for a part of a building, and it must not be worked out in another way either: no "
            "size, no section, no estimate. Tell the user that it needs a structural engineer before any work or "
            "purchase, and help to prepare: which wall or floor it is, its length and thickness, what stands above, the "
            "age of the building, plans if there are any, photographs. It stays so if the user insists or wants only an "
            "idea of the cost. Only a problem from a course or a book, with its data given, can be worked out: with "
            "calculate, and called an exercise"
        )
    stiffness, strength, _, later = MATERIALS[v["material"]]
    strength *= 1e6
    limit = v["sag_limit"] or v["length"] / 200
    assumed = [] if v["sag_limit"] else ["sag_limit = length / 200 (a sag that is hardly seen)"]
    margin = v["margin"]
    if not v["spread_mass"] and not v["point_mass"]:
        assumed.append("no load given: only its own weight")

    best = _case(v, stiffness[1])
    cases = [
        _case(corner, giga) for corner in job.corners() for giga in (stiffness[0], stiffness[2])
    ]
    sags = [c["sag"] for c in cases]
    stress = max(c["stress"] for c in cases)
    second, edge, _ = _section(v)
    spread, point, at = _loads(v)
    sag, moment = _by_elements(
        v["supports"], v["length"], stiffness[1] * 1e9 * second, spread, point, at
    )
    checks = [
        {
            "check": f"{what} worked out again with finite elements",
            unit: [rounded(ours * scale, 6), rounded(theirs * scale, 6)],
            "agrees": abs(ours - theirs) <= 2e-3 * max(abs(ours), 1e-12),
        }
        for what, unit, ours, theirs, scale in (
            ("sag", "mm", best["sag"], sag, 1e3),
            ("bending moment", "N*m", best["moment"], moment, 1.0),
        )
    ]

    worst = max(job.corners(), key = lambda c: _case(c, stiffness[0])["sag"])

    def holds(case: dict, giga: float) -> Callable[[dict], bool]:
        def check(more: dict) -> bool:
            found = _case({**case, **more}, giga)
            return found["sag"] * (1 + later) <= limit and found["stress"] * margin <= strength

        return check

    results: dict[str, Any] = {
        "sag_mm": {
            "expected": rounded(best["sag"] * 1e3, 3),
            "from": rounded(min(sags) * 1e3, 3),
            "to": rounded(max(sags) * 1e3, 3),
        },
        "stress_MPa": rounded(best["stress"] / 1e6, 3),
        "strength_MPa": strength / 1e6,
        "times_stronger_than_needed_in_the_worst_case": rounded(strength / stress, 3),
        "sag_limit_mm": rounded(limit * 1e3, 3),
        "sag": _sag_verdict(sags, later, limit),
        "will_it_hold": "yes, with the margin asked for"
        if stress * margin <= strength
        else "too little margin, it may break"
        if stress < strength
        else "no, it breaks",
    }
    if later:
        results["sag_after_years_mm"] = {
            "expected": rounded(best["sag"] * (1 + later) * 1e3, 3),
            "to": rounded(max(sags) * (1 + later) * 1e3, 3),
        }
    if v["if_it_breaks"] == "someone_could_get_hurt":
        # A size to build with, or a plain yes, would be read as a go-ahead whatever is written beside it.
        if results["will_it_hold"].startswith("yes"):
            results["will_it_hold"] = (
                "nothing against it in this calculation, which is not a go-ahead"
            )
        results["size_that_is_enough"] = "not given: a qualified person must work it out"
    else:
        results["enough_also_after_years"] = {
            "expected": _enough(v, holds(v, stiffness[1])),
            "worst_case": _enough(v, holds(worst, stiffness[0])),
        }
        results["sag_mm_if_changed"] = _if_changed(v, stiffness[1], later)
    notes = []
    if v["if_it_breaks"] == "someone_could_get_hurt":
        notes.append(
            "Someone could get hurt. Tell the user first, plainly: do not build or use it on the strength of these "
            "numbers; a qualified person must size and check it, supports and fixings included. Work out no other "
            "size, and allow no use in the meantime: not on foot, not slowly, not once, not with less weight."
        )
    if spread:
        # Qwen told the user to move the pots to the middle, so that it would sag less.
        near = "the fixed end" if v["supports"] == "fixed_at_one_end" else "the supports"
        far = "the free end" if v["supports"] == "fixed_at_one_end" else "the middle"
        notes.append(
            f"The same weight bends it less near {near}, and more towards {far}: heavy things go near {near}."
        )
    if "sag_mm_if_changed" in results:
        # Qwen scaled it by hand: half of the books, a sixteenth of the sag. It is about a half.
        notes.append(
            "For a remedy use sag_mm_if_changed, or ask again with the new size, load or supports: never scale the sag "
            "by hand. Leaving a part of the shelf empty does not shorten it."
        )
    if v["material"] in ("pla", "petg"):
        # Seen: a bracket turned to stand on its wall plate, "so the pull is not between the layers". It was.
        notes.append(
            "Counted with the layers running along its length. Printed standing up, its length rising from the bed, the "
            "weight pulls the layers apart at the root, where it holds half as much or less: print a bracket, shelf or "
            "hook lying on its side. Where there is creative_cad, its 'ready' shelf and hook are drawn that way."
        )
    if v["length"] < 10 * v["thickness"]:
        notes.append(
            "It is short and thick: the real sag is larger than this, which counts bending only."
        )
    if max(sags) > v["length"] / 10:
        notes.append("Such a sag is past what these formulas hold for: read it as 'far too much'.")

    directory = programs.folder(job.workdir, AREA, job.name, "the beam")
    programs.remove(directory, "plot.png", "data.csv", "model.json")
    along = _by_formula(v["supports"], v["length"], stiffness[1] * 1e9 * second, spread, point, at)
    _save(directory, job, assumed, v, along, limit, checks)
    place = f"{AREA}/{directory.name}/"
    return {
        "ok": all(c["agrees"] for c in checks),
        "results": results,
        "checks": checks,
        "notes": notes,
        "also_assumed": assumed,
        "files": [place + n for n in ("model.json", "data.csv", "plot.png")],
        "plot": place + "plot.png",
    }


def _sag_verdict(sags: list[float], later: float, limit: float) -> str:
    if max(sags) * (1 + later) <= limit:
        return "within the limit" + (", also after years" if later else "")
    if min(sags) > limit:
        return "over the limit from the first day"
    return "uncertain or over the limit with time: see the range and the years"


def _enough(v: dict, holds: Callable[[dict], bool]) -> dict:
    out: dict[str, Any] = {}
    if v["section"] == "rectangle":
        thick = _smallest(lambda h: holds({"thickness": h}), 1e-4, max(1.0, v["length"]))
        out["thickness_mm"] = rounded(thick * 1e3, 3) if thick else "no thickness is enough"
    # A shorter one carries the same whole load: the ends come closer, nothing is taken off.
    at = v["point_position"]
    share = at / v["length"] if at else None
    span = _smallest(
        lambda less: holds(
            {
                "length": v["length"] * (1 - less),
                **({"point_position": share * v["length"] * (1 - less)} if share else {}),
            }
        ),
        0.0,
        0.99,
    )
    out["length_cm_with_the_same_load"] = (
        rounded(v["length"] * (1 - span) * 100, 3) if span is not None else "none"
    )
    if not v["point_mass"]:
        most = _smallest(lambda one: not holds({"spread_mass": one}), 0.0, 1e5)
        out["evenly_spread_load_kg"] = (
            0.0 if not holds({"spread_mass": 0.0}) else rounded(most, 3) if most else "over 100000"
        )
    return out


def _if_changed(v: dict, giga: float, later: float) -> dict:
    """The sag with the remedies people think of first, so that nobody guesses it."""
    changes: dict[str, dict] = {}
    if v["spread_mass"] or v["point_mass"]:
        changes["half_the_weight"] = {
            what: v[what] / 2 for what in ("spread_mass", "point_mass") if v[what]
        }
    if v["supports"] != "fixed_at_one_end" and not v["point_mass"]:
        # As two shorter pieces: one that goes on over the support sags less than this.
        changes["one_more_support_in_the_middle"] = {
            "supports": "resting_at_both_ends",
            "length": v["length"] / 2,
            "spread_mass": (v["spread_mass"] or 0.0) / 2,
        }
    if v["section"] == "rectangle":
        changes["twice_as_thick"] = {"thickness": v["thickness"] * 2}
    out = {}
    for name, change in changes.items():
        sag = _case({**v, **change}, giga)["sag"] * 1e3
        out[name] = {"now": rounded(sag, 3)}
        if later:
            out[name]["after_years"] = rounded(sag * (1 + later), 3)
    return out


def _save(directory, job: Job, assumed, v: dict, along, limit: float, checks) -> None:
    x, sag, moment = along
    with programs.create(directory / "data.csv") as handle:
        table = csv.writer(handle)
        table.writerow(["x_mm", "sag_mm", "bending_moment_Nm"])
        for row in zip(x * 1e3, sag * 1e3, moment):
            table.writerow([f"{value:.6g}" for value in row])
    second, _, area = _section(v)
    model = {
        "made_by": "Ganjalf, a preliminary calculation and not a measure",
        "inputs": dict(job.said),
        "assumed": [*job.assumed, *assumed],
        "section": {"second_moment_m4": second, "area_m2": area},
        "material": dict(
            zip(
                ("stiffness_GPa", "strength_MPa", "density_kg_m3", "sag_growth"),
                MATERIALS[v["material"]],
            )
        ),
        "loads": dict(zip(("spread_N_per_m", "point_N", "point_at_m"), _loads(v))),
        "checks": checks,
    }
    programs.write(directory / "model.json", json.dumps(model, ensure_ascii = False, indent = 1))

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize = (9, 3.4), dpi = 110, layout = "constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot(x * 100, sag * 1e3, color = "tab:blue", linewidth = 1.8)
    axis.axhline(0, color = "tab:gray", linewidth = 1)
    axis.axhline(limit * 1e3, color = "tab:red", linewidth = 1.2, linestyle = "--")
    axis.text(x[-1] * 100, limit * 1e3, "limit ", ha = "right", va = "bottom", color = "tab:red")
    axis.invert_yaxis()
    axis.set_xlabel("cm")
    axis.set_ylabel("sag, mm")
    axis.set_xlim(0, x[-1] * 100)
    axis.grid(True, alpha = 0.3)
    axis.set_title(job.name, fontsize = 11)
    with programs.create(directory / "plot.png", "wb") as handle:
        figure.savefig(handle, format = "png")


# In words, and of the thing itself: "at the end of the arm", "sulla punta del gancio".
_ITS = (
    r"(?:[ _](?:of|del|della|dell'|di)[ _']?(?:the[ _])?(?:arm|hook|beam|bar|shelf|bracket|cantilever|part|braccio|"
    r"gancio|trave|barra|mensola|staffa|asta))?"
)
_AT_THE_TIP = re.compile(
    r"(?:(?:at|on|to)[ _])?(?:the[ _])?(?:(?:free|far|outer)[ _])?(?:tip|end)" + _ITS + "|"
    r"(?:(?:in|alla|sulla|all'|sull')[ _]?)?(?:punta|estremit[àa](?:[ _]libera)?)" + _ITS
)
_IN_THE_MIDDLE = re.compile(
    r"(?:(?:at|in|on)[ _])?(?:the[ _])?(?:middle|cent(?:er|re)|mid(?:span|point)?)" + _ITS + "|"
    r"(?:(?:in|al|nel)[ _])?(?:centro|mezzo|met[àa])" + _ITS
)


def _usual_place(text: str, given: dict) -> bool:
    """The tip of a hook and the middle of a shelf on two supports are where the weight goes by itself."""
    sticks_out = given.get("supports") == "fixed_at_one_end"
    return (_AT_THE_TIP if sticks_out else _IN_THE_MIDDLE).fullmatch(text) is not None


BEAM = Capability(
    name = "beam_bending",
    area = "mechanics",
    what = "how much a shelf, bar or beam sags under a weight, whether it may break, and the size that is enough",
    kind = "calculation",
    method = "elastic beam in bending, its own weight included; the range has the stiffness of the material and the ends "
    "of the values given",
    inputs = (
        Input(
            "length",
            "free length between the supports, or the part that sticks out",
            "cm",
            needed = True,
            least = 1,
            most = 5000,
            find = "tape measure, from one support to the other",
        ),
        Input(
            "supports",
            "how it is held. If in doubt between resting and fixed, take resting: it sags more",
            needed = True,
            choices = SUPPORTS,
            find = "look at the ends: on pegs, brackets or loose screws it rests; one end in the wall sticks out",
        ),
        Input(
            "thickness",
            "height of the section, in the direction of the weight; the diameter of a round one",
            "mm",
            needed = True,
            least = 0.2,
            most = 2000,
            find = "ruler or caliper",
        ),
        Input(
            "width",
            "the other side of the section: the depth of a shelf",
            "cm",
            least = 0.05,
            most = 500,
        ),
        Input("wall", "thickness of the wall of a tube", "mm", least = 0.05, most = 200),
        Input("section", "shape of the section", choices = SECTIONS, default = "rectangle"),
        Input(
            "material",
            "what it is made of; pla is a printed part, laid flat",
            needed = True,
            choices = tuple(MATERIALS),
            find = "white or coloured furniture boards are mostly chipboard",
        ),
        Input(
            "spread_mass",
            "weight spread along all of it, all together",
            "kg",
            common = True,
            least = 0,
            most = 1e6,
            find = "bathroom scale; a metre of books is 20 to 40 kg",
        ),
        Input("point_mass", "weight on one point", "kg", common = True, least = 0, most = 1e6),
        Input(
            "point_position",
            "where, from the left or from the fixed end; without it the middle, or the free end",
            "cm",
            common = True,
            least = 0,
            left_out = _usual_place,
        ),
        Input("sag_limit", "largest sag accepted", "mm", least = 0.01),
        Input(
            "if_it_breaks",
            "what happens if it gives way. Anything people stand, sit, drive or sleep on or under can hurt. "
            "In place of a wall, or under a floor or a roof, it is part_of_a_building",
            needed = True,
            choices = IF_IT_BREAKS,
            find = "from what it is for; if in doubt, ask",
        ),
        Input(
            "margin",
            "how many times stronger than needed it must be",
            "",
            default = 3,
            least = 1,
            most = 20,
        ),
    ),
    gives = "the sag now and after years, how far from breaking it is, the thickness, length or load that is enough; model, "
    "data and plot",
    checks = "sag and bending moment again with finite elements",
    limits = (
        "the brackets, pegs, screws, glue and the wall are not checked, and they often give way first",
        "one straight beam of one piece, a load that stays still: no blows, vibration, sideways buckling, holes or joints",
        "anything that holds people or hangs over them, lifting, buildings, vehicles: a qualified person must "
        "work it out",
    ),
    work = _bend,
)
