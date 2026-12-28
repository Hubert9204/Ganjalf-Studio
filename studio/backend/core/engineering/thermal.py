# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: heat. A network of temperatures and the ways heat goes between them, solved at rest and in time,
and the everyday case built on it: something warm closed in a box, a cabinet or a case.

Everything here is a calculation with stated assumptions, never a measure. Each result is worked out a second
time in another way (ngspice on the same network where it is installed, one-dimensional searches otherwise)
and the heat that comes in is compared with the heat that goes out.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy

from . import programs
from .capability import Capability, Input, Job, rounded
from .programs import EngineeringError

AREA = "thermal"
ZERO = 273.15
SIGMA = 5.670374419e-8  # W/(m^2 K^4)
GRAVITY = 9.80665
AIR_HEAT = 1006.0  # J/(kg K)
AIR_MASS = 353.05  # kg K/m^3: the density of air at one atmosphere is this over its temperature
_HOTTEST = 3000.0  # K: past this the model means nothing
_RUNS_AWAY = (
    "the heat has almost no way out: the temperature would go on rising until the device stops or breaks. It needs "
    "larger openings, more free faces, a fan or less heat; or a value given is wrong"
)
_SECONDS = 60
_MOST_NODES = 60

# Thermal conductivity W/(m K), density kg/m^3, specific heat J/(kg K): usual values, not of one product.
MATERIALS = {
    "chipboard": (0.13, 650.0, 1600.0),
    "mdf": (0.13, 750.0, 1700.0),
    "plywood": (0.13, 550.0, 1600.0),
    "solid_wood": (0.15, 550.0, 1600.0),
    "glass": (1.0, 2500.0, 840.0),
    "plastic": (0.2, 1050.0, 1300.0),
    "steel": (50.0, 7850.0, 470.0),
    "aluminium": (200.0, 2700.0, 900.0),
    "plasterboard": (0.21, 800.0, 1000.0),
    "polystyrene_foam": (0.035, 20.0, 1450.0),
    "brick": (0.7, 1800.0, 840.0),
}


# ---------------------------------------------------------------- the network


@dataclass(frozen = True)
class Node:
    name: str
    heat: float = 0.0  # W put in it
    capacity: float = 0.0  # J/K
    fixed: Optional[float] = None  # K, for a temperature that does not change
    start: Optional[float] = None


@dataclass(frozen = True)
class Link:
    """Heat from ``a`` to ``b``: ``size * |difference| ^ power * sign``; for ``radiation`` the difference is
    of the fourth powers. ``draught`` is air that rises because it is warmer, ``size``, with that of a fan,
    ``fan``: the two flows add as squares, not one to the other."""

    a: str
    b: str
    kind: str
    size: float
    power: float = 1.0
    fan: float = 0.0  # W/K

    def flow(self, hot: float, cold: float) -> float:
        d = hot - cold
        if self.kind == "radiation":
            return self.size * (hot**4 - cold**4)
        if self.kind == "draught":
            return d * math.sqrt(self.size**2 * abs(d) / hot + self.fan**2)
        return self.size * math.copysign(abs(d) ** self.power, d)

    def spice(self) -> str:
        d = f"v({self.a})-v({self.b})"
        if self.kind == "radiation":
            return f"{self.size:.12g}*(v({self.a})^4-v({self.b})^4)"
        if self.kind == "draught":
            return f"({d})*sqrt({self.size**2:.12g}*abs({d})/v({self.a})+{self.fan**2:.12g})"
        if self.power == 1:
            return f"{self.size:.12g}*({d})"
        return f"{self.size:.12g}*pwr({d},{self.power:.12g})"


@dataclass(frozen = True)
class Network:
    nodes: tuple[Node, ...]
    links: tuple[Link, ...]

    def check(self) -> None:
        names = [n.name for n in self.nodes]
        if len(set(names)) != len(names):
            raise EngineeringError("two nodes have the same name")
        if all(n.fixed is None for n in self.nodes):
            raise EngineeringError(
                "one node must have a fixed temperature, such as the air of the room"
            )
        for link in self.links:
            if link.a not in names or link.b not in names or link.a == link.b:
                raise EngineeringError(f"a link joins two different nodes: {link.a} - {link.b}")
        reached = {n.name for n in self.nodes if n.fixed is not None}
        while (
            more := {y for k in self.links for x, y in ((k.a, k.b), (k.b, k.a)) if x in reached}
            - reached
        ):
            reached |= more
        if alone := [n for n in names if n not in reached]:
            raise EngineeringError(
                f"no way for the heat out of: {', '.join(alone)}. Its temperature would rise for ever"
            )

    def lost(self, at: dict[str, float]) -> float:
        """The heat that reaches the fixed temperatures."""
        fixed = {n.name for n in self.nodes if n.fixed is not None}
        out = 0.0
        for link in self.links:
            heat = link.flow(at[link.a], at[link.b])
            out += heat * ((link.b in fixed) - (link.a in fixed))
        return out


def _solve(
    net: Network,
    before: Optional[dict[str, float]] = None,
    step: float = 0.0,
    guess: Optional[dict[str, float]] = None,
) -> dict[str, float]:
    """The temperatures at rest, or after ``step`` seconds from ``before``.

    Each way of heat is taken as a conductance at the last temperatures, the linear system is solved, and so
    on until nothing moves: heat that grows with the difference makes this settle by itself.
    """
    free = [n for n in net.nodes if n.fixed is None]
    place = {n.name: i for i, n in enumerate(free)}
    fixed = {n.name: n.fixed for n in net.nodes if n.fixed is not None}
    warm = max(fixed.values())
    at = {**fixed, **{n.name: warm + 20.0 - 0.01 * i for i, n in enumerate(free)}, **(guess or {})}
    total = sum(abs(n.heat) for n in net.nodes) or 1.0
    ease = 1.0
    worst_before = math.inf
    for turn in range(500):
        matrix = numpy.zeros((len(free), len(free)))
        right = numpy.array([n.heat for n in free], dtype = float)
        if step:
            for n in free:
                share = n.capacity / step
                matrix[place[n.name], place[n.name]] += share
                right[place[n.name]] += share * before[n.name]
        for link in net.links:
            hot, cold = at[link.a], at[link.b]
            gap = hot - cold
            if abs(gap) < 1e-7:
                hot, gap = cold + 1e-7, 1e-7
            share = link.flow(hot, cold) / gap
            for one, other in ((link.a, link.b), (link.b, link.a)):
                if one in place:
                    matrix[place[one], place[one]] += share
                    if other in place:
                        matrix[place[one], place[other]] -= share
                    else:
                        right[place[one]] += share * fixed[other]
        try:
            found = numpy.linalg.solve(matrix, right)
        except numpy.linalg.LinAlgError:
            raise EngineeringError("the network cannot be solved: check its links") from None
        if not numpy.isfinite(found).all() or (found > _HOTTEST).any() or (found < 1).any():
            if turn > 60:
                raise EngineeringError(_RUNS_AWAY)
            found = numpy.clip(numpy.nan_to_num(found, nan = warm), 1.0, _HOTTEST)
        found = found.tolist()
        worst = max((abs(found[i] - at[name]) for name, i in place.items()), default = 0.0)
        for name, i in place.items():
            at[name] += ease * (found[i] - at[name])
        if worst < 1e-9 * warm:
            break
        if worst > 0.9 * worst_before:
            ease = max(0.3, ease * 0.8)
        worst_before = worst
    else:
        raise EngineeringError("the network does not settle")
    if any(value >= 0.99 * _HOTTEST for name, value in at.items() if name in place):
        raise EngineeringError(_RUNS_AWAY)
    if not step and abs(net.lost(at) - sum(n.heat for n in net.nodes)) > 1e-4 * total:
        raise EngineeringError("the heat in and the heat out do not agree: no result is given")
    return at


def at_rest(net: Network) -> dict[str, float]:
    net.check()
    return _solve(net)


def in_time(
    net: Network,
    seconds: float,
    cancel_event: Any = None,
    steps: int = 200,
) -> dict:
    """{"s": [...], name: [...]}: from the starting temperatures, short steps first and longer after."""
    net.check()
    cold = min(n.fixed for n in net.nodes if n.fixed is not None)
    at = {}
    for n in net.nodes:
        first = n.start if n.start is not None else cold
        at[n.name] = first if n.fixed is None else n.fixed
    out: dict[str, list[float]] = {"s": [0.0], **{n.name: [at[n.name]] for n in net.nodes}}
    for i in range(1, steps + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise EngineeringError("stopped")
        now, then = seconds * (i / steps) ** 2, seconds * ((i - 1) / steps) ** 2
        # Two half steps against a whole one: the error of the first order goes away.
        whole = _solve(net, at, now - then, guess = at)
        half = _solve(net, at, (now - then) / 2, guess = at)
        half = _solve(net, half, (now - then) / 2, guess = half)
        at = {name: 2 * half[name] - whole[name] for name in at}
        out["s"].append(now)
        for name, value in at.items():
            out[name].append(value)
    return out


# ---------------------------------------------------------------- the same network, in ngspice


def netlist(
    net: Network,
    title: str,
    seconds: float = 0.0,
) -> str:
    """A volt is a kelvin, an ampere a watt, a farad a joule per kelvin."""
    lines = [f"* {title}", "* 1 V = 1 K, 1 A = 1 W, 1 F = 1 J/K"]
    first = {n.name: n.fixed for n in net.nodes if n.fixed is not None}
    cold = min(first.values())
    for i, n in enumerate(net.nodes):
        if n.fixed is not None:
            lines.append(f"V{i} {n.name} 0 {n.fixed:.12g}")
            continue
        if n.heat:
            lines.append(f"I{i} 0 {n.name} {n.heat:.12g}")
        if n.capacity and seconds:
            lines.append(
                f"C{i} {n.name} 0 {n.capacity:.12g} ic={cold if n.start is None else n.start:.12g}"
            )
        elif not seconds:
            lines.append(f".nodeset v({n.name})={max(first.values()) + 15:.12g}")
    lines += [f"B{i} {k.a} {k.b} I={k.spice()}" for i, k in enumerate(net.links)]
    lines.append(".options reltol=1e-6 abstol=1e-9 vntol=1e-7 itl1=2000")
    return "\n".join(lines) + "\n"


def by_ngspice(
    net: Network,
    job: Job,
    directory,
    seconds: float = 0.0,
) -> Optional[dict[str, float]]:
    """The temperatures at the end by the circuit simulator, or None where it is not installed or fails."""
    found = programs.find("ngspice")
    if found is None:
        return None
    program, reads = found
    names = [n.name for n in net.nodes if n.fixed is None]
    body = netlist(net, directory.name, seconds)
    # Without a capacity a node has no first value of its own: it is found from the others.
    analysis = (
        f"tran {seconds / 2000:.9g} {seconds:.9g} 0 {seconds / 2000:.9g} uic" if seconds else "op"
    )
    if seconds and any(not n.capacity for n in net.nodes if n.fixed is None):
        return None
    prints = [f"print v({n})[length(v({n}))-1]" if seconds else f"print v({n})" for n in names]
    programs.write(
        directory / "network.cir",
        "\n".join([body.rstrip(), ".control", analysis, *prints, "quit 0", ".endc", ".end", ""]),
    )
    try:
        _, said = programs.run(
            [
                "/bin/sh",
                "-c",
                'cd "$1" && exec "$2" -n -b network.cir',
                "sh",
                str(directory),
                program,
            ],
            job.workdir,
            app = "engineering",
            read_only = reads,
            seconds = _SECONDS,
            cancel_event = job.cancel_event,
        )
    except EngineeringError:
        return None
    out = {}
    for line in said.splitlines():
        name, equals, value = line.partition(" = ")
        for one in names:
            if equals and name.strip().lower().startswith(f"v({one.lower()})"):
                try:
                    out[one] = float(value)
                except ValueError:
                    return None
    return out if len(out) == len(names) else None


# ---------------------------------------------------------------- something warm in a box


# Air at rest along a surface, W/(m^2 K^1.25) with the length to the power -1/4: vertical, above a warm
# face, below it. The usual simplified relations for air at one atmosphere and moderate sizes.
_STILL = {"vertical": 1.42, "up": 1.32, "down": 0.59}
_FACES = ("top", "bottom", "left", "right", "front", "back")
_EMISSIVITY = 0.9
_THROUGH = 0.6  # of a sharp-edged opening: the air that passes over the ideal
# How far the simplified relations may be from the truth, taken all together against and all in favour:
# (surface exchange, opening, and whether the fans of the device stir the inside air along the walls).
_AGAINST, _IN_FAVOUR = (0.7, 0.5, False), (1.4, 0.7, True)
_STIRRED = 10.0  # W/(m^2 K), air blown about at one or two metres per second


def _box(
    v: dict,
    film: float = 1.0,
    through: float = _THROUGH,
    stirred: bool = False,
) -> Network:
    """The inside air, and for each face that touches free air its inner and outer surface."""
    width, height, depth = v["width"], v["height"], v["depth"]
    conductivity, density, specific = MATERIALS[v["material"]]
    room = v["room_temperature"]
    air = AIR_MASS / room * AIR_HEAT  # J/(m^3 K)
    nodes = [
        Node("inside", heat = v["heat"], capacity = air * width * height * depth),
        Node("room", fixed = room),
    ]
    links = []
    sizes = {
        "top": (width, depth, "up", "up"),
        "bottom": (width, depth, "down", "down"),
        "left": (height, depth, "vertical", "vertical"),
        "right": (height, depth, "vertical", "vertical"),
        "front": (height, width, "vertical", "vertical"),
        "back": (height, width, "vertical", "vertical"),
    }
    for face in _FACES:
        if face in v["faces_against_something"]:
            continue
        a, b, within, without = sizes[face]
        area, length = a * b, a if within == "vertical" else min(a, b)
        half = area * density * specific * v["wall_thickness"] / 2
        nodes += [Node(f"{face}_in", capacity = half), Node(f"{face}_out", capacity = half)]
        still = film * area * length**-0.25
        links += [
            Link("inside", f"{face}_in", "convection", _STIRRED * area)
            if stirred
            else Link("inside", f"{face}_in", "convection", _STILL[within] * still, 1.25),
            Link(
                f"{face}_in",
                f"{face}_out",
                "conduction",
                conductivity * area / v["wall_thickness"],
            ),
            Link(f"{face}_out", "room", "convection", _STILL[without] * still, 1.25),
            Link(f"{face}_out", "room", "radiation", _EMISSIVITY * SIGMA * area),
        ]
    links += _draught(v, air, through)
    return Network(tuple(nodes), tuple(links))


def _draught(v: dict, air: float, through: float) -> list[Link]:
    """The air that changes, by itself (warm out and cool in) and with the fans."""
    low, high, single = (v.get(k) or 0.0 for k in ("low_opening", "high_opening", "single_opening"))
    rising = 0.0
    if low and high:
        # Each opening takes its part of the pressure of the column of warm air.
        rise = v.get("opening_distance") or 0.8 * v["height"]
        useful = 1 / math.sqrt((through * low) ** -2 + (through * high) ** -2)
        rising = air * useful * math.sqrt(2 * GRAVITY * rise)
    elif area := low or high or single:
        # In and out through the same opening, each by a part of its height.
        tall = v.get("opening_height") or min(math.sqrt(area), v["height"])
        rising = air * through / 3 * area * math.sqrt(GRAVITY * tall)
    fan = air * (v.get("fan_flow") or 0.0)
    return [Link("inside", "room", "draught", rising, fan = fan)] if rising or fan else []


def _by_bisection(net: Network) -> float:
    """The inside temperature found without the matrix: each face alone, then the sum of the heat."""
    room = next(n.fixed for n in net.nodes if n.fixed is not None)
    heat = sum(n.heat for n in net.nodes)
    faces: dict[str, list[Link]] = {}
    direct = []
    for link in net.links:
        ends = {link.a, link.b} - {"inside", "room"}
        if ends:
            faces.setdefault(min(ends).split("_")[0], []).append(link)
        else:
            direct.append(link)

    def between(low: float, high: float, too_much: Callable[[float], bool]) -> float:
        for _ in range(80):
            middle = (low + high) / 2
            low, high = (low, middle) if too_much(middle) else (middle, high)
        return (low + high) / 2

    def through(links: list[Link], inside: float) -> float:
        film, wall, *outer = links

        def leaves(outside: float) -> float:
            return sum(k.flow(outside, room) for k in outer)

        def arrives(outside: float) -> float:
            # What the wall carries to that outer face, by the inner face that takes in as much.
            inner = between(outside, inside, lambda t: wall.flow(t, outside) > film.flow(inside, t))
            return wall.flow(inner, outside)

        return leaves(between(room, inside, lambda t: leaves(t) > arrives(t)))

    def all_out(inside: float) -> float:
        return sum(k.flow(inside, room) for k in direct) + sum(
            through(links, inside) for links in faces.values()
        )

    return between(room, room + 2000, lambda t: all_out(t) > heat)


def _smallest(enough: Callable[[float], bool], most: float) -> Optional[float]:
    """The smallest value that is enough, or None if not even the most is."""
    if not enough(most):
        return None
    low, high = 0.0, most
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (low, middle) if enough(middle) else (middle, high)
    return high


def _enclosure(job: Job) -> dict:
    v = dict(job.values)
    room, limit = v["room_temperature"], v["limit"]
    if set(v["faces_against_something"]) == set(_FACES) and not any(
        v[k] for k in ("low_opening", "high_opening", "single_opening", "fan_flow")
    ):
        raise EngineeringError("nothing lets the heat out: no free face, opening or fan")
    face = v["width"] * v["height"]
    for name in ("low_opening", "high_opening", "single_opening"):
        if (v[name] or 0) > max(face, v["width"] * v["depth"], v["height"] * v["depth"]):
            raise EngineeringError(f"{name} is larger than a face of the box")
    notes = []
    if v["fan_flow"] and not any(v[k] for k in ("low_opening", "high_opening", "single_opening")):
        notes.append(
            "A fan moves air only if there is an opening for it to come in and one to go out."
        )

    net = _box(v)
    steady = at_rest(net)
    inside = steady["inside"]
    if inside > 800:
        raise EngineeringError(_RUNS_AWAY)
    directory = programs.folder(job.workdir, AREA, job.name, "the box")
    programs.remove(directory, "plot.png", "data.csv", "model.json", "network.cir")
    # Every end of the ranges given, with the relations all against and all in favour.
    spread = [
        at_rest(_box(corner, *way))["inside"]
        for corner in job.corners()
        for way in (_AGAINST, _IN_FAVOUR)
    ]
    coolest, hottest = min(spread), max(spread)
    checks = [
        _balance(net, steady),
        _agrees("one-dimensional searches instead of the matrix", inside, _by_bisection(net), room),
    ]
    circuit = by_ngspice(net, job, directory)
    if circuit:
        checks.append(
            _agrees("ngspice on the same network", inside, circuit["inside"], room, "network.cir")
        )

    seconds = v["duration"]
    courses = [
        in_time(_box(corner, *way), seconds, job.cancel_event)
        for corner, way in _best_and_worst(job, v)
    ]
    best, cool, hot = courses
    after = {
        "expected": rounded(best["inside"][-1] - ZERO),
        "from": rounded(cool["inside"][-1] - ZERO),
        "to": rounded(hot["inside"][-1] - ZERO),
    }
    results: dict[str, Any] = {
        "inside_air_when_it_settles_degC": {
            "expected": rounded(inside - ZERO),
            "from": rounded(coolest - ZERO),
            "to": rounded(hottest - ZERO),
        },
        "above_the_room_degC": rounded(inside - room),
        f"inside_air_after_{seconds / 3600:.3g}_hours_degC": after,
        "limit_degC": rounded(limit - ZERO),
        "limit": _verdict(coolest, hottest, limit),
        "heat_out_W": _ways(net, steady),
    }
    reached = _when(best, limit)
    if inside > limit:
        # The mass of the device itself is not in the model, and it is what slows the first minutes down.
        results["minutes_to_the_limit"] = (
            f"more than {seconds / 60:.4g}"
            if reached is None
            else "a few, as soon as the device itself is warm"
            if reached < 600
            else rounded(reached / 60, 2)
        )
    if "front" not in v["faces_against_something"]:
        ends = [
            at_rest(_box(_without_front(corner), *way))["inside"] - ZERO
            for corner in job.corners()
            for way in (_AGAINST, _IN_FAVOUR)
        ]
        results["inside_air_with_the_whole_front_open_degC"] = {
            "expected": rounded(at_rest(_box(_without_front(v)))["inside"] - ZERO),
            "from": rounded(min(ends)),
            "to": rounded(max(ends)),
        }
    results["enough_for_the_limit_in_place_of_the_present_openings"] = _enough(job, v, limit)
    if inside - ZERO > 90:
        notes.append(
            "Far past any normal use: a device would slow down or switch off first. Read it as 'not possible', "
            "not as a temperature that will be measured."
        )
    _save(directory, job, v, net, steady, courses, limit, checks)
    place = f"{AREA}/{directory.name}/"
    return {
        "ok": all(c["agrees"] for c in checks),
        "results": results,
        "checks": checks,
        "notes": notes,
        "files": [place + n for n in ("model.json", "data.csv", "plot.png")]
        + ([place + "network.cir"] if circuit else []),
        "plot": place + "plot.png",
    }


def _best_and_worst(job: Job, v: dict) -> list[tuple[dict, tuple]]:
    """The case expected, the coolest and the hottest one, for the course in time."""
    ways = [(corner, way) for corner in job.corners() for way in (_AGAINST, _IN_FAVOUR)]
    ways.sort(key = lambda one: at_rest(_box(one[0], *one[1]))["inside"])
    return [(v, (1.0, _THROUGH)), ways[0], ways[-1]]


def _balance(net: Network, at: dict[str, float]) -> dict:
    given = sum(n.heat for n in net.nodes)
    lost = net.lost(at)
    return {
        "check": "heat in = heat out",
        "in_W": rounded(given, 6),
        "out_W": rounded(lost, 6),
        "agrees": abs(lost - given) <= 1e-3 * max(abs(given), 1e-9),
    }


def _agrees(
    how: str,
    first: float,
    second: float,
    room: float,
    file: str = "",
) -> dict:
    apart = abs(first - second)
    out = {
        "check": f"worked out again with {how}",
        "degC": [rounded(first - ZERO, 6), rounded(second - ZERO, 6)],
        "agrees": apart <= max(0.01, 1e-3 * abs(first - room)),
    }
    return {**out, "file": file} if file else out


def _verdict(coolest: float, hottest: float, limit: float) -> str:
    if hottest <= limit:
        return "stays below, even in the worst case considered"
    if coolest > limit:
        return "goes over, even in the best case considered"
    return "uncertain: below or over depending on the values that are not known exactly"


def _ways(net: Network, at: dict[str, float]) -> dict[str, float]:
    out = {"through_the_walls": 0.0, "with_the_air_that_changes": 0.0}
    for link in net.links:
        if link.b == "room":
            way = "with_the_air_that_changes" if link.kind == "draught" else "through_the_walls"
            out[way] += link.flow(at[link.a], at["room"])
    return {name: rounded(value, 3) for name, value in out.items()}


def _when(course: dict, limit: float) -> Optional[float]:
    before = None
    for when, value in zip(course["s"], course["inside"]):
        if value >= limit:
            if before is None:
                return 0.0
            earlier, lower = before
            return earlier + (when - earlier) * (limit - lower) / (value - lower)
        before = (when, value)
    return None


def _without_front(v: dict) -> dict:
    """The same box with its whole front open to the room."""
    return {
        **v,
        "faces_against_something": {*v["faces_against_something"], "front"},
        "low_opening": None,
        "high_opening": None,
        "single_opening": v["width"] * v["height"],
        "opening_height": v["height"],
    }


def _enough(job: Job, v: dict, limit: float) -> dict:
    """What would keep it at the limit: in the expected case, and in the worst one."""
    if limit <= v["room_temperature"]:
        return {"none": "the room is already at the limit: no opening or fan can do it"}
    closed = {"low_opening": None, "high_opening": None, "single_opening": None, "fan_flow": None}
    worst = max(job.corners(), key = lambda c: at_rest(_box(c, *_AGAINST))["inside"])
    most = v["width"] * v["depth"]
    shut = set(v["faces_against_something"])
    free = [face for face in _FACES if face not in shut]
    out: dict[str, Any] = {
        "where": "only on faces with the air of the room in front: "
        + (", ".join(free) or "none, as it stands now")
        + (f". NOT on: {', '.join(f for f in _FACES if f in shut)}" if shut else "")
    }
    for label, case, way in (("expected", v, (1.0, _THROUGH)), ("worst_case", worst, _AGAINST)):
        if limit <= case["room_temperature"]:
            out[label] = "the room alone is at the limit"
            continue

        def holds(
            more: dict,
            case: dict = case,
            way: tuple = way,
        ) -> bool:
            return at_rest(_box({**case, **closed, **more}, *way))["inside"] <= limit

        area = _smallest(lambda a: holds({"low_opening": a, "high_opening": a}), most)
        flow = _smallest(lambda q: holds({"fan_flow": q}), 1.0)
        out[label] = {}
        if area is None:
            out[label]["openings"] = "not even two as large as the whole base"
        else:
            # Two numbers: "each" beside one of them was read as the whole.
            out[label]["openings"] = {
                "low_one_free_area_cm2": rounded(area * 1e4, 3),
                "high_one_free_area_cm2": rounded(area * 1e4, 3),
                "each_like_a_square_with_a_side_of_cm": rounded(math.sqrt(area) * 100, 2),
            }
        out[label]["or_a_fan"] = (
            {
                "that_really_moves_m3_per_hour": rounded(flow * 3600, 3),
                "label_should_say_at_least_m3_per_hour": rounded(flow * 7200, 2),
                # Said beside the number: read only in ``where``, it was put on the back, against the wall.
                "blowing_out_high_on": " or ".join(f for f in free if f != "bottom")
                or "no face, as it stands now",
            }
            if flow is not None
            else "over 3600 m3/h"
        )
    return out


def _save(directory, job: Job, v: dict, net: Network, steady, courses, limit, checks) -> None:
    with programs.create(directory / "data.csv") as handle:
        table = csv.writer(handle)
        table.writerow(["minutes", "inside_degC", "coolest_case_degC", "hottest_case_degC"])
        for row in zip(courses[0]["s"], *(c["inside"] for c in courses)):
            table.writerow([f"{row[0] / 60:.4f}", *(f"{value - ZERO:.4f}" for value in row[1:])])
    save_model(directory, job, net, steady, checks)
    _draw(directory, job.name, courses, limit)


def save_model(
    directory,
    job: Job,
    net: Network,
    steady: dict,
    checks: list,
    shown: Optional[dict[str, str]] = None,
) -> None:
    """All that is needed to do it again elsewhere, with nothing of the computer it ran on."""
    model = {
        "made_by": "Ganjalf, a preliminary calculation and not a measure",
        "inputs": dict(job.said),
        "assumed": list(job.assumed),
        "units": {"temperature": "K", "heat": "W", "capacity": "J/K"},
        "nodes": [
            {k: x for k, x in vars(n).items() if x is not None}
            | {"settles_at_degC": rounded(steady[n.name] - ZERO, 6)}
            | ({"called": shown[n.name]} if shown else {})
            for n in net.nodes
        ],
        "links": [
            vars(k) | {"heat_W": rounded(k.flow(steady[k.a], steady[k.b]), 6)} for k in net.links
        ],
        "checks": checks,
    }
    programs.write(directory / "model.json", json.dumps(model, ensure_ascii = False, indent = 1))


def _draw(directory, title: str, courses: list[dict], limit: Optional[float]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize = (9, 4.2), dpi = 110, layout = "constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    best, cool, hot = courses
    minutes = [s / 60 for s in best["s"]]
    ends = [[value - ZERO for value in course["inside"]] for course in (cool, hot)]
    axis.fill_between(minutes, *ends, alpha = 0.2, color = "tab:blue", linewidth = 0)
    axis.plot(minutes, [value - ZERO for value in best["inside"]], color = "tab:blue", linewidth = 1.8)
    axis.axhline(best["room"][0] - ZERO, color = "tab:gray", linewidth = 1)
    axis.text(
        minutes[-1], best["room"][0] - ZERO, "room ", ha = "right", va = "bottom", color = "tab:gray"
    )
    if limit is not None:
        axis.axhline(limit - ZERO, color = "tab:red", linewidth = 1.2, linestyle = "--")
        axis.text(minutes[-1], limit - ZERO, "limit ", ha = "right", va = "bottom", color = "tab:red")
    axis.set_xlabel("min")
    axis.set_ylabel("°C")
    axis.set_xlim(0, minutes[-1])
    axis.grid(True, alpha = 0.3)
    axis.set_title(title, fontsize = 11)
    with programs.create(directory / "plot.png", "wb") as handle:
        figure.savefig(handle, format = "png")


ENCLOSURE = Capability(
    name = "enclosure_temperature",
    area = "thermal",
    what = "will something warm overheat closed in a cabinet, box, rack or case, and which openings or fan it needs",
    kind = "calculation",
    method = (
        "steady and in time: natural convection inside and outside each free face, conduction through the wall, "
        "radiation, and the air that changes through openings (warm air rises) or with fans. The range has the "
        "ends of the values given, and relations 30 to 40 % worse or better, with the inside air still or stirred "
        "by the fans of the device"
    ),
    inputs = (
        Input(
            "heat",
            "heat given off inside, all together",
            "W",
            needed = True,
            least = 0.01,
            most = 20000,
            find = "about the electricity it draws in use, not the size of its power supply: a socket meter "
            "reads it, or add up the parts under load; a range is fine",
        ),
        Input("width", "inside width", "cm", needed = True, least = 2, most = 1000, find = "tape measure"),
        Input(
            "height", "inside height", "cm", needed = True, least = 2, most = 1000, find = "tape measure"
        ),
        Input("depth", "inside depth", "cm", needed = True, least = 2, most = 1000, find = "tape measure"),
        Input(
            "room_temperature",
            "air of the room, on the warmest day it will be used",
            "degC",
            needed = True,
            least = -40,
            most = 60,
            find = "a room thermometer, or ask how hot it gets in summer",
        ),
        Input(
            "faces_against_something",
            "outer faces that touch a wall, the floor or other furniture, so that no heat gets out through them. "
            "A closed door with the room in front of it is not one",
            choices = _FACES,
            default = ["bottom", "back"],
        ),
        Input("material", "of the walls", choices = tuple(MATERIALS), default = "chipboard"),
        Input("wall_thickness", "of the walls", "mm", default = "18 mm", least = 0.2, most = 500),
        Input(
            "low_opening",
            "free area of the openings near the bottom that reach the air of the room; for a "
            "grille only the holes count, often half of it",
            "cm^2",
            least = 0,
        ),
        Input("high_opening", "the same near the top", "cm^2", least = 0),
        Input(
            "opening_distance",
            "height between the low and the high openings; without it, 80 % of the inside "
            "height",
            "cm",
            least = 0.5,
            most = 1000,
        ),
        Input(
            "single_opening",
            "the only opening, such as a cable hole or a missing door, when there are not "
            "both a low and a high one. One closed by a wall or full of cables does not count",
            "cm^2",
            least = 0,
        ),
        Input(
            "opening_height",
            "height of that single opening; without it, a square one",
            "cm",
            least = 0.1,
            most = 1000,
        ),
        Input(
            "fan_flow",
            "air that fans really carry out of the box; mounted, about half of what the label says",
            "m^3/h",
            least = 0,
            most = 20000,
        ),
        Input(
            "limit",
            "highest air temperature accepted around the device",
            "degC",
            common = True,
            default = "35 degC",
            least = -40,
            most = 200,
            find = "the operating temperature in the manual of the device; many computers "
            "and consoles say 35 degC",
        ),
        Input(
            "duration",
            "how long it works without a pause",
            "h",
            default = "4 h",
            least = 0.01,
            most = 1000,
        ),
    ),
    gives = (
        "the inside air temperature when it settles and after the given time, with a range; whether it passes the "
        "limit and when; how the heat gets out; the openings or the fan that would be enough; model, data and plot"
    ),
    checks = "heat in against heat out; a second method; ngspice on the same network where it is installed",
    limits = (
        "the air inside is taken as well mixed: next to an exhaust it is hotter, and warm air sucked in again by "
        "the device is not seen",
        "the temperature of the chips is not worked out, so give no number for it: they are tens of degrees above the "
        "air, and with the same fan speed they rise by about as many degrees as the air around them",
        "the mass of the device itself is not counted: in the first minutes the real air is cooler than the plot. What "
        "wood, walls and device store only delays the heat, it does not add to it",
        "sun on the box, heaters nearby and altitude are not counted",
        "not a proof of safety: batteries, mains wiring, ovens, flammable or medical things need a qualified person",
    ),
    helped_by = (("ngspice", "ngspice"),),
    work = _enclosure,
)


# ---------------------------------------------------------------- any network

# What says which way the heat goes, and what else it needs.
_WAYS = {
    "resistance": ("resistance", ()),
    "conductivity": ("conduction", ("area", "length")),
    "coefficient": ("convection", ("area",)),
    "emissivity": ("radiation", ("area",)),
    "air_flow": ("air_exchange", ()),
}


def _any_network(job: Job) -> dict:
    v = job.values
    if len(v["nodes"]) > _MOST_NODES or len(v["links"]) > 4 * _MOST_NODES:
        raise EngineeringError(f"at most {_MOST_NODES} nodes and {4 * _MOST_NODES} links")
    names: dict[str, str] = {}
    nodes = []
    for number, one in enumerate(v["nodes"]):
        key = one["name"].strip().lower()
        if not key or key in names:
            raise EngineeringError(f"node {number + 1} needs a name of its own")
        names[key] = f"n{number}"
        if one["fixed_temperature"] is not None and (one["heat"] or one["heat_capacity"]):
            raise EngineeringError(f"{one['name']} has a fixed temperature: no heat or capacity")
        nodes.append(
            Node(
                names[key],
                one["heat"] or 0.0,
                one["heat_capacity"] or 0.0,
                one["fixed_temperature"],
                one["starts_at"],
            )
        )
    cold = min((n.fixed for n in nodes if n.fixed is not None), default = 293.15)
    links = []
    for number, one in enumerate(v["links"], 1):
        ends = [names.get(one[end].strip().lower()) for end in ("from", "to")]
        if None in ends:
            raise EngineeringError(f"link {number}: no node of that name")
        told = [k for k in _WAYS if one[k]]
        if len(told) != 1:
            raise EngineeringError(
                f"link {number}: give one of {', '.join(_WAYS)}"
                + (f", not {' and '.join(told)}: two ways are two links" if told else "")
            )
        way, more = _WAYS[told[0]]
        if lacking := [k for k in more if not one[k]]:
            raise EngineeringError(f"link {number}: {told[0]} needs {' and '.join(lacking)} too")
        size = {
            "resistance": lambda o: 1 / o["resistance"],
            "conduction": lambda o: o["conductivity"] * o["area"] / o["length"],
            "convection": lambda o: o["coefficient"] * o["area"],
            "radiation": lambda o: o["emissivity"] * SIGMA * o["area"],
            "air_exchange": lambda o: AIR_MASS / cold * AIR_HEAT * o["air_flow"],
        }[way](one)
        links.append(Link(*ends, way, size))
    net = Network(tuple(nodes), tuple(links))
    shown = {names[key]: one["name"].strip() for key, one in zip(names, v["nodes"])}
    try:
        steady = at_rest(net)
    except EngineeringError as exc:
        raise EngineeringError(_with_names(str(exc), shown)) from None
    directory = programs.folder(job.workdir, AREA, job.name, "the network")
    programs.remove(directory, "plot.png", "data.csv", "model.json", "network.cir")
    checks = [_balance(net, steady)]
    circuit = by_ngspice(net, job, directory)
    free = [n.name for n in nodes if n.fixed is None]
    if circuit and free:
        far = max(free, key = lambda n: abs(circuit[n] - steady[n]))
        checks.append(
            _agrees("ngspice on the same network", steady[far], circuit[far], cold, "network.cir")
        )
    results: dict[str, Any] = {
        "settles_at_degC": {shown[n]: rounded(steady[n] - ZERO, 5) for n in shown},
        "heat_W": {
            f"{number} {one['from']} to {one['to']}": rounded(k.flow(steady[k.a], steady[k.b]))
            for number, (one, k) in enumerate(zip(v["links"], links), 1)
        },
    }
    place = f"{AREA}/{directory.name}/"
    files = [place + "model.json"]
    settled = bool(v["duration"]) and not any(n.capacity for n in nodes)
    if settled:
        # Nothing here takes time to warm up: what a duration can still tell is the energy, "how much a day".
        results[f"heat_over_{v['duration']:.6g}_s_kWh"] = {
            name: rounded(watts * v["duration"] / 3.6e6)
            for name, watts in results["heat_W"].items()
        }
    elif v["duration"]:
        course = in_time(net, v["duration"], job.cancel_event)
        results[f"after_{v['duration']:.6g}_s_degC"] = {
            shown[n]: rounded(course[n][-1] - ZERO, 5) for n in shown
        }
        with programs.create(directory / "data.csv") as handle:
            table = csv.writer(handle)
            table.writerow(["s", *(shown[n] + " degC" for n in shown)])
            for row in zip(course["s"], *(course[n] for n in shown)):
                table.writerow([f"{row[0]:.6g}", *(f"{value - ZERO:.4f}" for value in row[1:])])
        files.append(place + "data.csv")
    save_model(directory, job, net, steady, checks, shown)
    return {
        "ok": all(c["agrees"] for c in checks),
        "results": results,
        "checks": checks,
        "files": files + ([place + "network.cir"] if circuit else []),
        **(
            {"also_assumed": ["no heat_capacity given: everything at rest for the whole duration"]}
            if settled
            else {}
        ),
    }


def _with_names(text: str, shown: dict[str, str]) -> str:
    for own, name in sorted(shown.items(), key = lambda one: -len(one[0])):
        text = text.replace(own, name)
    return text


NETWORK = Capability(
    name = "heat_network",
    area = "thermal",
    what = "temperatures of parts joined by thermal resistances, walls, surfaces and air: heat sinks, insulation, "
    "losses of a room, times",
    kind = "calculation",
    method = "a network of temperatures (lumped capacities), solved at rest and, with a duration, in time",
    inputs = (
        Input(
            "nodes",
            "the temperatures; at least one is fixed, such as the room",
            needed = True,
            items = (
                Input("name", "its name", needed = True, text = True),
                Input(
                    "fixed_temperature",
                    "for one that does not change",
                    "degC",
                    least = -270,
                    most = 2500,
                ),
                Input("heat", "heat put in it", "W"),
                Input(
                    "heat_capacity",
                    "mass times specific heat, for the course in time",
                    "J/K",
                    least = 0,
                ),
                Input(
                    "starts_at",
                    "its temperature at the start; without it, the coolest fixed one",
                    "degC",
                    least = -270,
                    most = 2500,
                ),
            ),
        ),
        Input(
            "links",
            "the ways the heat goes; each says one of resistance, conductivity, coefficient, emissivity, air_flow",
            needed = True,
            items = (
                Input("from", "a node", needed = True, text = True),
                Input("to", "a node", needed = True, text = True),
                Input(
                    "resistance",
                    "alone, and only if a datasheet says it: a wall or insulation is conductivity, area and length",
                    "K/W",
                    least = 0,
                ),
                Input(
                    "conductivity",
                    "of a layer, with area and length: foam 0.03, wood 0.13, brick 0.7, steel 50",
                    "W/(m*K)",
                    least = 0,
                ),
                Input("area", "crossed by the heat", "m^2", least = 0),
                Input("length", "thickness the heat goes through", "m", least = 0),
                Input(
                    "coefficient",
                    "of a surface to the air, with area: still air 5..10, a fan 20..100",
                    "W/(m^2*K)",
                    least = 0,
                ),
                Input(
                    "emissivity",
                    "of a surface that radiates, with area: paint and wood 0.9, bright metal 0.1",
                    "",
                    least = 0,
                    most = 1,
                ),
                Input(
                    "air_flow",
                    "alone: air that goes from one to the other and is replaced",
                    "m^3/h",
                    least = 0,
                ),
            ),
        ),
        Input("duration", "to have the course in time as well", "s", least = 0, most = 1e9),
    ),
    gives = "every temperature at rest, the heat of each link and, with a duration, the course in time",
    checks = "heat in against heat out; ngspice on the same network where it is installed",
    limits = (
        "each node has one temperature: a large or slow part needs several nodes",
        "the coefficients are those given: a wrong one gives a wrong temperature",
        "no change of state, such as ice or steam",
    ),
    helped_by = (("ngspice", "ngspice"),),
    work = _any_network,
)
