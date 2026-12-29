# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: what every engineering capability says of itself, whatever the discipline.

A capability is one thing Ganjalf can work out: what it needs (with units, limits, and how somebody without
instruments can find it), what it takes for granted, what it gives back, how it is checked and where it stops
being valid. Adding one means describing it and writing its ``work``; the tool, the reading of units, the
missing data, the ranges and the files are the same for all.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from . import calculate, programs
from .calculate import Quantity
from .programs import EngineeringError

_MOST_RANGES = 6
# "200..400 W", "200 W to 400 W", "200-400 W": what somebody who does not know the exact value can give.
_RANGE = re.compile(
    r"^\s*([-+]?[\d.]+(?:e[-+]?\d+)?)\s*([^\s\d.][^.]*?)?\s*(?:\.\.+|\u2013|\u2026|-|\bto\b|\ba\b)\s*"
    r"([\d.]+(?:e[-+]?\d+)?)\s*(\S.*?)?\s*$",
    re.IGNORECASE,
)
_BARE = re.compile(r"^\s*[-+]?[\d.]+(e[-+]?\d+)?\s*$", re.IGNORECASE)
# "10 cm dal muro", "1.5 kg concentrated at the tip": where or how, after the quantity. Only words that leave
# the number as it is: "each", "per metre" and "x 2" do not, and stay refused.
_WHERE = re.compile(
    r"\s*[,(]?\s*\b(?:from|away|concentrat\w*|(?:all )?together|in total[ei]?|d(?:al|alla|allo|all'|agli|ai)|in tutto|"
    r"distribuit\w*|spread|evenly)\b(?!.*(?:\d|\beach\b|\bper\b|\bogni\b|\bciascun\w*|\bcad\w*|\bevery\b|/)).*$",
    re.IGNORECASE,
)
_DECIMAL_COMMA = re.compile(r"(?<=\d),(?=\d)")


@dataclass(frozen = True)
class Input:
    """One value a capability takes. ``unit`` is any unit of its kind: "W" takes kW too; "" is a number."""

    name: str
    what: str
    unit: str = ""
    default: Any = None  # taken, and said, when it is not given
    needed: bool = False
    find: str = ""  # how a person without instruments finds it out
    least: Optional[float] = None  # in ``unit``
    most: Optional[float] = None
    choices: tuple[str, ...] = ()
    items: tuple["Input", ...] = ()  # a list of objects with these values
    text: bool = False
    common: bool = False  # not needed, but often given: named before the first call
    # Words for the value it has when it is left out, from the other inputs: a weight "at the tip" of a hook.
    left_out: Optional[Callable[[str, dict], bool]] = None

    def told(self) -> dict:
        out: dict[str, Any] = {"what": self.what}
        if self.unit:
            out["unit"] = self.unit
        if self.choices:
            out["one_of"] = list(self.choices)
        if self.needed:
            out["needed"] = True
        elif self.default is not None:
            out["if_not_given"] = self.default
        if self.find:
            out["how_to_find_it"] = self.find
        if self.items:
            out["list_of"] = {one.name: one.told() for one in self.items}
        return out


@dataclass(frozen = True)
class Capability:
    name: str
    area: str
    what: str  # one line, in the words of who has the problem
    kind: str  # "calculation" or "simulation": never a measurement
    method: str = ""
    inputs: tuple[Input, ...] = ()
    gives: str = ""
    checks: str = ""
    limits: tuple[str, ...] = ()
    needs: tuple[tuple[str, str], ...] = ()  # (program, its name for people)
    helped_by: tuple[tuple[str, str], ...] = ()  # used where installed, never asked for
    work: Optional[Callable[["Job"], dict]] = None
    tool: Any = None  # a module with TOOL and simulate(), for what is a tool of its own already

    def missing_program(self) -> Optional[str]:
        """Why it cannot run on this computer, or None."""
        for name, label in self.needs:
            try:
                programs.need(name, label)
            except EngineeringError as exc:
                return str(exc)
        return None

    def form(self) -> dict:
        """What to give, to read before asking the user or running it."""
        out: dict[str, Any] = {"capability": self.name, "discipline": self.area, "what": self.what}
        if self.tool is not None:
            out["inputs"] = self.tool.TOOL["function"]["parameters"]
            out["about"] = self.tool.TOOL["function"]["description"]
        else:
            out["inputs"] = {one.name: one.told() for one in self.inputs}
            out["gives"] = self.gives
            out["method"] = self.method
            out["checked_by"] = self.checks
            out["not_valid_for"] = list(self.limits)
        missing = self.missing_program()
        out["available"] = missing is None
        if missing:
            out["why_not"] = missing
        return out


@dataclass(frozen = True)
class Job:
    """One call, read and checked. ``values`` are in SI units; a range is in ``ranges`` too."""

    name: str
    values: Mapping[str, Any]
    ranges: Mapping[str, tuple[float, float]]
    said: Mapping[str, Any]  # as given, for the saved model
    assumed: tuple[str, ...]
    used: Mapping[str, str]  # every value given, as it was read
    workdir: str
    cancel_event: Any = None

    def corners(self) -> list[dict[str, Any]]:
        """Every combination of the ends of the ranges; one, with the values, where there is none."""
        names = list(self.ranges)
        return [
            {**self.values, **dict(zip(names, ends))}
            for ends in itertools.product(*(self.ranges[name] for name in names))
        ]


# ---------------------------------------------------------------- reading the values


def _kind(unit: str) -> tuple[float, ...]:
    """The dimensions of a unit such as "W" or "kg/m^3"."""
    return _quantity(f"1 {unit}").dims if unit else Quantity(0.0).dims


def _quantity(text: str) -> Quantity:
    step = calculate._read(text, 1)
    return calculate._run([step], {})[step.name]


def _wants(field: Input, text: str) -> float:
    raise EngineeringError(
        f"{field.name} needs its unit, for example '{text.strip()} {field.unit}'"
    )


def _one(field: Input, text: str) -> float:
    try:
        found = _quantity(text)
    except EngineeringError as exc:
        raise EngineeringError(f"{field.name}: {str(exc).removeprefix('step 1 ')}") from None
    if found.plain and field.unit:
        # The form says the unit: a bare number is in it, and the answer says back how it was read.
        return (
            _one(field, f"{text.strip()} {field.unit}")
            if _BARE.match(text)
            else _wants(field, text)
        )
    if found.dims != _kind(field.unit):
        wanted = field.unit or "a number without unit"
        raise EngineeringError(
            f"{field.name} is in {calculate.dims_text(found.dims)}, but it must be {wanted}"
        )
    return found.value


def _size(field: Input) -> float:
    return 1.0 if field.unit in ("", "degC") else _quantity(f"1 {field.unit}").value


def _within(field: Input, value: float) -> float:
    shown = value - 273.15 if field.unit == "degC" else value / _size(field)
    # The rounding of a unit is not a limit passed.
    slack = 1e-9 * max(1.0, abs(shown))
    if field.least is not None and shown < field.least - slack:
        raise EngineeringError(
            f"{field.name} is {shown:.6g} {field.unit}: the least is {field.least:g}".replace(
                " :", ":"
            )
        )
    if field.most is not None and shown > field.most + slack:
        raise EngineeringError(
            f"{field.name} is {shown:.6g} {field.unit}: the most is {field.most:g}".replace(
                " :", ":"
            )
        )
    return value


def _ends(field: Input, given: Any) -> tuple[float, float]:
    """The value given, as the two ends of a range: the same twice when it is one value."""
    if isinstance(given, (list, tuple)) and len(given) == 2:
        ends = [_ends(field, one)[0] for one in given]
    elif isinstance(given, bool) or not isinstance(given, (str, int, float)):
        raise EngineeringError(f"{field.name} is a quantity such as '1 {field.unit}'".rstrip())
    else:
        text = _DECIMAL_COMMA.sub(".", str(given)).replace("°C", "degC").replace("º", "°")
        text = _WHERE.sub("", text) or text
        match = _RANGE.match(text) if not isinstance(given, (int, float)) else None
        if match:
            low, first, high, last = match.groups()
            unit = last or first or ""
            ends = [_one(field, f"{low} {first or unit}"), _one(field, f"{high} {unit}")]
        else:
            ends = [_one(field, text)] * 2
    low, high = sorted(_within(field, one) for one in ends)
    return low, high


def _choice(field: Input, given: Any) -> str:
    text = str(given).strip().lower().replace(" ", "_")
    if text not in field.choices:
        raise EngineeringError(f"{field.name} is one of: {', '.join(field.choices)}")
    return text


def _value(field: Input, value: Any) -> tuple[Any, Optional[tuple[float, float]]]:
    """(the value, its range if it is one)."""
    if field.items:
        return _rows(field, value), None
    if field.choices:
        if isinstance(value, list):
            return [_choice(field, one) for one in value], None
        return _choice(field, value), None
    if field.text:
        return str(value)[:80], None
    low, high = _ends(field, value)
    return (low + high) / 2, (low, high) if high > low else None


def _rows(field: Input, value: Any) -> list[dict]:
    if not isinstance(value, list) or not all(isinstance(one, dict) for one in value):
        raise EngineeringError(f"{field.name} is a list of objects")
    rows = []
    for number, one in enumerate(value, 1):
        here = f"{field.name} {number}: "
        row, between, _, lacking = _read_fields(field.items, one, here)
        if lacking:
            raise EngineeringError(f"{here}{', '.join(f.name for f in lacking)} is missing")
        if between:
            raise EngineeringError(f"{here}{next(iter(between))} takes one value, not a range")
        rows.append(row)
    return rows


def _shown(field: Input, value: Any, between: Optional[tuple[float, float]]) -> str:
    """A value as it was read, in the unit of the form."""
    if field.items:
        rows = [
            ", ".join(
                f"{one.name} {_shown(one, row[one.name], None)}"
                for one in field.items
                if row[one.name] is not None and row[one.name] != ""
            )
            for row in value
        ]
        return "; ".join(rows)[:1500]
    if isinstance(value, list):
        return ", ".join(value) or "none"
    if isinstance(value, str):
        return value
    ends = [
        f"{one - 273.15 if field.unit == 'degC' else one / _size(field):.6g}"
        for one in (between or (value,))
    ]
    return " to ".join(ends) + (f" {field.unit}" if field.unit else "")


_WORDS = ("question", "note", "notes", "goal", "problem", "description")


def _read_fields(
    fields: tuple[Input, ...],
    given: dict,
    inside: str = "",
) -> tuple[dict, dict, list[str], list[Input]]:
    """(values, ranges, what was assumed, what is missing)."""
    names = {field.name for field in fields}
    # What the user asked, sent along in words, is no reason to refuse the numbers.
    words = [k for k in given if k in _WORDS and k not in names and isinstance(given[k], str)]
    given = {k: v for k, v in given.items() if k not in words}
    # "support" for "supports": one letter lost the call, and a minute with it. When other names are made up
    # too, the whole form goes back, with all of them.
    nearly = {}
    for name in [k for k in given if isinstance(k, str) and k not in names]:
        near = [n for n in names if n.rstrip("s") == name.rstrip("s") and n not in given]
        if len(near) == 1 and near[0] not in nearly.values():
            nearly[name] = near[0]
    if all(name in names or name in nearly for name in given):
        given = {nearly.get(name, name): value for name, value in given.items()}
    unknown = [str(name) for name in given if name not in names]
    if unknown:
        raise EngineeringError(
            f"{inside}no input {', '.join(unknown[:5])}; there are: {', '.join(f.name for f in fields)}"
        )
    values: dict[str, Any] = {}
    ranges: dict[str, tuple[float, float]] = {}
    assumed: list[str] = [f"{name}: not read here, only the values are" for name in words]
    missing: list[Input] = []
    wrong: list[str] = []
    for field in fields:
        value = given.get(field.name)
        if (
            field.left_out
            and isinstance(value, str)
            and field.left_out(value.strip().lower(), given)
        ):
            value = None
        if value is None or value == "" or (value == [] and not field.choices):
            if field.needed:
                missing.append(field)
                continue
            if field.default is None:
                values[field.name] = [] if field.items else None
                continue
            value = field.default
            assumed.append(f"{field.name} = {value} ({field.what})")
        try:
            values[field.name], between = _value(field, value)
        except EngineeringError as exc:
            wrong.append(str(exc))
            continue
        if between:
            ranges[field.name] = between
    if wrong:
        raise EngineeringError(inside + "; ".join(wrong[:6]))
    return values, ranges, assumed, missing


def read(
    capability: Capability,
    given: dict,
    name: Any,
    workdir: str,
    cancel_event: Any = None,
) -> Job | dict:
    """The call ready to run, or the answer that says which data are still missing."""
    try:
        values, ranges, assumed, missing = _read_fields(capability.inputs, given)
    except EngineeringError as exc:
        # Called straight away with names of its own (span, load): with the whole form one more try is enough.
        return {
            "ok": False,
            "error": str(exc),
            "inputs": {field.name: field.told() for field in capability.inputs},
            "not_valid_for": list(capability.limits),
            "next": "Nothing was worked out. Call again with these names, units and choices.",
        }
    if missing:
        return {
            "ok": False,
            "missing": {
                field.name: {k: v for k, v in field.told().items() if k != "needed"}
                for field in missing
            },
            "next": (
                "Ask the user for these only, all together, in everyday words, and say how each can be found or "
                "guessed. Where the user does not know a value, a range such as '200..400 W' is accepted. "
                "Do not make up a measure that only the user can know. The size of a part that you are designing is "
                "yours to choose, not the user's to know: call again with a first one, and change it by the result."
            ),
        }
    if len(ranges) > _MOST_RANGES:
        raise EngineeringError(f"at most {_MOST_RANGES} values can be ranges")
    return Job(
        name = programs.slug(name) or capability.name,
        values = values,
        ranges = ranges,
        said = dict(given),
        assumed = tuple(assumed),
        used = {
            field.name: _shown(field, values[field.name], ranges.get(field.name))
            for field in capability.inputs
            if values.get(field.name) is not None
            and field.name in given
            and given[field.name] is not None
        },
        workdir = workdir,
        cancel_event = cancel_event,
    )


def rounded(value: float, digits: int = 4) -> float:
    return float(f"{value:.{digits}g}") if math.isfinite(value) else value
