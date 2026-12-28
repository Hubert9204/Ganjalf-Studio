# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the ``calculate`` tool. Arithmetic with units of measure: a sum of volts and amperes, or the
exponential of a voltage, is an error and not a number.

Nothing is executed: the expressions are read into a tree and only the operations below exist.
"""

from __future__ import annotations

import ast
import itertools
import math
import re
from dataclasses import dataclass
from typing import Any, Callable

from .programs import EngineeringError

BASE = ("m", "kg", "s", "A", "K", "mol", "cd")
_NONE = (0.0,) * 7
_MAX_STEPS = 40
_MAX_CORNERS = 10

TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": (
            "Exact arithmetic with units of measure: use it for every calculation with physical "
            "quantities instead of working it out in your head. Units are checked, so a wrong formula "
            "often shows by itself. Each step is 'name = expression', later steps use the names of the "
            "earlier ones, and every quantity needs one; add 'in unit' to choose the unit of the result. Every number needs its unit: "
            "4.7 kohm, 100 nF, 10 V/us, 25 degC. Write a given value as the question has it, 10 m and not "
            "10e-3 m: the tool converts. Check the values it says back against the question. Functions: sqrt exp ln log10 sin cos tan atan atan2 "
            "(radians, or 30 deg) abs min max parallel(a, b, ...) db(ratio of amplitudes) dbp(ratio of "
            "powers), e12 e24 e96 (nearest standard value). Constants: pi q_e k_B eps0 mu0 c0 g0 N_A "
            "h_P. With tolerances, the worst cases come back too."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "e.g. ['R = 4.7 kohm', 'C = 100 nF', 'f = 1/(2*pi*R*C) in Hz', 'w = 2*pi*f']"
                    ),
                },
                "tolerances": {
                    "type": "object",
                    "additionalProperties": {"type": "number"},
                    "description": 'optional, percent for each name, e.g. {"R": 1, "C": 10}',
                },
            },
            "required": ["steps"],
        },
    },
}


@dataclass(frozen = True)
class Quantity:
    value: float
    dims: tuple[float, ...] = _NONE

    @property
    def plain(self) -> bool:
        return self.dims == _NONE


def _dims(**powers: float) -> tuple[float, ...]:
    return tuple(float(powers.get(name, 0)) for name in BASE)


# name: (size in SI, dimensions, whether it takes a prefix)
_W = _dims(kg = 1, m = 2, s = -3)
_V = _dims(kg = 1, m = 2, s = -3, A = -1)
_UNITS: dict[str, tuple[float, tuple[float, ...], bool]] = {
    "m": (1, _dims(m = 1), True),
    "g": (1e-3, _dims(kg = 1), True),
    "s": (1, _dims(s = 1), True),
    "A": (1, _dims(A = 1), True),
    "K": (1, _dims(K = 1), True),
    "mol": (1, _dims(mol = 1), True),
    "cd": (1, _dims(cd = 1), False),
    "V": (1, _V, True),
    "W": (1, _W, True),
    "VA": (1, _W, True),
    "var": (1, _W, True),
    "ohm": (1, _dims(kg = 1, m = 2, s = -3, A = -2), True),
    "S": (1, _dims(kg = -1, m = -2, s = 3, A = 2), True),
    "F": (1, _dims(kg = -1, m = -2, s = 4, A = 2), True),
    "H": (1, _dims(kg = 1, m = 2, s = -2, A = -2), True),
    "C": (1, _dims(A = 1, s = 1), True),
    "Hz": (1, _dims(s = -1), True),
    "J": (1, _dims(kg = 1, m = 2, s = -2), True),
    "eV": (1.602176634e-19, _dims(kg = 1, m = 2, s = -2), True),
    "N": (1, _dims(kg = 1, m = 1, s = -2), True),
    # A moment, and never a nanometre (nm) or a millinewton metre by mistake: the letters say which.
    "Nm": (1, _dims(kg = 1, m = 2, s = -2), True),
    "Nmm": (1e-3, _dims(kg = 1, m = 2, s = -2), False),
    "Pa": (1, _dims(kg = 1, m = -1, s = -2), True),
    "bar": (1e5, _dims(kg = 1, m = -1, s = -2), True),
    "T": (1, _dims(kg = 1, s = -2, A = -1), True),
    "Wb": (1, _dims(kg = 1, m = 2, s = -2, A = -1), True),
    "L": (1e-3, _dims(m = 3), True),
    "Wh": (3600, _dims(kg = 1, m = 2, s = -2), True),
    "Ah": (3600, _dims(A = 1, s = 1), True),
    "min": (60, _dims(s = 1), False),
    "h": (3600, _dims(s = 1), False),
    "day": (86400, _dims(s = 1), False),
    "rad": (1, _NONE, True),
    "deg": (math.pi / 180, _NONE, False),
    "rpm": (1 / 60, _dims(s = -1), False),
    "percent": (0.01, _NONE, False),
    "ppm": (1e-6, _NONE, False),
    "atm": (101325, _dims(kg = 1, m = -1, s = -2), False),
    "inch": (0.0254, _dims(m = 1), False),
    "mil": (2.54e-5, _dims(m = 1), False),
}
# The Greek letter and the ohm sign are two characters that look alike; so are the two micro signs.
_ALIASES = {
    "\u03a9": "ohm",
    "\u2126": "ohm",
    "Ohm": "ohm",
    "ohms": "ohm",
    "%": "percent",
    "°": "deg",
    "l": "L",
    **dict.fromkeys(("days", "giorno", "giorni"), "day"),
    **dict.fromkeys(("hour", "hours", "ora", "ore"), "h"),
    **dict.fromkeys(("minute", "minutes", "minuto", "minuti"), "min"),
    **dict.fromkeys(("second", "seconds", "secondo", "secondi"), "s"),
}
# What a plain number may be counted in: the energy of a battery over that of a day is a number of days.
_COUNTED = (
    "day",
    "days",
    "giorno",
    "giorni",
    "times",
    "volte",
    "cycles",
    "cicli",
    "pieces",
    "pezzi",
)
_PREFIXES = {
    "f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "\u00b5": 1e-6, "\u03bc": 1e-6, "m": 1e-3, "c": 1e-2,
    "d": 1e-1, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12,
}  # fmt: skip
_CONSTANTS = {
    "pi": Quantity(math.pi),
    "q_e": Quantity(1.602176634e-19, _UNITS["C"][1]),
    "k_B": Quantity(1.380649e-23, _dims(kg = 1, m = 2, s = -2, K = -1)),
    "eps0": Quantity(8.8541878188e-12, _dims(kg = -1, m = -3, s = 4, A = 2)),
    "mu0": Quantity(1.25663706127e-6, _dims(kg = 1, m = 1, s = -2, A = -2)),
    "c0": Quantity(299792458.0, _dims(m = 1, s = -1)),
    "g0": Quantity(9.80665, _dims(m = 1, s = -2)),
    "N_A": Quantity(6.02214076e23, _dims(mol = -1)),
    "h_P": Quantity(6.62607015e-34, _dims(kg = 1, m = 2, s = -1)),
}
# What a result is shown in when no unit is asked for. 1/s stays 1/s: it may be an angular frequency.
_SHOWN = ("V", "A", "ohm", "F", "H", "W", "J", "N", "Pa", "T", "Wb", "C", "S", "s", "m", "K", "mol")


def unit(name: str) -> Quantity:
    name = _ALIASES.get(name, name)
    found = _UNITS.get(name)
    if found:
        return Quantity(found[0], found[1])
    head, tail = name[:1], _ALIASES.get(name[1:], name[1:])
    if head in _PREFIXES and tail in _UNITS and _UNITS[tail][2]:
        return Quantity(_PREFIXES[head] * _UNITS[tail][0], _UNITS[tail][1])
    if name == "dB":
        # Taken as a plain number, 5 V * 3 dB would be 15 V.
        raise EngineeringError(
            "a number in dB cannot be multiplied like a unit: 3 dB is a factor 10^(3/20) between amplitudes and "
            "10^(3/10) between powers. A result is shown in dB with db(ratio) or dbp(ratio)"
        )
    if name in _PREFIXES:
        raise EngineeringError(
            f"'{name}' alone is no unit: write it whole, such as {name}ohm or {name}Hz"
        )
    raise EngineeringError(f"unknown unit or name: {name}")


def dims_text(dims: tuple[float, ...]) -> str:
    if dims == _NONE:
        return "no unit"
    for name in _SHOWN:
        if _UNITS[name][1] == dims:
            return name
    for name in ("V", "A", "W", "N"):
        for other in ("s", "m", "K", "A", "Hz"):
            left, right = _UNITS[name][1], _UNITS[other][1]
            if dims == tuple(x - y for x, y in zip(left, right)):
                return f"{name}/{other}"
    up = [f"{n}{'' if p == 1 else f'^{p:g}'}" for n, p in zip(BASE, dims) if p > 0]
    down = [f"{n}{'' if p == -1 else f'^{-p:g}'}" for n, p in zip(BASE, dims) if p < 0]
    text = "*".join(up) or "1"
    return text + (f"/({'*'.join(down)})" if len(down) > 1 else f"/{down[0]}" if down else "")


# ---------------------------------------------------------------- operations


def _same(a: Quantity, b: Quantity, what: str) -> None:
    if a.dims != b.dims:
        raise EngineeringError(f"cannot {what} {dims_text(a.dims)} and {dims_text(b.dims)}")


def _pure(name: str, function: Callable[[float], float]) -> Callable[..., Quantity]:
    def call(x: Quantity) -> Quantity:
        if not x.plain:
            raise EngineeringError(f"{name} needs a number without unit, not {dims_text(x.dims)}")
        return Quantity(function(x.value))

    return call


def _power(a: Quantity, b: Quantity) -> Quantity:
    if not b.plain:
        raise EngineeringError("an exponent has no unit")
    if abs(b.value) > 400:
        raise EngineeringError("the exponent is too large")
    result = a.value**b.value
    if isinstance(result, complex):
        raise EngineeringError("the root of a negative number")
    return Quantity(result, tuple(round(d * b.value, 9) + 0.0 for d in a.dims))


def _pick(chosen: Callable) -> Callable[..., Quantity]:
    def call(*many: Quantity) -> Quantity:
        for other in many[1:]:
            _same(many[0], other, "compare")
        return Quantity(chosen(q.value for q in many), many[0].dims)

    return call


def _parallel(*many: Quantity) -> Quantity:
    for other in many[1:]:
        _same(many[0], other, "put in parallel")
    if any(q.value == 0 for q in many):
        return Quantity(0.0, many[0].dims)
    return Quantity(1 / sum(1 / q.value for q in many), many[0].dims)


_E24 = (
    10, 11, 12, 13, 15, 16, 18, 20, 22, 24, 27, 30, 33, 36, 39, 43, 47, 51, 56, 62, 68, 75, 82, 91,
)  # fmt: skip


def _series(values: tuple[float, ...]) -> Callable[[Quantity], Quantity]:
    def call(x: Quantity) -> Quantity:
        if x.value <= 0:
            raise EngineeringError("a standard value is of a positive quantity")
        # Decades by powers of ten of the unit as written do not matter: the series repeats in each.
        decade = 10.0 ** math.floor(math.log10(x.value))
        near = [v / values[0] * decade * scale for scale in (0.1, 1, 10) for v in values]
        return Quantity(min(near, key = lambda n: abs(math.log(n / x.value))), x.dims)

    return call


def _atan2(a: Quantity, b: Quantity) -> Quantity:
    _same(a, b, "compare")
    return Quantity(math.atan2(a.value, b.value))


def _decibel(factor: float) -> Callable[[float], float]:
    return lambda ratio: factor * math.log10(abs(ratio))


_FUNCTIONS: dict[str, tuple[int, int, Callable[..., Quantity]]] = {
    "sqrt": (1, 1, lambda x: _power(x, Quantity(0.5))),
    "abs": (1, 1, lambda x: Quantity(abs(x.value), x.dims)),
    "min": (1, 50, _pick(min)),
    "max": (1, 50, _pick(max)),
    "parallel": (2, 50, _parallel),
    "atan2": (2, 2, _atan2),
    "e12": (1, 1, _series(_E24[::2])),
    "e24": (1, 1, _series(_E24)),
    "e96": (1, 1, _series(tuple(round(100 * 10 ** (i / 96)) for i in range(96)))),
    "db": (1, 1, _pure("db", _decibel(20))),
    "dbp": (1, 1, _pure("dbp", _decibel(10))),
    **{
        name: (1, 1, _pure(name, function))
        for name, function in {
            "exp": math.exp,
            "ln": math.log,
            "log": math.log10,
            "log10": math.log10,
            "log2": math.log2,
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "asin": math.asin,
            "acos": math.acos,
            "atan": math.atan,
            "sinh": math.sinh,
            "cosh": math.cosh,
            "tanh": math.tanh,
        }.items()
    },
}


# ---------------------------------------------------------------- reading an expression

_WORD = r"[A-Za-z\u00b5\u03bc\u03a9\u2126°%][\w\u03a9\u2126]*(?![\w(])"
_FACTOR = rf"{_WORD}(?:\*\*-?\d+)?"
# A number, its unit, and what is written against it without spaces: 0.017 ohm*mm^2/m, 0.6 W/(m*K).
_NUMBER_UNIT = re.compile(
    r"(?<![\w.])((?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
    r"(?:\s*(degC|[A-Za-z\u00b5\u03bc\u03a9\u2126°%][A-Za-z\u03a9\u2126]*)(?:\*\*(-?\d+))?"
    rf"((?:[*/](?:{_FACTOR}|\({_FACTOR}(?:[*/]{_FACTOR})*\)))*))?"
)
_NAMES = re.compile(_WORD)


def _is_unit(name: str) -> bool:
    try:
        unit(name)
    except EngineeringError:
        return name == "degC"
    return True


# Where 0 degC lies, under a name nobody can write. Moved by one degree it tells a temperature from a difference.
_ZERO = "\0zero"
_KELVIN = 273.15


def _zero(names: dict[str, Quantity]) -> float:
    return names[_ZERO].value if _ZERO in names else _KELVIN


def _source(text: str) -> str:
    text = text.replace("^", "**").replace("·", "*").replace("×", "*").replace("−", "-")
    text = text.replace("°C", "degC").replace("℃", "degC")

    def quantity(match: re.Match) -> str:
        number, name, power, rest = match.groups()
        if not name:
            return number
        if name == "degC" and rest and _is_unit(_NAMES.search(rest).group(0)):  # type: ignore[union-attr]
            # 50 degC/W is fifty degrees more for each watt, not 323 kelvin.
            name = "K"
        # "3 in ..." is cut off before; a name after a number is always its unit.
        head = f"UP_({name!r}, {power!r})" if power else f"U_({name!r})"
        return f"({number}*{head}{_NAMES.sub(joined, rest)})"

    def joined(match: re.Match) -> str:
        if match.group(0) == "degC":
            return "UN_('K')"
        # Multiplied straight on, V or C is rather a quantity left without a value: 100 nF*V^2.
        multiplied = (
            match.string[: match.start()].endswith("*") and "(" not in match.string[: match.start()]
        )
        return f"{'UT_' if multiplied else 'UN_'}({match.group(0)!r})"

    return _NUMBER_UNIT.sub(quantity, text)


_LENGTH_OR_TIME = (_dims(m = 1), _dims(s = 1))


def _no_value(name: str) -> EngineeringError:
    return EngineeringError(
        f"{name} has no value: give it in an earlier step, as '{name} = 12 V'. A unit goes right after its "
        "number, without spaces inside it: 10 V/us, 5 N*m, 100 s^-1"
    )


def _unit_power(name: str, power: str) -> Quantity:
    """2.5 mm^2 is an area. In 5 V^2 the number may be meant to be squared too: nothing is guessed."""
    size = unit(name)
    if size.dims not in _LENGTH_OR_TIME:
        raise EngineeringError(
            f"'{name}^{power}' after a number can be read in two ways: write (5 {name})^{power} to raise the "
            f"number too, or 5 {'*'.join([name] * 2)} for the unit alone"
        )
    return _power(size, Quantity(float(power)))


def _evaluate(
    node: ast.AST,
    names: dict[str, Quantity],
    depth: int = 0,
) -> Quantity:
    if depth > 60:
        raise EngineeringError("the expression is nested too deeply")
    below = depth + 1
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Quantity(float(node.value))
    if isinstance(node, ast.Name):
        for known in (names, _CONSTANTS):
            if node.id in known:
                return known[node.id]
        # Never taken for a unit: V^2/R with V not given was one volt squared over R, and looked right.
        raise _no_value(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        below_zero = node.operand
        if (
            isinstance(node.op, ast.USub)
            and isinstance(below_zero, ast.BinOp)
            and ast.unparse(below_zero.right) == "U_('degC')"
        ):
            # -5 degC is five degrees below zero, not minus 278 K.
            return Quantity(
                _zero(names) - _evaluate(below_zero.left, names, below).value, _UNITS["K"][1]
            )
        inner = _evaluate(node.operand, names, below)
        return Quantity(-inner.value, inner.dims) if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.BinOp):
        right = node.right
        if (
            isinstance(node.op, ast.Mult)
            and isinstance(right, ast.Call)
            and isinstance(right.func, ast.Name)
            and right.func.id == "U_"
        ):
            number, name = _evaluate(node.left, names, below), right.args[0].value  # type: ignore[attr-defined]
            if name == "degC":
                return Quantity(number.value + _zero(names), _UNITS["K"][1])
            size = unit(name)
            return Quantity(number.value * size.value, size.dims)
        a, b = _evaluate(node.left, names, below), _evaluate(right, names, below)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            _same(a, b, "add" if isinstance(node.op, ast.Add) else "subtract")
            sign = 1 if isinstance(node.op, ast.Add) else -1
            return Quantity(a.value + sign * b.value, a.dims)
        if isinstance(node.op, ast.Mult):
            return Quantity(a.value * b.value, tuple(x + y for x, y in zip(a.dims, b.dims)))
        if isinstance(node.op, ast.Div):
            return Quantity(a.value / b.value, tuple(x - y for x, y in zip(a.dims, b.dims)))
        if isinstance(node.op, ast.Pow):
            return _power(a, b)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if node.func.id == "UP_":
            return _unit_power(*(arg.value for arg in node.args))  # type: ignore[attr-defined]
        if node.func.id in ("UN_", "UT_"):
            # Written against a unit: a name of the user, as in 5 V/R1, or the rest of the unit.
            name = node.args[0].value  # type: ignore[attr-defined]
            known = names.get(name) or _CONSTANTS.get(name)
            if known is None and node.func.id == "UT_" and unit(name).dims not in _LENGTH_OR_TIME:
                raise _no_value(name)
            return known or unit(name)
        found = _FUNCTIONS.get(node.func.id)
        if found is None:
            raise EngineeringError(
                f"unknown function {node.func.id}: there are {', '.join(_FUNCTIONS)}"
            )
        least, most, function = found
        if not least <= len(node.args) <= most:
            raise EngineeringError(f"{node.func.id} got {len(node.args)} values")
        return function(*(_evaluate(arg, names, below) for arg in node.args))
    raise EngineeringError("only numbers with units, names, + - * / ^ and the listed functions")


_STEP = re.compile(r"^\s*(?:([A-Za-z_]\w*)\s*=(?!=)\s*)?(.+?)(?:\s+in\s+([^=]+?))?\s*$", re.DOTALL)


@dataclass(frozen = True)
class Step:
    name: str
    tree: ast.AST
    shown_in: str
    text: str


def _read(text: str, number: int) -> Step:
    if len(text) > 600:
        raise EngineeringError(f"step {number} is too long")
    match = _STEP.match(text)
    name, expression, shown_in = match.groups() if match else (None, "", None)
    if name in _CONSTANTS or name in _FUNCTIONS or name in ("U_", "UP_", "UN_", "UT_"):
        raise EngineeringError(f"step {number}: {name} is taken, use another name")
    try:
        tree = ast.parse(_source(expression), mode = "eval").body
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        hint = (
            ". One = in a step: the name, then only the expression with its numbers"
            if re.search(r"(?<![=<>!])=(?!=)", expression)
            else ". After 'in' goes only a unit, such as cm^3"
            if re.search(r"\d\s+[A-Za-z]\S*\s+per\b", expression)
            else ""
        )
        raise EngineeringError(
            f"step {number} cannot be read: {text.strip()[:80]!r}{hint}"
        ) from None
    return Step(name or f"step{number}", tree, (shown_in or "").strip(), text.strip())


def _run(
    steps: list[Step],
    factors: dict[str, float],
    zero: float = _KELVIN,
) -> dict[str, Quantity]:
    names: dict[str, Quantity] = {_ZERO: Quantity(zero)}
    for number, step in enumerate(steps, 1):
        try:
            found = _evaluate(step.tree, names)
            if not math.isfinite(found.value):
                raise EngineeringError("the result is not a finite number")
        except EngineeringError as exc:
            raise EngineeringError(f"step {number} ({step.text[:80]}): {exc}") from None
        except (ZeroDivisionError, OverflowError, ValueError) as exc:
            raise EngineeringError(f"step {number} ({step.text[:80]}): {exc}") from None
        factor = factors.get(step.name, 1.0)
        names[step.name] = Quantity(found.value * factor, found.dims)
    return names


# ---------------------------------------------------------------- showing a result


def _number(value: float) -> str:
    return f"{value:.6g}"


_LEVELS = ("db", "dbp", "log", "log10")


def _levels(steps: list[Step]) -> set[str]:
    """The steps that are a logarithm of a ratio, or are made from one: only these can be called dB."""
    found: set[str] = set()
    for step in steps:
        for node in ast.walk(step.tree):
            called = (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in _LEVELS
            )
            if called or (isinstance(node, ast.Name) and node.id in found):
                found.add(step.name)
    return found


def show(
    quantity: Quantity,
    wanted: str = "",
    level: bool = False,
    difference: bool = False,
) -> str:
    if wanted == "dB":
        if not quantity.plain or not level:
            raise EngineeringError(
                "for a result in dB write db(ratio of amplitudes) or dbp(ratio of powers)"
            )
        return f"{_number(quantity.value)} dB"
    if wanted in ("degC", "°C", "℃"):
        if quantity.dims != _UNITS["K"][1]:
            raise EngineeringError(f"{dims_text(quantity.dims)} is not a temperature")
        return f"{_number(quantity.value - (0 if difference else _KELVIN))} degC"
    if wanted in _COUNTED and quantity.plain:
        return f"{_number(quantity.value)} {wanted}"
    if wanted:
        try:
            text = _NAMES.sub(lambda m: f"UN_({m.group(0)!r})", wanted.replace("^", "**"))
            size = _evaluate(ast.parse(text, mode = "eval").body, {})
        except SyntaxError:
            raise EngineeringError(f"{wanted[:40]!r} is not a unit") from None
        if size.dims != quantity.dims:
            raise EngineeringError(
                f"{dims_text(quantity.dims)} cannot be shown in {wanted}. To see a value in another unit write only "
                "'x = value in unit': it is converted, no factor is needed"
            )
        return f"{_number(quantity.value / size.value)} {wanted}"
    if quantity.plain:
        return _number(quantity.value)
    name = dims_text(quantity.dims)
    if name not in _SHOWN or name == "K" or quantity.value == 0:
        return f"{_number(quantity.value)} {name}"
    power = min(12, max(-15, 3 * math.floor(math.log10(abs(quantity.value)) / 3 + 1e-12)))
    prefix = {v: k for k, v in _PREFIXES.items() if k in "fpnumkMGT"}
    scale = 10.0**power
    letter = "" if power == 0 else next(p for v, p in prefix.items() if math.isclose(v, scale))
    return f"{_number(quantity.value / scale)} {letter}{name}"


def _temperatures(steps: list[Step], names: dict[str, Quantity]) -> tuple[set[str], list[str]]:
    """The results that are a difference of temperature, and the first ones where a temperature multiplies."""
    if "degC" not in " ".join(
        step.text.replace("°C", "degC").replace("℃", "degC") for step in steps
    ):
        return set(), []
    try:
        moved = _run(steps, {}, _KELVIN + 1)
    except EngineeringError:
        return set(), []
    differences: set[str] = set()
    whole: list[str] = []
    for step in steps:
        here = names[step.name]
        shift = moved[step.name].value - here.value
        still = abs(shift) <= 1e-9 * max(1.0, abs(here.value))
        if here.dims == _UNITS["K"][1]:
            if still:
                differences.add(step.name)
            elif not math.isclose(shift, 1, rel_tol = 1e-6):
                whole.append(step.name)
        elif not still:
            whole.append(step.name)
    return differences, whole[:1]


def _without_two_pi(steps: list[Step], names: dict[str, Quantity]) -> list[str]:
    """The steps like 1/(R*C) or sqrt(k/m): radians in a second, read as hertz in a report with 667 Hz for 106."""
    inside: dict[str, set[str]] = {}
    found: list[str] = []
    for step in steps:
        has: set[str] = set()
        used: set[str] = set()
        for node in ast.walk(step.tree):
            if isinstance(node, ast.Name):
                used.add(node.id)
                has |= {"pi"} if node.id == "pi" else {"root"} if node.id == "sqrt" else set()
                has |= inside.get(node.id, set())
            elif isinstance(node, ast.Constant) and isinstance(node.value, float):
                turns = node.value / math.pi
                if any(math.isclose(turns, n, rel_tol = 1e-3) for n in (1, 2, 4)):
                    has.add("pi")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                used.add(node.value)
                if node.value in inside:
                    has |= inside[node.value]
                    continue
                try:
                    dims = unit(node.value).dims
                except EngineeringError:
                    continue
                has |= {
                    _UNITS["F"][1]: {"reactive"},
                    _UNITS["H"][1]: {"reactive"},
                    _UNITS["Hz"][1]: {"hertz"},
                }.get(dims, set())
        inside[step.name] = has
        if "pi" in has:
            # w = 1/(R*C), then f = w/(2*pi): it knows.
            found = [name for name in found if name not in used]
        elif (
            names[step.name].dims == _UNITS["Hz"][1]
            and has & {"reactive", "root"}
            and "hertz" not in has
            and not used & set(found)
            and "rad" not in step.shown_in
            and not re.match(r"w|om", step.name.lower())
        ):
            found.append(step.name)
    return found


# 126 mV over 3.15 V "* 100 in %" was answered with 400 %.
_TWICE_A_HUNDRED = re.compile(r"(?:=\s*100\s*\*.*|\*\s*100)\s+in\s*%\s*$")


def simulate(
    arguments: dict,
    workdir: str = "",
    cancel_event = None,
) -> dict:
    """The answer to one call. Named as in the other tools."""
    given = arguments.get("steps")
    if isinstance(given, str):
        given = [line for line in re.split(r"[;\n]", given) if line.strip()]
    if not isinstance(given, list) or not given or len(given) > _MAX_STEPS:
        raise EngineeringError(
            f"steps is a list of 1 to {_MAX_STEPS} lines, 'name = expression', given values included: "
            '{"steps": ["R1 = 4.7 kohm", "R2 = R1*(10 - 1) in kohm"]}'
        )
    steps, unread = [], []
    for number, text in enumerate(given, 1):
        try:
            steps.append(_read(str(text), number))
        except EngineeringError as exc:
            unread.append(str(exc))
    if unread:
        # All at once: one at a time, four calls went by for a beam of an exercise.
        raise EngineeringError("; ".join(unread[:6]))
    names = _run(steps, {})
    levels = _levels(steps)
    differences, taken_whole = _temperatures(steps, names)
    results = {}
    for number, step in enumerate(steps, 1):
        try:
            results[step.name] = show(
                names[step.name], step.shown_in, step.name in levels, step.name in differences
            )
        except EngineeringError as exc:
            raise EngineeringError(f"step {number} ({step.text[:80]}): {exc}") from None
    answer: dict = {"ok": True, "results": results}
    twice = [step.name for step in steps if _TWICE_A_HUNDRED.search(step.text)]
    notes = []
    if twice:
        notes.append(
            f"{', '.join(twice)}: 'in %' already multiplies by 100, and the step multiplies by 100 too. "
            "Without '* 100' the result is a hundred times smaller."
        )
    if taken_whole:
        notes.append(
            f"{', '.join(taken_whole)}: a value in degC was taken as a temperature, 20 degC = 293.15 K. If a "
            "difference was meant, write 20 K, or subtract the two temperatures."
        )
    radians = _without_two_pi(steps, names)
    if radians:
        notes.append(
            f"{', '.join(radians)}: 1/(R*C), R/L, 1/sqrt(L*C) and sqrt(k/m) are radians per second, not hertz. "
            "A frequency in Hz is that divided by 2*pi: 1/(2*pi*R*C)."
        )
    if notes:
        answer["note"] = " ".join(notes)
    tolerances = arguments.get("tolerances") or {}
    if tolerances:
        answer["worst_cases"] = _worst(steps, tolerances)
    return answer


def _worst(steps: list[Step], tolerances: Any) -> dict:
    known = {step.name for step in steps}
    if not isinstance(tolerances, dict) or len(tolerances) > _MAX_CORNERS:
        raise EngineeringError(f"tolerances: at most {_MAX_CORNERS} names, each with a percent")
    for name, percent in tolerances.items():
        if name not in known or isinstance(percent, bool) or not isinstance(percent, (int, float)):
            raise EngineeringError(f"tolerances: {name} is not one of the names, with a percent")
        if not 0 <= percent < 100:
            raise EngineeringError(f"tolerances: {name} from 0 to 100 percent")
    names = list(tolerances)
    low: dict[str, Quantity] = {}
    high: dict[str, Quantity] = {}
    for signs in itertools.product((-1, 1), repeat = len(names)):
        factors = {n: 1 + s * tolerances[n] / 100 for n, s in zip(names, signs)}
        for name, found in _run(steps, factors).items():
            if name not in low or found.value < low[name].value:
                low[name] = found
            if name not in high or found.value > high[name].value:
                high[name] = found
    levels = _levels(steps)
    differences, _ = _temperatures(steps, _run(steps, {}))
    shown = lambda found, step: show(  # noqa: E731
        found[step.name], step.shown_in, step.name in levels, step.name in differences
    )
    return {
        step.name: f"{shown(low, step)} to {shown(high, step)}"
        for step in steps
        if low[step.name].value != high[step.name].value
    }
