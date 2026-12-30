# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the quantities an answer names, with sign, unit and prefix.

10 dB is not -10 dB, 10 mW is not 10 MW, and 1500 W is 1,5 kW. Where a text leaves room for two readings the
quantity is marked as doubtful, and nobody downstream may take it for a yes.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Optional

J = {"kg": 1, "m": 2, "s": -2}
PASCAL = {"kg": 1, "m": -1, "s": -2}
OHM = {"kg": 1, "m": 2, "s": -3, "A": -2}
# Those that take a prefix. What has the same dimensions and is not the same thing has a name of its own.
_PREFIXED: dict[str, tuple[dict[str, int], float]] = {
    "m": ({"m": 1}, 1),
    "g": ({"kg": 1}, 1e-3),
    "s": ({"s": 1}, 1),
    "A": ({"A": 1}, 1),
    "K": ({"K": 1}, 1),
    "mol": ({"mol": 1}, 1),
    "cd": ({"cd": 1}, 1),
    "N": ({"kg": 1, "m": 1, "s": -2}, 1),
    "Pa": (PASCAL, 1),
    "bar": (PASCAL, 1e5),
    "J": (J, 1),
    "Wh": (J, 3600),
    "eV": (J, 1.602176634e-19),
    "W": ({"kg": 1, "m": 2, "s": -3}, 1),
    "V": ({"kg": 1, "m": 2, "s": -3, "A": -1}, 1),
    "Ω": (OHM, 1),
    "ohm": (OHM, 1),
    "Ohm": (OHM, 1),
    "S": ({"kg": -1, "m": -2, "s": 3, "A": 2}, 1),
    "F": ({"kg": -1, "m": -2, "s": 4, "A": 2}, 1),
    "H": ({"kg": 1, "m": 2, "s": -2, "A": -2}, 1),
    "C": ({"A": 1, "s": 1}, 1),
    "Ah": ({"A": 1, "s": 1}, 3600),
    "T": ({"kg": 1, "s": -2, "A": -1}, 1),
    "Wb": ({"kg": 1, "m": 2, "s": -2, "A": -1}, 1),
    "l": ({"m": 3}, 1e-3),
    "L": ({"m": 3}, 1e-3),
    "VA": ({"VA": 1}, 1),
    "var": ({"var": 1}, 1),
    "Nm": ({"torque": 1}, 1),
    "Hz": ({"cycle": 1}, 1),
    "B": ({"byte": 1}, 1),
    "bit": ({"bit": 1}, 1),
}
_PREFIX = {
    "p": 1e-12, "n": 1e-9, "μ": 1e-6, "u": 1e-6, "m": 1e-3, "c": 1e-2, "d": 1e-1,
    "h": 1e2, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12,
}  # fmt: skip
_ALONE: dict[str, tuple[dict[str, int], float]] = {
    "%": ({"percent": 1}, 1),
    "‰": ({"percent": 1}, 0.1),
    "°C": ({"celsius": 1}, 1),
    "°F": ({"fahrenheit": 1}, 1),
    "°": ({"degree": 1}, 1),
    "rad": ({"rad": 1}, 1),
    "t": ({"kg": 1}, 1e3),
    "min": ({"s": 1}, 60),
    "h": ({"s": 1}, 3600),
    "day": ({"s": 1}, 86400),
    "week": ({"s": 1}, 7 * 86400),
    "month": ({"month": 1}, 1),
    "year": ({"month": 1}, 12),
    "rpm": ({"turn": 1}, 1),
    "atm": (PASCAL, 101325),
    "dB": ({"dB": 1}, 1),
    "dBm": ({"dBm": 1}, 1),
    "dBi": ({"dBi": 1}, 1),
    "dBV": ({"dBV": 1}, 1),
    "ppm": ({"ppm": 1}, 1),
    "KiB": ({"byte": 1}, 1024),
    "MiB": ({"byte": 1}, 1024**2),
    "GiB": ({"byte": 1}, 1024**3),
    "€": ({"€": 1}, 1),
    "$": ({"$": 1}, 1),
    "£": ({"£": 1}, 1),
}
_PREFIX_WORDS = (
    ("[ck]h?ilo", "k"), ("mega", "M"), ("giga", "G"), ("tera", "T"), ("centi", "c"), ("milli", "m"),
    ("mi[ck]ro", "μ"), ("nano", "n"), ("pi[ck]o", "p"), ("", ""),
)  # fmt: skip
_UNIT_WORDS = (
    (r"watt[\s-]?(?:ora|ore|hours?|stunden?|heures?)", "Wh"),
    ("amp[eèé]res?|amperios?|amps", "A"),
    ("volts?|voltios?", "V"),
    ("watts?|vatios?", "W"),
    ("ohms?|ohmios?", "Ω"),
    ("hertz|hercios?", "Hz"),
    ("farads?|faradios?", "F"),
    ("henr(?:y|ys|ies|ios?)", "H"),
    ("pascals?|pascales", "Pa"),
    ("newtons?", "N"),
    ("joules?|julios?", "J"),
    ("kelvin", "K"),
    ("tesla", "T"),
    ("metr[oi]|met(?:er|re)s?|metern|m[eè]tres?|metros?", "m"),
    ("gramm[oi]|gramm|grammes?|grams?|gramos?", "g"),
    ("litr[oi]|lit(?:er|re)s?|litern|litros?", "l"),
)
_WORDS = [
    (r"giri\s*(?:/\s*min\b\.?|al\s+minuto)|giri|rev/min|U/min", "rpm"),
    (r"gradi\s+(?:centigradi|celsius)|degrees?\s+celsius|celsius", "°C"),
    (r"per\s?cento|percent|por ciento|pour cent|prozent", "%"),
    *(
        (f"(?:{prefix})[\\s-]?(?:{unit})" if prefix else f"(?:{unit})", short + symbol)
        for unit, symbol in _UNIT_WORDS
        for prefix, short in _PREFIX_WORDS
    ),
    ("chil[oi]", "kg"),
    ("decibels?|decibelios?|dezibel", "dB"),
    ("gradi|degrees?|degrés|grados|grad", "°"),
    ("euros?", "€"),
    ("second[oi]|seconds?|secondes?|segundos?|sekunden?", "s"),
    ("minut[oi]s?|minutes?|minuten?", "min"),
    ("or[ae]|hours?|stunden?|heures?|horas?", "h"),
    ("giorn[oi]|days?|tage?n?|jours?|d[ií]as?", "day"),
    ("settiman[ae]|weeks?|wochen?|semaines?|semanas?", "week"),
    ("mes[ei]|months?|monaten?|monate?|mois|meses", "month"),
    ("ann[oi]|years?|jahren?|jahre?|années?|ans?|años?", "year"),
]
_WORDS = [(re.compile(f"(?:{word})(?![^\\W\\d_])", re.IGNORECASE), unit) for word, unit in _WORDS]
_SYMBOL = re.compile(r"(° ?[CF](?![^\W\d_])|[%‰°€$£]|[^\W\d_]+)(?:\^\(?([+-]?\d+)\)?)?")

# A number: thousands set apart by spaces, or any run of digits and marks; then its power of ten.
_NUMBER = re.compile(
    r"(?<![\w.,^])(?:(?P<body>\d{1,3}(?: \d{3})+(?:[.,]\d+)?(?!\d)|\d+(?:[.,]\d+)*)"
    r"(?:\s*[*x]\s*10\s*\^\s*\(?(?P<power>[+-]?\d+)\)?|[eE](?P<e>[+-]?\d+)(?!\w))?)"
)
_MINUS = re.compile(r"(?i)(?<!o )(?<!or )(?<!ou )(?<!oder )\b(?:meno|minus|menos|moins)\s*$")
_LISTED = re.compile(r"\s*(?:[-,/]|e|ed|o|a|and|or|to|und|oder|bis|et|ou|à|y)\s*")


@dataclass(frozen = True)
class Quantity:
    start: int
    end: int
    digits: str
    values: tuple[float, ...]
    sign: str  # "", "-", "±", or "?" where a dash may be a minus or not
    unit: Optional[tuple]  # (dimensions, factor); None without one
    decimals: int
    power: int
    doubtful: bool = False

    def kind(self) -> Optional[tuple]:
        return self.unit[0] if self.unit else None

    def amounts(self) -> tuple[float, ...]:
        factor = self.unit[1] if self.unit else 1
        return tuple(value * factor for value in self.values)


def _symbol(text: str) -> Optional[tuple[dict, float]]:
    text = text.replace(" ", "")
    if text in _ALONE:
        return _ALONE[text]
    if text in _PREFIXED:
        return _PREFIXED[text]
    if text[:1] in _PREFIX and text[1:] in _PREFIXED:
        dimensions, factor = _PREFIXED[text[1:]]
        return dimensions, factor * _PREFIX[text[0]]
    return None


def _any_case(text: str) -> Optional[tuple[dict, float]]:
    """ "10 khz" or "5 KOHM": only where one unit alone is written that way."""
    found = {
        prefix + name
        for name in (*_PREFIXED, *_ALONE)
        for prefix in ("", *(_PREFIX if name in _PREFIXED else ()))
        if (prefix + name).casefold() == text.casefold()
    }
    units = [_symbol(name) for name in found]
    # "mhz" is a million or a thousandth: nobody can tell.
    return units[0] if units and all(unit == units[0] for unit in units) else None


def unit_at(text: str) -> Optional[tuple[tuple, int]]:
    """((dimensions, factor), how much of the text it takes), at the start of ``text``."""
    for word, name in _WORDS:
        if match := word.match(text):
            dimensions, factor = _symbol(name)
            return (tuple(sorted(dimensions.items())), factor), match.end()
    if torque := re.match(r"(k|M|m)?N ?[*.]? ?(m?)m(?![\w^])", text):
        factor = _PREFIX.get(torque[1] or "", 1) * (1e-3 if torque[2] else 1)
        return ((("torque", 1),), factor), torque.end()
    total: dict[str, int] = {}
    factor, at, terms, below, open_ = 1.0, 0, 0, False, False
    while match := _SYMBOL.match(text, at):
        known = _symbol(match[1]) or (_any_case(match[1]) if len(match[1]) > 1 else None)
        if known is None:
            if terms and at and text[at - 1] in "/*(":
                return ((("?" + text[: match.end()].casefold(), 1),), 1.0), match.end()
            break
        power = int(match[2] or 1) * (-1 if below else 1)
        for name, times in known[0].items():
            total[name] = total.get(name, 0) + times * power
        factor *= known[1] ** power
        at, terms = match.end(), terms + 1
        if open_ and text[at : at + 1] == ")":
            at, open_, below = at + 1, False, False
        joined = re.compile(r" ?([/*]) ?(\()?(?=[^\W\d_]|[%°])").match(text, at)
        if joined:
            if joined[1] == "/":
                below = True
            elif not open_:
                below = False
            open_ = open_ or bool(joined[2])
            at = joined.end()
        elif open_ and re.compile(r" (?=[^\W\d_])").match(text, at):
            at += 1  # "J/(kg K)"
        elif match[2] is None or not re.compile(r"[^\W\d_]").match(text, at):
            break  # after a power another unit may follow at once: "W/m^2K"
    if not terms:
        return None
    return (tuple(sorted((k, v) for k, v in total.items() if v)), factor), at


def _readings(body: str, comma: Optional[bool]) -> tuple[tuple[float, ...], int]:
    """What a run of digits and marks may be worth, and how many decimals it has."""
    body = body.replace(" ", "")
    marks = re.findall(r"[.,]", body)
    if not marks:
        return (float(body),), 0
    last = body[max(body.rfind("."), body.rfind(",")) + 1 :]
    whole = float(re.sub(r"[.,]", "", body))
    if len(marks) > 1 and len(set(marks)) == 1:
        # "1.234.567"; and "3.1.2" is a chapter, not a number.
        groups = re.split(r"[.,]", body)[1:]
        return ((whole,), 0) if all(len(group) == 3 for group in groups) else ((), 0)
    decimal = whole / 10 ** len(last)
    if len(marks) > 1 or len(last) != 3 or body.startswith("0"):
        return (decimal,), len(last)
    if comma is not None:
        return ((decimal,), 3) if (marks[0] == ",") is comma else ((whole,), 0)
    return (decimal, whole), 3


def _writes_comma(text: str) -> Optional[bool]:
    """Whether this text writes its decimals with a comma, where its other numbers tell."""
    marks = set(re.findall(r"(?<![\d.,])\d+([.,])(?:\d{1,2}|\d{4,})(?![\d.,]*\d)", text))
    return marks == {","} if len(marks) == 1 else None


# How far back a sign, or what tells its meaning, is looked for.
_NEAR = 200


def _sign(text: str, start: int) -> tuple[str, int]:
    """(the sign before the number that starts here, where it starts)."""
    before = text[max(0, start - _NEAR) : start]
    skipped = start - len(before)
    if match := _MINUS.search(before):
        return "-", skipped + match.start()
    match = re.search(r"(\+ ?/ ?-|±|[+-])( ?)$", before)
    if not match:
        return "", start
    if match[1] == "+":
        return "", skipped + match.start()
    if match[1] != "-":
        return "±", skipped + match.start()
    left = before[: match.start()]
    line = left.rpartition("\n")[2]
    if not line.strip():
        # A list, or a number below zero: only the space tells them apart.
        return ("", start) if match[2] else ("-", skipped + match.start())
    if re.search(r"[=(\[|:≈~<>*/]\s*$", left) or (left[-1].isspace() and not match[2]):
        # "5 V -10 V" may be two numbers or a range.
        return ("?" if re.search(r"\d\s*[^\W\d_]{0,3}\s*$", left) else "-"), skipped + match.start()
    return "?", skipped + match.start()


def quantities(text: str) -> list[Quantity]:
    """Every quantity of a text already tidied up (see ``said.tidy``), in order."""
    comma = _writes_comma(text)
    found = []
    for match in _NUMBER.finditer(text):
        before = text[max(0, match.start() - _NEAR) : match.start()]
        line = before.rpartition("\n")[2]
        if not line.strip() and re.match(r"[.)]\s", text[match.end() :]):
            continue  # the number of a list
        power = int(match["power"] or match["e"] or 0)
        if abs(power) > 300:
            continue
        if match["body"] == "10" and (
            alone := re.match(r"\^\(?([+-]?\d{1,2})\)?", text[match.end() :])
        ):
            values, decimals, power = (10.0 ** int(alone[1]),), 0, 0
            end = match.end() + alone.end()
        else:
            values, decimals = _readings(match["body"], comma)
            values, end = tuple(value * 10.0**power for value in values), match.end()
        if not values:
            continue
        sign, start = _sign(text, match.start())
        gap = 1 if text[end : end + 1] in (" ", "-") and text[end + 1 : end + 2].strip() else 0
        unit = unit_at(text[end + gap : end + gap + 60])
        if unit is None and re.match(r"[vwa](?!\w)", text[end:]):
            unit = unit_at(text[end].upper())  # "5v": with a space it may be a word
        if unit:
            end += gap + unit[1]
        formula = bool(re.search(r"[*/^]\s*\(?\s*$", text[max(0, start - _NEAR) : start])) or bool(
            re.match(r"\)?\s*[*^]|\s*/\s*\d", text[end:])
        )
        ranged = bool(re.match(r" *- *\d", text[end:])) or bool(
            sign == "?"
            and re.search(r"\d\s*[^\W\d_]{0,3}\s*$", text[max(0, start - _NEAR) : start])
        )
        found.append(
            Quantity(
                start = start,
                end = end,
                digits = re.sub(r"[ ]", "", match["body"]).replace(",", "."),
                values = tuple(-value for value in values) if sign == "-" else values,
                sign = sign,
                unit = unit[0] if unit else None,
                decimals = decimals,
                power = power,
                doubtful = formula or ranged or sign == "?",
            )
        )
    for at in range(len(found) - 2, -1, -1):
        one, other = found[at], found[at + 1]
        # "5 e 10 kHz", "da 5 a 10 kHz": the first is of the same unit, most likely.
        if one.unit is None and other.unit and _LISTED.fullmatch(text, one.end, other.start):
            found[at] = replace(one, unit = other.unit, doubtful = True)
    return found


def close(one: float, other: float) -> bool:
    return math.isclose(one, other, rel_tol = 1e-9, abs_tol = 1e-300)


def same(wanted: Quantity, found: Quantity) -> str:
    """ "yes", "no", or "unclear" where the two may be the same."""
    if wanted.unit and found.unit and wanted.kind() != found.kind():
        return "no"
    if (wanted.sign == "±") != (found.sign == "±"):
        alike = any(close(abs(a), abs(b)) for a in wanted.amounts() for b in found.amounts())
        return "unclear" if alike else "no"
    missing = wanted.unit is not None and found.unit is None
    ours, theirs = (
        (wanted.amounts(), found.amounts())
        if wanted.unit and found.unit
        else (wanted.values, found.values)
    )
    equal = [close(a, b) for a in ours for b in theirs]
    if any(equal):
        sure = all(equal) or (wanted.digits == found.digits and wanted.power == found.power)
        return "yes" if sure and not missing and not found.doubtful else "unclear"
    if found.sign == "?" and any(close(abs(a), abs(b)) for a in ours for b in theirs):
        return "unclear"
    return "unclear" if not missing and _rounded(wanted, found) else "no"


def _rounded(wanted: Quantity, found: Quantity) -> bool:
    """ "1,591 kHz" where 1,59 was asked, or the other way round: a person decides whether it will do."""
    for precise, short in ((found, wanted), (wanted, found)):
        if len(short.digits.replace(".", "").strip("0")) < 2 or not short.decimals:
            continue
        factor = short.unit[1] if short.unit else 1
        step = 10.0 ** (short.power - short.decimals) * factor
        if any(abs(a - b) <= step / 2 * 1.0001 for a in short.amounts() for b in precise.amounts()):
            return True
    return False
