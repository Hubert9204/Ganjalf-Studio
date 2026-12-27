# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: whether two transcriptions of a page say the same thing, to the last digit.

A model that reads a page from its picture can write 4.7 kΩ where 47 kΩ is printed. Compared by their words the two
lines are equal, so words are not enough: numbers with their sign, exponent and unit, comparisons and negations
count as well. A line says the same only if all of it is there, in that order, with nothing before or after that
could change it ("5 V" is not said by "-5 V"); two lines disagree when they are about the same thing and give other
values. What is neither is simply not known."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Iterable, Optional

_SAME = str.maketrans(
    {
        "\u00b5": "\u03bc",
        "−": "-",
        "–": "-",
        "‐": "-",
        "‑": "-",
        "\u00a0": " ",
        "|": "\n",
        "`": None,
    }
)
_RAISED = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_LOWERED = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_LATEX = (
    ("\\Omega", "Ω"),
    ("\\mu", "μ"),
    ("\\cdot", "·"),
    ("\\times", "×"),
    ("\\le", "≤"),
    ("\\ge", "≥"),
    ("$", ""),
)
_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+|\S")
_UNIT = re.compile(
    r"[fpnμmkKMGTcdh]?(?:VA|V|A|W|Ω|[Oo]hm|F|Hz|H|s|m|g|J|N|K|T|Pa|eV|S|C|B|b|bit|dBm|dB|mol|rad|lm|lx)|min|rpm|Å"
)
_NOT = frozenset("no not non nor né never mai senza without cannot isn aren doesn don won".split())
_COMPARES = frozenset("<>≤≥≠±≈")
_ENDS = frozenset(".,;:")


def _normal(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_SAME)
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+", lambda m: "^" + m[0].translate(_RAISED), text).translate(
        _LOWERED
    )
    for written, meant in _LATEX:
        text = text.replace(written, meant)
    text = re.sub(r"(\^|_)\{([^{}]*)\}", r"\1\2", text)
    text = re.sub(r"[-=]+>", "→", re.sub(r"<br\s*/?>|</?su[bp]>", " ", text))
    # Bullets and headings; then emphasis, but not the star of a product; then the mark of a subscript.
    text = re.sub(r"^\s*(?:[•▪◦*-]\s+|#+\s+|>\s+)", "", text)
    text = re.sub(r"(?<!\S)[*_]+(?=\S)|(?<=\S)[*_]+(?=\s|$|[.,;:)])", "", text)
    return text.replace("_", "")


class Text:
    """The tokens of a text, and after which of them a line or a clause begins."""

    def __init__(self, text: str) -> None:
        self.tokens: list[str] = []
        # With the number of the line in the text as it was given.
        self.lines: list[tuple[int, list[str]]] = []
        self._starts, self._places = {0}, {}
        parts = (
            (number, part)
            for number, line in enumerate(text.splitlines())
            for part in _normal(line).splitlines()
        )
        for number, line in parts:
            tokens = _TOKEN.findall(line)
            self._starts.add(len(self.tokens))
            if tokens:
                self.lines.append((number, tokens))
            for token in tokens:
                self._places.setdefault(token, []).append(len(self.tokens))
                self.tokens.append(token)
                if token in _ENDS:
                    self._starts.add(len(self.tokens))
        self._starts.add(len(self.tokens))

    def holds(self, tokens: list[str]) -> bool:
        """These words, wherever they are."""
        return not tokens or next(iter(self._at(tokens)), None) is not None

    def says(
        self,
        tokens: list[str],
        before: Optional[str] = None,
        after: Optional[str] = None,
    ) -> bool:
        """These words, and around them the end of a line or clause, or what the other text has there too."""
        for at in self._at(tokens):
            end = at + len(tokens)
            begins = at in self._starts or self.tokens[at - 1] == before
            ends = end in self._starts or self.tokens[end] in _ENDS or self.tokens[end] == after
            if begins and ends:
                return True
        return False

    def _at(self, tokens: list[str]) -> Iterable[int]:
        for at in self._places.get(tokens[0], ()) if tokens else ():
            if self.tokens[at : at + len(tokens)] == tokens:
                yield at


def _facts(tokens: list[str]) -> tuple[set[str], Counter, Counter]:
    """What a line is about, the values it gives, and what turns its meaning round."""
    names, values, turns = set(), Counter(), Counter()
    i = 0

    def raised() -> str:
        nonlocal i
        out = ""
        if i < len(tokens) and tokens[i] == "^":
            j = i + 1 + (tokens[i + 1 : i + 2] in (["-"], ["+"]))
            if j < len(tokens):
                out, i = "^" + "".join(tokens[i + 1 : j + 1]), j + 1
        return out

    while i < len(tokens):
        token = tokens[i]
        i += 1
        if token[0].isdigit():
            sign = "-" if tokens[i - 2 : i - 1] == ["-"] and i > 1 else ""
            value = sign + token.replace(",", ".") + raised()
            if tokens[i : i + 1] == ["°"]:
                value, i = value + "°", i + 1
            if i < len(tokens) and (tokens[i] == "%" or _UNIT.fullmatch(tokens[i])):
                value, i = value + tokens[i], i + 1
                # cm-3, as print has it when the exponent is not raised.
                if tokens[i : i + 1] == ["-"] and tokens[i + 1 : i + 2] in (["1"], ["2"], ["3"]):
                    value, i = f"{value}^-{tokens[i + 1]}", i + 2
                else:
                    value += raised()
            values[value] += 1
        elif token.casefold() in _NOT:
            turns["not"] += 1
        elif token in _COMPARES:
            turns[token] += 1
        elif token[0].isalpha():
            names.add(token.casefold())
    return names, values, turns


def _clauses(text: Text) -> Iterable[tuple[int, list[str]]]:
    for number, line in text.lines:
        yield number, line
        start = 0
        for i, token in enumerate(line):
            if token in ".;" and start < i:
                yield number, line[start:i]
                start = i + 1
        if start:
            yield number, line[start:]


def disagreement(tokens: list[str], reading: Text) -> Optional[int]:
    """The line of the reading that is about the same thing as this one and gives other values; None when there is
    none, and when another line of it agrees."""
    names, values, turns = _facts(tokens)
    numbers = sum(values.values())
    if not names and numbers < 3:
        return None
    found, closest = None, 0.0
    for number, line in _clauses(reading):
        theirs, other, turned = _facts(line)
        if names:
            shared = len(names & theirs)
            if shared < 0.8 * len(names) or shared < 0.5 * len(theirs):
                continue
            close = shared / len(names | theirs)
        else:
            close = sum((values & other).values()) / max(numbers, sum(other.values()))
            if close < 0.6:
                continue
        if turns == turned and (not values - other or not other - values):
            return None
        if close > closest:
            found, closest = number, close
    return found
