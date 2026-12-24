# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: word stems for the lexical search of texts that are not in English.

FTS5 has one stemmer, Porter's, and it is English: in Italian notes "resistenza" did not find "resistenze" nor
"transistore" "transistori". The stem of each word is stored beside the word, in the FTS row only, behind a mark no
text has; a query asks for the word or its stem. Exact words keep matching, and score more, as they match twice."""

from __future__ import annotations

import re
from functools import lru_cache

MARK = "zzit"
_WORD = re.compile(r"[a-zà-öø-ÿ]{4,}", re.IGNORECASE)
# Words of nearly every Italian sentence, hardly any of another language.
_ITALIAN = frozenset(
    "il lo gli di della dello dalla sulla alla allo delle degli dei del nel nella nei nelle sono che per con una "
    "questo questa più perché è come dal sul si non ed anche tra quando dove cui viene può essere ogni".split()
)
_ACCENTS = str.maketrans("àèéìíòóùú", "aeeiioouu")


@lru_cache(maxsize = 100_000)
def italian_stem(word: str) -> str:
    """Without the ending that tells number and gender: resistenz-a/-e, transistor-e/-i, analogic-o/-he."""
    stem = word.lower().translate(_ACCENTS)
    if len(stem) < 4:
        return stem
    for ending, kept in (("che", "c"), ("chi", "c"), ("ghe", "g"), ("ghi", "g")):
        if stem.endswith(ending):
            return stem[:-3] + kept
    if stem.endswith(("cie", "gie", "cia", "gia", "cio", "gio")):
        return stem[:-2]
    if stem[-1] in "aeio":
        stem = stem[:-1]
        # studio / studi, proprio / propri
        if len(stem) > 3 and stem[-1] == "i":
            stem = stem[:-1]
    return stem


def is_italian(text: str) -> bool:
    words = re.findall(r"[^\W\d_]+", text[:4000].lower())
    known = sum(word in _ITALIAN for word in words)
    return known >= 3 and known >= len(words) * 0.12


def stems_of(text: str) -> str:
    """The stems of an Italian text, marked, to add to its FTS row; "" for any other text."""
    if not is_italian(text):
        return ""
    return " ".join(MARK + italian_stem(word) for word in _WORD.findall(text))


def query_stems(tokens) -> list[str]:
    """What the same words are in an Italian row. No other row has them, so the query's language is not asked."""
    return list(
        dict.fromkeys(MARK + italian_stem(token) for token in tokens if _WORD.fullmatch(token))
    )
