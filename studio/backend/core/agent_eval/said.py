# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: whether an answer says something, by rules: yes, no, or not to be told this way.

Finding the words is not enough: "-10 dB" holds "10 dB", and "it is not 10 kHz but 5 kHz" holds "10 kHz".
The rules read signs, units, denials and contradictions. Where they cannot tell, they say so, and a
person decides: an answer is never counted as right, or as wrong, on a guess.
"""

from __future__ import annotations

import itertools
import re
import unicodedata

from . import quantities
from .quantities import Quantity

YES, NO, UNCLEAR = "yes", "no", "unclear"

_RAISED = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_SAME = str.maketrans(
    {
        "−": "-",
        "–": "-",
        "‑": "-",
        "·": "*",
        "⋅": "*",
        "×": "*",
        "µ": "μ",
        "’": "'",
        "≃": "≈",
        "≅": "≈",
        "∼": "≈",
        "~": "≈",
        "\u00a0": " ",
        "\u202f": " ",
        "\u2009": " ",
    }
)


def tidy(text: str) -> str:
    """The text without its Markdown and LaTeX, with one way to write each sign. Case stays: mW, MW."""
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda m: "^" + m[0].translate(_RAISED), text)
    text = re.sub(r"\\(?:cdot|times)\b", "*", text)
    text = re.sub(r"\\(?:approx|simeq|sim)\b", "≈", text)
    text = re.sub(r"\\pm\b", "±", text)
    text = re.sub(r"\\(?:neq?|not\s*=)(?![a-z])", "≠", text)
    text = re.sub(r"\\Omega\b", "Ω", text)
    text = re.sub(r"\\mu\b ?", "μ", text)
    text = re.sub(r"\\%", "%", text)
    text = re.sub(r"\^\{?\\circ\}?|\\degree\b", "°", text)
    text = re.sub(r"\\(?:text|mathrm|mathbf|left|right|boxed)\b|\\[,;:! ]|[{}$`]|\*\*|__", "", text)
    return unicodedata.normalize("NFKC", text.translate(_SAME))


def _plain(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", ".", tidy(text).casefold())


def tokens(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)*|[^\W\d_]+|[^\w\s]", _plain(text))


def _pattern(wanted: list[str]) -> str:
    first, last = wanted[0], wanted[-1]
    start = r"(?<![\d.])" if first[0].isdigit() else r"(?<![^\W\d_])" if first[0].isalpha() else ""
    end = r"(?!\d|\.\d)" if last[-1].isdigit() else r"(?![^\W_])" if last[-1].isalpha() else ""
    return start + r"\s*".join(map(re.escape, wanted)) + end


# --- how it is said ----------------------------------------------------------------------------------

_BE = (
    r"è|e'|sono|era|vale|valgono|risulta|risultano|ottengo|otteniamo|ottiene|fa|viene|sia|diventa|"
    r"is|are|was|equals|equal|gives|get|becomes|be|"
    r"ist|sind|beträgt|betragen|ergibt|est|sont|vaut|valent|donne|es|son|vale|da"
)
_ASSERTS = re.compile(rf"(?<!\w)(?:{_BE})(?!\w)|[=≈]")
_DENIES = re.compile(
    r"(?<!\w)(?:non|no|né|nemmeno|neanche|neppure|mai|not|never|neither|nor|cannot|"
    r"nicht|kein\w*|weder|noch nicht|pas|jamais|ni|nunca|tampoco|не|нет)(?!\w)|n't(?!\w)|≠|!="
)
# What may stand between a denial and what it denies.
_LINK = re.compile(
    rf"(?:\s|(?<!\w)(?:{_BE}|affatto|certo|mica|assolutamente|proprio|pari|uguale|to|a|ad|di|al|"
    r"il|lo|la|i|le|gli|un|una|the|an|der|die|das|den|ein|eine|les|un|une|el|los|of|von|"
    r"circa|about|approximately|around|etwa|environ|unos|essere|sein|être|ser|been|=|exactly|esattamente)"
    r"(?!\w)|[≈\"'«“(])*"
)
_BUT = re.compile(
    r"(?<!\w)(?:ma|bensì|però|invece|but|rather|sondern|aber|mais|sino|pero|(?:è|is) quindi)(?!\w)"
)
_EVEN_SO = re.compile(
    r"(?:altro che|nothing but|(?:non|not|nicht|pas|no) (?:solo|soltanto|only|nur|seulement|sólo))"
)
_NOT_THIS = re.compile(
    r"(?:invece (?:di|che)|anziché|piuttosto che|al posto di|divers[oaie] da|instead of|rather than|"
    r"different from|other than|statt|anstatt|anders als|au lieu de|plutôt que|différente? de|"
    r"en (?:lugar|vez) de|distint[oa] de)\s*(?:il |la |i |the |un |una |di )?$"
)
_WRONG = re.compile(
    r"(?<!\w)(?:sbagliat[oaie]|errat[oaie]|scorrett[oaie]|fals[oaie]|impossibil[ei]|errore|"
    r"wrong|incorrect|false|mistake|impossible|falsch|unmöglich|faux|fausse|erroné\w*|"
    r"incorrect[oa]s?|equivocad[oa]s?|erróne[oa]s?)(?!\w)"
)
_BOUND = re.compile(
    r"(?:[<>≤≥]=?|(?<!\w)(?:oltre|almeno|più di|meno di|(?:maggior|minor)[ei] (?:di|a)|"
    r"(?:superior|inferior)[ei] (?:a|ai|di)|(?:al )?massimo|al minimo|fino a|sotto i|sopra i|sotto|sopra|"
    r"at least|at most|(?:more|less|greater|higher|lower) than|above|below|over|under|up to|"
    r"mindestens|höchstens|mehr als|weniger als|über|unter|bis zu|"
    r"plus de|moins de|au moins|au plus|jusqu'à|más de|menos de|al menos|como máximo|hasta))"
    r"\s*(?:i |il |the |los |les )?$"
)
_BETWEEN = re.compile(
    r"(?<!\w)(?:tra|fra|between|zwischen|entre)\s+(?:i |the |les |los )?$|"
    r"(?<!\w)(?:tra|fra|between|zwischen|entre|da|dai|from|von|de|desde)\s+(?:i |the |les |los )?"
    r"[+-]?[\d.,]+(?:\s*\S{1,6})?\s+(?:e|ed|and|und|et|y|a|ai|to|bis|à|hasta)\s*(?:i )?$"
)
_FROM = re.compile(r"(?<!\w)(?:da|dai|from|von|de|desde)\s+(?:i )?$")
_TO = re.compile(r"\s*(?:a|ai|to|bis|à|hasta)\s+(?:i )?[+-]?\d")
_PERHAPS = re.compile(
    r"(?<!\w)(?:forse|magari|potrebbe(?:ro)?|sarebbe(?:ro)?|fosse(?:ro)?|might|may|could|would|were|perhaps|"
    r"maybe|vielleicht|könnten?|wären?|peut-être|pourrai(?:t|ent)|serai(?:t|ent)|quizás?|tal vez|podría[n]?|"
    r"sería[n]?|di solito|in genere|tipicamente|normalmente|usually|normally|typically|üblicherweise|"
    r"normalement|d'habitude|habitualmente)(?!\w)"
)
_TAKES_BACK = re.compile(
    r"(?<!\w)(?:anzi|mi correggo|correggo|correzione|rettifico|errata corrige|in realtà|ripensandoci|"
    r"actually|correction|on second thought|scratch that|wait|eigentlich|korrektur|"
    r"en fait|rectification|en realidad|corrijo|"
    r"(?:risposta|risultato|valore) (?:finale|definitiv[oa]|corrett[oa]|giust[oa])|"
    r"(?:final|correct|right) (?:answer|result|value)|(?:endgültige|richtige)\w* \w+|"
    r"(?:réponse|résultat|valeur) (?:finale?|correcte?)|(?:respuesta|resultado|valor) (?:final|correct[oa]))(?!\w)"
)
_THAT_IS = re.compile(
    r"\s*[,(]?\s*(?:cioè|ovvero|ossia|vale a dire|that is|i\.e\.|das heißt|d\.h\.|c'est-à-dire|es decir|[=≈])\s*"
)
_SENTENCE = re.compile(r"[;!?\n|]|\.(?=\s|$)")
_PAUSE = re.compile(r",(?=\s)|(?<!\w)(?:e|ed|and|und|et|y|quindi|perciò|so|thus|also|donc)(?!\w)|:")
# Around a subject, and no part of what it is about.
_FILLER = re.compile(
    r"(?<!\w)(?:il|lo|la|i|gli|le|l'|un|una|uno|the|a|an|der|die|das|les|el|los|las|quindi|dunque|perciò|"
    r"allora|poi|infine|ecco|so|thus|hence|then|therefore|finally|also|donc|entonces|e|ed|and|und|et|y|ma|but|"
    r"di|of|pari|uguale|circa|about|che|that|anzi|no|correggo|mi|in realtà|actually|wait)(?!\w)|[^\w\s]"
)


# A longer one is looked at only this far.
_SENTENCE_AT_MOST = 600
# An answer that names a value more often than this is not read further: a person has to.
_MOST = 200


def _around(text: str, start: int, end: int) -> tuple[str, str, str]:
    """(the sentence before, the clause after, what ends the sentence), in small letters."""
    at = max(0, start - _SENTENCE_AT_MOST)
    for match in _SENTENCE.finditer(text, at, start):
        at = match.end()
    last = min(len(text), end + _SENTENCE_AT_MOST)
    stop = _SENTENCE.search(text, end, last)
    rest = text[end : stop.start() if stop else last]
    pause = re.search(r",(?=\s)", rest)
    after = rest[: pause.start()] if pause else rest
    return text[at:start].casefold(), after.casefold(), stop[0] if stop else ""


def _stance(text: str, start: int, end: int, *, words: bool) -> str:
    """How the text stands to what is written there: YES said, NO denied, UNCLEAR."""
    before, after, closes = _around(text, start, end)
    ranged = _BETWEEN.search(before) or (_FROM.search(before) and _TO.match(after))
    if closes == "?" or _BOUND.search(before) or (not words and ranged):
        return UNCLEAR
    if _NOT_THIS.search(before):
        return NO
    denials = list(_DENIES.finditer(before))
    if denials:
        between = before[denials[-1].end() :]
        if _EVEN_SO.search(before[denials[-1].start() :]):
            return UNCLEAR
        if _LINK.fullmatch(between):
            # "non è vero che non è 10 kHz"
            earlier = [d for d in denials[:-1] if not re.search(r",", before[d.end() :])]
            return UNCLEAR if earlier and denials[-1][0] not in ("né", "ni", "nor", "noch") else NO
        pauses = list(_PAUSE.finditer(between))
        goes_on = _BUT.search(between) or (pauses and _ASSERTS.search(between[pauses[-1].end() :]))
        if not goes_on and (not words or len(between.split()) <= 3):
            return UNCLEAR
    clause = before[max((p.end() for p in re.finditer(r",(?=\s)", before)), default = 0) :]
    if _PERHAPS.search(clause) or _WRONG.search(clause):
        return UNCLEAR
    if _WRONG.search(after):
        return UNCLEAR if words or _DENIES.search(after) else NO
    if _DENIES.match(after.lstrip(" )\"'»”")):
        return UNCLEAR if words else NO
    return YES


def _subject(text: str, start: int) -> str | None:
    """What a value is given to: "la frequenza è 10 kHz". "" where it goes on about the same thing."""
    before, _, _ = _around(text, start, start)
    clause = before[max((p.end() for p in re.finditer(r",(?=\s)", before)), default = 0) :]
    given = re.search(
        rf"(?:(?<!\w)(?:{_BE})|[=≈:])[\s≈]*(?:(?:pari|uguale|equal) (?:a|to)|circa|about|di)?\s*$",
        clause,
    )
    if not given:
        return None
    return " ".join(_FILLER.sub(" ", clause[: given.start()]).split())


def _contradicted(text: str, found: list[Quantity], one: Quantity) -> bool:
    """Whether the same text gives the same thing another value, or takes this one back."""
    subject = _subject(text, one.start)
    for other in found:
        if other is one or other.kind() != one.kind() or quantities.same(one, other) != "no":
            continue
        if _stance(text, other.start, other.end, words = False) == NO:
            continue
        before, _, _ = _around(text, other.start, other.end)
        later = text[one.end : other.start].casefold() if other.start > one.start else ""
        taken_back = list(_TAKES_BACK.finditer(later))
        if _THAT_IS.fullmatch(later):
            return True  # "500 mA, that is 5 A": one of the two is wrong
        if taken_back and not re.search(r"\d", later[taken_back[-1].end() :]):
            return True
        final = _TAKES_BACK.search(before)
        if final and final[0].split()[0] not in ("in", "en") and other.start < one.start:
            if re.search(r"final|definitiv|endgültig", final[0]):
                return True
        theirs = _subject(text, other.start)
        if subject and theirs is not None and (theirs == subject or (not theirs and later)):
            between = text[one.end : other.start] if later else text[other.end : one.start]
            if theirs == subject or len(_SENTENCE.findall(between)) <= 1:
                return True
    return False


_OPPOSITE = re.compile(
    r"negativ|attenua|perdit|calo|riduzion|ritard|sotto|loss|drop|below|decrease|lag|dämpfung|verlust|"
    r"atténu|perte|pérdida"
)


def _says_quantity(text: str, wanted: Quantity, wanted_unit: str) -> str:
    found = quantities.quantities(text)
    if sum(one.kind() == wanted.kind() for one in found) > _MOST:
        return UNCLEAR
    said: list[str] = []
    for one in found:
        alike = quantities.same(wanted, one)
        if alike == "unclear" and wanted.unit and not one.unit:
            # The unit may be in the head of a table, or said before: "(kHz)".
            loose = rf"(?<!\d)(?<!\d )(?<![^\W\d_]){re.escape(wanted_unit)}(?![^\W\d_])"
            alike = "unclear" if wanted_unit and re.search(loose, text) else "no"
        if alike == "no":
            opposite = (
                one.kind() == wanted.kind()
                and any(quantities.close(-a, b) for a in wanted.amounts() for b in one.amounts())
                and _OPPOSITE.search(" ".join(_around(text, one.start, one.end)[:2]))
            )
            if opposite:
                said.append(UNCLEAR)
            continue
        stance = _stance(text, one.start, one.end, words = False)
        if stance == YES and _contradicted(text, found, one):
            stance = UNCLEAR
        said.append(UNCLEAR if stance == YES and alike == "unclear" else stance)
    return _together(said)


def _together(said: list[str]) -> str:
    if YES in said:
        return UNCLEAR if NO in said else YES
    return UNCLEAR if UNCLEAR in said else NO


def _says_words(text: str, wanted: str) -> str:
    plain, looked_for = _plain(text), tokens(wanted)
    denial = bool(_DENIES.search(_plain(wanted)))
    said = []
    for match in itertools.islice(re.finditer(_pattern(looked_for), plain), _MOST):
        if looked_for[0][0].isdigit() and quantities._sign(plain, match.start())[0] in (
            "-",
            "?",
            "±",
        ):
            said.append(NO if quantities._sign(plain, match.start())[0] == "-" else UNCLEAR)
        else:
            said.append(YES if denial else _stance(plain, match.start(), match.end(), words = True))
    return _together(said)


def verdict(answer: str, wanted: str) -> str:
    """YES, NO or UNCLEAR. A line may hold more ways to say the same thing, divided by ``|``."""
    text = tidy(answer)
    found = []
    for part in wanted.split("|"):
        if not tokens(part):
            continue
        asked = tidy(part).strip().lstrip("≈ ").rstrip(" .;")
        given = quantities.quantities(asked)
        if len(given) == 1 and given[0].start == 0 and given[0].end == len(asked):
            unit = re.sub(r"^.*?\d(?:[\d., ]*\d)?(?:\s*\*\s*10\^[+-]?\d+)?", "", asked).strip()
            found.append(_says_quantity(text, given[0], unit))
        else:
            found.append(_says_words(answer, part))
    if YES in found:
        return YES
    return UNCLEAR if UNCLEAR in found else NO
