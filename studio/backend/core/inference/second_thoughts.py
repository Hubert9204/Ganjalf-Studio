# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a model that corrects itself in what the user reads.

"Dante meets Guido of Brescia? No, he meets Runa? In fact the canto is... Stop: ..." Thirty lines like these in one
summary, seen live: the model does not know, and thinks aloud in the answer. A rule in the instructions did not hold and
more thinking made it worse. So the answer is ended there, that sentence is taken back, and the model goes on having
been told what it was doing: to look the thing up, or to say only what it knows.
"""

from __future__ import annotations

import re

from .thought_loops import open_code

MAX_INTERRUPTIONS = 3
_LINES, _CHARS = 8, 2400

# It asks itself something and denies it: "Giampaolo? No - here he meets", "Runa? In fact".
_NO = r"No|Nein|Non|Não|Nee"
_WEAK = r"[Ii]n realtà|[Mm]eglio(?= dire|:)|[Bb]etter:|[Mm]ejor:|[Bb]esser:|[Aa]ctually|[Ii]n fact|[Ee]n realidad|[Ee]n fait|[Ee]n réalité|[Ee]igentlich|[Tt]atsächlich|[Nn]a verdade"
_STRONG = (
    r"Fermo:|Fermiamoci|Correggo|[Mm]i correggo|[Cc]orreggiamoci|Facciamo (?:chiarezza|ordine)|Devo (?:fermarmi|"
    r"correggermi|essere onesto)|[Ll]asciami riscrivere|[Rr]iscrivo (?:tutto|meglio)|[Ss]to scrivendo in modo confuso|non voglio inventare|[Nn]on posso continuare a inventare|"
    r"Wait,|Hold on|[Ll]et me correct|Correction:|[Ss]cratch that|I (?:should|must|need to) stop|"
    r"Espera[,:]|[Mm]e corrijo|Corrijo[:,]|Attendez|[Jj]e me corrige|[Jj]e corrige|Moment[,:]|Korrektur:|"
    r"[Ii]ch korrigiere|[Mm]e corrigindo|Corrigindo:"
)
# "Is light a wave? No, not only": an answer to its own question, and nothing put in the place of what is denied.
_NOT_A_CHOICE = (
    r"grazie|thanks|merci|gracias|danke|obrigad|non\b|neppure|neanche|nemmeno|solo\b|not\b|nor\b|neither|only\b|"
    r"nicht\b|auch nicht|pas\b|seulement|no\b|tampoco|sólo|não\b|também não|apenas"
)
_ASKED = re.compile(rf"\?\W{{1,4}}(?:(?:{_NO})\b(?!\W+(?:{_NOT_A_CHOICE}))|(?:{_WEAK}))")
# It begins a thing, lets it drop and denies it: "the ghost of Ansaldo... no, of Berta... In fact".
_DROPPED = re.compile(
    rf"(?:\.\.\.|…)\W{{1,3}}(?:(?i:{_NO})(?:[,:]|\W*$|\s*\))|(?:{_WEAK})|[Oo]r rather|[Bb]esser gesagt|[Mm]ejor dicho|[Pp]lutôt)"
)
_SAID = re.compile(rf"\b(?:{_STRONG})")
_TURNED = re.compile(rf"\b(?:{_WEAK})\b")
_QUOTED = re.compile(r"«[^»\n]*(?:»|$)|“[^”\n]*(?:”|$)|\"[^\"\n]*(?:\"|$)")
# Somebody speaks: a line of a play, a dialogue.
_SPOKEN = re.compile(r"^\W*(?:[A-ZÀ-Þ][A-ZÀ-Þ' ]{2,}\W|[—–-]\s)")
# What comes before a question the text puts to itself: a title, a sentence, a clause.
_LEADS = re.compile(
    r"[—–:.,;?!]\W*\w|\b(?:incontra|compare|è|is|meets|est|es|ist|encontra|encuentra)\b"
)
_SENTENCE = re.compile(r"[.!?:;]\W*\s+")


# A story, a poem, a line of a play: there a voice may hesitate and take back its words because it was asked to.
_KINDS = (
    r"raccont(?:o|i|ino)|stori[ae]|storiella|poesi[ae]|filastrocc\w+|fiab[ae]|favol[ae]|monolog\w+|dialog\w+|romanzo|novella|"
    r"scen[ae]|scenett\w+|sketch|copione|sceneggiatur\w+|canzon[ei]|sonetto|haiku|barzellett\w+|incipit|"
    r"story|stories|tale|poem|novel|scene|script|screenplay|song|sonnet|limerick|fable|monologue|dialogue|play|joke|"
    r"geschichte|erzählung|märchen|gedicht|roman|szene|drehbuch|lied|monolog|dialog|witz|"
    r"histoire|conte|récit|poème|scène|scénario|chanson|nouvelle|blague|"
    r"cuento|historia|poema|novela|escena|guion|guión|canción|monólogo|diálogo|chiste|"
    r"conto|história|romance|cena|roteiro|canção|piada"
)
_ONE = (
    r"un|uno|una|un['’]|a|an|another|some|ein|eine|einen|une|um|uma|altr[ao]|qualche|due|tre|two|three|zwei|drei|deux|trois|dos|tres|"
    r"duas|três|\d+"
)
_INVENTED = re.compile(
    rf"(?<!\w)(?:{_ONE})(?:\s+|(?<=['’]))(?:[\w'’,-]+\s+){{0,3}}?(?:{_KINDS})(?!\w)", re.IGNORECASE
)
# "Write me the monologue of an old sailor": the article says nothing, the verb does. "Write the history of Rome" and
# "the monologue of Hamlet" are there already, and are to be told right.
_MADE = re.compile(
    r"(?<!\w)(?:scriv\w+|invent\w*|improvvis\w+|compon\w+|crea(?:mi)?|write|compose|make up|improvise|schreib\w*|erfind\w*|dichte|"
    r"écri\w+|compos\w+|escrib\w+|escrev\w+|cri[ae])\s+(?:me\s+|mir\s+|moi\s+)?(?:il|lo|la|l['’]|the|der|die|das|den|le|el|o|a)\s*"
    r"(?:[\w'’,-]+\s+){0,2}?(?:poesia|filastrocc\w+|fiaba|favola|monolog\w+|dialog\w+|copione|sceneggiatura|canzone|sonetto|"
    r"barzelletta|incipit|sketch|poem|monologue|dialogue|screenplay|song|sonnet|limerick|joke|gedicht|märchen|drehbuch|"
    r"lied|witz|poème|scénario|chanson|poema|guion|guión|canción|monólogo|diálogo|roteiro|canção)(?!\w)"
    r"(?!\s+(?:di|del|della|dell['’]|d['’]|da|of|by|from|von|aus|de|du)\s*(?-i:[A-ZÀ-Þ«\"“]))",
    re.IGNORECASE,
)
# Somebody who hesitates, asked for in so many words.
_WAVERS = re.compile(
    r"(?<!\w)(?:si (?:corregge|confonde|contraddice|impappina)|ci ripensa|cambia idea|esita\w*|balbett\w+|tentenn\w+|"
    r"corrects? (?:him|her|it|them)sel\w+|contradicts? (?:him|her|it|them)sel\w+|hesitat\w+|stutters?|stammers?|changes? (?:his|her|their) mind|"
    r"(?:korrigiert|widerspricht|verbessert) sich|zögert|stottert|se (?:corrige|contredit|contradice|confunde|reprend)|hésite\w*|"
    r"bégaie|duda|vacila|titubea|tartamudea|gagueja|hesita)(?!\w)",
    re.IGNORECASE,
)
# A story of somebody else's, to be told right.
_OF_OTHERS = re.compile(
    r"riassu|sintetizz|spieg|analizz|summar|explain|analy[sz]|zusammenfass|fasse|erklär|résum|expliqu|analyse|resum|explic|analiz|analis",
    re.IGNORECASE,
)
_WRITTEN = re.compile(
    rf"(?<!\w)(?:{_KINDS}|scriv\w+|raccont\w+|write|tell|schreib\w*|erzähl\w*|écri\w+|raconte\w*|escrib\w+|cuent\w+|escrev\w+)(?!\w)",
    re.IGNORECASE,
)
_FEW_WORDS, _ASKED_BEFORE = 12, 4


def invented(messages) -> bool:
    """Whether the user asked for something made up. A few words, "longer, please", are about what was asked before."""
    asked = [_text_of(one) for one in messages if one.get("role") == "user"]
    for text in reversed(asked[-_ASKED_BEFORE:]):
        if (
            _INVENTED.search(text)
            or _MADE.search(text)
            or (_WAVERS.search(text) and _WRITTEN.search(text))
        ):
            return not _OF_OTHERS.search(text)
        if len(text.split()) > _FEW_WORDS:
            return False
    return False


def _text_of(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return " ".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else ""


def _marks(line: str) -> tuple[list[int], list[int], bool]:
    """(where it denies its own words, where it says that it corrects itself, whether that is enough) in one line."""
    if _SPOKEN.match(line):
        return [], [], False
    plain = _QUOTED.sub(lambda m: " " * len(m.group(0)), line)
    # "Do I need a licence? No, ..." is a question of the reader's: nothing stands before it in its line.
    asked = [m.start() for m in _ASKED.finditer(plain) if _LEADS.search(plain[: m.start()])]
    dropped = [m.start() for m in _DROPPED.finditer(plain)]
    said = [m.start() for m in _SAID.finditer(plain)]
    denied = sorted([*asked, *dropped])
    enough = (
        len(denied) >= 3
        or len(dropped) >= 2
        or len(said) >= 2
        or (len(denied) + len(said) >= 2 and bool(said or _TURNED.search(plain)))
    )
    return denied, said, enough


def find(answer: str) -> tuple[int, bool]:
    """(where the sentence it takes back begins, whether it is certain), or (-1, False)."""
    if open_code(answer)[0] >= 0:
        return -1, False
    lines = answer[-_CHARS:].split("\n")
    line = lines[-1]
    denied, said, enough = _marks(line)
    if not denied and not said:
        return -1, False
    # One in each paragraph, paragraph after paragraph, is the same as many in one.
    others = [one for one in lines[:-1] if one.strip()][-_LINES:]
    certain = enough or sum(any(_marks(one)[:2]) for one in others) >= 2
    first = min(denied + said)
    ends = [m.end() for m in _SENTENCE.finditer(line[:first])]
    return len(answer) - len(line) + (ends[-1] if ends else 0), certain


def note(can_search: bool, language: str = "") -> str:
    look = (
        "Look up now, with web_search, what you were not sure of; one or two searches for all of it. "
        if can_search
        else ""
    )
    return (
        "A check by Ganjalf, not a message of the user, who has said nothing. You were guessing in the answer and "
        "taking it back at once, again and again: you do not know these things by heart. The answer was stopped before "
        f"that sentence. {look}Then go on from where the text above ends, without excuses and without writing again what "
        "is there. Write only what you are sure of or have found, in short sentences; of what you do not know, say in "
        "a few words that you do not know it, and go to the next. No question to yourself, no name given and denied, "
        "no correction in the text. "
    ) + language
