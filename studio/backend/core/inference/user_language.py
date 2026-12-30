# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: notices when a model starts writing to the user in another language.

The rule "reply in the user's language" is at the top of the instructions. After an hour of tools, whose
guides and results are in English, a local model forgets it. Repeating the rule to everyone costs every
turn; this looks at what the model just wrote and reminds it only when it slipped.
"""

from __future__ import annotations

import logging
import re
from typing import Optional, Sequence

logger = logging.getLogger(__name__)

# Words of every sentence that the other languages here do not have, or hardly.
_WORDS = {
    "Italian": "il lo gli di della dalla sulla alla delle degli nella sono che per con una questo questa anche più perché ho hai "
    "è ora poi non come dei dal alla sul adesso ogni quindi già cosa del nel le fare fai fatto davvero tutto tutti "
    "qualcosa qualcuno qualcun altro altra quello quella quando dove chi ancora senza ma ci ti avevo vorrei puoi "
    "così molto dopo prima sempre",
    "English": "the and is are to of that this with for now it have has will be from what which you was were "
    "not let need should then next there can i'll i'm all",
    "Spanish": "el los las una para con que esta este pero también más porque ahora son del como está hay muy "
    "tiene ya voy al y lo sin",
    "French": "le les des une est pour avec que dans ce cette mais aussi plus parce maintenant sont du comme "
    "je vous nous pas et au sur il",
    "German": "der die das und ist nicht mit für ein eine den dem auf zu ich sie wir jetzt auch aber sind von "
    "wird werden als noch",
    "Portuguese": "o os as uma para com que esta este mas também mais porque agora são do da como está há muito "
    "tem já vou ao não em",
}  # fmt: skip
_SETS = {name: frozenset(words.split()) for name, words in _WORDS.items()}
_CODE = re.compile(r"```.*?(?:```|\Z)|`[^`]*`|https?://\S+|\S*[/\\_]\S*", re.S)
_TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
_FEWEST = 4
_SUMMARY = "[Conversation summary]"  # cloud_compaction.SUMMARY_BLOCK_HEADER
# What a model thinks is not said to anybody; most think in English.
_THOUGHTS = re.compile(r"<think>.*?(?:</think>|\Z)|^.*?</think>", re.S)


# Said in the language itself: after an English note about Italian, a model went on in English twice.
_FROM_NOW_ON = {
    "Italian": "Da qui in poi scrivi all'utente in italiano, anche fra uno strumento e l'altro.",
    "English": "From here on write to the user in English, also between one tool and the next.",
    "Spanish": "De aquí en adelante escribe al usuario en español, también entre una herramienta y otra.",
    "French": "À partir d'ici, écris à l'utilisateur en français, même entre deux outils.",
    "German": "Schreib dem Nutzer ab hier auf Deutsch, auch zwischen zwei Werkzeugen.",
    "Portuguese": "Daqui em diante escreve ao utilizador em português, também entre uma ferramenta e outra.",
}


def language_of(text: str) -> Optional[str]:
    """The language of a text, or None when it is too short or could be more than one."""
    words = [w.lower() for w in _TOKEN.findall(_CODE.sub(" ", text or "")[:6000])]
    if len(words) < 6:
        return None
    # "l'elenco", "un'altra": the first half is the word that tells.
    words = [
        part for w in words for part in ([w] if w in _SETS["English"] else re.split("['’]", w))
    ]
    counts = sorted(((sum(w in s for w in words), name) for name, s in _SETS.items()), reverse = True)
    (best, name), (second, _) = counts[0], counts[1]
    return name if best >= _FEWEST and best >= second * 1.6 else None


def _said_by_the_user(messages: Sequence[dict]) -> str:
    """The last message long enough to tell its language: "ok, vai" says nothing. The summary of a long
    chat stands in it as the user's, and its header is in English."""
    for message in reversed(messages):
        content = message.get("content")
        if message.get("role") != "user":
            continue
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not isinstance(content, str) or content.startswith(_SUMMARY):
            continue
        if language_of(content):
            return content
    return ""


def _start(text: str) -> str:
    words = " ".join(_CODE.sub(" ", text).split()).replace('"', "'")
    return words if len(words) <= 60 else words[:60].rsplit(" ", 1)[0] + "…"


def slipped_note(written: str, messages: Sequence[dict]) -> Optional[str]:
    """What to tell a model that has just written to the user in another language, or None."""
    written = _THOUGHTS.sub(" ", written or "")
    now = language_of(written)
    if now is None:
        return None
    said = _said_by_the_user(messages)
    wanted = language_of(said)
    if wanted is None or wanted == now:
        return None
    wrote, asked = _start(written), _start(said)
    logger.info("language: wrote %r in %s to who wrote %r in %s", wrote, now, asked, wanted)
    return (
        f'Note: you just wrote to the user in {now} ("{wrote}"). They write in {wanted} ("{asked}"): '
        f"from here on write to them in {wanted}; files and code keep the language they need. "
        f"{_FROM_NOW_ON[wanted]}"
    )


# What a model that thinks in English tells itself before it speaks. Reminded at every tool result, one sentence of
# two was still in English (29 December): the last words before the answer weigh more than those of a tool.
_TO_ITSELF = {
    "Italian": "Adesso scrivo all'utente in italiano.",
    "English": "Now I write to the user in English.",
    "Spanish": "Ahora escribo al usuario en español.",
    "French": "Maintenant j'écris à l'utilisateur en français.",
    "German": "Jetzt schreibe ich dem Nutzer auf Deutsch.",
    "Portuguese": "Agora escrevo ao utilizador em português.",
}
# Whoever names a language, or asks for a translation, may well want an answer in another one.
_ANOTHER = re.compile(
    r"(?<!\w)(?:tradu\w*|translat\w*|übersetz\w*|(?:ingles|spagnol|frances|tedesc|portoghes|italian)\w*|english|"
    r"spanish|french|german|portuguese|inglés|inglesa|español\w*|francés|alemán\w*|anglais\w*|espagnol\w*|français\w*|"
    r"allemand\w*|englisch\w*|spanisch\w*|französisch\w*|deutsch\w*|italienisch\w*|inglês|espanhol\w*|alemão|língua\w*|"
    r"lingu[ae]|language|idioma|langue|sprache)(?!\w)",
    re.I,
)
# So much of an answer is kept from the page, at most, while its language cannot be told.
MOST_HELD = 160
MOST_REDONE = 12


def language_to_keep(messages: Sequence[dict]) -> Optional[str]:
    """The language an answer has to begin in, or None where nothing should be done about it: the user's cannot be
    told, they spoke of another one, or the chat already goes on in another."""
    wanted = language_of(_said_by_the_user(messages))
    if wanted is None:
        return None
    for message in messages:
        if message.get("role") == "user" and _ANOTHER.search(_text(message)):
            return None
    answers = [_THOUGHTS.sub(" ", _text(m)) for m in messages if m.get("role") == "assistant"]
    spoken = next((name for name in map(language_of, reversed(answers)) if name), wanted)
    return wanted if spoken == wanted else None


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return content if isinstance(content, str) else ""


def begins_in(written: str, wanted: str) -> Optional[bool]:
    """Whether an answer that has just begun is in ``wanted``; None while it is too early to tell."""
    now = language_of(written)
    if now is not None:
        return now == wanted
    return True if len(written) >= MOST_HELD else None


def said_to_itself(wanted: str) -> str:
    return _TO_ITSELF[wanted]


def keep_to_language(messages: Sequence[dict]) -> str:
    """One line in the user's language that says to write in it, or "" when it cannot be told."""
    return _FROM_NOW_ON.get(language_of(_said_by_the_user(messages)) or "", "")


def no_notes_note(messages: Sequence[dict]) -> str:
    """For a model that goes on with thinking off: from there every word of it is on the page."""
    return (
        "Thinking is off from here: the user reads every word you write. No notes to yourself and no plan: one short "
        f"sentence to them, or none, and then the tool call or the answer. {keep_to_language(messages)}"
    ).rstrip()


def tell_no_notes(conversation: list, messages: Sequence[dict]) -> None:
    """Said again after its notes were taken off the page."""
    note = f"What you had begun to write was taken away. {no_notes_note(messages)}"
    last = conversation[-1] if conversation else {}
    if last.get("role") == "user" and isinstance(last.get("content"), str):
        conversation[-1] = {**last, "content": f"{last['content']}\n\n{note}"}
    else:
        conversation.append({"role": "user", "content": note})
