# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: notices when a model starts writing to the user in another language.

The rule "reply in the user's language" is at the top of the instructions. After an hour of tools, whose
guides and results are in English, a local model forgets it. Repeating the rule to everyone costs every
turn; this looks at what the model just wrote and reminds it only when it slipped.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

# Words of every sentence that the other languages here do not have, or hardly.
_WORDS = {
    "Italian": "il lo gli di della dalla sulla alla delle degli nella sono che per con una questo questa anche più perché ho hai "
    "è ora poi non come dei dal alla sul adesso ogni quindi già cosa del nel le",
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
    """The last message long enough to tell its language: "ok, vai" says nothing."""
    for message in reversed(messages):
        content = message.get("content")
        if message.get("role") != "user":
            continue
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        if isinstance(content, str) and language_of(content):
            return content
    return ""


def slipped_note(written: str, messages: Sequence[dict]) -> Optional[str]:
    """What to tell a model that has just written to the user in another language, or None."""
    now = language_of(written)
    if now is None:
        return None
    wanted = language_of(_said_by_the_user(messages))
    if wanted is None or wanted == now:
        return None
    return (
        f"Note: the user writes in {wanted}, and what you just told them was in {now}. "
        f"Write to them in {wanted} from here on; files and code keep the language they need."
    )
