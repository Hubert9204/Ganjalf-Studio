# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a wiring drawn by the model with dashes and arrows, beside the one that was checked.

``check_wiring`` followed the current through the wires and found them right; the answer then drew them by hand, and in
that drawing the contact of a relay was joined to the ground: a short circuit for whoever builds it. The picture made from
the checked wires is there. An answer that draws its own is told so, once, before the user picks up the soldering iron.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

_FENCE = re.compile(r"^[ \t]*```[ \t]*([\w+-]*)[^\n]*\n(.*?)^[ \t]*```[ \t]*$", re.S | re.M)
_PICTURE = re.compile(r'"picture": "(wiring/[^"\n]+\.png)"')
# A drawing goes in one of these; the comments of a program are not one.
_TEXT = {"", "text", "txt", "plaintext", "plain", "ascii", "diagram"}
_GRAPH = {"mermaid", "dot", "graphviz", "plantuml"}
# A folder and what is in it: "├── src/main.cpp".
_TREE = re.compile(r"^[\s│|]*(?:[├└+`|][─-]{1,3})\s*[^─\s>►▶→-][^─►▶→]*$")
_LINE = re.compile(r"[─━═]{2}|[│┃║┌┐└┘├┤┬┴┼╔╗╚╝╠╣╦╩╬]|\+-{2}|-{2,}[>+|]|<-{2,}|^\s*\|\s*$")
_ELECTRIC = re.compile(
    r"\b(?:GND|VCC|VIN|COM|NO|NC|[35](?:[.,]3)?\s?V|12\s?V|24\s?V|[DA]\d{1,2}|IN\d?|OUT\d?)\b|[+−-]\)"
)


def _is_a_wiring(language: str, block: str) -> bool:
    if len(set(_ELECTRIC.findall(block))) < 3:
        return False
    if language in _GRAPH:
        return True
    rows = [row for row in block.splitlines() if row.strip()]
    return (
        language in _TEXT and sum(bool(_LINE.search(r)) and not _TREE.match(r) for r in rows) >= 3
    )


def _checked(messages: Iterable[dict]) -> Optional[str]:
    """The picture of the last wires that were checked and found right."""
    picture = None
    for message in messages:
        content = message.get("content")
        if message.get("role") == "tool" and isinstance(content, str):
            for found in _PICTURE.finditer(content):
                picture = found.group(1)
    return picture


def find(answer: str, messages: Iterable[dict]) -> Optional[str]:
    """The picture to show in place of the drawing in ``answer``, None where there is nothing to say."""
    if "```" not in (answer or ""):
        return None
    if not any(_is_a_wiring(m.group(1).lower(), m.group(2)) for m in _FENCE.finditer(answer)):
        return None
    return _checked(messages)


def note(picture: str, language: str = "") -> str:
    return (
        "A check by Ganjalf, not a message of the user, who has said nothing. In the answer you have just written you "
        "drew the wires yourself, and nobody checked that drawing: check_wiring checked its own wires, not yours. A line "
        "in the wrong place is a short circuit.\n"
        "The user already sees it. Go on from there, without excuses: one sentence that says not to follow the drawing "
        f"made of characters above, but this picture; then the line ![]({picture}) and the table check_wiring gave, "
        "its headings and names in the user's language. Do not write the rest again, and draw nothing. "
    ) + language
