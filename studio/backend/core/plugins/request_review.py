# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: comparing what was made with the user's own words.

Whoever makes something reads the request once and then works on its own idea of it: a bookshop became a
library in the title of a film, a girl a knight in a game, and every check passed, because none of them
knew what had been asked. Here are the pieces the reviews share: the user's words, kept as they wrote
them, and a verdict point by point, from someone who did not make the thing.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

AGENT = "request-review"
MOST_POINTS = 14
_LEAST_LETTERS = 12  # "ok", "vai" ask for nothing

DEFINITION = {
    "id": AGENT,
    "name": AGENT,
    "builtin": True,
    "description": "Compares a text (a storyboard, a plan) with what the user asked, point by point.",
    "read_only": True,
    # One text against another: at 25 tokens a second, two or three minutes were spent on a short list.
    "thinking": 1024,
    "tools": ["Read"],
    "body": (
        "You compare something somebody else wrote with the user's own words. Everything you need is in "
        "the task: read no files. Be exact with facts (names, what kind of place or person it is, days, "
        "hours, numbers) and fair with taste: do not ask for what the user did not, and do not let pass "
        "what is missing or different. Answer with the JSON line the task asks for."
    ),
}


def words(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return str(content or "").strip()


def said(
    branch: Optional[list],
    before: Optional[list] = None,
    most: int = 20,
) -> list[str]:
    """The user's own messages that ask for something, after those already kept, oldest first."""
    kept = [s for s in before or [] if isinstance(s, str)]
    for message in branch or []:
        if isinstance(message, dict) and message.get("role") == "user":
            text = words(message)[:3000]
            if sum(c.isalpha() for c in text) >= _LEAST_LETTERS and text not in kept:
                kept.append(text)
    # The first says what the thing is.
    return kept if len(kept) <= most else [kept[0], *kept[1 - most :]]


def listed(messages: list[str]) -> str:
    return "\n".join(f"[{i}] {text}" for i, text in enumerate(messages, 1))


def _whole_ones(text: str, at: int) -> list:
    """The points before the place where the answer was cut."""
    found, decoder = [], json.JSONDecoder()
    at += 1
    while (start := re.compile(r"[\s,]*(?=\{)").match(text, at)) is not None:
        try:
            item, at = decoder.raw_decode(text, start.end())
        except ValueError:
            break
        found.append(item)
    return found


def verdict(report: Any, cut: bool = False) -> Optional[list[dict]]:
    """The points judged, from a plan's report; None when the review was not finished. ``cut``: of an
    answer that was cut off, the points it had finished."""
    text = str(report or "")
    if not re.match(r"^Plan [^\n]+: 1/1 tasks completed\.", text):
        return None
    marks = list(re.finditer(r"^\W*VISUAL_QC\W*?:\W*?(?=\[)", text, re.M))
    marks = marks or list(re.finditer(r"^\W*VERDICT\W*?:\W*?(?=\[)", text, re.M))
    if not marks:
        return None
    try:
        items, _end = json.JSONDecoder().raw_decode(text, marks[-1].end())
    except ValueError:
        items = _whole_ones(text, marks[-1].end()) if cut else None
    points = []
    for item in items if isinstance(items, list) else []:
        if (
            isinstance(item, dict)
            and str(item.get("asked") or "").strip()
            and item.get("status") in ("passed", "failed", "unverified")
        ):
            points.append(
                {
                    "asked": str(item["asked"]).strip()[:200],
                    "status": item["status"],
                    "reason": str(item.get("reason") or "").strip()[:300],
                }
            )
    return points[:MOST_POINTS] or None
