# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio: is it the film the user asked for? Asked of the storyboard, before it is shown.

After the approval the words of a film are the user's own decision; before it they are the director's
reading of a request. A slip there (a bookshop called a library, the wrong hour) is one more round for the
user when they notice it, and a wrong film when they do not.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from core.plugins import request_review

from . import state


# Where 8.030 is eight thousand and thirty.
_DOT_GROUPS = ("it", "es", "pt", "de", "nl", "da", "tr", "id", "vi", "el", "ro", "hr", "sl", "sr")
_GROUPED = re.compile(r"(?<![\w.,])[1-9]\d{0,2}(?:\.\d{3})+(?![\d.]*\d)")


def _figures(value: Any, language: str) -> Any:
    """``value`` with its thousands written together: a right "8.030" was read as eight and a bit, and sent back."""
    if language.strip().lower()[:2] not in _DOT_GROUPS:
        return value
    if isinstance(value, str):
        return _GROUPED.sub(lambda found: found[0].replace(".", ""), value)
    if isinstance(value, dict):
        return {key: _figures(item, language) for key, item in value.items()}
    return [_figures(item, language) for item in value] if isinstance(value, list) else value


def _language(doc: dict) -> str:
    return str((doc.get("brief") or {}).get("language") or "")


def _music(doc: dict) -> Optional[str]:
    music = (doc.get("timeline") or {}).get("music")
    asset = state.asset_by_id(doc, (music or {}).get("asset") or "") or {}
    params = (asset.get("generation") or {}).get("params") or {}
    return (params.get("prompt") or asset.get("path")) if music else None


def film(doc: dict) -> str:
    """Everything the film will say and show, as the storyboard has it."""
    brief = doc.get("brief") or {}
    scenes = []
    for scene in doc.get("scenes") or []:
        asset = state.asset_by_id(doc, scene.get("asset") or "") or {}
        made = ((asset.get("generation") or {}).get("params") or {}).get("prompt")
        shown = {
            "scene": scene.get("id"),
            "seconds": scene.get("duration_seconds"),
            "shows": scene.get("description"),
            # A clip called a picture was sent back as "only a still image".
            "real_moving_video_clip" if asset.get("kind") == "video" else "still_picture": str(
                scene.get("prompt") or made or asset.get("path") or ""
            )[:400],
            "written_on_screen": scene.get("title_text"),
            "card": scene.get("card"),
            "spoken": scene.get("voice_text"),
        }
        scenes.append({k: v for k, v in shown.items() if v})
    parts = {
        "title": doc.get("title"),
        "language": brief.get("language"),
        "voice": brief.get("voice"),
        "formats": brief.get("formats"),
        "music": _music(doc),
        "scenes": scenes,
    }
    parts = _figures({k: v for k, v in parts.items() if v}, _language(doc))
    return json.dumps(parts, ensure_ascii = False)[:9000]


def question(messages: list[str], doc: dict) -> str:
    return (
        "WHAT THE USER WROTE, oldest first; a later message changes an earlier one:\n"
        f"{request_review.listed(_figures(messages, _language(doc)))}\n\n"
        "THE FILM ABOUT TO BE SHOWN TO THEM (what is written, spoken and pictured in it):\n"
        f"{film(doc)}\n\n"
        "First go through every thing the user asked or said of the film that can be checked in it: names, "
        "what kind of place, shop or person it is, town, day, hour, length, who is shown and doing what, "
        "style, voice, music, formats. One thing each, in their own words, at most "
        f"{request_review.MOST_POINTS}; nothing they did not say. Then judge each: passed, failed (missing, "
        "or said or shown differently anywhere in the film: quote where) or unverified (only the finished "
        "film can tell). A word that changes the fact is a failure even when it is close (a bookshop is not a "
        'library); another way of saying the same is not. Add one last point, "the texts have no mistakes": '
        "failed if what is written on screen, on a card or spoken has a spelling mistake or a word of "
        "another language. What a picture or clip shows is an instruction to the model that makes it: "
        "nobody reads its words, so never judge how they are written.\n"
        "Do not list what is right. Write exactly one line VERDICT: followed by a JSON array of the failed "
        "points only, [] when there are none: "
        '[{"id": 1, "asked": "...", "status": "failed", "reason": "..."}]. Write "asked" and "reason" in '
        "the user's language. End with RESULT: done."
    )
