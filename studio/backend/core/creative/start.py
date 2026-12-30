# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a film asked for in an ordinary project.

The creative tools belong to Creative Studio projects, and a project becomes one from its menu. Who does
not know that menu asks for a video in a new project; the model, seeing only a terminal, answered that it
could not make pictures or a voice and began to install a speech program by itself. Here such a request
is given the creative tools, and the project becomes a Creative Studio one when the first is used:
folders and creative.json, nothing that exists is touched.

Only in a folder Ganjalf made for the project. A folder the user chose gets nothing unasked: there the
model says where the menu is.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Optional

logger = logging.getLogger(__name__)

PREFIX = "project-"
_FILM = re.compile(
    r"\b(v[ií]d[eé]os?|videoclips?|vide(?:in|olin)[oi]|films?|filmat(?:in)?[oi]|filmin[oi]|cortometragg(io|i)|spots?|trailers?|teasers?|"
    r"reels?|commercials?|shorts?|vídeos?|filmpje|filmu|filmik|wideo|videolar|tanıtım)\b|видео|ролик|відео|"
    r"فيديو|ویدیو|סרטון|वीडियो|วิดีโอ|動画|ビデオ|영상|동영상|视频|影片|視頻",
    re.I,
)
# What only somebody who wants one made says.
_MAKING = re.compile(
    r"\b(story ?board|scen[ea]s?|escenas?|cenas?|sc[eè]nes?|szenen?|scen[ay]?|voice-?overs?|narrat\w+|vo(ce|z|ix)|"
    r"stimme|musi[ck]\w*|musique|música|m[uü]zik\w*|promo\w*|pubblicit\w+|publicit\w+|publicidad|werb\w+|reklam\w*|"
    r"\d+ ?(s|sec|secs|second[ios]?|seconds?|segundos?|secondes?|sekund\w*|saniye\w*|detik)|"
    r"youtube|instagram|tik ?tok|facebook)\b|сцен|голос|музык|секунд|реклам|مشهد|موسيقى|موسیقی|ثانية|ثانیه|סצנ|מוזיקה|"
    r"שניות|दृश्य|संगीत|सेकंड|ฉาก|เพลง|วินาที|シーン|音楽|秒|장면|음악|초|场景|音乐|場景|音樂|配音",
    re.I,
)
# A program about videos, not a video.
_CODE = re.compile(
    r"\b(app|script|code|codice|código|python|javascript|typescript|react|vue|html|css|api|bug|repo|function|"
    r"component\w*|player|plugin|ffmpeg|server|database|"
    r"downloader|convert(er|ire|itore)?|transcri\w+|trascri\w+|program(ma)?|software)\b|```",
    re.I,
)


def wanted(text: str) -> bool:
    """Whether the user is asking for a film to be made."""
    text = text[-4000:]
    return bool(_FILM.search(text) and _MAKING.search(text) and not _CODE.search(text))


def _project(session_id: Optional[str]) -> Optional[dict]:
    """The owner's ordinary project of this chat, on this machine."""
    from auth.policy import api_full_access_refused
    from utils.account_context import is_owner_context

    if not (session_id or "").startswith(PREFIX):
        return None
    if not is_owner_context() or api_full_access_refused():
        return None
    from storage import devices_db, studio_db

    project = studio_db.get_chat_project(session_id[len(PREFIX) :])
    if project is None or devices_db.get_project(project["id"]) is not None:
        return None
    return project


def offered(text: str, session_id: Optional[str]) -> bool:
    if not wanted(text):
        return False
    project = _project(session_id)
    return project is not None and not project.get("workingFolder")


# In a chat outside a project, or in a folder the user chose.
_WHERE = (
    " It works on files that exist. New pictures, clips, a voice or music for a film are made by Ganjalf "
    "itself, in its Creative Studio: before trying anything else, tell the user to {where} and to ask "
    "for the film there."
)
_ACTIVATE = "open this project's menu (the three dots), Creative Studio, and activate it"
_CREATE = "create a project (the plus beside Projects in the sidebar)"
# Said also with the instructions: read only in a tool's description, a trailer asked for in a plain chat was
# begun all the same as drawings and sounds computed in Python.
_NOTE = (
    "In this chat the user asked for a film. The pictures, clips, voice and music of a film are generated in "
    "Ganjalf's Creative Studio, which this chat does not have. Do not make up for it with scenes drawn or music "
    "computed in code. If you have not said so yet, that is the whole answer, without tools and without planning "
    "the film: say to {where} and to ask for the film there, with the same words; offer, in a line, a simpler one "
    "drawn by code here. Make that one only if the user then chooses it. Other requests are answered as usual."
)


def note(tools: list[dict]) -> str:
    """What the instructions say when ``pointed_at`` has sent the film elsewhere; "" otherwise."""
    said = " ".join(
        str((tool.get("function") or {}).get("description") or "") for tool in tools or ()
    )
    for where in (_ACTIVATE, _CREATE):
        if _WHERE.format(where = where) in said:
            return _NOTE.format(where = where)
    return ""


def pointed_at(tools: list[dict], text: str, session_id: Optional[str], workdir: str) -> list[dict]:
    """The media tools, whose first says where films are made when it is not here."""
    from auth.policy import api_full_access_refused
    from utils.account_context import is_owner_context

    from . import protect

    if not wanted(text) or protect.is_creative(workdir) or offered(text, session_id):
        return tools
    if _project(session_id) is not None:
        where = _ACTIVATE
    elif (session_id or "").startswith(PREFIX):
        return tools  # another account's, a device's or an API key's: not theirs to activate
    elif is_owner_context() and not api_full_access_refused():
        where = _CREATE
    else:
        return tools  # a project of theirs would not have the Creative Studio either
    first = tools[0]["function"]
    said = {**first, "description": first["description"] + _WHERE.format(where = where)}
    return [{**tools[0], "function": said}, *tools[1:]]


def ensure(session_id: Optional[str], workdir: str) -> None:
    """Make the ordinary project of ``workdir`` a Creative Studio one. Quiet where it is not for this."""
    from . import changes, layout, protect

    if protect.is_creative(workdir):
        return
    project = _project(session_id)
    if project is None or project.get("workingFolder"):
        return
    real = os.path.realpath(workdir)
    if real != os.path.realpath(project.get("sandboxPath") or "") or protect.audit(real):
        return
    from storage import creative_db

    layout.init(real, project.get("name") or "Untitled")
    creative_db.register(project["id"], real)
    protect.forget_cache()
    changes.record(project["id"], real)
    logger.info("creative: %s is a Creative Studio project from now on", project["id"])
