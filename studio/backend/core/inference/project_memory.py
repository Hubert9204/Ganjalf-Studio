# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the agent's own notes for a project, kept across chats (Claude Code's auto memory).

The notes live in the project folder, at ``.ganjalf/memory/MEMORY.md``, so the agent keeps them
with the tools it already has (edit_file, read_file). Every chat of the project that can edit
files gets the first 200 lines (at most 25 KB) of MEMORY.md in its instructions, with a short
rule on what to save; longer notes go in other files of the same folder, read when needed.
AGENTS.md stays the user's instructions: this file is the agent's memory.
GANJALF_AUTO_MEMORY=0 turns it off.
"""

from __future__ import annotations

import logging
import os
import stat
from collections import deque
from typing import Optional

logger = logging.getLogger(__name__)

MEMORY_DIR = os.path.join(".ganjalf", "memory")
MEMORY_FILE = "MEMORY.md"
MAX_LINES = 200
MAX_BYTES = 25 * 1024
_DISABLE_ENV = "GANJALF_AUTO_MEMORY"

RULE = (
    "PROJECT MEMORY: you keep notes for this project across chats in .ganjalf/memory/ in the "
    "project folder. When you learn something the next chat would otherwise have to rediscover "
    "(how to build, run or test it; where things live; a decision or preference the user "
    "stated; a pitfall and its fix), save it right away with edit_file in "
    ".ganjalf/memory/MEMORY.md as one short line under a topic heading; update or remove a "
    "line that turned out wrong instead of adding another. Only the first "
    f"{MAX_LINES} lines of MEMORY.md are loaded, so keep it an index and put long notes in "
    "other files of that folder (read them with read_file when needed). Never save secrets, "
    "passwords or tokens, nor what the code or git history already says."
)


def enabled() -> bool:
    return (os.environ.get(_DISABLE_ENV) or "").strip().lower() not in ("0", "off", "no", "false")


def _project_folder(session_id: Optional[str]) -> Optional[str]:
    from .project_places import _project_folder as folder
    return folder(session_id)


def _read(folder: str) -> bytes:
    """MEMORY.md, never through a link: the model writes there, this read is not sandboxed."""
    directory = os.path.join(folder, MEMORY_DIR)
    path = os.path.join(directory, MEMORY_FILE)
    if os.path.islink(path) or os.path.realpath(directory) != os.path.join(
        os.path.realpath(folder), MEMORY_DIR
    ):
        return b""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return b""
    with os.fdopen(fd, "rb") as handle:
        try:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
                return b""
            return handle.read(MAX_BYTES + 1)
        except OSError:
            return b""


def loaded_text(raw: bytes) -> str:
    """The part of MEMORY.md a chat sees: the first 200 lines, at most 25 KB."""
    text = raw[:MAX_BYTES].decode("utf-8", errors = "ignore")
    lines = text.splitlines()
    cut = len(raw) > MAX_BYTES or len(lines) > MAX_LINES
    if len(raw) > MAX_BYTES and lines and not text.endswith("\n"):
        lines = lines[:-1]  # a line cut in the middle
    body = "\n".join(lines[:MAX_LINES]).strip()
    if cut:
        body += (
            f"\n[MEMORY.md is cut here: only its first {MAX_LINES} lines / "
            f"{MAX_BYTES // 1024} KB are loaded. Move details into other files of "
            ".ganjalf/memory/ and keep MEMORY.md short.]"
        )
    return body


# The last notes given to a chat's instructions, to recognise one inside them later (exact_history).
_given: "deque[str]" = deque(maxlen = 64)


def given(instructions: str) -> str:
    """The project note inside a chat's instructions, as ``memory_note`` wrote it; "" when none is."""
    return max((note for note in list(_given) if note in instructions), key = len, default = "")


def memory_note(session_id: Optional[str]) -> str:
    note = _memory_note(session_id)
    if note and note not in _given:
        _given.append(note)
    return note


def _memory_note(session_id: Optional[str]) -> str:
    """The rule and the notes for a project chat that can edit files; "" elsewhere."""
    if not enabled():
        return ""
    folder = _project_folder(session_id)
    if not folder:
        return ""
    notes = loaded_text(_read(folder).strip())
    confirmed = _confirmed(session_id)
    if not notes:
        return RULE + " MEMORY.md is empty so far." + confirmed
    return f"{RULE}\n\nYour notes so far (.ganjalf/memory/MEMORY.md):\n{notes}{confirmed}"


def _confirmed(
    session_id: Optional[str],
    limit: int = 12,
    chars: int = 2000,
) -> str:
    """What the user wrote or confirmed on the project's page; the rest is for the agents whose task it
    is about (core/plugins/project_facts.py)."""
    from storage import agent_work_db, project_facts_db

    try:
        project = agent_work_db.scope_for(session_id).project_id
        facts = project_facts_db.list_facts(project) if project else []
    except Exception:  # noqa: BLE001 -- the chat goes on with its own notes
        logger.warning("the project's entries could not be read", exc_info = True)
        return ""
    lines: list[str] = []
    for fact in sorted(
        facts, key = lambda fact: fact["createdAt"]
    ):  # new ones last: the rest stays cached
        if fact["state"] != "confirmed" or fact["source"] != "user" and fact["kind"] == "solution":
            continue
        line = f"- {fact['kind']}: {fact['text']}"
        if len(lines) >= limit or sum(map(len, lines)) + len(line) > chars:
            break
        lines.append(line)
    return "\n\nConfirmed by the user about this project:\n" + "\n".join(lines) if lines else ""
