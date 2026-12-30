"""Ganjalf: whether an edit_file call only adds a new file to the chat's own folder.

Such a call takes nothing away, and the same file written with Python never asked: the owner decided it does
not ask in "Approve for me" either. Everything else about edit_file still asks: a file that is there, a place
outside the folder, a hidden file or folder (.git, .ganjalf, .env), and what the agents read as instructions.
"""

from __future__ import annotations

import os
from typing import Any, Optional

_INSTRUCTIONS = frozenset({"agents.md", "claude.md", "gemini.md", "skill.md"})


def _only_creates(arguments: dict) -> bool:
    if arguments.get("old_string") or arguments.get("new_string") is not None:
        return False
    edits = arguments.get("edits")
    if isinstance(arguments.get("content"), str):
        return not edits
    return (
        isinstance(edits, list)
        and len(edits) == 1
        and isinstance(edits[0], dict)
        and edits[0].get("old_string") == ""
    )


def adds_to_the_chat_folder(session_id: Optional[str], arguments: Any) -> bool:
    if not session_id or not isinstance(arguments, dict) or not _only_creates(arguments):
        return False
    from core.inference import tools

    try:
        path = str(arguments.get("path") or "")
        target, error = tools._edit_file_resolve(path, session_id, False)
        if error or not target:
            return False
        folder = os.path.realpath(tools._get_workdir(session_id))
        # The name as given too: a link that leads nowhere resolves to a file that is not there.
        given = path.strip() if os.path.isabs(path.strip()) else os.path.join(folder, path.strip())
        if os.path.lexists(target) or os.path.islink(given):
            return False
        parts = os.path.relpath(target, folder).split(os.sep)
    except Exception:  # noqa: BLE001 -- what cannot be told is asked
        return False
    return (
        not any(part.startswith(".") for part in parts)
        and parts[-1].casefold() not in _INSTRUCTIONS
    )
