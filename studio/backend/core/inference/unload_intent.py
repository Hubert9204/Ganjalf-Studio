# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a model unload that is about to stop the chats running on it.

An unload cancels the generations on the model before it tears the server down. A plan run in the
foreground shares its chat's cancel signal, so without this note it could only read the cancel as
the user pressing Stop and ended ``cancelled`` instead of ``interrupted`` and resumable (QA B-008).
The unload route marks the moment here first; whoever sees a cancel soon after can tell the two
apart. Held in memory: a restart in between has its own "the server stopped" reason.
"""

from __future__ import annotations

import threading
import time

# Long enough for the drain an unload does before the teardown (5 s), short enough that a later Stop
# by the user is never read as an unload.
WINDOW_S = 20.0

_lock = threading.Lock()
_marked_at: float | None = None


def mark() -> None:
    """Called by the unload route before it cancels anything."""
    global _marked_at
    with _lock:
        _marked_at = time.monotonic()


def recent(window_s: float = WINDOW_S) -> bool:
    """True when an unload began within ``window_s`` seconds."""
    with _lock:
        marked = _marked_at
    return marked is not None and time.monotonic() - marked <= window_s


def clear() -> None:
    """For tests, and for a load that makes the note stale."""
    global _marked_at
    with _lock:
        _marked_at = None
