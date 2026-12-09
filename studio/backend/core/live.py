# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: what changed in an account, for every page it has open on any device.

A page holds one request open (routes/live.py) and gets, per topic, a value that is different after
something in it changed. It then reads that topic again. Nothing can be lost or come twice: after a
break the page compares values, not messages, and it needs no more than a plain request, so the
browser of a TV does as well."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time

from utils.account_context import current_account_id

TOPICS = ("chats", "projects", "work", "devices", "approvals", "running")

# How long one answer serves every page of the account.
FRESH_SECONDS = 0.3

# What of each table counts as a change, beside new and deleted rows.
_WATCHED = {
    "chat_projects": ("projects", "UPDATE"),
    "agent_runs": ("work", "UPDATE"),
    "agent_tasks": ("work", "UPDATE"),
    "agent_jobs": ("work", "UPDATE OF status"),
    "agent_traces": ("work", "UPDATE OF status"),
    "agent_trace_events": ("work", None),
    "project_facts": ("work", "UPDATE"),
    "devices": ("devices", "UPDATE OF name"),
    # Not the time of the last exchange: that one moves every few seconds.
    "device_projects": ("devices", "UPDATE OF problem, device_id, folder"),
}


def ensure_tables(conn: sqlite3.Connection) -> None:
    """Called by studio_db._ensure_schema, after the tables it watches."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS live_revisions (topic TEXT NOT NULL PRIMARY KEY, revision INTEGER NOT NULL)"
    )
    for table, (topic, update) in _WATCHED.items():
        for event in filter(None, ("INSERT", "DELETE", update)):
            name = f"live_{table}_{event.split()[0].lower()}"
            conn.execute(
                f"""
                CREATE TRIGGER IF NOT EXISTS {name} AFTER {event} ON {table}
                BEGIN
                    INSERT INTO live_revisions (topic, revision) VALUES ('{topic}', 1)
                    ON CONFLICT(topic) DO UPDATE SET revision = revision + 1;
                END
                """
            )


def _short(value) -> str:
    return hashlib.sha256(repr(value).encode("utf-8")).hexdigest()[:12]


def _read() -> dict[str, str]:
    from core.devices import links
    from state import active_generations, tool_approvals
    from storage.agent_work_db import connect

    with connect() as conn:
        stored = dict(conn.execute("SELECT topic, revision FROM live_revisions").fetchall())
        # The empty scope is the whole history (studio_db.get_chat_history_revisions).
        chats = conn.execute(
            "SELECT revision FROM chat_history_revisions WHERE scope = ''"
        ).fetchone()
    account = current_account_id()
    running = [(r["handle"], r["thread_id"]) for r in active_generations.snapshot(account)]
    return {
        "chats": str(chats[0] if chats else 0),
        "projects": str(stored.get("projects", 0)),
        "work": str(stored.get("work", 0)),
        "devices": f"{stored.get('devices', 0)}-{_short(links.online_of(account))}",
        "approvals": _short([item["approvalId"] for item in tool_approvals.pending_of(account)]),
        "running": _short(running),
    }


_lock = threading.Lock()
_latest: dict[str, tuple[float, dict[str, str]]] = {}


def topics() -> dict[str, str]:
    """The account's topics now; read at most every FRESH_SECONDS, however many pages ask."""
    account = current_account_id()
    with _lock:
        at, value = _latest.get(account, (0.0, {}))
    if value and time.monotonic() - at < FRESH_SECONDS:
        return value
    value = _read()
    with _lock:
        _latest[account] = (time.monotonic(), value)
    return value
