# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the agent's durable work in the account's studio.db.

* ``agent_tasks`` - the task lists of ``todo_write`` and the nodes of a supervisor plan.
* ``agent_jobs`` - background terminal jobs: what ran, how it ended, the end of its output.

One database per account (``studio_db_path``), so an account can only reach its own rows. A row
in progress names the server process that works on it; ``recover`` marks what a dead server left
behind as interrupted. Nothing here ever runs a stored command or calls a task completed.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

PROJECT_SESSION_PREFIX = "project-"
TASK_STATUSES = ("pending", "in_progress", "completed", "blocked", "cancelled")
JOB_STATUSES = (
    "queued",
    "running",
    "completed",
    "failed",
    "cancelled",
    "interrupted",
    "timed_out",
)
JOB_ACTIVE = ("queued", "running")
# Kept per account; the oldest finished rows go first.
MAX_ARCHIVED_TASKS = 500
MAX_ENDED_JOBS = 200
MAX_TEXT = 16_000
# The end of a job's output: enough to see how it ended, small enough to rewrite while it runs.
MAX_JOB_OUTPUT_CHARS = 64_000
INTERRUPTED_TASK = (
    "The server stopped while this was in progress, so it is not known how far it got. Check what "
    "is already done before resuming it."
)

_lock = threading.Lock()
_recovered: set[str] = set()
_server: Optional[tuple[int, str]] = None


def enabled() -> bool:
    """GANJALF_AGENT_PERSISTENCE=0 keeps task lists and jobs in memory only, as before."""
    raw = (os.environ.get("GANJALF_AGENT_PERSISTENCE") or "").strip().lower()
    return raw not in ("0", "off", "no", "false")


def now_ms() -> int:
    return int(time.time() * 1000)


def clip(text: Any, limit: int = MAX_TEXT) -> Optional[str]:
    """Credentials masked, then head and tail within ``limit``; None stays None."""
    if text is None:
        return None
    from utils.log_redaction import redact_log_text

    value = redact_log_text(str(text))
    if len(value) <= limit:
        return value
    tail = limit // 3
    return f"{value[: limit - tail]}\n... (cut) ...\n{value[-tail:]}"


# --- which server owns a row ---------------------------------------------------------------------


def server_id() -> str:
    """This server process: pid, its start time (pids are reused) and a nonce."""
    global _server
    pid = os.getpid()
    with _lock:
        if _server is None or _server[0] != pid:
            from utils.process_lifetime import _pid_identity
            _server = (pid, f"{pid}|{_pid_identity(pid) or ''}|{uuid.uuid4().hex[:8]}")
        return _server[1]


def process_alive(pid: Optional[int], identity: Optional[str]) -> bool:
    """The very process that was recorded is still running, not another one with its pid."""
    from utils.process_lifetime import (
        _pid_identity,
        _same_identity,
        is_signalable_pid,
        pid_is_running,
    )

    if not is_signalable_pid(pid) or not identity or not pid_is_running(pid):
        return False
    current = _pid_identity(pid)
    return bool(current) and _same_identity(identity, current)


def server_alive(recorded: Optional[str]) -> bool:
    """True for this server and for another live one on the same studio home."""
    if not recorded:
        return False
    if recorded == server_id():
        return True
    pid_text, _, rest = recorded.partition("|")
    identity = rest.rpartition("|")[0]
    try:
        pid = int(pid_text)
    except ValueError:
        return False
    # Our own pid with another nonce is an earlier life of this process.
    return pid != os.getpid() and process_alive(pid, identity)


def forget_server_for_tests() -> None:
    """Behave like a restarted server: a new id, and recovery runs again."""
    global _server
    with _lock:
        _server = None
        _recovered.clear()


# --- which chat and project a row belongs to ------------------------------------------------------


@dataclass(frozen = True)
class Scope:
    """``session_id`` is the sandbox (a project's chats share it); ``thread_id`` the one chat."""

    session_id: str
    thread_id: Optional[str] = None
    project_id: Optional[str] = None

    @property
    def list_key(self) -> str:
        return self.thread_id or self.session_id


def current_thread() -> Optional[str]:
    """The chat the running request belongs to, when the route recorded one."""
    try:
        from core.inference.file_history import current_turn
        turn = current_turn()
    except Exception:  # noqa: BLE001 -- only names the chat
        return None
    return str(turn[0]) if turn and turn[0] else None


def scope_for(session_id: Optional[str], thread_id: Optional[str] = None) -> Scope:
    session = str(session_id or "_")
    thread = str(thread_id) if thread_id else current_thread()
    project = (
        session[len(PROJECT_SESSION_PREFIX) :]
        if session.startswith(PROJECT_SESSION_PREFIX)
        else None
    )
    return Scope(session, thread, project)


def storable(scope: Scope) -> bool:
    """Whether the chat is one Studio keeps. A temporary chat has an id but no row, and must leave
    nothing on disk; a request without a chat (an API client's session) is kept by its session."""
    if not enabled():
        return False
    if scope.thread_id is None:
        return True
    try:
        with connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM chat_threads WHERE id = ?", (scope.thread_id,)
            ).fetchone()
        return row is not None
    except sqlite3.Error:
        return False


# --- schema --------------------------------------------------------------------------------------


def ensure_tables(conn: sqlite3.Connection) -> None:
    """Called by studio_db._ensure_schema. Additive: a database from before simply gains the tables."""
    statuses = ", ".join(f"'{status}'" for status in TASK_STATUSES)
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS agent_tasks (
            id TEXT NOT NULL PRIMARY KEY,
            list_key TEXT NOT NULL,
            session_id TEXT NOT NULL,
            thread_id TEXT,
            project_id TEXT,
            position INTEGER NOT NULL DEFAULT 0,
            content TEXT NOT NULL,
            active_form TEXT,
            status TEXT NOT NULL CHECK(status IN ({statuses})),
            depends_on_json TEXT NOT NULL DEFAULT '[]',
            result TEXT,
            error TEXT,
            interrupted_at INTEGER,
            server_id TEXT,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL,
            started_at INTEGER,
            finished_at INTEGER,
            archived_at INTEGER
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_agent_tasks_list ON agent_tasks(list_key, archived_at, position)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_tasks_thread ON agent_tasks(thread_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_tasks_project ON agent_tasks(project_id)")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_agent_tasks_active ON agent_tasks(server_id)"
        " WHERE status = 'in_progress'"
    )
    job_statuses = ", ".join(f"'{status}'" for status in JOB_STATUSES)
    # AUTOINCREMENT: a job id (bg7) the model read in an old message never names a newer job.
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS agent_jobs (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            thread_id TEXT,
            project_id TEXT,
            command TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ({job_statuses})),
            exit_code INTEGER,
            detail TEXT,
            output TEXT NOT NULL DEFAULT '',
            output_chars INTEGER NOT NULL DEFAULT 0,
            pid INTEGER,
            pid_identity TEXT,
            server_id TEXT,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL,
            started_at INTEGER,
            finished_at INTEGER
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_jobs_session ON agent_jobs(session_id, seq)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_jobs_thread ON agent_jobs(thread_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_jobs_project ON agent_jobs(project_id)")
    # Chats are deleted from several places; a trigger follows all of them.
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS agent_work_thread_deleted AFTER DELETE ON chat_threads
        BEGIN
            DELETE FROM agent_tasks WHERE thread_id = OLD.id;
            DELETE FROM agent_jobs WHERE thread_id = OLD.id AND finished_at IS NOT NULL;
        END
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS agent_work_project_deleted AFTER DELETE ON chat_projects
        BEGIN
            DELETE FROM agent_tasks WHERE project_id = OLD.id;
            DELETE FROM agent_jobs WHERE project_id = OLD.id AND finished_at IS NOT NULL;
        END
        """
    )


@contextmanager
def connect(begin: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    """One connection: commits what the block wrote, rolls back on any exception."""
    from storage.studio_db import get_connection

    conn = get_connection()
    try:
        if begin:
            conn.execute(begin)
        yield conn
        if conn.in_transaction:
            conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


# --- tasks ---------------------------------------------------------------------------------------


def task_from_row(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "sessionId": row["session_id"],
        "threadId": row["thread_id"],
        "projectId": row["project_id"],
        "position": row["position"],
        "content": row["content"],
        "activeForm": row["active_form"],
        "status": row["status"],
        "dependsOn": json.loads(row["depends_on_json"]),
        "result": row["result"],
        "error": row["error"],
        "interrupted": row["interrupted_at"] is not None,
        "interruptedAt": row["interrupted_at"],
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
        "startedAt": row["started_at"],
        "finishedAt": row["finished_at"],
    }


def _current_rows(conn: sqlite3.Connection, list_key: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM agent_tasks WHERE list_key = ? AND archived_at IS NULL ORDER BY position",
        (list_key,),
    ).fetchall()


def current_list(scope: Scope) -> list[dict]:
    """The chat's task list as it was left, interrupted items marked."""
    recover_once()
    with connect() as conn:
        return [task_from_row(row) for row in _current_rows(conn, scope.list_key)]


def match_items(previous: list[dict], items: list[dict]) -> list[Optional[str]]:
    """The stored id each sent item continues: by its id, its text, then its place (a reworded step)."""
    by_id = {task["id"]: task for task in previous}
    free = dict(by_id)
    found: list[Optional[str]] = [None] * len(items)
    for index, item in enumerate(items):
        wanted = item.get("id")
        if wanted in free:
            found[index] = free.pop(wanted)["id"]
    for index, item in enumerate(items):
        if found[index] is None:
            same = next((t for t in free.values() if t["content"] == item["content"]), None)
            if same is not None:
                found[index] = free.pop(same["id"])["id"]
    if len(previous) == len(items):
        for index, task in enumerate(previous):
            if found[index] is None and task["id"] in free:
                found[index] = free.pop(task["id"])["id"]
    return found


def save_list(scope: Scope, items: list[dict]) -> list[str]:
    """Store the list the model sent in place of the chat's current one; returns the items' ids.

    An item that left the list keeps its row: unfinished work becomes ``cancelled``, never completed.
    """
    recover_once()
    now = now_ms()
    with connect("BEGIN IMMEDIATE") as conn:
        previous = [task_from_row(row) for row in _current_rows(conn, scope.list_key)]
        before = {task["id"]: task for task in previous}
        ids = [found or uuid.uuid4().hex[:12] for found in match_items(previous, items)]
        for task_id in before.keys() - set(ids):
            conn.execute(
                "UPDATE agent_tasks SET archived_at = ?, updated_at = ?, server_id = NULL,"
                " status = CASE WHEN status = 'completed' THEN status ELSE 'cancelled' END"
                " WHERE id = ?",
                (now, now, task_id),
            )
        for position, (task_id, item) in enumerate(zip(ids, items)):
            status = item["status"]
            old = before.get(task_id)
            active = status == "in_progress"
            finished = now if status in ("completed", "cancelled") else None
            # Sent back as blocked without a word: still the restart, not a new obstacle.
            still_interrupted = bool(old and old["interrupted"] and status == "blocked")
            if old is None:
                started, created = (now if active else None), now
            else:
                started = old["startedAt"] or (now if active else None)
                created = old["createdAt"]
                if finished and old["status"] == status:
                    finished = old["finishedAt"]
            error = clip(item.get("error")) or (old["error"] if still_interrupted else None)
            conn.execute(
                """
                INSERT INTO agent_tasks (id, list_key, session_id, thread_id, project_id, position,
                    content, active_form, status, depends_on_json, result, error, interrupted_at,
                    server_id, created_at, updated_at, started_at, finished_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET position = excluded.position,
                    content = excluded.content, active_form = excluded.active_form,
                    status = excluded.status, depends_on_json = excluded.depends_on_json,
                    result = COALESCE(excluded.result, result), error = excluded.error,
                    interrupted_at = excluded.interrupted_at, server_id = excluded.server_id,
                    updated_at = excluded.updated_at, started_at = excluded.started_at,
                    finished_at = excluded.finished_at
                """,
                (
                    task_id,
                    scope.list_key,
                    scope.session_id,
                    scope.thread_id,
                    scope.project_id,
                    position,
                    clip(item["content"], 300),
                    clip(item.get("activeForm"), 300),
                    status,
                    json.dumps(_dependencies(item.get("dependsOn"), ids, task_id)),
                    clip(item.get("result")),
                    error,
                    old["interruptedAt"] if still_interrupted else None,
                    server_id() if active else None,
                    created,
                    now,
                    started,
                    finished,
                ),
            )
        conn.execute(
            "DELETE FROM agent_tasks WHERE archived_at IS NOT NULL AND rowid NOT IN ("
            " SELECT rowid FROM agent_tasks WHERE archived_at IS NOT NULL"
            " ORDER BY archived_at DESC, rowid DESC LIMIT ?)",
            (MAX_ARCHIVED_TASKS,),
        )
    return ids


def _dependencies(raw: Any, ids: list[str], own: str) -> list[str]:
    """Stored ids from ids or 1-based places in the same list; anything else is dropped."""
    found: list[str] = []
    for value in raw if isinstance(raw, list) else []:
        if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= len(ids):
            value = ids[value - 1]
        if value in ids and value != own and value not in found:
            found.append(value)
    return found


def list_tasks(
    *,
    thread_id: Optional[str] = None,
    project_id: Optional[str] = None,
    unfinished: bool = False,
    interrupted: bool = False,
    limit: int = 200,
) -> list[dict]:
    """The account's current tasks, the most recently touched list first."""
    recover_once()
    where, values = ["archived_at IS NULL"], []
    if thread_id:
        where.append("thread_id = ?")
        values.append(thread_id)
    if project_id:
        where.append("project_id = ?")
        values.append(project_id)
    if unfinished:
        where.append("status IN ('pending', 'in_progress', 'blocked')")
    if interrupted:
        where.append("interrupted_at IS NOT NULL")
    with connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM agent_tasks WHERE {' AND '.join(where)}"
            " ORDER BY MAX(updated_at) OVER (PARTITION BY list_key) DESC, list_key, position LIMIT ?",
            (*values, max(1, min(limit, 1000))),
        ).fetchall()
        return [task_from_row(row) for row in rows]


def resolve_interrupted(task_id: str, decision: str) -> Optional[dict]:
    """The user's decision on an interrupted task. None when there is no such task; ValueError when
    it is not waiting for a decision."""
    status = {"resume": "pending", "cancel": "cancelled", "complete": "completed"}.get(decision)
    if status is None:
        raise ValueError("decision must be resume, cancel or complete")
    recover_once()
    now = now_ms()
    with connect("BEGIN IMMEDIATE") as conn:
        row = conn.execute("SELECT * FROM agent_tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            return None
        if row["interrupted_at"] is None:
            raise ValueError("this task was not interrupted")
        conn.execute(
            "UPDATE agent_tasks SET status = ?, interrupted_at = NULL, error = NULL,"
            " updated_at = ?, finished_at = ? WHERE id = ?",
            (status, now, None if status == "pending" else now, task_id),
        )
        row = conn.execute("SELECT * FROM agent_tasks WHERE id = ?", (task_id,)).fetchone()
        return task_from_row(row)


# --- background jobs -----------------------------------------------------------------------------


def job_from_row(row: sqlite3.Row) -> dict:
    return {
        "seq": row["seq"],
        "id": f"bg{row['seq']}",
        "sessionId": row["session_id"],
        "threadId": row["thread_id"],
        "projectId": row["project_id"],
        "command": row["command"],
        "status": row["status"],
        "exitCode": row["exit_code"],
        "detail": row["detail"],
        "output": row["output"],
        "outputChars": row["output_chars"],
        "pid": row["pid"],
        "pidIdentity": row["pid_identity"],
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
        "startedAt": row["started_at"],
        "finishedAt": row["finished_at"],
    }


def last_job_seq() -> int:
    """The highest job number this account ever used, deleted rows included."""
    with connect() as conn:
        row = conn.execute("SELECT seq FROM sqlite_sequence WHERE name = 'agent_jobs'").fetchone()
        return int(row[0]) if row else 0


def add_job(seq: int, scope: Scope, command: str) -> None:
    recover_once()
    now = now_ms()
    with connect("BEGIN IMMEDIATE") as conn:
        conn.execute(
            "INSERT INTO agent_jobs (seq, session_id, thread_id, project_id, command, status,"
            " server_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?)",
            (
                seq,
                scope.session_id,
                scope.thread_id,
                scope.project_id,
                clip(command, 4000),
                server_id(),
                now,
                now,
            ),
        )
        conn.execute(
            "DELETE FROM agent_jobs WHERE finished_at IS NOT NULL AND seq NOT IN ("
            " SELECT seq FROM agent_jobs WHERE finished_at IS NOT NULL ORDER BY seq DESC LIMIT ?)",
            (MAX_ENDED_JOBS,),
        )


def update_job(
    seq: int,
    *,
    status: Optional[str] = None,
    exit_code: Optional[int] = None,
    detail: Optional[str] = None,
    output: Optional[str] = None,
    output_chars: Optional[int] = None,
    pid: Optional[int] = None,
) -> None:
    """Write what changed about a job of this server."""
    now = now_ms()
    changes: dict[str, Any] = {"updated_at": now}
    if status is not None:
        changes["status"] = status
        if status == "running":
            changes["started_at"] = now
        elif status not in JOB_ACTIVE:
            changes["finished_at"] = now
    if exit_code is not None:
        changes["exit_code"] = exit_code
    if detail is not None:
        changes["detail"] = clip(detail, 1000)
    if output is not None:
        # Masked before the cut: half a credential no longer looks like one.
        from utils.log_redaction import redact_log_text
        changes["output"] = redact_log_text(output)[-MAX_JOB_OUTPUT_CHARS:]
        changes["output_chars"] = output_chars or len(output)
    if pid is not None:
        from utils.process_lifetime import _pid_identity
        changes["pid"], changes["pid_identity"] = pid, _pid_identity(pid)
    with connect() as conn:
        conn.execute(
            f"UPDATE agent_jobs SET {', '.join(f'{column} = ?' for column in changes)}"
            " WHERE seq = ? AND server_id = ?",
            (*changes.values(), seq, server_id()),
        )


def get_job(seq: int, session_id: Optional[str] = None) -> Optional[dict]:
    recover_once()
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM agent_jobs WHERE seq = ? AND (? IS NULL OR session_id = ?)",
            (seq, session_id, session_id),
        ).fetchone()
        return None if row is None else job_from_row(row)


def list_jobs(session_id: Optional[str] = None, limit: int = 50) -> list[dict]:
    """Newest first."""
    recover_once()
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM agent_jobs WHERE (? IS NULL OR session_id = ?) ORDER BY seq DESC LIMIT ?",
            (session_id, session_id, max(1, min(limit, MAX_ENDED_JOBS))),
        ).fetchall()
        return [job_from_row(row) for row in rows]


# --- recovery ------------------------------------------------------------------------------------


def _dead_servers(conn: sqlite3.Connection, query: str) -> list[Optional[str]]:
    return [row[0] for row in conn.execute(query).fetchall() if not server_alive(row[0])]


def recover() -> dict[str, int]:
    """Mark what a server that no longer runs left in progress. Never runs or completes anything."""
    counts = {"tasks": 0, "jobs": 0}
    with connect("BEGIN IMMEDIATE") as conn:
        now = now_ms()
        for dead in _dead_servers(
            conn, "SELECT DISTINCT server_id FROM agent_tasks WHERE status = 'in_progress'"
        ):
            counts["tasks"] += conn.execute(
                "UPDATE agent_tasks SET status = 'blocked', interrupted_at = ?, error = ?,"
                " server_id = NULL, updated_at = ?"
                " WHERE status = 'in_progress' AND server_id IS ?",
                (now, INTERRUPTED_TASK, now, dead),
            ).rowcount
        for dead in _dead_servers(
            conn,
            "SELECT DISTINCT server_id FROM agent_jobs WHERE status IN ('queued', 'running')",
        ):
            for row in conn.execute(
                "SELECT seq, pid, pid_identity FROM agent_jobs"
                " WHERE status IN ('queued', 'running') AND server_id IS ?",
                (dead,),
            ).fetchall():
                # run.py ends the children of a dead server before this; whatever is left cannot be
                # read or controlled from here, so the job is over either way.
                detail = (
                    f"The server stopped while it ran. Its process (pid {row['pid']}) is still "
                    "alive but no longer monitored."
                    if process_alive(row["pid"], row["pid_identity"])
                    else "The server stopped while it ran, and its process is gone."
                )
                counts["jobs"] += conn.execute(
                    "UPDATE agent_jobs SET status = 'interrupted', detail = ?, finished_at = ?,"
                    " updated_at = ? WHERE seq = ?",
                    (detail, now, now, row["seq"]),
                ).rowcount
    return counts


def recover_once() -> None:
    """Recovery for this account's database, once per server: at startup, else on first use."""
    from utils.paths.storage_roots import studio_db_path

    key = str(studio_db_path())
    with _lock:
        if key in _recovered:
            return
    counts = recover()
    with _lock:
        _recovered.add(key)
    if any(counts.values()):
        logger.warning(
            "Agent work a stopped server left in progress, marked interrupted: %s", counts
        )
