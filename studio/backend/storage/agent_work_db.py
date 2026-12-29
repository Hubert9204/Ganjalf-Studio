# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the agent's durable work in the account's studio.db.

* ``agent_tasks`` - the task lists of ``todo_write`` and the nodes of a supervisor plan.
* ``agent_runs`` - supervisor plans (core/plugins/supervisor.py): goal, state, review, report.
* ``agent_jobs`` - background terminal jobs: what ran, how it ended, the end of its output.
* ``agent_traces`` / ``agent_trace_events`` - what the agents did, event by event (agent_trace.py).
* ``agent_eval_results`` - benchmark results by model (core/agent_eval).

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
from pathlib import Path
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
RUN_STATUSES = ("running", "completed", "failed", "cancelled", "interrupted")
# Kept per account; the oldest finished rows go first.
MAX_ARCHIVED_TASKS = 500
MAX_ENDED_JOBS = 200
MAX_RUNS = 100
MAX_TRACES = 200
MAX_TRACE_EVENTS = 2000
# A tool call waits for its trace: a busy database loses an event instead of holding the agent up.
TRACE_BUSY_SECONDS = 0.5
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
    if recorded in _stopped_servers():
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


def _stopped_file() -> Path:
    from utils.paths.storage_roots import studio_root
    return studio_root() / "stopped-servers"


def _stopped_servers() -> set[str]:
    try:
        return set(_stopped_file().read_text(encoding = "utf-8").split("\n")) - {""}
    except OSError:
        return set()


def note_server_stopped() -> None:
    """This server has stopped, whatever its process still waits for. Seen live: a thread that never
    came back kept the old process alive for hours, and its plan was "in progress" in the new server."""
    if _server is None or _server[0] != os.getpid():
        return  # it never recorded any work
    known = (
        [one for one in _stopped_file().read_text(encoding = "utf-8").split("\n") if one]
        if (_stopped_file().is_file())
        else []
    )
    _stopped_file().write_text("\n".join([*known[-19:], _server[1]]) + "\n", encoding = "utf-8")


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
    run_statuses = ", ".join(f"'{status}'" for status in RUN_STATUSES)
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS agent_runs (
            id TEXT NOT NULL PRIMARY KEY,
            session_id TEXT NOT NULL,
            thread_id TEXT,
            project_id TEXT,
            goal TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ({run_statuses})),
            config_json TEXT NOT NULL DEFAULT '{{}}',
            review_json TEXT,
            reviews_json TEXT NOT NULL DEFAULT '[]',
            report TEXT,
            error TEXT,
            server_id TEXT,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL,
            finished_at INTEGER
        )
        """
    )
    if "reviews_json" not in {
        row[1] for row in conn.execute("PRAGMA table_info(agent_runs)").fetchall()
    }:
        conn.execute("ALTER TABLE agent_runs ADD COLUMN reviews_json TEXT NOT NULL DEFAULT '[]'")
    if "checks_json" not in {
        row[1] for row in conn.execute("PRAGMA table_info(agent_runs)").fetchall()
    }:
        # The project's tests before and after, and how far the result is verified.
        conn.execute("ALTER TABLE agent_runs ADD COLUMN checks_json TEXT NOT NULL DEFAULT '{}'")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_runs_thread ON agent_runs(thread_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_runs_project ON agent_runs(project_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_runs_created ON agent_runs(created_at)")
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS agent_tasks (
            id TEXT NOT NULL PRIMARY KEY,
            list_key TEXT NOT NULL,
            run_id TEXT REFERENCES agent_runs(id) ON DELETE CASCADE,
            key TEXT,
            agent TEXT,
            attempts INTEGER NOT NULL DEFAULT 0,
            history_json TEXT NOT NULL DEFAULT '[]',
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
            archived_at INTEGER,
            replaced INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    if "replaced" not in {
        row[1] for row in conn.execute("PRAGMA table_info(agent_tasks)").fetchall()
    }:
        # Its plan went another way: kept to be seen, no longer part of what is to do.
        conn.execute("ALTER TABLE agent_tasks ADD COLUMN replaced INTEGER NOT NULL DEFAULT 0")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_agent_tasks_list ON agent_tasks(list_key, archived_at, position)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_tasks_run ON agent_tasks(run_id, position)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_tasks_thread ON agent_tasks(thread_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_tasks_project ON agent_tasks(project_id)")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_agent_tasks_active ON agent_tasks(server_id)"
        " WHERE status = 'in_progress'"
    )
    from .project_facts_db import ensure_schema as ensure_project_facts

    ensure_project_facts(conn)
    from .creative_db import ensure_schema as ensure_creative

    ensure_creative(conn)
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
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_traces (
            id TEXT NOT NULL PRIMARY KEY,
            kind TEXT NOT NULL,
            request_id TEXT,
            run_id TEXT,
            session_id TEXT NOT NULL,
            thread_id TEXT,
            project_id TEXT,
            model TEXT,
            status TEXT NOT NULL,
            server_id TEXT,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL,
            finished_at INTEGER
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_traces_thread ON agent_traces(thread_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_traces_project ON agent_traces(project_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_traces_created ON agent_traces(created_at)")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_trace_events (
            trace_id TEXT NOT NULL REFERENCES agent_traces(id) ON DELETE CASCADE,
            seq INTEGER NOT NULL,
            at INTEGER NOT NULL,
            kind TEXT NOT NULL,
            name TEXT,
            agent TEXT,
            task_id TEXT,
            status TEXT,
            duration_ms INTEGER,
            data_json TEXT NOT NULL DEFAULT '{}',
            PRIMARY KEY(trace_id, seq)
        ) WITHOUT ROWID
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_eval_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            suite_id TEXT NOT NULL,
            model TEXT NOT NULL,
            task TEXT NOT NULL,
            category TEXT NOT NULL,
            repeat INTEGER NOT NULL DEFAULT 1,
            passed INTEGER NOT NULL,
            metrics_json TEXT NOT NULL,
            created_at INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_agent_eval_results_suite ON agent_eval_results(suite_id)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_eval_suites (
            id TEXT NOT NULL PRIMARY KEY,
            model TEXT NOT NULL,
            config_json TEXT NOT NULL,
            not_executed_json TEXT NOT NULL DEFAULT '{}',
            created_at INTEGER NOT NULL
        )
        """
    )
    # Chats are deleted from several places; a trigger follows all of them.
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS agent_work_thread_deleted AFTER DELETE ON chat_threads
        BEGIN
            DELETE FROM agent_tasks WHERE thread_id = OLD.id;
            DELETE FROM agent_runs WHERE thread_id = OLD.id;
            DELETE FROM agent_traces WHERE thread_id = OLD.id;
            DELETE FROM agent_jobs WHERE thread_id = OLD.id AND finished_at IS NOT NULL;
        END
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS agent_work_project_deleted AFTER DELETE ON chat_projects
        BEGIN
            DELETE FROM agent_tasks WHERE project_id = OLD.id;
            DELETE FROM agent_runs WHERE project_id = OLD.id;
            DELETE FROM agent_traces WHERE project_id = OLD.id;
            DELETE FROM agent_jobs WHERE project_id = OLD.id AND finished_at IS NOT NULL;
        END
        """
    )


@contextmanager
def connect(begin: Optional[str] = None, busy_seconds: float = 5.0) -> Iterator[sqlite3.Connection]:
    """One connection: commits what the block wrote, rolls back on any exception."""
    from storage.studio_db import get_connection

    conn = get_connection(busy_seconds)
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
        "runId": row["run_id"],
        "key": row["key"],
        "agent": row["agent"],
        "attempts": row["attempts"],
        "history": json.loads(row["history_json"]),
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
        "replaced": bool(row["replaced"]),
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


# The title of a row's chat; NULL for work outside a chat.
_THREAD_TITLE = "(SELECT c.title FROM chat_threads c WHERE c.id = {}.thread_id) AS thread_title"
USER_CONFIRMED = "The user confirmed that this was already done when the server stopped."


def list_tasks(
    *,
    thread_id: Optional[str] = None,
    project_id: Optional[str] = None,
    unfinished: bool = False,
    interrupted: bool = False,
    limit: int = 200,
) -> list[dict]:
    """The account's current tasks, the most recently touched list first. ``interrupted``: only what
    waits for a decision. ``threadTitle`` names the chat."""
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
        where.append("interrupted_at IS NOT NULL AND status = 'blocked'")
    with connect() as conn:
        rows = conn.execute(
            f"SELECT *, {_THREAD_TITLE.format('agent_tasks')} FROM agent_tasks"
            f" WHERE {' AND '.join(where)}"
            " ORDER BY MAX(updated_at) OVER (PARTITION BY list_key) DESC, list_key, position LIMIT ?",
            (*values, max(1, min(limit, 1000))),
        ).fetchall()
        return [{**task_from_row(row), "threadTitle": row["thread_title"]} for row in rows]


def resolve_interrupted(task_id: str, decision: str) -> Optional[dict]:
    """The user's decision on an interrupted task. None when there is no such task; ValueError when
    it is not waiting for a decision. A resumed one stays marked until an agent takes it up, so the
    agent is told to check what is already there."""
    status = {"resume": "pending", "cancel": "cancelled", "complete": "completed"}.get(decision)
    if status is None:
        raise ValueError("decision must be resume, cancel or complete")
    recover_once()
    now = now_ms()
    with connect("BEGIN IMMEDIATE") as conn:
        row = conn.execute("SELECT * FROM agent_tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            return None
        if row["interrupted_at"] is None or row["status"] != "blocked":
            raise ValueError("this task is not interrupted, or was already decided on")
        pending = status == "pending"
        conn.execute(
            "UPDATE agent_tasks SET status = ?, interrupted_at = ?, error = NULL, updated_at = ?,"
            " finished_at = ?, result = COALESCE(result, ?) WHERE id = ?",
            (
                status,
                row["interrupted_at"] if pending else None,
                now,
                None if pending else now,
                # The tasks of a plan that build on it read its result.
                USER_CONFIRMED if status == "completed" and row["run_id"] else None,
                task_id,
            ),
        )
        row = conn.execute("SELECT * FROM agent_tasks WHERE id = ?", (task_id,)).fetchone()
        return task_from_row(row)


# --- supervisor runs -----------------------------------------------------------------------------


def _reviews(row: sqlite3.Row) -> list[dict]:
    """The reviews so far. One that was under way when the plan ended never finished."""
    reviews = json.loads(row["reviews_json"])
    if row["status"] != "running":
        for review in reviews:
            if review.get("status") == "running":
                review["status"] = "stopped"
    return reviews


# How a plan's error starts when it stopped to hear from the user.
ASKS = "it asks the user: "


def run_from_row(row: sqlite3.Row) -> dict:
    asks = row["status"] == "interrupted" and (row["error"] or "").startswith(ASKS)
    return {
        "question": row["error"].removeprefix(ASKS) if asks else None,
        "id": row["id"],
        "sessionId": row["session_id"],
        "threadId": row["thread_id"],
        "projectId": row["project_id"],
        "goal": row["goal"],
        "status": row["status"],
        "config": json.loads(row["config_json"]),
        "review": json.loads(row["review_json"]) if row["review_json"] else None,
        "reviews": _reviews(row),
        "checks": json.loads(row["checks_json"]),
        "report": row["report"],
        "error": row["error"],
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
        "finishedAt": row["finished_at"],
    }


def create_run(run_id: str, scope: Scope, goal: str, config: dict, nodes: list[dict]) -> None:
    """A plan and its tasks. ``nodes``: key, agent, content and depends_on (keys of the same plan);
    none while the goal is still being split (set_run_tasks)."""
    recover_once()
    now = now_ms()
    with connect("BEGIN IMMEDIATE") as conn:
        conn.execute(
            "INSERT INTO agent_runs (id, session_id, thread_id, project_id, goal, status,"
            " config_json, server_id, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, 'running', ?, ?, ?, ?)",
            (
                run_id,
                scope.session_id,
                scope.thread_id,
                scope.project_id,
                clip(goal, 4000),
                json.dumps(config),
                server_id(),
                now,
                now,
            ),
        )
        _insert_run_tasks(conn, run_id, scope, nodes, now)
        conn.execute(
            "DELETE FROM agent_runs WHERE status != 'running' AND id NOT IN ("
            " SELECT id FROM agent_runs ORDER BY created_at DESC LIMIT ?)",
            (MAX_RUNS,),
        )


def set_run_tasks(run_id: str, scope: Scope, config: dict, nodes: list[dict]) -> None:
    """The tasks of a plan created before its goal was split."""
    now = now_ms()
    with connect("BEGIN IMMEDIATE") as conn:
        conn.execute(
            "UPDATE agent_runs SET config_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(config), now, run_id),
        )
        _insert_run_tasks(conn, run_id, scope, nodes, now)


def _insert_run_tasks(
    conn: sqlite3.Connection, run_id: str, scope: Scope, nodes: list[dict], now: int
) -> None:
    ids = {node["key"]: f"{run_id}-{node['key']}" for node in nodes}
    conn.executemany(
        "INSERT INTO agent_tasks (id, list_key, run_id, key, agent, session_id, thread_id,"
        " project_id, position, content, status, depends_on_json, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)",
        [
            (
                ids[node["key"]],
                f"run:{run_id}",
                run_id,
                node["key"],
                node["agent"],
                scope.session_id,
                scope.thread_id,
                scope.project_id,
                position,
                clip(node["content"]),
                json.dumps([ids[key] for key in node["depends_on"]]),
                now,
                now,
            )
            for position, node in enumerate(nodes)
        ],
    )


def discard_run(run_id: str) -> None:
    """Forget a plan that never got any task: nothing was done, and its trace says why."""
    with connect() as conn:
        conn.execute(
            "DELETE FROM agent_runs WHERE id = ?"
            " AND NOT EXISTS (SELECT 1 FROM agent_tasks WHERE run_id = ?)",
            (run_id, run_id),
        )


def save_run_reviews(run_id: str, reviews: list[dict]) -> None:
    """Every review of the plan so far, the one under way included."""
    from core.inference.agent_trace import redact
    with connect() as conn:
        conn.execute(
            "UPDATE agent_runs SET reviews_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(redact(reviews)), now_ms(), run_id),
        )


def save_run_checks(run_id: str, checks: dict) -> None:
    """The project's tests before and after the plan, and the comparison (project_checks.py)."""
    from core.inference.agent_trace import redact
    with connect() as conn:
        conn.execute(
            "UPDATE agent_runs SET checks_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(redact(checks)), now_ms(), run_id),
        )


def close_run(run_id: str) -> Optional[dict]:
    """The user gives an interrupted plan up: cancelled, and so is the task the restart cut off.
    None when there is no such plan; ValueError when it is not interrupted."""
    recover_once()
    now = now_ms()
    with connect("BEGIN IMMEDIATE") as conn:
        row = conn.execute("SELECT * FROM agent_runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        if row["status"] != "interrupted":
            raise ValueError("this plan is not interrupted")
        conn.execute(
            "UPDATE agent_runs SET status = 'cancelled', updated_at = ? WHERE id = ?", (now, run_id)
        )
        conn.execute(
            "UPDATE agent_tasks SET status = 'cancelled', interrupted_at = NULL, updated_at = ?,"
            " finished_at = ? WHERE run_id = ? AND status IN ('pending', 'blocked')",
            (now, now, run_id),
        )
    return get_run(run_id)


def thread_of_generation(run_id: Optional[str]) -> Optional[str]:
    """The chat a generation belongs to (chat_generation_runs, without its request)."""
    with connect() as conn:
        row = conn.execute(
            "SELECT thread_id FROM chat_generation_runs WHERE id = ?", (run_id,)
        ).fetchone()
    return row["thread_id"] if row else None


def running_chats() -> list[dict]:
    """The chats a reply is being written in, whatever model writes it, newest first."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT r.id, r.thread_id, r.created_at, t.title FROM chat_generation_runs r"
            " LEFT JOIN chat_threads t ON t.id = r.thread_id"
            " WHERE r.status IN ('queued', 'running', 'cancelling') ORDER BY r.created_at DESC"
        ).fetchall()
    return [
        {
            "runId": row["id"],
            "threadId": row["thread_id"],
            "title": row["title"],
            "createdAt": row["created_at"],
        }
        for row in rows
    ]


def overview() -> dict[str, int]:
    """What is going on and what waits for the user: plans under way, interrupted plans, and steps
    of a chat's own task list that a restart cut off."""
    recover_once()
    with connect() as conn:
        running, interrupted = conn.execute(
            "SELECT COALESCE(SUM(status = 'running'), 0), COALESCE(SUM(status = 'interrupted'), 0)"
            " FROM agent_runs"
        ).fetchone()
        (tasks,) = conn.execute(
            "SELECT COUNT(*) FROM agent_tasks WHERE interrupted_at IS NOT NULL"
            " AND status = 'blocked' AND archived_at IS NULL AND run_id IS NULL"
        ).fetchone()
    return {"running": running, "interruptedRuns": interrupted, "interruptedTasks": tasks}


def update_run_task(run_id: str, key: str, **changes: Any) -> None:
    """Columns of one plan task; text is masked and cut, ``history`` is a list."""
    now = now_ms()
    columns: dict[str, Any] = {"updated_at": now}
    for name, value in changes.items():
        if name == "history":
            columns["history_json"] = json.dumps(value)
        elif name in ("result", "error", "content"):
            columns[name] = clip(value)
        else:
            columns[name] = value
    status = changes.get("status")
    if status == "in_progress":
        columns.update(server_id = server_id(), started_at = now, interrupted_at = None, finished_at = None)
    elif status is not None:
        columns["server_id"] = None
        columns["finished_at"] = None if status == "pending" else now
    with connect() as conn:
        conn.execute(
            f"UPDATE agent_tasks SET {', '.join(f'{name} = ?' for name in columns)}"
            " WHERE run_id = ? AND key = ?",
            (*columns.values(), run_id, key),
        )


def add_run_task(run_id: str, scope: Scope, node: dict) -> None:
    """A task added to a running plan: a fix the review asked for, or another way to do the rest."""
    now = now_ms()
    with connect("BEGIN IMMEDIATE") as conn:
        conn.execute(
            "INSERT INTO agent_tasks (id, list_key, run_id, key, agent, session_id, thread_id,"
            " project_id, position, content, status, depends_on_json, created_at, updated_at)"
            " SELECT ?, ?, ?, ?, ?, ?, ?, ?, COALESCE(MAX(position), 0) + 1, ?, 'pending', ?, ?, ?"
            " FROM agent_tasks WHERE run_id = ?",
            (
                f"{run_id}-{node['key']}",
                f"run:{run_id}",
                run_id,
                node["key"],
                node["agent"],
                scope.session_id,
                scope.thread_id,
                scope.project_id,
                clip(node["content"]),
                json.dumps([f"{run_id}-{key}" for key in node.get("depends_on") or []]),
                now,
                now,
                run_id,
            ),
        )
        if node.get("files"):
            (config,) = conn.execute(
                "SELECT config_json FROM agent_runs WHERE id = ?", (run_id,)
            ).fetchone()
            config = json.loads(config)
            config.setdefault("files", {})[node["key"]] = node["files"]
            conn.execute(
                "UPDATE agent_runs SET config_json = ? WHERE id = ?", (json.dumps(config), run_id)
            )


def finish_run(
    run_id: str,
    status: str,
    *,
    report: Optional[str] = None,
    error: Optional[str] = None,
    review: Optional[dict] = None,
    verification: Optional[dict] = None,
) -> None:
    now = now_ms()
    with connect() as conn:
        conn.execute(
            "UPDATE agent_runs SET checks_json = json_set(checks_json, '$.verification', json(?)),"
            " status = ?, report = ?, error = ?, review_json = ?,"
            " server_id = NULL, updated_at = ?, finished_at = ? WHERE id = ?",
            (
                json.dumps(verification),
                status,
                clip(report, 4 * MAX_TEXT),
                clip(error),
                None if review is None else clip(json.dumps(review), 10**9),
                now,
                now,
                run_id,
            ),
        )


def claim_run(run_id: str, session_id: str) -> Optional[dict]:
    """Take a stopped run of this session over to continue it; None when it is not there. ValueError
    when a live server works on it or it already completed."""
    recover_once()
    now = now_ms()
    with connect("BEGIN IMMEDIATE") as conn:
        row = conn.execute(
            "SELECT * FROM agent_runs WHERE id = ? AND session_id = ?", (run_id, session_id)
        ).fetchone()
        if row is None:
            return None
        if row["status"] == "running":
            raise ValueError("it is still running")
        if row["status"] == "completed":
            raise ValueError("it already completed")
        conn.execute(
            # Why it stopped belongs to the stop, not to the run that goes on.
            "UPDATE agent_runs SET status = 'running', server_id = ?, updated_at = ?,"
            " finished_at = NULL, error = NULL WHERE id = ?",
            (server_id(), now, run_id),
        )
        errors = dict(
            conn.execute(
                "SELECT key, error FROM agent_tasks WHERE run_id = ?", (run_id,)
            ).fetchall()
        )
        # They wait for their turn again. One a server stop cut off stays marked until an agent takes
        # it up.
        conn.execute(
            "UPDATE agent_tasks SET status = 'pending', attempts = 0, error = NULL, server_id = NULL,"
            " finished_at = NULL, updated_at = ? WHERE run_id = ? AND status != 'completed'"
            " AND replaced = 0",
            (now, run_id),
        )
        # With what stopped each task: the next agent is told.
        return {**_run_with_tasks(conn, row), "errors": errors}


def _run_with_tasks(conn: sqlite3.Connection, row: sqlite3.Row) -> dict:
    tasks = conn.execute(
        "SELECT * FROM agent_tasks WHERE run_id = ? ORDER BY position", (row["id"],)
    ).fetchall()
    traces = conn.execute(
        "SELECT id FROM agent_traces WHERE run_id = ? ORDER BY created_at, rowid", (row["id"],)
    ).fetchall()
    title = conn.execute(
        "SELECT title FROM chat_threads WHERE id = ?", (row["thread_id"],)
    ).fetchone()
    return {
        **run_from_row(row),
        "tasks": [task_from_row(task) for task in tasks],
        # One per run and resume.
        "traceIds": [trace["id"] for trace in traces],
        "threadTitle": title["title"] if title else None,
    }


def observed_models(tasks: int = 400) -> dict[str, dict]:
    """How the models did in the plans' last tasks: attempts, how many of them finished the task, and the
    seconds one took. Counted from the records; a model that never worked is not in it."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT history_json FROM agent_tasks WHERE run_id IS NOT NULL AND history_json != '[]'"
            " ORDER BY updated_at DESC LIMIT ?",
            (tasks,),
        ).fetchall()
    found: dict[str, dict] = {}
    for (history,) in rows:
        for attempt in json.loads(history):
            # One that was stopped says nothing about the model.
            if not attempt.get("model") or attempt.get("status") in ("cancelled", "interrupted"):
                continue
            seen = found.setdefault(
                attempt["model"], {"attempts": 0, "finished": 0, "seconds": 0.0}
            )
            seen["attempts"] += 1
            seen["finished"] += attempt.get("status") == "completed"
            seen["seconds"] += (
                (attempt.get("finishedAt") or 0) - (attempt.get("startedAt") or 0)
            ) / 1000
    for seen in found.values():
        seen["seconds"] = round(seen["seconds"] / seen["attempts"], 1)
    return found


def get_run(run_id: str) -> Optional[dict]:
    recover_once()
    with connect() as conn:
        row = conn.execute("SELECT * FROM agent_runs WHERE id = ?", (run_id,)).fetchone()
        return None if row is None else _run_with_tasks(conn, row)


def stopped_run(session_id: str, thread_id: str) -> Optional[dict]:
    """The chat's latest plan, when it stopped before its end and has tasks left: its id, goal and
    the keys of those tasks. None while it runs, once it completed, or when a newer plan exists."""
    recover_once()
    with connect() as conn:
        row = conn.execute(
            "SELECT id, goal, status FROM agent_runs WHERE session_id = ? AND thread_id = ?"
            " ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (session_id, thread_id),
        ).fetchone()
        if row is None or row["status"] in ("running", "completed"):
            return None
        left = [
            key
            for (key,) in conn.execute(
                "SELECT key FROM agent_tasks WHERE run_id = ? AND replaced = 0"
                " AND status != 'completed' ORDER BY position",
                (row["id"],),
            )
        ]
    if not left:
        return None
    return {"id": row["id"], "goal": row["goal"] or "", "status": row["status"], "left": left}


def list_runs(thread_id: Optional[str] = None, limit: int = 50) -> list[dict]:
    """Newest first, without their tasks and reports: ``taskCounts`` has the tasks by status and
    ``reviewing`` says that a review is under way."""
    recover_once()
    with connect() as conn:
        rows = conn.execute(
            f"SELECT *, {_THREAD_TITLE.format('agent_runs')} FROM agent_runs"
            " WHERE (? IS NULL OR thread_id = ?) ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (thread_id, thread_id, max(1, min(limit, MAX_RUNS))),
        ).fetchall()
        counts: dict[str, dict[str, int]] = {row["id"]: {} for row in rows}
        for run_id, status, count in conn.execute(
            "SELECT run_id, status, COUNT(*) FROM agent_tasks WHERE run_id IS NOT NULL AND replaced = 0"
            " GROUP BY run_id, status"
        ).fetchall():
            if run_id in counts:
                counts[run_id][status] = count
    listed = []
    for row in rows:
        run = run_from_row(row)
        reviews = run.pop("reviews")
        run.pop("report")
        run["verification"] = run.pop("checks").get("verification")
        run["taskCounts"] = counts[row["id"]]
        run["reviewing"] = any(review["status"] == "running" for review in reviews)
        run["threadTitle"] = row["thread_title"]
        listed.append(run)
    return listed


# --- traces --------------------------------------------------------------------------------------


def trace_from_row(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "kind": row["kind"],
        "requestId": row["request_id"],
        "runId": row["run_id"],
        "sessionId": row["session_id"],
        "threadId": row["thread_id"],
        "projectId": row["project_id"],
        "model": row["model"],
        "status": row["status"],
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
        "finishedAt": row["finished_at"],
    }


def open_trace(
    trace_id: str,
    scope: Scope,
    *,
    kind: str,
    request_id: Optional[str],
    run_id: Optional[str],
    model: Optional[str],
) -> None:
    """Create the trace; one that exists (a later tool call of the same turn) is left as it is."""
    now = now_ms()
    with connect("BEGIN IMMEDIATE", TRACE_BUSY_SECONDS) as conn:
        added = conn.execute(
            "INSERT INTO agent_traces (id, kind, request_id, run_id, session_id, thread_id,"
            " project_id, model, status, server_id, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, ?, ?) ON CONFLICT(id) DO NOTHING",
            (
                trace_id,
                kind,
                request_id,
                run_id,
                scope.session_id,
                scope.thread_id,
                scope.project_id,
                clip(model, 300),
                server_id(),
                now,
                now,
            ),
        ).rowcount
        if added:
            conn.execute(
                "DELETE FROM agent_traces WHERE id NOT IN ("
                " SELECT id FROM agent_traces ORDER BY created_at DESC, rowid DESC LIMIT ?)",
                (MAX_TRACES,),
            )


def add_trace_event(trace_id: str, event: dict) -> None:
    """Append an event; past MAX_TRACE_EVENTS only the closing ones are kept."""
    now = now_ms()
    with connect("BEGIN IMMEDIATE", TRACE_BUSY_SECONDS) as conn:
        (last,) = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM agent_trace_events WHERE trace_id = ?", (trace_id,)
        ).fetchone()
        if last >= MAX_TRACE_EVENTS and not event.get("closing"):
            return
        conn.execute(
            "INSERT INTO agent_trace_events (trace_id, seq, at, kind, name, agent, task_id, status,"
            " duration_ms, data_json) SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?"
            " WHERE EXISTS (SELECT 1 FROM agent_traces WHERE id = ?)",
            (
                trace_id,
                last + 1,
                now,
                event["kind"],
                event.get("name"),
                event.get("agent"),
                event.get("task_id"),
                event.get("status"),
                event.get("duration_ms"),
                json.dumps(event.get("data") or {}, ensure_ascii = False),
                trace_id,
            ),
        )
        conn.execute("UPDATE agent_traces SET updated_at = ? WHERE id = ?", (now, trace_id))


def close_trace(trace_id: str, status: str) -> None:
    now = now_ms()
    with connect() as conn:
        conn.execute(
            "UPDATE agent_traces SET status = ?, server_id = NULL, updated_at = ?, finished_at = ?"
            " WHERE id = ?",
            (status, now, now, trace_id),
        )


def end_chat_trace(trace_id: str, status: str) -> None:
    """A chat turn's trace that is still running ends; anything else is left as it is."""
    if status not in RUN_STATUSES or status == "running":
        raise ValueError(f"not an end status: {status}")
    now = now_ms()
    with connect() as conn:
        conn.execute(
            "UPDATE agent_traces SET status = ?, server_id = NULL, updated_at = ?, finished_at = ?"
            " WHERE id = ? AND kind = 'chat' AND status = 'running'",
            (status, now, now, trace_id),
        )


def reopen_chat_trace(trace_id: str) -> None:
    """A chat turn's ended trace runs again: the same reply goes on."""
    now = now_ms()
    with connect() as conn:
        conn.execute(
            "UPDATE agent_traces SET status = 'running', server_id = ?, updated_at = ?,"
            " finished_at = NULL WHERE id = ? AND kind = 'chat' AND status != 'running'",
            (server_id(), now, trace_id),
        )


# A chat turn's trace ends with its generation, which has a record of its own.
_TRACE_SELECT = """
    SELECT t.*, (SELECT g.status FROM chat_generation_runs g
                 WHERE g.user_message_id = t.request_id AND t.kind = 'chat'
                 ORDER BY g.created_at DESC LIMIT 1) AS turn_status,
        (SELECT r.goal FROM agent_runs r WHERE r.id = t.run_id) AS goal,
        (SELECT c.title FROM chat_threads c WHERE c.id = t.thread_id) AS thread_title,
        (SELECT COUNT(*) FROM agent_trace_events e WHERE e.trace_id = t.id) AS event_count,
        (SELECT COUNT(*) FROM agent_trace_events e
         WHERE e.trace_id = t.id AND e.kind = 'tool' AND e.status = 'error') AS failed_tools
    FROM agent_traces t
"""


def _trace_with_turn(row: sqlite3.Row) -> dict:
    trace = trace_from_row(row)
    if trace["kind"] == "chat" and row["turn_status"]:
        trace["status"] = row["turn_status"]
    trace["goal"] = row["goal"]
    trace["threadTitle"] = row["thread_title"]
    trace["eventCount"] = row["event_count"]
    trace["failedTools"] = row["failed_tools"]
    return trace


def list_traces(thread_id: Optional[str] = None, limit: int = 50) -> list[dict]:
    recover_once()
    with connect() as conn:
        rows = conn.execute(
            f"{_TRACE_SELECT} WHERE (? IS NULL OR t.thread_id = ?)"
            " ORDER BY t.created_at DESC, t.rowid DESC LIMIT ?",
            (thread_id, thread_id, max(1, min(limit, MAX_TRACES))),
        ).fetchall()
        return [_trace_with_turn(row) for row in rows]


def get_trace(trace_id: str) -> Optional[dict]:
    recover_once()
    with connect() as conn:
        row = conn.execute(f"{_TRACE_SELECT} WHERE t.id = ?", (trace_id,)).fetchone()
        if row is None:
            return None
        events = conn.execute(
            "SELECT * FROM agent_trace_events WHERE trace_id = ? ORDER BY seq", (trace_id,)
        ).fetchall()
    return {
        **_trace_with_turn(row),
        "events": [
            {
                "seq": event["seq"],
                "at": event["at"],
                "kind": event["kind"],
                "name": event["name"],
                "agent": event["agent"],
                "taskId": event["task_id"],
                "status": event["status"],
                "durationMs": event["duration_ms"],
                "data": json.loads(event["data_json"]),
            }
            for event in events
        ],
    }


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


# --- benchmark results ---------------------------------------------------------------------------


def add_eval_result(
    suite_id: str, model: str, task: str, category: str, repeat: int, passed: bool, metrics: dict
) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO agent_eval_results (suite_id, model, task, category, repeat, passed,"
            " metrics_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (suite_id, model, task, category, repeat, int(passed), json.dumps(metrics), now_ms()),
        )


def add_eval_suite(suite_id: str, model: str, config: dict, not_executed: dict[str, str]) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO agent_eval_suites (id, model, config_json, not_executed_json, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (suite_id, model, json.dumps(config), json.dumps(not_executed), now_ms()),
        )


def eval_suites() -> list[dict]:
    """The benchmark runs, newest first: with which model and settings, and what could not be run."""
    with connect() as conn:
        rows = conn.execute("SELECT * FROM agent_eval_suites ORDER BY created_at DESC").fetchall()
    return [
        {
            "id": row["id"],
            "model": row["model"],
            "config": json.loads(row["config_json"]),
            "notExecuted": json.loads(row["not_executed_json"]),
            "createdAt": row["created_at"],
        }
        for row in rows
    ]


def eval_results(
    model: Optional[str] = None,
    suite_id: Optional[str] = None,
    task: Optional[str] = None,
) -> list[dict]:
    """Every stored result, oldest first."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM agent_eval_results WHERE (? IS NULL OR model = ?)"
            " AND (? IS NULL OR suite_id = ?) AND (? IS NULL OR task = ?) ORDER BY id",
            (model, model, suite_id, suite_id, task, task),
        ).fetchall()
    return [
        {
            "suiteId": row["suite_id"],
            "model": row["model"],
            "task": row["task"],
            "category": row["category"],
            "repeat": row["repeat"],
            "passed": bool(row["passed"]),
            "metrics": json.loads(row["metrics_json"]),
            "createdAt": row["created_at"],
        }
        for row in rows
    ]


# --- recovery ------------------------------------------------------------------------------------


def _dead_servers(conn: sqlite3.Connection, query: str) -> list[Optional[str]]:
    return [row[0] for row in conn.execute(query).fetchall() if not server_alive(row[0])]


def recover() -> dict[str, int]:
    """Mark what a server that no longer runs left in progress. Never runs or completes anything."""
    counts = {"runs": 0, "tasks": 0, "jobs": 0}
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
        for table, counted in (("agent_runs", True), ("agent_traces", False)):
            for dead in _dead_servers(
                conn, f"SELECT DISTINCT server_id FROM {table} WHERE status = 'running'"
            ):
                changed = conn.execute(
                    f"UPDATE {table} SET status = 'interrupted', server_id = NULL, finished_at = ?,"
                    " updated_at = ? WHERE status = 'running' AND server_id IS ?",
                    (now, now, dead),
                ).rowcount
                counts["runs"] += changed if counted else 0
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
