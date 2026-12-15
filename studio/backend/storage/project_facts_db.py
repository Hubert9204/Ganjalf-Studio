# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: what is known about a project, one entry at a time, with how sure it is and where it comes
from. Beside MEMORY.md (core/inference/project_memory.py), which is the chat's own free notes: these
entries are written by plans and by the user, and each agent gets only those its task is about.

How sure an entry is is never raised by the model: ``confirmed`` is the user or a test that ran,
``deduced`` is what two separate plans found out, ``provisional`` what worked once, ``unverified`` what
an agent said. ``superseded`` ones are kept to be seen and given to nobody.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from typing import Any, Optional

KINDS = ("project", "decision", "convention", "pitfall", "solution", "preference", "strategy")
STATES = ("confirmed", "deduced", "provisional", "unverified", "superseded")
# A solution's parts, in the order they are told.
DETAILS = ("problem", "cause", "procedure", "solution", "verification", "context")
MAX_TEXT = 1200
MAX_PER_PROJECT = 400
SAME = 0.75


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS project_facts (
            id TEXT NOT NULL PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES chat_projects(id) ON DELETE CASCADE,
            kind TEXT NOT NULL,
            state TEXT NOT NULL,
            text TEXT NOT NULL,
            details_json TEXT NOT NULL DEFAULT '{}',
            files_json TEXT NOT NULL DEFAULT '[]',
            source TEXT NOT NULL,
            runs_json TEXT NOT NULL DEFAULT '[]',
            superseded_by TEXT,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_project_facts ON project_facts(project_id, updated_at)"
    )


def _connect(begin: Optional[str] = None):
    from . import agent_work_db
    return agent_work_db.connect(begin)


def _now() -> int:
    from . import agent_work_db
    return agent_work_db.now_ms()


def _clean(text: Any) -> str:
    """Without credentials, on one line each, cut."""
    from core.inference.agent_trace import redact

    lines = [" ".join(line.split()) for line in str(redact(str(text or ""))).splitlines()]
    return "\n".join(line for line in lines if line)[:MAX_TEXT]


_WORD = re.compile(r"[^\W_]{2,}", re.UNICODE)


def words(text: str) -> set[str]:
    """Also the parts of names: parse_order and parseOrder both are about an order."""
    parted = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return {word.lower() for word in _WORD.findall(parted)}


def same(one: str, two: str) -> bool:
    """Whether two entries say the same. Their numbers have to agree: port 8000 is not port 9000."""
    a, b = words(one), words(two)
    if not a or not b or re.findall(r"\d+", one) != re.findall(r"\d+", two):
        return False
    return len(a & b) / len(a | b) >= SAME


# Words that name no subject: two entries that share only these are about different things.
_FILLER = frozenset(
    "the and for with that this from not are was has have can use all any be is it to of on or as by an "
    "if in at we our you your they them their should must always never only also each every one "
    "il lo la le gli un una di da in con per che non del della dei nel sono sia va vanno devono deve "
    "sempre mai solo ogni anche se si ci ne".split()
)
CONFLICT_SHARE = 0.5


def may_conflict(one: dict, two: dict) -> bool:
    """Ganjalf (QA O-008): two entries of the same kind about the same subject that do not say the same,
    such as "docstrings in French" and "docstrings in English". Only a hint for the user to settle."""
    if one["id"] == two["id"] or one["kind"] != two["kind"] or same(one["text"], two["text"]):
        return False
    a, b = words(one["text"]) - _FILLER, words(two["text"]) - _FILLER
    shared = a & b
    # A short entry ("docstrings in French") has one word for its subject; a longer one needs two.
    enough = 1 if min(len(a), len(b)) <= 2 else 2
    return len(shared) >= enough and len(shared) / max(1, min(len(a), len(b))) >= CONFLICT_SHARE


def with_conflicts(facts: list[dict]) -> list[dict]:
    """Each entry with ``conflictsWith``: the other confirmed entries it may contradict."""
    sure = [fact for fact in facts if fact["state"] == "confirmed"]
    return [
        {
            **fact,
            "conflictsWith": [
                other["id"]
                for other in sure
                if fact["state"] == "confirmed" and may_conflict(fact, other)
            ],
        }
        for fact in facts
    ]


def from_row(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "projectId": row["project_id"],
        "kind": row["kind"],
        "state": row["state"],
        "text": row["text"],
        "details": json.loads(row["details_json"]),
        "files": json.loads(row["files_json"]),
        "source": row["source"],
        "runIds": json.loads(row["runs_json"]),
        "supersededBy": row["superseded_by"],
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
    }


def list_facts(project_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM project_facts WHERE project_id = ? ORDER BY updated_at DESC, rowid DESC",
            (project_id,),
        ).fetchall()
    return [from_row(row) for row in rows]


def get_fact(fact_id: str) -> Optional[dict]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM project_facts WHERE id = ?", (fact_id,)).fetchone()
    return None if row is None else from_row(row)


def add_fact(
    project_id: str,
    kind: str,
    text: str,
    *,
    state: str = "unverified",
    details: Optional[dict] = None,
    files: Optional[list[str]] = None,
    source: str = "agent",
    run_id: Optional[str] = None,
) -> Optional[dict]:
    """The entry, or the one that says the same already; None when there is nothing to keep (no text, or
    the project is gone). A second plan that finds the same makes it ``deduced``. A solution takes the
    place of the last one for the same problem."""
    if kind not in KINDS or state not in STATES:
        raise ValueError(f"no such kind or state: {kind}, {state}")
    text = _clean(text)
    details = {
        key: _clean(value) for key, value in (details or {}).items() if key in DETAILS and value
    }
    if not text:
        return None
    now = _now()
    with _connect("BEGIN IMMEDIATE") as conn:
        if not conn.execute("SELECT 1 FROM chat_projects WHERE id = ?", (project_id,)).fetchone():
            return None
        known = [
            from_row(row)
            for row in conn.execute(
                "SELECT * FROM project_facts WHERE project_id = ? AND state != 'superseded'",
                (project_id,),
            ).fetchall()
        ]
        new_id = uuid.uuid4().hex[:12]
        for old in known:
            if old["kind"] != kind or not same(old["text"], text):
                continue
            if kind == "solution" and source != "user" and old["source"] != "user":
                conn.execute(
                    "UPDATE project_facts SET state = 'superseded', superseded_by = ?, updated_at = ?"
                    " WHERE id = ?",
                    (new_id, now, old["id"]),
                )
                continue
            runs = old["runIds"]
            if run_id and run_id not in runs:
                runs.append(run_id)
            better = min(old["state"], state, key = STATES.index)
            if len(runs) > 1:
                better = min(better, "deduced", key = STATES.index)
            conn.execute(
                "UPDATE project_facts SET state = ?, runs_json = ?, updated_at = ? WHERE id = ?",
                (better, json.dumps(runs[-20:]), now, old["id"]),
            )
            return {**old, "state": better, "runIds": runs, "updatedAt": now}
        conn.execute(
            "INSERT INTO project_facts (id, project_id, kind, state, text, details_json, files_json,"
            " source, runs_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                new_id,
                project_id,
                kind,
                state,
                text,
                json.dumps(details),
                json.dumps([str(f)[:400] for f in files or []][:20]),
                source,
                json.dumps([run_id] if run_id else []),
                now,
                now,
            ),
        )
        # The oldest of the least sure make room; what the user wrote or confirmed stays.
        conn.execute(
            "DELETE FROM project_facts WHERE id IN (SELECT id FROM project_facts WHERE project_id = ?"
            " AND source != 'user' AND state != 'confirmed'"
            " ORDER BY state = 'superseded' DESC, state = 'unverified' DESC, updated_at"
            " LIMIT MAX(0, (SELECT COUNT(*) FROM project_facts WHERE project_id = ?) - ?))",
            (project_id, project_id, MAX_PER_PROJECT),
        )
        row = conn.execute("SELECT * FROM project_facts WHERE id = ?", (new_id,)).fetchone()
    return None if row is None else from_row(row)


def change_fact(
    fact_id: str,
    *,
    text: Optional[str] = None,
    kind: Optional[str] = None,
    state: Optional[str] = None,
) -> Optional[dict]:
    """The user's word on an entry. One they rewrote is theirs, and confirmed unless they say otherwise."""
    changes: dict[str, Any] = {"updated_at": _now()}
    if kind is not None:
        if kind not in KINDS:
            raise ValueError(f"no such kind: {kind}")
        changes["kind"] = kind
    if text is not None:
        if not (cleaned := _clean(text)):
            raise ValueError("the entry has no text")
        changes.update(text = cleaned, source = "user", state = "confirmed", superseded_by = None)
    if state is not None:
        if state not in STATES:
            raise ValueError(f"no such state: {state}")
        changes["state"] = state
        if state != "superseded":
            changes["superseded_by"] = None
    with _connect() as conn:
        conn.execute(
            f"UPDATE project_facts SET {', '.join(f'{name} = ?' for name in changes)} WHERE id = ?",
            (*changes.values(), fact_id),
        )
    return get_fact(fact_id)


def delete_fact(fact_id: str) -> bool:
    with _connect() as conn:
        return conn.execute("DELETE FROM project_facts WHERE id = ?", (fact_id,)).rowcount > 0
