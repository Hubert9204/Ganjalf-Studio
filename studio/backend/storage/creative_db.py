# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: which project folders are Creative Studio projects, and the files Ganjalf last saw there.

Kept in the database, not in the project folder, so that an agent cannot unmake a creative project
(and with it the protection of its originals) by editing or deleting creative.json.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Iterable, Optional


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS creative_projects (
            project_id TEXT NOT NULL PRIMARY KEY
                REFERENCES chat_projects(id) ON DELETE CASCADE,
            workdir TEXT NOT NULL,
            created_at INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS creative_snapshots (
            project_id TEXT NOT NULL REFERENCES creative_projects(project_id) ON DELETE CASCADE,
            path TEXT NOT NULL,
            size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            sha256 TEXT,
            PRIMARY KEY (project_id, path)
        )
        """
    )
    # What the user granted each creative app, and every change of it, so a grant can be checked later.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS creative_app_grants (
            app TEXT NOT NULL PRIMARY KEY,
            gpu INTEGER NOT NULL DEFAULT 0,
            outside_project TEXT NOT NULL DEFAULT '[]',
            updated_at INTEGER NOT NULL
        )
        """
    )
    # Where a creative project is on a desktop the bridge reaches: a device, one of its allowed folders.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS creative_desktop (
            project_id TEXT NOT NULL PRIMARY KEY REFERENCES creative_projects(project_id) ON DELETE CASCADE,
            device TEXT NOT NULL,
            root TEXT NOT NULL,
            folder TEXT NOT NULL DEFAULT '',
            updated_at INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS creative_app_grant_log (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            app TEXT NOT NULL,
            change TEXT NOT NULL,
            at INTEGER NOT NULL
        )
        """
    )
    # M5: how each kind of content is generated, and what it may cost. Here and not in creative.json,
    # so an agent cannot raise its own spending limit by editing the project.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS creative_generation_settings (
            scope TEXT NOT NULL PRIMARY KEY,
            data TEXT NOT NULL,
            updated_at INTEGER NOT NULL
        )
        """
    )
    # Every generation, local or remote: what it cost (and how that is known), how long it took and
    # what it used of the GPU. Month and project totals for the limits, timings for the estimates.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS creative_generations (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            route TEXT NOT NULL,
            provider TEXT,
            model TEXT NOT NULL,
            usd REAL NOT NULL DEFAULT 0,
            usd_source TEXT NOT NULL,
            seconds REAL,
            peak_mib INTEGER,
            asset_path TEXT,
            month TEXT NOT NULL,
            at INTEGER NOT NULL
        )
        """
    )
    # Human evidence is kept outside the editable project manifest. A new review
    # replaces the previous request and invalidates its evidence.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS creative_qc_reviews (
            project_id TEXT NOT NULL PRIMARY KEY
                REFERENCES creative_projects(project_id) ON DELETE CASCADE,
            token TEXT NOT NULL,
            candidate TEXT NOT NULL,
            evidence TEXT,
            decided_at INTEGER
        )
        """
    )
    # Owner permission to use a saved/clone voice in this project's exact recorded takes.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS creative_voice_consents (
            project_id TEXT NOT NULL REFERENCES creative_projects(project_id) ON DELETE CASCADE,
            scope TEXT NOT NULL,
            decided_at INTEGER NOT NULL,
            PRIMARY KEY (project_id, scope)
        )
        """
    )
    # Every voice line generated here, and the saved voice it was made with. creative.json says the
    # same, but an agent can edit that file: consent is asked on what is written here.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS creative_voice_takes (
            project_id TEXT NOT NULL REFERENCES creative_projects(project_id) ON DELETE CASCADE,
            sha256 TEXT NOT NULL,
            path TEXT NOT NULL,
            selection TEXT NOT NULL,
            model TEXT NOT NULL,
            at INTEGER NOT NULL,
            PRIMARY KEY (project_id, sha256, path)
        )
        """
    )
    # What a gate of the pipeline rests on (the user's approval, quality control's certificate).
    # creative.json only tells it: an agent can edit that file, it cannot write here.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS creative_seals (
            project_id TEXT NOT NULL REFERENCES creative_projects(project_id) ON DELETE CASCADE,
            kind TEXT NOT NULL,
            digest TEXT NOT NULL,
            at INTEGER NOT NULL,
            PRIMARY KEY (project_id, kind)
        )
        """
    )
    # A cost over the limit waits here for the user; an agent can only ask, never answer.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS creative_cost_confirmations (
            id TEXT NOT NULL PRIMARY KEY,
            project_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            provider TEXT,
            model TEXT NOT NULL,
            estimate_usd REAL,
            reason TEXT NOT NULL,
            request TEXT NOT NULL,
            state TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            decided_at INTEGER
        )
        """
    )


def _connect(begin: Optional[str] = None):
    from . import agent_work_db
    return agent_work_db.connect(begin)


def _now() -> int:
    from . import agent_work_db
    return agent_work_db.now_ms()


def register(project_id: str, workdir: str) -> None:
    with _connect("BEGIN IMMEDIATE") as conn:
        conn.execute(
            "INSERT INTO creative_projects (project_id, workdir, created_at) VALUES (?, ?, ?) "
            "ON CONFLICT(project_id) DO UPDATE SET workdir = excluded.workdir",
            (project_id, workdir, _now()),
        )


def get(project_id: str) -> Optional[dict]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT project_id, workdir, created_at FROM creative_projects WHERE project_id = ?",
            (project_id,),
        ).fetchone()
    return None if row is None else {"projectId": row[0], "workdir": row[1], "createdAt": row[2]}


def project_for_workdir(workdir: str) -> Optional[str]:
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT project_id FROM creative_projects WHERE workdir = ?", (workdir,)
            ).fetchone()
    except sqlite3.OperationalError:
        return None
    return row[0] if row else None


def workdirs() -> list[str]:
    """Every creative project's folder (realpath at registration)."""
    try:
        with _connect() as conn:
            rows = conn.execute("SELECT workdir FROM creative_projects").fetchall()
    except sqlite3.OperationalError:
        return []
    return [row[0] for row in rows]


def snapshot(project_id: str) -> dict[str, tuple[int, int, Optional[str]]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT path, size, mtime_ns, sha256 FROM creative_snapshots WHERE project_id = ?",
            (project_id,),
        ).fetchall()
    return {row[0]: (row[1], row[2], row[3]) for row in rows}


def save_snapshot(
    project_id: str,
    files: Iterable[tuple[str, int, int, Optional[str]]],
    *,
    replace: bool = True,
) -> None:
    """``replace``: the snapshot becomes exactly these files; otherwise only these rows change."""
    with _connect("BEGIN IMMEDIATE") as conn:
        if replace:
            conn.execute("DELETE FROM creative_snapshots WHERE project_id = ?", (project_id,))
        conn.executemany(
            "INSERT INTO creative_snapshots (project_id, path, size, mtime_ns, sha256) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT(project_id, path) DO UPDATE SET "
            "size = excluded.size, mtime_ns = excluded.mtime_ns, sha256 = excluded.sha256",
            [(project_id, *row) for row in files],
        )


def forget_snapshot_paths(project_id: str, paths: Iterable[str]) -> None:
    with _connect("BEGIN IMMEDIATE") as conn:
        conn.executemany(
            "DELETE FROM creative_snapshots WHERE project_id = ? AND path = ?",
            [(project_id, path) for path in paths],
        )


def grants(app: str) -> dict:
    """What the user granted ``app``: off unless granted."""
    import json

    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT gpu, outside_project, updated_at FROM creative_app_grants WHERE app = ?",
                (app,),
            ).fetchone()
    except sqlite3.OperationalError:
        row = None
    if row is None:
        return {"app": app, "gpu": False, "outsideProject": [], "updatedAt": None}
    return {
        "app": app,
        "gpu": bool(row[0]),
        "outsideProject": json.loads(row[1] or "[]"),
        "updatedAt": row[2],
    }


def set_grants(
    app: str,
    *,
    gpu: Optional[bool] = None,
    outside_project: Optional[list[str]] = None,
) -> dict:
    import json

    current = grants(app)
    gpu_now = current["gpu"] if gpu is None else bool(gpu)
    outside_now = current["outsideProject"] if outside_project is None else list(outside_project)
    stamp = _now()
    with _connect("BEGIN IMMEDIATE") as conn:
        conn.execute(
            "INSERT INTO creative_app_grants (app, gpu, outside_project, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(app) DO UPDATE SET gpu = excluded.gpu, outside_project = excluded.outside_project, "
            "updated_at = excluded.updated_at",
            (app, int(gpu_now), json.dumps(outside_now), stamp),
        )
        change = {"gpu": gpu_now, "outsideProject": outside_now}
        conn.execute(
            "INSERT INTO creative_app_grant_log (app, change, at) VALUES (?, ?, ?)",
            (app, json.dumps(change), stamp),
        )
    return grants(app)


def grant_log(app: str, limit: int = 50) -> list[dict]:
    import json
    with _connect() as conn:
        rows = conn.execute(
            "SELECT change, at FROM creative_app_grant_log WHERE app = ? ORDER BY seq DESC LIMIT ?",
            (app, limit),
        ).fetchall()
    return [{**json.loads(row[0]), "at": row[1]} for row in rows]


def desktop(project_id: str) -> Optional[dict]:
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT device, root, folder, updated_at FROM creative_desktop WHERE project_id = ?",
                (project_id,),
            ).fetchone()
    except sqlite3.OperationalError:
        return None
    return (
        None
        if row is None
        else {"device": row[0], "root": row[1], "folder": row[2], "updatedAt": row[3]}
    )


def set_desktop(
    project_id: str,
    device: Optional[str],
    root: str = "",
    folder: str = "",
) -> Optional[dict]:
    with _connect("BEGIN IMMEDIATE") as conn:
        if device is None:
            conn.execute("DELETE FROM creative_desktop WHERE project_id = ?", (project_id,))
        else:
            conn.execute(
                "INSERT INTO creative_desktop (project_id, device, root, folder, updated_at) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(project_id) DO UPDATE SET device = excluded.device, root = excluded.root, "
                "folder = excluded.folder, updated_at = excluded.updated_at",
                (project_id, device, root, folder, _now()),
            )
    return desktop(project_id)


# --- M5: generation settings, the ledger and cost confirmations --------------------------------------


def generation_settings(scope: str) -> Optional[dict]:
    import json
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT data FROM creative_generation_settings WHERE scope = ?", (scope,)
            ).fetchone()
    except sqlite3.OperationalError:
        return None
    return json.loads(row[0]) if row else None


def set_generation_settings(scope: str, data: Optional[dict]) -> None:
    import json
    with _connect("BEGIN IMMEDIATE") as conn:
        if data is None:
            conn.execute("DELETE FROM creative_generation_settings WHERE scope = ?", (scope,))
        else:
            conn.execute(
                "INSERT INTO creative_generation_settings (scope, data, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(scope) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at",
                (scope, json.dumps(data, sort_keys = True), _now()),
            )


def record_generation(entry: dict) -> int:
    fields = (
        "project_id",
        "kind",
        "route",
        "provider",
        "model",
        "usd",
        "usd_source",
        "seconds",
        "peak_mib",
        "asset_path",
        "month",
        "at",
    )
    with _connect("BEGIN IMMEDIATE") as conn:
        cur = conn.execute(
            f"INSERT INTO creative_generations ({', '.join(fields)}) VALUES ({', '.join('?' * len(fields))})",
            tuple(entry.get(f) for f in fields),
        )
        return int(cur.lastrowid)


def spent_usd(*, project_id: Optional[str] = None, month: Optional[str] = None) -> float:
    where, args = ["route = 'remote'"], []
    if project_id is not None:
        where.append("project_id = ?")
        args.append(project_id)
    if month is not None:
        where.append("month = ?")
        args.append(month)
    try:
        with _connect() as conn:
            row = conn.execute(
                f"SELECT COALESCE(SUM(usd), 0) FROM creative_generations WHERE {' AND '.join(where)}",
                args,
            ).fetchone()
    except sqlite3.OperationalError:
        return 0.0
    return float(row[0] or 0.0)


def generations(
    *,
    kind: Optional[str] = None,
    model: Optional[str] = None,
    route: Optional[str] = None,
    project_id: Optional[str] = None,
    limit: int = 50,
) -> list[dict]:
    where, args = [], []
    for name, value in (
        ("kind", kind),
        ("model", model),
        ("route", route),
        ("project_id", project_id),
    ):
        if value is not None:
            where.append(f"{name} = ?")
            args.append(value)
    sql = (
        "SELECT seq, project_id, kind, route, provider, model, usd, usd_source, seconds, peak_mib, "
        "asset_path, month, at FROM creative_generations"
    )
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY seq DESC LIMIT ?"
    try:
        with _connect() as conn:
            rows = conn.execute(sql, (*args, limit)).fetchall()
    except sqlite3.OperationalError:
        return []
    keys = (
        "seq",
        "project_id",
        "kind",
        "route",
        "provider",
        "model",
        "usd",
        "usd_source",
        "seconds",
        "peak_mib",
        "asset_path",
        "month",
        "at",
    )
    return [dict(zip(keys, row)) for row in rows]


def add_confirmation(entry: dict) -> None:
    import json
    with _connect("BEGIN IMMEDIATE") as conn:
        conn.execute(
            "INSERT INTO creative_cost_confirmations (id, project_id, kind, provider, model, estimate_usd, "
            "reason, request, state, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)",
            (
                entry["id"],
                entry["project_id"],
                entry["kind"],
                entry.get("provider"),
                entry["model"],
                entry.get("estimate_usd"),
                entry["reason"],
                json.dumps(entry["request"], sort_keys = True),
                _now(),
            ),
        )


def confirmations(*, project_id: Optional[str] = None, state: Optional[str] = None) -> list[dict]:
    import json

    where, args = [], []
    if project_id is not None:
        where.append("project_id = ?")
        args.append(project_id)
    if state is not None:
        where.append("state = ?")
        args.append(state)
    sql = (
        "SELECT id, project_id, kind, provider, model, estimate_usd, reason, request, state, created_at, "
        "decided_at FROM creative_cost_confirmations"
    )
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY created_at DESC LIMIT 200"
    try:
        with _connect() as conn:
            rows = conn.execute(sql, args).fetchall()
    except sqlite3.OperationalError:
        return []
    keys = (
        "id",
        "projectId",
        "kind",
        "provider",
        "model",
        "estimateUsd",
        "reason",
        "request",
        "state",
        "createdAt",
        "decidedAt",
    )
    out = []
    for row in rows:
        item = dict(zip(keys, row))
        item["request"] = json.loads(item["request"])
        out.append(item)
    return out


def decide_confirmation(
    confirmation_id: str,
    state: str,
    *,
    expect: str = "pending",
) -> bool:
    """Move a confirmation from ``expect`` to ``state``; False when it was not in ``expect``."""
    with _connect("BEGIN IMMEDIATE") as conn:
        cur = conn.execute(
            "UPDATE creative_cost_confirmations SET state = ?, decided_at = ? WHERE id = ? AND state = ?",
            (state, _now(), confirmation_id, expect),
        )
        return cur.rowcount == 1


def qc_review(project_id: str) -> Optional[dict]:
    import json

    with _connect() as conn:
        row = conn.execute(
            "SELECT token, candidate, evidence, decided_at FROM creative_qc_reviews WHERE project_id = ?",
            (project_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "token": row[0],
        **json.loads(row[1]),
        "evidence": json.loads(row[2]) if row[2] else None,
        "decided_at": row[3],
    }


def set_qc_review(project_id: str, token: str, candidate: dict) -> None:
    import json
    with _connect("BEGIN IMMEDIATE") as conn:
        conn.execute(
            "INSERT INTO creative_qc_reviews (project_id, token, candidate) VALUES (?, ?, ?) "
            "ON CONFLICT(project_id) DO UPDATE SET token = excluded.token, candidate = excluded.candidate, "
            "evidence = NULL, decided_at = NULL",
            (project_id, token, json.dumps(candidate, ensure_ascii = False)),
        )


def clear_qc_review(project_id: str) -> None:
    with _connect("BEGIN IMMEDIATE") as conn:
        conn.execute("DELETE FROM creative_qc_reviews WHERE project_id = ?", (project_id,))


def attest_qc_review(project_id: str, token: str, evidence: dict) -> bool:
    import json
    with _connect("BEGIN IMMEDIATE") as conn:
        result = conn.execute(
            "UPDATE creative_qc_reviews SET evidence = ?, decided_at = ? "
            "WHERE project_id = ? AND token = ? AND evidence IS NULL",
            (json.dumps(evidence, ensure_ascii = False), _now(), project_id, token),
        )
        return result.rowcount == 1


def voice_consent(project_id: str, scope: str) -> Optional[int]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT decided_at FROM creative_voice_consents WHERE project_id = ? AND scope = ?",
            (project_id, scope),
        ).fetchone()
    return row[0] if row else None


def record_voice_consent(project_id: str, scope: str) -> int:
    with _connect("BEGIN IMMEDIATE") as conn:
        conn.execute(
            "INSERT OR IGNORE INTO creative_voice_consents (project_id, scope, decided_at) VALUES (?, ?, ?)",
            (project_id, scope, _now()),
        )
        return conn.execute(
            "SELECT decided_at FROM creative_voice_consents WHERE project_id = ? AND scope = ?",
            (project_id, scope),
        ).fetchone()[0]


def is_saved_voice(selection: object) -> bool:
    """Whether a voice asked of a local model is one the user recorded: by name, or by its id."""
    return isinstance(selection, str) and bool(
        selection.startswith("saved:") or re.fullmatch(r"[a-f0-9]{32}", selection)
    )


def record_voice_take(project_id: str, sha256: str, path: str, selection: str, model: str) -> None:
    """``selection``: the saved voice asked for, empty for a voice that is nobody's recording."""
    with _connect("BEGIN IMMEDIATE") as conn:
        conn.execute(
            "INSERT OR REPLACE INTO creative_voice_takes (project_id, sha256, path, selection, model, at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (project_id, sha256, path, selection, model, _now()),
        )


def voice_takes(project_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT sha256, path, selection, model FROM creative_voice_takes WHERE project_id = ?",
            (project_id,),
        ).fetchall()
    return [dict(zip(("sha256", "path", "selection", "model"), row)) for row in rows]


def set_seal(project_id: str, kind: str, digest: str) -> None:
    with _connect("BEGIN IMMEDIATE") as conn:
        conn.execute(
            "INSERT INTO creative_seals (project_id, kind, digest, at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(project_id, kind) DO UPDATE SET digest = excluded.digest, at = excluded.at",
            (project_id, kind, digest, _now()),
        )


def seal_digest(project_id: str, kind: str) -> Optional[str]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT digest FROM creative_seals WHERE project_id = ? AND kind = ?",
            (project_id, kind),
        ).fetchone()
    return row[0] if row else None


def clear_seals(project_id: str, *kinds: str) -> None:
    with _connect("BEGIN IMMEDIATE") as conn:
        for kind in kinds:
            conn.execute(
                "DELETE FROM creative_seals WHERE project_id = ? AND kind = ?", (project_id, kind)
            )
