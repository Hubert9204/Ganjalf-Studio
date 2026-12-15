# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: which project folders are Creative Studio projects, and the files Ganjalf last saw there.

Kept in the database, not in the project folder, so that an agent cannot unmake a creative project
(and with it the protection of its originals) by editing or deleting creative.json.
"""

from __future__ import annotations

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
