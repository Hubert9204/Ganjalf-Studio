# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the user's devices, and the projects whose files are on one (core/devices).

All of it is in the account's own studio.db, so a device and what is on it belong to one account. A
device's key is kept encrypted (storage/credential_secrets.py)."""

from __future__ import annotations

import sqlite3
import time
from typing import Iterable, Optional

KEY_KIND = "ganjalf_device_key"


def now_ms() -> int:
    return int(time.time() * 1000)


def ensure_tables(conn: sqlite3.Connection) -> None:
    """Called by studio_db._ensure_schema."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS devices (
            id TEXT NOT NULL PRIMARY KEY,
            name TEXT NOT NULL,
            platform TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            last_seen_at INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS device_projects (
            project_id TEXT NOT NULL PRIMARY KEY,
            device_id TEXT NOT NULL,
            root_id TEXT NOT NULL,
            folder TEXT NOT NULL,
            shown_path TEXT NOT NULL,
            copy_identity TEXT,
            problem TEXT,
            synced_at INTEGER
        )
        """
    )
    # What both sides had when they last agreed: the difference to it says who changed what.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS device_files (
            project_id TEXT NOT NULL,
            path TEXT NOT NULL,
            sha TEXT NOT NULL,
            size INTEGER NOT NULL,
            runs INTEGER NOT NULL,
            PRIMARY KEY (project_id, path)
        ) WITHOUT ROWID
        """
    )
    # In the same transaction as the project: its copy here is deleted next, and an empty copy must
    # never be taken for deletions to carry out on the device.
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS device_project_deleted
        AFTER DELETE ON chat_projects
        BEGIN
            DELETE FROM device_files WHERE project_id = OLD.id;
            DELETE FROM device_projects WHERE project_id = OLD.id;
        END
        """
    )


def _connect(begin: Optional[str] = None):
    from storage.agent_work_db import connect
    return connect(begin)


# --- devices -------------------------------------------------------------------------------------


def device_from_row(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "name": row["name"],
        "platform": row["platform"],
        "createdAt": row["created_at"],
        "lastSeenAt": row["last_seen_at"],
    }


def add_device(device_id: str, name: str, platform: str, key: bytes) -> None:
    from storage.credential_secrets import upsert_secret
    upsert_secret(KEY_KIND, device_id, key.hex())
    with _connect() as conn:
        conn.execute(
            "INSERT INTO devices (id, name, platform, created_at) VALUES (?, ?, ?, ?)",
            (device_id, name, platform, now_ms()),
        )


def list_devices() -> list[dict]:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM devices ORDER BY created_at").fetchall()
    return [device_from_row(row) for row in rows]


def get_device(device_id: str) -> Optional[dict]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM devices WHERE id = ?", (device_id,)).fetchone()
    return device_from_row(row) if row is not None else None


def device_key(device_id: str) -> Optional[bytes]:
    """The key of a device that is still listed; a removed one has none."""
    from storage.credential_secrets import get_secret

    if get_device(device_id) is None:
        return None
    key = get_secret(KEY_KIND, device_id)
    return bytes.fromhex(key) if key else None


def rename_device(device_id: str, name: str) -> Optional[dict]:
    with _connect() as conn:
        conn.execute("UPDATE devices SET name = ? WHERE id = ?", (name, device_id))
    return get_device(device_id)


def seen_device(device_id: str, platform: Optional[str] = None) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE devices SET last_seen_at = ?, platform = COALESCE(?, platform) WHERE id = ?",
            (now_ms(), platform, device_id),
        )


def remove_device(device_id: str) -> bool:
    from storage.credential_secrets import delete_secret

    with _connect() as conn:
        gone = conn.execute("DELETE FROM devices WHERE id = ?", (device_id,)).rowcount > 0
    delete_secret(KEY_KIND, device_id)
    return gone


# --- projects ------------------------------------------------------------------------------------


def project_from_row(row: sqlite3.Row) -> dict:
    return {
        "projectId": row["project_id"],
        "deviceId": row["device_id"],
        "rootId": row["root_id"],
        "folder": row["folder"],
        "path": row["shown_path"],
        "copyIdentity": row["copy_identity"],
        "problem": row["problem"],
        "syncedAt": row["synced_at"],
    }


def place_project(
    project_id: str, device_id: str, root_id: str, folder: str, shown_path: str
) -> None:
    with _connect("BEGIN IMMEDIATE") as conn:
        conn.execute("DELETE FROM device_files WHERE project_id = ?", (project_id,))
        conn.execute(
            "INSERT OR REPLACE INTO device_projects (project_id, device_id, root_id, folder, shown_path)"
            " VALUES (?, ?, ?, ?, ?)",
            (project_id, device_id, root_id, folder, shown_path),
        )


def get_project(project_id: str) -> Optional[dict]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM device_projects WHERE project_id = ?", (project_id,)
        ).fetchone()
    return project_from_row(row) if row is not None else None


def list_projects(device_id: Optional[str] = None) -> list[dict]:
    where, values = ("WHERE device_id = ?", (device_id,)) if device_id else ("", ())
    with _connect() as conn:
        rows = conn.execute(f"SELECT * FROM device_projects {where}", values).fetchall()
    return [project_from_row(row) for row in rows]


def release_project(project_id: str) -> None:
    """The project's files are the server's again; nothing on the device or here is deleted."""
    with _connect("BEGIN IMMEDIATE") as conn:
        conn.execute("DELETE FROM device_files WHERE project_id = ?", (project_id,))
        conn.execute("DELETE FROM device_projects WHERE project_id = ?", (project_id,))


def note_project(project_id: str, **changes) -> None:
    """``problem``, ``synced_at``, ``copy_identity``."""
    columns = ", ".join(f"{name} = ?" for name in changes)
    with _connect() as conn:
        conn.execute(
            f"UPDATE device_projects SET {columns} WHERE project_id = ?",
            (*changes.values(), project_id),
        )


def files_of(project_id: str) -> dict[str, tuple]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT path, sha, size, runs FROM device_files WHERE project_id = ?", (project_id,)
        ).fetchall()
    return {row["path"]: (row["sha"], row["size"], row["runs"]) for row in rows}


def agree_on(project_id: str, changes: Iterable[tuple[str, Optional[tuple]]]) -> None:
    """Both sides have these files now; None is one that neither has."""
    changes = list(changes)
    with _connect("BEGIN IMMEDIATE") as conn:
        if not conn.execute(
            "SELECT 1 FROM device_projects WHERE project_id = ?", (project_id,)
        ).fetchone():
            return  # released meanwhile
        conn.executemany(
            "DELETE FROM device_files WHERE project_id = ? AND path = ?",
            [(project_id, path) for path, entry in changes if entry is None],
        )
        conn.executemany(
            "INSERT OR REPLACE INTO device_files (project_id, path, sha, size, runs)"
            " VALUES (?, ?, ?, ?, ?)",
            [(project_id, path, *entry) for path, entry in changes if entry is not None],
        )


def forget_agreement(project_id: str) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM device_files WHERE project_id = ?", (project_id,))
