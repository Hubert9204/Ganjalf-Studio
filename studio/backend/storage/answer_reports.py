# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: answers a person reported as wrong, for whoever runs this installation.

One file each in the installation's own folder. Nothing is sent anywhere: a report holds only the question
and the answer the person chose to show, and what they wrote about it.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from utils.account_context import AccountContext
from utils.paths import storage_roots

KINDS = ("wrong", "source", "formula", "unit", "tool", "language", "other")
STATES = ("open", "fixed")
MOST_PER_ACCOUNT = 500
_LONGEST = {"question": 20_000, "answer": 60_000, "note": 4_000, "expected": 4_000, "model": 300}
_ID = re.compile(r"^[0-9a-f]{32}$")


class TooMany(Exception):
    pass


def _root() -> Path:
    return storage_roots.studio_root() / "answer-reports"


def _read(path: Path) -> Optional[dict]:
    try:
        found = json.loads(path.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) and found.get("id") == path.stem else None


def _write(report: dict) -> None:
    root = _root()
    root.mkdir(parents = True, exist_ok = True, mode = 0o700)
    descriptor, name = tempfile.mkstemp(dir = root, suffix = ".part")
    try:
        with os.fdopen(descriptor, "w", encoding = "utf-8") as handle:
            json.dump(report, handle, ensure_ascii = False, indent = 1)
        os.replace(name, root / f"{report['id']}.json")
    except BaseException:
        Path(name).unlink(missing_ok = True)
        raise


def listed(account: AccountContext) -> list[dict]:
    """The owner sees all of them, everyone else their own; newest first."""
    try:
        found = [_read(path) for path in _root().glob("*.json")]
    except OSError:
        return []
    mine = [r for r in found if r and (account.is_owner or r["account_id"] == account.account_id)]
    return sorted(mine, key = lambda r: r["created_at"], reverse = True)


def get(account: AccountContext, report_id: str) -> Optional[dict]:
    if not _ID.match(report_id):
        return None
    found = _read(_root() / f"{report_id}.json")
    if found and (account.is_owner or found["account_id"] == account.account_id):
        return found
    return None


def add(account: AccountContext, given: dict[str, Any], version: str) -> dict:
    if (
        len([r for r in listed(account) if r["account_id"] == account.account_id])
        >= MOST_PER_ACCOUNT
    ):
        raise TooMany
    report = {
        "id": uuid.uuid4().hex,
        "account_id": account.account_id,
        "username": account.username,
        "created_at": int(time.time()),
        "version": version,
        "state": "open",
        "kind": given["kind"],
        **{key: str(given.get(key) or "")[:most] for key, most in _LONGEST.items()},
    }
    _write(report)
    return report


def set_state(account: AccountContext, report_id: str, state: str) -> Optional[dict]:
    found = get(account, report_id)
    if found is None:
        return None
    found["state"] = state
    _write(found)
    return found


def set_case(account: AccountContext, report_id: str, case: dict) -> Optional[dict]:
    found = get(account, report_id)
    if found is None:
        return None
    found["case"] = case
    _write(found)
    return found


def remove(account: AccountContext, report_id: str) -> bool:
    found = get(account, report_id)
    if found is None:
        return False
    (_root() / f"{report_id}.json").unlink(missing_ok = True)
    return True
