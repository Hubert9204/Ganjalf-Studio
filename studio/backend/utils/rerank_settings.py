# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: whether search results are put in order by a second model (core.rag.rerank). One model serves every
account, so the choice is the owner's and is read from the owner's store whoever searches."""

from __future__ import annotations

import threading
import time

from utils.account_context import OWNER, bind_account, reset_account

SETTING_KEY = "rag_rerank"
_TTL_SECONDS = 2.0
_lock = threading.Lock()
_cached: list[tuple[float, bool]] = []


def rerank_enabled() -> bool:
    """On unless the owner turned it off: without its model on the disk it does nothing."""
    with _lock:
        if _cached and time.monotonic() - _cached[0][0] < _TTL_SECONDS:
            return _cached[0][1]
    token = bind_account(OWNER)
    try:
        from storage.studio_db import get_app_setting
        value = get_app_setting(SETTING_KEY, None) is not False
    except Exception:  # noqa: BLE001 - the store cannot be read: as it is by default
        value = True
    finally:
        reset_account(token)
    with _lock:
        _cached[:] = [(time.monotonic(), value)]
    return value


def set_rerank_enabled(enabled: bool) -> None:
    from storage.studio_db import upsert_app_settings
    token = bind_account(OWNER)
    try:
        upsert_app_settings({SETTING_KEY: bool(enabled)})
    finally:
        reset_account(token)
        with _lock:
            _cached.clear()
