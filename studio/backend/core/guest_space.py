# SPDX-License-Identifier: AGPL-3.0-only

"""The last part of the disk belongs to the owner: when free space falls under it, the other accounts
cannot upload or run programs, and what they are running is stopped. The owner is never limited."""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time

from fastapi import HTTPException

logger = logging.getLogger(__name__)

_GB = 1024**3
_EVERY_S = 1.0
# What an account may not use while space is short: these write files.
WRITING = frozenset(
    {
        "terminal",
        "python",
        "edit_file",
        "generate_image",
        "generate_video",
        "generate_music",
        "engineering",
        "simulate_circuit",
        "simulate_digital",
        "build_firmware",
        "check_wiring",
        "check_kicad",
    }
)
MESSAGE = (
    "The computer that hosts Ganjalf is low on disk space, so files cannot be added and programs "
    "cannot run for now. Ask whoever hosts it to free some space."
)

_lock = threading.Lock()
_watched: dict[str, float] = {}
_watcher: threading.Thread | None = None


def reserve(total: int) -> int:
    """GANJALF_GUEST_RESERVE_GB, or 10 GB and never more than a tenth of the disk. 0 turns it off."""
    try:
        return max(0, int(float(os.environ["GANJALF_GUEST_RESERVE_GB"]) * _GB))
    except (KeyError, ValueError, OverflowError):
        return min(10 * _GB, total // 10)


def is_short() -> bool:
    from utils.paths.storage_roots import studio_root
    try:
        usage = shutil.disk_usage(studio_root())
    except OSError:
        return False
    return usage.free < reserve(usage.total)


def check_upload() -> None:
    """Refuses an upload of an account that is not the owner's while space is short."""
    from utils.account_context import is_owner_context
    if not is_owner_context() and is_short():
        raise HTTPException(status_code = 507, detail = MESSAGE)


def before_tool(name: str) -> str | None:
    """Why the tool may not run now, or None; from here on the account's work is watched."""
    from utils.account_context import current_account_id, is_owner_context

    if name not in WRITING or is_owner_context():
        return None
    if is_short():
        return f"Error: {MESSAGE} Tell the user; do not try again."
    _watch(current_account_id())
    return None


def _watch(account_id: str) -> None:
    global _watcher
    with _lock:
        _watched[account_id] = time.monotonic()
        if _watcher is None or not _watcher.is_alive():
            _watcher = threading.Thread(target = _run, name = "ganjalf-guest-space", daemon = True)
            _watcher.start()


def _run() -> None:
    global _watcher
    from core.inference.background_jobs import background_timeout
    while True:
        time.sleep(_EVERY_S)
        # A program left in the background can write long after the call that started it.
        longest = background_timeout() + 3600
        with _lock:
            now = time.monotonic()
            for account_id in [a for a, seen in _watched.items() if now - seen > longest]:
                del _watched[account_id]
            if not _watched:
                _watcher = None
                return
        try:
            stop_if_short()
        except Exception:  # noqa: BLE001 - the next round tries again
            logger.exception("Could not stop the work of an account while the disk is nearly full")


def stop_if_short() -> int:
    """Stops what the watched accounts run, when space is short; how many pieces of work there were."""
    if not is_short():
        return 0
    from core.inference import background_jobs
    from state import active_generations

    with _lock:
        accounts = list(_watched)
    stopped = 0
    for account_id in accounts:
        count = active_generations.cancel_all(account_id) + background_jobs.stop_account(account_id)
        if count:
            logger.warning(
                "The disk is nearly full: stopped %d piece(s) of work of account %s",
                count,
                account_id,
            )
        stopped += count
    return stopped
