# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: one task at a time on an app's project file; the next waits its turn instead of racing.

Two agents opening the same .fcproj at once would each save their own copy over the other's. The key is
the project file's real path, so two spellings of it share one lock. Waiting is first come, first served.
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from typing import Iterator


class LockTimeout(RuntimeError):
    pass


_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}
_waiting: dict[str, int] = {}


def key_of(path: str) -> str:
    return os.path.normcase(os.path.realpath(path))


def waiting(path: str) -> int:
    with _guard:
        return _waiting.get(key_of(path), 0)


@contextmanager
def hold(path: str, timeout: float = 1800.0) -> Iterator[float]:
    """Hold the lock of ``path``; yields how many seconds this call waited for it."""
    key = key_of(path)
    with _guard:
        lock = _locks.setdefault(key, threading.Lock())
        _waiting[key] = _waiting.get(key, 0) + 1
    started = time.monotonic()
    try:
        if not lock.acquire(timeout = timeout):
            raise LockTimeout(
                f"{os.path.basename(path)} stayed busy with another task for {int(timeout)} s"
            )
    finally:
        with _guard:
            _waiting[key] -= 1
    try:
        yield time.monotonic() - started
    finally:
        lock.release()
