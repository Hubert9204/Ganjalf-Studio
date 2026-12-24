# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: how busy the processor is, one measure for every thread.

psutil.cpu_percent(None) compares with the last call of the *same thread*. A web server answers each
request on another one, so the page said 1% while a model ran on eight cores: a thread's first call
has nothing to compare with and gives 0, and a later one averages since whenever that thread last
asked."""

from __future__ import annotations

import threading
import time
from typing import Optional

# Two readings closer than this say more about the moment than about the machine.
MIN_WINDOW_S = 1.0
# After a longer silence the average covers what nobody asked about: measure anew.
MAX_WINDOW_S = 30.0
_FRESH_S = 0.2

_lock = threading.Lock()
_last: Optional[tuple[float, float, float]] = None  # when, busy seconds, all seconds
_value: float = 0.0


def _times() -> tuple[float, float]:
    import psutil

    now = psutil.cpu_times()
    # As psutil counts: guest time is already in user time, waiting for a disk is idle.
    total = sum(now) - getattr(now, "guest", 0.0) - getattr(now, "guest_nice", 0.0)
    return total - now.idle - getattr(now, "iowait", 0.0), total


def percent() -> float:
    """The processor's use in percent since the last reading, at most one reading a second."""
    global _last, _value
    with _lock:
        now = time.monotonic()
        if _last is not None and now - _last[0] < MIN_WINDOW_S:
            return _value
        if _last is None or now - _last[0] > MAX_WINDOW_S:
            _last = (now, *_times())
            time.sleep(_FRESH_S)
            now = time.monotonic()
        busy, total = _times()
        spent = total - _last[2]
        _value = (
            round(max(0.0, min(100.0, 100 * (busy - _last[1]) / spent)), 1) if spent > 0 else 0.0
        )
        _last = (now, busy, total)
        return _value
