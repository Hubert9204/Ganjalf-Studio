# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: several applications installed with one request, one after the other.

The queue is the server's, so it goes on when the page is closed. One that fails does not stop the others: its
reason is kept and shown. Every installer is the one a single install uses, with its own pinned version and checks."""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

from . import install, registry

logger = logging.getLogger(__name__)

KIT, PACK = "gamekit", "gamekit-real"
OWN = ("build123d", "platformio", KIT, PACK)
_POLL_SECONDS = 1.0

_lock = threading.Lock()
_waiting: list[str] = []
_done: list[str] = []
_failed: dict[str, str] = {}
_now: Optional[str] = None
_working = False


def names() -> tuple[str, ...]:
    """What can be asked for, in the order it is installed."""
    return (*install.PINNED, *OWN)


def _wait_for(kit) -> None:
    """The game installers go on by themselves: until this one is over, however it ends."""
    reason = kit.start()
    if reason and not kit.progress():
        raise install.InstallError(reason)
    while kit.progress():
        time.sleep(_POLL_SECONDS)
    if kit.failure():
        raise install.InstallError(str(kit.failure()))
    if kit.installed() is None:
        raise install.InstallError("it did not finish")


def install_one(app: str) -> None:
    """Returns once ``app`` is installed; raises InstallError or OSError with the reason."""
    if app == "build123d":
        from core.creative.cad import install as cad_install
        cad_install.install()
    elif app == "platformio":
        from core.engineering import firmware_install
        firmware_install.install()
    elif app == KIT:
        from core.games import install as game_install
        _wait_for(game_install)
    elif app == PACK:
        from core.games import real
        _wait_for(real)
    else:
        install.install(app)


def start(apps: list[str]) -> dict:
    """Puts ``apps`` in the queue, each once. Returns status()."""
    global _now, _working
    wanted = set(apps)
    unknown = wanted - set(names())
    if unknown:
        raise ValueError(", ".join(sorted(unknown)))
    if PACK in wanted:
        from core.games import install as game_install
        if game_install.installed() is None:
            wanted.add(KIT)  # the models rest on it
    with _lock:
        if not _working:
            _done.clear()
            _failed.clear()
        queued = {*_waiting, _now}
        _waiting.extend(app for app in names() if app in wanted and app not in queued)
        for app in wanted:
            _failed.pop(app, None)
        if _waiting and not _working:
            _working, _now = True, _waiting.pop(0)  # named in this very answer
            threading.Thread(target = _work, name = "creative-installs", daemon = True).start()
    return status()


def stop() -> dict:
    """Takes back what has not begun. The one being installed is finished: half an application is worth nothing."""
    with _lock:
        _waiting.clear()
    return status()


def status() -> dict:
    with _lock:
        return {
            "now": _now,
            "waiting": list(_waiting),
            "done": list(_done),
            "failed": dict(_failed),
            "running": _working,
        }


def _work() -> None:
    global _now, _working
    while _now is not None:
        app, problem = _now, ""
        try:
            install_one(app)
        except Exception as exc:  # noqa: BLE001 - shown beside its name, and the others go on
            problem = str(exc) or type(exc).__name__
            logger.warning("creative install of %s failed: %s", app, problem)
        registry.forget()
        with _lock:
            if problem:
                _failed[app] = problem
            else:
                _done.append(app)
            _now = _waiting.pop(0) if _waiting else None
            _working = _now is not None
