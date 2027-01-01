# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: whether the server is at work, for the script that stops or updates it (scripts/ganjalf-remote.sh).

Only kinds of work, of every account together: no name, title, file or account. It reads what the parts of the
server already keep in memory and loads none of them, so asking costs nothing and wakes nothing. What cannot be
read counts as work: a stop refused for nothing is asked again, an answer cut in the middle is lost.
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


def _loaded(name: str) -> Any:
    return sys.modules.get(name)


def _answers() -> bool:
    from state import active_generations

    if active_generations.count() > 0:
        return True
    requests = _loaded("core.inference.llama_keepwarm")
    return requests is not None and requests.inference_in_flight()


def _agents() -> bool:
    module = _loaded("core.plugins.resources")
    return module is not None and bool(module.agents_at_work())


def _programs() -> bool:
    module = _loaded("core.inference.background_jobs")
    if module is None:
        return False
    with module._lock:
        return any(job.running for job in module._jobs.values())


def _gpu() -> bool:
    module = _loaded("core.inference.gpu_coordinator")
    return module is not None and module._coordinator is not None and not module._coordinator.idle()


def _media() -> bool:
    module = _loaded("core.inference.gpu_residency")
    return module is not None and any(any(module._media_busy(o)) for o in module.MEDIA_OWNERS)


def _loading() -> bool:
    keepwarm = _loaded("core.inference.llama_keepwarm")
    slots = _loaded("core.inference.model_slots")
    llama = _loaded("core.inference.llama_cpp")
    return bool(
        (keepwarm is not None and keepwarm._load_lock.locked())
        or (slots is not None and slots.loading is not None)
        or (llama is not None and llama.chat_load_active())
    )


def _downloads() -> bool:
    module = _loaded("hub.utils.download_registry")
    if module is None:
        return False
    for registry in list(module._REGISTRIES):
        with registry._lock:
            if any(job.state in module._ACTIVE_STATES for job in registry._jobs.values()):
                return True
    return False


def _indexing() -> bool:
    ingestion = _loaded("core.rag.ingestion")
    if ingestion is not None:
        with ingestion._jobs_lock:
            if any(worker.is_alive() for worker in ingestion._workers.values()):
                return True
    folders = _loaded("core.rag.folder_sync")
    if folders is not None and folders.reconciling():
        return True
    again = _loaded("core.rag.reembed")
    if again is None:
        return False
    with again._lock:
        return any(job.status == "running" for job in again._jobs.values())


def _research() -> bool:
    module = _loaded("core.research_runs")
    return module is not None and any(one._cancel_events for one in tuple(module._supervisors))


def _scheduled() -> bool:
    module = _loaded("core.scheduled_tasks.scheduler")
    return module is not None and any(one._active is not None for one in tuple(module._schedulers))


def _exports() -> bool:
    module = _loaded("core.account_jobs")
    if module is None:
        return False
    with module._services_lock:
        services = list(module._services)
    return any(module.job_busy(service) for service in services)


def _installing() -> bool:
    for name in ("utils.llama_cpp_update", "utils.whisper_cpp_update"):
        module = _loaded(name)
        if module is not None:
            with module._job_lock:
                if module._job["state"] == "running":
                    return True
    engines = _loaded("core.inference.engine_install")
    if engines is not None and any(
        job.get("state") == "running" for job in list(engines._jobs.values())
    ):
        return True
    apps = _loaded("core.creative.apps.batch")
    if apps is not None and apps.status()["running"]:
        return True
    sandbox = _loaded("core.inference.sandbox_setup_job")
    return sandbox is not None and sandbox.running()


KINDS: dict[str, Callable[[], bool]] = {
    "answers": _answers,
    "agents": _agents,
    "programs": _programs,
    "gpu": _gpu,
    "media": _media,
    "loading": _loading,
    "downloads": _downloads,
    "indexing": _indexing,
    "research": _research,
    "scheduled": _scheduled,
    "exports": _exports,
    "installing": _installing,
}


def at_work(kinds: Optional[dict[str, Callable[[], bool]]] = None) -> list[str]:
    """The kinds of work under way. One that cannot be read is there too, as ``unknown:<kind>``."""
    out = []
    for name, busy in (KINDS if kinds is None else kinds).items():
        try:
            if busy():
                out.append(name)
        except Exception:  # noqa: BLE001 -- fail closed
            logger.warning("activity: %s could not be read", name, exc_info = True)
            out.append(f"unknown:{name}")
    return out
