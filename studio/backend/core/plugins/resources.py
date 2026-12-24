# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: what the machine has left, for who decides how many agents may work (supervisor.py) and for
the page that shows it. One reading serves both, so what is shown is what is decided on.

It decides about agents only. Loading and unloading models stays with the user and with Studio's own
rules: on one GPU, making room for an agent's model would end the chat's.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

FRESH_SECONDS = 2.0
# An agent's commands (a test suite, a build) need memory beside the model's; less than this free and
# no further agent starts.
AGENT_GB = 1.0
RESERVE_GB = 0.75
DEFAULT_WAIT_SECONDS = 600


def wait_seconds() -> int:
    """GANJALF_RESOURCE_WAIT_SECONDS: how long a plan waits for memory before it gives up (default 600)."""
    try:
        return max(0, int(os.environ.get("GANJALF_RESOURCE_WAIT_SECONDS") or DEFAULT_WAIT_SECONDS))
    except ValueError:
        return DEFAULT_WAIT_SECONDS


# --- agents at work --------------------------------------------------------------------------------


@dataclass
class AtWork:
    """A sub-agent that runs now: who, for which plan, and when it last did something."""

    agent: str
    account: str
    plan_id: Optional[str] = None
    task: Optional[str] = None
    model: Optional[str] = None
    started: float = field(default_factory = time.time)
    active: float = field(default_factory = time.time)
    step: str = "starting"

    def did(self, step: str) -> None:
        self.step, self.active = step, time.time()


# The plan and its task that the agents started here work for.
plan_task: ContextVar[tuple[Optional[str], Optional[str]]] = ContextVar(
    "ganjalf_plan_task", default = (None, None)
)
_working: dict[int, AtWork] = {}
_lock = threading.Lock()


class present:
    """``with present(AtWork(...)) as me:`` an agent is counted from its first turn to its last."""

    def __init__(self, me: AtWork):
        self.me = me

    def __enter__(self) -> AtWork:
        with _lock:
            _working[id(self.me)] = self.me
        return self.me

    def __exit__(self, *_exc: Any) -> None:
        with _lock:
            _working.pop(id(self.me), None)


def agents_at_work(account: Optional[str] = None) -> list[AtWork]:
    with _lock:
        return [me for me in _working.values() if account is None or me.account == account]


# --- the machine ------------------------------------------------------------------------------------


_latest: tuple[float, Optional[dict]] = (0.0, None)


def _memory() -> dict:
    """What a program could still use: less than the machine's own number inside a container."""
    from utils import host_memory

    total, free = host_memory.host_ram_capacity_mib(), host_memory.usable_host_ram_mib()
    if total is None or free is None:
        import psutil
        memory = psutil.virtual_memory()
        total, free = memory.total / 2**20, memory.available / 2**20
    return {"totalGb": round(total / 1024, 2), "freeGb": round(free / 1024, 2)}


def _gpus() -> list[dict]:
    try:
        from utils.hardware import get_visible_gpu_utilization
        devices = get_visible_gpu_utilization(no_context = True).get("devices") or []
    except Exception:  # noqa: BLE001 -- no GPU, or a driver that does not say
        logger.debug("no GPU reading", exc_info = True)
        return []
    return [
        {
            "name": device.get("name"),
            "totalGb": device.get("vram_total_gb"),
            "usedGb": device.get("vram_used_gb"),
            "busyPercent": device.get("gpu_utilization_pct"),
        }
        for device in devices
    ]


def _agents_on(model_id: str) -> int:
    """Agents at work on the model ``model_id`` ("repo" or "repo:variant")."""
    repo = str(model_id).split(":", 1)[0]
    return sum(1 for me in agents_at_work() if me.model and str(me.model).split(":", 1)[0] == repo)


def _models() -> list[dict]:
    """The loaded llama.cpp models with their slots: how many are busy and who waits."""
    from core.inference import llama_admission, model_slots

    from . import model_router

    found = []
    for model in model_router.loaded_models():
        llama = model_slots.in_slot(model["slot"], model_router._backend)
        entry = {
            "id": model["id"],
            "contextLength": model["contextLength"],
            "slots": model["parallel"],
            "busy": None,
            "waiting": None,
            "memoryGb": None,
        }
        try:
            seen = llama_admission.peek_llama_admission_snapshot(llama.base_url)
            # No line yet means no request since the model was loaded.
            entry["busy"], entry["waiting"] = (seen.active, seen.queued) if seen else (0, 0)
            # Ganjalf: sub-agents talk to llama-server past Studio's queue, so with two agents at work
            # on two slots the page said "1 of 2 at work". At least the agents on this model are.
            entry["busy"] = min(
                max(entry["busy"] or 0, _agents_on(model["id"])), max(1, int(model["parallel"]))
            )
        except Exception:  # noqa: BLE001 -- not known is said as such
            logger.debug("no reading of the model's queue", exc_info = True)
        try:
            import psutil
            process = getattr(llama, "_process", None)
            if process is not None:
                entry["memoryGb"] = round(psutil.Process(process.pid).memory_info().rss / 2**30, 2)
        except Exception:  # noqa: BLE001
            logger.debug("no reading of the model's memory", exc_info = True)
        found.append(entry)
    return found


def _swap(path: str = "/proc/swaps") -> dict | None:
    """Swap in use, split: zram is compressed RAM, the rest is written to a disk. None off Linux."""
    try:
        with open(path, encoding = "utf-8") as handle:
            lines = handle.read().splitlines()[1:]
    except OSError:
        return None
    used = {"disk": 0, "zram": 0}
    for line in lines:
        fields = line.split()
        if len(fields) >= 4 and fields[3].isdigit():
            used["zram" if "zram" in fields[0] else "disk"] += int(fields[3])
    # /proc/swaps counts KiB.
    return {f"{kind}UsedGb": round(kib / 1024**2, 2) for kind, kib in used.items()}


def snapshot(fresh: bool = False) -> dict:
    """The machine now; a reading serves for FRESH_SECONDS. What cannot be read is None or left out."""
    global _latest
    at, value = _latest
    if value is not None and not fresh and time.monotonic() - at < FRESH_SECONDS:
        return value
    import psutil

    from utils import cpu_meter

    value = {
        "memory": _memory(),
        "cpuPercent": cpu_meter.percent(),
        "cpuCount": psutil.cpu_count() or 1,
        "gpus": _gpus(),
        "swap": _swap(),
        "models": [],
        "agents": len(agents_at_work()),
    }
    try:
        value["models"] = _models()
    except Exception:  # noqa: BLE001 -- no llama.cpp here
        logger.debug("no reading of the models", exc_info = True)
    _latest = (time.monotonic(), value)
    return value


# --- how many agents ---------------------------------------------------------------------------------


@dataclass(frozen = True)
class Room:
    """How many more agents may start now, and why not more."""

    agents: int
    reason: str = ""


def room(plan_id: str, slots: int, mine: int, wanted: int) -> Room:
    """For the plan with ``mine`` agents at work that would like ``wanted`` at once. The first agent of
    a plan may start while the machine has the reserve: a plan that never starts helps nobody."""
    try:
        seen = snapshot()
    except Exception:  # noqa: BLE001 -- without a reading the slots decide, as before
        logger.debug("no reading of the machine", exc_info = True)
        return Room(max(0, wanted - mine))
    free = seen["memory"]["freeGb"]
    others = sum(me.plan_id != plan_id for me in agents_at_work())
    by_slots = max(0, slots - others - mine)
    by_memory = int(max(0.0, free - RESERVE_GB) // AGENT_GB)
    if mine == 0:
        by_slots = max(1, by_slots)  # it waits in the model's own line, behind the others
        by_memory = max(by_memory, int(free >= RESERVE_GB))
    allowed = min(wanted - mine, by_slots, by_memory)
    if allowed >= wanted - mine:
        return Room(max(0, wanted - mine))
    if by_memory <= by_slots:
        return Room(max(0, allowed), f"only {free:.1f} GB of memory are free")
    return Room(max(0, allowed), f"{others} other agents use the model's {slots} slots")


def describe() -> str:
    """One line for the planner; "" when nothing is known."""
    try:
        seen = snapshot()
    except Exception:  # noqa: BLE001
        return ""
    slots = max((model["slots"] for model in seen["models"]), default = 1)
    return (
        f"The machine runs at most {slots} agent{'s' if slots != 1 else ''} at once and has "
        f"{seen['memory']['freeGb']:.0f} GB of memory free."
    )
