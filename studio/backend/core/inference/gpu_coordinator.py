# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: one queue for everything that uses the GPU.

gpu_arbiter decides which of Ganjalf's own models (chat, image, video) is resident. It knows nothing of
the work that runs beside them: a creative app's render with the GPU's encoder, a generation on a
resident model. Here each piece of GPU work takes a reservation: what it is, the memory it is
expected to need, a priority, how long it should last. Reservations start in priority order (first
come among equals) and one never jumps the one waiting ahead of it.

Admission:
- a job that needs memory starts when the GPU has it free, as the driver reports it (minus what the
  running jobs were promised and have not taken yet, and a margin);
- when it does not, idle resident models are unloaded to make room: the image and video models
  first, then chat, never one that is answering: a chat in progress is waited for, never cut;
- a chat this queue unloaded is loaded back, with its context, once the queue is empty;
- a generation or a model load has the GPU to itself (the arbiter places those models);
- a job that is running is never stopped for another one, whatever its priority;
- the generations of one message go in a row: two specialists asking for pictures and voices at the same
  time took turns, and the picture model was loaded and unloaded for each;
- the agents at work on the chat model answer in rounds (``agent_round``): a generation that takes that
  model down waits for the rounds under way and holds back the next ones, so agents whose rounds and
  generations alternate work side by side, and the generations they ask for run in a row, with the
  chat model unloaded and loaded back once;
- without a reading of the memory (no NVIDIA driver here), jobs run one at a time;
- the search puts its results in order in a second or two (``take_beside``): only in room that is free now,
  waiting for nobody and unloading nothing, or it does without the GPU. The small model it keeps there is given
  back (``when_room_is_needed``) before any other work or model load.

What the external apps use is read from the driver: they do not declare it.
"""

from __future__ import annotations

import contextlib
import contextvars
import itertools
import os
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional

from loggers import get_logger

logger = get_logger(__name__)

MODEL = "model"
RENDER = "render"
GENERATION = "generation"
FFMPEG = "ffmpeg"
SEARCH = "search"
KINDS = (MODEL, RENDER, GENERATION, FFMPEG, SEARCH)
# Higher goes first. A model load is someone waiting at the chat; a render is a short job a user asked
# for; a generation takes minutes.
PRIORITY = {SEARCH: 90, MODEL: 80, RENDER: 60, FFMPEG: 60, GENERATION: 40}
# Taken from the priority of an account that is not the owner's: the owner's work of any kind goes first.
GUEST_BEHIND = 100
# Work of apps outside Ganjalf's model servers: the arbiter does not see these.
EXTERNAL = frozenset({RENDER, FFMPEG, SEARCH})
# Left free beside every job, for the driver and for what a job takes beyond its estimate.
MARGIN_MIB = 256
# How long a reading of the driver stays good.
METER_TTL_S = 0.5
WAIT_SECONDS = 1800.0
HISTORY = 50
# A message whose generations go in a row: how long its next one may take to be asked for, and how long
# it may keep the others waiting before one of them has its turn.
NEXT_SECONDS = 3.0
TURN_SECONDS = 300.0
# How long the chat's reload waits for the memory of what was just unloaded, and what counts as still.
SETTLE_SECONDS = 3.0
SETTLED_MIB = 32


class NoRoom(RuntimeError):
    """Not enough GPU memory, even with every idle model unloaded and nothing left to wait for."""


class WaitedTooLong(TimeoutError):
    pass


# --- the driver's reading --------------------------------------------------------------------------


@dataclass
class Reading:
    total_mib: int
    used_mib: int
    free_mib: int
    name: str = ""
    # pid -> MiB, for the processes the driver lists as using the GPU.
    processes: dict = field(default_factory = dict)


class NvidiaMeter:
    """GPU 0 as nvidia-smi reports it. One GPU: Creative Studio's jobs go to the first."""

    def __init__(self) -> None:
        self._cached: Optional[tuple[float, Optional[Reading]]] = None
        self._lock = threading.Lock()
        self._absent = False

    def _smi(self, *args: str) -> Optional[str]:
        from utils.hardware.nvidia import _nvidia_smi_executable
        try:
            done = subprocess.run(
                [_nvidia_smi_executable(), *args],
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 5,
            )
        except FileNotFoundError:
            self._absent = True
            return None
        except (OSError, subprocess.TimeoutExpired):
            return None
        return done.stdout if done.returncode == 0 else None

    def read(self) -> Optional[Reading]:
        if self._absent:
            return None
        with self._lock:
            now = time.monotonic()
            if self._cached and now - self._cached[0] < METER_TTL_S:
                return self._cached[1]
            reading = None
            text = self._smi(
                "--query-gpu=index,name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            )
            row = (text or "").strip().splitlines()[:1]
            if row:
                parts = [part.strip() for part in row[0].split(",")]
                try:
                    reading = Reading(
                        total_mib = int(float(parts[2])),
                        used_mib = int(float(parts[3])),
                        free_mib = int(float(parts[4])),
                        name = parts[1],
                    )
                except (IndexError, ValueError):
                    reading = None
            if reading is not None:
                apps = self._smi(
                    "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"
                )
                for line in (apps or "").splitlines():
                    pid, _, mib = line.partition(",")
                    with contextlib.suppress(ValueError):
                        reading.processes[int(pid)] = reading.processes.get(int(pid), 0) + int(
                            float(mib)
                        )
            self._cached = (now, reading)
            return reading


def _descendants(pids: set[int]) -> set[int]:
    """The processes started by ``pids`` too (an app in the sandbox is a child of bubblewrap)."""
    found = set(pids)
    if not pids or not os.path.isdir("/proc"):
        return found
    parents: dict[int, int] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", encoding = "utf-8") as handle:
                stat = handle.read()
            parents[int(entry)] = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
    grew = True
    while grew:
        grew = False
        for pid, parent in parents.items():
            if parent in found and pid not in found:
                found.add(pid)
                grew = True
    return found


# --- what is resident ------------------------------------------------------------------------------


class ArbiterResidents:
    """Ganjalf's resident models, through gpu_arbiter: which ones, which are busy, unloading one, and
    loading back a chat this queue unloaded."""

    # The order they give their memory back: media models first, chat last.
    ORDER = ("video", "diffusion", "decisions", "chat")

    def present(self) -> list[str]:
        from core.inference import gpu_arbiter
        here = gpu_arbiter.residents()
        return [owner for owner in self.ORDER if owner in here]

    def label(self, owner: str) -> str:
        from core.inference import gpu_arbiter

        try:
            slots = gpu_arbiter.public_slots(gpu_arbiter.resident_slots(owner))
        except Exception:  # noqa: BLE001 - a label is never worth a failure
            slots = []
        model = next((slot.get("model") for slot in slots if slot.get("model")), "")
        kind = gpu_arbiter.KIND_LABELS.get(owner, owner)
        return f"{kind}: {model}" if model else kind

    def busy(self, owner: str) -> bool:
        if owner == "chat":
            # A chat turn streaming. Not any in-flight request: a generation's own request is one.
            from state import active_generations
            return active_generations.count() > 0
        if owner in ("diffusion", "video"):
            from core.inference.chat_media_swap import _media_busy
            try:
                return bool(_media_busy())
            except Exception:  # noqa: BLE001
                return True
        return False

    def turns(self) -> int:
        """Chat turns running now, a turn waiting on a tool call included."""
        from state import active_generations
        return active_generations.count()

    def evict(self, owner: str) -> Any:
        """Unload ``owner``. For chat, what it takes to load it back (or None: it is not unloaded)."""
        from core.inference import gpu_arbiter

        if owner != "chat":
            gpu_arbiter.evict_resident(owner)
            return None
        snap = _chat_snapshot()
        if snap is None:
            return None
        from routes.inference import get_llama_cpp_backend

        kv = _saved_context(get_llama_cpp_backend())
        gpu_arbiter.evict_resident("chat")
        return (snap, kv)

    def evict_left(self, owner: str) -> None:
        """Unload a generating model that stayed for the next generation of its message."""
        from core.inference import gpu_arbiter
        gpu_arbiter.evict_resident(owner)

    def evictable(self, owner: str) -> bool:
        """Chat only when it can be loaded back as it was (one GGUF model, loaded by this account)."""
        return owner != "chat" or _chat_snapshot() is not None

    def restore(self, saved: Any, account: Any) -> bool:
        """Load the chat back. False when someone already loaded a model meanwhile."""
        import asyncio

        from core.inference.chat_media_swap import StudioChat
        from core.inference.llama_keepwarm import loaded_identity
        from core.inference.media_chat_tools import server_loop
        from utils.account_context import arun_as

        snap, kv = saved
        current = loaded_identity()
        if current is not None:
            return False
        loop = server_loop()
        if loop is None:
            raise RuntimeError("the server loop is not running")
        subject = getattr(account, "username", None) or "unsloth"

        def load(context: Any) -> None:
            asyncio.run_coroutine_threadsafe(
                arun_as(account, StudioChat(subject).reload(snap, context)), loop
            ).result(timeout = 900)

        try:
            load(kv)
        except Exception as exc:  # noqa: BLE001 - once more, with its place free
            # A model that is no chat holds the chat's place (a voice model of a generation): asked to load
            # back, the server finds a model loaded and loads nothing. The turn and the agents that wait
            # for the chat failed with it.
            if loaded_identity() is not None:
                raise
            logger.warning(
                "gpu coordinator: the chat did not come back (%s); its place is freed", exc
            )
            self.evict_left("chat")
            load(None)
        return True


def _saved_context(llama) -> Optional[dict]:
    """What the chat has read so far, on disk, so that it does not read it again when it is back."""
    try:
        return llama.save_slots_for_resume(lambda: False)
    except Exception as exc:  # noqa: BLE001 - without it the next turn reprocesses the prompt
        logger.info("gpu coordinator: chat context not saved: %s", exc)
        return None


def _chat_snapshot():
    """The loaded chat model as chat_media_swap.StudioChat.snapshot sees it, without its event loop."""
    try:
        from core.inference import gpu_arbiter, model_slots
        from core.inference.chat_media_swap import ChatSnapshot
        from core.inference.llama_keepwarm import launch_to_replay, loaded_identity
        from routes.inference import get_llama_cpp_backend
        from utils.account_context import current_account_id

        llama = get_llama_cpp_backend()
        if not llama.is_loaded or getattr(llama, "holds_no_vram", False) or list(model_slots.slots):
            return None
        owner = gpu_arbiter.owner_account(gpu_arbiter.CHAT)
        if owner is not None and owner != current_account_id():
            return None
        identity, launch = loaded_identity(), launch_to_replay(llama)
        if identity is None or launch is None:
            return None
        return ChatSnapshot(
            identity = identity,
            launch = launch,
            model = getattr(llama, "model_identifier", None),
            context_length = getattr(llama, "_effective_context_length", None),
            extra = {"user_loaded": bool(getattr(llama, "_loaded_by_user_action", False))},
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("gpu coordinator: no chat snapshot: %s", exc)
        return None


# --- reservations ----------------------------------------------------------------------------------


@dataclass
class Reservation:
    id: int
    kind: str
    label: str
    priority: int
    need_mib: Optional[int]
    exclusive: bool
    seconds: Optional[float]
    project: Optional[str]
    account: Any
    state: str = "waiting"
    asked_at: float = field(default_factory = time.time)
    started_at: Optional[float] = None
    ended_at: Optional[float] = None
    pids: set = field(default_factory = set)
    peak_mib: int = 0
    used_before_mib: Optional[int] = None
    peak_used_mib: Optional[int] = None
    evicted: list = field(default_factory = list)
    timings: dict = field(default_factory = dict)
    note: str = ""
    # The order the queue started it in.
    start_order: Optional[int] = None
    # Chat turns this reservation belongs to: a tool call waits inside its own turn, which is not
    # streaming meanwhile, so that turn does not count as a chat answering.
    beside_turns: int = 0
    # Its model cannot stay beside the chat's: the agents that use the chat model wait meanwhile.
    displaces_chat: bool = False
    # The message it was asked in, with others.
    batch: Optional[int] = None

    def attach(self, pid: Optional[int]) -> None:
        """The process doing the work, for reading what it uses."""
        if pid:
            self.pids.add(int(pid))

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "priority": self.priority,
            "needMib": self.need_mib,
            "exclusive": self.exclusive,
            "expectedSeconds": self.seconds,
            "project": self.project,
            "state": self.state,
            "askedAt": round(self.asked_at * 1000),
            "startedAt": round(self.started_at * 1000) if self.started_at else None,
            "startOrder": self.start_order,
            "endedAt": round(self.ended_at * 1000) if self.ended_at else None,
            "waitedSeconds": round((self.started_at or time.time()) - self.asked_at, 2)
            if self.state != "cancelled"
            else None,
            "measuredMib": self.peak_mib or None,
            "gpuUsedDeltaMib": (
                self.peak_used_mib - self.used_before_mib
                if self.peak_used_mib is not None and self.used_before_mib is not None
                else None
            ),
            "unloaded": list(self.evicted),
            "timings": dict(self.timings),
            "note": self.note,
        }


_inside: contextvars.ContextVar[Optional[Reservation]] = contextvars.ContextVar(
    "gpu_coordinator_inside", default = None
)
_batch: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    "gpu_coordinator_batch", default = None
)


class Coordinator:
    def __init__(
        self,
        meter = None,
        residents = None,
    ) -> None:
        self.meter = meter if meter is not None else NvidiaMeter()
        self.residents = residents if residents is not None else ArbiterResidents()
        self._cond = threading.Condition()
        self._ids = itertools.count(1)
        self._starts = itertools.count(1)
        self._waiting: list[Reservation] = []
        self._running: dict[int, Reservation] = {}
        self._history: deque = deque(maxlen = HISTORY)
        self._evicting: Optional[str] = None
        # A chat this queue unloaded: (saved, account, label), loaded back once the queue is empty.
        self._chat_out: Optional[tuple] = None
        self._chat_returning: Optional[str] = None  # its label while it loads back
        self._restoring = False
        self._rounds = 0
        self._more: dict[int, int] = {}  # generations a message still has to come, by who runs it
        self._batches: set[int] = set()  # messages that have had some
        self._turn: Optional[tuple] = (
            None  # (message, since, until its next generation is waited for)
        )
        self._left: dict[str, tuple] = {}  # models kept for them: "diffusion", "chat" (audio)
        self._monitor: Optional[threading.Thread] = None

    # --- asking ------------------------------------------------------------------------------------
    def _new(self, kind, label, need_mib, exclusive, priority, seconds, project) -> Reservation:
        if kind not in KINDS:
            raise ValueError(f"unknown kind of GPU work: {kind!r}")
        from utils.account_context import current_account

        account = current_account()
        rank = PRIORITY[kind] if priority is None else int(priority)
        return Reservation(
            id = next(self._ids),
            kind = kind,
            label = label,
            priority = rank if account.is_owner else rank - GUEST_BEHIND,
            need_mib = None if need_mib is None else max(0, int(need_mib)),
            exclusive = bool(exclusive or kind in (MODEL, GENERATION)),
            seconds = seconds,
            project = project,
            account = account,
        )

    def begin(
        self,
        kind: str,
        label: str,
        *,
        need_mib: Optional[int] = None,
        exclusive: bool = False,
        priority: Optional[int] = None,
        seconds: Optional[float] = None,
        project: Optional[str] = None,
        wait: float = WAIT_SECONDS,
        cancelled: Optional[Callable[[], bool]] = None,
        beside_turns: int = 0,
        displaces_chat: bool = False,
    ) -> Reservation:
        """Wait for the GPU and take it; ``end`` gives it back. Raises NoRoom or WaitedTooLong."""
        r = self._new(kind, label, need_mib, exclusive, priority, seconds, project)
        r.beside_turns = max(0, int(beside_turns))
        r.displaces_chat = bool(displaces_chat)
        r.batch = _batch.get() if kind == GENERATION else None
        deadline = time.monotonic() + wait
        with self._cond:
            self._waiting.append(r)
            self._cond.notify_all()
        ask_for_room()  # after it is in the queue: a search that comes now does without the GPU
        try:
            while True:
                target = None
                with self._cond:
                    action = self._next(r)
                    if action == "go":
                        self._start(r)
                        break
                    if action == "noroom":
                        raise NoRoom(self._no_room_text(r))
                    if isinstance(action, tuple) and self._evicting is None:
                        target = action[1]
                        self._evicting = target
                if target is not None:
                    try:
                        self._evict(target, r)
                    finally:
                        with self._cond:
                            self._evicting = None
                            self._cond.notify_all()
                    continue
                if cancelled is not None and cancelled():
                    raise WaitedTooLong("stopped while waiting for the GPU")
                if time.monotonic() >= deadline:
                    raise WaitedTooLong(f"waited {round(wait)} s for the GPU: {self._busy_text()}")
                with self._cond:
                    self._cond.wait(0.5)
        except BaseException:
            with self._cond:
                if r in self._waiting:
                    self._waiting.remove(r)
                r.state, r.ended_at = "cancelled", time.time()
                self._history.appendleft(r)
                self._cond.notify_all()
            self._maybe_restore()
            raise
        self._watch()
        return r

    def take_beside(
        self,
        kind: str,
        label: str,
        need_mib: int,
        margin_mib: int = MARGIN_MIB,
    ) -> Optional[Reservation]:
        """The GPU, if there is room for ``need_mib`` now beside what is on it; else None, at once. Nothing is
        waited for or unloaded, and whoever is already waiting comes first."""
        r = self._new(kind, label, need_mib, False, None, None, None)
        with self._cond:
            if self._waiting or self._restoring or self._evicting or self._chat_out is not None:
                return None
            if self._conflicts(r):
                return None
            reading = self.meter.read()
            if reading is None:
                return None
            promised = sum(max(0, (x.need_mib or 0) - x.peak_mib) for x in self._running.values())
            if r.need_mib and reading.free_mib - promised - margin_mib < r.need_mib:
                return None
            self._waiting.append(r)
            self._start(r)
        self._watch()
        return r

    def end(
        self,
        r: Reservation,
        *,
        failed: bool = False,
    ) -> None:
        with self._cond:
            if self._running.pop(r.id, None) is None:
                return
            self._sample(r)
            r.state, r.ended_at = ("failed" if failed else "done"), time.time()
            self._keep_turn(r)
            self._history.appendleft(r)
            self._cond.notify_all()
        logger.info("gpu coordinator: %s %s ended (%s)", r.kind, r.label, r.state)
        self._maybe_restore()

    @contextlib.contextmanager
    def reserve(self, kind: str, label: str, **options) -> Iterator[Reservation]:
        r = self.begin(kind, label, **options)
        token = _inside.set(r)
        failed = True
        try:
            yield r
            failed = False
        finally:
            _inside.reset(token)
            self.end(r, failed = failed)

    # --- deciding ----------------------------------------------------------------------------------
    def _head(self) -> Optional[Reservation]:
        if not self._waiting:
            return None
        first = min(self._waiting, key = lambda x: (-x.priority, x.id))
        if self._turn is None or first.kind != GENERATION or first.batch == self._turn[0]:
            return first
        mine = [x for x in self._waiting if x.batch == self._turn[0]]
        if mine:
            return min(mine, key = lambda x: x.id)
        return None if time.monotonic() < self._turn[2] else first

    def _keep_turn(self, r: Reservation) -> None:
        """Under the lock, a generation just ended: the next one of its message goes before the others."""
        if r.kind != GENERATION:
            return
        now = time.monotonic()
        since = self._turn[1] if self._turn is not None and self._turn[0] == r.batch else now
        if r.batch in self._more and now - since < TURN_SECONDS:
            self._turn = (r.batch, since, now + NEXT_SECONDS)
        else:
            self._turn = None

    def _conflicts(self, r: Reservation) -> bool:
        for other in self._running.values():
            if r.kind == MODEL and other.kind == GENERATION:
                # A load inside a generation is the generation's own; the arbiter places the models.
                continue
            if r.exclusive or other.exclusive:
                return True
        return False

    def _next(self, r: Reservation):
        """Under the lock: "go", "wait", "noroom" or ("evict", owner)."""
        if self._head() is not r or self._restoring and r.kind != MODEL:
            return "wait"
        if self._conflicts(r):
            return "wait"
        if r.kind == GENERATION and "chat" in self.residents.present() and self._chat_answering(r):
            # Its model load would unload the chat: never in the middle of an answer.
            return "wait"
        if r.displaces_chat and self._rounds:
            return "wait"  # an agent's round is under way; no other starts before this one
        if r.exclusive or not r.need_mib:
            return "go"
        reading = self.meter.read()
        if reading is None:
            return "go" if not self._running else "wait"
        promised = sum(max(0, (x.need_mib or 0) - x.peak_mib) for x in self._running.values())
        if reading.free_mib - promised - MARGIN_MIB >= r.need_mib:
            return "go"
        for owner in self.residents.present():
            if self.residents.busy(owner):
                return "wait"
            if self.residents.evictable(owner):
                return ("evict", owner)
        return "wait" if self._running else "noroom"

    # --- the agents' rounds ------------------------------------------------------------------------
    def _chat_held(self) -> str:
        """Why an agent's next round on the chat model cannot start now; "" when it can."""
        for x in self._running.values():
            if x.displaces_chat or getattr(x, "restores_chat", False):
                return x.label
        head = self._head()
        # Waiting for a chat that answers, it holds nobody back: that may take long.
        if head is not None and head.displaces_chat and not self._chat_answering(head):
            return head.label
        return self._chat_out[2] if self._chat_out is not None else ""

    # --- several generations asked together ----------------------------------------------------------
    def more_to_come(self, key: object, count: int) -> None:
        """How many generations the message run by ``key`` still has after the one starting now. While
        there are any, the chat model is not loaded back: nobody would ask it anything. The last one
        loads it back at its end, or ``no_more`` does."""
        _batch.set(id(key))
        with self._cond:
            if count > 0:
                self._batches.add(id(key))
                self._more[id(key)] = count
            else:
                self._more.pop(id(key), None)

    def no_more(
        self,
        key: object,
        cancel: Any = None,
        seconds: float = 900.0,
    ) -> None:
        """The message is over, however it ended. Its next answer needs the chat model: when the last
        call did not generate after all, it is waited for here."""
        with self._cond:
            self._more.pop(id(key), None)
            if self._turn is not None and self._turn[0] == id(key):
                self._turn = None
                self._cond.notify_all()
            if id(key) not in self._batches:
                return
            self._batches.discard(id(key))
        self._maybe_restore()
        ends = time.monotonic() + seconds
        while cancel is not None and not cancel.is_set() and time.monotonic() < ends:
            # Loaded, not only being loaded: the answer would find a server that is not there yet.
            if not self.chat_out():
                return
            with self._cond:
                self._cond.wait(0.25)

    def batching(self) -> bool:
        with self._cond:
            return bool(self._more)

    def leave(self, owner: str, model: str) -> None:
        """A generating model stays loaded for the next of its message; it goes when the chat returns."""
        from utils.account_context import current_account
        with self._cond:
            self._left[owner] = (model, current_account())

    def left(self, owner: str) -> Optional[str]:
        with self._cond:
            return self._left[owner][0] if owner in self._left else None

    def gone(self, owner: str) -> None:
        with self._cond:
            self._left.pop(owner, None)

    def keep_chat(self, saved: Any, label: str) -> None:
        """The chat unloaded inside this reservation, with its context: it comes back from here."""
        from utils.account_context import current_account
        with self._cond:
            self._chat_out = (saved, current_account(), label)

    def set_aside(self) -> Optional[str]:
        """The chat model that stepped aside for a generation and is coming back by itself."""
        with self._cond:
            # Until it is loaded again, not until its load begins: a page that asked in between said the
            # model was gone and to pick it again.
            label = self._chat_out[2] if self._chat_out is not None else self._chat_returning
            return None if label is None else label.removeprefix("chat: ") or "model"

    def rounds(self) -> int:
        with self._cond:
            return self._rounds

    @contextlib.contextmanager
    def agent_round(
        self,
        cancelled: Optional[Callable[[], bool]] = None,
        wait: float = WAIT_SECONDS,
        waiting: Optional[Callable[[str], None]] = None,
    ) -> Iterator[float]:
        """Around one request of an agent to the loaded chat model. Yields the seconds it waited."""
        started = time.monotonic()
        told = False
        while True:
            with self._cond:
                held = self._chat_held()
                if not held:
                    self._rounds += 1
                    break
                self._cond.wait(0.5)
            if waiting is not None and not told:
                told = True
                waiting(held)
            if cancelled is not None and cancelled():
                raise WaitedTooLong("stopped while waiting for the model")
            if time.monotonic() - started > wait:
                raise WaitedTooLong(f"waited {round(wait)} s for the model: {held}")
        try:
            yield time.monotonic() - started
        finally:
            with self._cond:
                self._rounds -= 1
                self._cond.notify_all()

    def _chat_answering(self, r: Reservation) -> bool:
        """A chat turn is streaming, other than the turns ``r`` was asked from (a tool call's own)."""
        turns = getattr(self.residents, "turns", None)
        if r.beside_turns and turns is not None:
            return turns() > r.beside_turns
        return self.residents.busy("chat")

    def _no_room_text(self, r: Reservation) -> str:
        reading = self.meter.read()
        free = reading.free_mib if reading else "?"
        return (
            f"{r.label} needs about {r.need_mib} MiB of GPU memory and {free} MiB are free, with every "
            "model Ganjalf can unload already unloaded"
        )

    def _busy_text(self) -> str:
        running = ", ".join(x.label for x in self._running.values())
        return f"in use by {running}" if running else "models busy"

    def _start(self, r: Reservation) -> None:
        self._waiting.remove(r)
        r.state, r.started_at = "running", time.time()
        r.start_order = next(self._starts)
        reading = self.meter.read() if r.need_mib else None
        r.used_before_mib = reading.used_mib if reading else None
        self._running[r.id] = r
        logger.info(
            "gpu coordinator: %s %s started (waited %.1fs)",
            r.kind,
            r.label,
            r.started_at - r.asked_at,
        )

    def _evict(self, owner: str, r: Reservation) -> None:
        label = self.residents.label(owner)
        started = time.monotonic()
        token = _internal.set(True)
        try:
            saved = self.residents.evict(owner)
        except Exception as exc:  # noqa: BLE001 - the job waits or runs without the room
            logger.warning("gpu coordinator: could not unload %s: %s", label, exc)
            with self._cond:
                r.note = f"could not unload {label}: {exc}"
            raise NoRoom(f"could not unload {label} to make room: {exc}") from exc
        finally:
            _internal.reset(token)
        seconds = round(time.monotonic() - started, 2)
        with self._cond:
            r.evicted.append(label)
            r.timings[f"unload {label}"] = seconds
            if owner == "chat" and saved is not None:
                self._chat_out = (saved, r.account, label)
        logger.info("gpu coordinator: unloaded %s in %.2fs for %s", label, seconds, r.label)

    # --- loading the chat back ---------------------------------------------------------------------
    def note_chat_displaced(self, saved: Any, label: str) -> None:
        """The arbiter unloaded the chat for a load made inside a reservation: load it back at the end."""
        from utils.account_context import current_account
        with self._cond:
            if self._chat_out is None:
                self._chat_out = (saved, current_account(), label)

    def chat_out(self) -> bool:
        """A chat this queue unloaded is not back yet: still out, or being loaded back now."""
        with self._cond:
            return (
                self._chat_out is not None
                or self._restoring
                or any(getattr(x, "restores_chat", False) for x in self._running.values())
            )

    def _maybe_restore(self) -> None:
        with self._cond:
            if self._more or self._waiting or self._running or self._restoring:
                return
            if self._chat_out is None and not self._left:
                return
            self._restoring = True
        threading.Thread(target = self._restore, name = "gpu-coordinator-restore", daemon = True).start()

    def _clear_left(self) -> None:
        """Unload the generating models kept for a message whose generations are over."""
        with self._cond:
            left, self._left = self._left, {}
        for owner in left:
            from utils.account_context import run_as
            token = _internal.set(True)
            try:
                run_as(left[owner][1], self.residents.evict_left, owner)
            except Exception as exc:  # noqa: BLE001 - the next load evicts it anyway
                logger.warning("gpu coordinator: %s not unloaded: %s", left[owner][0], exc)
            finally:
                _internal.reset(token)

    def _settle(self) -> None:
        """Until the card's memory stops going down. A process that was just ended gives it back a moment
        later, and the chat model is placed by what is free when it loads: once it came back with 23 layers
        on the card instead of 30, and every answer after was slower."""
        ends = time.monotonic() + SETTLE_SECONDS
        before = self.meter.read()
        while before is not None and time.monotonic() < ends:
            time.sleep(0.25)
            now = self.meter.read()
            if now is None or before.used_mib - now.used_mib < SETTLED_MIB:
                return
            before = now

    def _restore(self) -> None:
        self._clear_left()
        if self._chat_out is not None:
            self._settle()
        with self._cond:
            if self._chat_out is None:
                self._restoring = False
                self._cond.notify_all()
                return
            saved, account, label = self._chat_out
        r = None
        try:
            from utils.account_context import run_as

            r = run_as(account, self._new, MODEL, f"reload {label}", None, True, None, None, None)
            r.restores_chat = True
            with self._cond:
                self._chat_out, self._chat_returning = None, label
                self._waiting.append(r)
                self._start(r)
                self._restoring = False
            token = _internal.set(True)
            inside = _inside.set(r)
            started = time.monotonic()
            try:
                done = self.residents.restore(saved, account)
            finally:
                _inside.reset(inside)
                _internal.reset(token)
            with self._cond:
                self._chat_returning = None
            r.timings[f"reload {label}"] = round(time.monotonic() - started, 2)
            if not done:
                r.note = "a model was already loaded again; nothing reloaded"
            self.end(r)
        except Exception as exc:  # noqa: BLE001 - the next chat message loads it as before
            logger.warning("gpu coordinator: could not load %s back: %s", label, exc)
            with self._cond:
                self._restoring = False
                self._chat_out = self._chat_returning = None
            if r is not None:
                r.note = f"not loaded back: {exc}"
                self.end(r, failed = True)

    # --- measuring ---------------------------------------------------------------------------------
    def _sample(self, r: Reservation) -> None:
        reading = self.meter.read()
        if reading is None:
            return
        if r.pids:
            mine = sum(mib for pid, mib in reading.processes.items() if pid in _descendants(r.pids))
            r.peak_mib = max(r.peak_mib, mine)
        r.peak_used_mib = max(r.peak_used_mib or 0, reading.used_mib)

    def _watch(self) -> None:
        with self._cond:
            if self._monitor is not None and self._monitor.is_alive():
                return
            self._monitor = threading.Thread(
                target = self._watching, name = "gpu-coordinator-meter", daemon = True
            )
            self._monitor.start()

    def _watching(self) -> None:
        while True:
            with self._cond:
                running = list(self._running.values())
                if not running:
                    self._monitor = None
                    return
            for r in running:
                with contextlib.suppress(Exception):
                    self._sample(r)
            time.sleep(1.0)

    # --- what the Lavori page shows ----------------------------------------------------------------
    def status(self) -> dict:
        reading = self.meter.read()
        with self._cond:
            waiting = sorted(self._waiting, key = lambda x: (-x.priority, x.id))
            body = {
                "measured": reading is not None,
                "gpu": (
                    {
                        "name": reading.name,
                        "totalMib": reading.total_mib,
                        "usedMib": reading.used_mib,
                        "freeMib": reading.free_mib,
                    }
                    if reading
                    else None
                ),
                "running": [x.as_dict() for x in self._running.values()],
                "waiting": [x.as_dict() for x in waiting],
                "recent": [x.as_dict() for x in list(self._history)[:10]],
                "chatUnloaded": self._chat_out[2] if self._chat_out else None,
                "agentRounds": self._rounds,
            }
        try:
            body["models"] = [self.residents.label(owner) for owner in self.residents.present()]
        except Exception:  # noqa: BLE001
            body["models"] = []
        return body

    def idle(self) -> bool:
        with self._cond:
            return not (self._waiting or self._running or self._restoring)


_lenders: list[Callable[[], Any]] = []


def when_room_is_needed(give_back: Callable[[], Any]) -> None:
    """``give_back`` frees GPU memory that is kept only to be quick, before a job or a model load looks at
    what is free. It may wait for the second its own work takes, and is called without locks."""
    if give_back not in _lenders:
        _lenders.append(give_back)


def ask_for_room() -> None:
    for give_back in list(_lenders):
        try:
            give_back()
        except Exception as exc:  # noqa: BLE001 - the job then sees what is free
            logger.warning("gpu coordinator: memory not given back: %s", exc)


_internal: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "gpu_coordinator_internal", default = False
)
_coordinator: Optional[Coordinator] = None
_make_lock = threading.Lock()


def get() -> Coordinator:
    global _coordinator
    with _make_lock:
        if _coordinator is None:
            _coordinator = Coordinator()
        return _coordinator


def reset_for_tests(coordinator: Optional[Coordinator] = None) -> None:
    global _coordinator
    with _make_lock:
        _coordinator = coordinator


def waits_its_turn() -> bool:
    """Whether a generation or a load this account asked for has not had the GPU yet."""
    from utils.account_context import current_account_id

    if _coordinator is None:
        return False
    me = current_account_id()
    with _coordinator._cond:
        return any(
            r.kind in (GENERATION, MODEL) and r.account.account_id == me
            for r in _coordinator._waiting
        )


def chat_set_aside() -> Optional[str]:
    """``Coordinator.set_aside`` of the running queue; None when nothing has used it yet."""
    return _coordinator.set_aside() if _coordinator is not None else None


def wait_for_chat(cancel_event: Any = None, seconds: float = WAIT_SECONDS) -> None:
    """Return once no chat model is on its way back: "no model is loaded" is not true of one that stepped
    aside for a moment."""
    ends = time.monotonic() + seconds
    while chat_set_aside() is not None and time.monotonic() < ends:
        if cancel_event is not None and cancel_event.is_set():
            return
        time.sleep(0.25)


def no_more(key: object, cancel: Any = None) -> None:
    """``Coordinator.no_more``; nothing to do when no queue was used."""
    if _coordinator is not None:
        _coordinator.no_more(key, cancel)


def holding() -> Optional[Reservation]:
    """The reservation this context runs inside, if any."""
    return _inside.get()


# --- the arbiter's side ----------------------------------------------------------------------------


@contextlib.contextmanager
def model_load(owner: str, loading: bool) -> Iterator[None]:
    """Around a model load (gpu_arbiter.acquire_for): it waits for a render or an encoder job to end,
    and none starts while it loads. Inside a reservation (a generation loading its model, the queue
    loading the chat back) or with nothing queued it goes straight on, as before M4."""
    coordinator = _coordinator
    if loading:
        ask_for_room()
    if not loading or coordinator is None or _inside.get() is not None or _internal.get():
        yield
        return
    with coordinator._cond:
        external = any(x.kind in EXTERNAL for x in coordinator._running.values()) or any(
            x.kind in EXTERNAL for x in coordinator._waiting
        )
    if not external:
        yield
        return
    from core.inference.gpu_arbiter import KIND_LABELS

    with coordinator.reserve(MODEL, f"load {KIND_LABELS.get(owner, owner)} model"):
        yield


def chat_displaced(llama) -> None:
    """gpu_arbiter._evict_chat, just before it unloads the chat: inside a reservation (a generation's
    load), the queue loads the chat back when it is empty. Elsewhere nothing changes."""
    coordinator = _coordinator
    r = _inside.get()
    if coordinator is None or r is None or _internal.get():
        return
    snap = _chat_snapshot()
    if snap is not None:
        coordinator.note_chat_displaced(
            (snap, _saved_context(llama)), "chat: " + str(snap.model or "model")
        )


def generation_begin(label: str) -> Reservation:
    """A generation on Ganjalf's image or video model takes the GPU from the request that starts it to
    the end of its job (``release_when_idle``). Blocking: call it off the event loop, then ``enter``."""
    return get().begin(GENERATION, label, wait = 600)


def enter(r: Reservation) -> contextvars.Token:
    """This context now runs inside ``r``: its model loads go straight on."""
    return _inside.set(r)


def release_when_idle(
    r: Reservation,
    busy: Callable[[], bool],
    *,
    failed: bool = False,
) -> None:
    """Give a generation's reservation back when its job has ended (the job runs on after the request)."""
    coordinator = get()
    if failed:
        coordinator.end(r, failed = True)
        return

    def watch() -> None:
        started = time.monotonic()
        seen = False
        while time.monotonic() - started < 6 * 3600:
            try:
                now = busy()
            except Exception:  # noqa: BLE001
                now = False
            seen = seen or now
            if not now and (seen or time.monotonic() - started > 3):
                break
            time.sleep(1.0)
        coordinator.end(r)

    threading.Thread(target = watch, name = "gpu-coordinator-generation", daemon = True).start()


def coordinated_generation(owner: str):
    """For the routes that start a generation on Ganjalf's image ("diffusion") or video model: the
    generation takes its turn in the queue (after a render a user asked for first, say) and holds the
    GPU until its job ends. Beside another generation it goes straight on: the backend answers busy
    itself, as before M4."""
    from functools import wraps

    def decorate(handler):
        @wraps(handler)
        async def wrapped(*args, **kwargs):
            import asyncio

            from core.inference.media_chat_tools import remember_server_loop

            remember_server_loop(asyncio.get_running_loop())
            coordinator = get()
            with coordinator._cond:
                beside = any(x.kind == GENERATION for x in coordinator._running.values())
            remote = getattr(kwargs.get("request"), "provider_id", None)
            if beside or remote or _inside.get() is not None:
                return await handler(*args, **kwargs)
            label = "video generation" if owner == "video" else "image generation"
            try:
                r = await asyncio.to_thread(generation_begin, label)
            except (WaitedTooLong, NoRoom) as exc:
                from fastapi import HTTPException
                raise HTTPException(status_code = 409, detail = f"The GPU is busy: {exc}") from None
            token = enter(r)
            ok = False
            try:
                result = await handler(*args, **kwargs)
                ok = True
                return result
            finally:
                _inside.reset(token)
                release_when_idle(r, lambda: _media_backend_busy(owner), failed = not ok)

        return wrapped

    return decorate


def _media_backend_busy(owner: str) -> bool:
    from core.inference.media_switch_backends import backend_busy, backend_for
    return backend_busy(backend_for(owner))
