# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the passages a search found, put in order by a model that reads the question beside each one.

The two legs of a search compare words, and vectors made without knowing the question: the page that answers is
often among the first forty and not among the first five. A cross-encoder reads the pair and says how well the
one answers the other. It reads only what the search has already found, so it can bring nothing an account may
not see, and it writes nothing.

It runs on the llama-server Ganjalf already has, started when a search needs it and stopped when none has for a
while. The GPU is used only in room that is free at that moment (gpu_coordinator.take_beside) and given back
before anything else is loaded there: no chat, picture or video steps aside for it. Otherwise the processor does
it. With the model missing, turned off or failing, the search is the one there was before, and ``Outcome.why``
says why.

A search has RERANK_SECONDS for all of it: its turn, the start of the engine, every request and every second
try have what is left of them. Past that, the passages not reached keep the order they had (``partial``), and an
engine that has not started is stopped. The searches and the stops take turns (``_turn``), so there is one engine
at the most, and none starts while another is ending. Whoever needs the card cuts the search that has it: it ends
at the passage it is at."""

from __future__ import annotations

import contextlib
import logging
import math
import os
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

from utils.gpu_memory_events import invalidates_gpu_memory
from utils.process_lifetime import forget_pid

from . import config
from .embed_llama_server import LlamaServerBackend, _embed_host, _skip_gguf_value

logger = logging.getLogger(__name__)

# One pair, question and passage, must fit: passages are cut at 500 tokens when they are indexed.
_PAIR_TOKENS = 1024
_QUESTION_TOKENS = 200
_SLOTS = 4
# Read together: as many as the slots, so that a slow computer stops soon after its time.
_AT_ONCE = {True: 16, False: 4}
# Beside the weights on the card: the driver's own part and the work space, as measured on an RTX 4060.
_WORK_MIB = 120
# Left free beside it. It stays there a minute, and is the first to go.
_MARGIN_MIB = 128
# Asked of a chat model as it is loaded, on top of the two above: what the screen and the chat's own work take after.
# Measured on the RTX 4060: 512 MiB left free by the load were 425 an hour later.
_GROWTH_MIB = 96
# A processor that has not read the first passages by then is taken by other work, and would not read enough of them
# in all of a search's time: seen live with two chats answering, twelve seconds for nothing.
_FIRST_READ_SECONDS = 5.0
# How long it stays loaded unused. On the card that room is wanted by others.
_IDLE_SECONDS = {True: 60.0, False: 600.0}
# After a failure, how long searches do without it.
_REST_SECONDS = 120.0
# To end when asked, before it is killed. It has nothing to save.
_END_SECONDS = 1.0


@dataclass
class Outcome:
    """``scores``: one for each passage, None for those not reached; empty when nothing was put in order."""

    scores: list[Optional[float]] = field(default_factory = list)
    device: Optional[str] = None
    seconds: float = 0.0
    why: Optional[str] = None
    # MiB free on the card and MiB it would have taken, when that is why the processor did it.
    no_room: Optional[tuple[int, int]] = None
    # Why the processor did it, whatever the reason.
    not_on_card: Optional[str] = None

    @property
    def read(self) -> int:
        return sum(score is not None for score in self.scores)

    def as_dict(self) -> dict:
        return {
            "partial": 0 < self.read < len(self.scores),
            "read": self.read,
            "asked": len(self.scores),
            "device": self.device,
            "seconds": round(self.seconds, 2),
            "why": self.why,
            "noRoom": list(self.no_room) if self.no_room else None,
            "notOnCard": self.not_on_card,
        }


_NEEDED = "its room was needed for something else"


class NotOnDisk(RuntimeError):
    pass


def model_reference() -> tuple[Optional[str], str]:
    """(repo, file) in the Hugging Face cache, or (None, path)."""
    given = config.RERANK_MODEL.strip()
    repo, colon, name = given.partition(":")
    if colon and name.lower().endswith(".gguf") and repo.count("/") == 1 and "\\" not in given:
        return repo, name
    return None, given


def model_path() -> Optional[str]:
    """The model on this disk, or None. No network is ever asked here."""
    repo, name = model_reference()
    if repo is None:
        path = Path(name).expanduser()
    else:
        snapshot = LlamaServerBackend._cached_snapshot_dir(repo)
        if snapshot is None:
            return None
        path = snapshot / name
    try:
        return str(path) if path.is_file() else None
    except OSError:
        return None


def _on_card_mib(path: str) -> int:
    """What the model takes of the GPU. The table of words, half of a multilingual model, stays in RAM."""
    found = os.stat(path)
    return max(0, found.st_size - _word_table(path, found.st_mtime_ns)) // 2**20 + _WORK_MIB


@lru_cache(maxsize = 4)
def _word_table(path: str, _mtime_ns: int) -> int:
    """Bytes of the table of words: from where it starts to where the next tensor does."""
    try:
        with open(path, "rb") as f:
            magic, _version, tensors, values = struct.unpack("<4sIQQ", f.read(24))
            if magic != b"GGUF":
                return 0
            for _ in range(values):
                f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                _skip_gguf_value(f, struct.unpack("<I", f.read(4))[0])
            starts = {}
            for _ in range(tensors):
                name = f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8")
                sides = struct.unpack("<I", f.read(4))[0]
                starts[name] = struct.unpack("<IQ", f.read(8 * sides + 12)[8 * sides :])[1]
        words = starts["token_embd.weight"]
        return min(start for start in starts.values() if start > words) - words
    except Exception:  # noqa: BLE001 - then room for all of it is asked for
        logger.debug("the size of the word table could not be read", exc_info = True)
        return 0


class _Reranker(LlamaServerBackend):
    """The embedder's subprocess (key, health, crash record, shutdown) with another model and another job."""

    _ROLE = "reranker"

    def __init__(self) -> None:
        super().__init__()
        # Of the search at work: when its time is over.
        self.until = 0.0
        self.wants_gpu = False
        self.no_room: Optional[tuple[int, int]] = None
        self.not_on_card: Optional[str] = None

    def _use_gpu(self) -> bool:
        return self.wants_gpu and not self._force_cpu

    def _resolve_model_path(self, model_name: Optional[str] = None) -> str:
        path = model_path()
        if path is None:
            raise NotOnDisk("the model that puts the results in order is not on this computer")
        self._model_path, self._model_repo = path, path
        return path

    def _current(self, model_name: Optional[str] = None) -> bool:
        from utils.llama_cpp_path_settings import custom_llama_cpp_path_revision
        return (
            self._process_alive()
            and self._model_path == model_path()
            and self._on_gpu == self._use_gpu()
            and self._binary_path_revision == custom_llama_cpp_path_revision()
        )

    def _assert_embedding_support(self, binary: str) -> None:
        """An engine too old for this says so by not starting; asking it first would take its time."""

    def _over(self) -> bool:
        return time.monotonic() >= self.until or _wanted_back()

    def _wait_for_health(
        self,
        timeout: float,
        interval: float = 0.05,
    ) -> bool:
        """As long as the search has time. An engine not ready by then is ended: the next search, with the file
        already in memory, starts it sooner."""
        import httpx

        from core.inference.llama_cpp import LlamaCppBackend

        while self._process_alive():
            if self._over():
                self._kill_process(at_once = True)
                raise TimeoutError("the reranker did not start in time")
            try:
                seconds = max(0.01, min(1.0, self.until - time.monotonic()))
                answer = httpx.get(f"{self._base_url}/health", timeout = seconds, trust_env = False)
                if answer.status_code == 200:
                    return LlamaCppBackend._health_listener_is_ours(
                        self._process, self._port, _embed_host(config.EMBED_HOST)
                    )
            except httpx.TransportError:
                pass
            time.sleep(interval)
        logger.error("the reranker ended while starting (code %s)", self._process.returncode)
        return False

    @invalidates_gpu_memory("reranker stop")
    def _kill_process(self, at_once: bool = False) -> None:
        """Returns when it has ended, and says so if it does not: another one must not start beside it."""
        process = self._process
        if process is None:
            return
        if not at_once:
            process.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout = _END_SECONDS)
        if process.poll() is None:
            process.kill()
            process.wait(timeout = 5)
        forget_pid(process.pid)
        self._process = None
        if self._stdout_thread is not None:
            self._stdout_thread.join(timeout = 1)
            self._stdout_thread = None

    def _build_cmd(
        self,
        binary: str,
        model_path: str,
        port: int,
        *,
        use_gpu: bool,
        pooling: Optional[str] = None,
    ) -> list[str]:
        size = str(_PAIR_TOKENS)
        return [
            *(binary, "-m", model_path),
            *("--host", _embed_host(config.EMBED_HOST), "--port", str(port)),
            *("--rerank", "--fit", "off", "-np", str(_SLOTS)),
            *("-c", str(_PAIR_TOKENS * _SLOTS), "-b", size, "-ub", size),
            *("-ngl", "-1" if use_gpu else "0"),
        ]

    def scores(self, pairs: Sequence[tuple[str, str]], until: float) -> list[Optional[float]]:
        """Reads the (question, passage) pairs in the order given, a few at a time, until all are read, the time
        is over, the card is needed, or a processor has done its share."""
        self.until = until
        out: list[Optional[float]] = [None] * len(pairs)
        together = _AT_ONCE[self._on_gpu]
        most = len(pairs) if self._on_gpu else min(len(pairs), config.RERANK_CPU_CANDIDATES)
        for start in range(0, most, together):
            places: dict[str, list[int]] = {}
            for place in range(start, min(most, start + together)):
                places.setdefault(pairs[place][0], []).append(place)
            for question, some in places.items():
                if self._over():
                    return out
                if not self._on_gpu and not any(score is not None for score in out):
                    self.until = min(until, time.monotonic() + _FIRST_READ_SECONDS)
                try:
                    found = self._some(question, [pairs[place][1] for place in some])
                except TimeoutError:
                    return out
                finally:
                    self.until = until
                for place, score in zip(some, found):
                    out[place] = score
        return out

    def _some(self, question: str, passages: Sequence[str]) -> list[float]:
        import httpx

        for share in (1.0, 0.4):
            left = self.until - time.monotonic()
            if left <= 0:
                raise TimeoutError
            room = int((_PAIR_TOKENS - _QUESTION_TOKENS - 8) * share)
            body = {
                "query": _cut(question, _QUESTION_TOKENS),
                "documents": [_cut(text, room) or "-" for text in passages],
            }
            try:
                answer = self._client.post(
                    f"{self._base_url}/v1/rerank",
                    json = body,
                    headers = self._auth_headers(),
                    timeout = left,
                )
            except httpx.TimeoutException as exc:
                raise TimeoutError from exc
            if answer.status_code == 200 or "too large" not in answer.text:
                break
        answer.raise_for_status()
        found = {row["index"]: float(row["relevance_score"]) for row in answer.json()["results"]}
        scores = [found[number] for number in range(len(passages))]
        if not all(math.isfinite(score) for score in scores):
            raise RuntimeError("the reranker answered with something that is not a number")
        return scores


def _cut(text: str, tokens: int) -> str:
    """The beginning of ``text``, surely within ``tokens``: a word is some letters, a symbol or an ideogram may
    be a token by itself."""
    spent = 0.0
    for place, letter in enumerate(text):
        spent += 0.0 if letter.isspace() else 0.4 if letter.isascii() and letter.isalpha() else 0.8
        if spent > tokens:
            return text[:place]
    return text


# Held by the search at work, or by whoever stops the engine, until the engine has ended: ``_server`` and
# ``_timer`` change only under it.
_turn = threading.Lock()
_server: Optional[_Reranker] = None
_timer: Optional[threading.Timer] = None
# How many want the engine stopped now. The search at work ends at its next passages, and none begins.
_asking = 0
_asking_lock = threading.Lock()
_rest_until = 0.0
_last: Optional[dict] = None


def _wanted_back() -> bool:
    return _asking > 0


def _why_not() -> Optional[str]:
    if config.RERANK_OFF:
        return "off (RAG_RERANK)"
    from utils.rerank_settings import rerank_enabled

    if not rerank_enabled():
        return "off"
    if model_path() is None:
        return "model not on this computer"
    if time.monotonic() < _rest_until:
        return "it has just failed"
    return None


def available() -> bool:
    return _why_not() is None


def room_mib() -> int:
    """What a chat model being loaded does well to leave on the card for the searches; 0 when they do not use it.
    Without it a search beside a model with its experts in RAM goes to the processor, which that model fills."""
    if config.embed_device_preference() == "cpu" or not available():
        return 0
    path = model_path()
    return 0 if path is None else _on_card_mib(path) + _MARGIN_MIB + _GROWTH_MIB


def _models_moving() -> bool:
    """A model is being put on the GPU, by what is free there."""
    from core.inference import gpu_arbiter
    from core.inference.llama_cpp import chat_load_active

    return chat_load_active() or any(
        gpu_arbiter._media_loading(owner) for owner in (gpu_arbiter.DIFFUSION, gpu_arbiter.VIDEO)
    )


def _card(server: _Reranker, path: str):
    """A reservation for a few seconds of the GPU, or None: the processor then."""
    server.no_room = server.not_on_card = None
    if config.embed_device_preference() == "cpu" or server._force_cpu:
        server.not_on_card = "the processor was chosen"
        return None
    from core.inference import gpu_coordinator

    if _models_moving():
        server.not_on_card = "a model was being loaded"
        return None
    there = server._process_alive() and server._on_gpu
    need = 0 if there else _on_card_mib(path)
    queue = gpu_coordinator.get()
    card = queue.take_beside(gpu_coordinator.SEARCH, "search results", need, margin_mib = _MARGIN_MIB)
    if card is None:
        server.not_on_card = "the card was taken by another job"
        if need and (reading := queue.meter.read()) is not None:
            if reading.free_mib < need + _MARGIN_MIB:
                server.no_room = (reading.free_mib, need + _MARGIN_MIB)
                server.not_on_card = (
                    f"{reading.free_mib} MiB free of the {need + _MARGIN_MIB} it needs"
                )
    return card


def order(pairs: Sequence[tuple[str, str]], seconds: Optional[float] = None) -> Outcome:
    """How well each passage answers the question it is paired with. Never raises: see ``Outcome.why``."""
    global _last, _rest_until
    started = time.monotonic()
    why = _why_not()
    if why is not None or len(pairs) < 2 or not all(question.strip() for question, _ in pairs):
        return _done(Outcome(why = why or "nothing to put in order"))
    until = started + (config.RERANK_SECONDS if seconds is None else seconds)
    try:
        outcome = _order(pairs, until)
    except NotOnDisk:
        outcome = Outcome(why = "model not on this computer")
    except TimeoutError:
        if _wanted_back():
            outcome = Outcome(why = _NEEDED)
        else:
            logger.warning("the reranker did not start within a search's time")
            _rest_until = time.monotonic() + _REST_SECONDS
            outcome = Outcome(why = "it did not start in time")
    except Exception as exc:  # noqa: BLE001 - the search goes on as it was
        logger.warning("search results were not put in order", exc_info = True)
        _rest_until = time.monotonic() + _REST_SECONDS
        outcome = Outcome(why = f"it failed: {type(exc).__name__}")
    outcome.seconds = time.monotonic() - started
    return _done(outcome)


def _done(outcome: Outcome) -> Outcome:
    global _last
    if outcome.device is not None or (outcome.why or "").startswith("it failed"):
        _last = {**outcome.as_dict(), "at": time.time()}
    return outcome


def _take_turn(until: float) -> bool:
    """False when the time is over first. Whoever wants the engine stopped goes before a search."""
    while (left := until - time.monotonic()) > 0:
        if _wanted_back():
            time.sleep(min(0.01, left))
        elif _turn.acquire(timeout = min(0.25, left)):
            if not _wanted_back():
                return True
            _turn.release()
    return False


def _order(pairs: Sequence[tuple[str, str]], until: float) -> Outcome:
    if not _take_turn(until):
        return Outcome(why = "other searches were using it")
    try:
        _forget_timer()
        server = _engine()
        server.until = until
        try:
            return _read(server, pairs, until)
        finally:
            server.wants_gpu = server._on_gpu
            _stop_later(server)
    finally:
        _turn.release()


def _engine() -> _Reranker:
    """The one there is, or a new one. Under ``_turn``."""
    global _server
    if _server is not None and _server._closed:
        _server._kill_process()  # its end had failed; raises if it still does
        _server = None
    if _server is None:
        _server = _Reranker()
    return _server


def _read(server: _Reranker, pairs: Sequence[tuple[str, str]], until: float) -> Outcome:
    path = model_path()
    if path is None:
        raise NotOnDisk
    # Said before the card is asked for: who needs it from now on knows whom to ask (give_back_gpu).
    server.wants_gpu = True
    card = _card(server, path)
    try:
        server.wants_gpu = card is not None
        server._ensure_ready()
        if card is not None and server._process is not None:
            card.attach(server._process.pid)
        scores = server.scores(pairs, until)
        device = "gpu" if server._on_gpu else "cpu"
    finally:
        if card is not None:
            from core.inference import gpu_coordinator
            gpu_coordinator.get().end(card)
    if not any(score is not None for score in scores):
        return Outcome(
            device = device, why = _NEEDED if _wanted_back() else "no passage was read in time"
        )
    return Outcome(
        scores = scores,
        device = device,
        no_room = server.no_room if device == "cpu" else None,
        not_on_card = server.not_on_card if device == "cpu" else None,
    )


def _forget_timer() -> None:
    """Under ``_turn``. One that has already gone off finds that it is no longer the timer."""
    global _timer
    if _timer is not None:
        _timer.cancel()
        _timer = None


def _stop_later(server: _Reranker) -> None:
    """Under ``_turn``."""
    global _timer
    mine = threading.Timer(_IDLE_SECONDS[server._on_gpu], lambda: _unused(mine))
    mine.daemon = True
    _timer = mine
    mine.start()


def _unused(timer: threading.Timer) -> None:
    """A search that has the turn sets a timer of its own when it ends: nothing to wait for."""
    if not _turn.acquire(blocking = False):
        return
    try:
        if timer is _timer:
            _end()
    except Exception:  # noqa: BLE001 - tried again by the next search
        logger.warning("the unused reranker was not stopped", exc_info = True)
    finally:
        _turn.release()


def _end() -> bool:
    """Under ``_turn``: forgets the engine once it has ended, not before."""
    global _server
    _forget_timer()
    if _server is None:
        return False
    _server._shutdown()
    _server = None
    return True


def release(on_card_only: bool = False) -> bool:
    """Stops the engine. A search at work ends at the passages it is reading, so the wait is short; it is never
    longer than a search's time and a little more, after which this gives up."""
    global _asking
    with _asking_lock:
        _asking += 1
    try:
        if not _turn.acquire(timeout = config.RERANK_SECONDS + 3 * _END_SECONDS):
            logger.warning("the reranker was not stopped: a search still has it")
            return False
        try:
            if on_card_only and (_server is None or not _server._on_gpu):
                return False
            return _end()
        finally:
            _turn.release()
    finally:
        with _asking_lock:
            _asking -= 1


def give_back_gpu() -> None:
    """For gpu_coordinator: a model is about to be loaded, or another job needs the card. Work on the processor is
    left alone."""
    server = _server
    if server is not None and server.wants_gpu:
        release(on_card_only = True)


def status() -> dict:
    repo, name = model_reference()
    path = model_path()
    server = _server
    alive = server is not None and server._process_alive()
    return {
        "repo": repo,
        "file": name,
        "on_disk": path is not None,
        "size_bytes": os.path.getsize(path) if path else None,
        "loaded": alive,
        "device": ("gpu" if server._on_gpu else "cpu") if alive else None,
        "last": _last,
    }


def _register() -> None:
    from core.inference import gpu_coordinator
    gpu_coordinator.when_room_is_needed(give_back_gpu)


_register()
