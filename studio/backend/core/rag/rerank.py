# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the passages a search found, put in order by a model that reads the question beside each one.

The two legs of a search compare words, and vectors made without knowing the question: the page that answers is
often among the first forty and not among the first five. A cross-encoder reads the pair and says how well the
one answers the other. It reads only what the search has already found, so it can bring nothing an account may
not see, and it writes nothing.

It runs on the llama-server Ganjalf already has, started when a search needs it and stopped when none has for a
while. The GPU is used only in room that is free at that moment (gpu_coordinator.take_beside) and given back
before anything else is loaded there: no chat, picture or video steps aside for it. Otherwise the processor does
it, within RERANK_SECONDS; the passages it does not reach keep the order they had. With the model missing, turned
off or failing, the search is the one there was before, and ``Outcome.why`` says why."""

from __future__ import annotations

import logging
import math
import os
import struct
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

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
# How long it stays loaded unused. On the card that room is wanted by others.
_IDLE_SECONDS = {True: 60.0, False: 600.0}
# After a failure, how long searches do without it.
_REST_SECONDS = 120.0
_START_SECONDS = 30.0


@dataclass
class Outcome:
    """``scores``: one for each passage, None for those not reached; empty when nothing was put in order."""

    scores: list[Optional[float]] = field(default_factory = list)
    device: Optional[str] = None
    seconds: float = 0.0
    why: Optional[str] = None
    # MiB free on the card and MiB it would have taken, when that is why the processor did it.
    no_room: Optional[tuple[int, int]] = None

    def as_dict(self) -> dict:
        return {
            "read": sum(score is not None for score in self.scores),
            "asked": len(self.scores),
            "device": self.device,
            "seconds": round(self.seconds, 2),
            "why": self.why,
            "noRoom": list(self.no_room) if self.no_room else None,
        }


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
    _FLAG = "--rerank"

    def __init__(self) -> None:
        super().__init__()
        self.wants_gpu = False
        self.no_room: Optional[tuple[int, int]] = None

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

    def _wait_for_health(
        self,
        timeout: float,
        interval: float = 0.1,
    ) -> bool:
        return super()._wait_for_health(min(timeout, _START_SECONDS), interval)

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
        is over, or a processor has done its share."""
        out: list[Optional[float]] = [None] * len(pairs)
        together = _AT_ONCE[self._on_gpu]
        most = len(pairs) if self._on_gpu else min(len(pairs), config.RERANK_CPU_CANDIDATES)
        for start in range(0, most, together):
            places: dict[str, list[int]] = {}
            for place in range(start, min(most, start + together)):
                places.setdefault(pairs[place][0], []).append(place)
            for question, some in places.items():
                left = until - time.monotonic()
                if left <= 0:
                    return out
                try:
                    found = self._some(question, [pairs[place][1] for place in some], left)
                except TimeoutError:
                    return out
                for place, score in zip(some, found):
                    out[place] = score
        return out

    def _some(self, question: str, passages: Sequence[str], seconds: float) -> list[float]:
        import httpx

        for share in (1.0, 0.4):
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
                    timeout = max(0.5, seconds),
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


_server: Optional[_Reranker] = None
_server_lock = threading.Lock()
_timer: Optional[threading.Timer] = None
_rest_until = 0.0
_last: Optional[dict] = None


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


def _models_moving() -> bool:
    """A model is being put on the GPU, by what is free there."""
    from core.inference import gpu_arbiter
    from core.inference.llama_cpp import chat_load_active

    return chat_load_active() or any(
        gpu_arbiter._media_loading(owner) for owner in (gpu_arbiter.DIFFUSION, gpu_arbiter.VIDEO)
    )


def _card(server: _Reranker, path: str):
    """A reservation for a few seconds of the GPU, or None: the processor then."""
    if config.embed_device_preference() == "cpu" or server._force_cpu:
        return None
    from core.inference import gpu_coordinator

    if _models_moving():
        return None
    there = server._process_alive() and server._on_gpu
    need = 0 if there else _on_card_mib(path)
    queue = gpu_coordinator.get()
    card = queue.take_beside(gpu_coordinator.SEARCH, "search results", need, margin_mib = _MARGIN_MIB)
    server.no_room = None
    if card is None and need and (reading := queue.meter.read()) is not None:
        if reading.free_mib < need + _MARGIN_MIB:
            server.no_room = (reading.free_mib, need + _MARGIN_MIB)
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


def _order(pairs: Sequence[tuple[str, str]], until: float) -> Outcome:
    global _server
    with _server_lock:
        if _server is None or _server._closed:
            _server = _Reranker()
        server = _server
    # One search at a time; one that would wait past its time keeps the order it has.
    if not server._serve_lock.acquire(timeout = max(0.0, until - time.monotonic())):
        return Outcome(why = "other searches were using it")
    try:
        with server._operation():
            path = model_path()
            if path is None:
                raise NotOnDisk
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
    finally:
        server._serve_lock.release()
        _stop_later(server)
    if not any(score is not None for score in scores):
        return Outcome(device = device, why = "no passage was read in time")
    return Outcome(
        scores = scores, device = device, no_room = server.no_room if device == "cpu" else None
    )


def _stop_later(server: _Reranker) -> None:
    global _timer
    with _server_lock:
        if _timer is not None:
            _timer.cancel()
        _timer = threading.Timer(_IDLE_SECONDS[server._on_gpu], release)
        _timer.daemon = True
        _timer.start()


def release() -> bool:
    """Stops it, once the search it is at work on has its answer."""
    global _server
    with _server_lock:
        server, _server = _server, None
    if server is None:
        return False
    server._shutdown()
    return True


def give_back_gpu() -> None:
    """For gpu_coordinator: a model is about to be loaded, or another job needs the card."""
    server = _server
    if server is not None and (server._on_gpu or server.wants_gpu):
        release()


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
