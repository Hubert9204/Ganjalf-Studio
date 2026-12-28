# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: after a long answer the engine reads it back at once, not when the next message comes.

What a model wrote and what is sent back to it are the same text, but not always the same tokens: in a long
program one word is cut in two places. A plain model goes on from there; a hybrid one can only go back to a
checkpoint, and llama.cpp keeps those of an answer only for its last 3,000 tokens. Seen live: one token differed
at 12,086 of 16,377 and the next message, one line long, read 9,523 tokens again: 22 seconds before the first
word.

So when the answer is done and nothing else runs, the same chat is sent once more with nothing to write. Where the
tokens are the same this costs a few milliseconds; where they are not, the reading happens while the user reads.
It never holds anything up: work of another chat stops it, and the next message of the same chat waits for what
is left of the reading, which it would have had to do itself.

``GANJALF_READ_AHEAD=0`` turns it off.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Optional

from loggers import get_logger

logger = get_logger(__name__)

# Under this many tokens of answer the reading takes a couple of seconds at most.
MIN_ANSWER_TOKENS = 1500
# How long to wait for the answer's own request to be over, and for a reading under way.
_IDLE_WAIT_S = 5.0
_MAX_WAIT_S = 180.0
# The user's next message, not known yet: the engine keeps a checkpoint just before it.
_NEXT = {"role": "user", "content": "."}

_lock = threading.Lock()
_running: "Optional[_Reading]" = None


class _Reading:
    def __init__(self, backend: Any, url: str, payload: dict):
        self.backend, self.url, self.payload = backend, url, payload
        self.messages = payload["messages"][:-1]
        self.stop = threading.Event()
        self.done = threading.Event()


def enabled() -> bool:
    return (os.environ.get("GANJALF_READ_AHEAD") or "1").strip().lower() not in (
        "0",
        "false",
        "off",
    )


def _has_media(messages: list) -> bool:
    return any(
        isinstance(part, dict) and part.get("type") != "text"
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
    )


def payload_for(sent: dict, answer: dict, preserve_thinking: Optional[bool]) -> Optional[dict]:
    """The last request of the turn, with its answer and an empty next message, and nothing to write. None when
    the next message would not start from the same place."""
    messages = [*(sent.get("messages") or []), answer, _NEXT]
    if (
        sent.get("cache_prompt") is False
        or sent.get("continue_final_message")
        or not str(answer.get("content") or "").strip()
        or _has_media(messages)
    ):
        return None
    payload = {
        key: value
        for key, value in sent.items()
        if key
        not in (
            "stream_options",
            "verbose",
            "response_fields",
            "timings_per_token",
            "stop",
            "logit_bias",
            "thinking_budget_tokens",
        )
    }
    payload.update(messages = messages, max_tokens = 0, stream = True, return_progress = True)
    if payload.get("tool_choice") not in (None, "auto", "none"):
        payload["tool_choice"] = "auto"
    if preserve_thinking is not None:
        payload["chat_template_kwargs"] = {
            **(payload.get("chat_template_kwargs") or {}),
            "preserve_thinking": preserve_thinking,
        }
    return payload


def _others_busy() -> bool:
    from core.rag import conversation_archive as archive
    return archive._inference_depth > 0 or archive._other_work_busy()


def start(backend: Any, url: str, payload: Optional[dict], answer_tokens: int) -> bool:
    """Read the chat in the background. Never raises, never waits."""
    global _running
    if payload is None or not enabled() or int(answer_tokens or 0) < MIN_ANSWER_TOKENS:
        return False
    reading = _Reading(backend, url, payload)
    with _lock:
        if _running is not None and not _running.done.is_set():
            return False
        _running = reading
    threading.Thread(target = _read, args = (reading,), name = "read-ahead", daemon = True).start()
    return True


def _read(reading: _Reading) -> None:
    import httpx
    began = time.monotonic()
    try:
        while _others_busy():
            if time.monotonic() - began > _IDLE_WAIT_S or reading.stop.wait(0.05):
                return
        with httpx.Client(
            trust_env = False, limits = httpx.Limits(max_keepalive_connections = 0)
        ) as client:
            with reading.backend._stream_with_retry(
                client,
                reading.url,
                reading.payload,
                reading.stop,
                headers = reading.backend._auth_headers,
                first_token_deadline = time.monotonic() + _MAX_WAIT_S,
            ) as response:
                if response.status_code != 200:
                    logger.info("read ahead: the engine answered %s", response.status_code)
                    return
                for _chunk in response.iter_raw():
                    if reading.stop.is_set():
                        return
        logger.info("read ahead: the chat was read back in %.1f s", time.monotonic() - began)
    except Exception as exc:  # noqa: BLE001 -- the next message reads what this did not
        logger.debug("read ahead stopped: %s", type(exc).__name__)
    finally:
        reading.done.set()


def make_way(
    backend: Any,
    messages: list,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    """Before a request to the engine: a reading of the same chat is let finish, any other is stopped."""
    reading = _running
    if reading is None or reading.done.is_set() or reading.backend is not backend:
        return
    if messages[: len(reading.messages)] == reading.messages:
        until = time.monotonic() + _MAX_WAIT_S
        while time.monotonic() < until and not (cancel_event is not None and cancel_event.is_set()):
            if reading.done.wait(0.1):
                return
    reading.stop.set()
