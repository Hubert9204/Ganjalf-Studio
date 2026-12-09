# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a record of what the agents did, to look at a run from start to end.

A trace is a chat turn (its tool calls, whichever tool loop ran them) or a supervisor plan (planning,
assignment, every sub-agent's tool calls, retries, review). Events hold what was done and how it
ended: names, arguments and the start of results with credentials masked, times, token counts. The
models' text and reasoning are never recorded. Stored in the account's database
(storage/agent_work_db.py); a temporary chat has none. GANJALF_AGENT_TRACE=0 turns it off.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

MAX_ARGUMENT_CHARS = 2000
MAX_RESULT_CHARS = 600
_TURN_NAMESPACE = uuid.UUID("6c2f7d0e-5f0b-4b1e-8f55-0f2f8b1f6f10")
_SECRET_KEY_RE = re.compile(
    r"pass(?:word|wd|phrase)?$|secret|token|api[_-]?key|credential|authorization|cookie|private[_-]?key",
    re.IGNORECASE,
)

# Turns whose trace exists, so only a turn's first tool call has to create it.
_opened: set[tuple[str, str]] = set()
_model: ContextVar[Optional[str]] = ContextVar("ganjalf_trace_model", default = None)
_current: ContextVar[Optional["Span"]] = ContextVar("ganjalf_trace_span", default = None)


def enabled() -> bool:
    raw = (os.environ.get("GANJALF_AGENT_TRACE") or "").strip().lower()
    return raw not in ("0", "off", "no", "false")


def redact(value: Any, key: str = "") -> Any:
    """A copy with credentials masked: by the name of the field, then by the look of the text."""
    from utils.log_redaction import redact_log_text

    if key and _SECRET_KEY_RE.search(key) and isinstance(value, str) and value:
        return "<redacted>"
    if isinstance(value, dict):
        return {str(k): redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item, key) for item in value]
    if isinstance(value, str):
        return redact_log_text(value)
    return value


def shorten_arguments(arguments: Any) -> Any:
    """Masked arguments, long texts cut: an edit's content is in the project, not in the trace."""

    def cut(value: Any, limit: int) -> Any:
        if isinstance(value, dict):
            return {k: cut(v, limit) for k, v in value.items()}
        if isinstance(value, list):
            return [cut(item, limit) for item in value[:20]]
        if isinstance(value, str) and len(value) > limit:
            return f"{value[:limit]}... ({len(value)} chars)"
        return value

    masked = redact(arguments)
    for limit in (500, 120, 40):
        short = cut(masked, limit)
        if len(json.dumps(short, ensure_ascii = False, default = str)) <= MAX_ARGUMENT_CHARS:
            return short
    return {"shortened": json.dumps(short, ensure_ascii = False, default = str)[:MAX_ARGUMENT_CHARS]}


@dataclass(frozen = True)
class Span:
    """Where the events of the running code go: a trace, and the agent and task at work in it."""

    trace_id: Optional[str]
    agent: Optional[str] = None
    task_id: Optional[str] = None

    def add(
        self,
        kind: str,
        name: Optional[str] = None,
        *,
        status: Optional[str] = None,
        seconds: Optional[float] = None,
        closing: bool = False,
        **data: Any,
    ) -> None:
        if self.trace_id is None:
            return
        from storage import agent_work_db as db
        try:
            db.add_trace_event(
                self.trace_id,
                {
                    "kind": kind,
                    "name": name,
                    "agent": self.agent,
                    "task_id": self.task_id,
                    "status": status,
                    "duration_ms": None if seconds is None else int(seconds * 1000),
                    "closing": closing,
                    "data": redact({k: v for k, v in data.items() if v is not None}),
                },
            )
        except Exception:  # noqa: BLE001 -- a trace must never break the work it describes
            logger.debug("trace event not stored", exc_info = True)

    def child(self, agent: Optional[str], task_id: Optional[str]) -> "Span":
        return Span(self.trace_id, agent, task_id)

    def close(self, status: str) -> None:
        if self.trace_id is None:
            return
        from storage import agent_work_db as db
        try:
            db.close_trace(self.trace_id, status)
        except Exception:  # noqa: BLE001
            logger.debug("trace not closed", exc_info = True)


OFF = Span(None)


def note_model(model: Optional[str]) -> None:
    """The model this request named, for the trace of its turn."""
    _model.set(str(model) if model else None)


def start(
    session_id: Optional[str],
    *,
    kind: str,
    trace_id: Optional[str] = None,
    request_id: Optional[str] = None,
    run_id: Optional[str] = None,
    model: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> Span:
    if not enabled():
        return OFF
    from storage import agent_work_db as db
    try:
        scope = db.scope_for(session_id, thread_id)
        if not db.storable(scope):
            return OFF
        trace_id = trace_id or uuid.uuid4().hex
        db.open_trace(
            trace_id,
            scope,
            kind = kind,
            request_id = request_id,
            run_id = run_id,
            model = model or _model.get(),
        )
        return Span(trace_id)
    except Exception:  # noqa: BLE001
        logger.debug("trace not started", exc_info = True)
        return OFF


def request_id() -> Optional[str]:
    """The user message the running request answers."""
    try:
        from core.inference.file_history import current_turn
        turn = current_turn()
    except Exception:  # noqa: BLE001
        return None
    return str(turn[1]) if turn and turn[1] else None


@contextmanager
def within(span: Span) -> Iterator[Span]:
    """Tool calls made inside belong to ``span`` instead of to the chat turn."""
    token = _current.set(span)
    try:
        yield span
    finally:
        _current.reset(token)


def current(session_id: Optional[str] = None, thread_id: Optional[str] = None) -> Span:
    """The span at work, else the trace of the chat turn being served; OFF outside both."""
    span = _current.get()
    if span is not None:
        return span
    message = request_id()
    if message is None or not enabled():
        return OFF
    from utils.account_context import current_account_id

    trace_id = turn_trace_id(message)
    key = (current_account_id(), trace_id)
    if key not in _opened:
        span = start(
            session_id, kind = "chat", trace_id = trace_id, request_id = message, thread_id = thread_id
        )
        if span.trace_id is None:
            return OFF
        if len(_opened) > 1000:
            _opened.clear()
        _opened.add(key)
    return Span(trace_id)


def turn_trace_id(message_id: str) -> str:
    """The trace of the chat turn that answers ``message_id``, as ``current`` names it."""
    return uuid.uuid5(_TURN_NAMESPACE, str(message_id)).hex


def resume_turn(message_id: Optional[str]) -> None:
    """A request for a turn that already has an ended trace (a reply continued): running again."""
    if not message_id or not enabled():
        return
    from storage import agent_work_db as db

    try:
        db.reopen_chat_trace(turn_trace_id(message_id))
    except Exception:  # noqa: BLE001 -- a trace must never break the work it describes
        logger.debug("trace not reopened", exc_info = True)


def end_turn(message_id: Optional[str], status: str) -> None:
    """The reply streamed straight to the browser ended: no generation run records it, so without
    this its trace would read as running until the server restarts."""
    if not message_id or not enabled():
        return
    from storage import agent_work_db as db

    try:
        db.end_chat_trace(turn_trace_id(message_id), status)
    except Exception:  # noqa: BLE001
        logger.debug("trace not ended", exc_info = True)


def tool_call(span: Span, name: str, arguments: Any, result: Any, seconds: float) -> None:
    """One executed tool call."""
    if span.trace_id is None:
        return
    from core.inference.tool_loop_controller import is_tool_error

    text = result if isinstance(result, str) else str(result)
    failed = is_tool_error(text)
    # Masked whole, then cut: half a credential no longer looks like one.
    shown = redact(text[:20_000])[:MAX_RESULT_CHARS]
    span.add(
        "tool",
        name,
        status = "error" if failed else "ok",
        seconds = seconds,
        arguments = shorten_arguments(arguments),
        result = shown,
        result_chars = len(text),
    )
