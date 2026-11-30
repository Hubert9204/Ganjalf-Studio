# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the parts of the /v1/messages contract a local engine can honour, kept in one place.

* **Prompt-cache breakpoints** (``cache_control``): at most 4, a 1h entry may not follow a 5m one.
  A local llama-server caches the longest reused prefix of the slot, not named breakpoints, so the
  usage split is derived: the prompt share up to the last breakpoint is what a breakpoint covers;
  of it, what llama-server reused is ``cache_read_input_tokens`` and the rest
  ``cache_creation_input_tokens``; tokens after the last breakpoint stay ``input_tokens``. The
  three still sum to the prompt. TTLs are accepted, not enforced: the slot lives until it is reused.
* **context_management** edits run on the request before it reaches the engine:
  ``clear_thinking_20251015`` (keep the last N assistant turns' thinking),
  ``clear_tool_uses_20250919`` (replace old tool results once a token trigger is passed) and
  ``compact_20260112`` (handed to Studio's own summarising compaction). The applied edits are
  reported back as ``context_management.applied_edits``.
* **Thinking signatures**: every thinking block Studio emits carries a signature (HMAC of its
  text), streamed as a ``signature_delta`` before the block closes, so strict clients replay it.

Per-request state travels in a ContextVar, set by the route and read by the stream emitters.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import os
import secrets
from contextvars import ContextVar
from typing import Any, Callable, Optional

MAX_CACHE_BREAKPOINTS = 4
_TTL_ORDER = {"1h": 2, "5m": 1}
_CHARS_PER_TOKEN = 4

_STATE: ContextVar[Optional[dict]] = ContextVar("ganjalf_anthropic_contract", default = None)


def begin_request() -> dict:
    state: dict = {"cache_share": None, "applied_edits": []}
    _STATE.set(state)
    return state


def state() -> Optional[dict]:
    return _STATE.get()


# ---------------------------------------------------------------------------------------------
# cache_control breakpoints


def _blocks_with_cache(value: Any) -> list[dict]:
    if isinstance(value, dict):
        return [value] if isinstance(value.get("cache_control"), dict) else []
    if isinstance(value, list):
        return [
            item
            for item in value
            if isinstance(item, dict) and isinstance(item.get("cache_control"), dict)
        ]
    return []


def _prompt_parts(system: Any, tools: Any, messages: Any) -> list[tuple[str, bool, str]]:
    """The request in cache-prefix order (tools, system, messages) as (text, breakpoint, ttl)."""
    parts: list[tuple[str, bool, str]] = []

    def add(item: Any) -> None:
        marked = isinstance(item, dict) and isinstance(item.get("cache_control"), dict)
        ttl = str(item["cache_control"].get("ttl") or "5m") if marked else ""
        text = item if isinstance(item, str) else json.dumps(item, default = str, ensure_ascii = False)
        parts.append((text, marked, ttl))

    for tool in tools or []:
        add(tool)
    if isinstance(system, list):
        for block in system:
            add(block)
    elif system:
        add(system)
    for message in messages or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and content:
            for block in content:
                add(block)
        else:
            add(message)
    return parts


def cache_breakpoint_problem(system: Any, tools: Any, messages: Any) -> Optional[str]:
    """Anthropic's own rules, so a request that would 400 there also 400s here."""
    marks = [
        (marked, ttl) for _text, marked, ttl in _prompt_parts(system, tools, messages) if marked
    ]
    if len(marks) > MAX_CACHE_BREAKPOINTS:
        return (
            f"A maximum of {MAX_CACHE_BREAKPOINTS} blocks with cache_control may be provided. "
            f"Found {len(marks)}."
        )
    previous = None
    for _marked, ttl in marks:
        if ttl not in _TTL_ORDER:
            return f"cache_control.ttl must be '5m' or '1h', not {ttl!r}."
        if previous is not None and _TTL_ORDER[ttl] > _TTL_ORDER[previous]:
            return "A 1h cache_control entry must come before any 5m entry."
        previous = ttl
    return None


def cache_breakpoint_share(system: Any, tools: Any, messages: Any) -> Optional[float]:
    """Share of the prompt (by characters) up to and including the last breakpoint; None if none."""
    parts = _prompt_parts(system, tools, messages)
    last = max((index for index, (_t, marked, _ttl) in enumerate(parts) if marked), default = -1)
    if last < 0:
        return None
    total = sum(len(text) for text, _m, _t in parts) or 1
    covered = sum(len(text) for text, _m, _t in parts[: last + 1])
    return min(1.0, covered / total)


def split_prompt_tokens(prompt: int, cached: int, share: Optional[float]) -> tuple[int, int, int]:
    """(input_tokens, cache_creation_input_tokens, cache_read_input_tokens), summing to ``prompt``."""
    prompt = max(0, int(prompt or 0))
    cached = max(0, min(prompt, int(cached or 0)))
    if share is None:
        return prompt - cached, 0, cached
    covered = int(round(prompt * share))
    read = min(cached, covered)
    creation = covered - read
    # What llama-server reused past the last breakpoint is still a read (it was cached).
    extra_read = max(0, cached - covered)
    return prompt - covered - extra_read, creation, read + extra_read


# ---------------------------------------------------------------------------------------------
# context_management


CLEARED_TOOL_RESULT = "[Tool result cleared to save context.]"
CLEARED_TOOL_INPUT: dict = {}


def _estimate_tokens(messages: list) -> int:
    return len(json.dumps(messages, default = str, ensure_ascii = False)) // _CHARS_PER_TOKEN


def _value(spec: Any, kind: str, default: int) -> int:
    if isinstance(spec, dict) and spec.get("type") == kind:
        try:
            return int(spec.get("value"))
        except (TypeError, ValueError):
            return default
    return default


def _clear_thinking(messages: list, edit: dict) -> Optional[dict]:
    keep_spec = edit.get("keep")
    if keep_spec == "all":
        return None
    keep = _value(keep_spec, "thinking_turns", 1)
    assistant = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    targets = assistant[: max(0, len(assistant) - keep)]
    turns = cleared_tokens = 0
    for index in targets:
        content = messages[index].get("content")
        if not isinstance(content, list):
            continue
        kept = [
            b
            for b in content
            if not (isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking"))
        ]
        if len(kept) != len(content):
            removed = [b for b in content if b not in kept]
            cleared_tokens += len(json.dumps(removed, default = str)) // _CHARS_PER_TOKEN
            messages[index] = {**messages[index], "content": kept or [{"type": "text", "text": ""}]}
            turns += 1
    if not turns:
        return None
    return {
        "type": "clear_thinking_20251015",
        "cleared_thinking_turns": turns,
        "cleared_input_tokens": cleared_tokens,
    }


def _clear_tool_uses(messages: list, edit: dict, prompt_tokens: int) -> Optional[dict]:
    trigger = _value(edit.get("trigger"), "input_tokens", 100_000)
    if prompt_tokens < trigger:
        return None
    keep = _value(edit.get("keep"), "tool_uses", 3)
    at_least = _value(edit.get("clear_at_least"), "input_tokens", 0)
    excluded = set(edit.get("exclude_tools") or [])
    clear_inputs = bool(edit.get("clear_tool_inputs"))
    names: dict[str, str] = {}
    uses: list[tuple[int, int, str]] = []  # (message, block, id) of tool_use, oldest first
    for mi, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for bi, block in enumerate(content):
            if isinstance(block, dict) and block.get("type") == "tool_use":
                names[str(block.get("id"))] = str(block.get("name") or "")
                uses.append((mi, bi, str(block.get("id"))))
    candidates = [u for u in uses if names.get(u[2]) not in excluded]
    targets = {u[2] for u in candidates[: max(0, len(candidates) - keep)]}
    if not targets:
        return None
    cleared = cleared_tokens = 0
    updated: dict[int, dict] = {}
    for mi, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        changed = False
        new_content = []
        for block in content:
            if (
                isinstance(block, dict)
                and block.get("type") == "tool_result"
                and str(block.get("tool_use_id")) in targets
                and block.get("content") != CLEARED_TOOL_RESULT
            ):
                cleared_tokens += (
                    len(json.dumps(block.get("content"), default = str)) // _CHARS_PER_TOKEN
                )
                block = {**block, "content": CLEARED_TOOL_RESULT}
                cleared += 1
                changed = True
            elif (
                clear_inputs
                and isinstance(block, dict)
                and block.get("type") == "tool_use"
                and str(block.get("id")) in targets
                and block.get("input") != CLEARED_TOOL_INPUT
            ):
                cleared_tokens += (
                    len(json.dumps(block.get("input"), default = str)) // _CHARS_PER_TOKEN
                )
                block = {**block, "input": dict(CLEARED_TOOL_INPUT)}
                changed = True
            new_content.append(block)
        if changed:
            updated[mi] = {**message, "content": new_content}
    # clear_at_least: clearing less than that is not worth breaking the cached prefix for.
    if not cleared or cleared_tokens < at_least:
        return None
    for mi, message in updated.items():
        messages[mi] = message
    return {
        "type": "clear_tool_uses_20250919",
        "cleared_tool_uses": cleared,
        "cleared_input_tokens": cleared_tokens,
    }


def apply_context_management(
    messages: list,
    context_management: Any,
    *,
    prompt_tokens: Optional[Callable[[list], int]] = None,
) -> tuple[list, list[dict], Optional[int]]:
    """(messages, applied_edits, compact_trigger): the edits run in the order given, on a copy;
    ``compact_trigger`` is the token threshold a compact edit asks Studio's compaction to use."""
    edits = context_management.get("edits") if isinstance(context_management, dict) else None
    if not isinstance(edits, list) or not edits:
        return messages, [], None
    out = copy.deepcopy(messages)
    applied: list[dict] = []
    compact_trigger: Optional[int] = None
    counter = prompt_tokens or _estimate_tokens
    for edit in edits:
        if not isinstance(edit, dict):
            continue
        kind = str(edit.get("type") or "")
        if kind.startswith("clear_thinking"):
            result = _clear_thinking(out, edit)
        elif kind.startswith("clear_tool_uses"):
            result = _clear_tool_uses(out, edit, counter(out))
        elif kind.startswith("compact"):
            compact_trigger = _value(edit.get("trigger"), "input_tokens", 150_000)
            result = None
        else:
            result = None
        if result:
            applied.append(result)
    return out, applied, compact_trigger


# ---------------------------------------------------------------------------------------------
# thinking signatures

_SECRET: Optional[bytes] = None


def _secret() -> bytes:
    global _SECRET
    if _SECRET is not None:
        return _SECRET
    home = os.environ.get("UNSLOTH_STUDIO_HOME") or os.path.join(
        os.path.expanduser("~"), ".unsloth", "studio"
    )
    path = os.path.join(home, "thinking_signature.key")
    try:
        with open(path, "rb") as handle:
            key = handle.read()
        if len(key) >= 32:
            _SECRET = key
            return key
    except OSError:
        pass
    key = secrets.token_bytes(32)
    try:
        os.makedirs(home, exist_ok = True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(key)
    except OSError:
        pass
    _SECRET = key
    return key


def sign_thinking(text: str) -> str:
    digest = hmac.new(_secret(), (text or "").encode("utf-8"), hashlib.sha256).hexdigest()
    return "ganjalf-v1." + digest


def thinking_signature_valid(text: str, signature: Any) -> bool:
    return isinstance(signature, str) and hmac.compare_digest(signature, sign_thinking(text))


def signature_delta_event(index: int, text: str) -> str:
    from core.inference.anthropic_compat import build_anthropic_sse_event  # noqa: PLC0415
    return build_anthropic_sse_event(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "signature_delta", "signature": sign_thinking(text)},
        },
    )


# ---------------------------------------------------------------------------------------------
# stop_sequences on the client-tool (passthrough) path
#
# llama-server stops on a stop string but its OpenAI-shaped reply does not say which one, so the
# reply ended "end_turn" instead of "stop_sequence". With stop sequences, the passthrough path
# enforces them itself on the visible text (never on tool arguments or thinking), like the plain
# path does: stop_reason "stop_sequence" and the matched string come back, and a tool call after
# the stop is not sent.


class StopFilter:
    def __init__(self, stops: Any) -> None:
        self.stops = [stop for stop in stops or [] if isinstance(stop, str) and stop]
        self.held = ""
        self.hit: Optional[str] = None

    def feed(self, text: str) -> str:
        if not self.stops or self.hit is not None:
            return "" if self.hit is not None else text
        self.held += text
        found = [(self.held.find(stop), stop) for stop in self.stops if stop in self.held]
        if found:
            index, self.hit = min(found)
            out, self.held = self.held[:index], ""
            return out
        keep = max(len(stop) for stop in self.stops) - 1
        cut = max(len(self.held) - keep, 0)
        out, self.held = self.held[:cut], self.held[cut:]
        return out

    def flush(self) -> str:
        out, self.held = self.held, ""
        return out


def stop_filter_chunk(chunk: dict, stops: StopFilter) -> dict:
    """The chunk with its visible text cut at a stop sequence; once one matched, its tool calls go
    and the choice finishes with "stop_sequence"."""
    if not stops.stops:
        return chunk
    choices = chunk.get("choices") or []
    if not choices:
        return chunk
    out = []
    for choice in choices:
        delta = dict(choice.get("delta") or {})
        text = delta.get("content")
        if isinstance(text, str) and text:
            delta["content"] = stops.feed(text) or None
            if delta["content"] is None:
                delta.pop("content")
        choice = {**choice, "delta": delta}
        if stops.hit is not None:
            delta.pop("tool_calls", None)
            choice["finish_reason"] = "stop_sequence"
        elif choice.get("finish_reason") and stops.held:
            # The reply ended without a stop: what was held back is ordinary text.
            delta["content"] = (delta.get("content") or "") + stops.flush()
        out.append(choice)
    return {**chunk, "choices": out}


def stop_cut_completion(data: dict, stops: Any) -> tuple[dict, Optional[str]]:
    """Non-streaming: cut the reply's text at the first stop sequence (and drop its tool calls)."""
    wanted = [stop for stop in stops or [] if isinstance(stop, str) and stop]
    choices = data.get("choices") if isinstance(data, dict) else None
    if not wanted or not choices:
        return data, None
    message = dict(choices[0].get("message") or {})
    text = message.get("content")
    if not isinstance(text, str):
        return data, None
    found = [(text.find(stop), stop) for stop in wanted if stop in text]
    if not found:
        return data, None
    index, hit = min(found)
    message["content"] = text[:index]
    message.pop("tool_calls", None)
    first = {**choices[0], "message": message, "finish_reason": "stop_sequence"}
    return {**data, "choices": [first, *choices[1:]]}, hit
