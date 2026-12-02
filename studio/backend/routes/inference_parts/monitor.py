# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# The request monitor: prompt and usage capture, prefill progress, streamed tool calls, OpenAI and Anthropic payload parsing, direct llama requests and the queue state.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.


def _monitor_content_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        # Cut, not parsed: this runs on the event loop.
        return mcp_text_before_envelope(content)
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                ptype = part.get("type")
                if ptype in ("text", "input_text", "output_text"):
                    text = part.get("text")
                    if isinstance(text, str):
                        parts.append(text)
                elif ptype in ("image_url", "input_image", "image"):
                    parts.append("[image]")
                else:
                    parts.append(f"[{ptype or 'content'}]")
            else:
                ptype = getattr(part, "type", None)
                text = getattr(part, "text", None)
                if isinstance(text, str):
                    parts.append(text)
                elif ptype in ("image_url", "input_image", "image"):
                    parts.append("[image]")
                elif ptype:
                    parts.append(f"[{ptype}]")
        return "\n".join(parts)
    return str(content)


def _monitor_prompt_from_messages(messages) -> str:
    lines: list[str] = []
    for msg in messages or []:
        role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", "")
        content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
        tool_calls = (
            msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
        )
        text = _monitor_content_text(content)
        if tool_calls and not text:
            text = "[tool calls]"
        if text:
            lines.append(f"{role or 'message'}: {text}")
    return "\n\n".join(lines)


# Responses wrapper leaves a dict for the inner chat handler to fill with engine timings.
# A dict because context copies into tasks do not flow writes back, but mutations do.
_monitor_perf_sink: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "unsloth_monitor_perf_sink",
    default = None,
)


def _monitor_usage(
    monitor_id: Optional[str],
    usage: Optional[dict],
    context_length = None,
    *,
    timings: Optional[dict] = None,
    stop_reason: Optional[str] = None,
):
    # Only a suppressed row relays: a call with its own row must not clobber the wrapper's.
    if not monitor_id and isinstance(timings, dict) and timings:
        sink = _monitor_perf_sink.get()
        if sink is not None:
            sink["timings"] = timings
            outer_monitor_id = sink.get("monitor_id")
            if outer_monitor_id:
                _monitor_usage(
                    outer_monitor_id,
                    None,
                    sink.get("context_length"),
                    timings = timings,
                )
    # isinstance, not truthiness: a non-dict usage would raise into the stream.
    if isinstance(usage, dict) and usage:
        api_monitor.set_usage(
            monitor_id,
            prompt_tokens = usage.get("prompt_tokens") or usage.get("input_tokens"),
            completion_tokens = usage.get("completion_tokens") or usage.get("output_tokens"),
            total_tokens = usage.get("total_tokens"),
            context_length = context_length,
        )
    tok_per_sec = prompt_tok_per_sec = prompt_ms = decode_ms = None
    if isinstance(timings, dict):
        tok_per_sec = timings.get("predicted_per_second")
        prompt_tok_per_sec = timings.get("prompt_per_second")
        prompt_ms = timings.get("prompt_ms")
        # The span the tile rates on: total tokens over total time, not a mean of per-request rates.
        decode_ms = timings.get("predicted_ms")
        prompt_progress = timings.get("prompt_progress")
        if isinstance(prompt_progress, dict):
            api_monitor.set_prompt_progress(
                monitor_id,
                total = prompt_progress.get("total"),
                processed = prompt_progress.get("processed"),
                cached = prompt_progress.get("cache"),
                time_ms = prompt_progress.get("time_ms"),
            )
        if timings.get("running_phase") == "token_generation":
            api_monitor.set_running_phase(monitor_id, "token_generation")
    if (
        tok_per_sec is not None
        or prompt_tok_per_sec is not None
        or prompt_ms is not None
        or decode_ms is not None
        or stop_reason is not None
    ):
        api_monitor.set_perf(
            monitor_id,
            tok_per_sec = tok_per_sec,
            prompt_tok_per_sec = prompt_tok_per_sec,
            prompt_ms = prompt_ms,
            decode_ms = decode_ms,
            stop_reason = stop_reason,
        )


def _monitor_perf_callback(monitor_id: Optional[str], context_length):
    """Build a timing sink only when a monitor row or wrapper sink can consume it."""
    if not monitor_id and _monitor_perf_sink.get() is None:
        return None

    def _callback(timings: dict) -> None:
        # Report the decode phase once per prefill round, not on every token.
        if "prompt_progress" in timings:
            _callback.needs_phase = True
        elif timings.get("running_phase") == "token_generation":
            _callback.needs_phase = False
        _monitor_usage(
            monitor_id,
            None,
            context_length,
            timings = timings,
        )

    _callback.needs_phase = True
    return _callback


def _live_count(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return int(number)


def _live_rate(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return round(number, 1)


class _PrefillProgressSignal:
    """Renew the lease during silent GGUF prefill and optionally report live generation figures."""

    def __init__(
        self,
        inner,
        live: bool = False,
    ):
        self._inner = inner
        self._last_processed = None
        self._advances = 0
        self._seen = 0
        self._live = live
        # Written from the generator thread, read on the event loop: each is replaced whole, never mutated.
        self._prefill: Optional[dict] = None
        self._prefill_sent: Optional[dict] = None
        self._decode: Optional[dict] = None
        self._decode_sent_at = 0.0
        self._decode_started = False
        # Counters, not a frame: one fit reports once, and the event loop sends each new report once.
        self._compactions = 0
        self._compactions_sent = 0
        self.wants_timings = inner is not None or live

    def round_ended(self) -> None:
        """A tool result closed the pass: its unsent prefill and decode figures must not follow into the next round."""
        self._prefill_sent = self._prefill
        self._decode = None
        self._decode_started = False

    def compacting(self) -> None:
        if self._live:
            # Cleared first: a figure from the last pass sent after this report would clear the label on the client.
            self.round_ended()
            self._compactions += 1

    @property
    def needs_phase(self) -> bool:
        return self._inner is not None and getattr(self._inner, "needs_phase", True)

    @property
    def live(self) -> bool:
        return self._live

    def __call__(self, sample: dict) -> None:
        progress = sample.get("prompt_progress")
        if isinstance(progress, dict):
            processed = progress.get("processed")
            # Any change counts, so a new prefill round (lower count) renews too; a repeat does not.
            if processed is not None and processed != self._last_processed:
                self._last_processed = processed
                self._advances += 1
            if self._live:
                self._record_prefill(progress, sample.get("prompt_per_second"))
        elif self._live:
            self._record_decode(sample)
        if self._inner is not None:
            self._inner(sample)

    def _record_prefill(self, progress: dict, rate: Any) -> None:
        total = _live_count(progress.get("total"))
        processed = _live_count(progress.get("processed"))
        if processed is None:
            return
        if total:
            processed = min(processed, total)
        cached = _live_count(progress.get("cache"))
        # A new prompt pass (the next round of a tool loop): the last round's decode figures must not follow it.
        self._decode = None
        self._decode_started = False
        self._prefill = {
            "type": "generation_progress",
            "phase": "prefill",
            "processed": processed,
            "total": total,
            "cached": min(cached, processed) if cached is not None else None,
            "tok_per_s": _live_rate(rate),
            # Server time avoids poll-arrival quantization.
            "time_ms": _live_count(progress.get("time_ms")),
        }

    def _record_decode(self, sample: dict) -> None:
        tokens = _live_count(sample.get("predicted_n"))
        if not tokens:
            return
        if not self._decode_started:
            # The first token has no decode rate; allow a full interval for speculative timing to settle.
            self._decode_started = True
            self._decode_sent_at = time.monotonic()
        rate = _live_rate(sample.get("predicted_per_second"))
        if rate is None:
            return
        frame = {
            "type": "generation_progress",
            "phase": "decode",
            "tokens": tokens,
            "tok_per_s": rate,
        }
        draft_n = _live_count(sample.get("draft_n"))
        draft_accepted = _live_count(sample.get("draft_n_accepted"))
        if draft_n and draft_accepted is not None:
            frame["draft_n"] = draft_n
            frame["draft_accepted"] = min(draft_accepted, draft_n)
        self._decode = frame

    def live_frame(self) -> Optional[str]:
        """The next ``generation_progress`` line: the newest unsent prefill sample, else decode figures at most
        once per ``_LIVE_DECODE_FRAME_INTERVAL_S``. None when nothing is due."""
        if not self._live:
            return None
        # Before prefill: a pending report always precedes the prompt pass that follows its fit.
        compactions = self._compactions
        if compactions != self._compactions_sent:
            self._compactions_sent = compactions
            return 'data: {"type":"generation_progress","phase":"compacting"}\n\n'
        prefill = self._prefill
        if prefill is not None and prefill is not self._prefill_sent:
            self._prefill_sent = prefill
            return f"data: {json.dumps(prefill, separators = (',', ':'))}\n\n"
        decode = self._decode
        now = time.monotonic()
        if decode is not None and now - self._decode_sent_at >= _LIVE_DECODE_FRAME_INTERVAL_S:
            self._decode = None
            self._decode_sent_at = now
            return f"data: {json.dumps(decode, separators = (',', ':'))}\n\n"
        return None

    def advanced(self) -> bool:
        advances = self._advances
        if advances == self._seen:
            return False
        self._seen = advances
        return True


async def _stall_wait_frames(next_task, signal: _PrefillProgressSignal, first_timeout: float):
    """Wait for a GGUF generator step, yielding keep-alives on stall and, when live, progress frames.
    Never cancels ``next_task``: the caller's finally drains it."""
    timeout = first_timeout
    waited = 0.0
    while True:
        poll = min(timeout - waited, _LIVE_PROGRESS_POLL_S) if signal.live else timeout
        done_tasks, _ = await asyncio.wait({next_task}, timeout = poll)
        if done_tasks:
            # Steps faster than the poll get their pending prefill sample, then decode figures, sent here.
            for _ in range(2):
                frame = signal.live_frame()
                if frame is not None:
                    yield frame
            return
        frame = signal.live_frame()
        if frame is not None:
            yield frame
        waited += poll
        if waited < timeout:
            continue
        yield (
            _OPENAI_PREFILL_PROGRESS_SSE if signal.advanced() else _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
        )
        waited = 0.0
        timeout = _LOCAL_TOOL_STREAM_STALL_KEEPALIVE_S


def _monitor_call_text(name: Any, arguments: Any = None) -> str:
    call_name = str(name or "tool")
    if arguments is None or arguments == "":
        return f"Tool call: {call_name}"
    if not isinstance(arguments, str):
        args_text = json.dumps(arguments, default = str)
    else:
        args_text = arguments
    if len(args_text) > 500:
        args_text = args_text[:497] + "..."
    return f"Tool call: {call_name}({args_text})"


def _monitor_tool_calls_text(tool_calls: Any) -> str:
    if not isinstance(tool_calls, list):
        return ""
    parts: list[str] = []
    for tool_call in tool_calls:
        if not isinstance(tool_call, dict):
            continue
        fn = tool_call.get("function") or {}
        if not isinstance(fn, dict):
            fn = {}
        name = fn.get("name") or tool_call.get("name") or "tool"
        args = fn.get("arguments")
        if args is None:
            args = tool_call.get("arguments")
        parts.append(_monitor_call_text(name, args))
    return "\n".join(parts)


def _monitor_stream_tool_call_deltas(
    monitor_id: Optional[str], choice_index: int, tool_calls: Any
) -> bool:
    if not isinstance(tool_calls, list):
        return False
    accumulated = False
    for position, tool_call in enumerate(tool_calls):
        if not isinstance(tool_call, dict):
            continue
        function = tool_call.get("function") or {}
        if not isinstance(function, dict):
            function = {}
        tool_index = tool_call.get("index")
        tool_index_explicit = isinstance(tool_index, int) and not isinstance(tool_index, bool)
        if not tool_index_explicit:
            tool_index = position if len(tool_calls) > 1 else None
        name = function.get("name")
        if name is None:
            name = tool_call.get("name")
        arguments = function.get("arguments")
        if arguments is None:
            arguments = tool_call.get("arguments")
        api_monitor.accumulate_openai_tool_call(
            monitor_id,
            choice_index = choice_index,
            tool_index = tool_index,
            tool_index_explicit = tool_index_explicit,
            call_id = tool_call.get("id"),
            name_fragment = name,
            arguments_fragment = arguments,
        )
        accumulated = True
    return accumulated


def _monitor_stream_function_call_delta(
    monitor_id: Optional[str], choice_index: int, function_call: Any
) -> bool:
    if not isinstance(function_call, dict):
        return False
    api_monitor.accumulate_openai_tool_call(
        monitor_id,
        choice_index = choice_index,
        tool_index = 0,
        call_id = None,
        name_fragment = function_call.get("name"),
        arguments_fragment = function_call.get("arguments"),
    )
    return True


def _flush_monitor_stream_tool_calls(
    monitor_id: Optional[str],
    choice_index: Optional[int] = None,
    *,
    completed_only: bool = False,
) -> None:
    calls, separate = api_monitor.take_openai_tool_calls(
        monitor_id,
        choice_index = choice_index,
        completed_only = completed_only,
    )
    if not calls:
        return
    parts = []
    for name, arguments in calls:
        if len(name) > 500:
            name = name[:497] + "..."
        parts.append(_monitor_call_text(name or "<unknown>", arguments))
    prefix = "\n" if separate else ""
    api_monitor.append_reply(monitor_id, prefix + "\n".join(parts), stamp_first_token = False)


def _monitor_openai_chunk(
    monitor_id: Optional[str],
    data: dict,
    context_length = None,
    streaming: bool = False,
):
    if not monitor_id:
        return
    # Ignore malformed shapes: a raise here would abort the user's streamed response.
    choices = data.get("choices")
    if isinstance(choices, list):
        # One reason describes the row only if all choices agree; n above 1 streams send each choice in its own chunk, so accumulate.
        for choice in choices:
            if isinstance(choice, dict) and choice.get("finish_reason"):
                api_monitor.note_stop_reason(monitor_id, str(choice["finish_reason"]))
    timings = data.get("timings")
    prompt_progress = data.get("prompt_progress")
    if isinstance(prompt_progress, dict):
        timings = dict(timings) if isinstance(timings, dict) else {}
        timings["prompt_progress"] = prompt_progress
    _monitor_usage(
        monitor_id,
        data.get("usage"),
        context_length,
        timings = timings if isinstance(timings, dict) else None,
    )
    if not isinstance(choices, list) or not choices:
        return
    if isinstance(data, dict) and data.get("_toolEvent"):
        _flush_monitor_stream_tool_calls(monitor_id)
        # Not decoded output: tool runs before the first token must not count as decode time.
        api_monitor.mark_first_token(monitor_id, decoded = False)
    reply_parts: list[tuple[int, str]] = []
    for idx, choice in enumerate(choices):
        if not isinstance(choice, dict):
            continue
        choice_index = choice.get("index")
        if not isinstance(choice_index, int):
            choice_index = idx
        delta = choice.get("delta") or {}
        message = choice.get("message") or {}
        raw_content = delta.get("content") if isinstance(delta, dict) else None
        if isinstance(delta, dict) and (
            delta.get("reasoning_content")
            or (
                isinstance(raw_content, list)
                and any(
                    isinstance(part, dict)
                    and part.get("type") == "thinking"
                    and _delta_text(part.get("thinking"))
                    for part in raw_content
                )
            )
        ):
            api_monitor.mark_first_token(monitor_id)

        streamed_tool_delta = False
        if streaming and isinstance(delta, dict):
            streamed_tool_delta = _monitor_stream_tool_call_deltas(
                monitor_id,
                choice_index,
                delta.get("tool_calls"),
            )
            if not streamed_tool_delta:
                streamed_tool_delta = _monitor_stream_function_call_delta(
                    monitor_id,
                    choice_index,
                    delta.get("function_call"),
                )
        content = _delta_text(raw_content)
        if content:
            if streaming:
                _flush_monitor_stream_tool_calls(
                    monitor_id,
                    choice_index,
                    completed_only = not bool(choice.get("finish_reason")),
                )
            api_monitor.append_reply(
                monitor_id,
                content,
                separate_from_openai_tool = True,
            )
            continue
        if streamed_tool_delta:
            if choice.get("finish_reason"):
                _flush_monitor_stream_tool_calls(monitor_id, choice_index)
            continue
        if not streaming and isinstance(delta, dict):
            tool_text = _monitor_tool_calls_text(delta.get("tool_calls"))
            if tool_text:
                api_monitor.append_reply(monitor_id, tool_text)
                continue
        if isinstance(choice.get("text"), str):
            reply_parts.append((idx, choice["text"]))
        elif isinstance(message, dict):
            text = message.get("content")
            if isinstance(text, str):
                reply_parts.append((idx, text))
            else:
                tool_text = _monitor_tool_calls_text(message.get("tool_calls"))
                if tool_text:
                    reply_parts.append((idx, tool_text))
        if streaming and choice.get("finish_reason"):
            _flush_monitor_stream_tool_calls(monitor_id, choice_index)
    if not reply_parts:
        return
    if len(choices) == 1:
        api_monitor.append_reply(monitor_id, reply_parts[0][1], stamp_first_token = streaming)
        return
    api_monitor.append_reply(
        monitor_id,
        "\n\n".join(f"Choice {idx + 1}:\n{text}" for idx, text in reply_parts),
        stamp_first_token = streaming,
    )


def _monitor_openai_error_message(data: dict) -> Optional[str]:
    error = data.get("error")
    if isinstance(error, dict):
        message = error.get("message")
        if isinstance(message, str) and message:
            return message
        return json.dumps(error)
    if isinstance(error, str) and error:
        return error
    return None


def _is_openai_sse_done(raw_line: str) -> bool:
    """Whether the line is the terminal data: [DONE] frame; independent of the monitor so framing matches recording; accepts data:value too."""
    if not raw_line.startswith("data:"):
        return False
    return raw_line[5:].lstrip() == "[DONE]"


def _monitor_openai_sse_line(
    monitor_id: Optional[str],
    raw_line: str,
    context_length = None,
) -> Optional[str]:
    if not monitor_id:
        return None
    if not raw_line.startswith("data:"):
        return None
    data_str = raw_line[5:].lstrip()
    if data_str == "[DONE]":
        _flush_monitor_stream_tool_calls(monitor_id)
        api_monitor.finish(monitor_id)
        return "done"
    try:
        data = json.loads(data_str)
    except json.JSONDecodeError:
        return None
    return _monitor_openai_sse_data(monitor_id, data, context_length)


def _monitor_openai_sse_data(
    monitor_id: Optional[str],
    data: Any,
    context_length = None,
) -> Optional[str]:
    """Core of ``_monitor_openai_sse_line`` for a data line the caller already decoded."""
    if not monitor_id:
        return None
    if isinstance(data, dict):
        error_message = _monitor_openai_error_message(data)
        if error_message:
            api_monitor.fail(monitor_id, error_message)
            return "error"
        try:
            _monitor_openai_chunk(monitor_id, data, context_length, streaming = True)
        except Exception as exc:
            logger.warning("api_monitor.chunk_failed", error = str(exc))
    return None


def _monitor_openai_sse_event(
    monitor_id: Optional[str],
    event: bytes,
    context_length = None,
) -> Optional[str]:
    # Returns error if any line is an upstream error payload (HTTP 200 SSE data with an error key), so relays mark it failed, not kept warm.
    status = None
    for line in SSE_LINE_END.split(event.decode("utf-8", errors = "ignore")):
        stripped = line.strip()
        result = _monitor_openai_sse_line(monitor_id, stripped, context_length)
        if result is None and not monitor_id:
            # Relay still needs the error/done verdict when monitoring is off, or a failed stream claims the preview slot.
            result = _sse_line_stream_status(stripped)
        if result == "error":
            status = "error"
        elif result == "done" and status is None:
            status = "done"
    return status


def _sse_line_stream_status(raw_line: str) -> Optional[str]:
    if not raw_line.startswith("data:"):
        return None
    data_str = raw_line[5:].lstrip()
    if data_str == "[DONE]":
        return "done"
    try:
        data = json.loads(data_str)
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict) and _monitor_openai_error_message(data):
        return "error"
    return None


def _monitor_anthropic_usage(
    monitor_id: Optional[str],
    usage: Optional[dict],
    context_length = None,
) -> None:
    if not usage:
        return
    _monitor_usage(
        monitor_id,
        {
            "prompt_tokens": usage.get("input_tokens") or usage.get("prompt_tokens"),
            "completion_tokens": usage.get("output_tokens") or usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        },
        context_length,
    )


_ANTHROPIC_MONITOR_TOOL_BLOCKS: dict[str, dict[int, bool]] = {}


def _monitor_anthropic_index(data: dict) -> int:
    try:
        return int(data.get("index") or 0)
    except (TypeError, ValueError):
        return 0


def _monitor_anthropic_payload(
    monitor_id: Optional[str],
    data: dict,
    context_length = None,
) -> Optional[str]:
    if not monitor_id or not isinstance(data, dict):
        return None
    event_type = data.get("type")
    if event_type == "message_start":
        message = data.get("message") or {}
        if isinstance(message, dict):
            _monitor_anthropic_usage(monitor_id, message.get("usage"), context_length)
        return None
    if event_type == "content_block_start":
        content_block = data.get("content_block") or {}
        if isinstance(content_block, dict) and content_block.get("type") in (
            "tool_use",
            "server_tool_use",
        ):
            index = _monitor_anthropic_index(data)
            _ANTHROPIC_MONITOR_TOOL_BLOCKS.setdefault(monitor_id, {})[index] = False
            api_monitor.append_reply(monitor_id, _monitor_call_text(content_block.get("name")))
        return None
    if event_type == "content_block_delta":
        delta = data.get("delta") or {}
        text = delta.get("text") if isinstance(delta, dict) else None
        if isinstance(delta, dict) and delta.get("type") == "thinking_delta":
            api_monitor.mark_first_token(monitor_id)
        if isinstance(text, str) and text:
            api_monitor.append_reply(monitor_id, text)
        elif isinstance(delta, dict) and delta.get("type") == "input_json_delta":
            index = _monitor_anthropic_index(data)
            tool_blocks = _ANTHROPIC_MONITOR_TOOL_BLOCKS.get(monitor_id) or {}
            if index in tool_blocks:
                if not tool_blocks[index]:
                    api_monitor.append_reply(monitor_id, "\nInput: ")
                    tool_blocks[index] = True
                partial_json = delta.get("partial_json")
                if isinstance(partial_json, str) and partial_json:
                    api_monitor.append_reply(monitor_id, partial_json)
        return None
    if event_type == "content_block_stop":
        index = _monitor_anthropic_index(data)
        tool_blocks = _ANTHROPIC_MONITOR_TOOL_BLOCKS.get(monitor_id)
        if tool_blocks is not None:
            tool_blocks.pop(index, None)
            if not tool_blocks:
                _ANTHROPIC_MONITOR_TOOL_BLOCKS.pop(monitor_id, None)
        return None
    if event_type == "message_delta":
        delta = data.get("delta")
        if isinstance(delta, dict) and delta.get("stop_reason"):
            api_monitor.set_perf(monitor_id, stop_reason = str(delta["stop_reason"]))
        _monitor_anthropic_usage(monitor_id, data.get("usage"), context_length)
        return None
    if event_type == "error":
        error = data.get("error") or {}
        if isinstance(error, dict):
            message = error.get("message") or json.dumps(error, default = str)
        else:
            message = str(error)
        api_monitor.fail(monitor_id, message)
        return "error"
    return None


def _monitor_anthropic_sse_line(
    monitor_id: Optional[str],
    raw_line: str,
    context_length = None,
) -> Optional[str]:
    if not monitor_id or not raw_line.startswith("data:"):
        return None
    data_str = raw_line[5:].lstrip()
    try:
        data = json.loads(data_str)
    except json.JSONDecodeError:
        return None
    return _monitor_anthropic_payload(monitor_id, data, context_length)


def _monitor_anthropic_content_blocks(content: Any) -> str:
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
        elif block.get("type") in ("tool_use", "server_tool_use"):
            parts.append(_monitor_call_text(block.get("name"), block.get("input")))
    return "".join(parts)


def _monitor_anthropic_json_response(
    response,
    monitor_id: Optional[str],
    context_length = None,
    cancel_event = None,
) -> None:
    if not monitor_id:
        return
    # A cancelled non-streaming run still returns a 200, so check cancel_event.
    status = "cancelled" if cancel_event is not None and cancel_event.is_set() else "completed"
    body = getattr(response, "body", b"")
    try:
        data = json.loads(body.decode("utf-8") if isinstance(body, bytes) else body)
    except Exception:
        api_monitor.finish(monitor_id, status)
        return
    if not isinstance(data, dict):
        api_monitor.finish(monitor_id, status)
        return
    text = _monitor_anthropic_content_blocks(data.get("content"))
    if text:
        api_monitor.set_reply(monitor_id, text)
    if data.get("stop_reason"):
        api_monitor.set_perf(monitor_id, stop_reason = str(data["stop_reason"]))
    _monitor_anthropic_usage(monitor_id, data.get("usage"), context_length)
    api_monitor.finish(monitor_id, status)


def _monitor_anthropic_response(
    response,
    monitor_id,
    context_length = None,
    cancel_event = None,
):
    if not monitor_id:
        return response
    body_iterator = getattr(response, "body_iterator", None)
    if body_iterator is None:
        _monitor_anthropic_json_response(response, monitor_id, context_length, cancel_event)
        return response

    async def _monitored_body():
        terminal = False
        decoder = SSELineDecoder()

        def _watch(line: str) -> None:
            nonlocal terminal
            if _monitor_anthropic_sse_line(monitor_id, line.strip(), context_length) == "error":
                terminal = True

        try:
            async for chunk in body_iterator:
                for line in decoder.feed(chunk):
                    _watch(line)
                yield chunk
            for line in decoder.flush():
                _watch(line)
            if not terminal:
                api_monitor.finish(
                    monitor_id,
                    "cancelled"
                    if cancel_event is not None and cancel_event.is_set()
                    else "completed",
                )
        except asyncio.CancelledError:
            if cancel_event is not None:
                cancel_event.set()
            api_monitor.finish(monitor_id, "cancelled")
            # Cancelled at a yield, the wrapped stream is suspended too; its cleanup must not wait for GC.
            await _close_openai_admitted_stream_iterator(body_iterator, cancelled = True)
            raise
        except Exception as exc:
            api_monitor.fail(monitor_id, _friendly_error(exc))
            raise
        finally:
            _ANTHROPIC_MONITOR_TOOL_BLOCKS.pop(monitor_id, None)

    response.body_iterator = _monitored_body()
    return response


def _standard_models_still_held() -> list[str]:
    """A GGUF load unloads only the active model; other cached models keep their weights."""
    backend = _peek_inference_backend()
    models = getattr(backend, "models", None) if backend is not None else None
    return [name for name in models if isinstance(name, str)] if isinstance(models, dict) else []


def _peek_inference_backend() -> Any:
    """Never constructs one: construction pulls in torch and would block uvicorn during the warm."""
    from core.inference import orchestrator as _orch

    if get_inference_backend is not _orch.get_inference_backend:
        return get_inference_backend()
    return _orch.peek_inference_backend()


def _monitor_context_length() -> Optional[int]:
    llama_backend = get_llama_cpp_backend()
    if getattr(llama_backend, "is_loaded", False):
        context_length = _positive_int_or_none(getattr(llama_backend, "context_length", None))
        if context_length is not None:
            return context_length
    # Peek, not the constructing getter: no orchestrator means nothing is loaded.
    backend = _peek_inference_backend()
    if backend is None or not backend.active_model_name:
        return None
    models = getattr(backend, "models", {}) or {}
    model_info = models.get(backend.active_model_name, {}) if isinstance(models, dict) else {}
    context_length = _positive_int_or_none(model_info.get("context_length"))
    if context_length is not None:
        return context_length
    for candidate in (
        getattr(backend, "context_length", None),
        getattr(backend, "max_seq_length", None),
    ):
        context_length = _positive_int_or_none(candidate)
        if context_length is not None:
            return context_length
    return None


def _lifecycle_model_label(model: Optional[str], variant: Optional[str] = None) -> str:
    """A path-free ``repo`` / ``repo:QUANT`` label for a monitor lifecycle row."""
    clean = public_model_id(model) or model or "model"
    return f"{clean}:{variant}" if variant and ":" not in clean else clean


def _close_load_event(
    entry_id: Optional[str], model: Optional[str], variant: Optional[str]
) -> None:
    """Close a monitor load row, relabelled with the id the load resolved: the row
    opened on the request's model_path, which may be an HF snapshot dir."""
    api_monitor.relabel(entry_id, _lifecycle_model_label(model, variant))
    api_monitor.finish(entry_id)


# Direct calls skip admission but still occupy a llama-server slot.
_direct_llama_inflight = 0
_direct_llama_inflight_lock = threading.Lock()


def _direct_llama_request_started() -> None:
    global _direct_llama_inflight
    with _direct_llama_inflight_lock:
        _direct_llama_inflight += 1


def _direct_llama_request_finished() -> None:
    global _direct_llama_inflight
    with _direct_llama_inflight_lock:
        _direct_llama_inflight = max(0, _direct_llama_inflight - 1)


@contextmanager
def _direct_llama_request(counted: bool = True):
    """Holds the direct-call count; increment sits just before the try so no caller leaks +1; counted=False is a no-op for runtime-picked backends."""
    if not counted:
        yield
        return
    from core.rag.conversation_archive import _pause_prewarm, hold_inference

    # Inference too (caption / OCR, TTS): background archive embedding stays paused. A worker thread (caption /
    # OCR) also waits out the batch in flight; the TTS route enters this on the event loop, and its generation
    # runs the gated generate_audio_response in a thread, which waits there.
    release = hold_inference()
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        _pause_prewarm()
    _direct_llama_request_started()
    try:
        yield
    finally:
        _direct_llama_request_finished()
        release()


def _direct_llama_is_busy() -> bool:
    """Tracked apart from the admission snapshot, so it answers even when admission control is off."""
    with _direct_llama_inflight_lock:
        return _direct_llama_inflight > 0


def _monitor_queue_state() -> Optional[dict]:
    """Live slot/queue occupancy of the loaded llama-server, for the API monitor."""
    # Disabled admission takes no leases and stays at capacity 1, misreporting multi-slot servers.
    if not llama_admission_config_from_env().enabled:
        return None
    llama_backend = get_llama_cpp_backend()
    if not getattr(llama_backend, "is_loaded", False) or getattr(
        llama_backend, "is_diffusion", False
    ):
        return None
    direct = _direct_llama_inflight
    snapshot = peek_llama_admission_snapshot(
        str(getattr(llama_backend, "base_url", "llama-server"))
    )
    if snapshot is not None:
        busy = snapshot.active + direct
        active = min(snapshot.capacity, busy)
        return {
            "capacity": snapshot.capacity,
            "active": active,
            # Direct calls hold no lease, so overflow is queued inside llama-server, not clamped away into a readout that looks idle.
            "queued": snapshot.queued + max(0, busy - snapshot.capacity),
            # Take free from the snapshot, not capacity minus active: it already holds slots back for approved resumes, so recomputing shows free beside queued.
            "free": max(0, snapshot.free - direct),
        }
    capacity = _positive_int_or_none(getattr(llama_backend, "effective_parallel_slots", None)) or 1
    active = min(capacity, direct)
    return {
        "capacity": capacity,
        "active": active,
        "queued": max(0, direct - capacity),
        "free": capacity - active,
    }


def _monitor_active_model() -> Optional[str]:
    """Never the on-disk load path: the id is shown in the UI and served over the public --secure tunnel."""
    llama_backend = get_llama_cpp_backend()
    if getattr(llama_backend, "is_loaded", False):
        model_id = _llama_public_model_id(llama_backend)
        variant = getattr(llama_backend, "hf_variant", None)
        if model_id and variant and ":" not in model_id:
            return f"{model_id}:{variant}"
        return model_id
    # Peek: building the singleton would import torch on a warm-disabled host.
    backend = _peek_inference_backend()
    # The advertised alias outlives an unload, so read it only while a model is active.
    if backend is None or not backend.active_model_name:
        return None
    return _orchestrator_public_model_id(backend) or backend.active_model_name


@asynccontextmanager
async def _monitored_media_request(
    request: Request, *, model: Optional[str], prompt: str, subject: Optional[str]
):
    """Give the image/audio routes the API monitor row the text routes already open."""
    monitor_id = None
    if not getattr(request.state, "skip_api_monitor", False):
        monitor_id = api_monitor.start(
            endpoint = request.url.path,
            method = request.method,
            via_api_key = _request_used_api_key(request),
            model = model or "",
            prompt = prompt,
            subject = subject,
        )
    try:
        yield monitor_id
    except asyncio.CancelledError:
        api_monitor.finish(monitor_id, "cancelled")
        raise
    except HTTPException as exc:
        # Client aborts arrive as 499 from disconnect watchers, not CancelledError.
        if getattr(exc, "status_code", None) == 499:
            api_monitor.finish(monitor_id, "cancelled")
            raise
        # The route's own message ("No model loaded."), not the llama-server mapping.
        detail = exc.detail
        if isinstance(detail, dict):
            # Raisers may pass a flat dict; guard so finish() is never skipped.
            error = detail.get("error")
            message = error.get("message") if isinstance(error, dict) else detail.get("message")
            detail = message or str(detail)
        api_monitor.fail(monitor_id, str(detail))
        raise
    except Exception as exc:
        api_monitor.fail(monitor_id, _friendly_error(exc))
        raise
    except BaseException as exc:
        # KeyboardInterrupt/SystemExit are not Exception; otherwise the row stays 'running'.
        api_monitor.fail_open(monitor_id, _friendly_error(exc))
        raise
    api_monitor.finish(monitor_id)


def _external_transcript_preview(response: Response) -> str:
    """Never raises: json replies carry text under a key; srt, vtt and text are already the transcript."""
    try:
        body = bytes(response.body or b"")
        if "json" in (response.media_type or "").lower():
            return str(json.loads(body.decode("utf-8", "replace")).get("text", ""))
        return body.decode("utf-8", "replace")
    except Exception:
        return ""
