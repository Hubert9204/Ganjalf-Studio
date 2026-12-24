# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Anthropic Messages API (/messages) and the OpenAI-compatible passthrough to llama-server.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.


def _anthropic_chat_fields(
    payload: AnthropicMessagesRequest,
    *,
    reads_images: bool,
    server_tools = (),
) -> dict:
    """The chat request fields a /v1/messages request becomes on an in-process model.

    Tool intent is stated for chat: a client catalog or tool history already keeps the
    launcher's tools default out of it, and a request with neither sends tool_choice "none",
    so chat never opens a tool loop the Messages route did not select. ``server_tools`` is
    the Messages route's own selection, run by chat's loop with no confirmation to wait on.
    """
    messages = _named_anthropic_tool_results(
        anthropic_messages_to_openai(
            [m.model_dump() for m in payload.messages],
            payload.system,
            # Kept for the template to decide, as for a chat caller replaying reasoning_content.
            preserve_thinking = payload.preserve_thinking is not False,
            tool_result_images = reads_images,
        )
    )
    studio_tools = _anthropic_requested_studio_tools(payload.tools)
    tool_choice = anthropic_tool_choice_to_openai(payload.tool_choice) or "auto"
    tools = _anthropic_client_tools_for_turn(
        [
            tool
            for tool in anthropic_tools_to_openai(payload.tools or [])
            if tool.get("function", {}).get("name") not in studio_tools
        ],
        tool_choice,
        messages,
    )
    fields = {
        "messages": messages,
        "tools": tools or None,
        "tool_choice": tool_choice if tools else "none",
        "thread_id": payload.thread_id,
        **_anthropic_reasoning_args(payload),
    }
    if "model" in payload.model_fields_set:
        fields["model"] = payload.model
    if payload.auto_heal_tool_calls is not None:
        fields["auto_heal_tool_calls"] = payload.auto_heal_tool_calls
    if server_tools:
        from core.inference.chat_template_helpers import catalog_tool_names

        # What the llama-server loop is handed on this route. Messages refused a confirm
        # gate before the switch, so the loop is told there is none.
        fields.update(
            tools = None,
            tool_choice = _anthropic_server_tool_choice(tool_choice),
            enable_tools = True,
            enabled_tools = sorted(catalog_tool_names(server_tools)),
            mcp_enabled = False,
            confirm_tool_calls = False,
            permission_mode = payload.permission_mode,
            sandbox_level = payload.sandbox_level,
            bypass_permissions = bool(payload.bypass_permissions),
            rag_scope = getattr(payload, "rag_scope", None),
            max_tool_calls_per_message = DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE,
            tool_call_timeout = 300,
            auto_heal_tool_calls = True,
        )
    return fields


def _anthropic_server_tool_choice(openai_tool_choice):
    """``tool_choice`` for the server-tool loop: a forced Anthropic alias names its Unsloth tool."""
    if isinstance(openai_tool_choice, dict):
        forced_function = openai_tool_choice.get("function")
        forced_name = forced_function.get("name") if isinstance(forced_function, dict) else None
        canonical_name = _STUDIO_ANTHROPIC_TOOL_ALIASES.get(forced_name)
        if canonical_name:
            return {"type": "function", "function": {"name": canonical_name}}
    return openai_tool_choice


def _anthropic_server_tool_refusal(payload, server_tool_choice, tools) -> Optional[str]:
    """Why the server-tool loop cannot take this request, found once the target is resident."""
    from core.inference.chat_template_helpers import catalog_tool_names, forced_tool_name

    # Bypass Permissions suppresses confirm, so both flags together is fine.
    if bool(getattr(payload, "confirm_tool_calls", False)) and not bool(
        getattr(payload, "bypass_permissions", False)
    ):
        return "confirm_tool_calls is not supported for Anthropic Messages server tools."
    forced_name = forced_tool_name(server_tool_choice)
    if forced_name and forced_name not in catalog_tool_names(tools):
        return f"Invalid 'tool_choice': function '{forced_name}' is not enabled."
    return None


async def _anthropic_in_process_count(
    payload, request, current_subject, *, server_tools: list
) -> Optional[JSONResponse]:
    """Count on a resident MLX model through the chat count route, or None if none is serving."""
    backend = await asyncio.to_thread(get_inference_backend)
    active = getattr(backend, "active_model_name", None)
    entry = (getattr(backend, "models", {}) or {}).get(active) or {}
    if not active or not entry.get("is_mlx"):
        return None
    fields = _anthropic_chat_fields(
        payload, reads_images = bool(entry.get("is_vision")), server_tools = server_tools
    )
    # The completion sends it too (anthropic_messages builds its ChatCompletionRequest with it).
    fields["session_id"] = payload.session_id
    return JSONResponse(
        content = {"input_tokens": await _anthropic_chat_count(fields, request, current_subject)}
    )


async def _anthropic_chat_count(fields: dict, request, current_subject) -> int:
    """Chat's count of the translated request, priced with the tool selection it would run."""
    with _delegated_tool_selection(fields["enabled_tools"] if fields.get("enable_tools") else None):
        counted = await chat_count_tokens(
            ChatCountTokensRequest(**fields), current_subject, request
        )
    return int(json.loads(counted.body)["input_tokens"])


def _anthropic_connection_error_event(error: Any) -> str:
    message = error.get("message") if isinstance(error, dict) else None
    try:
        code = int(error.get("code"))
    except (AttributeError, TypeError, ValueError):
        code = 500
    # Keep the provider's class (an expired saved key is a 401, not a bad request).
    status = code if code in ANTHROPIC_TYPE_BY_STATUS or 500 <= code < 600 else 400
    return build_anthropic_sse_event(
        "error", anthropic_error_body(message or "The connection failed.", status = status)
    )


class _StopSequenceFilter:
    """Cut visible text at the first stop sequence, holding back a tail that could start one: the
    provider proxy forwards no stop sequences, so the relay enforces them like llama-server does."""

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


def _split_connection_text(chunk: dict, think: Any, stop: _StopSequenceFilter) -> dict:
    """Native thinking arrives as <think> markup in content (the Studio chat's form): hand it to the
    emitter as reasoning_content, and apply the stop sequences to what remains visible."""
    choices = chunk.get("choices") or []
    if not any(
        isinstance(choice.get("delta"), dict)
        and (choice["delta"].get("content") or choice["delta"].get("reasoning_content"))
        for choice in choices
    ):
        return chunk
    chunk = {**chunk, "choices": []}
    for choice in choices:
        delta = dict(choice.get("delta") or {})
        text = delta.get("content") if isinstance(delta.get("content"), str) else ""
        if think is not None:
            reasoning, text = think.feed(text, delta.get("reasoning_content"))
            delta["reasoning_content"] = reasoning or None
        delta["content"] = stop.feed(text) or None
        chunk["choices"].append(
            {**choice, "delta": {k: v for k, v in delta.items() if v is not None}}
        )
    return chunk


# The emitter closes a tool_use block as soon as another call's fragment arrives, so interleaved
# parallel calls would close with partial arguments: hold calls whole until the reply finishes.
def _hold_tool_calls(chunk: dict, held: dict) -> dict:
    choices = chunk.get("choices") or []
    if not any((choice.get("delta") or {}).get("tool_calls") for choice in choices):
        return chunk
    chunk = {**chunk, "choices": []}
    for choice in choices:
        delta = dict(choice.get("delta") or {})
        for part in delta.pop("tool_calls", None) or []:
            if not isinstance(part, dict):
                continue
            call = held.setdefault(
                part.get("index", len(held)),
                {"id": None, "name": "", "arguments": "", "extra_content": None},
            )
            call["id"] = call["id"] or part.get("id")
            function = part.get("function") or {}
            call["name"] += function.get("name") or ""
            call["arguments"] += function.get("arguments") or ""
            call["extra_content"] = part.get("extra_content") or call["extra_content"]
        chunk["choices"].append({**choice, "delta": delta})
    return chunk


def _released_tool_calls(held: dict):
    for index in sorted(held):
        call = held[index]
        part = {
            "index": index,
            "id": call["id"],
            "type": "function",
            "function": {"name": call["name"], "arguments": call["arguments"]},
        }
        if call["extra_content"]:
            part["extra_content"] = call["extra_content"]
        yield {"choices": [{"index": 0, "delta": {"tool_calls": [part]}}]}
    held.clear()


def _pending_connection_text(think: Optional[Any], stop: _StopSequenceFilter, held: dict):
    """What is still held back once the reply ends: unterminated markup, a possible stop prefix,
    then the buffered tool calls."""
    reasoning, text = think.finish() if think is not None else ("", "")
    text = stop.feed(text) + stop.flush() if stop.hit is None else ""
    delta = {
        key: value for key, value in (("reasoning_content", reasoning), ("content", text)) if value
    }
    if delta:
        yield {"choices": [{"index": 0, "delta": delta}]}
    yield from _released_tool_calls(held)


async def _anthropic_events_from_openai_sse(
    lines,
    message_id: str,
    model: str,
    subject: Optional[str] = None,
    *,
    single_tool_use: bool = False,
    stop_sequences: Any = None,
    parse_thinking: bool = True,
):
    emitter = AnthropicPassthroughEmitter()
    # Always, like the Studio chat: a provider can think by default with no thinking controls sent.
    # Native thinking leads the reply, so only a leading block is read: a literal tag later in the
    # answer (or inside JSON) stays text.
    think = _ResponsesReasoningExtractor(parse_think_markers = parse_thinking, single_block = True)
    stop = _StopSequenceFilter(stop_sequences)
    recorder = _ConnectionExtrasRecorder(subject)
    dropped: set[int] = set()
    tool_blocks = 0

    def relay(event: str, extras: list) -> Optional[str]:
        nonlocal tool_blocks
        if stop.hit is not None and event.startswith("event: message_delta"):
            data = json.loads(event.partition("\ndata: ")[2])
            data["delta"].update(stop_reason = "stop_sequence", stop_sequence = stop.hit)
            return build_anthropic_sse_event(data["type"], data)
        if not (extras or single_tool_use) or not event.startswith("event: content_block"):
            return event
        data = json.loads(event.partition("\ndata: ")[2])
        index = data.get("index")
        if (
            data["type"] == "content_block_start"
            and data["content_block"].get("type") == "tool_use"
        ):
            extra = extras.pop(0) if extras else None
            # disable_parallel_tool_use: at most one tool_use, the way the local route caps it.
            if single_tool_use and tool_blocks:
                dropped.add(index)
                return None
            tool_blocks += 1
            # The emitter renames tool ids (toolu_*): file the call's extras under the id it publishes.
            recorder.call(data["content_block"].get("id"), extra)
        if index in dropped:
            return None
        shift = sum(1 for gone in dropped if gone < index)
        if not shift:
            return event
        data["index"] = index - shift
        return build_anthropic_sse_event(data["type"], data)

    def feed(chunk: dict):
        extras = [
            call.get("extra_content")
            for choice in chunk.get("choices") or []
            for call in (choice.get("delta") or {}).get("tool_calls") or []
            if isinstance(call, dict) and call.get("id")
        ]
        for event in emitter.feed_chunk(chunk):
            event = relay(event, extras)
            if event is not None:
                yield event

    held: dict[int, dict] = {}
    for event in emitter.start(message_id, model):
        yield event
    items = _sse_data_lines(lines)
    try:
        async for line in items:
            data = line[len("data:") :].strip() if line.startswith("data:") else ""
            if data == "[DONE]":
                break
            if not data:
                continue
            try:
                parsed = json.loads(data)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict):
                continue
            if parsed.get("error"):
                yield _anthropic_connection_error_event(parsed["error"])
                return
            recorder.chunk(parsed, calls = False)
            parsed = _split_connection_text(_hold_tool_calls(parsed, held), think, stop)
            if stop.hit is not None:
                for event in feed(parsed):
                    yield event
                break
            finishes = [c for c in parsed.get("choices") or [] if c.get("finish_reason")]
            if finishes:
                # This chunk's own text goes before the held-back tail, then the finish.
                text_part = {
                    **{k: v for k, v in parsed.items() if k != "usage"},
                    "choices": [{**c, "finish_reason": None} for c in parsed["choices"]],
                }
                for event in feed(text_part):
                    yield event
                for chunk in _pending_connection_text(think, stop, held):
                    for event in feed(chunk):
                        yield event
                if stop.hit is not None:
                    break
                parsed = {
                    **parsed,
                    "choices": [
                        {
                            "index": c.get("index", 0),
                            "delta": {},
                            "finish_reason": c["finish_reason"],
                        }
                        for c in finishes
                    ],
                }
            for event in feed(parsed):
                yield event
    finally:
        await items.aclose()
    for chunk in _pending_connection_text(think, stop, held):
        for event in feed(chunk):
            yield event
    if stop.hit is not None:
        for event in feed({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}):
            yield event
    for event in emitter.finish():
        event = relay(event, [])
        if event is not None:
            yield event


def _anthropic_message_from_events(events: list[str]) -> dict:
    message: dict = {}
    blocks: list[dict] = []
    partial_json: dict[int, str] = {}
    for event in events:
        data = json.loads(event.partition("\ndata: ")[2])
        if data["type"] == "error":
            status_code = next(
                (
                    code
                    for code, err_type in ANTHROPIC_TYPE_BY_STATUS.items()
                    if err_type == data["error"]["type"] and err_type != "api_error"
                ),
                502,
            )
            raise HTTPException(status_code = status_code, detail = data["error"]["message"])
        if data["type"] == "message_start":
            message = data["message"]
        elif data["type"] == "content_block_start":
            blocks.append(dict(data["content_block"]))
        elif data["type"] == "content_block_delta":
            block, delta = blocks[data["index"]], data["delta"]
            if delta["type"] == "text_delta":
                block["text"] += delta["text"]
            elif delta["type"] == "thinking_delta":
                block["thinking"] += delta["thinking"]
            elif delta["type"] == "input_json_delta":
                partial_json[data["index"]] = (
                    partial_json.get(data["index"], "") + delta["partial_json"]
                )
        elif data["type"] == "message_delta":
            message.update(data["delta"])
            message["usage"] = data["usage"]
    for index, text in partial_json.items():
        try:
            blocks[index]["input"] = json.loads(text)
        except json.JSONDecodeError:
            blocks[index]["input"] = {}
    message["content"] = blocks
    return message


async def _anthropic_messages_via_connection(
    payload: AnthropicMessagesRequest,
    request: Request,
    current_subject: str,
    provider_id: str,
    model: str,
):
    if payload.max_tokens is None:
        raise HTTPException(
            status_code = 400,
            detail = anthropic_error_body(
                "max_tokens: field required",
                status = 400,
                err_type = "invalid_request_error",
            ),
        )
    _validate_anthropic_client_tools(payload.tools)
    if _anthropic_requested_studio_tools(payload.tools) or payload.enable_tools is True:
        raise HTTPException(
            status_code = 400,
            detail = "Ganjalf server tools are not available with a Connection model.",
        )
    # Keep every turn's thinking: _build_external_messages drops it for providers that must not get it,
    # and DeepSeek answers 400 when tools ride on a history without it.
    messages = anthropic_messages_to_openai(
        [m.model_dump() for m in payload.messages], payload.system, preserve_thinking = True
    )
    _restore_connection_tool_extras(current_subject, messages)
    fields = {
        "model": model,
        "provider_id": provider_id,
        "external_model": model,
        "messages": messages,
        "tools": anthropic_tools_to_openai(payload.tools or []) or None,
        "tool_choice": anthropic_tool_choice_to_openai(payload.tool_choice),
        "max_tokens": payload.max_tokens,
        "stop": payload.stop_sequences or None,
        "temperature": payload.temperature,
        "top_p": payload.top_p,
        "top_k": payload.top_k,
        "min_p": payload.min_p,
        "repetition_penalty": payload.repetition_penalty,
        "presence_penalty": payload.presence_penalty,
        "seed": payload.seed,
        "session_id": payload.session_id,
        "cancel_id": payload.cancel_id,
        "response_format": _anthropic_response_format(payload, require_llama_compatibility = False),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    reasoning = _anthropic_reasoning_args(payload)
    fields["enable_thinking"] = reasoning["enable_thinking"]
    fields["reasoning_effort"] = reasoning["reasoning_effort"]
    fields["preserve_thinking"] = reasoning.get("preserve_thinking")
    from fastapi.exceptions import RequestValidationError
    from pydantic import ValidationError

    # Messages bounds sampling looser than chat: a value chat rejects is a 400, not a 500.
    try:
        chat_payload = ChatCompletionRequest(
            **{name: value for name, value in fields.items() if value is not None}
        )
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from None
    response = await produce_openai_chat_completions(
        chat_payload, request, current_subject, cancel_on_disconnect = True
    )
    if not isinstance(response, StreamingResponse):
        return response
    events = _anthropic_events_from_openai_sse(
        response.body_iterator,
        f"msg_{uuid.uuid4().hex[:24]}",
        payload.model,
        current_subject,
        single_tool_use = isinstance(payload.tool_choice, dict)
        and bool(payload.tool_choice.get("disable_parallel_tool_use")),
        stop_sequences = payload.stop_sequences,
        parse_thinking = chat_payload.enable_thinking is not False,
    )
    if payload.stream:
        return _sse_streaming_response(events)
    return JSONResponse(_anthropic_message_from_events([event async for event in events]))


@router.post("/messages/count_tokens", dependencies = [Depends(_refuse_ignored_alias_load_settings)])
async def anthropic_count_tokens(
    payload: AnthropicMessagesRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    """Anthropic-compatible token-counting endpoint (POST /v1/messages/count_tokens).

    Translates the Anthropic request to OpenAI form (the same translation the
    /messages handler uses), counts prompt tokens with the loaded GGUF model's
    tokenizer, or a resident MLX model's through the chat count route, and returns
    ``{"input_tokens": int}`` only. Unlike /messages, max_tokens is NOT required here.
    """
    _mark_claude_code_thinking(payload, request)
    if _connection_model_ref(payload.model) is not None:
        raise HTTPException(
            status_code = 400,
            detail = "Token counting is not available for a Connection model.",
        )
    # Ganjalf: count what /messages would send, after its context_management edits.
    _apply_anthropic_contract(payload)
    await asyncio.to_thread(warm_anthropic_pdf_documents, payload.messages)
    # Reject malformed tools before the switch, like /messages, so an invalid
    # count request can't evict the loaded model.
    _validate_anthropic_client_tools(payload.tools)
    _anthropic_website_policy(payload.tools)
    # Counting compiles no output grammar, matching Anthropic's count_tokens behavior.
    _count_response_format = _anthropic_response_format(payload, require_llama_compatibility = False)
    _count_studio_tools = _anthropic_requested_studio_tools(payload.tools)
    _count_has_client_tool = any(
        (t if isinstance(t, dict) else t.model_dump()).get("input_schema") is not None
        or anthropic_schema_client_tool_kind(t) is not None
        for t in payload.tools or []
    )
    _count_openai_tool_choice = anthropic_tool_choice_to_openai(payload.tool_choice) or "auto"
    _count_schema_disables_server_tools = (
        _count_openai_tool_choice == "none" and _count_response_format is not None
    )
    _count_selects_server_tools = (
        _anthropic_selects_server_tools(payload, _count_studio_tools, _count_has_client_tool)
        and not _count_schema_disables_server_tools
    )
    from core.inference.tools import ALL_TOOLS as _ANTHROPIC_COUNT_TOOLS
    from utils.hardware import DeviceType, get_device

    _count_in_process_server_tools = (
        _select_anthropic_server_tools(
            _ANTHROPIC_COUNT_TOOLS, _count_studio_tools, payload.enabled_tools
        )
        if _count_selects_server_tools
        else []
    )
    # Only an MLX model counts in process, and only what the chat count route prices, so any
    # other non-GGUF target is refused before it loads.
    _in_process_refusal = None
    # A replayed MCP envelope is an image to a vision target, which the chat count refuses.
    _count_replay = _anthropic_chat_fields(payload, reads_images = True)["messages"]
    if _anthropic_request_has_image(payload) or (
        _messages_mention_mcp_images(_count_replay)
        and await asyncio.to_thread(_messages_have_promotable_mcp_images, _count_replay)
    ):
        _in_process_refusal = "Cannot count tokens for messages containing images."
    # Count with the requested model's tokenizer, like the sibling /messages.
    # Carry the vision guard too: an image count naming a text-only GGUF must not
    # evict a loaded vision model for a swap that can't serve the request.
    await _maybe_auto_switch_model(
        _switch_model_for_payload(payload),
        request,
        current_subject,
        require_vision = _anthropic_request_has_image(payload, tool_results = False),
        # count_tokens only tokenizes, so it must not adopt the resident model (middleware agrees).
        claim_resident = False,
        gguf_only = (
            _in_process_refusal is not None or await asyncio.to_thread(get_device) != DeviceType.MLX
        ),
        gguf_only_reason = _in_process_refusal,
    )

    llama_backend = get_llama_cpp_backend()
    if not llama_backend.is_loaded:
        _in_process_count = await _anthropic_in_process_count(
            payload,
            request,
            current_subject,
            server_tools = _count_in_process_server_tools,
        )
        if _in_process_count is not None:
            return _in_process_count
        await _raise_no_model_loaded(
            "No GGUF model loaded. Load a GGUF model first.",
            _switch_model_for_payload(payload),
            request,
            status = 503,
        )

    # system is folded into the messages list, so pass system=None to the counter.
    openai_messages = anthropic_messages_to_openai(
        [m.model_dump() for m in payload.messages],
        payload.system,
        preserve_thinking = _anthropic_preserve_thinking(llama_backend, payload),
        tool_result_images = llama_backend.is_vision,
    )
    openai_messages = await _with_ollama_system(openai_messages, llama_backend)
    # Named and judged BEFORE the sanitizer, in /v1/messages order: it folds role='tool' into user
    # on templates without tool-role support.
    openai_messages = _named_anthropic_tool_results(openai_messages)

    # Refuse promoted images: apply-template counts media markers, not projector tokens. Parse off loop.
    if (
        llama_backend.is_vision
        and _messages_mention_mcp_images(openai_messages)
        and await asyncio.to_thread(_messages_have_promotable_mcp_images, openai_messages)
    ):
        raise HTTPException(
            status_code = 400,
            detail = "Cannot count tokens for messages containing images.",
        )

    # Priced as the images really sent, not the envelope's base64; awaited since promotion is
    # heavy Pillow work.
    openai_messages = await _promote_mcp_history_images_async(
        openai_messages, vision = llama_backend.is_vision
    )

    # Apply the same sanitization as /messages, so the count matches the prompt the real request builds.
    openai_messages = _sanitize_anthropic_openai_messages(openai_messages, llama_backend)
    # /apply-template fetches remote media even though token counting only needs its marker.
    _placeholder_remote_images_for_count(openai_messages)
    # Only the client-tool passthrough is forwarded verbatim, so reproduce /messages' own
    # routing rather than "any tools": a Studio server-tool alias, or a template without
    # passthrough support, falls through to plain generation there and does carry the date.
    _count_server_tools = (
        _count_selects_server_tools
        and llama_backend.supports_tools
        and not _anthropic_request_has_image(payload, tool_results = llama_backend.is_vision)
    )
    _count_selected_server_tools = []
    if _count_server_tools:
        _count_selected_server_tools = _tools_for_search_images(
            _select_anthropic_server_tools(
                _ANTHROPIC_COUNT_TOOLS,
                _count_studio_tools,
                payload.enabled_tools,
                supports_vision = bool(getattr(llama_backend, "is_vision", False)),
            )
        )
        _count_server_tools = bool(_count_selected_server_tools)
    _count_openai_client_tools = _anthropic_client_tools_for_turn(
        [
            tool
            for tool in anthropic_tools_to_openai(payload.tools or [])
            if tool.get("function", {}).get("name") not in _count_studio_tools
        ],
        _count_openai_tool_choice,
        openai_messages,
    )
    _guard_anthropic_client_tool_catalog(
        _count_openai_client_tools,
        _count_openai_tool_choice,
        _count_server_tools,
        llama_backend,
    )
    _count_client_tools = (
        not _count_server_tools
        and bool(_count_openai_client_tools)
        and getattr(llama_backend, "supports_tool_passthrough", llama_backend.supports_tools)
    )
    openai_tools = _count_openai_client_tools if _count_client_tools else None
    if _count_client_tools:
        from core.inference.chat_template_helpers import (
            forced_tool_catalog,
            neutralize_tool_descriptions,
        )

        # Pick the forced tool from the sanitized catalog, as the passthrough body does (#7066).
        _count_safe_tools = neutralize_tool_descriptions(
            openai_tools, None, getattr(llama_backend, "markup_profile", None)
        )
        openai_tools = (
            forced_tool_catalog(_count_openai_tool_choice, _count_safe_tools) or openai_tools
        )
    else:
        openai_messages = _prepend_current_date_to_messages(
            openai_messages,
            request,
            include_api_key = _count_server_tools,
        )
    if _count_server_tools:
        openai_tools = _count_selected_server_tools
        _count_full_access = bool(getattr(payload, "bypass_permissions", False))
        if _count_full_access:
            # Same schemas /messages renders under Full access, or the count prices a different prompt.
            from core.inference.tools import apply_full_access_tool_descriptions
            openai_tools = apply_full_access_tool_descriptions(openai_tools)
        elif sys.platform == "win32":
            from core.inference.tools import apply_terminal_profile_for_request
            openai_tools = await asyncio.to_thread(
                apply_terminal_profile_for_request,
                openai_tools,
                getattr(payload, "sandbox_level", None),
            )
        _count_nudge = _build_tool_action_nudge(
            tools = openai_tools,
            model_name = _llama_public_model_id(llama_backend, payload.model),
            full_access = _count_full_access,
            user_folder = await _tools_run_in_user_folder(payload, openai_tools),
        )
        openai_messages = _append_to_system_message(openai_messages, _count_nudge)

    # Render with the same reasoning controls generation will use: on switchable
    # templates thinking / reasoning_effort / preserve_thinking change the
    # rendered prompt, so counting the load-time default would under- or
    # over-count the request the client is about to send.
    if _count_server_tools:
        from core.inference.tool_loop_controller import restore_replayed_tool_results
        openai_messages = await asyncio.to_thread(restore_replayed_tool_results, openai_messages)
    # Off the loop: first use probes the template.
    _reasoning_args = await _resolved_anthropic_reasoning_args_async(
        llama_backend, payload, openai_messages
    )
    try:
        count = await asyncio.to_thread(
            lambda: llama_backend.count_chat_tokens(
                openai_messages,
                None,
                openai_tools,
                strict = True,
                chat_template_kwargs = _anthropic_count_template_kwargs(
                    llama_backend, _reasoning_args
                ),
            )
        )
    except Exception:
        raise HTTPException(
            status_code = 503,
            detail = "Unable to count tokens with the loaded model tokenizer.",
        )
    # /apply-template renders an image as a marker, so charge admission's per-image allowance.
    image_parts = sum(
        isinstance(part, dict) and part.get("type") == "image_url"
        for message in openai_messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
    )
    image_tokens = image_parts * _openai_llama_admission_image_tokens(llama_backend)
    return JSONResponse(content = {"input_tokens": int(count) + image_tokens})


def _set_or_prepend_system_message(
    messages: Optional[list[dict]], system_prompt: str
) -> list[dict]:
    """Return messages with a single leading system prompt, preserving multimodal parts."""
    safe_messages = messages or []
    if not system_prompt:
        return safe_messages

    # Drop old system/developer turns so the backend never sees duplicate or conflicting system prompts.
    others = [dict(msg) for msg in safe_messages if msg.get("role") not in ("system", "developer")]
    system = {"role": "system", "content": system_prompt}
    # One shared name or none: a single turn cannot answer to two.
    names = {msg.get("name") for msg in safe_messages if msg.get("role") in ("system", "developer")}
    if len(names) == 1 and (name := names.pop()):
        system["name"] = name
    return [system, *others]


def _anthropic_chat_sampling(payload) -> dict:
    """Client-set sampling fields; omitted ones stay omitted so chat applies the model's defaults."""
    return {
        name: getattr(payload, name)
        for name in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "seed",
            "nudge_tool_calls",
        )
        if getattr(payload, name) is not None
    }


def _anthropic_chat_sampling_refusal(payload, messages) -> Optional[str]:
    """Why chat would reject this request's sampling fields; Messages bounds some less tightly."""
    from pydantic import ValidationError

    try:
        ChatCompletionRequest(
            messages = messages,
            max_tokens = payload.max_tokens,
            **_anthropic_chat_sampling(payload),
        )
    except ValidationError as exc:
        error = exc.errors()[0]
        field = ".".join(str(part) for part in error.get("loc", ())) or "request"
        return f"'{field}': {error.get('msg')} on a non-GGUF model."
    return None


def _in_process_model_resident() -> bool:
    orchestrator = _peek_inference_backend()
    entry = (getattr(orchestrator, "models", None) or {}).get(
        getattr(orchestrator, "active_model_name", None)
    )
    # Chat answers a TTS model with a finished clip, not a text reply.
    return isinstance(entry, dict) and not (
        entry.get("is_audio") and entry.get("audio_type") != "whisper"
    )


async def _anthropic_in_process_input_tokens(fields: dict, request, current_subject) -> int:
    """``message_start`` input tokens: the count route's total, or 0 where it cannot price one."""
    try:
        return await _anthropic_chat_count(fields, request, current_subject)
    except HTTPException:
        return 0


class _ChatToolLoopEvents:
    """Chat's tool-loop stream as the events the llama-server tool loop yields.

    Text is cumulative until each tool_end, with reasoning folded in as one leading ``<think>``
    span recorded in ``provenance`` the way that loop records it. Reasoning from a re-prompted
    turn that follows visible text has no such place, so it is dropped (thinking is optional).
    """

    def __init__(self, provenance: dict) -> None:
        self._prov = provenance
        self._text = ""
        self._wrap = None
        self._finish_reason = None
        self._usage = {}

    def _content(self) -> dict:
        return {"type": "content", "text": self._text, _WRAPPED_SO_FAR: self._prov["wrapped"]}

    def feed(self, chunk: dict) -> list:
        etype = chunk.get("type")
        if etype in ("tool_start", "tool_end", "tool_output", "tool_args"):
            events = []
            if etype == "tool_start" and self._wrap is not None:
                self._text, self._wrap = self._text + "</think>", None
                events.append(self._content())
            if etype == "tool_end":
                self._text, self._wrap = "", None
            return events + [chunk]
        if etype is not None or not chunk.get("choices"):
            self._usage = chunk.get("usage") or self._usage
            return []
        events = []
        for choice in chunk["choices"]:
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content")
            if reasoning and (self._wrap is not None or not self._text):
                if self._wrap is None:
                    self._prov["wrapped"] += 1
                    self._wrap = {"len": 0}
                    self._prov.setdefault("wraps", []).append(self._wrap)
                    self._text += "<think>"
                self._text += reasoning
                self._wrap["len"] += len(reasoning)
                events.append(self._content())
            if delta.get("content"):
                if self._wrap is not None:
                    self._text, self._wrap = self._text + "</think>", None
                self._text += delta["content"]
                events.append(self._content())
            self._finish_reason = choice.get("finish_reason") or self._finish_reason
        return events

    def finish(self) -> list:
        return [{"type": "metadata", "finish_reason": self._finish_reason, "usage": self._usage}]


def _anthropic_in_process_sse(
    source: "_InProcessChatStream",
    *,
    request,
    monitor_id,
    message_id: str,
    model_name: str,
    input_tokens: int,
    disable_parallel_tool_use: bool,
    server_tools = (),
):
    """Chat's stream as Anthropic SSE, ending the way the matching llama-server stream ends."""
    from core.inference.llama_keepwarm import mark_response_failed

    if server_tools:
        provenance: dict = {"wrapped": 0}
        emitter = AnthropicStreamEmitter(parse_think = True, think_provenance = provenance)
        rules = _AnthropicToolEventRules(
            emitter, server_tools, disable_parallel_tool_use, provenance
        )
        tool_events = _ChatToolLoopEvents(provenance)

        def feed(chunk):
            # A stopped server-tool stream ends without message_stop, as on llama-server.
            if source.cancelled:
                return [], True
            # Raised, so the error event is the one a failed llama-server tool loop gets.
            error_message = _monitor_openai_error_message(chunk)
            if error_message:
                raise RuntimeError(error_message)
            return [line for event in tool_events.feed(chunk) for line in rules.feed(event)], False

        def finish():
            if source.cancelled:
                return []
            return [line for event in tool_events.finish() for line in rules.feed(event)] + (
                rules.finish()
            )
    else:
        emitter = AnthropicPassthroughEmitter(reasoning_as_thinking = True)

        def feed(chunk):
            return _anthropic_passthrough_chunk_lines(
                emitter, chunk, request, disable_parallel_tool_use
            )

        def finish():
            return [] if source.cancelled else emitter.finish()

    # The chat handler's tracker holds cancel_id and session_id; the message id is Messages' own.
    tracker = _TrackedCancel(source.cancel_event, message_id, track_run = False)
    tracker.__enter__()

    async def _stream():
        cancelled = False
        chunks = source.chunks()
        try:
            for line in emitter.start(message_id, model_name, input_tokens):
                yield line
            while (chunk := await source.next_chunk(chunks)) is not None:
                if chunk is _LLAMA_STREAM_KEEPALIVE:
                    yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                    continue
                lines, failed = feed(chunk)
                for line in lines:
                    yield line
                if failed:
                    return
        except asyncio.CancelledError:
            cancelled = True
            source.cancel_event.set()
            raise
        except Exception as e:
            if not source.cancelled:
                logger.error("anthropic_messages in-process stream error: %s", e)
                mark_response_failed(getattr(request, "scope", None))
                event = _anthropic_stream_error_event(e, force = True)
                if event is not None:
                    yield event
                return
        finally:
            if source.cancelled:
                mark_response_failed(getattr(request, "scope", None))
            try:
                await chunks.aclose()
                await source.close(cancelled = cancelled)
            finally:
                tracker.__exit__(None, None, None)

        for line in finish():
            yield line

    async def _unstarted_cleanup() -> None:
        api_monitor.finish(monitor_id, "cancelled")
        try:
            await source.close(cancelled = True)
        finally:
            tracker.__exit__(None, None, None)

    return _sse_streaming_response(_stream(), unstarted_cleanup = _unstarted_cleanup)


async def _anthropic_in_process_tool_message(
    chat_req,
    request,
    current_subject,
    *,
    cancel_event,
    message_id,
    model_name,
    server_tools,
    disable_parallel_tool_use,
):
    """A non-streaming server-tool reply: chat's tool-loop stream reduced as llama-server's is.

    Chat's own JSON reply drops the tool calls it ran, so the stream is driven here instead.
    """
    provenance: dict = {"wrapped": 0}
    tool_events = _ChatToolLoopEvents(provenance)
    events: list = []
    source = await _InProcessChatStream.open(
        chat_req,
        request,
        current_subject,
        cancel_event = cancel_event,
        tool_names = chat_req.enabled_tools,
    )
    cancelled = False
    chunks = source.chunks()
    try:
        while (chunk := await source.next_chunk(chunks)) is not None:
            if chunk is _LLAMA_STREAM_KEEPALIVE:
                continue
            error_message = _monitor_openai_error_message(chunk)
            if error_message:
                raise _anthropic_map_generation_error(RuntimeError(error_message))
            events.extend(tool_events.feed(chunk))
    except asyncio.CancelledError:
        cancelled = True
        raise
    finally:
        await chunks.aclose()
        await source.close(cancelled = cancelled)
    response = _anthropic_tool_response_from_events(
        events + tool_events.finish(),
        message_id,
        model_name,
        disable_parallel_tool_use = disable_parallel_tool_use,
        openai_tools = server_tools,
        parse_think = True,
        think_provenance = provenance,
    )
    # A stopped run answers with what it had, as the llama-server tool path does.
    _mark_cancelled_json_response_failed(request, cancel_event)
    return response


async def _anthropic_in_process_messages(
    payload: AnthropicMessagesRequest,
    request,
    current_subject,
    server_tools = (),
    website_policy = None,
):
    """Serve /v1/messages from an in-process model (MLX, transformers) through chat."""
    backend = await asyncio.to_thread(get_inference_backend)
    entry = (getattr(backend, "models", {}) or {}).get(backend.active_model_name) or {}
    image_location = not entry.get("is_vision") and _anthropic_top_level_image_location(payload)
    if image_location:
        # Named as on llama-server, so a client can drop the image and keep the session going.
        raise HTTPException(
            status_code = 400,
            detail = f"{image_location}: Image provided but current model does not support vision.",
        )
    fields = _anthropic_chat_fields(
        payload, reads_images = bool(entry.get("is_vision")), server_tools = server_tools
    )
    refusal = server_tools and _anthropic_server_tool_refusal(
        payload, fields["tool_choice"], server_tools
    )
    if refusal:
        raise HTTPException(
            status_code = 400,
            detail = anthropic_error_body(refusal, status = 400, err_type = "invalid_request_error"),
        )
    # Validated against llama.cpp's compiler before the switch; dropped when a tool may run, as there.
    response_format = _anthropic_response_format(payload, require_llama_compatibility = False)
    if (server_tools or fields["tools"]) and fields["tool_choice"] != "none":
        response_format = None
    model_name = _orchestrator_public_model_id(backend) or payload.model
    message_id = f"msg_{uuid.uuid4().hex[:24]}"
    disable_parallel = bool(
        isinstance(payload.tool_choice, dict)
        and payload.tool_choice.get("disable_parallel_tool_use")
    )
    chat_req = ChatCompletionRequest(
        **fields,
        **_anthropic_chat_sampling(payload),
        max_tokens = payload.max_tokens,
        stop = payload.stop_sequences or None,
        parallel_tool_calls = False if disable_parallel else None,
        cancel_id = payload.cancel_id,
        session_id = payload.session_id,
        response_format = response_format,
    )
    if server_tools:
        chat_req._website_policy = website_policy

    monitor_id = None
    context_length = _monitor_context_length()
    if not getattr(getattr(request, "state", None), "skip_api_monitor", False):
        monitor_id = api_monitor.start(
            endpoint = getattr(getattr(request, "url", None), "path", "/v1/messages"),
            method = getattr(request, "method", "POST"),
            via_api_key = _request_used_api_key(request),
            model = model_name,
            prompt = _monitor_prompt_from_messages(fields["messages"]),
            context_length = context_length,
            subject = current_subject,
        )
    cancel_event = threading.Event()
    try:
        if payload.stream:
            input_tokens = await _anthropic_in_process_input_tokens(
                fields, request, current_subject
            )
            source = await _InProcessChatStream.open(
                chat_req,
                request,
                current_subject,
                cancel_event = cancel_event,
                tool_names = chat_req.enabled_tools if server_tools else None,
            )
            response = _anthropic_in_process_sse(
                source,
                request = request,
                monitor_id = monitor_id,
                message_id = message_id,
                model_name = model_name,
                input_tokens = input_tokens,
                disable_parallel_tool_use = disable_parallel,
                server_tools = server_tools,
            )
        elif server_tools:
            response = await _anthropic_in_process_tool_message(
                chat_req,
                request,
                current_subject,
                cancel_event = cancel_event,
                message_id = message_id,
                model_name = model_name,
                server_tools = server_tools,
                disable_parallel_tool_use = disable_parallel,
            )
        else:
            perf: dict = {"monitor_id": monitor_id, "context_length": context_length}
            sink_token = _monitor_perf_sink.set(perf if monitor_id else None)
            try:
                with _delegated_request_state(
                    request, skip_api_monitor = True, generation_cancel_event = cancel_event
                ):
                    result = await openai_chat_completions(chat_req, request, current_subject)
            finally:
                _monitor_perf_sink.reset(sink_token)
            # A stopped run returns what it had; the llama-server path never answers one.
            if cancel_event.is_set():
                raise asyncio.CancelledError()
            response = _anthropic_message_from_openai_completion(
                json.loads(result.body),
                message_id,
                model_name,
                openai_tools = chat_req.tools,
                allowed_tools = None,
                disable_parallel_tool_use = disable_parallel,
                response_format = response_format,
                parse_think = True,
            )
    except asyncio.CancelledError:
        cancel_event.set()
        api_monitor.finish(monitor_id, "cancelled")
        raise
    except Exception as exc:
        api_monitor.fail(monitor_id, _friendly_error(exc))
        raise
    return _monitor_anthropic_response(response, monitor_id, context_length, cancel_event)


@router.post("/messages", dependencies = [Depends(_refuse_ignored_alias_load_settings)])
@account_access.gpu_busy_route
async def anthropic_messages(
    payload: AnthropicMessagesRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    """
    Anthropic-compatible Messages API endpoint.

    Translates Anthropic message format to internal OpenAI format, runs through
    the existing agentic tool loop when tools are provided, and returns
    responses in Anthropic Messages API format (streaming SSE or non-streaming
    JSON).
    """
    _mark_claude_code_thinking(payload, request)
    _admit_tool_access(payload)
    await asyncio.to_thread(warm_anthropic_pdf_documents, payload.messages)
    connection = _connection_model_ref(payload.model)
    if connection is not None:
        return await _anthropic_messages_via_connection(
            payload, request, current_subject, *connection
        )
    # Ganjalf: cache_control, context_management and output_config.effort on a local engine.
    _apply_anthropic_contract(payload)
    await _route_to_extra_slot(_switch_model_for_payload(payload))
    llama_backend = get_llama_cpp_backend()

    # Default-off parity: with no automatic load possible and nothing loaded, 503
    # before any request-shape check, exactly as the pre-feature endpoint did. When
    # an automatic load can run (auto-switch or a standalone idle TTL), fall through
    # so validation runs before the reload hook gets a chance to restore the model.
    # Plain detail, not _no_model_loaded_error: that helper leaves this case unchanged.
    if (
        not llama_backend.is_loaded
        and not _in_process_model_resident()
        and not _automatic_model_load_may_run()
    ):
        _npu_model = _resident_npu_model()
        if _npu_model is not None:
            raise HTTPException(
                status_code = 400,
                detail = (
                    f"The loaded NPU model ({_npu_model.model_path}) serves "
                    "/v1/chat/completions only. Load a GGUF model to use the "
                    "Anthropic Messages API."
                ),
            )
        raise HTTPException(
            status_code = 503,
            detail = _no_model_loaded_detail("No GGUF model loaded. Load a GGUF model first."),
            headers = problem_headers("not_loaded", kind = "llm"),
        )

    # max_tokens is required by Anthropic; validate before auto-switch so no load is triggered.
    if payload.max_tokens is None:
        raise HTTPException(
            status_code = 400,
            detail = anthropic_error_body(
                "max_tokens: field required",
                status = 400,
                err_type = "invalid_request_error",
            ),
        )

    # Reject malformed client tools before any model load, so an invalid request never evicts the model.
    _validate_anthropic_client_tools(payload.tools)

    _anthropic_has_image = _anthropic_request_has_image(payload)
    # Tool-result images become a note on a text-only model, so only top-level images count here.
    _anthropic_top_level_image = _anthropic_request_has_image(payload, tool_results = False)
    _anthropic_image_b64s = _anthropic_local_image_payloads(payload)
    # Anthropic's block path lets clients drop the image instead of resending it every turn.
    _anthropic_image_prefix = (
        f"{_anthropic_top_level_image_location(payload)}: " if _anthropic_top_level_image else ""
    )

    # Mixing server and client tools is unsupported; reject before the switch so it can't evict.
    requested_studio_tools = _anthropic_requested_studio_tools(payload.tools)
    website_policy = _anthropic_website_policy(payload.tools)
    _has_client_tool = any(
        (t if isinstance(t, dict) else t.model_dump()).get("input_schema") is not None
        or anthropic_schema_client_tool_kind(t) is not None
        for t in payload.tools or []
    )
    _explicit_server_tools = bool(requested_studio_tools) or (
        payload.enable_tools is True and _effective_enable_tools(payload) is not False
    )
    if _explicit_server_tools and _has_client_tool:
        raise HTTPException(
            status_code = 400,
            detail = (
                "Mixing Anthropic server tools (e.g. web_search_20250305) "
                "with custom client tools in a single request is not "
                "supported. Send them in separate requests."
            ),
        )

    # Reject ask and gated auto modes first; --enable-tools must not steal an explicit client catalog.
    _selects_server_tools = _anthropic_selects_server_tools(
        payload, requested_studio_tools, _has_client_tool
    )
    _response_format = _anthropic_response_format(payload)
    _schema_disables_server_tools = (
        _response_format is not None
        and anthropic_tool_choice_to_openai(payload.tool_choice) == "none"
    )
    _server_tools_selected_pre = (
        _selects_server_tools
        and not _anthropic_top_level_image
        and not _schema_disables_server_tools
    )
    selected_server_tools = []
    if _server_tools_selected_pre:
        from core.inference.tools import ALL_TOOLS as _ALL_TOOLS_PRE
        selected_server_tools = _tools_for_search_images(
            _select_anthropic_server_tools(
                _ALL_TOOLS_PRE, requested_studio_tools, payload.enabled_tools
            )
        )
    _server_tools_requested_pre = bool(selected_server_tools)
    if _server_tools_requested_pre:
        _perm_mode_pre = getattr(payload, "permission_mode", None)
        _confirm_opt_out_pre = getattr(payload, "confirm_tool_calls", None) is False
        _gated_tool_selected_pre = any(
            tool["function"]["name"] not in _ANTHROPIC_UNPROMPTED_SAFE_TOOLS
            for tool in selected_server_tools
        )
        # confirm_tool_calls=False opts out of the gate entirely, even under ask.
        if not _confirm_opt_out_pre and (
            _perm_mode_pre == "ask"
            or (_perm_mode_pre in ("auto", None) and _gated_tool_selected_pre)
        ):
            raise HTTPException(
                status_code = 400,
                detail = anthropic_error_body(
                    "permission_mode 'ask' has no confirmation channel for Anthropic "
                    "Messages server tools, and 'auto' (or the omitted default) cannot "
                    "gate a local 'terminal'/'python' tool here; set 'off' or 'full'.",
                    status = 400,
                    err_type = "invalid_request_error",
                ),
            )

    # What an in-process model cannot serve here is refused before a non-GGUF target loads.
    _chat_req_pre = ChatCompletionRequest(
        messages = _anthropic_chat_fields(payload, reads_images = True)["messages"]
    )
    _chat_parts = _extract_content_parts(_chat_req_pre.messages, keep_tool_images = True)
    _in_process_refusal = None
    if not _chat_parts[1]:
        _in_process_refusal = "At least one non-system message is required."
    else:
        _in_process_refusal = _anthropic_chat_sampling_refusal(payload, _chat_req_pre.messages)
    # Chat's image checks for a non-GGUF target; b64s stays what a GGUF target validates.
    _anthropic_image_preflight = None
    if _anthropic_has_image:
        _anthropic_image_preflight = {
            **_chat_image_preflight(_chat_req_pre, _chat_parts[2]),
            "b64s": _anthropic_image_b64s,
        }
    # require_vision rejects a swap to a text-only target before it runs, so an
    # image request can't evict the resident vision model only to hit the vision
    # guard (_normalize_anthropic_openai_images) below after the load.
    await _maybe_auto_switch_model(
        _switch_model_for_payload(payload),
        request,
        current_subject,
        require_vision = _anthropic_top_level_image,
        rejection_prefix = _anthropic_image_prefix,
        # The image normalization below can still 400 after this switch, so defer the claim:
        # the middleware claims on a 2xx, so a rejected request never strands a preview-owned
        # model.
        claim_resident = False,
        gguf_only = _in_process_refusal is not None,
        gguf_only_reason = _in_process_refusal,
        image_preflight = _anthropic_image_preflight,
    )
    llama_backend = get_llama_cpp_backend()
    if not llama_backend.is_loaded and _in_process_model_resident():
        if _in_process_refusal is not None:
            raise HTTPException(
                status_code = 400,
                detail = anthropic_error_body(
                    _in_process_refusal, status = 400, err_type = "invalid_request_error"
                ),
            )
        # An image anywhere keeps the llama-server route off its server-tool loop too.
        return await _anthropic_in_process_messages(
            payload,
            request,
            current_subject,
            server_tools = [] if _anthropic_has_image else selected_server_tools,
            website_policy = website_policy,
        )
    if not llama_backend.is_loaded:
        await _raise_no_model_loaded(
            "No GGUF model loaded. Load a GGUF model first.",
            _switch_model_for_payload(payload),
            request,
            status = 503,
        )

    # Repo id after an auto-switch, else a clean public id; never a local .gguf path or raw payload path.
    model_name = _llama_public_model_id(llama_backend, payload.model)
    message_id = f"msg_{uuid.uuid4().hex[:24]}"

    if _anthropic_top_level_image and not llama_backend.is_vision:
        raise HTTPException(
            status_code = 400,
            detail = f"{_anthropic_image_prefix}"
            "Image provided but current GGUF model does not support vision.",
        )

    # ── Translate Anthropic → OpenAI ──────────────────────────
    openai_messages = anthropic_messages_to_openai(
        [m.model_dump() for m in payload.messages],
        payload.system,
        preserve_thinking = _anthropic_preserve_thinking(llama_backend, payload),
        tool_result_images = llama_backend.is_vision,
    )
    openai_messages = await _with_ollama_system(openai_messages, llama_backend)
    # Strip synthetic tool history or fake calls reach llama-server; name results before the sanitizer.
    openai_messages = _named_anthropic_tool_results(openai_messages)
    _anthropic_replayed_image_parts: list = []
    openai_messages = await _promote_mcp_history_images_async(
        openai_messages,
        vision = llama_backend.is_vision,
        promoted_out = _anthropic_replayed_image_parts,
    )

    openai_messages = _sanitize_anthropic_openai_messages(openai_messages, llama_backend)

    # Promoted parts count too, or a replay-only request re-decodes PNGs on the shared loop.
    if _anthropic_has_image or _anthropic_replayed_image_parts:
        _has_image = await asyncio.to_thread(
            _normalize_anthropic_openai_images,
            openai_messages,
            llama_backend.is_vision,
        )
    else:
        _has_image = _normalize_anthropic_openai_images(
            openai_messages,
            llama_backend.is_vision,
        )

    # Omitted (None) fields get model recommendations; UNSLOTH_SAMPLING_* pins win over client values.
    from utils.inference.inference_config import resolve_effective_sampling

    _anthropic_model_id = getattr(llama_backend, "model_identifier", None) or model_name
    _anthropic_sampling = resolve_effective_sampling(
        _anthropic_model_id,
        {
            "temperature": payload.temperature,
            "top_p": payload.top_p,
            "top_k": payload.top_k,
            "min_p": payload.min_p,
            "repetition_penalty": payload.repetition_penalty,
            "presence_penalty": payload.presence_penalty,
        },
        thinking = _sampling_thinking_mode(llama_backend, payload),
        agentic = _anthropic_offers_tools(payload),
    )
    temperature = _anthropic_sampling["temperature"]
    top_p = _anthropic_sampling["top_p"]
    top_k = _anthropic_sampling["top_k"]
    min_p = _anthropic_sampling["min_p"]
    repetition_penalty = _anthropic_sampling["repetition_penalty"]
    presence_penalty = _anthropic_sampling["presence_penalty"]
    stop = payload.stop_sequences or None

    # Unset or unrecognized tool_choice falls back to "auto" after translation to OpenAI format.
    openai_tool_choice = anthropic_tool_choice_to_openai(payload.tool_choice)
    if openai_tool_choice is None:
        openai_tool_choice = "auto"

    cancel_event = threading.Event()

    # ── Tool routing ──────────────────────────────────────────
    # Tool routing: enable_tools -> server-side built-ins; tools only -> client passthrough; else plain.
    # Server tools reject caller attachments but accept replayed images (check original blocks).
    openai_client_tools = _anthropic_client_tools_for_turn(
        [
            tool
            for tool in anthropic_tools_to_openai(payload.tools or [])
            if tool.get("function", {}).get("name") not in requested_studio_tools
        ],
        openai_tool_choice,
        openai_messages,
    )

    # Explicit False wins: server-tool mode needs tools enabled (--disable-tools, enable_tools=false).
    selected_server_tools = [
        tool
        for tool in selected_server_tools
        if (llama_backend.is_vision or tool["function"]["name"] != "view_image")
        and tool["function"]["name"] != "view_document_page"  # these requests carry no documents
        and _check_page_offered(tool)
    ]
    server_tools = (
        bool(selected_server_tools)
        and llama_backend.supports_tools
        and not _anthropic_has_image
        and not _schema_disables_server_tools
    )
    # Short-circuit: a backend whose supports_tools raises must not 500 a plain no-tools turn.
    client_tools = (
        not server_tools
        and len(openai_client_tools) > 0
        and getattr(llama_backend, "supports_tool_passthrough", llama_backend.supports_tools)
    )

    _guard_anthropic_client_tool_catalog(
        openai_client_tools, openai_tool_choice, server_tools, llama_backend
    )

    # Tool requests that cannot run tools (image, tool-less template, tool_choice none) keep the schema.
    response_format = _response_format
    if (
        response_format is not None
        and (server_tools or client_tools)
        and openai_tool_choice != "none"
    ):
        logger.warning("Ignoring Anthropic output format: callable tools cannot run under a schema")
        response_format = None

    # The client-tool passthrough forwards the caller's request verbatim; other branches compose.
    if not client_tools:
        openai_messages = _prepend_current_date_to_messages(
            openai_messages,
            request,
            include_api_key = server_tools,
        )

    # disable_parallel_tool_use caps the reply at one tool_use block; computed here for both paths.
    _disable_parallel = bool(
        isinstance(payload.tool_choice, dict)
        and payload.tool_choice.get("disable_parallel_tool_use")
    )

    monitor_id = None
    monitor_context_length = _monitor_context_length()
    request_state = getattr(request, "state", None)
    if not getattr(request_state, "skip_api_monitor", False):
        request_url = getattr(request, "url", None)
        monitor_id = api_monitor.start(
            endpoint = getattr(request_url, "path", "/v1/messages"),
            method = getattr(request, "method", "POST"),
            via_api_key = _request_used_api_key(request),
            model = model_name,
            prompt = _monitor_prompt_from_messages(openai_messages),
            context_length = monitor_context_length,
            subject = current_subject,
        )

    async def _monitored_anthropic(coro):
        try:
            response = await coro
        except _NonStreamingRequestCancelled as exc:
            api_monitor.finish(monitor_id, "cancelled")
            raise _anthropic_admission_http_exception(exc, status_code = 499)
        except asyncio.CancelledError:
            cancel_event.set()
            api_monitor.finish(monitor_id, "cancelled")
            raise
        except Exception as exc:
            api_monitor.fail(monitor_id, _friendly_error(exc))
            raise
        return _monitor_anthropic_response(
            response,
            monitor_id,
            monitor_context_length,
            cancel_event,
        )

    async def _tracked_anthropic_non_streaming(coro):
        """Registers the run with the swap gate so a swap cannot tear down llama-server mid-request."""
        _tracker = _TrackedCancel(cancel_event, model = model_name, kind = "messages")
        _tracker.__enter__()
        try:
            return await _monitored_anthropic(coro)
        finally:
            # _monitored_anthropic's bookkeeping can throw; a leaked entry 409s later swaps.
            _tracker.__exit__(None, None, None)

    # ── Admission control ─────────────────────────────────────
    # Admission: FIFO queue per base_url shared with /v1/chat/completions; streaming holds the slot
    # while the body runs, non-stream across the awaited generation.
    _anthropic_admission_mode = "anthropic_stream" if payload.stream else "anthropic_nonstream"

    async def _admitted_anthropic_stream(
        orig_body,
        reservation,
        admission_config,
        stream_lease,
        prior_cleanup = None,
    ):
        lease = stream_lease
        stream_cancelled = False
        body_started = False
        wait_started_at = None
        try:
            if lease is None:
                wait_started_at = time.monotonic()
                _llama_admission_log(
                    "queued",
                    reservation,
                    request = request,
                    mode = _anthropic_admission_mode,
                )
                async for wait_item in _openai_admission_wait_stream_chunks(
                    reservation,
                    admission_config,
                    request = request,
                    cancel_event = cancel_event,
                ):
                    if isinstance(wait_item, str):
                        yield wait_item
                        continue
                    lease = wait_item
                    break
                _llama_admission_log(
                    "granted-after-wait",
                    reservation,
                    request = request,
                    mode = _anthropic_admission_mode,
                    wait_started_at = wait_started_at,
                )
            if lease is None:
                return
            body_started = True
            async for chunk in orig_body:
                yield chunk
        except asyncio.CancelledError:
            # Must reach the monitored generator as CancelledError, not GeneratorExit, to finalize the monitor.
            stream_cancelled = True
            raise
        except LlamaAdmissionTimeout as exc:
            api_monitor.fail(monitor_id, str(exc))
            _llama_admission_log(
                "timeout",
                reservation,
                request = request,
                mode = _anthropic_admission_mode,
                wait_started_at = wait_started_at,
                level = "warning",
            )
            yield build_anthropic_sse_event(
                "error",
                anthropic_error_body(str(exc), status = 503),
            )
        except LlamaAdmissionCancelled:
            _llama_admission_log(
                "cancelled-before-upstream",
                reservation,
                request = request,
                mode = _anthropic_admission_mode,
                wait_started_at = wait_started_at,
            )
            return
        finally:
            # Closing can raise, and a lost slot never comes back: keep the release in its own finally.
            try:
                if body_started:
                    await _close_openai_admitted_stream_iterator(
                        orig_body,
                        cancelled = stream_cancelled,
                    )
                else:
                    # Gave up while queued: nothing downstream finalizes the entry or exits the tracker.
                    api_monitor.finish(monitor_id, "cancelled")
                    await _release_unstarted_anthropic_stream(orig_body, prior_cleanup)
            finally:
                if lease is not None:
                    lease.release()
                else:
                    reservation.cancel()

    # Like _gguf_admission_hold: the tool loop re-costs its reservation from this each round.
    _anthropic_admission_hold: dict = {"reservation": None}

    def _anthropic_admission_body(conversation, *, tool_loop = False):
        template_kwargs = _anthropic_count_template_kwargs(llama_backend, _reasoning_args)
        if client_tools or response_format is not None:
            # As the passthrough builds it: generation sends no parallel_tool_calls here.
            return _build_passthrough_payload(
                conversation,
                openai_tools,
                temperature,
                top_p,
                top_k,
                payload.max_tokens,
                payload.stream,
                tool_choice = openai_tool_choice,
                response_format = response_format,
                chat_template_kwargs = template_kwargs,
                backend_ctx = llama_backend.context_length,
                markup = getattr(llama_backend, "markup_profile", None),
            )
        return {
            "messages": conversation,
            "tools": openai_tools if tool_loop else None,
            "chat_template_kwargs": template_kwargs,
        }

    def _anthropic_recost(conversation) -> None:
        body = _anthropic_admission_body(conversation, tool_loop = True)
        _openai_llama_admission_recost(
            _anthropic_admission_hold["reservation"],
            body["messages"],
            request = request,
            llama_backend = llama_backend,
            payload = payload,
            output_tokens = payload.max_tokens,
            injected_tools = body.get("tools"),
            cancel_event = cancel_event,
            count_prepared_prompt = True,
            prepared_body = body,
        )

    async def _admitted_anthropic(coro, *, tool_loop: bool = False):
        try:
            body = _anthropic_admission_body(openai_messages, tool_loop = tool_loop)
            reservation, admission_config = await _reserve_counted_gguf_chat(
                request = request,
                llama_backend = llama_backend,
                payload = payload,
                tool_loop = tool_loop,
                injected_tools = body.get("tools"),
                messages = body["messages"],
                prepared_body = body,
            )
            if tool_loop:
                _anthropic_admission_hold["reservation"] = reservation
        except LlamaAdmissionQueueFull as exc:
            coro.close()
            api_monitor.fail(monitor_id, str(exc))
            _llama_admission_log(
                "queue-full",
                snapshot = getattr(exc, "snapshot", None),
                request = request,
                mode = _anthropic_admission_mode,
                level = "warning",
            )
            raise _anthropic_admission_http_exception(exc, status_code = 429)
        except BaseException:
            # Reserving never awaited the generation, so close its coroutine rather than leave it un-awaited.
            coro.close()
            raise

        if payload.stream:
            stream_lease = reservation.lease_nowait()
            # The upstream generation is deferred to body iteration, so the slot is held only while tokens flow.
            try:
                # Token counting can raise with the slot taken; cancel() releases a lease or drops the waiter.
                monitored = await _monitored_anthropic(coro)
            except BaseException:
                reservation.cancel()
                raise
            orig_body = getattr(monitored, "body_iterator", None)
            if orig_body is None:
                reservation.cancel()
                return monitored

            # Chain to the response's pre-start hook rather than clobbering it (passthrough uses it).
            prior_cleanup = getattr(monitored, "_unstarted_cleanup", None)

            async def _unstarted_cleanup() -> None:
                # The body never ran, so nothing else closes out the monitor entry.
                api_monitor.finish(monitor_id, "cancelled")
                try:
                    await _release_unstarted_anthropic_stream(orig_body, prior_cleanup)
                finally:
                    # A BaseException here is swallowed upstream, so release inside the finally.
                    reservation.cancel()

            monitored.body_iterator = _admitted_anthropic_stream(
                orig_body, reservation, admission_config, stream_lease, prior_cleanup
            )
            monitored._unstarted_cleanup = _unstarted_cleanup
            return monitored

        lease = None
        try:
            lease = await _wait_for_openai_admission_non_streaming(
                reservation,
                admission_config,
                request = request,
                cancel_event = cancel_event,
            )
            # Registered only once admitted: a queued request does not hold llama-server.
            monitored = await _tracked_anthropic_non_streaming(coro)
            return monitored
        except LlamaAdmissionTimeout as exc:
            coro.close()
            api_monitor.fail(monitor_id, str(exc))
            raise _anthropic_admission_http_exception(exc, status_code = 503)
        except LlamaAdmissionCancelled as exc:
            coro.close()
            api_monitor.finish(monitor_id, "cancelled")
            raise _anthropic_admission_http_exception(exc, status_code = 499)
        except BaseException:
            # Cancelled while queued: the unawaited generation coroutine is closed, not leaked.
            if lease is None:
                coro.close()
                api_monitor.finish(monitor_id, "cancelled")
            raise
        finally:
            if lease is not None:
                lease.release()
            else:
                reservation.cancel()

    _reasoning_args = await _resolved_anthropic_reasoning_args_async(
        llama_backend, payload, openai_messages
    )

    # ── Client-side pass-through path ─────────────────────────
    if client_tools or response_format is not None:
        openai_tools = openai_client_tools if client_tools else []

        if payload.stream:
            return await _admitted_anthropic(
                _anthropic_passthrough_stream(
                    request,
                    cancel_event,
                    llama_backend,
                    openai_messages,
                    openai_tools,
                    temperature,
                    top_p,
                    top_k,
                    payload.max_tokens,
                    message_id,
                    model_name,
                    stop = stop,
                    min_p = min_p,
                    repetition_penalty = repetition_penalty,
                    presence_penalty = presence_penalty,
                    seed = payload.seed,
                    tool_choice = openai_tool_choice,
                    session_id = payload.session_id,
                    cancel_id = payload.cancel_id,
                    disable_parallel_tool_use = _disable_parallel,
                    auto_heal_tool_calls = payload.auto_heal_tool_calls,
                    response_format = response_format,
                    parse_think = _think_parsing_expected(llama_backend, payload),
                    context_overflow = _overflow_truncation_policy(payload),
                    **_reasoning_args,
                )
            )
        return await _admitted_anthropic(
            _anthropic_passthrough_non_streaming(
                llama_backend,
                openai_messages,
                openai_tools,
                temperature,
                top_p,
                top_k,
                payload.max_tokens,
                message_id,
                model_name,
                stop = stop,
                min_p = min_p,
                repetition_penalty = repetition_penalty,
                presence_penalty = presence_penalty,
                seed = payload.seed,
                tool_choice = openai_tool_choice,
                disable_parallel_tool_use = _disable_parallel,
                auto_heal_tool_calls = payload.auto_heal_tool_calls,
                nudge_tool_calls = payload.nudge_tool_calls,
                request = request,
                cancel_event = cancel_event,
                response_format = response_format,
                parse_think = _think_parsing_expected(llama_backend, payload),
                context_overflow = _overflow_truncation_policy(payload),
                **_reasoning_args,
            )
        )

    # Counts <think> wraps the generator created, to tell genuine traces from literal markup.
    _think_prov: dict = {"wrapped": 0}

    if server_tools:
        from core.inference.tool_loop_controller import restore_replayed_tool_results

        # As the tool loop does, so the opening usage count prices what it sends.
        openai_messages = await asyncio.to_thread(restore_replayed_tool_results, openai_messages)
        from core.inference.tools import apply_full_access_tool_descriptions

        # Ask/auto or an omitted mode needing a gate are rejected before auto-switch, so no model is evicted.
        openai_tools = selected_server_tools
        # This path builds its own selection, so the Full access swap must be repeated.
        _full_access = bool(getattr(payload, "bypass_permissions", False))
        if _full_access:
            openai_tools = apply_full_access_tool_descriptions(openai_tools)
        elif sys.platform == "win32":
            from core.inference.tools import apply_terminal_profile_for_request
            openai_tools = await asyncio.to_thread(
                apply_terminal_profile_for_request,
                openai_tools,
                getattr(payload, "sandbox_level", None),
            )

        server_tool_choice = _anthropic_server_tool_choice(openai_tool_choice)
        message = _anthropic_server_tool_refusal(payload, server_tool_choice, openai_tools)
        if message:
            api_monitor.fail(monitor_id, message)
            raise HTTPException(
                status_code = 400,
                detail = anthropic_error_body(
                    message,
                    status = 400,
                    err_type = "invalid_request_error",
                ),
            )

        # Build tool-use system prompt nudge (same logic as /chat/completions)
        _nudge = _build_tool_action_nudge(
            tools = openai_tools,
            model_name = model_name,
            full_access = _full_access,
            user_folder = await _tools_run_in_user_folder(payload, openai_tools),
        )

        if _nudge and openai_messages and openai_messages[0].get("role") == "system":
            _nudge = drop_repeated_protocol(openai_messages[0].get("content"), _nudge)
        if _nudge:
            # Inject into system prompt
            if openai_messages and openai_messages[0].get("role") == "system":
                openai_messages[0]["content"] = (
                    openai_messages[0]["content"].rstrip() + "\n\n" + _nudge
                )
            else:
                openai_messages.insert(0, {"role": "system", "content": _nudge})

        # Strip stale tool-call XML via the protected display helper (think rehearsal and [TOOL_CALLS]
        # prose survive), gated on enabled tool names so documented inactive examples are kept.
        _anthropic_history_gate = _display_tool_name_gate(openai_tools)
        for _msg in openai_messages:
            if _msg.get("role") == "assistant" and isinstance(_msg.get("content"), str):
                _msg["content"] = _strip_tool_xml_for_display(
                    _msg["content"],
                    auto_heal_tool_calls = True,
                    enabled_tool_names = _anthropic_history_gate,
                ).strip()

        def _run_tool_gen():
            return llama_backend.generate_chat_completion_with_tools(
                reasoning_provenance = _think_prov,
                messages = openai_messages,
                replayed_image_parts = tuple(_anthropic_replayed_image_parts),
                tools = openai_tools,
                temperature = temperature,
                top_p = top_p,
                top_k = top_k,
                min_p = min_p,
                repetition_penalty = repetition_penalty,
                presence_penalty = presence_penalty,
                max_tokens = payload.max_tokens,
                stop = stop,
                seed = payload.seed,
                cancel_event = cancel_event,
                max_tool_iterations = DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE,
                on_conversation_grew = _anthropic_recost,
                auto_heal_tool_calls = True,
                nudge_tool_calls = payload.nudge_tool_calls,
                tool_choice = server_tool_choice,
                tool_call_timeout = 300,
                session_id = payload.session_id,
                thread_id = payload.thread_id,
                # Anthropic passthrough has no rag_scope field (RAG is local-only).
                rag_scope = getattr(payload, "rag_scope", None),
                disable_parallel_tool_use = _disable_parallel,
                bypass_permissions = bool(payload.bypass_permissions),
                permission_mode = getattr(payload, "permission_mode", None),
                sandbox_level = getattr(payload, "sandbox_level", None),
                promote_reasoning_only = False,
                perf_callback = _monitor_perf_callback(
                    monitor_id,
                    llama_backend.context_length,
                ),
                replay_preserve_thinking = not _anthropic_history_has_thinking(payload),
                website_policy = website_policy,
                **_reasoning_args,
            )

        if payload.stream:
            return await _admitted_anthropic(
                _anthropic_tool_stream(
                    request,
                    cancel_event,
                    _run_tool_gen,
                    message_id,
                    model_name,
                    llama_backend = llama_backend,
                    openai_messages = openai_messages,
                    openai_tools = openai_tools,
                    disable_parallel_tool_use = _disable_parallel,
                    parse_think = _think_parsing_expected(llama_backend, payload),
                    think_provenance = _think_prov,
                    count_template_kwargs = _anthropic_count_template_kwargs(
                        llama_backend, _reasoning_args
                    ),
                ),
                # Same server-side loop the chat route runs, up to 25 rounds on one lease.
                tool_loop = True,
            )
        return await _admitted_anthropic(
            _anthropic_tool_non_streaming(
                request,
                _run_tool_gen,
                message_id,
                model_name,
                disable_parallel_tool_use = _disable_parallel,
                openai_tools = openai_tools,
                parse_think = _think_parsing_expected(llama_backend, payload),
                think_provenance = _think_prov,
                cancel_event = cancel_event,
            ),
            tool_loop = True,
        )

    # ── No-tool path ──────────────────────────────────────────
    # Ganjalf: stop sequences enforced by the generator so the reply can name the one that matched.
    _stop_report: dict = {}

    def _run_plain_gen():
        return llama_backend.generate_chat_completion(
            reasoning_provenance = _think_prov,
            stop_report = _stop_report,
            messages = openai_messages,
            temperature = temperature,
            top_p = top_p,
            top_k = top_k,
            min_p = min_p,
            repetition_penalty = repetition_penalty,
            presence_penalty = presence_penalty,
            max_tokens = payload.max_tokens,
            stop = stop,
            seed = payload.seed,
            cancel_event = cancel_event,
            promote_reasoning_only = False,
            perf_callback = _monitor_perf_callback(
                monitor_id,
                llama_backend.context_length,
            ),
            replay_preserve_thinking = not _anthropic_history_has_thinking(payload),
            **_reasoning_args,
        )

    if payload.stream:
        return await _admitted_anthropic(
            _anthropic_plain_stream(
                request,
                cancel_event,
                _run_plain_gen,
                message_id,
                model_name,
                llama_backend = llama_backend,
                openai_messages = openai_messages,
                parse_think = _think_parsing_expected(llama_backend, payload),
                think_provenance = _think_prov,
                count_template_kwargs = _anthropic_count_template_kwargs(
                    llama_backend, _reasoning_args
                ),
                stop_report = _stop_report,
            )
        )
    return await _admitted_anthropic(
        _anthropic_plain_non_streaming(
            request,
            _run_plain_gen,
            message_id,
            model_name,
            parse_think = _think_parsing_expected(llama_backend, payload),
            think_provenance = _think_prov,
            cancel_event = cancel_event,
            stop_report = _stop_report,
        )
    )


class _AnthropicToolEventRules:
    """What the server-tool stream does with each tool-loop event, whatever produced it."""

    def __init__(self, emitter, openai_tools, disable_parallel_tool_use, think_provenance) -> None:
        self._emitter = emitter
        # Gate the display strip on the declared tools: an inactive NAME[ARGS]{...} in a final
        # answer is prose and must survive in the delivered text.
        self._display_names = _display_tool_name_gate(openai_tools)
        self._disable_parallel_tool_use = disable_parallel_tool_use
        self._finish_reason = None
        # Response ends on a pending tool_use block rather than final text; a server tool
        # that keeps generating flips this back to False.
        self._ends_on_tool_use = False
        self._tool_blocks_emitted = 0
        self._drop_until_tool_end = False
        self._span_guard = _ReasoningSpanGuard(think_provenance)
        self._turn_raw = ""
        # Last drop-branch keepalive, seeded to stream start so a chatty tool busy past the
        # stall window still gets one though its events are dropped.
        self._last_drop_keepalive = time.monotonic()

    def feed(self, event: dict) -> list:
        etype = event.get("type")
        if etype == "heartbeat":
            # Tool-wrapper heartbeat -> SSE keepalive, checked BEFORE the drop skip:
            # a dropped tool still runs and suppresses the stall keepalive.
            return [_OPENAI_PASSTHROUGH_SSE_KEEPALIVE]
        if etype in ("tool_output", "tool_args"):
            # No Messages equivalent, but they suppress the stall keepalive: send a rate-limited
            # one instead of going silent past the ~100s proxy cap.
            _now = time.monotonic()
            if _now - self._last_drop_keepalive >= _LOCAL_TOOL_STREAM_STALL_KEEPALIVE_S:
                self._last_drop_keepalive = _now
                return [_OPENAI_PASSTHROUGH_SSE_KEEPALIVE]
            return []
        # Released before the tool block opens (the emitter's cursor still holds the turn) and before a cursor reset.
        released = (
            self._release_held_mention()
            if etype in ("tool_start", "tool_end") or (etype == "status" and not event.get("text"))
            else []
        )
        if self._drop_until_tool_end:
            # Skip through the dropped call's tool_end.
            if etype == "tool_end":
                self._drop_until_tool_end = False
            return released
        if etype == "metadata":
            _fr = event.get("finish_reason")
            if _fr is not None:
                self._finish_reason = _fr
        # Strip leaked tool XML first; the protected helper keeps <think> rehearsal and balanced
        # [TOOL_CALLS] prose, which a raw sub corrupts.
        if etype == "content":
            event = dict(event)
            self._turn_raw = event["text"]
            event["text"] = self._span_guard.strip(
                event["text"],
                auto_heal_tool_calls = True,
                enabled_tool_names = self._display_names,
            )
        # Parallel cap by state, not id: ids may be empty.
        if etype == "tool_start":
            if self._disable_parallel_tool_use and self._tool_blocks_emitted >= 1:
                self._drop_until_tool_end = True
                return released
            self._ends_on_tool_use = True
        elif etype == "tool_end":
            self._tool_blocks_emitted += 1
            self._span_guard.tool_end()
            # Unsloth ran the tool server-side, so the response no longer ends on a pending
            # client action; otherwise stop_reason "tool_use" tells the client to run it again.
            self._ends_on_tool_use = False
        elif etype == "status" and event.get("new_pass"):
            self._span_guard.tool_end()
        elif etype == "content" and event.get("text"):
            self._ends_on_tool_use = False
        return released + self._emitter.feed(event)

    def _release_held_mention(self) -> list:
        """A backticked tag still held when its turn ends never closed: emit what the full strip keeps."""
        raw, self._turn_raw = self._turn_raw, ""
        if not raw or _pending_mention_cut(raw) < 0:
            return []
        return self._emitter.feed(
            {
                "type": "content",
                "text": self._span_guard.strip(
                    raw,
                    auto_heal_tool_calls = True,
                    enabled_tool_names = self._display_names,
                    hold = False,
                ),
            }
        )

    def finish(self) -> list:
        released = self._release_held_mention()
        stop_reason = openai_finish_to_anthropic_stop(
            self._finish_reason, had_tool_calls = self._ends_on_tool_use
        )
        return released + self._emitter.finish(stop_reason = stop_reason, stop_sequence = None)


async def _anthropic_tool_stream(
    request,
    cancel_event,
    run_gen,
    message_id,
    model_name,
    llama_backend = None,
    openai_messages = None,
    openai_tools = None,
    disable_parallel_tool_use = False,
    parse_think = True,
    think_provenance = None,
    count_template_kwargs = None,
):
    """Streaming response for the tool-calling path."""
    _sentinel = object()

    # Prompt-token count for message_start.usage.input_tokens. count_chat_tokens
    # makes blocking HTTP calls to llama-server, so run it off the event loop.
    # Pass the tools so tool-schema tokens are counted (the generator renders
    # them too), matching the non-stream / count_tokens / passthrough paths.
    input_tokens = 0
    if llama_backend is not None and openai_messages is not None:
        input_tokens = await asyncio.to_thread(
            lambda: llama_backend.count_chat_tokens(
                openai_messages,
                None,
                openai_tools,
                chat_template_kwargs = count_template_kwargs,
            )
        )

    async def _stream():
        from core.inference.llama_keepwarm import mark_response_failed

        # Without a tracker entry a non-forced /unload tears the server down mid-response. Entered in the
        # body so an unstarted response leaves nothing behind.
        _tracker = _TrackedCancel(cancel_event, model = model_name, kind = "messages")
        _tracker.__enter__()
        try:
            emitter = AnthropicStreamEmitter(
                parse_think = parse_think, think_provenance = think_provenance
            )
            for line in emitter.start(message_id, model_name, input_tokens = input_tokens):
                yield line
            rules = _AnthropicToolEventRules(
                emitter, openai_tools, disable_parallel_tool_use, think_provenance
            )

            # The respawn refit records the refusal from the worker thread, so open the slot out here first.
            context_refusal.open_slot()
            gen = run_gen()
            gen_step = ThreadStepper(gen).next
            _next_task = None
            # The in-loop poll fires only between events, so a mid-prefill disconnect needs a watcher.
            disconnect_watcher = asyncio.create_task(
                _await_disconnect_then_cancel(request, cancel_event)
            )
            try:
                while True:
                    if cancel_event.is_set() or await request.is_disconnected():
                        cancel_event.set()
                        # Flag failed so the middleware won't claim a preview-owned model for this stream.
                        mark_response_failed(getattr(request, "scope", None))
                        return
                    # Stall keepalive: silent backend segments must not idle the SSE stream past proxy timeouts.
                    _next_task = asyncio.create_task(gen_step(_sentinel))
                    while True:
                        _done_tasks, _ = await asyncio.wait(
                            {_next_task},
                            timeout = _LOCAL_TOOL_STREAM_STALL_KEEPALIVE_S,
                        )
                        if _done_tasks:
                            break
                        yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                    event = _next_task.result()
                    # Done; drop the reference so the finally-block drain no-ops.
                    _next_task = None
                    if event is _sentinel:
                        break
                    for line in rules.feed(event):
                        yield line
            except Exception as e:
                logger.error("anthropic_messages stream error: %s", e)
                # force=True so an unclassified failure emits an SSE error, not a clean-looking message_stop.
                _error_event = _anthropic_stream_error_event(e, force = True)
                if _error_event is not None:
                    yield _error_event
                    return
            finally:
                await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
                # Drain the next(gen) worker before closing; closing first races into 'already executing'.
                await _drain_pending_worker(_next_task, cancel_event)
                if gen is not None:
                    try:
                        await asyncio.to_thread(gen.close)
                    except (RuntimeError, ValueError):
                        pass

            for line in rules.finish():
                yield line
        finally:
            _tracker.__exit__(None, None, None)

    return _sse_streaming_response(_stream())


async def _anthropic_plain_stream(
    request,
    cancel_event,
    run_gen,
    message_id,
    model_name,
    llama_backend = None,
    openai_messages = None,
    parse_think = True,
    think_provenance = None,
    count_template_kwargs = None,
    stop_report = None,
):
    """Streaming response for the no-tool path."""
    _sentinel = object()

    # count_chat_tokens makes blocking HTTP calls to llama-server, so it runs off the event loop.
    input_tokens = 0
    if llama_backend is not None and openai_messages is not None:
        input_tokens = await asyncio.to_thread(
            lambda: llama_backend.count_chat_tokens(
                openai_messages, chat_template_kwargs = count_template_kwargs
            )
        )

    async def _stream():
        from core.inference.llama_keepwarm import mark_response_failed

        # Tracked so a non-forced /unload does not tear down llama-server mid-response.
        _tracker = _TrackedCancel(cancel_event, model = model_name, kind = "messages")
        _tracker.__enter__()
        try:
            emitter = AnthropicStreamEmitter(
                parse_think = parse_think, think_provenance = think_provenance
            )
            for line in emitter.start(message_id, model_name, input_tokens = input_tokens):
                yield line

            captured_finish_reason = None

            gen = run_gen()
            gen_step = ThreadStepper(gen).next
            _next_task = None
            # Watcher cancels on disconnect since the in-loop poll only runs between chunks, not mid-prefill.
            disconnect_watcher = asyncio.create_task(
                _await_disconnect_then_cancel(request, cancel_event)
            )
            try:
                while True:
                    if cancel_event.is_set() or await request.is_disconnected():
                        cancel_event.set()
                        # Mark cancelled streams failed so the middleware does not claim a preview-owned model.
                        mark_response_failed(getattr(request, "scope", None))
                        return
                    # Stall keepalive each window while next(gen) runs in a worker.
                    _next_task = asyncio.create_task(gen_step(_sentinel))
                    while True:
                        _done_tasks, _ = await asyncio.wait(
                            {_next_task},
                            timeout = _LOCAL_TOOL_STREAM_STALL_KEEPALIVE_S,
                        )
                        if _done_tasks:
                            break
                        yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                    cumulative = _next_task.result()
                    # Done; drop the reference so the finally-block drain no-ops.
                    _next_task = None
                    if cumulative is _sentinel:
                        break
                    if isinstance(cumulative, dict):
                        if cumulative.get("type") == "metadata":
                            _fr = cumulative.get("finish_reason")
                            if _fr is not None:
                                captured_finish_reason = _fr
                            for line in emitter.feed(cumulative):
                                yield line
                        continue
                    # Plain generator yields cumulative text strings
                    for line in emitter.feed({"type": "content", "text": cumulative}):
                        yield line
            except Exception as e:
                logger.error("anthropic_messages stream error: %s", e)
                # force=True so an unclassified mid-stream failure yields an SSE error, not a clean message_stop.
                _error_event = _anthropic_stream_error_event(e, force = True)
                if _error_event is not None:
                    yield _error_event
                    return
            finally:
                await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
                # Drain a still-running next(gen) worker before closing gen, or closing races 'already executing'.
                await _drain_pending_worker(_next_task, cancel_event)
                if gen is not None:
                    try:
                        await asyncio.to_thread(gen.close)
                    except (RuntimeError, ValueError):
                        pass

            stop_reason = openai_finish_to_anthropic_stop(
                captured_finish_reason, had_tool_calls = False
            )
            for line in emitter.finish(
                stop_reason = stop_reason,
                stop_sequence = (stop_report or {}).get("hit")
                if stop_reason == "stop_sequence"
                else None,
            ):
                yield line
        finally:
            _tracker.__exit__(None, None, None)

    return _sse_streaming_response(_stream())


def _anthropic_map_generation_error(e: Exception) -> HTTPException:
    """Map an upstream 4xx / context-overflow generation error to a clean
    Anthropic 400 invalid_request_error. Genuine 5xx errors stay 500."""
    if _classify_llama_generation_error(e) is not None:
        return HTTPException(
            status_code = 400,
            detail = anthropic_error_body(
                _friendly_error(e),
                status = 400,
                err_type = "invalid_request_error",
            ),
        )
    return HTTPException(status_code = 500, detail = _friendly_error(e))


_WRAPPED_SO_FAR = "_wrapped_so_far"


def _collect_anthropic_events(run_gen, think_provenance = None) -> list:
    """Drains generator; upstream 4xx or context overflow becomes Anthropic 400; stamps think_provenance."""

    def _drain():
        for event in run_gen():
            if (
                think_provenance is not None
                and isinstance(event, dict)
                and event.get("type") == "content"
            ):
                # Content events are freshly built per yield, so stamping them
                # cannot leak into any shared event constant.
                event[_WRAPPED_SO_FAR] = int(think_provenance.get("wrapped", 0))
            yield event

    try:
        return list(_drain())
    except HTTPException:
        raise
    except Exception as e:
        raise _anthropic_map_generation_error(e)


def _anthropic_message_json_response(
    message_id,
    model_name,
    content_blocks,
    stop_reason,
    usage,
    stop_sequence = None,
) -> Response:
    """Assemble the terminal Anthropic non-streaming JSON response shared by the
    tool / plain / passthrough paths."""
    from core.inference.anthropic_compat import (  # noqa: PLC0415
        _context_management_field,
        anthropic_usage_split,
    )

    input_tokens, cache_creation, cache_read = anthropic_usage_split(usage)
    return _model_json_response(
        AnthropicMessagesResponse(
            id = message_id,
            model = model_name,
            content = content_blocks,
            stop_reason = stop_reason,
            stop_sequence = stop_sequence,
            usage = AnthropicUsage(
                input_tokens = input_tokens,
                cache_creation_input_tokens = cache_creation,
                cache_read_input_tokens = cache_read,
                output_tokens = usage.get("completion_tokens", 0),
            ),
            context_management = _context_management_field(),
        )
    )


def _split_think_segments(text: str, wrap: Optional[dict] = None) -> list:
    """Only one leading think block is parsed; later tags are literal, unclosed one runs to end of string."""
    stripped = text.lstrip()
    if not stripped.startswith("<think>"):
        return [("text", text)] if text else []
    lead_ws = text[: len(text) - len(stripped)]
    rest = stripped[len("<think>") :]
    if wrap is not None:
        # The recorded reasoning length means a literal '</think>' inside the trace never ends it early.
        n = int(wrap.get("len", 0))
        thinking, after = rest[:n], rest[n:]
        if after.startswith("</think>"):
            after = after[len("</think>") :]
    else:
        close = rest.find("</think>")
        if close == -1:
            thinking, after = rest, ""
        else:
            thinking, after = rest[:close], rest[close + len("</think>") :]
    segments: list = []
    if lead_ws:
        segments.append(("text", lead_ws))
    if thinking:
        segments.append(("thinking", thinking))
    if after:
        segments.append(("text", after))
    return segments


def _think_markup_to_blocks(text: str, wrap: Optional[dict] = None) -> list:
    """Expand one text run into ordered thinking / text response blocks."""
    blocks: list = []
    for kind, seg in _split_think_segments(text, wrap):
        if kind == "thinking":
            if seg.strip():
                blocks.append(AnthropicResponseThinkingBlock(thinking = seg))
        elif seg.strip():
            # Whitespace only decides emptiness; delivered text stays verbatim.
            blocks.append(AnthropicResponseTextBlock(text = seg))
    return blocks


def _anthropic_tool_response_from_events(
    events,
    message_id,
    model_name,
    disable_parallel_tool_use = False,
    openai_tools = None,
    parse_think = True,
    think_provenance = None,
):
    """Deltas merge into trailing text; tool_end or empty status resets the cumulative cursor."""
    content_blocks: list = []
    tool_blocks_by_id: dict[
        str, Union[AnthropicResponseToolUseBlock, AnthropicResponseServerToolUseBlock]
    ] = {}
    usage = {}
    prev_text = ""
    captured_finish_reason = None
    # Gate the display strip on declared tools: an inactive NAME[ARGS]{...} in a final answer is prose.
    _display_names = _display_tool_name_gate(openai_tools)
    # Pending client tool_use: cleared by tool_end for server-run tools, or by trailing text.
    ends_on_tool_use = False

    _span_guard = _ReasoningSpanGuard(think_provenance)
    # Key presence means genuine reasoning; the value may be None if only the count was recorded.
    _block_wrap: dict = {}
    turn_event = None

    new_block = False

    def _add_text(clean: str) -> None:
        nonlocal prev_text, ends_on_tool_use, new_block
        new = clean[len(prev_text) :]
        prev_text = clean
        if new:
            ends_on_tool_use = False
            if (
                not new_block
                and content_blocks
                and isinstance(content_blocks[-1], AnthropicResponseTextBlock)
            ):
                content_blocks[-1].text += new
            else:
                content_blocks.append(AnthropicResponseTextBlock(text = new))
                new_block = False
                # The wrap belongs to the block that OPENS this turn's span (a client tool_use can interrupt it).
                if _span_guard.claimed and new.startswith("<think>"):
                    _block_wrap[len(content_blocks) - 1] = _span_guard.claimed_wrap

    def _release_held_mention() -> None:
        nonlocal turn_event
        last, turn_event = turn_event, None
        if last is None or _pending_mention_cut(last["text"]) < 0:
            return
        _add_text(
            _span_guard.strip(
                last["text"],
                auto_heal_tool_calls = True,
                enabled_tool_names = _display_names,
                wrapped_so_far = last.get(_WRAPPED_SO_FAR),
                hold = False,
            )
        )

    for event in events:
        etype = event.get("type", "")
        if etype == "content":
            turn_event = event
            # Strip leaked tool XML (protected helper keeps think rehearsal and trailing prose).
            _add_text(
                _span_guard.strip(
                    event["text"],
                    auto_heal_tool_calls = True,
                    enabled_tool_names = _display_names,
                    wrapped_so_far = event.get(_WRAPPED_SO_FAR),
                )
            )
        elif etype == "status" and not event.get("text"):
            _release_held_mention()
            prev_text = ""
            if event.get("new_pass"):
                # A fresh pass reopens its own leading wrap in its own block, as after tool_end.
                _span_guard.tool_end()
                new_block = True
        elif etype == "tool_start":
            # Text ahead of the tool_use block, while prev_text still holds the turn.
            _release_held_mention()
            tool_call_id = event["tool_call_id"]
            arguments = event.get("arguments", {})
            existing_tool_block = tool_blocks_by_id.get(tool_call_id) if tool_call_id else None
            if existing_tool_block is not None:
                if arguments or not existing_tool_block.input:
                    existing_tool_block.input = arguments
                if event.get("tool_name") and not existing_tool_block.name:
                    existing_tool_block.name = event["tool_name"]
            else:
                block_cls, id_prefix = (
                    (AnthropicResponseServerToolUseBlock, "srvtoolu_")
                    if event["tool_name"] == "web_search"
                    else (AnthropicResponseToolUseBlock, "toolu_")
                )
                tool_block = block_cls(
                    id = anthropic_tool_use_id(tool_call_id, id_prefix),
                    name = event["tool_name"],
                    input = arguments,
                )
                if tool_call_id:
                    tool_blocks_by_id[tool_call_id] = tool_block
                content_blocks.append(tool_block)
            ends_on_tool_use = True
        elif etype == "tool_end":
            _release_held_mention()
            prev_text = ""
            _span_guard.tool_end()
            # Text-parsed calls restart at call_0 each loop, so a later call may reuse this id; open a new block.
            search_call = tool_blocks_by_id.pop(event.get("tool_call_id"), None)
            if isinstance(search_call, AnthropicResponseServerToolUseBlock):
                content_blocks.append(
                    AnthropicResponseWebSearchToolResultBlock(
                        tool_use_id = search_call.id,
                        content = web_search_tool_result_content(
                            event.get("result", ""), search_call.input
                        ),
                    )
                )
            # Server-executed: no longer pending a client action (see above).
            ends_on_tool_use = False
        elif etype == "metadata":
            usage = event.get("usage", {})
            _fr = event.get("finish_reason")
            if _fr is not None:
                captured_finish_reason = _fr
    _release_held_mention()

    # With provenance use the span guard wrap for that turn, not a re-derived one; else leading-tag rule.
    if parse_think:
        _expanded: list = []
        for _i, block in enumerate(content_blocks):
            if think_provenance is None:
                if isinstance(block, AnthropicResponseTextBlock) and block.text.lstrip().startswith(
                    "<think>"
                ):
                    _expanded.extend(_think_markup_to_blocks(block.text, None))
                    continue
            elif _i in _block_wrap:
                _expanded.extend(_think_markup_to_blocks(block.text, _block_wrap[_i]))
                continue
            _expanded.append(block)
        content_blocks = _expanded

    # disable_parallel_tool_use keeps the first tool_use block and drops later ones.
    if disable_parallel_tool_use:
        _seen_tool_use = False
        _capped: list = []
        for block in content_blocks:
            if isinstance(block, AnthropicResponseToolUseBlock):
                if _seen_tool_use:
                    continue
                _seen_tool_use = True
            _capped.append(block)
        content_blocks = _capped

    # 'tool_use' only if the last tool_start had no following tool_end or trailing text.
    stop_reason = openai_finish_to_anthropic_stop(
        captured_finish_reason, had_tool_calls = ends_on_tool_use
    )

    return _anthropic_message_json_response(
        message_id, model_name, content_blocks, stop_reason, usage
    )


async def _anthropic_tool_non_streaming(
    request,
    run_gen,
    message_id,
    model_name,
    disable_parallel_tool_use = False,
    openai_tools = None,
    parse_think = True,
    think_provenance = None,
    cancel_event = None,
):
    """Generate and reduce a tool response entirely off the event loop."""

    def _drain_and_build():
        return _anthropic_tool_response_from_events(
            _collect_anthropic_events(run_gen, think_provenance),
            message_id,
            model_name,
            disable_parallel_tool_use = disable_parallel_tool_use,
            openai_tools = openai_tools,
            parse_think = parse_think,
            think_provenance = think_provenance,
        )

    disconnect_watcher = asyncio.create_task(_await_disconnect_then_cancel(request, cancel_event))
    try:
        response = await _run_blocking_generation(
            _drain_and_build,
            cancel_event,
            name = "anthropic-tool-nonstream",
            daemon = True,
        )
    finally:
        await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
    # Partial output: unmarked, keepwarm middleware treats it as clean and steals a preview's model.
    if cancel_event is not None:
        _mark_cancelled_json_response_failed(request, cancel_event)
    return response


def _anthropic_plain_response_from_events(
    events,
    message_id,
    model_name,
    parse_think = True,
    think_provenance = None,
    stop_report = None,
):
    """Reduce collected plain events into one non-streaming response."""
    text_parts = []
    usage = {}
    prev_text = ""
    captured_finish_reason = None

    for cumulative in events:
        if isinstance(cumulative, dict):
            if cumulative.get("type") == "metadata":
                usage = cumulative.get("usage", {})
                _fr = cumulative.get("finish_reason")
                if _fr is not None:
                    captured_finish_reason = _fr
            continue
        new = cumulative[len(prev_text) :]
        prev_text = cumulative
        if new:
            text_parts.append(new)

    full_text = "".join(text_parts)
    # With provenance, only a leading <think> the generator wrapped is parsed; a literal one stays text.
    _wrapped = think_provenance is None or think_provenance.get("wrapped", 0) > 0
    _wrap_entries = (think_provenance or {}).get("wraps") or []
    content_blocks: list = []
    if full_text and parse_think and _wrapped:
        content_blocks = _think_markup_to_blocks(
            full_text, _wrap_entries[0] if _wrap_entries else None
        )
    elif full_text:
        content_blocks = [AnthropicResponseTextBlock(text = full_text)]

    stop_reason = openai_finish_to_anthropic_stop(captured_finish_reason, had_tool_calls = False)

    return _anthropic_message_json_response(
        message_id,
        model_name,
        content_blocks,
        stop_reason,
        usage,
        stop_sequence = (stop_report or {}).get("hit") if stop_reason == "stop_sequence" else None,
    )


async def _anthropic_plain_non_streaming(
    request,
    run_gen,
    message_id,
    model_name,
    parse_think = True,
    think_provenance = None,
    cancel_event = None,
    stop_report = None,
):
    """Generate and reduce a plain response entirely off the event loop."""

    def _drain_and_build():
        return _anthropic_plain_response_from_events(
            _collect_anthropic_events(run_gen),
            message_id,
            model_name,
            parse_think = parse_think,
            think_provenance = think_provenance,
            stop_report = stop_report,
        )

    disconnect_watcher = asyncio.create_task(_await_disconnect_then_cancel(request, cancel_event))
    try:
        response = await _run_blocking_generation(
            _drain_and_build,
            cancel_event,
            name = "anthropic-plain-nonstream",
        )
    finally:
        await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
    # A 200 built from partial output must be marked failed, or keepwarm reads it as a clean completion.
    if cancel_event is not None:
        _mark_cancelled_json_response_failed(request, cancel_event)
    return response


# =====================================================================
# Client-side tool pass-through (Anthropic-native tools field)
# =====================================================================


_JSON_SCHEMA_MAP_KEYWORDS = frozenset(
    {
        "$defs",
        "definitions",
        "dependentSchemas",
        "patternProperties",
        "properties",
    }
)
_JSON_SCHEMA_SINGLE_KEYWORDS = frozenset(
    {
        "additionalProperties",
        "contains",
        "contentSchema",
        "else",
        "if",
        "items",
        "not",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
# "items" is in both sets: draft 2020-12 gives it one schema, draft-07 a tuple of them.
_JSON_SCHEMA_LIST_KEYWORDS = frozenset({"allOf", "anyOf", "items", "oneOf", "prefixItems"})
# Max bound per keyword under the 2000-rule llama.cpp budget; past it bounds compile unbounded.
_JSON_SCHEMA_REPETITION_LIMITS = {
    "maxItems": 1997,
    "maxLength": 1999,
    "minItems": 2000,
    "minLength": 1999,
}


def _is_json_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _llama_compatible_tool_schema(schema):
    """Drops unanchored patterns and repetition bounds llama.cpp rejects; anchoring would change matches."""
    if not isinstance(schema, dict):
        return schema

    compatible = dict(schema)
    pattern = compatible.get("pattern")
    if isinstance(pattern, str) and not (pattern.startswith("^") and pattern.endswith("$")):
        compatible.pop("pattern")
    for keyword, limit in _JSON_SCHEMA_REPETITION_LIMITS.items():
        bound = compatible.get(keyword)
        # An integral bound can decode to float, and llama.cpp reads one either way.
        if _is_json_number(bound) and bound > limit:
            compatible.pop(keyword)
    # min > max becomes a descending repetition that llama-grammar.cpp expands until OOM: drop both.
    for lower, upper in (("minItems", "maxItems"), ("minLength", "maxLength")):
        low, high = compatible.get(lower), compatible.get(upper)
        if _is_json_number(low) and _is_json_number(high) and low > high:
            compatible.pop(lower)
            compatible.pop(upper)

    for keyword in _JSON_SCHEMA_MAP_KEYWORDS:
        children = compatible.get(keyword)
        if isinstance(children, dict):
            compatible[keyword] = {
                key: _llama_compatible_tool_schema(value) for key, value in children.items()
            }

    for keyword in _JSON_SCHEMA_SINGLE_KEYWORDS:
        child = compatible.get(keyword)
        if isinstance(child, dict):
            compatible[keyword] = _llama_compatible_tool_schema(child)

    for keyword in _JSON_SCHEMA_LIST_KEYWORDS:
        children = compatible.get(keyword)
        if isinstance(children, list):
            compatible[keyword] = [_llama_compatible_tool_schema(value) for value in children]

    return compatible


def _llama_compatible_response_format(response_format):
    """Copy whose guided schema llama.cpp can compile; json_object and nested json_schema both feed it."""
    if not isinstance(response_format, dict):
        return response_format

    compatible = dict(response_format)
    schema = compatible.get("schema")
    if isinstance(schema, dict):
        compatible["schema"] = _llama_compatible_tool_schema(schema)
    wrapper = compatible.get("json_schema")
    if isinstance(wrapper, dict) and isinstance(wrapper.get("schema"), dict):
        compatible["json_schema"] = {
            **wrapper,
            "schema": _llama_compatible_tool_schema(wrapper["schema"]),
        }
    return compatible


def _llama_compatible_tools(openai_tools):
    if not isinstance(openai_tools, list):
        return openai_tools

    compatible_tools = []
    for tool in openai_tools:
        if not isinstance(tool, dict):
            compatible_tools.append(tool)
            continue
        function = tool.get("function")
        parameters = function.get("parameters") if isinstance(function, dict) else None
        if not isinstance(parameters, dict):
            compatible_tools.append(tool)
            continue
        compatible_tools.append(
            {
                **tool,
                "function": {
                    **function,
                    "parameters": _llama_compatible_tool_schema(parameters),
                },
            }
        )
    return compatible_tools


def _build_passthrough_payload(
    openai_messages,
    openai_tools,
    temperature,
    top_p,
    top_k,
    max_tokens,
    stream,
    stop = None,
    min_p = None,
    repetition_penalty = None,
    presence_penalty = None,
    frequency_penalty = None,
    logit_bias = None,
    tool_choice = "auto",
    response_format = None,
    chat_template_kwargs = None,
    backend_ctx = None,
    seed = None,
    stream_options = None,
    markup = None,
    thinking_budget_tokens = None,
):
    from core.inference.chat_template_helpers import (
        forced_tool_catalog,
        neutralize_control_markup_in_messages,
        neutralize_tool_descriptions,
        reconciled_tool_choice,
    )

    # Llama-server templates /v1/messages bodies itself; never use the OpenAI builder below.
    _pt_markup = markup
    body = {
        "messages": neutralize_control_markup_in_messages(openai_messages, None, _pt_markup),
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": stream,
    }
    # Tested after the rewrite: an all-injected catalog drops to empty, and [] still advertises tools.
    safe_tools = neutralize_tool_descriptions(openai_tools, None, _pt_markup)
    if safe_tools:
        # A forced tool dropped from the safe catalog falls back to 'auto', or llama-server gets raw markup.
        tool_choice = reconciled_tool_choice(tool_choice, openai_tools, safe_tools)
        # llama-server reads tool_choice only as a string and treats an object as "auto".
        forced_tools = forced_tool_catalog(tool_choice, safe_tools)
        if forced_tools:
            safe_tools, tool_choice = forced_tools, "required"
        body["tools"] = llama_grammar_tools(_llama_compatible_tools(safe_tools))
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
    _apply_seeded_llama_request(body, seed)
    if stream and stream_options is not None:
        body["stream_options"] = stream_options
    body["max_tokens"] = (
        max_tokens if max_tokens is not None else (backend_ctx or _DEFAULT_MAX_TOKENS_FLOOR)
    )
    # Normalize stop like the non-passthrough path, so an empty stop string is not forwarded verbatim.
    _stop = _normalize_stop_sequences(stop)
    if _stop:
        body["stop"] = _stop
    if min_p is not None:
        body["min_p"] = min_p
    if repetition_penalty is not None:
        # llama-server's field is "repeat_penalty", not "repetition_penalty".
        body["repeat_penalty"] = repetition_penalty
    if presence_penalty is not None:
        body["presence_penalty"] = presence_penalty
    if frequency_penalty is not None:
        body["frequency_penalty"] = frequency_penalty
    if logit_bias:
        # Spec {token id: bias} object; llama-server ignores out-of-vocab ids.
        body["logit_bias"] = logit_bias
    if response_format is not None:
        # llama-server reads response_format flat at the request root (as the OpenAI SDK sends it).
        body["response_format"] = _llama_compatible_response_format(response_format)
    if chat_template_kwargs is not None:
        # Forward template overrides like enable_thinking so the Jinja template follows the caller's mode.
        body["chat_template_kwargs"] = chat_template_kwargs
    if thinking_budget_tokens is not None:
        body["thinking_budget_tokens"] = thinking_budget_tokens
    return body


def _nudge_retry_messages(
    body,
    data,
    allowed_tools,
    markup = None,
):
    """Neutralize the whole text so the prefix keeps KV cache; raw-catalog allowed_tools could return."""
    from core.inference.chat_template_helpers import neutralize_control_markup_in_messages

    # Same profile the body used: curated patterns would rewrite the prefix and miss the KV cache.
    return neutralize_control_markup_in_messages(
        [*body.get("messages", []), *nudge_messages(data, allowed_tools)], None, markup
    )


def _anthropic_passthrough_chunk_lines(
    emitter, chunk, request, disable_parallel_tool_use: bool
) -> tuple[list[str], bool]:
    """One OpenAI chat chunk -> Anthropic SSE lines; True when an in-band error ended the stream."""
    if isinstance(chunk, dict):
        error_message = _monitor_openai_error_message(chunk)
        if error_message:
            # A 200 SSE error payload has no choices, so feed_chunk would end cleanly and the
            # middleware would claim a preview-owned model: flag failed and send an error event.
            from core.inference.llama_keepwarm import mark_response_failed
            mark_response_failed(getattr(request, "scope", None))
            # The formatter recovers n_prompt_tokens/n_ctx from the payload when the message lacks them.
            return [
                _anthropic_upstream_stream_error_event(
                    error_message,
                    counts_source = _json_dumps_safe(chunk.get("error", chunk)),
                )
            ], True
    if disable_parallel_tool_use:
        _drop_parallel_tool_call_deltas(chunk)
    return emitter.feed_chunk(chunk), False


async def _anthropic_passthrough_stream(
    request,
    cancel_event,
    llama_backend,
    openai_messages,
    openai_tools,
    temperature,
    top_p,
    top_k,
    max_tokens,
    message_id,
    model_name,
    stop = None,
    min_p = None,
    repetition_penalty = None,
    presence_penalty = None,
    seed = None,
    tool_choice = "auto",
    session_id = None,
    cancel_id = None,
    disable_parallel_tool_use = False,
    auto_heal_tool_calls = None,
    response_format = None,
    enable_thinking = None,
    reasoning_effort = None,
    preserve_thinking = None,
    parse_think = True,
    thinking_budget_tokens = None,
    context_overflow = None,
):
    """Streaming client-side pass-through: forward tools to llama-server and
    translate its stream to Anthropic SSE without executing anything."""
    from core.inference.anthropic_contract import StopFilter, stop_filter_chunk  # noqa: PLC0415

    # Ganjalf: enforced here so the reply can say stop_sequence and which one (see anthropic_contract).
    _stops = StopFilter(_normalize_stop_sequences(stop))
    body = _build_passthrough_payload(
        openai_messages,
        openai_tools,
        temperature,
        top_p,
        top_k,
        max_tokens,
        True,
        stop = None if _stops.stops else stop,
        min_p = min_p,
        repetition_penalty = repetition_penalty,
        presence_penalty = presence_penalty,
        seed = seed,
        tool_choice = tool_choice,
        response_format = response_format,
        chat_template_kwargs = _reasoning_template_kwargs(
            llama_backend, enable_thinking, reasoning_effort, preserve_thinking
        ),
        thinking_budget_tokens = thinking_budget_tokens,
        backend_ctx = llama_backend.context_length,
        stream_options = {"include_usage": True},
        markup = getattr(llama_backend, "markup_profile", None),
    )

    from core.inference.chat_template_helpers import (
        forced_tool_catalog,
        neutralize_tool_descriptions,
    )

    # Pick the forced tool from the sanitized catalog, as the body does.
    _count_tools = (
        forced_tool_catalog(
            tool_choice,
            neutralize_tool_descriptions(
                openai_tools, None, getattr(llama_backend, "markup_profile", None)
            ),
        )
        or openai_tools
    )

    # Off the loop (blocking HTTP), with tools + reasoning kwargs to match the rendered prompt;
    # awaited only after the upstream send, so it overlaps prefill.
    async def _count_input_tokens() -> int:
        try:
            return await asyncio.to_thread(
                lambda: llama_backend.count_chat_tokens(
                    openai_messages,
                    None,
                    _count_tools,
                    chat_template_kwargs = _reasoning_template_kwargs(
                        llama_backend, enable_thinking, reasoning_effort, preserve_thinking
                    ),
                )
            )
        except Exception:
            # Non-strict, as count_chat_tokens itself: an uncounted prompt reports 0.
            logger.debug("Prompt count for message_start failed", exc_info = True)
            return 0

    input_tokens_task = asyncio.ensure_future(_count_input_tokens())
    _PENDING_INPUT_TOKEN_COUNTS.add(input_tokens_task)
    input_tokens_task.add_done_callback(_PENDING_INPUT_TOKEN_COUNTS.discard)

    # cancel_id mirrors the OpenAI passthrough; registered so a reload cannot yank llama-server.
    _tracker = _TrackedCancel(
        cancel_event,
        cancel_id,
        session_id,
        message_id,
        model = model_name,
        kind = "messages",
    )

    async def _stream():
        # Entered inside the body: aclose() on an unstarted generator runs nothing, so an eager entry
        # leaks and 409s every swap.
        _tracker.__enter__()
        emitter = AnthropicPassthroughEmitter(reasoning_as_thinking = parse_think)
        # Heal only against the sanitized catalog: a dropped unsafe tool must never become a tool_use.
        from core.inference.chat_template_helpers import neutralize_tool_descriptions

        _healing_tools = neutralize_tool_descriptions(
            openai_tools, None, getattr(llama_backend, "markup_profile", None)
        )
        # Gate on the reconciled choice the body carries, not the caller's; 'none' still forbids promotion.
        _allowed_tools = heal_gate(
            auto_heal_tool_calls,
            body.get("tools"),
            body.get("tool_choice"),
            response_format = body.get("response_format"),
        )
        if _allowed_tools:
            emitter.enable_healing(
                _allowed_tools,
                _healing_tools,
                disable_parallel_tool_use = disable_parallel_tool_use,
            )
        _started = False

        async def _message_start_lines() -> list:
            # Once, before any other event: right after dispatch, or ahead of a pre-dispatch error.
            nonlocal _started
            _started = True
            if not input_tokens_task.done():
                # The send's pre-header watcher stops at headers, and the response watchers start only
                # after this; race the count so a cancel or disconnect still reaches upstream promptly.
                watcher = asyncio.ensure_future(_wait_preheader_cancel(cancel_event, request))
                try:
                    await asyncio.wait(
                        {input_tokens_task, watcher}, return_when = asyncio.FIRST_COMPLETED
                    )
                finally:
                    await _stop_local_disconnect_cancel_watcher(watcher)
            input_tokens = input_tokens_task.result() if input_tokens_task.done() else 0
            return list(emitter.start(message_id, model_name, input_tokens = input_tokens))

        # Manage the httpx client, response, AND the aiter_lines() async
        # generator MANUALLY -- no `async with`, no anonymous iterator.
        #
        # On Python 3.13 + httpcore 1.0.x, `async for raw_line in
        # resp.aiter_lines():` creates an anonymous async generator. When the
        # loop exits via `break` (or the generator is orphaned by a mid-stream
        # client disconnect), `async for` does NOT auto-close the iterator like
        # a sync `for` would. The iterator stays reachable only from the current
        # coroutine frame; once `_stream()` returns, the frame is GC'd and the
        # iterator becomes unreachable. The asyncgen finalizer then runs aclose()
        # on a LATER GC pass in a DIFFERENT asyncio task, where httpcore's
        # `HTTP11ConnectionByteStream.aclose()` enters `anyio.CancelScope.__exit__`
        # with a mismatched task and prints `RuntimeError: Attempted to exit
        # cancel scope in a different task` / `RuntimeError: async generator
        # ignored GeneratorExit` as "Exception ignored in:" unraisable warnings.
        #
        # Fix: save `aiter_sse_lines(resp)` as `lines_iter`, and in finally
        # explicitly `await lines_iter.aclose()` BEFORE `resp.aclose()` /
        # `client.aclose()`. This closes the iterator in our own task's event
        # loop, cleaning up the httpcore byte-stream before the asyncgen
        # finalizer has anything orphaned to finalize. Each aclose is wrapped in
        # `try: ... except Exception: pass` so nested anyio cleanup noise can't
        # bubble out.
        client = _llama_stream_client()
        resp = None
        lines_iter = None
        items_iter = None
        cancel_watcher = None
        disconnect_watcher = None
        # Resolved by the route from the request field or UNSLOTH_CONTEXT_OVERFLOW; None keeps the 400.
        _truncate_budget = _OVERFLOW_TRUNCATE_MAX_RETRIES if context_overflow else 0

        def _apply_passthrough_truncation(err_text: str) -> bool:
            nonlocal _truncated_messages
            dropped = _apply_measured_overflow_truncation(body, err_text, context_overflow)
            if dropped is None:
                return False
            _truncated_messages += dropped
            _remember_passthrough_cut(
                _uncut_messages, body, context_overflow, _truncated_messages, _cut_scope
            )
            return True

        try:
            # Inside the try so a disconnect during the replay still releases the tracker.
            _uncut_messages, _cut_scope, _truncated_messages = await _prepare_passthrough_cut(
                llama_backend, body, context_overflow
            )
            upstream = _LlamaUpstream(llama_backend, "/v1/chat/completions")
            while True:
                async with aclosing(
                    upstream.stream_response(
                        client, body, cancel_event, request, announce_dispatch = True
                    )
                ) as opening:
                    async for opened in opening:
                        if opened is _LLAMA_STREAM_DISPATCHED:
                            if not _started:
                                for line in await _message_start_lines():
                                    yield line
                        elif opened is _LLAMA_STREAM_KEEPALIVE:
                            yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                        else:
                            resp = opened
                first_token_deadline = upstream.first_token_deadline
                if resp is None:
                    return

                if resp.status_code == 200:
                    break

                # Headers flushed, so upstream 4xx must surface as in-band Anthropic error, not silent end_turn.
                _err_bytes = await resp.aread()
                _err_text = _err_bytes.decode("utf-8", "replace")
                logger.error(
                    "anthropic passthrough upstream error: status=%s body=%s",
                    resp.status_code,
                    _err_text[:500],
                )
                # Opt-in overflow policy, as on /v1/chat/completions: shrink and retry instead of a 400.
                if (
                    _truncate_budget > 0
                    and _classify_llama_generation_error(Exception(_err_text))
                    and _apply_passthrough_truncation(_err_text)
                ):
                    _truncate_budget -= 1
                    try:
                        await resp.aclose()
                    except Exception:
                        pass
                    resp = None
                    continue
                _err_text = _err_text[:500]
                # The outer 200 stream headers are already flushed, so flag the failure: the
                # middleware must not claim a preview-owned model on a passthrough whose
                # upstream errored before any SSE.
                from core.inference.llama_keepwarm import mark_response_failed

                mark_response_failed(getattr(request, "scope", None))
                _over = bool(_classify_llama_generation_error(Exception(_err_text)))
                yield build_anthropic_sse_event(
                    "error",
                    anthropic_error_body(
                        _anthropic_upstream_error(_err_text),
                        status = 400 if _over else resp.status_code,
                    ),
                )
                return

            # Watchers unblock aiter_lines() during prefill, before in-loop checks can run.
            cancel_watcher = asyncio.create_task(_await_cancel_then_close(cancel_event, resp))
            disconnect_watcher = asyncio.create_task(
                _await_disconnect_then_close(request, resp, cancel_event)
            )
            lines_iter = aiter_sse_lines(resp)
            items_iter = _aiter_llama_stream_items(
                lines_iter,
                cancel_event = cancel_event,
                request = request,
                first_token_deadline = first_token_deadline,
                response = resp,
                keepalive_interval_s = _openai_passthrough_stream_keepalive_interval(),
            )
            async for raw_line in items_iter:
                if raw_line is _LLAMA_STREAM_KEEPALIVE:
                    yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                    continue
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                data_str = raw_line[5:]
                if data_str.strip() == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                chunk = stop_filter_chunk(chunk, _stops)
                lines, failed = _anthropic_passthrough_chunk_lines(
                    emitter, chunk, request, disable_parallel_tool_use
                )
                for line in lines:
                    yield line
                if failed:
                    return
                if _stops.hit is not None:
                    emitter._stop_sequence = _stops.hit
                    break
        except Exception as e:
            if not _started:
                for line in await _message_start_lines():
                    yield line
            if not cancel_event.is_set():
                logger.error("anthropic_messages passthrough stream error: %s", e)
                get_llama_cpp_backend()._maybe_recover_from_mtp_crash(e)
                # The stream already sent 200, so flag it failed or the middleware claims a preview-owned model.
                from core.inference.llama_keepwarm import mark_response_failed

                mark_response_failed(getattr(request, "scope", None))
                event = _anthropic_stream_error_event(
                    e,
                    force = True,
                )
                if event is not None:
                    yield event
                return
        finally:
            if cancel_event.is_set():
                from core.inference.llama_keepwarm import mark_response_failed
                mark_response_failed(getattr(request, "scope", None))
            # The tracker exits after the closes; teardown awaits are bounded.
            try:
                await _aclose_stream_resources(
                    watchers = (cancel_watcher, disconnect_watcher),
                    items = items_iter,
                    iterator = lines_iter,
                    resp = resp,
                    client = client,
                )
            finally:
                _release_admission(tracker = _tracker)

        if cancel_event.is_set():
            return

        _tail = _stops.flush()
        if _tail:
            for line in emitter.feed_chunk({"choices": [{"delta": {"content": _tail}}]}):
                yield line
        for line in emitter.finish():
            yield line

    # Closing an unstarted generator is a no-op, so pass a cleanup hook or the tracker entry leaks.
    return _sse_streaming_response(
        _stream(),
        unstarted_cleanup = _tracked_cancel_unstarted_cleanup(_tracker),
    )


def _sum_passthrough_attempt_stats(first: dict, retry: dict, selected: dict) -> dict:
    """Keep selected content with the chronological attempts' aggregate stats."""
    if not all(isinstance(item, dict) for item in (first, retry, selected)):
        return selected
    if not isinstance(first.get("usage"), dict) or not isinstance(retry.get("usage"), dict):
        return selected
    aggregate = _summed_tool_loop_stats(first, retry)
    result = dict(selected)
    result["usage"] = aggregate["usage"]
    # Two attempts at one reply, not tool passes: the client gets llama-server's usage shape back.
    result["usage"].pop("context_tokens", None)
    if "timings" in aggregate:
        result["timings"] = aggregate["timings"]
    return result


def _anthropic_message_from_openai_completion(
    data: dict,
    message_id,
    model_name,
    *,
    openai_tools,
    allowed_tools,
    disable_parallel_tool_use: bool,
    response_format,
    parse_think: bool,
):
    """A non-streaming OpenAI chat completion -> the Anthropic Messages JSON response."""
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    finish_reason = choice.get("finish_reason")

    healing_active = bool(allowed_tools)
    healed_events = (
        heal_openai_message_events(
            message, allowed_tools, openai_tools, allow_incomplete = finish_reason != "length"
        )
        if healing_active
        else None
    )

    content_blocks = []
    tool_calls = []
    # Anthropic orders thinking ahead of the answer; reading only `content` drops the trace.
    reasoning = message.get("reasoning_content") or ""
    if reasoning.strip():
        if parse_think:
            content_blocks.append(AnthropicResponseThinkingBlock(thinking = reasoning))
        else:
            # Thinking effectively off: the parser shunted a literal
            # example into reasoning_content; reconstruct it as text.
            content_blocks.append(AnthropicResponseTextBlock(text = f"<think>{reasoning}</think>"))
    if healed_events:
        emitted_tool_uses = 0
        for kind, value in healed_events:
            if kind == "text":
                text = str(value).strip()
                if text:
                    content_blocks.append(AnthropicResponseTextBlock(text = text))
                continue
            if disable_parallel_tool_use and emitted_tool_uses >= 1:
                continue
            fn = value.get("function") or {}
            try:
                args = json.loads(fn.get("arguments", "{}"))
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(value)
            emitted_tool_uses += 1
            content_blocks.append(
                AnthropicResponseToolUseBlock(
                    id = anthropic_tool_use_id(value.get("id")),
                    name = fn.get("name", ""),
                    input = args,
                )
            )
    else:
        text = message.get("content") or ""
        if text:
            # Keep unpromoted bytes when healing is active; legacy stripping is only for opted-out
            # or no-client-tool requests. The protected helper preserves <think> rehearsal and
            # balanced [TOOL_CALLS] prose, gated on the declared tools so an inactive
            # NAME[ARGS]{...} example is kept. A client-tool reply cut at the limit keeps its unfinished
            # call: the in-process route already healed it, and that text is all the client gets of it.
            keep_cut_call = openai_tools and finish_reason == "length"
            if not healing_active and response_format is None and not keep_cut_call:
                text = _strip_tool_xml_for_display(
                    text,
                    auto_heal_tool_calls = True,
                    enabled_tool_names = _display_tool_name_gate(openai_tools),
                )
            text = text.strip()
            if text:
                content_blocks.append(AnthropicResponseTextBlock(text = text))

        tool_calls = message.get("tool_calls") or []
        if disable_parallel_tool_use and len(tool_calls) > 1:
            tool_calls = tool_calls[:1]
        for tc in tool_calls:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments", "{}"))
            except json.JSONDecodeError:
                args = {}
            content_blocks.append(
                AnthropicResponseToolUseBlock(
                    id = anthropic_tool_use_id(tc.get("id")),
                    name = fn.get("name", ""),
                    input = args,
                )
            )

    stop_reason = openai_finish_to_anthropic_stop(finish_reason, had_tool_calls = bool(tool_calls))

    usage = data.get("usage") or {}
    return _anthropic_message_json_response(
        message_id,
        model_name,
        content_blocks,
        stop_reason,
        usage,
        stop_sequence = data.get("_ganjalf_stop_hit") if stop_reason == "stop_sequence" else None,
    )


async def _anthropic_passthrough_non_streaming(
    llama_backend,
    openai_messages,
    openai_tools,
    temperature,
    top_p,
    top_k,
    max_tokens,
    message_id,
    model_name,
    stop = None,
    min_p = None,
    repetition_penalty = None,
    presence_penalty = None,
    seed = None,
    tool_choice = "auto",
    disable_parallel_tool_use = False,
    auto_heal_tool_calls = None,
    nudge_tool_calls = None,
    request: Optional[Request] = None,
    cancel_event = None,
    response_format = None,
    enable_thinking = None,
    reasoning_effort = None,
    preserve_thinking = None,
    parse_think = True,
    thinking_budget_tokens = None,
    context_overflow = None,
):
    from core.inference.anthropic_contract import stop_cut_completion  # noqa: PLC0415

    _stop_list = _normalize_stop_sequences(stop)
    body = _build_passthrough_payload(
        openai_messages,
        openai_tools,
        temperature,
        top_p,
        top_k,
        max_tokens,
        False,
        stop = None if _stop_list else stop,
        min_p = min_p,
        repetition_penalty = repetition_penalty,
        presence_penalty = presence_penalty,
        seed = seed,
        tool_choice = tool_choice,
        response_format = response_format,
        chat_template_kwargs = _reasoning_template_kwargs(
            llama_backend, enable_thinking, reasoning_effort, preserve_thinking
        ),
        thinking_budget_tokens = thinking_budget_tokens,
        backend_ctx = llama_backend.context_length,
        markup = getattr(llama_backend, "markup_profile", None),
    )
    _timeout = _llama_non_streaming_generation_timeout()

    async with _LlamaUpstream(
        llama_backend, "/v1/chat/completions", cancel_event = cancel_event, request = request
    ) as upstream:
        _truncate_budget = _OVERFLOW_TRUNCATE_MAX_RETRIES if context_overflow else 0
        _uncut_messages, _cut_scope, _truncated_messages = await _prepare_passthrough_cut(
            llama_backend, body, context_overflow
        )
        resp = await upstream.post(body, timeout = _timeout)
        # Opt-in overflow policy, as on /v1/chat/completions: shrink and retry instead of a 400.
        while (
            resp.status_code != 200
            and _truncate_budget > 0
            and _classify_llama_generation_error(Exception(resp.text))
        ):
            dropped = _apply_measured_overflow_truncation(body, resp.text, context_overflow)
            if dropped is None:
                break
            _truncate_budget -= 1
            _truncated_messages += dropped
            _remember_passthrough_cut(
                _uncut_messages, body, context_overflow, _truncated_messages, _cut_scope
            )
            resp = await upstream.post(body, timeout = _timeout)

        if resp.status_code != 200:
            _err_text = resp.text[:500]
            _over = bool(_classify_llama_generation_error(Exception(_err_text)))
            raise HTTPException(
                status_code = 400 if _over else resp.status_code,
                detail = _anthropic_upstream_error(_err_text),
            )

        data = resp.json()
        # Sanitized as in the streaming path, or a nudge retry names a dropped tool.
        from core.inference.chat_template_helpers import neutralize_tool_descriptions

        _healing_tools = neutralize_tool_descriptions(
            openai_tools, None, getattr(llama_backend, "markup_profile", None)
        )
        # Gate on the reconciled choice the body carries, not the caller's; 'none' still forbids promotion.
        _allowed_tools = heal_gate(
            auto_heal_tool_calls,
            body.get("tools"),
            body.get("tool_choice"),
            response_format = body.get("response_format"),
        )

        # Opt-in single-retry nudge; keep the prompt prefix intact so the KV cache is reused.
        if (
            _allowed_tools
            and nudge_enabled(nudge_tool_calls, response_format = body.get("response_format"))
            and nudge_should_retry(data, _allowed_tools, _healing_tools)
        ):
            first_data = data
            retry_body = {
                **body,
                "messages": _nudge_retry_messages(
                    body, data, _allowed_tools, getattr(llama_backend, "markup_profile", None)
                ),
            }
            try:
                retry_resp = await upstream.post(retry_body, timeout = _timeout)
                if retry_resp.status_code == 200:
                    retry_data = retry_resp.json()
                    if response_has_promotable_calls(retry_data, _allowed_tools, openai_tools):
                        data = _sum_passthrough_attempt_stats(first_data, retry_data, retry_data)
                    else:
                        data = _sum_passthrough_attempt_stats(first_data, retry_data, first_data)
            except (httpx.RequestError, ValueError) as exc:
                logger.warning("tool-call nudge retry failed; keeping original: %s", exc)

        # Ganjalf: the stop sequences cut the text here, so the reply can name the one that matched.
        data, _stop_hit = stop_cut_completion(data, _stop_list)
        if _stop_hit is not None:
            data["_ganjalf_stop_hit"] = _stop_hit
        return _anthropic_message_from_openai_completion(
            data,
            message_id,
            model_name,
            openai_tools = openai_tools,
            allowed_tools = _allowed_tools,
            disable_parallel_tool_use = disable_parallel_tool_use,
            response_format = response_format,
            parse_think = parse_think,
        )


# =====================================================================
# Client-side tool pass-through (OpenAI-native /v1/chat/completions)
# =====================================================================


def _normalize_local_assistant_message(message: dict) -> Optional[dict]:
    """Drops bare assistant sentinels; reasoning-only turn gets empty content; caller dict not mutated."""
    if message.get("role") != "assistant":
        return message
    if message.get("content") or message.get("tool_calls"):
        return message
    if message.get("reasoning_content"):
        if message.get("content") == "":
            return message
        return {**message, "content": ""}
    return None


def _drop_empty_assistant_sentinels(messages: list[dict]) -> list[dict]:
    """Drop Stop-button sentinels and normalize reasoning-only turns."""
    out: list[dict] = []
    for message in messages:
        normalized = _normalize_local_assistant_message(message)
        if normalized is not None:
            out.append(normalized)
    return out


def _merge_user_content(a: Any, b: Any) -> Any:
    """Join two user ``content`` values: strings with a blank line, else as concatenated parts."""
    if isinstance(a, str) and isinstance(b, str):
        if not a:
            return b
        if not b:
            return a
        return a + "\n\n" + b

    def _parts(c: Any) -> list:
        if c is None:
            return []
        if isinstance(c, str):
            return [{"type": "text", "text": c}] if c else []
        if isinstance(c, list):
            return list(c)
        return [{"type": "text", "text": str(c)}]

    return _parts(a) + _parts(b)


def _coalesce_consecutive_user_turns(messages: list[dict]) -> list[dict]:
    """Merges adjacent user turns only, never assistant or tool; strict templates reject two in a row."""
    out: list[dict] = []
    for m in messages:
        if m.get("role") == "user" and out and out[-1].get("role") == "user":
            prev = dict(out[-1])
            prev["content"] = _merge_user_content(prev.get("content"), m.get("content"))
            if prev.get("name") != m.get("name"):
                prev.pop("name", None)
            out[-1] = prev
            continue
        out.append(m)
    return out


def _template_supports_tools(backend) -> bool:
    """Use passthrough, not supports_tools: folding would strip tools; unreadable backend returns True."""
    try:
        for attr in ("supports_tool_passthrough", "supports_tools"):
            if hasattr(backend, attr):
                return bool(getattr(backend, attr))
        return True
    except Exception:
        return True


def _named_anthropic_tool_results(messages: list[dict]) -> list[dict]:
    """Names results by position; call ids restart per response; unnamed reads as legacy MCP history."""
    names = _mcp_resolve_tool_names(messages)
    return [
        {**message, "name": names[index]}
        if message.get("role") == "tool" and not message.get("name") and index in names
        else message
        for index, message in enumerate(messages)
    ]


def _sanitize_anthropic_openai_messages(messages: list[dict], backend) -> list[dict]:
    """Shared with the token counter so counts describe the same prompt; fold runs before coalesce."""
    messages = _strip_provider_synthetic_tool_history(_drop_empty_assistant_sentinels(messages))
    if not _template_supports_tools(backend):
        messages = fold_tool_results_into_user(messages)
    return _coalesce_consecutive_user_turns(messages)


_LOCAL_SERVER_BUILTIN_TOOL_NAMES = frozenset(
    {"web_search", "web_fetch", "code_execution", "image_generation"}
)


def _merge_stranded_local_assistant_turns(messages: list[tuple[dict, bool]]) -> list[dict]:
    """Carries a fragment stranded by removed provider tool rounds into the next assistant turn."""
    out: list[dict] = []
    pending: Optional[dict] = None

    for message, message_is_stranded in messages:
        if pending is None:
            if message_is_stranded:
                pending = message
            else:
                out.append(message)
            continue

        if message.get("role") != "assistant":
            out.append(pending)
            pending = None
            out.append(message)
            continue

        merged = dict(message)
        # One shared name or none: the fragments fold into a single turn.
        if pending.get("name") != message.get("name"):
            merged.pop("name", None)
        old_content = pending.get("content")
        new_content = merged.get("content")
        if old_content or new_content:
            merged["content"] = _merge_user_content(old_content, new_content)

        old_reasoning = pending.get("reasoning_content")
        new_reasoning = merged.get("reasoning_content")
        reasoning_parts = [
            value for value in (old_reasoning, new_reasoning) if isinstance(value, str) and value
        ]
        if reasoning_parts:
            merged["reasoning_content"] = "\n\n".join(reasoning_parts)

        if message_is_stranded:
            pending = merged
        else:
            out.append(merged)
            pending = None

    if pending is not None:
        out.append(pending)
    return out


def _strip_provider_synthetic_tool_history(messages: list[dict]) -> list[dict]:
    """Drops provider-synthetic tool calls and their tool replies so no orphan tool_call_id is sent."""
    dropped_ids: set[str] = set()
    sanitized_assistant: list[tuple[dict, bool]] = []
    for m in messages:
        if m.get("role") != "assistant":
            sanitized_assistant.append((m, False))
            continue
        tool_calls = m.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            # Strip Gemini-only `extra_content` so it doesn't leak to llama-server after a provider switch.
            if "extra_content" in m:
                m = {k: v for k, v in m.items() if k != "extra_content"}
            sanitized_assistant.append((m, False))
            continue
        cleaned: list[dict] = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                cleaned.append(tc)
                continue
            fn = tc.get("function")
            name = ""
            if isinstance(fn, dict):
                name = (fn.get("name") or "").lower()
            if name in _LOCAL_SERVER_BUILTIN_TOOL_NAMES:
                raw_args = fn.get("arguments") if isinstance(fn, dict) else None
                args_obj: Any = None
                if isinstance(raw_args, str):
                    try:
                        args_obj = json.loads(raw_args) if raw_args else None
                    except Exception:
                        args_obj = None
                elif isinstance(raw_args, dict):
                    args_obj = raw_args
                is_synthetic = False
                if isinstance(args_obj, dict):
                    if args_obj.get("_server_tool") is True:
                        is_synthetic = True
                    google = args_obj.get("google")
                    if isinstance(google, dict) and isinstance(google.get("native_part"), dict):
                        is_synthetic = True
                if is_synthetic:
                    tc_id = tc.get("id")
                    if isinstance(tc_id, str) and tc_id:
                        dropped_ids.add(tc_id)
                    continue
            # Strip Gemini-only `extra_content` from user tool_calls too; llama-server may pass it to the model.
            if "extra_content" in tc:
                tc = {k: v for k, v in tc.items() if k != "extra_content"}
            cleaned.append(tc)
        # Drop message-level `extra_content` (Gemini thoughtSignature replay metadata) on local dispatch.
        m_clean = {k: v for k, v in m.items() if k != "extra_content"}
        if cleaned:
            m_clean["tool_calls"] = cleaned
        else:
            m_clean.pop("tool_calls", None)
        is_stranded = bool(m.get("tool_calls")) and not cleaned
        if (
            not m_clean.get("content")
            and not m_clean.get("reasoning_content")
            and not m_clean.get("tool_calls")
        ):
            continue  # assistant turn now empty, drop
        sanitized_assistant.append((m_clean, is_stranded))

    out: list[tuple[dict, bool]] = []
    for m, is_stranded in sanitized_assistant:
        if (
            m.get("role") == "tool"
            and isinstance(m.get("tool_call_id"), str)
            and m["tool_call_id"] in dropped_ids
        ):
            continue
        out.append((m, is_stranded))
    merged = _merge_stranded_local_assistant_turns(out)
    return _drop_empty_assistant_sentinels(merged)


def _splice_image_into_last_user(messages: list[dict], image_part: dict) -> None:
    """Splice an image into the last user message in place, appending a user turn when none exists."""
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        existing = msg.get("content")
        if isinstance(existing, str):
            msg["content"] = [{"type": "text", "text": existing}, image_part]
        elif isinstance(existing, list):
            existing.append(image_part)
        else:
            msg["content"] = [image_part]
        break
    else:
        messages.append({"role": "user", "content": [image_part]})


def _openai_messages_for_passthrough(
    payload,
    vision: bool = False,
    normalize_images: bool = True,
    promote_mcp_images: bool = True,
) -> list[dict]:
    """Keeps tool calls and results; normalize_images=False: raw bytes; image_base64 if not in thread."""
    messages = _strip_provider_synthetic_tool_history(
        _drop_empty_assistant_sentinels([m.model_dump(exclude_none = True) for m in payload.messages])
    )
    # Left for the local-template rebuild, whose flatten would otherwise drop promoted parts.
    if promote_mcp_images:
        messages = promote_mcp_history_images(messages, vision = vision)

    if normalize_images:
        _normalize_openai_image_parts_for_llama(messages)

    if not _legacy_image_is_distinct(payload):
        return messages

    if normalize_images:
        try:
            data_url = _llama_image_data_url_from_b64(payload.image_base64)
        except Exception:
            raise HTTPException(
                status_code = 400,
                detail = "Failed to process image.",
            )
    else:
        # As it arrived; the media type is never read back.
        data_url = f"data:application/octet-stream;base64,{payload.image_base64}"
    image_part = {"type": "image_url", "image_url": {"url": data_url}}

    _splice_image_into_last_user(messages, image_part)

    return messages


def _flatten_content_parts_for_local_template(messages: list[dict]) -> list[dict]:
    """Local text templates raise on part lists, so only text parts are kept; GGUF keeps the parts."""
    out = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            text_parts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            msg = {**msg, "content": "\n".join(text_parts) if text_parts else ""}
        out.append(msg)
    return out


def _structured_tool_history_for_local_template(messages: list[dict]) -> list[dict]:
    """Local templates only: tool_calls arguments parsed to mappings; HTTP unchanged; unparseable as-is.
    A call-only turn gets empty content: llama-server accepts it absent, but templates such as
    Qwen3's read message.content and raise."""
    out = []
    for msg in messages:
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            if msg.get("content") is None:
                msg = {**msg, "content": ""}
            new_calls = []
            for tc in tool_calls:
                fn = tc.get("function") if isinstance(tc, dict) else None
                args = fn.get("arguments") if isinstance(fn, dict) else None
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                    except (ValueError, RecursionError):
                        parsed = None
                    if isinstance(parsed, dict):
                        tc = {**tc, "function": {**fn, "arguments": parsed}}
                new_calls.append(tc)
            msg = {**msg, "tool_calls": new_calls}
        out.append(msg)
    return out


def _openai_messages_for_gguf_chat(
    payload,
    is_vision: bool,
    promoted_out: "Optional[list]" = None,
) -> tuple[list[dict], bool]:
    """Build llama-server messages for the standard GGUF chat path.

    llama-server accepts OpenAI multimodal content parts directly. Preserve all
    per-turn ``image_url`` parts so multi-image chat history keeps each image
    attached to its original turn.
    """
    from core.inference.tool_loop_controller import restore_replayed_tool_results

    # Coalesce only on the GGUF chat path (strict Jinja template); the tool path
    # reuses this via _set_or_prepend_system_message. Passthrough forwards verbatim.
    # Ids lose their minted suffix only after the synthetic pass, which drops results by id.
    messages = _coalesce_consecutive_user_turns(
        _live_tool_call_ids(
            _strip_provider_synthetic_tool_history(
                _drop_empty_assistant_sentinels(
                    restore_replayed_tool_results(
                        [m.model_dump(exclude_none = True) for m in payload.messages]
                    )
                )
            )
        )
    )
    # Distinct, not absent: a legacy image the thread lacks is real; skip only the byte-equal echo.
    if _legacy_image_is_distinct(payload):
        # The normalizer detects the MIME type from the bytes.
        image_part = {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{payload.image_base64}",
            },
        }
        _splice_image_into_last_user(messages, image_part)
    has_image = _normalize_anthropic_openai_images(messages, is_vision)
    return (
        promote_mcp_history_images(
            messages,
            vision = is_vision,
            promoted_out = promoted_out,
            limit = None if _mcp_replay_uncapped(payload) else _MCP_MAX_TOTAL_MODEL_IMAGES,
        ),
        has_image,
    )


async def _openai_messages_for_gguf_chat_async(
    payload,
    is_vision: bool,
    promoted_out: "Optional[list]" = None,
) -> tuple[list[dict], bool]:
    # Restoring a tool result may parse its envelope or source map.
    if _request_has_image(payload) or any(
        getattr(message, "role", None) == "tool" for message in payload.messages
    ):
        return await asyncio.to_thread(
            _openai_messages_for_gguf_chat, payload, is_vision, promoted_out
        )
    return _openai_messages_for_gguf_chat(payload, is_vision, promoted_out)


def _extract_response_format(payload):
    """Reads response_format by attribute and returns None unless it is a dict."""
    rf = getattr(payload, "response_format", None)
    return rf if isinstance(rf, dict) else None


def _response_format_for_llama_server(response_format):
    """llama-server reads a json_schema schema only from ``json_schema.schema`` (tools/server/server-common.cpp:1170)."""
    if (
        isinstance(response_format, dict)
        and response_format.get("type") == "json_schema"
        # Absent means missing or null, the reading the MLX path takes, so both agree.
        and response_format.get("json_schema") is None
        and isinstance(response_format.get("schema"), dict)
    ):
        wrapped = {key: value for key, value in response_format.items() if key != "schema"}
        wrapped["json_schema"] = {"schema": response_format["schema"]}
        return wrapped
    return response_format


def _response_format_constrains_decoding(payload) -> bool:
    """Only exact text-format objects are non-constraining; any other object is kept, never dropped."""
    from core.inference.passthrough_healing import response_format_constrains_decoding
    return response_format_constrains_decoding(_extract_response_format(payload))


def _raw_grammar_fields(payload) -> dict:
    """Top-level llama-server ``grammar`` / ``json_schema`` from model_extra that constrain decoding."""
    extra = getattr(payload, "model_extra", None)
    if not isinstance(extra, dict):
        return {}
    fields = {}
    # llama-server's chat endpoint treats an empty grammar as none.
    if extra.get("grammar") not in (None, ""):
        fields["grammar"] = extra["grammar"]
    if extra.get("json_schema") is not None:
        fields["json_schema"] = extra["json_schema"]
    return fields


def _raw_grammar_param(payload) -> Optional[str]:
    fields = _raw_grammar_fields(payload)
    return next(iter(fields), None)


def _reject_unhonorable_raw_grammar(payload) -> None:
    fields = _raw_grammar_fields(payload)
    if not fields:
        return
    if "grammar" in fields and not isinstance(fields["grammar"], str):
        raise HTTPException(
            status_code = 400,
            detail = openai_error_body(
                "grammar must be a GBNF string.", status = 400, code = "invalid_type", param = "grammar"
            ),
        )
    if "json_schema" in fields and not isinstance(fields["json_schema"], dict):
        raise HTTPException(
            status_code = 400,
            detail = openai_error_body(
                "json_schema must be a JSON Schema object.",
                status = 400,
                code = "invalid_type",
                param = "json_schema",
            ),
        )
    param = next(iter(fields))
    if len(fields) > 1:
        _raise_unsupported_openai_parameter(
            "grammar", "Send either grammar or json_schema, not both."
        )
    response_format = _extract_response_format(payload)
    # llama-server keeps the top-level schema under a schema-less json_object (server-common.cpp).
    schema_under_json_object = (
        param == "json_schema"
        and isinstance(response_format, dict)
        and response_format.get("type") == "json_object"
        and "schema" not in response_format
    )
    if _response_format_constrains_decoding(payload) and not schema_under_json_object:
        _raise_unsupported_openai_parameter(
            param,
            f"{param} cannot be combined with a constraining response_format; send only one of them.",
        )
    # llama-server refuses a custom grammar beside callable tools, and a schema would block the call.
    if _tools_outrank_response_format(payload, payload.tools):
        _raise_unsupported_openai_parameter(
            param,
            f"{param} cannot be combined with callable tools; send tool_choice 'none' or no tools.",
        )


def _reject_unhonorable_response_format(payload) -> None:
    from core.inference.grammar_constraint import (
        ResponseFormatError,
        constraint_spec_from_response_format,
    )
    try:
        constraint_spec_from_response_format(_extract_response_format(payload))
    except ResponseFormatError as exc:
        _raise_unsupported_openai_parameter("response_format", str(exc))


def _tools_outrank_response_format(payload, tools) -> bool:
    return bool(tools) and payload.tool_choice != "none"


def _response_format_beside_tools(payload, tools):
    """The request's ``response_format``, or None while ``tools`` can still be called:
    decoding locked to the document would never emit the call."""
    if _tools_outrank_response_format(payload, tools) and _response_format_constrains_decoding(
        payload
    ):
        logger.warning("Ignoring response_format: callable tools cannot run under a schema")
        return None
    return _extract_response_format(payload)


def _build_openai_passthrough_body(
    payload,
    backend_ctx = None,
    llama_backend = None,
) -> dict:
    """Forwards only known OpenAI and llama-server fields, so Unsloth extensions never leak."""
    messages = _openai_messages_for_passthrough(
        payload, vision = bool(getattr(llama_backend, "is_vision", False))
    )
    system_prompt, _, _ = _extract_content_parts(payload.messages)
    if llama_backend is not None and not _has_system_turn(payload.messages):
        system_prompt = _resident_ollama_system_prompt(llama_backend)
    messages = _set_or_prepend_system_message(messages, system_prompt)
    # Markup is broken in _build_passthrough_payload, shared with both /v1/messages (#7066).
    tool_choice = payload.tool_choice if payload.tool_choice is not None else "auto"
    tools = _passthrough_client_tools(payload)
    # Reasoning fields go via chat_template_kwargs, gated on template capabilities like other paths.
    tpl_kwargs = (
        llama_backend._request_reasoning_kwargs(
            payload.enable_thinking,
            payload.reasoning_effort,
            _replay_preserve_thinking(llama_backend, payload, messages),
        )
        if llama_backend is not None
        else None
    )
    tpl_kwargs = _with_extra_chat_template_kwargs(payload, tpl_kwargs)
    response_format = _response_format_for_llama_server(
        _response_format_beside_tools(payload, tools)
    )
    body = _build_passthrough_payload(
        messages,
        tools,
        payload.temperature,
        payload.top_p,
        payload.top_k,
        # Honor max_completion_tokens on the tools/response_format passthrough too.
        _effective_openai_max_tokens(payload),
        payload.stream,
        stop = payload.stop,
        min_p = payload.min_p,
        repetition_penalty = payload.repetition_penalty,
        presence_penalty = payload.presence_penalty,
        frequency_penalty = payload.frequency_penalty,
        logit_bias = payload.logit_bias,
        tool_choice = tool_choice,
        response_format = response_format,
        chat_template_kwargs = tpl_kwargs,
        backend_ctx = backend_ctx,
        seed = payload.seed,
        stream_options = payload.stream_options,
        markup = getattr(llama_backend, "markup_profile", None),
    )
    # Sent as llama-server takes them: a GBNF constrains from the first token, so on a template
    # that pre-opens the think block the constrained text lands in reasoning_content.
    body.update(_raw_grammar_fields(payload))
    if _continue_final_message(payload, thought = True):
        # llama-server rejects both flags set true.
        body["continue_final_message"] = True
        body["add_generation_prompt"] = False
    return body


async def _build_openai_passthrough_body_async(
    payload,
    backend_ctx = None,
    llama_backend = None,
) -> dict:
    if (
        _request_has_image(payload)
        or _preserve_probe_pending(llama_backend)
        or is_ollama_manifest_ref(getattr(llama_backend, "model_identifier", None) or "")
    ):
        return await asyncio.to_thread(
            _build_openai_passthrough_body,
            payload,
            backend_ctx = backend_ctx,
            llama_backend = llama_backend,
        )
    return _build_openai_passthrough_body(
        payload,
        backend_ctx = backend_ctx,
        llama_backend = llama_backend,
    )


async def _openai_passthrough_stream(
    request,
    cancel_event,
    llama_backend,
    payload,
    model_name,
    completion_id,
    monitor_id: Optional[str] = None,
):
    _cancel_keys = (payload.cancel_id, payload.session_id, completion_id)
    _tracker = _TrackedCancel.for_payload(cancel_event, payload, *_cancel_keys)
    _tracker.__enter__()
    try:
        reservation, admission_config, prepared_body = await _reserve_counted_gguf_passthrough(
            request = request,
            llama_backend = llama_backend,
            payload = payload,
        )
    except LlamaAdmissionQueueFull as exc:
        _tracker.__exit__(None, None, None)
        _llama_admission_log(
            "queue-full",
            snapshot = exc.snapshot,
            request = request,
            mode = "chat_passthrough_stream",
            completion_id = completion_id,
            level = "warning",
        )
        api_monitor.fail(monitor_id, str(exc))
        raise _openai_admission_http_exception(exc, status_code = 429)
    except BaseException:
        _tracker.__exit__(None, None, None)
        raise

    lease = reservation.lease_nowait()
    if lease is not None:
        try:
            await _raise_if_openai_admission_cancelled(
                reservation,
                request = request,
                cancel_event = cancel_event,
            )
        except asyncio.CancelledError:
            api_monitor.finish(monitor_id, "cancelled")
            lease.release()
            _tracker.__exit__(None, None, None)
            raise
        except LlamaAdmissionCancelled as exc:
            lease.release()
            _tracker.__exit__(None, None, None)
            api_monitor.finish(monitor_id, "cancelled")
            raise HTTPException(
                status_code = 499,
                detail = _openai_admission_error_body(exc, status_code = 499),
            )
        return await _openai_passthrough_stream_admitted(
            request,
            cancel_event,
            llama_backend,
            payload,
            model_name,
            completion_id,
            monitor_id = monitor_id,
            admission_lease = lease,
            tracker = _tracker,
            prepared_body = prepared_body,
        )

    admission_wait_started_at = time.monotonic()
    _llama_admission_log(
        "queued",
        reservation,
        request = request,
        mode = "chat_passthrough_stream",
        completion_id = completion_id,
        level = "debug",
    )

    async def _queued_stream():
        admitted_started = False
        admitted_body_owns_cleanup = False
        admitted_response = None
        admitted_body_cancelled = False
        try:
            async for wait_item in _openai_admission_wait_stream_chunks(
                reservation,
                admission_config,
                request = request,
                cancel_event = cancel_event,
            ):
                if isinstance(wait_item, str):
                    yield wait_item
                    continue
                _llama_admission_log(
                    "granted-after-wait",
                    reservation,
                    request = request,
                    mode = "chat_passthrough_stream",
                    wait_started_at = admission_wait_started_at,
                    completion_id = completion_id,
                    level = "debug",
                )
                await _raise_if_openai_admission_cancelled(
                    reservation,
                    request = request,
                    cancel_event = cancel_event,
                )
                admitted_response = await _openai_passthrough_stream_admitted(
                    request,
                    cancel_event,
                    llama_backend,
                    payload,
                    model_name,
                    completion_id,
                    monitor_id = monitor_id,
                    admission_lease = wait_item,
                    tracker = _tracker,
                    prepared_body = prepared_body,
                )
                admitted_started = True
                iterator = admitted_response.body_iterator
                admitted_body_owns_cleanup = True
                try:
                    async for chunk in iterator:
                        yield chunk
                except asyncio.CancelledError:
                    admitted_body_cancelled = True
                    raise
                finally:
                    await _close_openai_admitted_stream_iterator(
                        iterator,
                        cancelled = admitted_body_cancelled,
                    )
                    if not admitted_body_owns_cleanup:
                        cleanup = getattr(admitted_response, "_unstarted_cleanup", None)
                        if cleanup is not None:
                            await cleanup()
                return
        except LlamaAdmissionTimeout as exc:
            _llama_admission_log(
                "timeout",
                reservation,
                request = request,
                mode = "chat_passthrough_stream",
                wait_started_at = admission_wait_started_at,
                completion_id = completion_id,
                level = "warning",
            )
            api_monitor.fail(monitor_id, str(exc))
            yield _openai_stream_error_sse(_openai_admission_error_body(exc, status_code = 503))
        except LlamaAdmissionCancelled:
            _llama_admission_log(
                "cancelled-before-upstream",
                reservation,
                request = request,
                mode = "chat_passthrough_stream",
                wait_started_at = admission_wait_started_at,
                completion_id = completion_id,
                level = "debug",
            )
            api_monitor.finish(monitor_id, "cancelled")
            return
        except asyncio.CancelledError:
            api_monitor.finish(monitor_id, "cancelled")
            raise
        except HTTPException as exc:
            status_code = getattr(exc, "status_code", 500) or 500
            detail = exc.detail
            error = (
                detail
                if isinstance(detail, dict) and "error" in detail
                else openai_error_body(str(detail), status = status_code)
            )
            api_monitor.fail(monitor_id, str(detail))
            yield _openai_stream_error_sse(error)
        finally:
            if not admitted_started:
                api_monitor.finish(monitor_id, "cancelled")
                reservation.cancel()
                _tracker.__exit__(None, None, None)

    async def _queued_unstarted_cleanup() -> None:
        api_monitor.finish(monitor_id, "cancelled")
        reservation.cancel()
        _tracker.__exit__(None, None, None)

    return _sse_streaming_response(
        _queued_stream(), unstarted_cleanup = _queued_unstarted_cleanup, monitor_id = monitor_id
    )


async def _openai_passthrough_stream_admitted(
    request,
    cancel_event,
    llama_backend,
    payload,
    model_name,
    completion_id,
    monitor_id: Optional[str] = None,
    *,
    admission_lease: LlamaAdmissionLease,
    tracker,
    prepared_body = None,
):
    """Reasoning and tool-call splitting stay with llama-server, so delta.content is not re-parsed."""
    _tracker = tracker
    upstream = _LlamaUpstream(llama_backend, "/v1/chat/completions")
    # A mid-stream error keeps HTTP 200, so flag the scope or the middleware claims a preview model.
    from core.inference.llama_keepwarm import mark_response_failed

    client = None
    resp = None
    send_task: Optional[asyncio.Task[Optional[httpx.Response]]] = None

    # Keep tracker cleanup paired if pre-header dispatch is cancelled.
    try:
        body = prepared_body
        if body is None:
            body = await _build_openai_passthrough_body_async(
                payload, backend_ctx = llama_backend.context_length, llama_backend = llama_backend
            )
        # The body builder is allowlisted, so the caller's opt-in lives in the extra fields.
        client_wants_progress = bool((payload.model_extra or {}).get("return_progress"))
        body["return_progress"] = True
        client_wants_usage = _wants_stream_usage(payload)
        upstream_stream_options = dict(body.get("stream_options") or {})
        upstream_stream_options["include_usage"] = True
        body["stream_options"] = upstream_stream_options
        # Promotes text-form calls for declared tools; off if auto_heal_tool_calls=false or tool_choice none.
        _allowed_tools = heal_gate(
            payload.auto_heal_tool_calls,
            body.get("tools"),
            body.get("tool_choice"),
            response_format = body.get("response_format"),
        )

        # Keep the pre-header window short so accepted SSE clients receive
        # immediate headers in the common timeout-reduced stall.
        client = _llama_stream_client()
        _truncate_policy = _overflow_truncation_policy(payload)
        _truncate_budget = _OVERFLOW_TRUNCATE_MAX_RETRIES if _truncate_policy else 0
        _uncut_messages, _cut_scope, _truncated_messages = await _prepare_passthrough_cut(
            llama_backend, body, _truncate_policy
        )
        _context_was_truncated = _truncated_messages > 0

        def _dispatch():
            return upstream.dispatch_stream(
                client, body, cancel_event, request, mark_cancel_on_cancel = False
            )

        def _apply_passthrough_truncation(err_text: str) -> bool:
            nonlocal _context_was_truncated, _truncated_messages
            dropped = _apply_measured_overflow_truncation(body, err_text, _truncate_policy)
            if dropped is None:
                return False
            _context_was_truncated = True
            _truncated_messages += dropped
            _remember_passthrough_cut(
                _uncut_messages, body, _truncate_policy, _truncated_messages, _cut_scope
            )
            return True

        while True:
            try:
                send_task = _dispatch()
                done, _ = await asyncio.wait(
                    {send_task},
                    timeout = _OPENAI_PASSTHROUGH_PREHEADER_STATUS_WINDOW_S,
                    return_when = asyncio.FIRST_COMPLETED,
                )
                if send_task not in done:
                    break

                # Dispatch returned quickly enough to preserve pre-header status.
                resp = await send_task
                send_task = None
            except httpx.RequestError as e:
                logger.error("openai passthrough stream: upstream unreachable: %s", e)
                api_monitor.fail(monitor_id, _friendly_error(e))
                # Nested so a cancel inside _aclose_send_task's wait cannot skip the closes.
                try:
                    await _aclose_send_task(send_task)
                finally:
                    try:
                        await _aclose_stream_resources(resp = resp, client = client)
                    finally:
                        _release_admission(admission_lease, _tracker)
                raise HTTPException(
                    status_code = 502,
                    detail = _friendly_error(e),
                )
            if resp is None and send_task is not None and not send_task.done():
                break
            if resp is None:
                if cancel_event is not None:
                    cancel_event.set()
                api_monitor.finish(monitor_id, "cancelled")
                try:
                    await _aclose_send_task(send_task)
                finally:
                    try:
                        await _aclose_stream_resources(client = client)
                    finally:
                        _release_admission(admission_lease, _tracker)
                return _SameTaskStreamingResponse(
                    iter(()),
                    media_type = "text/event-stream",
                    headers = _monitor_response_headers(
                        {
                            "Cache-Control": "no-cache",
                            "Connection": "keep-alive",
                            "X-Accel-Buffering": "no",
                        },
                        monitor_id,
                    ),
                )

            if resp.status_code == 200:
                break
            err_bytes = await resp.aread()
            err_text = err_bytes.decode("utf-8", errors = "replace")
            logger.error(
                "openai passthrough upstream error: status=%s body=%s",
                resp.status_code,
                err_text[:500],
            )
            upstream_status = resp.status_code
            try:
                await resp.aclose()
            except Exception:
                pass
            resp = None
            # Opt-in overflow policy: shrink and retry instead of a fatal 400.
            if (
                _truncate_budget > 0
                and _classify_llama_generation_error(Exception(err_text))
                and _apply_passthrough_truncation(err_text)
            ):
                _truncate_budget -= 1
                continue
            try:
                await client.aclose()
            except Exception:
                pass
            api_monitor.fail(monitor_id, err_text[:500])
            raise _openai_passthrough_error(upstream_status, err_text)

        # Keep tracker cleanup paired even if pre-header dispatch is cancelled after headers are committed.
        async def _stream():
            # Same httpx lifecycle pattern as _anthropic_passthrough_stream (aclose lines_iter on our task).
            lines_iter = None
            items_iter = None
            # Watchers unblock aiter_lines() during prefill, before in-loop cancel/disconnect checks can run.
            cancel_watcher = None
            disconnect_watcher = None

            nonlocal resp, send_task, _truncate_budget, client
            monitor_done = False
            saw_finish_reason = False
            saw_done = False
            saw_stream_error = False
            saw_stream_item = False
            saw_tool_call_delta = False
            terminal_seen = False
            last_chunk_id = completion_id
            last_chunk_model = model_name
            last_chunk_created = int(time.time())
            healer = (
                StreamToolCallHealer(_allowed_tools, body.get("tools")) if _allowed_tools else None
            )
            healed_call_index = 0

            def _synthetic_finish_line() -> str:
                healed = healer is not None and healer.healed
                finish_reason = "tool_calls" if (saw_tool_call_delta or healed) else "stop"
                chunk = ChatCompletionChunk(
                    id = last_chunk_id,
                    created = last_chunk_created,
                    model = last_chunk_model,
                    choices = [
                        ChunkChoice(
                            delta = ChoiceDelta(),
                            finish_reason = finish_reason,
                        )
                    ],
                )
                return f"data: {chunk.model_dump_json(exclude_none = True)}"

            def _healer_sse_lines(events) -> list:
                # Healer events are chunks carrying the upstream id/model/created, so clients see one completion.
                nonlocal healed_call_index
                lines = []
                for kind, value in events:
                    if kind == "text":
                        if not value:
                            continue
                        delta = {"content": value}
                    else:
                        # parallel_tool_calls=false caps healed calls too (the SSE cap only sees upstream deltas).
                        if payload.parallel_tool_calls is False and healed_call_index >= 1:
                            continue
                        delta = {
                            "tool_calls": [
                                {
                                    "index": healed_call_index,
                                    "id": value["id"],
                                    "type": "function",
                                    "function": value["function"],
                                }
                            ]
                        }
                        healed_call_index += 1
                    chunk = {
                        "id": last_chunk_id,
                        "object": "chat.completion.chunk",
                        "created": last_chunk_created,
                        "model": last_chunk_model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    lines.append("data: " + json.dumps(chunk, ensure_ascii = False))
                return lines

            stall_timeout_s = _openai_compat_stream_stall_timeout()

            def _terminal_read_timeout_s() -> Optional[float]:
                if terminal_seen:
                    return (
                        _OPENAI_PASSTHROUGH_TERMINAL_GRACE_S
                        if client_wants_usage
                        else _OPENAI_INTERNAL_USAGE_GRACE_S
                    )
                return stall_timeout_s

            def _heal_transform(chunk_data: dict, raw_line: str) -> list:
                """SSE lines to emit in place of one upstream line (healing on)."""
                choices = chunk_data.get("choices")
                if not (isinstance(choices, list) and choices and isinstance(choices[0], dict)):
                    return [raw_line]
                choice = choices[0]
                delta = choice.get("delta")
                delta = delta if isinstance(delta, dict) else {}
                if delta.get("tool_calls"):
                    # Grammar mode worked: flush any held text that preceded the call, then relay verbatim from here on.
                    lines = _healer_sse_lines(healer.structured_tool_call_seen())
                    if healed_call_index:
                        if payload.parallel_tool_calls is False:
                            # A healed call used the single slot; drop the native call or the client gets two.
                            del delta["tool_calls"]
                            if delta or choice.get("finish_reason") or chunk_data.get("usage"):
                                lines.append("data: " + json.dumps(chunk_data, ensure_ascii = False))
                            return lines
                        # Clients merge tool-call deltas by index, so shift native calls past the healed ones.
                        for tc in delta["tool_calls"]:
                            if isinstance(tc, dict) and isinstance(tc.get("index"), int):
                                tc["index"] += healed_call_index
                        return lines + ["data: " + json.dumps(chunk_data, ensure_ascii = False)]
                    return lines + [raw_line]
                content = delta.get("content")
                finish = choice.get("finish_reason")
                if not isinstance(content, str) or not content:
                    if not finish:
                        return [raw_line]
                    # On the finish chunk, heal the residue one last time and rewrite "stop" to "tool_calls" if healed.
                    lines = _healer_sse_lines(healer.finalize(promote = finish != "length"))
                    if healer.healed and finish == "stop":
                        choice["finish_reason"] = "tool_calls"
                        return lines + ["data: " + json.dumps(chunk_data, ensure_ascii = False)]
                    return lines + [raw_line]
                events = healer.feed(content)
                if finish:
                    events += healer.finalize(promote = finish != "length")
                if not finish and events == [("text", content)]:
                    # Nothing held or promoted: the healer passed the chunk whole, so keep the verbatim upstream bytes.
                    return [raw_line]
                del delta["content"]
                prefix_lines = []
                if delta:
                    prefix_chunk = {k: v for k, v in chunk_data.items() if k != "usage"}
                    prefix_choice = dict(choice)
                    prefix_choice["delta"] = dict(delta)
                    prefix_choice["finish_reason"] = None
                    prefix_chunk["choices"] = [prefix_choice]
                    prefix_lines.append("data: " + json.dumps(prefix_chunk, ensure_ascii = False))
                    delta.clear()
                lines = prefix_lines + _healer_sse_lines(events)
                if delta or finish or chunk_data.get("usage"):
                    if healer.healed and finish == "stop":
                        choice["finish_reason"] = "tool_calls"
                    lines.append("data: " + json.dumps(chunk_data, ensure_ascii = False))
                return lines

            try:
                while True:
                    if send_task is not None:
                        last_keepalive_at = time.monotonic()
                        while not send_task.done():
                            # Wake often so cancel/disconnect latency stays sub-second during prefill.
                            wait_timeout = min(
                                _STREAM_DISCONNECT_POLL_TIMEOUT_S,
                                _OPENAI_PASSTHROUGH_PENDING_RESPONSE_KEEPALIVE_S,
                            )
                            done, _ = await asyncio.wait(
                                {send_task},
                                timeout = wait_timeout,
                                return_when = asyncio.FIRST_COMPLETED,
                            )
                            if send_task in done:
                                break
                            if await _preheader_cancelled(cancel_event, request):
                                api_monitor.finish(monitor_id, "cancelled")
                                return
                            # Keep proxies from treating a long prefill/header wait as a dead stream.
                            now = time.monotonic()
                            if (
                                now - last_keepalive_at
                                >= _OPENAI_PASSTHROUGH_PENDING_RESPONSE_KEEPALIVE_S
                            ):
                                last_keepalive_at = now
                                yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                        if resp is None:
                            try:
                                resp = send_task.result()
                            except httpx.RequestError as e:
                                logger.error(
                                    "openai passthrough stream: upstream unreachable: %s", e
                                )
                                api_monitor.fail(monitor_id, _friendly_error(e))
                                yield _openai_stream_error_sse(_openai_stream_error_chunk(e))
                                return
                            send_task = None

                    if resp is None:
                        api_monitor.finish(monitor_id, "cancelled")
                        return
                    if resp.status_code == 200:
                        break

                    err_bytes = await resp.aread()
                    err_text = err_bytes.decode("utf-8", errors = "replace")
                    logger.error(
                        "openai passthrough upstream error: status=%s body=%s",
                        resp.status_code,
                        err_text[:500],
                    )
                    upstream_status = resp.status_code
                    try:
                        await resp.aclose()
                    except Exception:
                        pass
                    resp = None
                    if (
                        _truncate_budget > 0
                        and _classify_llama_generation_error(Exception(err_text))
                        and _apply_passthrough_truncation(err_text)
                    ):
                        _truncate_budget -= 1
                        send_task = _dispatch()
                        continue

                    upstream_error = _openai_passthrough_error(upstream_status, err_text)
                    error_payload = (
                        upstream_error.detail
                        if isinstance(upstream_error.detail, dict)
                        else openai_error_body(
                            str(upstream_error.detail),
                            status = upstream_status,
                        )
                    )
                    api_monitor.fail(monitor_id, err_text[:500])
                    yield _openai_stream_error_sse(error_payload)
                    return

                if _context_was_truncated:
                    yield _context_truncated_sse_chunk(
                        completion_id,
                        model_name,
                        {
                            "dropped_messages": _truncated_messages,
                            "fits": True,
                        },
                    )
                cancel_watcher = asyncio.create_task(_await_cancel_then_close(cancel_event, resp))
                disconnect_watcher = asyncio.create_task(
                    _await_disconnect_then_close(request, resp, cancel_event)
                )
                lines_iter = aiter_sse_lines(resp)
                _keepalive_s = _openai_passthrough_stream_keepalive_interval()
                items_iter = _aiter_llama_stream_items(
                    lines_iter,
                    cancel_event = cancel_event,
                    request = request,
                    first_token_deadline = upstream.first_token_deadline,
                    response = resp,
                    track_prefill_progress = True,
                    post_first_item_read_timeout_s = _terminal_read_timeout_s,
                    keepalive_interval_s = _keepalive_s,
                )
                progress_keepalive = _ProgressKeepalive(_keepalive_s)
                async for raw_line in items_iter:
                    if raw_line is _LLAMA_STREAM_KEEPALIVE:
                        yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                        continue
                    if not raw_line:
                        continue
                    if not raw_line.startswith("data:"):
                        continue
                    saw_stream_item = True
                    data_text = raw_line[5:].strip()
                    if data_text == "[DONE]":
                        saw_done = True
                        # Heal the residue first so the synthetic finish sees healer.healed.
                        if healer is not None and not saw_stream_error:
                            for held_line in _healer_sse_lines(healer.finalize()):
                                _monitor_openai_sse_line(
                                    monitor_id, held_line, llama_backend.context_length
                                )
                                yield held_line + "\n\n"
                        if (
                            not saw_finish_reason
                            and not saw_stream_error
                            and not cancel_event.is_set()
                        ):
                            finish_line = _synthetic_finish_line()
                            _monitor_openai_sse_line(
                                monitor_id,
                                finish_line,
                                llama_backend.context_length,
                            )
                            yield finish_line + "\n\n"
                            saw_finish_reason = True
                        _monitor_openai_sse_line(
                            monitor_id,
                            raw_line,
                            llama_backend.context_length,
                        )
                        yield raw_line + "\n\n"
                        monitor_done = True
                        break
                    raw_line, chunk_data = _normalize_openai_passthrough_sse_line_and_data(
                        raw_line,
                        cap_parallel_tool_calls = payload.parallel_tool_calls is False,
                    )
                    if chunk_data is _SSE_LINE_UNPARSED:
                        data_text = raw_line[5:].strip()
                        try:
                            chunk_data = json.loads(data_text)
                        except json.JSONDecodeError:
                            chunk_data = None
                    if isinstance(chunk_data, dict):
                        if isinstance(chunk_data.get("id"), str):
                            last_chunk_id = chunk_data["id"]
                        if isinstance(chunk_data.get("model"), str):
                            last_chunk_model = chunk_data["model"]
                        if isinstance(chunk_data.get("created"), int):
                            last_chunk_created = chunk_data["created"]
                        choices = chunk_data.get("choices")
                        if isinstance(choices, list) and choices:
                            choice = choices[0]
                            if isinstance(choice, dict):
                                if choice.get("finish_reason"):
                                    saw_finish_reason = True
                                delta = choice.get("delta")
                                if isinstance(delta, dict) and delta.get("tool_calls"):
                                    saw_tool_call_delta = True
                        # Detect errors even if skip_api_monitor returns early, else a synthetic finish fires after failure.
                        if _monitor_openai_error_message(chunk_data):
                            saw_stream_error = True
                            mark_response_failed(getattr(request, "scope", None))
                    if not client_wants_progress and _is_prefill_progress_only(chunk_data):
                        # chunk_data decodes raw_line (a data: line), so skip the monitor's re-parse.
                        _monitor_openai_sse_data(
                            monitor_id, chunk_data, llama_backend.context_length
                        )
                        if progress_keepalive.due():
                            yield _OPENAI_PREFILL_PROGRESS_SSE
                        continue
                    # With healing on, a content line may become held or promoted chunks; else it relays unchanged.
                    if (
                        healer is not None
                        and not healer.dormant
                        and isinstance(chunk_data, dict)
                        and not saw_stream_error
                    ):
                        out_lines = _heal_transform(chunk_data, raw_line)
                    else:
                        out_lines = [raw_line]
                    # Usage-only chunk before finish: emit synthetic finish first, so order is finish, usage, [DONE].
                    if (
                        isinstance(chunk_data, dict)
                        and chunk_data.get("usage")
                        and not (
                            isinstance(chunk_data.get("choices"), list) and chunk_data["choices"]
                        )
                        and not saw_finish_reason
                        and not saw_stream_error
                        and not cancel_event.is_set()
                    ):
                        if healer is not None:
                            # Residue must precede the finish it may upgrade.
                            held = _healer_sse_lines(healer.finalize())
                            for held_line in held:
                                _monitor_openai_sse_line(
                                    monitor_id, held_line, llama_backend.context_length
                                )
                                yield held_line + "\n\n"
                        finish_line = _synthetic_finish_line()
                        _monitor_openai_sse_line(
                            monitor_id, finish_line, llama_backend.context_length
                        )
                        yield finish_line + "\n\n"
                        saw_finish_reason = True
                    for out_line in out_lines:
                        monitor_event = (
                            # The healer leaves chunk_data untouched whenever it relays raw_line.
                            _monitor_openai_sse_data(
                                monitor_id, chunk_data, llama_backend.context_length
                            )
                            if out_line is raw_line and chunk_data is not None
                            else _monitor_openai_sse_line(
                                monitor_id,
                                out_line,
                                llama_backend.context_length,
                            )
                        )
                        if monitor_event == "error":
                            saw_stream_error = True
                            mark_response_failed(getattr(request, "scope", None))
                        terminal_state = (
                            _openai_passthrough_terminal_state_from_data(chunk_data)
                            if out_line is raw_line
                            else _openai_passthrough_sse_line_terminal_state(out_line)
                        )
                        # Usage is always requested for accounting but shown to the caller only by opt-in.
                        if terminal_state != "usage" or client_wants_usage:
                            yield out_line + "\n\n"
                        if monitor_event == "done":
                            monitor_done = True
                            break
                        if terminal_state == "usage":
                            done_line = _SSE_DONE_LINE
                            _monitor_openai_sse_line(
                                monitor_id,
                                done_line,
                                llama_backend.context_length,
                            )
                            yield done_line + "\n\n"
                            saw_done = True
                            monitor_done = True
                            break
                        if terminal_state == "finish":
                            terminal_seen = True
                    if monitor_done:
                        break
                if not saw_done and not saw_stream_error and not cancel_event.is_set():
                    # Synthesize a finish chunk only if none was sent; always end with [DONE] even if upstream omits it.
                    if healer is not None:
                        for held_line in _healer_sse_lines(healer.finalize()):
                            _monitor_openai_sse_line(
                                monitor_id, held_line, llama_backend.context_length
                            )
                            yield held_line + "\n\n"
                    if not saw_finish_reason:
                        finish_line = _synthetic_finish_line()
                        _monitor_openai_sse_line(
                            monitor_id,
                            finish_line,
                            llama_backend.context_length,
                        )
                        yield finish_line + "\n\n"
                    done_line = _SSE_DONE_LINE
                    _monitor_openai_sse_line(
                        monitor_id,
                        done_line,
                        llama_backend.context_length,
                    )
                    yield done_line + "\n\n"
                    monitor_done = True
                if not monitor_done:
                    api_monitor.finish(
                        monitor_id,
                        "cancelled" if cancel_event.is_set() else "completed",
                    )
            except asyncio.CancelledError:
                api_monitor.finish(monitor_id, "cancelled")
                raise
            except httpx.ReadTimeout as e:
                if terminal_seen and not saw_stream_error and not cancel_event.is_set():
                    done_line = _SSE_DONE_LINE
                    _monitor_openai_sse_line(
                        monitor_id,
                        done_line,
                        llama_backend.context_length,
                    )
                    yield done_line + "\n\n"
                    api_monitor.finish(monitor_id)
                    return
                if cancel_event.is_set():
                    api_monitor.finish(monitor_id, "cancelled")
                    return
                logger.error(
                    "openai passthrough stream %s: %s",
                    "stalled mid-response" if saw_stream_item else "timeout",
                    e,
                )
                api_monitor.fail(monitor_id, _friendly_error(e))
                get_llama_cpp_backend()._maybe_recover_from_mtp_crash(e)
                err = _openai_stream_error_chunk(e)
                yield _openai_stream_error_sse(err)
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.CloseError) as e:
                # Client cancelled or disconnected: emit nothing more, the watcher already closed the response.
                if not cancel_event.is_set():
                    api_monitor.fail(monitor_id, "Stream interrupted")
                    get_llama_cpp_backend()._maybe_recover_from_mtp_crash(e)
                    # Headers flushed and no error SSE: flag failed so a preview-owned model isn't claimed.
                    mark_response_failed(getattr(request, "scope", None))
                    raise
                api_monitor.finish(monitor_id, "cancelled")
            except HTTPException as exc:
                status_code = getattr(exc, "status_code", 500) or 500
                detail = exc.detail
                error_payload = (
                    detail
                    if isinstance(detail, dict) and "error" in detail
                    else openai_error_body(str(detail), status = status_code)
                )
                api_monitor.fail(monitor_id, str(detail))
                yield _openai_stream_error_sse(error_payload)
            except Exception as e:
                if cancel_event.is_set():
                    api_monitor.finish(monitor_id, "cancelled")
                    return
                # 200 headers already flushed; errors must go in the SSE body.
                logger.error("openai passthrough stream error: %s", e)
                api_monitor.fail(monitor_id, _friendly_error(e))
                get_llama_cpp_backend()._maybe_recover_from_mtp_crash(e)
                err = _openai_stream_error_chunk(e)
                yield _openai_stream_error_sse(err)
            finally:
                if cancel_event.is_set():
                    mark_response_failed(getattr(request, "scope", None))
                # Close upstream before releasing the slot: llama-server keeps decoding until resp closes, so an
                # early release admits a request past --parallel. The closes are bounded.
                try:
                    await _aclose_send_task(send_task)
                finally:
                    try:
                        await _aclose_stream_resources(
                            watchers = (cancel_watcher, disconnect_watcher),
                            items = items_iter,
                            iterator = lines_iter,
                            resp = resp,
                            client = client,
                        )
                    finally:
                        _release_admission(admission_lease, _tracker)

        async def _unstarted_cleanup() -> None:
            # Disconnected before the body started, so _stream()'s finally never ran: release here.
            try:
                await _aclose_send_task(send_task)
            finally:
                try:
                    await _aclose_stream_resources(resp = resp, client = client)
                finally:
                    _release_admission(admission_lease, _tracker)

        return _sse_streaming_response(
            _stream(), unstarted_cleanup = _unstarted_cleanup, monitor_id = monitor_id
        )
    except BaseException as exc:
        if isinstance(exc, asyncio.CancelledError):
            if cancel_event is not None:
                cancel_event.set()
            api_monitor.finish(monitor_id, "cancelled")
        else:
            detail = exc.detail if isinstance(exc, HTTPException) else _friendly_error(exc)
            api_monitor.fail(monitor_id, str(detail))
        try:
            await _aclose_send_task(send_task)
        finally:
            try:
                await _aclose_stream_resources(resp = resp, client = client)
            finally:
                _release_admission(admission_lease, _tracker)
        raise


async def _openai_passthrough_non_streaming(
    llama_backend,
    payload,
    model_name,
    monitor_id: Optional[str] = None,
    *,
    request: Optional[Request] = None,
    cancel_event = None,
):
    """Non-streaming pass-through guarded by local llama-server admission."""
    try:
        reservation, admission_config, prepared_body = await _reserve_counted_gguf_passthrough(
            request = request,
            llama_backend = llama_backend,
            payload = payload,
        )
    except LlamaAdmissionQueueFull as exc:
        _llama_admission_log(
            "queue-full",
            snapshot = exc.snapshot,
            request = request,
            mode = "chat_passthrough_nonstream",
            level = "warning",
        )
        api_monitor.fail(monitor_id, str(exc))
        raise _openai_admission_http_exception(exc, status_code = 429)

    lease = None
    admission_wait_started_at = None
    try:
        if reservation.lease_nowait() is None:
            admission_wait_started_at = time.monotonic()
            _llama_admission_log(
                "queued",
                reservation,
                request = request,
                mode = "chat_passthrough_nonstream",
                level = "debug",
            )
        lease = await _wait_for_openai_admission_non_streaming(
            reservation,
            admission_config,
            request = request,
            cancel_event = cancel_event,
        )
        if admission_wait_started_at is not None:
            _llama_admission_log(
                "granted-after-wait",
                reservation,
                request = request,
                mode = "chat_passthrough_nonstream",
                wait_started_at = admission_wait_started_at,
                level = "debug",
            )
        await _raise_if_openai_admission_cancelled(
            reservation,
            request = request,
            cancel_event = cancel_event,
        )
        return await _openai_passthrough_non_streaming_upstream(
            llama_backend,
            payload,
            model_name,
            monitor_id = monitor_id,
            request = request,
            cancel_event = cancel_event,
            prepared_body = prepared_body,
        )
    except LlamaAdmissionTimeout as exc:
        _llama_admission_log(
            "timeout",
            reservation,
            request = request,
            mode = "chat_passthrough_nonstream",
            wait_started_at = admission_wait_started_at,
            level = "warning",
        )
        api_monitor.fail(monitor_id, str(exc))
        raise _openai_admission_http_exception(exc, status_code = 503)
    except LlamaAdmissionCancelled as exc:
        _llama_admission_log(
            "cancelled-before-upstream",
            reservation,
            request = request,
            mode = "chat_passthrough_nonstream",
            wait_started_at = admission_wait_started_at,
            level = "debug",
        )
        api_monitor.finish(monitor_id, "cancelled")
        raise HTTPException(
            status_code = 499,
            detail = _openai_admission_error_body(exc, status_code = 499),
        )
    except _NonStreamingRequestCancelled as exc:
        api_monitor.finish(monitor_id, "cancelled")
        raise _openai_admission_http_exception(exc, status_code = 499)
    except asyncio.CancelledError:
        api_monitor.finish(monitor_id, "cancelled")
        reservation.cancel()
        raise
    finally:
        if lease is not None:
            lease.release()


async def _openai_passthrough_non_streaming_upstream(
    llama_backend,
    payload,
    model_name,
    monitor_id: Optional[str] = None,
    *,
    request: Optional[Request] = None,
    cancel_event = None,
    prepared_body = None,
):
    """Returns llama-server's JSON verbatim, so the native id, finish_reason and usage reach the client."""
    body = prepared_body
    if body is None:
        body = await _build_openai_passthrough_body_async(
            payload, backend_ctx = llama_backend.context_length, llama_backend = llama_backend
        )
    body["stream"] = False
    body.pop("stream_options", None)

    _truncate_policy = _overflow_truncation_policy(payload)
    _truncate_budget = _OVERFLOW_TRUNCATE_MAX_RETRIES if _truncate_policy else 0
    _uncut_messages, _cut_scope, _truncated_messages = await _prepare_passthrough_cut(
        llama_backend, body, _truncate_policy
    )
    _context_was_truncated = _truncated_messages > 0

    def _apply_nonstream_truncation(err_text: str) -> bool:
        nonlocal _context_was_truncated, _truncated_messages
        dropped = _apply_measured_overflow_truncation(body, err_text, _truncate_policy)
        if dropped is None:
            return False
        _context_was_truncated = True
        _truncated_messages += dropped
        _remember_passthrough_cut(
            _uncut_messages, body, _truncate_policy, _truncated_messages, _cut_scope
        )
        return True

    upstream = _LlamaUpstream(
        llama_backend, "/v1/chat/completions", cancel_event = cancel_event, request = request
    )
    async with upstream:
        while True:
            try:
                resp = await upstream.post(body, timeout = _llama_non_streaming_generation_timeout())
            except asyncio.CancelledError:
                api_monitor.finish(monitor_id, "cancelled")
                raise
            except httpx.RequestError as e:
                # Still unreachable after the one respawn post() allows. The MTP recovery
                # stays for the errors that respawn declines.
                logger.error("openai passthrough non-streaming: upstream unreachable: %s", e)
                api_monitor.fail(monitor_id, _friendly_error(e))
                get_llama_cpp_backend()._maybe_recover_from_mtp_crash(e)
                raise HTTPException(
                    status_code = 502,
                    detail = _friendly_error(e),
                )

            if resp.status_code == 200:
                break
            # Opt-in overflow policy: shrink and retry instead of a fatal 400.
            if (
                _truncate_budget > 0
                and _classify_llama_generation_error(Exception(resp.text))
                and _apply_nonstream_truncation(resp.text)
            ):
                _truncate_budget -= 1
                continue
            api_monitor.fail(monitor_id, resp.text[:500])
            raise _openai_passthrough_error(resp.status_code, resp.text)

    # The ```json fence is opt-in for the internal data-recipe path; it breaks json.loads for others.
    _guided_fence = bool((payload.model_extra or {}).get("_unsloth_guided_fence"))
    _do_fence = _guided_fence and _extract_response_format(payload) is not None
    _cap_parallel = payload.parallel_tool_calls is False
    _allowed_tools = heal_gate(
        payload.auto_heal_tool_calls,
        body.get("tools"),
        body.get("tool_choice"),
        response_format = body.get("response_format"),
    )

    try:
        data = resp.json()
    except Exception as exc:
        # Non-JSON / unparseable upstream body: relay verbatim as before.
        logger.warning(
            "openai passthrough non-streaming: response not JSON, relaying raw: %s",
            exc,
        )
        api_monitor.finish(monitor_id)
        return Response(content = resp.content, media_type = "application/json")

    # Opt-in single-retry nudge with the prompt prefix intact (KV cache reuse); the retry replaces
    # the original only when it yields a usable call.
    usage_aggregated = False
    if (
        _allowed_tools
        and nudge_enabled(payload.nudge_tool_calls, response_format = body.get("response_format"))
        and nudge_should_retry(data, _allowed_tools, body.get("tools"))
    ):
        first_data = data
        retry_body = {
            **body,
            "messages": _nudge_retry_messages(
                body, data, _allowed_tools, getattr(llama_backend, "markup_profile", None)
            ),
        }
        try:
            async with upstream:
                retry_resp = await upstream.post(
                    retry_body, timeout = _llama_non_streaming_generation_timeout()
                )
            if retry_resp.status_code == 200:
                retry_data = retry_resp.json()
                if response_has_promotable_calls(retry_data, _allowed_tools, body.get("tools")):
                    resp = retry_resp
                    data = _sum_passthrough_attempt_stats(first_data, retry_data, retry_data)
                else:
                    data = _sum_passthrough_attempt_stats(first_data, retry_data, first_data)
                usage_aggregated = data is not first_data and data is not retry_data
        except asyncio.CancelledError:
            api_monitor.finish(monitor_id, "cancelled")
            raise
        except (httpx.RequestError, ValueError) as exc:
            logger.warning("tool-call nudge retry failed; keeping original: %s", exc)

    changed = usage_aggregated
    if _context_was_truncated and isinstance(data, dict):
        data["context_truncated"] = {
            "dropped_messages": _truncated_messages,
            "fits": True,
        }
        changed = True
    for choice in data.get("choices", []):
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue

        # Promote text-form tool calls (declared tools only). Truncation wins: a reply cut at max_tokens
        # keeps finish_reason='length', and a call still open at the cut stays text.
        if _allowed_tools and heal_openai_message(
            msg,
            _allowed_tools,
            body.get("tools"),
            allow_incomplete = choice.get("finish_reason") != "length",
        ):
            if choice.get("finish_reason") == "stop":
                choice["finish_reason"] = "tool_calls"
            changed = True

        # OpenAI requires content=null on a pure tool-call turn; llama-server emits content=''.
        if msg.get("tool_calls") and msg.get("content") == "":
            msg["content"] = None
            changed = True

        # Honor parallel_tool_calls=false (best-effort) by capping to one call.
        if _cap_parallel:
            _tcs = msg.get("tool_calls")
            if isinstance(_tcs, list) and len(_tcs) > 1:
                msg["tool_calls"] = _tcs[:1]
                changed = True

        # Guided-decoding fence wrap (opt-in via _unsloth_guided_fence).
        if _do_fence:
            content = msg.get("content")
            if not isinstance(content, str):
                continue
            stripped = content.strip()
            if not stripped or stripped.startswith("```"):
                continue
            msg["content"] = f"```json\n{stripped}\n```"
            changed = True

    _monitor_openai_chunk(monitor_id, data, llama_backend.context_length)
    api_monitor.finish(monitor_id)
    if not changed:
        # Nothing mutated: relay the upstream bytes verbatim, skipping a redundant parse and re-serialize.
        return Response(content = resp.content, media_type = "application/json")
    return JSONResponse(content = data)
