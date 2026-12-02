# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Which tools a request gets and how they are confirmed: tool enablement, client-tool passthrough and folded Studio tool history, MCP images, permission modes and the confirm gate, and the Anthropic request contract and reasoning arguments.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.


def _memory_tool_requested(payload) -> bool:
    """Saved memory may add a tool only when the caller has no client-owned contract."""
    if (
        getattr(payload, "tools", None)
        or getattr(payload, "tool_choice", None) == "none"
        or (getattr(payload, "n", None) or 1) > 1
        or _response_format_constrains_decoding(payload)
        or _raw_grammar_fields(payload)
        or (
            _has_openai_tool_history(getattr(payload, "messages", None) or [])
            and not _only_studio_tool_history(payload)
        )
    ):
        return False
    from core.chat_memory import thread_context

    return thread_context(getattr(payload, "thread_id", None)) is not None


def _base_enable_tools(payload) -> Optional[bool]:
    """Tool selection before optional memory tools; the CLI policy outranks request flags."""
    from state.tool_policy import get_tool_policy, get_tool_policy_default

    policy = get_tool_policy()
    if policy is not None:
        return policy
    if payload.enable_tools is None:
        return get_tool_policy_default()
    return payload.enable_tools


_MEMORY_LOOP_TOOL_NAMES = ("update_memory", "search_conversation")


def _effective_enable_tools(payload) -> Optional[bool]:
    from state.tool_policy import get_tool_policy
    if get_tool_policy() is not False and _memory_tool_requested(payload):
        return True
    return _base_enable_tools(payload)


async def _materialize_sandbox_attachments(payload) -> None:
    enabled = payload.enabled_tools
    if (
        not payload.sandbox_attachments
        or not _effective_enable_tools(payload)
        or (enabled is not None and "python" not in enabled)
    ):
        return
    from starlette.concurrency import run_in_threadpool

    from core.inference.tools import materialize_sandbox_attachments

    await run_in_threadpool(
        materialize_sandbox_attachments,
        payload.session_id,
        [(item.sha256, item.name) for item in payload.sandbox_attachments],
    )


def _tools_on_by_launcher_default_only(payload) -> bool:
    """True when tools are on ONLY because of the launcher's tools-on default:
    no CLI override is installed and the request itself asked for nothing."""
    from state.tool_policy import get_tool_policy
    return (
        get_tool_policy() is None
        and payload.enable_tools is None
        and not getattr(payload, "mcp_enabled", False)
        and not _memory_tool_requested(payload)
    )


def _request_states_no_tool_flag(payload) -> bool:
    """The CLI override slot is ignored: callers cannot see which slot the operator filled."""
    return payload.enable_tools is None and not getattr(payload, "mcp_enabled", False)


def _request_states_tool_intent(payload) -> bool:
    """Stated intent (tool_choice none, tools, history or response_format) bars the launcher default."""
    if getattr(payload, "tool_choice", None) == "none":
        return True
    if payload.tools:
        return True
    if _extract_response_format(payload) is not None:
        return True
    return any(m.role == "tool" or m.tool_calls for m in payload.messages)


def _explicit_studio_tool_loop_requested(payload) -> bool:
    """Process policy alone never claims client tools; --disable-tools vetoes even enable_tools true."""
    from state.tool_policy import get_tool_policy

    policy = get_tool_policy()
    return policy is not False and (
        payload.enable_tools is True or bool(payload.mcp_enabled) or _memory_tool_requested(payload)
    )


def _selects_only_provider_hosted_tools(
    payload,
    provider_type: str | None,
    enabled_skills: list[dict] | None = None,
) -> bool:
    """Provider-hosted names alone stay with the provider; Unsloth-only names or MCP keep the local loop."""
    if getattr(payload, "mcp_enabled", False):
        return False
    # Armed research needs Studio's local deep_research tool, so it is never purely hosted.
    if getattr(payload, "deep_research_armed", False):
        return False
    enabled = getattr(payload, "enabled_tools", None)
    # None means every local tool; an empty list selects none. Neither is a hosted-tool request.
    if not enabled or not isinstance(enabled, list):
        return False

    # Skill tools named with no skill enabled select nothing.
    if {"read_skill", "create_skill"} & set(enabled):
        if enabled_skills is None:
            enabled_skills = _enabled_agent_skills()
        if not enabled_skills:
            enabled = [name for name in enabled if name not in {"read_skill", "create_skill"}]
            if not enabled:
                return True
    if not provider_hosted_tools(provider_type):
        return False
    # Match the whole hosted vocabulary; unknown hosted names have no local implementation.
    if not all(isinstance(name, str) and name in HOSTED_TOOL_NAMES for name in enabled):
        return False
    # Only a SELECTED local stand-in lets run_tools_locally matter; else honouring it skips confirmation.
    if getattr(payload, "run_tools_locally", None) is True:
        # Intersected with the selection; code_execution maps to python/terminal but alone selects neither.
        selected = {name for name in enabled if isinstance(name, str)}
        return not any(
            LOCAL_STANDINS_FOR_HOSTED_TOOLS.get(name, frozenset()) & selected for name in selected
        )
    return True


_LEGACY_STUDIO_MEMORY_TOOLS = frozenset({"search_conversation"})


def _tool_call_names(message) -> list[Optional[str]]:
    """Every function name in a message's ``tool_calls``, or []. None for a nameless call."""
    calls = (
        message.get("tool_calls")
        if isinstance(message, dict)
        else getattr(message, "tool_calls", None)
    )
    names: list[Optional[str]] = []
    for call in calls or []:
        function = (
            call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
        ) or {}
        names.append(
            function.get("name") if isinstance(function, dict) else getattr(function, "name", None)
        )
    return names


def _only_studio_tool_history(payload) -> bool:
    """Own tool history is no client contract; studio_tool_history marks it, else context fit is skipped."""
    if getattr(payload, "tools", None):
        return False
    messages = getattr(payload, "messages", None) or []
    if getattr(payload, "studio_tool_history", False):
        return _has_openai_tool_history(messages)
    saw_call = False
    for message in messages:
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
        for name in _tool_call_names(message):
            saw_call = True
            if name not in _LEGACY_STUDIO_MEMORY_TOOLS:
                return False
        if role == "tool":
            result_name = (
                message.get("name") if isinstance(message, dict) else getattr(message, "name", None)
            )
            if result_name not in _LEGACY_STUDIO_MEMORY_TOOLS:
                return False
    return saw_call


def _takes_tool_passthrough(payload, llama_backend) -> bool:
    """Decided before the process tool policy: --enable-tools alone would price a catalog never sent."""
    supports_tools = getattr(llama_backend, "supports_tools", False)
    if supports_tools and _explicit_studio_tool_loop_requested(payload):
        return False
    # Read defensively: a count request carries no tool_choice, and absent withdraws nothing.
    has_client_contract = (
        bool(payload.tools) and getattr(payload, "tool_choice", None) != "none"
    ) or (_has_openai_tool_history(payload.messages) and not _only_studio_tool_history(payload))
    supports_passthrough = getattr(llama_backend, "supports_tool_passthrough", supports_tools)
    if supports_passthrough and has_client_contract:
        return True
    # Only constraining formats need the grammar engine; {'type': 'text'} is the default.
    return _response_format_constrains_decoding(payload) or bool(_raw_grammar_fields(payload))


def _folds_studio_tool_history(payload, llama_backend) -> bool:
    """Replayed Unsloth tool turns are folded to user text; refusing them would 400 every later turn."""
    supports_tools = getattr(llama_backend, "supports_tools", False)
    if supports_tools and _explicit_studio_tool_loop_requested(payload):
        return False
    if getattr(llama_backend, "supports_tool_passthrough", supports_tools):
        return False
    return _has_openai_tool_history(payload.messages) and _only_studio_tool_history(payload)


def _folded_studio_tool_messages(messages) -> list:
    # Same chain and order as _sanitize_anthropic_openai_messages: strip, fold, coalesce
    # (Gemma 400s on role parity otherwise).
    return [
        ChatMessage.model_validate(_revalidatable(message))
        for message in _coalesce_consecutive_user_turns(
            fold_tool_results_into_user(
                _strip_provider_synthetic_tool_history(
                    [m.model_dump(exclude_none = True) for m in messages]
                )
            )
        )
    ]


def _revalidatable(message: dict) -> dict:
    """Maps the content=[] left after an input_audio lift to an empty string, which ChatMessage accepts."""
    if message.get("content") == [] and message.get("role") != "assistant":
        return {**message, "content": ""}
    return message


def _passthrough_client_tools(payload):
    """tool_choice none withdraws the catalog unless tool history needs it, so the count matches the
    wire."""
    if getattr(payload, "tool_choice", None) == "none" and not _has_openai_tool_history(
        payload.messages
    ):
        return None
    return payload.tools or None


def _admit_tool_access(payload) -> None:
    """Refuse full access before a stream opens and 400 is no longer possible."""
    from state.tool_policy import require_tool_access
    require_tool_access(
        getattr(payload, "permission_mode", None),
        bypass_permissions = bool(getattr(payload, "bypass_permissions", False)),
        disable_sandbox = bool(getattr(payload, "disable_sandbox", False)),
        sandbox_level = getattr(payload, "sandbox_level", None),
    )


async def _request_mcp_image(payload, ui_events: bool):
    """The decoded ``mcp_image``, or None. Sending it needs the user's approval, hence the UI stream."""
    if not getattr(payload, "mcp_image", None):
        return None
    if not payload.mcp_enabled:
        raise HTTPException(status_code = 400, detail = "mcp_image requires mcp_enabled=true.")
    if not (payload.stream and ui_events):
        raise HTTPException(
            status_code = 400,
            detail = "mcp_image requires stream=true and the X-Unsloth-Events: 1 header.",
        )
    from core.inference.mcp_image import McpImageError, parse_mcp_image

    try:
        return await asyncio.to_thread(parse_mcp_image, payload.mcp_image)
    except McpImageError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None


_MCP_IMAGE_UNUSED = (
    "This model and tool selection cannot run MCP tools, so the attached image cannot be sent."
)


def _refuse_unused_mcp_image(mcp_image, tool_names = None) -> None:
    """Only a tool loop whose catalog has a mapped MCP tool can use the image; anything else would drop it silently."""
    if mcp_image is None:
        return
    from core.inference.tools import mcp_catalog_takes_image

    if tool_names is None or not mcp_catalog_takes_image(tool_names):
        raise HTTPException(status_code = 400, detail = _MCP_IMAGE_UNUSED)


def _permission_mode_confirm(payload) -> bool:
    """An unset mode is lenient here so non-streaming clients run ungated instead of getting a 400."""
    _confirm = getattr(payload, "confirm_tool_calls", None)
    if _confirm is not None:
        return bool(_confirm)
    mode = getattr(payload, "permission_mode", None)
    if mode in ("ask", "auto"):
        return True
    if mode in ("off", "full"):
        return False
    return bool(getattr(payload, "stream", False))


def _off_mode_sandbox_gate(payload, ui_events: bool) -> bool:
    """Off mode arms the confirm gate only on a stream that can show a prompt; elsewhere it is unchanged."""
    return (
        getattr(payload, "permission_mode", None) == "off"
        and not getattr(payload, "_off_confirm_opt_out", False)
        and not getattr(payload, "bypass_permissions", False)
        and bool(getattr(payload, "stream", False))
        and bool(ui_events)
    )


def _catalog_names(tools) -> list[str]:
    """Tool names out of a resolved catalogue, for the confirm-gate classifier."""
    names = []
    for tool in tools or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        if isinstance(name, str) and name:
            names.append(name)
    return names


def _confirm_gate_needs_stream(payload, selected_names = None) -> bool:
    """Gate prompts only while streaming; auto with derived confirm and always-safe tools never prompts."""
    if not _permission_mode_confirm(payload):
        return False
    if getattr(payload, "permission_mode", None) != "auto":
        return True
    if payload.confirm_tool_calls is True:
        return True
    if selected_names is not None:
        enabled = list(selected_names)
    elif getattr(payload, "mcp_enabled", False):
        return True
    elif _memory_tool_requested(payload) and not _base_enable_tools(payload):
        if getattr(payload, "deep_research_armed", False):
            return True
        enabled = _MEMORY_LOOP_TOOL_NAMES
    else:
        enabled = getattr(payload, "enabled_tools", None)
    if enabled is None:
        return True  # omitted enabled_tools resolves to ALL tools (incl. terminal/python)
    if not enabled:
        # An explicit empty enabled_tools runs no built-in tool, so nothing to prompt and no stream needed.
        return False
    from core.inference.tools import is_always_safe_tool

    # web_search prompts once the model supplies a ``url`` (it fetches that page), and the
    # gate can only prompt while streaming. Without this a non-streaming auto request is
    # admitted, then blocks in wait_tool_decision on an approval the client never reads.
    # mcp_tool_search loads MCP tools, which can prompt, into the same turn.
    return not all(
        is_always_safe_tool(t) and t not in ("web_search", "mcp_tool_search") for t in enabled
    )


class _AutoPermissionMode:
    """``payload`` with its unset permission_mode read as "auto", the loop's own default.

    Applied only when the mode really is unset: an explicit ask must never be softened
    into auto's leniency.
    """

    permission_mode = "auto"

    def __init__(self, payload) -> None:
        self._payload = payload

    def __getattr__(self, name):
        return getattr(self._payload, name)


def _tool_calls_are_disabled(payload) -> bool:
    """Catalogue can be non-empty yet unreachable: tool_choice none, a spent budget, or --disable-tools."""
    from state.tool_policy import get_tool_policy

    if get_tool_policy() is False:
        return True
    if getattr(payload, "tool_choice", None) == "none":
        return True
    return getattr(payload, "max_tool_calls_per_message", None) == 0


def _confirm_gate_has_no_channel(
    payload,
    ui_events: bool,
    selected_names = None,
) -> bool:
    """Non-streaming, or streams without control frames (approval_id carrier), cannot be asked."""
    if not getattr(payload, "stream", False):
        # Bypass suppresses the gate, so no stream is needed; else full-access non-streaming runs 400.
        if getattr(payload, "bypass_permissions", False):
            return False
        return _confirm_gate_needs_stream(payload, selected_names)
    if ui_events:
        return False
    if _request_states_no_tool_flag(payload) and not _memory_tool_requested(payload):
        # Never asked for tools: withdraw launcher defaults, not 400; external providers use the complement.
        return False
    return _confirm_gate_would_prompt(payload, selected_names)


def _confirm_gate_would_prompt(payload, selected_names = None) -> bool:
    """Whether the gate would really stop and ask; the refusal and tool withdrawal both depend on it."""
    if getattr(payload, "bypass_permissions", False):
        return False
    if _tool_calls_are_disabled(payload):
        return False
    if getattr(payload, "permission_mode", None) is None:
        payload = _AutoPermissionMode(payload)
    return _confirm_gate_needs_stream(payload, selected_names)


def _launcher_tool_catalog_applies(payload, ui_events: bool) -> bool:
    """Launcher default skips streams the gate would stop, else the caller parks in wait_tool_decision."""
    if not _request_states_no_tool_flag(payload):
        return True
    if _request_states_tool_intent(payload):
        return False
    if not (getattr(payload, "stream", False) and not ui_events):
        return True
    return not _confirm_gate_would_prompt(payload)


def _launcher_tool_default_applies(payload, ui_events: bool) -> bool:
    """Memory keeps its loop without opting into the launcher's broader tool catalog."""
    return _memory_tool_requested(payload) or _launcher_tool_catalog_applies(payload, ui_events)


def _reject_confirm_gate_without_channel(
    payload,
    ui_events: bool,
    monitor_id = None,
    selected_names = None,
) -> None:
    """Refuses when the confirm gate has nowhere to ask; close monitor_id first or it stays generating."""
    if not _confirm_gate_has_no_channel(payload, ui_events, selected_names):
        return
    if monitor_id is not None:
        api_monitor.fail(monitor_id, "confirm_tool_calls requires an event channel")
    raise HTTPException(
        status_code = 400,
        detail = openai_error_body(
            "confirm_tool_calls requires stream=true and the X-Unsloth-Events: 1 "
            'header for local tool execution; set permission_mode to "off" to '
            "run tools without confirmation.",
            status = 400,
            code = "invalid_request_error",
            param = "confirm_tool_calls",
        ),
    )


def _mark_claude_code_thinking(payload, request) -> None:
    """Claude Code omits `thinking` when thinking is off on a model id it does not know."""
    headers = getattr(request, "headers", None)
    if headers is None:
        return
    betas = (beta.strip() for beta in headers.get("anthropic-beta", "").split(","))
    if headers.get("user-agent", "").startswith("claude-cli/") or any(
        beta.startswith("claude-code-") for beta in betas
    ):
        payload._omitted_thinking_is_off = True


def _apply_anthropic_contract(payload) -> None:
    """Ganjalf: what /v1/messages asks of a local engine beyond the messages (anthropic_contract)."""
    from core.inference import anthropic_contract  # noqa: PLC0415

    state = anthropic_contract.begin_request()
    messages = [m.model_dump(exclude_none = True) for m in payload.messages]
    tools = [
        t if isinstance(t, dict) else t.model_dump(exclude_none = True) for t in payload.tools or []
    ]
    problem = anthropic_contract.cache_breakpoint_problem(payload.system, tools, messages)
    if problem:
        raise HTTPException(
            status_code = 400,
            detail = anthropic_error_body(problem, status = 400, err_type = "invalid_request_error"),
        )
    state["cache_share"] = anthropic_contract.cache_breakpoint_share(
        payload.system, tools, messages
    )
    extra = getattr(payload, "model_extra", None) or {}
    edits = extra.get("context_management")
    if edits:
        edited, applied, compact_trigger = anthropic_contract.apply_context_management(
            messages, edits
        )
        if applied:
            payload.messages = [type(payload.messages[0]).model_validate(m) for m in edited]
            state["applied_edits"] = applied
        if compact_trigger and getattr(payload, "context_overflow", None) is None:
            # Studio's own summarising compaction stands in for compact_20260112.
            payload.context_overflow = "truncate_oldest"
            if getattr(payload, "compaction_threshold", None) is None:
                payload.compaction_threshold = compact_trigger


def _anthropic_reasoning_args(payload) -> dict:
    """Forwards /v1/messages thinking and x-unsloth reasoning fields; else the load-time default sticks."""
    # x-unsloth controls outrank `thinking`; consult reasoning_effort before the native block.
    enable_thinking, reasoning_effort = _resolve_reasoning_controls(
        payload.enable_thinking, payload.reasoning_effort
    )
    if enable_thinking is None:
        # Fall back to the native `thinking` block; ChatCompletionRequest has no resolver.
        resolver = getattr(payload, "resolved_enable_thinking", None)
        if resolver is not None:
            enable_thinking = resolver()
    args = {
        "enable_thinking": enable_thinking,
        "reasoning_effort": reasoning_effort,
        "preserve_thinking": payload.preserve_thinking,
    }
    budget = getattr(getattr(payload, "thinking", None), "budget_tokens", None)
    if enable_thinking and isinstance(budget, int) and budget > 0:
        args["thinking_budget_tokens"] = budget
    return args


def _anthropic_preserve_thinking(llama_backend, payload) -> bool:
    """None means unset: keep the launch preserve mode; coercing to False would strip replayed reasoning."""
    if payload.preserve_thinking is not None:
        return bool(payload.preserve_thinking)
    return bool(getattr(llama_backend, "preserve_thinking_default", False))


def _resolved_kwargs_think(llama_backend, resolved) -> bool:
    """Every reasoning_effort level but none thinks; with no kwargs the launch default applies."""
    if "enable_thinking" in resolved:
        return bool(resolved["enable_thinking"])
    if "reasoning_effort" in resolved:
        effort = resolved["reasoning_effort"]
        if isinstance(effort, str):
            return effort.strip().lower() != "none"
        if isinstance(effort, (int, float)) and not isinstance(effort, bool):
            return float(effort) != 0.0
        return True
    return bool(getattr(llama_backend, "reasoning_default", True))


def _think_parsing_expected(llama_backend, payload) -> bool:
    """Literal think tags in prose stay text unless the model can reason, so the splitter runs only then."""
    if getattr(llama_backend, "reasoning_always_on", False):
        return True
    if not getattr(llama_backend, "supports_reasoning", True):
        return False
    # Use the effective template kwargs: effort-dial templates map enable_thinking=False to low.
    args = _anthropic_reasoning_args(payload)
    resolved = (
        _reasoning_template_kwargs(
            llama_backend,
            args["enable_thinking"],
            args["reasoning_effort"],
            args["preserve_thinking"],
        )
        or {}
    )
    return _resolved_kwargs_think(llama_backend, resolved)


def _anthropic_history_has_thinking(payload) -> bool:
    for message in payload.messages or ():
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
        content = (
            message.get("content")
            if isinstance(message, dict)
            else getattr(message, "content", None)
        )
        if role != "assistant" or isinstance(content, str):
            continue
        for block in content or ():
            kind = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
            if kind in ("thinking", "redacted_thinking"):
                return True
    return False


async def _resolved_anthropic_reasoning_args_async(llama_backend, payload, messages) -> dict:
    """Off the loop only while resolving may still probe the template over HTTP."""
    if _preserve_probe_pending(llama_backend):
        return await asyncio.to_thread(
            _resolved_anthropic_reasoning_args, llama_backend, payload, messages
        )
    return _resolved_anthropic_reasoning_args(llama_backend, payload, messages)


def _resolved_anthropic_reasoning_args(llama_backend, payload, messages) -> dict:
    """``_anthropic_reasoning_args`` with preserve_thinking resolved as generation resolves it."""
    args = _anthropic_reasoning_args(payload)
    resolver = getattr(llama_backend, "_replay_preserve_thinking", None)
    # Conversion drops thinking it does not preserve, so ask the payload whether any was replayed.
    if resolver is not None and not _anthropic_history_has_thinking(payload):
        args["preserve_thinking"] = resolver(
            args["preserve_thinking"], messages, args["enable_thinking"], args["reasoning_effort"]
        )
    return args


def _anthropic_count_template_kwargs(llama_backend, args):
    """Reasoning chat_template_kwargs for prompt-token counting, from resolved args."""
    return _reasoning_template_kwargs(
        llama_backend, args["enable_thinking"], args["reasoning_effort"], args["preserve_thinking"]
    )


def _reasoning_template_kwargs(llama_backend, enable_thinking, reasoning_effort, preserve_thinking):
    """Uses the template's own reasoning dial (enable_thinking or reasoning_effort), else the plain flag."""
    resolver = getattr(llama_backend, "_request_reasoning_kwargs", None)
    if resolver is not None:
        return resolver(enable_thinking, reasoning_effort, preserve_thinking)
    if enable_thinking is None:
        return None
    return {"enable_thinking": bool(enable_thinking)}
