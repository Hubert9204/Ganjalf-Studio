# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# OpenAI Responses API (/responses) and the token-count endpoint (/chat/count_tokens).
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.

# =====================================================================

# OpenAI Responses API  (/responses → /v1/responses)
# =====================================================================


_RESPONSES_CUSTOM_APPLY_PATCH = "apply_patch"


def _is_responses_apply_patch_tool(tool: Any) -> bool:
    if not isinstance(tool, dict):
        return False
    format_spec = tool.get("format")
    return (
        tool.get("type") == "custom"
        and tool.get("name") == _RESPONSES_CUSTOM_APPLY_PATCH
        and isinstance(format_spec, dict)
        and format_spec.get("type") == "grammar"
        and format_spec.get("syntax") == "lark"
        and isinstance(format_spec.get("definition"), str)
    )


def _responses_custom_tool_names(tools: Optional[list[dict]]) -> set[str]:
    return {tool["name"] for tool in tools or [] if _is_responses_apply_patch_tool(tool)}


def _responses_namespaced_name(namespace: str, name: str) -> str:
    return f"{namespace}__{name}"


def _responses_namespace_functions(tool: dict) -> list[tuple[str, dict]]:
    namespace = tool.get("name")
    if not isinstance(namespace, str) or not namespace:
        return []
    return [
        (_responses_namespaced_name(namespace, inner["name"]), inner)
        for inner in tool.get("tools") or []
        if isinstance(inner, dict)
        and inner.get("type") == "function"
        and isinstance(inner.get("name"), str)
    ]


def _responses_namespaced_tool_names(tools: Optional[list[dict]]) -> dict[str, tuple[str, str]]:
    return {
        flat_name: (tool["name"], inner["name"])
        for tool in tools or []
        if isinstance(tool, dict) and tool.get("type") == "namespace"
        for flat_name, inner in _responses_namespace_functions(tool)
    }


def _responses_function_call_name(
    name: str, namespaced_tool_names: dict[str, tuple[str, str]]
) -> dict:
    if name in namespaced_tool_names:
        namespace, bare_name = namespaced_tool_names[name]
        return {"name": bare_name, "namespace": namespace}
    return {"name": name}


def _responses_apply_patch_description(tool: dict) -> str:
    description = (
        "Edit files by passing one complete patch in the input field. "
        "Every added content line must start with +. Example:\n"
        "*** Begin Patch\n"
        "*** Add File: path/to/file.txt\n"
        "+first line\n"
        "*** End Patch"
    )
    format_spec = tool.get("format")
    if isinstance(format_spec, dict) and isinstance(format_spec.get("definition"), str):
        description += "\n\nThe input must match this Lark grammar:\n" + format_spec["definition"]
    return description


def _translate_responses_tools_to_chat(tools: Optional[list[dict]]) -> Optional[list[dict]]:
    """Codex apply_patch becomes a string-input function; other custom and built-in tools are dropped since llama-server cannot run them server-side"""
    if not tools:
        return None
    out: list[dict] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if _is_responses_apply_patch_tool(tool):
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": _RESPONSES_CUSTOM_APPLY_PATCH,
                        "description": _responses_apply_patch_description(tool),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "input": {
                                    "type": "string",
                                    "description": "A complete patch matching the tool grammar.",
                                }
                            },
                            "required": ["input"],
                            "additionalProperties": False,
                        },
                        "strict": False,
                    },
                }
            )
            continue
        if tool.get("type") == "namespace":
            out.extend(
                _responses_function_tool_to_chat({**inner, "name": flat_name})
                for flat_name, inner in _responses_namespace_functions(tool)
            )
            continue
        if tool.get("type") != "function":
            continue
        out.append(_responses_function_tool_to_chat(tool))
    return out or None


def _responses_function_tool_to_chat(tool: dict) -> dict:
    fn: dict = {}
    if "name" in tool:
        fn["name"] = tool["name"]
    if tool.get("description") is not None:
        fn["description"] = tool["description"]
    if tool.get("parameters") is not None:
        fn["parameters"] = tool["parameters"]
    if tool.get("strict") is not None:
        fn["strict"] = tool["strict"]
    return {"type": "function", "function": fn}


def _translate_responses_tool_choice_to_chat(
    tool_choice: Any, custom_tool_names: Optional[set[str]] = None
) -> Any:
    """Strings pass through; the flat forcing object becomes the nested Chat function shape."""
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        return tool_choice
    if (
        isinstance(tool_choice, dict)
        and tool_choice.get("type") in ("function", "custom")
        and "name" in tool_choice
        and "function" not in tool_choice
    ):
        if tool_choice.get("type") == "custom":
            custom_tool_names = custom_tool_names or set()
            if tool_choice["name"] not in custom_tool_names:
                return tool_choice
        return {"type": "function", "function": {"name": tool_choice["name"]}}
    return tool_choice


def _responses_message_text(content: Union[str, list]) -> str:
    """Flattens content to text, silently dropping non-text parts; not for user turns."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in content or []:
        if isinstance(part, (ResponsesInputTextPart, ResponsesOutputTextPart)):
            parts.append(part.text)
    return "\n".join(parts)


def _responses_tool_output_content(output: Union[str, list]) -> Union[str, list]:
    """Return Chat Completions-safe content for a Responses tool result."""
    if isinstance(output, str):
        return output if output.strip() else "(no output)"

    if not output:
        return "(no output)"

    text_parts: list[str] = []
    chat_parts: list = []
    has_multimodal = False
    for part in output:
        if not isinstance(part, dict):
            return json.dumps(output)
        part_type = part.get("type")
        if part_type in ("input_text", "output_text", "text"):
            text = part.get("text")
            if text is None:
                _raise_unsupported_openai_parameter(
                    "input",
                    "Responses function_call_output.output text parts require a text field.",
                )
            text = str(text)
            text_parts.append(text)
            chat_parts.append(TextContentPart(type = "text", text = text))
            continue
        if part_type == "input_image":
            image_url = part.get("image_url")
            if not isinstance(image_url, str) or not image_url:
                if part.get("file_id"):
                    _raise_unsupported_openai_parameter(
                        "input",
                        "Responses function_call_output.output input_image parts with file_id are not supported by the local adapter. Use image_url instead.",
                    )
                _raise_unsupported_openai_parameter(
                    "input",
                    "Responses function_call_output.output input_image parts require an image_url string.",
                )
            detail = part.get("detail", "auto")
            if detail is None:
                detail = "auto"
            if detail not in ("auto", "low", "high", "original"):
                _raise_unsupported_openai_parameter(
                    "input",
                    "Responses function_call_output.output input_image detail must be auto, low, high, or original.",
                )
            chat_parts.append(
                ImageContentPart(
                    type = "image_url",
                    image_url = ImageUrl(url = image_url, detail = detail),
                )
            )
            has_multimodal = True
            continue
        if part_type == "input_file":
            _raise_unsupported_openai_parameter(
                "input",
                "Responses function_call_output.output input_file parts are not supported by the local adapter.",
            )
        return json.dumps(output)

    if has_multimodal:
        return chat_parts

    text = "\n".join(text_parts)
    return text if text.strip() else "(no output)"


_RESPONSES_THINK_OPEN = "<think>"
_RESPONSES_THINK_CLOSE = "</think>"


def _coerce_responses_reasoning_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(_coerce_responses_reasoning_text(part) for part in value)
    if isinstance(value, dict):
        for key in ("text", "reasoning_text", "content"):
            text = _coerce_responses_reasoning_text(value.get(key))
            if text:
                return text
        return ""
    return json.dumps(value)


def _responses_marker_holdback(text: str, markers: tuple[str, ...]) -> int:
    """Number of trailing chars to retain because they may start a marker."""
    for size in range(min(len(text), max(len(m) for m in markers) - 1), 0, -1):
        suffix = text[-size:]
        if any(marker.startswith(suffix) for marker in markers):
            return size
    return 0


class _ResponsesReasoningExtractor:
    """Split local <think> markup into Responses reasoning and visible text."""

    def __init__(
        self,
        *,
        parse_think_markers: bool = False,
        reasoning_prefilled: bool = False,
        single_block: bool = False,
        think_provenance: Optional[dict] = None,
    ) -> None:
        self._buffer = ""
        # Prefilled template opens an unclosed <think>, so start in reasoning.
        self._in_reasoning = reasoning_prefilled and not single_block
        # Splitting requires marker parsing; a prefilled open implies it.
        self._parse_think_markers = parse_think_markers or reasoning_prefilled
        self._single_block = single_block or think_provenance is not None
        self._provenance = think_provenance
        self._wrap = None
        self._wrap_taken = 0
        self._after_lead = False
        self._fed = 0
        self._lead = None

    def feed(
        self,
        text: str = "",
        reasoning_content: Any = None,
    ) -> tuple[str, str]:
        reasoning_parts: list[str] = []
        visible_parts: list[str] = []
        structured_reasoning = _coerce_responses_reasoning_text(reasoning_content)
        if structured_reasoning:
            reasoning_parts.append(structured_reasoning)
            # The server split the reasoning out, so tags in the answer are literal text.
            self._parse_think_markers = False
        if text:
            self._buffer += text
            self._fed += len(text)
        if not self._parse_think_markers:
            visible_parts.append(self._buffer)
            self._buffer = ""
            return "".join(reasoning_parts), "".join(visible_parts)

        while self._buffer:
            if self._wrap is not None:
                take = int(self._wrap.get("len", 0)) - self._wrap_taken
                if take > 0:
                    reasoning_parts.append(self._buffer[:take])
                    self._wrap_taken += min(take, len(self._buffer))
                    self._buffer = self._buffer[take:]
                    continue
                if self._buffer.startswith(_RESPONSES_THINK_CLOSE):
                    self._buffer = self._buffer[len(_RESPONSES_THINK_CLOSE) :]
                elif _RESPONSES_THINK_CLOSE.startswith(self._buffer):
                    break
                self._wrap = None
                self._after_lead = True
                continue

            if self._after_lead:
                # Only a server wrapper recorded at this exact offset is reasoning; any other tag is answer text.
                later = self._next_later_wrap()
                gap = None if later is None else later["at"] - (self._fed - len(self._buffer))
                if gap is None or gap >= len(self._buffer):
                    visible_parts.append(self._buffer)
                    self._buffer = ""
                    break
                if gap > 0:
                    visible_parts.append(self._buffer[:gap])
                    self._buffer = self._buffer[gap:]
                    continue
                if _RESPONSES_THINK_OPEN.startswith(self._buffer):
                    break
                self._provenance["later_claimed"] = self._provenance.get("later_claimed", 0) + 1
                if self._buffer.startswith(_RESPONSES_THINK_OPEN):
                    self._buffer = self._buffer[len(_RESPONSES_THINK_OPEN) :]
                    self._wrap = later
                    self._wrap_taken = 0
                continue

            if not (self._single_block or self._in_reasoning) and self._server_splits():
                # The server split reasoning out after inline text: its recorded wraps take over.
                self._after_lead = True
                continue

            if self._in_reasoning:
                close_idx = self._buffer.find(_RESPONSES_THINK_CLOSE)
                if close_idx != -1:
                    reasoning_parts.append(
                        self._buffer[:close_idx].replace(_RESPONSES_THINK_OPEN, "")
                    )
                    self._buffer = self._buffer[close_idx + len(_RESPONSES_THINK_CLOSE) :]
                    self._in_reasoning = False
                    continue
                # Hold back a trailing partial of either marker so splits and stray opens are handled.
                keep = _responses_marker_holdback(
                    self._buffer, (_RESPONSES_THINK_CLOSE, _RESPONSES_THINK_OPEN)
                )
                if keep == len(self._buffer):
                    break
                emit = self._buffer[:-keep] if keep else self._buffer
                reasoning_parts.append(emit.replace(_RESPONSES_THINK_OPEN, ""))
                self._buffer = self._buffer[-keep:] if keep else ""
                break

            if self._single_block:
                if self._buffer.startswith(_RESPONSES_THINK_OPEN):
                    wrap = self._claim_wrap()
                    if wrap is None and self._server_splits():
                        # Not the server's leading block: a later wrap at this offset or literal text.
                        self._after_lead = True
                        continue
                    self._buffer = self._buffer[len(_RESPONSES_THINK_OPEN) :]
                    self._wrap = self._lead = wrap
                    self._wrap_taken = 0
                    self._in_reasoning = wrap is None
                    continue
                if _RESPONSES_THINK_OPEN.startswith(self._buffer):
                    break  # still short of the opener; it may yet arrive
                if self._server_splits():
                    self._after_lead = True
                    continue
                if self._provenance is not None:
                    # The server left reasoning inline, so read the tags as before.
                    self._single_block = False
                    continue
                self._parse_think_markers = False
                visible_parts.append(self._buffer)
                self._buffer = ""
                break

            open_idx = self._buffer.find(_RESPONSES_THINK_OPEN)
            close_idx = self._buffer.find(_RESPONSES_THINK_CLOSE)
            if close_idx != -1 and (open_idx == -1 or close_idx < open_idx):
                visible_parts.append(self._buffer[:close_idx])
                self._buffer = self._buffer[close_idx + len(_RESPONSES_THINK_CLOSE) :]
                continue
            if open_idx != -1:
                visible_parts.append(self._buffer[:open_idx])
                self._buffer = self._buffer[open_idx + len(_RESPONSES_THINK_OPEN) :]
                self._in_reasoning = True
                continue

            keep = _responses_marker_holdback(
                self._buffer,
                (_RESPONSES_THINK_OPEN, _RESPONSES_THINK_CLOSE),
            )
            if keep == len(self._buffer):
                break
            visible_parts.append(self._buffer[:-keep] if keep else self._buffer)
            self._buffer = self._buffer[-keep:] if keep else ""
            break

        return "".join(reasoning_parts), "".join(visible_parts)

    def _server_splits(self) -> bool:
        # Once the server has split reasoning out in this request, only its recorded wraps are reasoning.
        prov = self._provenance
        return prov is not None and bool(
            prov.get("split") or prov.get("wraps") or prov.get("later")
        )

    def _claim_wrap(self):
        # The recorded length keeps a literal </think> inside the trace from ending it early.
        if self._provenance is None:
            return None
        claimed = self._provenance.get("claimed", 0)
        wraps = self._provenance.get("wraps") or []
        if claimed >= len(wraps):
            return None
        self._provenance["claimed"] = claimed + 1
        return wraps[claimed]

    def server_wrap_span(self, text: str) -> int:
        # Length of the leading server-made <think> block in text, so display sanitizing can leave it alone.
        lead = self._lead
        if (
            lead is None
            and self._provenance is not None
            and not self._after_lead
            and not self._in_reasoning
            and text.startswith(_RESPONSES_THINK_OPEN)
        ):
            wraps = self._provenance.get("wraps") or []
            claimed = self._provenance.get("claimed", 0)
            lead = wraps[claimed] if claimed < len(wraps) else None
        if lead is None:
            return 0
        return len(_RESPONSES_THINK_OPEN) + int(lead.get("len", 0)) + len(_RESPONSES_THINK_CLOSE)

    def _next_later_wrap(self):
        later = self._provenance.get("later") or []
        claimed = self._provenance.get("later_claimed", 0)
        offset = self._fed - len(self._buffer)
        while claimed < len(later) and later[claimed]["at"] < offset:
            claimed += 1
        self._provenance["later_claimed"] = claimed
        return later[claimed] if claimed < len(later) else None

    def finish(self) -> tuple[str, str]:
        if not self._buffer:
            return "", ""
        remaining = self._buffer
        self._buffer = ""
        if not self._parse_think_markers or (self._after_lead and self._wrap is None):
            return "", remaining
        if self._wrap is not None:
            # Only an unfinished closing tag is ever left over.
            self._wrap = None
            return "", ""
        if self._in_reasoning:
            self._in_reasoning = False
            return remaining.replace(_RESPONSES_THINK_OPEN, ""), ""
        return "", remaining.replace(_RESPONSES_THINK_CLOSE, "")


def _extract_responses_reasoning(
    text: str = "",
    reasoning_content: Any = None,
    *,
    parse_think_markers: bool = False,
    reasoning_prefilled: bool = False,
    single_block: bool = False,
    think_provenance: Optional[dict] = None,
) -> tuple[str, str]:
    extractor = _ResponsesReasoningExtractor(
        parse_think_markers = parse_think_markers,
        reasoning_prefilled = reasoning_prefilled,
        single_block = single_block,
        think_provenance = think_provenance,
    )
    reasoning, visible = extractor.feed(text, reasoning_content)
    final_reasoning, final_visible = extractor.finish()
    return reasoning + final_reasoning, visible + final_visible


def _think_ledger_mark(provenance: dict) -> dict:
    # Claim cursors for an extractor over {**ledger, **mark}, so it skips the wraps recorded so far.
    return {
        "claimed": len(provenance.get("wraps") or []),
        "later_claimed": len(provenance.get("later") or []),
    }


def _responses_should_parse_think_markers(
    chat_req: ChatCompletionRequest, llama_backend: Any = None
) -> bool:
    if llama_backend is not None and getattr(llama_backend, "is_loaded", False):
        if getattr(llama_backend, "reasoning_always_on", False):
            return True
        if not getattr(llama_backend, "supports_reasoning", False):
            return False
        # Same rule as _think_parsing_expected: decide from the resolved kwargs.
        resolved = (
            _reasoning_template_kwargs(
                llama_backend,
                chat_req.enable_thinking,
                chat_req.reasoning_effort,
                chat_req.preserve_thinking,
            )
            or {}
        )
        return _resolved_kwargs_think(llama_backend, resolved)
    if chat_req.enable_thinking is True:
        return True
    return chat_req.enable_thinking is None and chat_req.reasoning_effort not in (None, "none")


def _responses_reasoning_output_item(
    reasoning_text: str,
    item_id: Optional[str] = None,
    status: Literal["completed", "incomplete"] = "completed",
) -> dict:
    kwargs: dict[str, Any] = {
        "status": status,
        "summary": [],
        "content": [ResponsesOutputReasoningContent(text = reasoning_text)],
    }
    if item_id is not None:
        kwargs["id"] = item_id
    return ResponsesOutputReasoning(**kwargs).model_dump()


def _reject_unserviceable_responses_attachment(part, *, role = "user") -> None:
    """Refuse an attachment the local adapter cannot serve instead of dropping it; same rules and wording as _responses_tool_output_content so they cannot drift"""
    part_type = getattr(part, "type", None)
    if part_type in ("input_text", "output_text") and not isinstance(
        part, (ResponsesInputTextPart, ResponsesOutputTextPart)
    ):
        # A known type name would pass a name-only allowlist and be silently dropped.
        _raise_unsupported_openai_parameter(
            "input",
            f"Responses {part_type} message parts require a text field.",
        )
    if part_type == "input_file":
        _raise_unsupported_openai_parameter(
            "input",
            "Responses input_file message parts are not supported by the local adapter.",
        )
    if part_type == "input_image":
        image_url = getattr(part, "image_url", None)
        if not isinstance(image_url, str) or not image_url:
            if getattr(part, "file_id", None):
                _raise_unsupported_openai_parameter(
                    "input",
                    "Responses input_image message parts with file_id are not supported by the "
                    "local adapter. Use image_url instead.",
                )
            _raise_unsupported_openai_parameter(
                "input",
                "Responses input_image message parts require an image_url string.",
            )
        detail = getattr(part, "detail", "auto")
        if detail is None:
            detail = "auto"
        if detail not in ("auto", "low", "high", "original"):
            _raise_unsupported_openai_parameter(
                "input",
                "Responses input_image message detail must be auto, low, high, or original.",
            )
        if role != "user":
            _raise_unsupported_openai_parameter(
                "input",
                f"Responses input_image message parts are only supported on user messages; "
                f"{role} content is flattened to text by the local adapter.",
            )


# Metadata parts may be dropped only on assistant replay turns, never system or developer; an allowlist, since an input_ prefix misses computer_screenshot
_RESPONSES_TEXT_PART_TYPES = frozenset({"input_text", "output_text"})
_RESPONSES_ASSISTANT_METADATA_PART_TYPES = frozenset({"refusal", "summary_text"})


def _responses_part_survives_flatten(part_type, role) -> bool:
    if part_type in _RESPONSES_TEXT_PART_TYPES:
        return True
    return role == "assistant" and part_type in _RESPONSES_ASSISTANT_METADATA_PART_TYPES


def _reject_unserviceable_responses_attachments(item) -> None:
    """Refuses attachments outside user turns: system and assistant turns must be plain strings, since Chat Completions and strict templates reject arrays"""
    if isinstance(item.content, str):
        return
    for part in item.content or []:
        _reject_unserviceable_responses_attachment(part, role = item.role)
        part_type = getattr(part, "type", None)
        if item.role != "user" and not _responses_part_survives_flatten(part_type, item.role):
            _raise_unsupported_openai_parameter(
                "input",
                f"Responses message content parts of type '{part_type}' are not supported on "
                f"{item.role} messages; {item.role} content is flattened to text by the local "
                "adapter.",
            )


def _reject_unknown_responses_message_part(part) -> None:
    """User turns only: replayed assistant output can carry parts that hold no attachment."""
    _raise_unsupported_openai_parameter(
        "input",
        f"Responses message content parts of type '{getattr(part, 'type', None)}' "
        "are not supported.",
    )


def _normalise_responses_input(payload: ResponsesRequest) -> list[ChatMessage]:
    """Converts input to Chat messages, linking call_id to results; hoists system and developer content into one leading system message for strict templates"""
    system_parts: list[str] = []
    messages: list[ChatMessage] = []

    if payload.instructions:
        system_parts.append(payload.instructions)

    def _with_system(msgs: list[ChatMessage]) -> list[ChatMessage]:
        if not system_parts:
            return msgs
        merged = "\n\n".join(p for p in system_parts if p)
        return [ChatMessage(role = "system", content = merged), *msgs]

    # Simple string input
    if isinstance(payload.input, str):
        if payload.input:
            messages.append(ChatMessage(role = "user", content = payload.input))
        return _with_system(messages)

    custom_tool_names = _responses_custom_tool_names(payload.tools)
    custom_tool_call_ids = {
        item.call_id
        for item in payload.input
        if isinstance(item, ResponsesCustomToolCallInputItem) and item.name in custom_tool_names
    }

    turn_reasoning: list[str] = []
    turn_text: list[str] = []
    turn_calls: list[dict] = []

    def _flush_assistant_turn() -> None:
        if turn_text or turn_calls:
            messages.append(
                ChatMessage(
                    role = "assistant",
                    content = "\n\n".join(turn_text) or None,
                    reasoning_content = "\n\n".join(turn_reasoning) or None,
                    tool_calls = list(turn_calls) or None,
                )
            )
        turn_reasoning.clear()
        turn_text.clear()
        turn_calls.clear()

    for item in payload.input:
        if not (
            isinstance(item, (ResponsesFunctionCallInputItem, ResponsesCustomToolCallInputItem))
            or getattr(item, "role", None) == "assistant"
            or getattr(item, "type", None) == "reasoning"
        ):
            _flush_assistant_turn()

        if isinstance(item, ResponsesFunctionCallInputItem):
            turn_calls.append(
                {
                    "id": item.call_id,
                    "type": "function",
                    "function": {
                        "name": (
                            _responses_namespaced_name(item.namespace, item.name)
                            if item.namespace
                            else item.name
                        ),
                        "arguments": item.arguments,
                    },
                }
            )
            continue

        if isinstance(item, ResponsesFunctionCallOutputInputItem):
            # Flatten pure text arrays for template compatibility; image URL outputs stay multimodal parts.
            output = _responses_tool_output_content(item.output)
            messages.append(
                ChatMessage(
                    role = "tool",
                    tool_call_id = item.call_id,
                    content = output,
                )
            )
            continue

        if isinstance(item, ResponsesCustomToolCallInputItem):
            if item.call_id not in custom_tool_call_ids:
                continue
            turn_calls.append(
                {
                    "id": item.call_id,
                    "type": "function",
                    "function": {
                        "name": item.name,
                        "arguments": json.dumps({"input": item.input}, ensure_ascii = False),
                    },
                }
            )
            continue

        if isinstance(item, ResponsesCustomToolCallOutputInputItem):
            if item.call_id not in custom_tool_call_ids:
                continue
            messages.append(
                ChatMessage(
                    role = "tool",
                    tool_call_id = item.call_id,
                    content = _responses_tool_output_content(item.output),
                )
            )
            continue

        if isinstance(item, ResponsesUnknownInputItem):
            if item.type == "item_reference":
                _raise_unsupported_openai_parameter(
                    "input",
                    "Responses input items of type 'item_reference' are not supported. Send "
                    "the full conversation history in 'input', for example with 'store' set "
                    "to false.",
                )
            if item.type == "reasoning":
                replayed = _coerce_responses_reasoning_text(
                    getattr(item, "content", None)
                ) or _coerce_responses_reasoning_text(getattr(item, "summary", None))
                if replayed.strip():
                    turn_reasoning.append(replayed)
            continue

        # Before the role branches: each `continue`s, so a later refusal would miss attachments.
        _reject_unserviceable_responses_attachments(item)

        # Hoist system/developer to the top, merge.
        if item.role in ("system", "developer"):
            hoisted = _responses_message_text(item.content)
            if hoisted:
                system_parts.append(hoisted)
            continue

        # Assistant role expects a plain string, so flatten replayed output_text parts.
        if item.role == "assistant":
            message_text = _responses_message_text(item.content)
            if message_text:
                turn_text.append(message_text)
            continue

        if isinstance(item.content, str):
            messages.append(ChatMessage(role = item.role, content = item.content))
            continue

        # Attachments were refused above, so any part still here is one no local route can serve.
        parts: list = []
        for part in item.content:
            if isinstance(part, (ResponsesInputTextPart, ResponsesOutputTextPart)):
                parts.append(TextContentPart(type = "text", text = part.text))
            elif isinstance(part, ResponsesInputImagePart):
                parts.append(
                    ImageContentPart(
                        type = "image_url",
                        image_url = ImageUrl(url = part.image_url, detail = part.detail),
                    )
                )
            else:
                _reject_unknown_responses_message_part(part)
        if parts:
            # Legacy templates reject multimodal arrays for some roles.
            if len(parts) == 1 and isinstance(parts[0], TextContentPart):
                messages.append(ChatMessage(role = item.role, content = parts[0].text))
            else:
                messages.append(ChatMessage(role = item.role, content = parts))

    _flush_assistant_turn()
    return _with_system(messages)


def _responses_text_format(text: Any) -> Optional[dict]:
    """Plain text and verbosity-only text carry no constraint and map to None."""
    fmt = text.get("format") if isinstance(text, dict) else None
    if not isinstance(fmt, dict):
        return None
    if fmt.get("type") == "json_object":
        return {"type": "json_object"}
    if fmt.get("type") != "json_schema" or not isinstance(fmt.get("schema"), dict):
        return None
    json_schema = {"name": str(fmt.get("name") or "response"), "schema": fmt["schema"]}
    if fmt.get("strict") is not None:
        json_schema["strict"] = bool(fmt["strict"])
    return {"type": "json_schema", "json_schema": json_schema}


def _build_chat_request(
    payload: ResponsesRequest, messages: list[ChatMessage], stream: bool
) -> ChatCompletionRequest:
    """Tools are converted to nested Chat shape here so the chat pass-through takes them unchanged."""
    chat_kwargs: dict = dict(
        messages = messages,
        stream = stream,
        thread_id = getattr(payload, "thread_id", None),
    )
    # Forward only an explicit model so an omitted one stays reload-only.
    if "model" in payload.model_fields_set:
        chat_kwargs["model"] = payload.model
    if payload.temperature is not None:
        chat_kwargs["temperature"] = payload.temperature
    if payload.top_p is not None:
        chat_kwargs["top_p"] = payload.top_p
    if payload.seed is not None:
        chat_kwargs["seed"] = payload.seed
    if payload.max_output_tokens is not None:
        chat_kwargs["max_tokens"] = payload.max_output_tokens

    chat_tools = _translate_responses_tools_to_chat(payload.tools)
    if chat_tools is not None:
        chat_kwargs["tools"] = chat_tools

    chat_tool_choice = _translate_responses_tool_choice_to_chat(
        payload.tool_choice, _responses_custom_tool_names(payload.tools)
    )
    if chat_tool_choice is not None:
        chat_kwargs["tool_choice"] = chat_tool_choice
    if payload.parallel_tool_calls is not None:
        chat_kwargs["parallel_tool_calls"] = payload.parallel_tool_calls

    # chat_template_kwargs arrives in model_extra; lift it so both chat paths see it.
    explicit_enable_thinking = False
    _extra = getattr(payload, "model_extra", None)
    if isinstance(_extra, dict):
        _nested_reasoning = _chat_template_reasoning_kwargs(payload)
        chat_kwargs.update(_nested_reasoning)
        if "enable_thinking" in _nested_reasoning:
            explicit_enable_thinking = True
        # Not typed on ResponsesRequest; lift from extra-body for both paths.
        if isinstance(_extra.get("auto_heal_tool_calls"), bool):
            chat_kwargs["auto_heal_tool_calls"] = _extra["auto_heal_tool_calls"]
        if isinstance(_extra.get("nudge_tool_calls"), bool):
            chat_kwargs["nudge_tool_calls"] = _extra["nudge_tool_calls"]
        # Lift continuation too, or a Responses request resuming an assistant turn restarts the answer.
        if isinstance(_extra.get("continue_final_message"), bool):
            chat_kwargs["continue_final_message"] = _extra["continue_final_message"]
        # Lift the ownership marker too, or every fold reads a Studio thread as a client's.
        if isinstance(_extra.get("studio_tool_history"), bool):
            chat_kwargs["studio_tool_history"] = _extra["studio_tool_history"]

    if isinstance(payload.reasoning, dict):
        effort = payload.reasoning.get("effort")
        if isinstance(effort, str) and effort in _REASONING_EFFORT_VALUES:
            if not explicit_enable_thinking:
                chat_kwargs["reasoning_effort"] = effort
                chat_kwargs["enable_thinking"] = effort != "none"
            elif chat_kwargs.get("enable_thinking") is False:
                chat_kwargs["reasoning_effort"] = "none"
            elif effort != "none":
                chat_kwargs["reasoning_effort"] = effort

    response_format = _responses_text_format(payload.text)
    if response_format is not None:
        chat_kwargs["response_format"] = response_format

    _template_extras = _extra_chat_template_kwargs(payload)
    if _template_extras:
        chat_kwargs["chat_template_kwargs"] = _template_extras

    chat_request = ChatCompletionRequest(**chat_kwargs)
    _normalize_chat_reasoning_controls(chat_request)
    return chat_request


def _responses_custom_tool_input(arguments: Any) -> str:
    if not isinstance(arguments, str):
        return ""
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return arguments
    if isinstance(parsed, dict) and isinstance(parsed.get("input"), str):
        return parsed["input"]
    return arguments


def _chat_tool_calls_to_responses_output(
    tool_calls: list[dict],
    custom_tool_names: Optional[set[str]] = None,
    status: Literal["completed", "incomplete"] = "completed",
    namespaced_tool_names: Optional[dict[str, tuple[str, str]]] = None,
) -> list[dict]:
    """The call id is the cross-turn correlation key: stored as call_id, echoed back by the client."""
    custom_tool_names = custom_tool_names or set()
    items: list[dict] = []
    for tc in tool_calls:
        if tc.get("type") != "function":
            continue
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        arguments = fn.get("arguments", "") or ""
        if name in custom_tool_names:
            items.append(
                ResponsesOutputCustomToolCall(
                    call_id = tc.get("id", ""),
                    name = name,
                    input = _responses_custom_tool_input(arguments),
                    status = status,
                ).model_dump()
            )
            continue
        items.append(
            ResponsesOutputFunctionCall(
                call_id = tc.get("id", ""),
                **_responses_function_call_name(name, namespaced_tool_names or {}),
                arguments = arguments,
                status = status,
            ).model_dump()
        )
    return items


def _responses_incomplete_reason(
    finish_reason: Any,
) -> Optional[Literal["max_output_tokens", "content_filter"]]:
    if finish_reason == "length":
        return "max_output_tokens"
    if finish_reason == "content_filter":
        return "content_filter"
    return None


async def _responses_non_streaming(
    payload: ResponsesRequest,
    messages: list[ChatMessage],
    request: Request,
    current_subject: Optional[str] = None,
) -> JSONResponse:
    """Handle a non-streaming Responses API call."""
    chat_req = _build_chat_request(payload, messages, stream = False)
    request_state = getattr(request, "state", None)
    if request_state is None:
        request_state = type("_RequestState", (), {})()
        try:
            setattr(request, "state", request_state)
        except Exception:
            request_state = None
    previous_skip_monitor = (
        bool(getattr(request_state, "skip_api_monitor", False))
        if request_state is not None
        else False
    )
    monitor_id = None
    if not previous_skip_monitor:
        monitor_id = api_monitor.start(
            endpoint = getattr(getattr(request, "url", None), "path", "/v1/responses"),
            method = getattr(request, "method", "POST"),
            via_api_key = _request_used_api_key(request),
            model = payload.model,
            prompt = _monitor_prompt_from_messages(messages),
            context_length = _monitor_context_length(),
            subject = current_subject,
        )
    if request_state is not None:
        request_state.skip_api_monitor = True

    # Catches the engine timings the suppressed inner monitor would otherwise drop.
    inner_perf: dict = {}
    if monitor_id:
        inner_perf["monitor_id"] = monitor_id
        inner_perf["context_length"] = _monitor_context_length()
    try:
        _sink_token = _monitor_perf_sink.set(inner_perf if monitor_id else None)
        try:
            result = await openai_chat_completions(chat_req, request, current_subject)
        finally:
            _monitor_perf_sink.reset(_sink_token)

        # openai_chat_completions returns a JSONResponse for non-streaming.
        if isinstance(result, Response):
            body = json.loads(result.body.decode())
        else:
            body = result

        choices = body.get("choices", [])
        text = ""
        reasoning_text = ""
        tool_calls: list[dict] = []
        incomplete_reason = (
            _responses_incomplete_reason(choices[0].get("finish_reason")) if choices else None
        )
        truncated = incomplete_reason is not None
        if choices:
            msg = choices[0].get("message", {}) or {}
            raw_content = msg.get("content", "") or ""
            raw_text = raw_content if isinstance(raw_content, str) else json.dumps(raw_content)
            llama_backend = get_llama_cpp_backend()
            reasoning_text, text = _extract_responses_reasoning(
                raw_text,
                msg.get("reasoning_content"),
                parse_think_markers = _responses_should_parse_think_markers(chat_req, llama_backend),
                single_block = _response_format_constrains_decoding(chat_req),
            )
            tool_calls = msg.get("tool_calls") or []

        usage_data = body.get("usage", {})
        input_tokens = usage_data.get("prompt_tokens", 0)
        output_tokens = usage_data.get("completion_tokens", 0)
        cached_input = cached_prompt_tokens(usage_data)

        resp_id = f"resp_{uuid.uuid4().hex[:12]}"

        # Emit the text message only when there is content, so tool-call turns have none.
        output_items: list[dict] = []
        item_status = "incomplete" if truncated else "completed"
        if reasoning_text:
            output_items.append(
                _responses_reasoning_output_item(reasoning_text, status = item_status)
            )
        if text:
            msg_id = f"msg_{uuid.uuid4().hex[:12]}"
            output_items.append(
                ResponsesOutputMessage(
                    id = msg_id,
                    status = item_status,
                    role = "assistant",
                    content = [ResponsesOutputTextContent(text = text)],
                ).model_dump()
            )
        output_items.extend(
            _chat_tool_calls_to_responses_output(
                tool_calls,
                _responses_custom_tool_names(payload.tools),
                status = item_status,
                namespaced_tool_names = _responses_namespaced_tool_names(payload.tools),
            )
        )

        response = ResponsesResponse(
            id = resp_id,
            created_at = int(time.time()),
            status = "incomplete" if truncated else "completed",
            incomplete_details = ({"reason": incomplete_reason} if truncated else None),
            model = body.get("model", payload.model),
            output = output_items,
            usage = ResponsesUsage(
                input_tokens = input_tokens,
                output_tokens = output_tokens,
                total_tokens = input_tokens + output_tokens,
                input_tokens_details = (
                    None if cached_input is None else {"cached_tokens": cached_input}
                ),
            ),
            temperature = payload.temperature,
            top_p = payload.top_p,
            max_output_tokens = payload.max_output_tokens,
            instructions = payload.instructions,
        )
        api_monitor.set_reply(monitor_id, text or _monitor_tool_calls_text(tool_calls))
        _monitor_usage(
            monitor_id,
            usage_data,
            _monitor_context_length(),
            # Only the llama-server passthrough carries timings on the body.
            timings = (
                (body.get("timings") if isinstance(body, dict) else None)
                or inner_perf.get("timings")
            ),
            stop_reason = (choices[0].get("finish_reason") if choices else None),
        )
        # The inner chat route stops generating on disconnect and returns the partial reply.
        client_left = await _embeddings_client_gone(request)
        api_monitor.finish(monitor_id, "cancelled" if client_left else "completed")
        return _model_json_response(response)
    except asyncio.CancelledError:
        api_monitor.finish(monitor_id, "cancelled")
        raise
    except Exception as exc:
        api_monitor.fail(monitor_id, _friendly_error(exc))
        raise
    finally:
        if request_state is not None:
            request_state.skip_api_monitor = previous_skip_monitor


def _responses_error_code(exc: Exception) -> str:
    if _classify_llama_generation_error(exc):
        return "context_length_exceeded"
    return "server_error"


class _ResponsesStreamTranslator:
    """Chat Completions stream chunks -> named Responses SSE events for one response.

    Output items are allocated as upstream deltas appear. Reasoning/text deltas
    open top-level ``reasoning`` / ``message`` items; each tool call from
    ``delta.tool_calls[]`` is promoted to its own top-level ``function_call``
    item (one per distinct ``tool_calls[].index``). Regular functions relay
    argument deltas. Codex's bridged ``apply_patch`` call is buffered and
    restored to one native ``custom_tool_call`` item with raw patch input.
    """

    def __init__(
        self,
        *,
        payload: ResponsesRequest,
        chat_req: ChatCompletionRequest,
        request: Request,
        monitor_id: Optional[str],
        resp_id: str,
        created_at: int,
        model: Optional[str],
        context_length: Optional[int],
        parse_think_markers: bool,
        healer: Optional[StreamToolCallHealer],
        connection: bool = False,
    ) -> None:
        self.payload = payload
        self.request = request
        self.monitor_id = monitor_id
        self.resp_id = resp_id
        self.created_at = created_at
        self.model = model
        self.context_length = context_length
        # A Connection relays an external provider's stream, read by its own rules below.
        self.connection = connection
        self.custom_tool_names = _responses_custom_tool_names(payload.tools)
        self.namespaced_tool_names = _responses_namespaced_tool_names(payload.tools)
        self.full_reasoning = ""
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_input: Optional[int] = None
        # From the chat chunks; applied once before finish, so chunk order does not matter.
        self.stream_finish_reason: Optional[str] = None
        self.extractor = _ResponsesReasoningExtractor(
            parse_think_markers = parse_think_markers,
            single_block = connection or _response_format_constrains_decoding(chat_req),
        )
        self.reasoning_state: dict[str, Any] = {
            "output_index": None,
            "item_id": None,
            "opened": False,
        }
        self.message_state: dict[str, Any] = {
            "output_index": None,
            "item_id": None,
            "opened": False,
            "text": "",
        }
        # Message items a healed tool call closed mid-stream, for the response.completed snapshot.
        self.closed_message_states: list[dict] = []
        # Keyed by chat `tool_calls[].index`, stable across a call's chunks.
        self.tool_call_state: dict[int, dict] = {}
        self.next_output_index = 0
        # Promotes text-form calls to declared client tools; dormant once structured deltas appear.
        self.healer = healer
        self.healed_tc_index = 0
        self.terminated = False
        self.sequence_number = 0

    def sse(self, event_name: str, payload: dict) -> str:
        payload = {**payload, "sequence_number": self.sequence_number}
        self.sequence_number += 1
        return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"

    def _healed_tc(self, call: dict):
        # Disjoint index range: a healed call never merges into a structured call's slot. The
        # upstream parallel cap ran before injection, so it is applied here too.
        if self.payload.parallel_tool_calls is False and self.healed_tc_index >= 1:
            return None
        tc = {
            "index": 1_000_000 + self.healed_tc_index,
            "id": call["id"],
            "type": "function",
            "function": call["function"],
        }
        self.healed_tc_index += 1
        return tc

    def _tool_call_delta_events(self, tc: dict) -> list:
        events = []
        idx = tc.get("index", 0)
        st = self.tool_call_state.get(idx)
        fn = tc.get("function") or {}
        if st is None:
            st = {
                "output_index": self._claim_output_index(),
                "item_id": f"fc_{uuid.uuid4().hex[:12]}",
                "call_id": tc.get("id") or "",
                "name": fn.get("name") or "",
                "arguments": "",
                "opened": False,
            }
            self.tool_call_state[idx] = st
        else:
            # id/name may arrive on a later chunk, once.
            if tc.get("id") and not st["call_id"]:
                st["call_id"] = tc["id"]
            if fn.get("name") and not st["name"]:
                st["name"] = fn["name"]

        is_custom_tool = st["name"] in self.custom_tool_names
        if not is_custom_tool and not st["opened"] and st["call_id"] and st["name"]:
            item_added = {
                "type": "response.output_item.added",
                "output_index": st["output_index"],
                "item": {
                    "type": "function_call",
                    "id": st["item_id"],
                    "status": "in_progress",
                    "call_id": st["call_id"],
                    **_responses_function_call_name(st["name"], self.namespaced_tool_names),
                    "arguments": "",
                },
            }
            events.append(self.sse("response.output_item.added", item_added))
            st["opened"] = True

        arg_delta = fn.get("arguments") or ""
        if arg_delta:
            st["arguments"] += arg_delta
        if arg_delta and st["opened"]:
            args_delta_event = {
                "type": "response.function_call_arguments.delta",
                "item_id": st["item_id"],
                "output_index": st["output_index"],
                "delta": arg_delta,
            }
            events.append(self.sse("response.function_call_arguments.delta", args_delta_event))
        return events

    def _claim_output_index(self) -> int:
        output_index = self.next_output_index
        self.next_output_index += 1
        return output_index

    def _apply_usage(
        self,
        u,
        timings = None,
    ) -> None:
        # No early return on a falsy usage: the final chunk can carry timings alone.
        if isinstance(u, dict):
            self.input_tokens = u.get("prompt_tokens", self.input_tokens)
            self.output_tokens = u.get("completion_tokens", self.output_tokens)
            cached = cached_prompt_tokens(u)
            self.cached_input = self.cached_input if cached is None else cached
        _monitor_usage(self.monitor_id, u, self.context_length, timings = timings)

    def _ensure_reasoning_open(self) -> list[str]:
        if self.reasoning_state["opened"]:
            return []
        self.reasoning_state["output_index"] = self._claim_output_index()
        self.reasoning_state["item_id"] = f"rs_{uuid.uuid4().hex[:12]}"
        self.reasoning_state["opened"] = True
        output_index = self.reasoning_state["output_index"]
        item_id = self.reasoning_state["item_id"]
        return [
            self.sse(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": output_index,
                    "item": {
                        "type": "reasoning",
                        "id": item_id,
                        "status": "in_progress",
                        "summary": [],
                        "content": [],
                    },
                },
            ),
            self.sse(
                "response.content_part.added",
                {
                    "type": "response.content_part.added",
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": {"type": "reasoning_text", "text": ""},
                },
            ),
        ]

    def _ensure_message_open(self) -> list[str]:
        if self.message_state["opened"]:
            return []
        self.message_state["output_index"] = self._claim_output_index()
        self.message_state["item_id"] = f"msg_{uuid.uuid4().hex[:12]}"
        self.message_state["opened"] = True
        output_index = self.message_state["output_index"]
        item_id = self.message_state["item_id"]
        return [
            self.sse(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": output_index,
                    "item": {
                        "type": "message",
                        "id": item_id,
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                },
            ),
            self.sse(
                "response.content_part.added",
                {
                    "type": "response.content_part.added",
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                },
            ),
        ]

    def _close_message_item(self) -> list[str]:
        """Close the open message item so later text opens a fresh one.

        Emits the same done-event triplet the end-of-stream close loop
        would, records the item for the final snapshot, and resets the
        state in place. No-op when no message item is open.
        """
        message_state = self.message_state
        if not message_state["opened"]:
            return []
        text = message_state["text"]
        events = [
            self.sse(
                "response.output_text.done",
                {
                    "type": "response.output_text.done",
                    "item_id": message_state["item_id"],
                    "output_index": message_state["output_index"],
                    "content_index": 0,
                    "text": text,
                },
            ),
            self.sse(
                "response.content_part.done",
                {
                    "type": "response.content_part.done",
                    "item_id": message_state["item_id"],
                    "output_index": message_state["output_index"],
                    "content_index": 0,
                    "part": {"type": "output_text", "text": text, "annotations": []},
                },
            ),
            self.sse(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": message_state["output_index"],
                    "item": {
                        "type": "message",
                        "id": message_state["item_id"],
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    },
                },
            ),
        ]
        self.closed_message_states.append(dict(message_state))
        message_state.update({"output_index": None, "item_id": None, "opened": False, "text": ""})
        return events

    # Generators, so the opening events go out before the reply is recorded.
    def _visible_text_events(self, value: str) -> Iterator[str]:
        yield from self._ensure_message_open()
        self.message_state["text"] += value
        api_monitor.append_reply(self.monitor_id, value)
        yield self.sse(
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": self.message_state["item_id"],
                "output_index": self.message_state["output_index"],
                "content_index": 0,
                "delta": value,
            },
        )

    def _reasoning_text_events(self, value: str) -> Iterator[str]:
        yield from self._ensure_reasoning_open()
        self.full_reasoning += value
        yield self.sse(
            "response.reasoning_text.delta",
            {
                "type": "response.reasoning_text.delta",
                "item_id": self.reasoning_state["item_id"],
                "output_index": self.reasoning_state["output_index"],
                "content_index": 0,
                "delta": value,
            },
        )

    def _healed_event_sse(self, events) -> list[str]:
        """Serialize healer events preserving their order.

        Text around a healed call must keep its position relative to the
        function_call item (output indexes are claimed in emission order),
        so never split an event list into all-text-then-all-calls. A healed
        call also CLOSES any open message item, so trailing text opens a
        fresh message with a later output index, exactly like a native
        Responses stream that interleaves messages and calls.
        """
        out: list[str] = []
        for kind, value in events:
            if kind == "text":
                if not value:
                    continue
                out.extend(self._visible_text_events(value))
            else:
                tc = self._healed_tc(value)
                if tc is None:
                    continue
                out.extend(self._close_message_item())
                out.extend(self._tool_call_delta_events(tc))
        return out

    def _snapshot_output(self, active_item_status: str = "completed") -> list[dict]:
        """Snapshot output items using the response's terminal state."""
        indexed_items: list[tuple[int, dict]] = []
        if self.reasoning_state["opened"]:
            indexed_items.append(
                (
                    self.reasoning_state["output_index"],
                    {
                        "type": "reasoning",
                        "id": self.reasoning_state["item_id"],
                        "status": active_item_status,
                        "summary": [],
                        "content": [{"type": "reasoning_text", "text": self.full_reasoning}],
                    },
                )
            )
        # Closed copies keep opened=True (snapshotted before reset); the
        # live state contributes only when a message is currently open.
        for msg_st in [*self.closed_message_states, self.message_state]:
            if not msg_st["opened"]:
                continue
            indexed_items.append(
                (
                    msg_st["output_index"],
                    {
                        "type": "message",
                        "id": msg_st["item_id"],
                        "status": (
                            "completed" if msg_st is not self.message_state else active_item_status
                        ),
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": msg_st["text"],
                                "annotations": [],
                            }
                        ],
                    },
                )
            )
        for st in self.tool_call_state.values():
            if st["name"] in self.custom_tool_names:
                item = {
                    "type": "custom_tool_call",
                    "status": active_item_status,
                    "call_id": st["call_id"],
                    "name": st["name"],
                    "input": _responses_custom_tool_input(st["arguments"]),
                }
            else:
                item = {
                    "type": "function_call",
                    "id": st["item_id"],
                    "status": active_item_status,
                    "call_id": st["call_id"],
                    **_responses_function_call_name(st["name"], self.namespaced_tool_names),
                    "arguments": st["arguments"],
                }
            indexed_items.append(
                (
                    st["output_index"],
                    item,
                )
            )
        return [item for _, item in sorted(indexed_items, key = lambda pair: pair[0])]

    def created(self) -> str:
        return self.sse(
            "response.created",
            {
                "type": "response.created",
                "response": {
                    "id": self.resp_id,
                    "object": "response",
                    "created_at": self.created_at,
                    "status": "in_progress",
                    "model": self.model,
                    "output": [],
                    "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                },
            },
        )

    def failed(
        self,
        exc: Exception,
        *,
        message: Optional[str] = None,
        code: Optional[str] = None,
    ) -> str:
        """In-band ``response.failed`` carrying everything streamed so far."""
        from core.inference.llama_keepwarm import mark_response_failed

        # Built only after the 200 headers, so flag failed: the middleware must
        # not treat a failed stream as a success.
        mark_response_failed(getattr(self.request, "scope", None))
        return self.sse(
            "response.failed",
            {
                "type": "response.failed",
                "response": {
                    "id": self.resp_id,
                    "object": "response",
                    "created_at": self.created_at,
                    "status": "failed",
                    "model": self.model,
                    "output": self._snapshot_output(),
                    "usage": {
                        "input_tokens": self.input_tokens,
                        "output_tokens": self.output_tokens,
                        "total_tokens": self.input_tokens + self.output_tokens,
                    },
                    "error": {
                        "code": code or _responses_error_code(exc),
                        "message": message or _friendly_error(exc),
                    },
                },
            },
        )

    def feed(self, chunk_data: dict) -> Iterator[str]:
        """Translate one chat chunk; sets ``terminated`` after an in-band failure."""
        monitor_id = self.monitor_id
        if self.payload.parallel_tool_calls is False:
            _drop_parallel_tool_call_deltas(chunk_data)

        choices = chunk_data.get("choices", [])
        # A Connection can report a mid-stream error beside a non-empty choices array
        # (OpenRouter does), so it is checked before choices there.
        if not choices or (self.connection and chunk_data.get("error")):
            error_message = _monitor_openai_error_message(chunk_data)
            if error_message:
                # A 200 SSE error payload is a failed generation: response.failed flags the scope,
                # so no response.completed follows and no preview-owned slot is claimed.
                api_monitor.fail(monitor_id, error_message)
                self.terminated = True
                error = chunk_data.get("error")
                yield self.failed(
                    RuntimeError(error_message),
                    message = error_message if self.connection else None,
                    code = "rate_limit_exceeded"
                    if self.connection
                    and isinstance(error, dict)
                    and str(error.get("code")) == "429"
                    else None,
                )
                return
        if not choices:
            self._apply_usage(chunk_data.get("usage"), chunk_data.get("timings"))
            return
        if choices[0].get("finish_reason"):
            self.stream_finish_reason = choices[0]["finish_reason"]

        delta = choices[0].get("delta", {}) or {}
        reasoning_delta, visible_delta = self.extractor.feed(
            delta.get("content") or "",
            delta.get("reasoning_content"),
        )
        if reasoning_delta:
            # Not on visible text: the client already has this, so waiting would
            # time from the end of the thinking block instead.
            api_monitor.mark_first_token(monitor_id)
            yield from self._reasoning_text_events(reasoning_delta)
        # Visible text only, never reasoning. Healer events keep their order so text after a
        # healed call never jumps ahead of its function_call item.
        healer = self.healer
        if healer is not None and not healer.dormant:
            healed_events = []
            if delta.get("tool_calls"):
                # Held text preceded the structured call.
                healed_events = healer.structured_tool_call_seen()
                if visible_delta:
                    healed_events.append(("text", visible_delta))
            elif visible_delta:
                healed_events = healer.feed(visible_delta)
            visible_delta = ""
            if healed_events:
                # Not append_reply below: this is where the client first sees
                # the promoted tool call or its surrounding text.
                api_monitor.mark_first_token(monitor_id)
            yield from self._healed_event_sse(healed_events)
        if visible_delta:
            yield from self._visible_text_events(visible_delta)

        if delta.get("tool_calls"):
            # A tool call is output the client already received; stamp it too.
            api_monitor.mark_first_token(monitor_id)
        for tc in delta.get("tool_calls") or []:
            if (
                self.payload.parallel_tool_calls is False
                and self.healed_tc_index >= 1
                and tc.get("index", 0) not in self.tool_call_state
            ):
                # A healed call took the single slot, and _drop_parallel_tool_call_deltas sees
                # only native indexes, so a native call would open a second function_call item.
                continue
            yield from self._tool_call_delta_events(tc)

        self._apply_usage(chunk_data.get("usage"), chunk_data.get("timings"))

    def finish(self) -> Iterator[str]:
        """Flush held text, close every open item and emit the terminal event."""
        monitor_id = self.monitor_id
        final_reasoning, final_visible = self.extractor.finish()
        if final_reasoning:
            # Held-back markers can make this the FIRST output of all.
            api_monitor.mark_first_token(monitor_id)
            yield from self._reasoning_text_events(final_reasoning)
        # Heal held residue (an unclosed tool block) before the trailing text, keeping healer order.
        healer = self.healer
        if healer is not None:
            events = (healer.feed(final_visible) if final_visible else []) + healer.finalize(
                promote = self.stream_finish_reason != "length"
            )
            final_visible = ""
            if events:
                # Same as the in-loop stamp: this is where the client first sees
                # the promoted call, and the item only closes several yields later.
                api_monitor.mark_first_token(monitor_id)
            yield from self._healed_event_sse(events)
        if final_visible:
            yield from self._visible_text_events(final_visible)

        # Healing changes a natural stop into tool_calls, but it must not erase
        # an authoritative truncation or failure reason from the upstream model.
        if healer is not None and healer.healed and self.stream_finish_reason in (None, "stop"):
            self.stream_finish_reason = "tool_calls"

        incomplete_reason = _responses_incomplete_reason(self.stream_finish_reason)
        truncated = incomplete_reason is not None
        active_item_status = "incomplete" if truncated else "completed"

        close_items: list[tuple[int, str, dict[str, Any]]] = []
        if self.reasoning_state["opened"]:
            close_items.append(
                (self.reasoning_state["output_index"], "reasoning", self.reasoning_state)
            )
        if self.message_state["opened"]:
            close_items.append((self.message_state["output_index"], "message", self.message_state))
        close_items.extend((st["output_index"], "tool", st) for st in self.tool_call_state.values())

        full_reasoning = self.full_reasoning
        for _, kind, st in sorted(close_items, key = lambda item: item[0]):
            if kind == "reasoning":
                yield self.sse(
                    "response.reasoning_text.done",
                    {
                        "type": "response.reasoning_text.done",
                        "item_id": st["item_id"],
                        "output_index": st["output_index"],
                        "content_index": 0,
                        "text": full_reasoning,
                    },
                )
                yield self.sse(
                    "response.content_part.done",
                    {
                        "type": "response.content_part.done",
                        "item_id": st["item_id"],
                        "output_index": st["output_index"],
                        "content_index": 0,
                        "part": {"type": "reasoning_text", "text": full_reasoning},
                    },
                )
                yield self.sse(
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "output_index": st["output_index"],
                        "item": {
                            "type": "reasoning",
                            "id": st["item_id"],
                            "status": active_item_status,
                            "summary": [],
                            "content": [{"type": "reasoning_text", "text": full_reasoning}],
                        },
                    },
                )
                continue

            if kind == "message":
                # Items closed mid-stream already emitted their done events: this one's text only.
                _msg_text = st["text"]
                yield self.sse(
                    "response.output_text.done",
                    {
                        "type": "response.output_text.done",
                        "item_id": st["item_id"],
                        "output_index": st["output_index"],
                        "content_index": 0,
                        "text": _msg_text,
                    },
                )
                yield self.sse(
                    "response.content_part.done",
                    {
                        "type": "response.content_part.done",
                        "item_id": st["item_id"],
                        "output_index": st["output_index"],
                        "content_index": 0,
                        "part": {"type": "output_text", "text": _msg_text, "annotations": []},
                    },
                )
                yield self.sse(
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "output_index": st["output_index"],
                        "item": {
                            "type": "message",
                            "id": st["item_id"],
                            "status": active_item_status,
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": _msg_text, "annotations": []}
                            ],
                        },
                    },
                )
                continue

            if st["name"] in self.custom_tool_names:
                if not st["call_id"]:
                    st["call_id"] = f"call_{uuid.uuid4().hex[:12]}"
                custom_input = _responses_custom_tool_input(st["arguments"])
                item_done = {
                    "type": "response.output_item.done",
                    "output_index": st["output_index"],
                    "item": {
                        "type": "custom_tool_call",
                        "status": active_item_status,
                        "call_id": st["call_id"],
                        "name": st["name"],
                        "input": custom_input,
                    },
                }
                api_monitor.append_reply(monitor_id, _monitor_call_text(st["name"], custom_input))
                yield self.sse("response.output_item.done", item_done)
                continue

            # id/name never arrived (malformed upstream): synthesise a coherent frame sequence.
            if not st["opened"]:
                if not st["call_id"]:
                    st["call_id"] = f"call_{uuid.uuid4().hex[:12]}"
                item_added = {
                    "type": "response.output_item.added",
                    "output_index": st["output_index"],
                    "item": {
                        "type": "function_call",
                        "id": st["item_id"],
                        "status": "in_progress",
                        "call_id": st["call_id"],
                        **_responses_function_call_name(st["name"], self.namespaced_tool_names),
                        "arguments": "",
                    },
                }
                yield self.sse("response.output_item.added", item_added)
                if st["arguments"]:
                    yield self.sse(
                        "response.function_call_arguments.delta",
                        {
                            "type": "response.function_call_arguments.delta",
                            "item_id": st["item_id"],
                            "output_index": st["output_index"],
                            "delta": st["arguments"],
                        },
                    )
                st["opened"] = True

            args_done = {
                "type": "response.function_call_arguments.done",
                "item_id": st["item_id"],
                "output_index": st["output_index"],
                **_responses_function_call_name(st["name"], self.namespaced_tool_names),
                "arguments": st["arguments"],
            }
            yield self.sse("response.function_call_arguments.done", args_done)

            item_done = {
                "type": "response.output_item.done",
                "output_index": st["output_index"],
                "item": {
                    "type": "function_call",
                    "id": st["item_id"],
                    "status": active_item_status,
                    "call_id": st["call_id"],
                    **_responses_function_call_name(st["name"], self.namespaced_tool_names),
                    "arguments": st["arguments"],
                },
            }
            api_monitor.append_reply(monitor_id, _monitor_call_text(st["name"], st["arguments"]))
            yield self.sse("response.output_item.done", item_done)

        total_tokens = self.input_tokens + self.output_tokens
        terminal_event = "response.incomplete" if truncated else "response.completed"
        terminal_response = {
            "type": terminal_event,
            "response": {
                "id": self.resp_id,
                "object": "response",
                "created_at": self.created_at,
                "status": "incomplete" if truncated else "completed",
                "incomplete_details": ({"reason": incomplete_reason} if truncated else None),
                "model": self.model,
                "output": self._snapshot_output(active_item_status),
                "usage": {
                    "input_tokens": self.input_tokens,
                    "output_tokens": self.output_tokens,
                    "total_tokens": total_tokens,
                    **(
                        {}
                        if self.cached_input is None
                        else {"input_tokens_details": {"cached_tokens": self.cached_input}}
                    ),
                },
            },
        }
        if self.stream_finish_reason:
            api_monitor.set_perf(monitor_id, stop_reason = self.stream_finish_reason)
        api_monitor.finish(monitor_id)
        yield self.sse(terminal_event, terminal_response)


@contextmanager
def _delegated_request_state(request, **values):
    """Set ``request.state`` attributes around a call into another handler, then restore them."""
    state = getattr(request, "state", None)
    if state is None:
        state = type("_RequestState", (), {})()
        try:
            setattr(request, "state", state)
        except Exception:
            state = None
    missing = object()
    previous = {}
    if state is not None:
        previous = {name: getattr(state, name, missing) for name in values}
        for name, value in values.items():
            setattr(state, name, value)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is missing:
                delattr(state, name)
            else:
                setattr(state, name, value)


class _InProcessChatStream:
    """``openai_chat_completions`` on an in-process model as the inner stream of a compat route.

    The caller owns the API monitor, so the inner one is suppressed and asked for usage. The
    inner run polls ``cancel_event``, and a cancelled run ends like a finished one, so
    ``cancelled`` is how the caller tells them apart.
    """

    def __init__(self, response, cancel_event: threading.Event) -> None:
        self._iterator = response.body_iterator
        self._unstarted_cleanup = getattr(response, "_unstarted_cleanup", None)
        self._started = False
        self.cancel_event = cancel_event

    @classmethod
    async def open(
        cls,
        chat_req: ChatCompletionRequest,
        request,
        current_subject,
        cancel_event: Optional[threading.Event] = None,
        tool_names = None,
    ):
        """``tool_names``: the caller's server-tool selection, run with chat's tool-loop frames."""
        chat_req.stream = True
        chat_req.stream_options = {"include_usage": True}
        cancel_event = cancel_event or threading.Event()
        with (
            _delegated_request_state(
                request,
                skip_api_monitor = True,
                generation_cancel_event = cancel_event,
                # Only a server-tool caller relays chat's control frames; elsewhere an approval
                # prompt would be lost, so the client's opt-in is hidden.
                ui_stream_events = tool_names is not None,
            ),
            _delegated_tool_selection(tool_names),
        ):
            response = await openai_chat_completions(chat_req, request, current_subject)
        if getattr(response, "body_iterator", None) is None:
            raise HTTPException(
                status_code = 400, detail = "The loaded model does not produce a text stream."
            )
        return cls(response, cancel_event)

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    async def chunks(self):
        """Each chat chunk as a dict, or ``_LLAMA_STREAM_KEEPALIVE`` for a stall keepalive."""
        self._started = True
        lines = iter_sse_lines(self._iterator)
        try:
            async for line in lines:
                if line.startswith(":"):
                    yield _LLAMA_STREAM_KEEPALIVE
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:]
                if data.startswith(" "):
                    data = data[1:]
                if data.strip() == "[DONE]":
                    return
                try:
                    yield json.loads(data)
                except json.JSONDecodeError:
                    continue
        finally:
            await lines.aclose()

    async def next_chunk(self, chunks):
        """The next of ``chunks``, or None at its end, a Stop the source raised included."""
        try:
            return await chunks.__anext__()
        except StopAsyncIteration:
            return None
        except asyncio.CancelledError:
            # The managed engine tool path turns its own Stop into CancelledError; that ends
            # the stream like any stopped run, and only the consumer's cancellation propagates.
            # Task.cancelling is 3.11+; without it every cancellation is treated as the consumer's.
            cancelling = getattr(asyncio.current_task(), "cancelling", None)
            if self.cancelled and cancelling is not None and not cancelling():
                return None
            raise

    async def close(self, *, cancelled: bool) -> None:
        if self._started:
            await _close_openai_admitted_stream_iterator(self._iterator, cancelled = cancelled)
        else:
            # Its tracker was entered before it returned, and only this hook exits it.
            await _release_unstarted_anthropic_stream(self._iterator, self._unstarted_cleanup)


async def _responses_in_process_stream(
    payload: ResponsesRequest,
    chat_req: ChatCompletionRequest,
    request: Request,
    monitor_id: Optional[str],
    current_subject: Optional[str],
    resp_id: str,
    created_at: int,
):
    """Stream /v1/responses from an in-process model (MLX, transformers) through chat."""
    from core.inference.llama_keepwarm import mark_response_failed

    # Registered by the chat handler's tracker, so a cancel by response id, thread or run
    # reaches the run just as it does on llama-server.
    chat_req.cancel_id = resp_id
    chat_req.generation_run_id = getattr(payload, "generation_run_id", None)
    source = await _InProcessChatStream.open(chat_req, request, current_subject)
    try:
        backend = await asyncio.to_thread(get_inference_backend)
        translator = _ResponsesStreamTranslator(
            payload = payload,
            chat_req = chat_req,
            request = request,
            monitor_id = monitor_id,
            resp_id = resp_id,
            created_at = created_at,
            model = _orchestrator_public_model_id(backend) or payload.model,
            context_length = _monitor_context_length(),
            parse_think_markers = _responses_should_parse_think_markers(
                chat_req, get_llama_cpp_backend()
            ),
            # Chat already healed text-form tool calls.
            healer = None,
        )
    except BaseException:
        await source.close(cancelled = False)
        raise

    async def event_generator():
        chunks = source.chunks()
        cancelled = False
        try:
            yield translator.created()
            while (chunk := await source.next_chunk(chunks)) is not None:
                if chunk is _LLAMA_STREAM_KEEPALIVE:
                    yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                    continue
                for event in translator.feed(chunk):
                    yield event
                if translator.terminated:
                    return
            if source.cancelled:
                mark_response_failed(getattr(request, "scope", None))
                api_monitor.finish(monitor_id, "cancelled")
                return
            for event in translator.finish():
                yield event
        except asyncio.CancelledError:
            cancelled = True
            source.cancel_event.set()
            api_monitor.finish(monitor_id, "cancelled")
            raise
        except Exception as e:
            if source.cancelled:
                mark_response_failed(getattr(request, "scope", None))
                api_monitor.finish(monitor_id, "cancelled")
                return
            logger.error("responses stream error: %s", e)
            api_monitor.fail(monitor_id, _friendly_error(e))
            yield translator.failed(e)
        finally:
            await chunks.aclose()
            await source.close(cancelled = cancelled)

    async def _unstarted_cleanup() -> None:
        api_monitor.finish(monitor_id, "cancelled")
        await source.close(cancelled = False)

    return _sse_streaming_response(
        event_generator(), unstarted_cleanup = _unstarted_cleanup, monitor_id = monitor_id
    )


async def _sse_data_lines(chunks):
    # This wrapper owns closing chunks; iter_sse_lines does not.
    lines = iter_sse_lines(chunks)
    try:
        async for line in lines:
            yield line
    finally:
        try:
            await lines.aclose()
        finally:
            await chunks.aclose()


async def _responses_stream(
    payload: ResponsesRequest,
    messages: list[ChatMessage],
    request: Request,
    monitor_id: Optional[str] = None,
    current_subject: Optional[str] = None,
    connection: Optional[tuple[str, str]] = None,
):
    """Handle a streaming Responses API call, emitting named SSE events.

    For GGUF models the request goes directly to llama-server's
    ``/v1/chat/completions`` from inside the StreamingResponse child task -- one
    httpx lifecycle, one async generator. Wrapping the existing
    ``openai_chat_completions`` pass-through (which has its own httpx lifecycle)
    stacks two generators: Python 3.13 + httpcore 1.0.x then loses the
    close-propagation chain on the innermost ``HTTP11ConnectionByteStream`` at
    asyncgen finalisation, tripping "Attempted to exit cancel scope in a
    different task" / "async generator ignored GeneratorExit". The direct path
    avoids that. Non-GGUF falls back to the wrapper (which doesn't use httpx, so
    the issue doesn't apply).
    """
    from core.inference.llama_keepwarm import mark_response_failed

    resp_id = f"resp_{uuid.uuid4().hex[:12]}"
    created_at = int(time.time())

    chat_req = _build_chat_request(payload, messages, stream = True)

    llama_backend = get_llama_cpp_backend()
    orchestrator = _peek_inference_backend()
    entry = (getattr(orchestrator, "models", None) or {}).get(
        getattr(orchestrator, "active_model_name", None)
    )
    upstream = None
    if connection is not None:
        # A Connection model: the chat proxy serves it and the converter below relays its stream.
        chat_req.provider_id, chat_req.external_model = connection
        _restore_connection_tool_extras(current_subject, chat_req.messages)
        chat_req.stream_options = {"include_usage": True}
        request.state.skip_api_monitor = True
        upstream = await produce_openai_chat_completions(
            chat_req, request, current_subject, cancel_on_disconnect = True
        )
        if not isinstance(upstream, StreamingResponse):
            return upstream
        body = {
            "tools": chat_req.tools,
            "tool_choice": chat_req.tool_choice,
            "response_format": chat_req.response_format,
        }
        cancel_event = threading.Event()
    # An NPU model streams through a provider proxy that keeps its own cancel event, and chat
    # answers a TTS model with a finished clip rather than a text stream.
    elif (
        not llama_backend.is_loaded
        and isinstance(entry, dict)
        and not (entry.get("is_audio") and entry.get("audio_type") != "whisper")
    ):
        return await _responses_in_process_stream(
            payload, chat_req, request, monitor_id, current_subject, resp_id, created_at
        )
    elif not llama_backend.is_loaded:
        _status, _detail = await _no_model_loaded_error(
            "Streaming /v1/responses requires a GGUF model loaded via llama-server or an "
            "in-process model. Use non-streaming /v1/responses or /v1/chat/completions.",
            _switch_model_for_payload(payload),
            request,
            status = 400,
        )
        raise HTTPException(status_code = _status, detail = _detail)

    if upstream is None:
        # Direct pass-through bypasses the openai_chat_completions tool-image note and image gate.
        if not llama_backend.is_vision:
            _omit_tool_images(chat_req.messages)
            if _messages_have_image(chat_req.messages):
                raise HTTPException(
                    status_code = 400,
                    detail = "Image provided but current GGUF model does not support vision.",
                )

        # Same bypass, same reason as the image gate: without this the non-streaming half of this
        # very route folds a Studio tool thread and answers while the streaming half still ships
        # role="tool" to a template that cannot render it, so one thread's replies depend on which
        # half the client called.
        if _folds_studio_tool_history(chat_req, llama_backend):
            chat_req.messages = _folded_studio_tool_messages(chat_req.messages)

        # Facts only: this passthrough has no tool loop to offer update_memory.
        from core.chat_memory import apply_to_request

        apply_to_request(chat_req, llama_backend.context_length)

        # Streaming /v1/responses builds the passthrough body directly (bypassing
        # openai_chat_completions), so apply recommended sampling here too.
        _fill_recommended_sampling_openai(
            chat_req,
            getattr(llama_backend, "model_identifier", None),
            thinking = _sampling_thinking_mode(llama_backend, chat_req),
        )
        body = await _build_openai_passthrough_body_async(
            chat_req, backend_ctx = llama_backend.context_length, llama_backend = llama_backend
        )
        body["stream_options"] = {"include_usage": True}
        # The stream's own disconnect event, shared with the cancel/active-generation registries:
        # this path decodes on llama-server, so a non-forced /unload must see it and refuse instead
        # of tearing the server down mid-response. Entered inside the body generator below, so a
        # response whose body never starts leaves nothing behind.
        cancel_event = threading.Event()
        _tracker = _TrackedCancel.for_payload(cancel_event, payload, resp_id)
        try:
            reservation, admission_config, body = await _reserve_counted_gguf_passthrough(
                request = request,
                llama_backend = llama_backend,
                # chat_req, not payload: a ResponsesRequest carries `input` and
                # `max_output_tokens`, so the estimator found no `messages` and fell back to
                # one equal cache share no matter how large the request really was.
                payload = chat_req,
                body = body,
            )
        except LlamaAdmissionQueueFull as exc:
            _llama_admission_log(
                "queue-full",
                snapshot = exc.snapshot,
                request = request,
                mode = "responses_stream",
                completion_id = resp_id,
                level = "warning",
            )
            api_monitor.fail(monitor_id, str(exc))
            raise _openai_admission_http_exception(exc, status_code = 429)

    def _responses_admission_failed_sse(exc: Exception, *, code: str) -> str:
        # In-band after the 200 headers: flag failed so the middleware does not claim the model.
        mark_response_failed(getattr(request, "scope", None))
        return (
            "event: response.failed\n"
            "data: "
            + json.dumps(
                {
                    "type": "response.failed",
                    "sequence_number": 0,
                    "response": {
                        "id": resp_id,
                        "object": "response",
                        "created_at": created_at,
                        "status": "failed",
                        "model": _llama_public_model_id(llama_backend, payload.model)
                        or payload.model,
                        "output": [],
                        "usage": {
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "total_tokens": 0,
                        },
                        "error": {
                            "code": code,
                            "message": str(exc),
                        },
                    },
                }
            )
            + "\n\n"
        )

    async def event_generator():
        # Clean public id for every response envelope. Prefer the loaded model's
        # id so the stream agrees with /v1/models, chat/completions and the
        # non-streaming twin; fall back to a sanitized payload.model (a legacy
        # raw .gguf path is stripped, never echoed back). Use the advertised-id
        # helper, not the raw identifier: after an auto-switch to a cached HF GGUF
        # the identifier is the snapshot path while the repo id lives in
        # _openai_advertised_id, so the raw form would stream a snapshot basename.
        _clean_model = payload.model
        if upstream is None:
            _clean_model = _llama_public_model_id(llama_backend, payload.model) or payload.model
        _allowed_tools = heal_gate(
            getattr(chat_req, "auto_heal_tool_calls", None),
            body.get("tools"),
            body.get("tool_choice"),
            response_format = body.get("response_format"),
        )
        translator = _ResponsesStreamTranslator(
            payload = payload,
            chat_req = chat_req,
            request = request,
            monitor_id = monitor_id,
            resp_id = resp_id,
            created_at = created_at,
            model = _clean_model,
            context_length = None if upstream is not None else llama_backend.context_length,
            # A Connection's native thinking arrives as a leading <think> block even when thinking is on
            # by default; only that block is read, so a literal tag later in the answer stays text.
            parse_think_markers = (upstream is not None and chat_req.enable_thinking is not False)
            or (
                upstream is None and _responses_should_parse_think_markers(chat_req, llama_backend)
            ),
            connection = upstream is not None,
            healer = (
                StreamToolCallHealer(_allowed_tools, body.get("tools")) if _allowed_tools else None
            ),
        )
        _sse = translator.sse

        yield translator.created()

        # ── Direct httpx lifecycle to llama-server ──
        # Full same-task open + close, same pattern as
        # _openai_passthrough_stream and _anthropic_passthrough_stream: no
        # `async with`, explicit aclose of lines_iter BEFORE resp / client so
        # the innermost httpcore byte stream is finalised in this task (not via
        # the asyncgen GC in a sibling task).
        client = None
        resp = None
        lines_iter = None
        items_iter = None
        disconnect_watcher = None
        # Tracked per-run event: a client disconnect and a forced reload both land here.
        disconnect_event = cancel_event
        try:
            if upstream is not None:
                items_iter = _sse_data_lines(
                    _relay_recording_tool_extras(upstream.body_iterator, current_subject)
                )
            else:
                client = _llama_stream_client()
                llama_upstream = _LlamaUpstream(llama_backend, "/v1/chat/completions")
                try:
                    # Same event the loop below polls: prefill can run for the whole first-token window,
                    # and only the send watcher can end it early.
                    async with aclosing(
                        llama_upstream.stream_response(client, body, disconnect_event, request)
                    ) as opening:
                        async for opened in opening:
                            if opened is _LLAMA_STREAM_KEEPALIVE:
                                yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                            else:
                                resp = opened
                    first_token_deadline = llama_upstream.first_token_deadline
                    if resp is None:
                        api_monitor.finish(monitor_id, "cancelled")
                        return
                except httpx.RequestError as e:
                    logger.error("responses stream: upstream unreachable: %s", e)
                    api_monitor.fail(monitor_id, _friendly_error(e))
                    # 200 headers already flushed; this is an in-band failure, so the
                    # middleware must not claim a preview-owned model for it.
                    mark_response_failed(getattr(request, "scope", None))
                    yield _sse(
                        "response.failed",
                        {
                            "type": "response.failed",
                            "response": {
                                "id": resp_id,
                                "object": "response",
                                "created_at": created_at,
                                "status": "failed",
                                "model": _clean_model,
                                "output": [],
                                "error": {"code": "server_error", "message": _friendly_error(e)},
                            },
                        },
                    )
                    return

                if resp.status_code != 200:
                    err_bytes = await resp.aread()
                    err_text = err_bytes.decode("utf-8", errors = "replace")
                    logger.error(
                        "responses stream upstream error: status=%s body=%s",
                        resp.status_code,
                        err_text[:500],
                    )
                    api_monitor.fail(monitor_id, err_text[:500])
                    # 200 headers already flushed; an upstream non-200 is an in-band
                    # failure, so the middleware must not claim a preview-owned model.
                    mark_response_failed(getattr(request, "scope", None))
                    yield _sse(
                        "response.failed",
                        {
                            "type": "response.failed",
                            "response": {
                                "id": resp_id,
                                "object": "response",
                                "created_at": created_at,
                                "status": "failed",
                                "model": _clean_model,
                                "output": [],
                                "error": {
                                    "code": _responses_error_code(RuntimeError(err_text)),
                                    "message": _friendly_upstream_error(err_text[:500]),
                                },
                            },
                        },
                    )
                    return

                lines_iter = aiter_sse_lines(resp)
                disconnect_watcher = asyncio.create_task(
                    _await_disconnect_then_close(request, resp, disconnect_event)
                )
                items_iter = _aiter_llama_stream_items(
                    lines_iter,
                    cancel_event = disconnect_event,
                    request = request,
                    first_token_deadline = first_token_deadline,
                    response = resp,
                    keepalive_interval_s = _openai_passthrough_stream_keepalive_interval(),
                )
            async for raw_line in items_iter:
                if raw_line is _LLAMA_STREAM_KEEPALIVE:
                    yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                    continue
                if not raw_line:
                    continue
                if not raw_line.startswith("data:"):
                    continue
                data_str = raw_line[5:]
                if data_str.strip() == "[DONE]":
                    break
                try:
                    chunk_data = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk_data, dict):
                    continue
                for event in translator.feed(chunk_data):
                    yield event
                if translator.terminated:
                    return
        except asyncio.CancelledError:
            disconnect_event.set()
            api_monitor.finish(monitor_id, "cancelled")
            raise
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.CloseError) as e:
            if not disconnect_event.is_set():
                logger.error("responses stream error: %s", e)
                api_monitor.fail(monitor_id, _friendly_error(e))
                yield translator.failed(e)
                return
        except Exception as e:
            if disconnect_event.is_set():
                mark_response_failed(getattr(request, "scope", None))
                api_monitor.finish(monitor_id, "cancelled")
                return
            logger.error("responses stream error: %s", e)
            api_monitor.fail(monitor_id, _friendly_error(e))
            yield translator.failed(e)
            return
        finally:
            await _aclose_stream_resources(
                watchers = (disconnect_watcher,),
                items = items_iter,
                iterator = lines_iter,
                resp = resp,
                client = client,
            )

        if disconnect_event.is_set():
            # Disconnect after headers is a cancellation: flag failed so preview ownership is kept.
            mark_response_failed(getattr(request, "scope", None))
            api_monitor.finish(monitor_id, "cancelled")
            return

        for event in translator.finish():
            yield event

    if upstream is not None:
        return _sse_streaming_response(event_generator(), monitor_id = monitor_id)

    async def admitted_event_generator():
        # Registered for the body's whole lifetime (admission wait included) so /load and /unload count
        # it; __exit__ runs in the finally below.
        _tracker.__enter__()
        lease = reservation.lease_nowait()
        admission_wait_started_at = None
        stream_started = False
        stream_cancelled = False
        iterator = None
        try:
            if lease is None:
                admission_wait_started_at = time.monotonic()
                _llama_admission_log(
                    "queued",
                    reservation,
                    request = request,
                    mode = "responses_stream",
                    completion_id = resp_id,
                    level = "debug",
                )
                # Use the tracked event so a forced swap's cancel_all() reaches this run while still queued.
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
                    _llama_admission_log(
                        "granted-after-wait",
                        reservation,
                        request = request,
                        mode = "responses_stream",
                        wait_started_at = admission_wait_started_at,
                        completion_id = resp_id,
                        level = "debug",
                    )
                    break
            if lease is None:
                return
            await _raise_if_openai_admission_cancelled(
                reservation,
                request = request,
                cancel_event = cancel_event,
            )
            iterator = event_generator()
            stream_started = True
            try:
                async for chunk in iterator:
                    yield chunk
            except asyncio.CancelledError:
                stream_cancelled = True
                api_monitor.finish(monitor_id, "cancelled")
                raise
            finally:
                await _close_openai_admitted_stream_iterator(
                    iterator,
                    cancelled = stream_cancelled,
                )
        except LlamaAdmissionTimeout as exc:
            _llama_admission_log(
                "timeout",
                reservation,
                request = request,
                mode = "responses_stream",
                wait_started_at = admission_wait_started_at,
                completion_id = resp_id,
                level = "warning",
            )
            api_monitor.fail(monitor_id, str(exc))
            yield _responses_admission_failed_sse(exc, code = "server_is_overloaded")
        except LlamaAdmissionCancelled:
            _llama_admission_log(
                "cancelled-before-upstream",
                reservation,
                request = request,
                mode = "responses_stream",
                wait_started_at = admission_wait_started_at,
                completion_id = resp_id,
                level = "debug",
            )
            api_monitor.finish(monitor_id, "cancelled")
            return
        except asyncio.CancelledError:
            api_monitor.finish(monitor_id, "cancelled")
            raise
        finally:
            if lease is not None:
                lease.release()
            if not stream_started:
                api_monitor.finish(monitor_id, "cancelled")
                reservation.cancel()
            _tracker.__exit__(None, None, None)

    async def _responses_admission_unstarted_cleanup() -> None:
        api_monitor.finish(monitor_id, "cancelled")
        reservation.cancel()

    return _sse_streaming_response(
        admitted_event_generator(),
        unstarted_cleanup = _responses_admission_unstarted_cleanup,
        monitor_id = monitor_id,
    )


@router.post("/responses", dependencies = [Depends(_refuse_ignored_alias_load_settings)])
@account_access.gpu_busy_route
async def openai_responses(
    payload: ResponsesRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    """
    OpenAI Responses API endpoint.

    Accepts a Responses-format request, converts it to a ChatCompletionRequest
    internally, and returns a response matching the Responses API schema
    (output array, input_tokens/output_tokens, named SSE events for streaming).
    """
    _admit_tool_access(payload)
    connection = _connection_model_ref(payload.model)
    for history_param in ("previous_response_id", "conversation"):
        if getattr(payload, history_param, None) is not None:
            raise HTTPException(
                status_code = 400,
                detail = openai_error_body(
                    f"'{history_param}' is not supported. Send the full conversation history in 'input'.",
                    status = 400,
                    code = "unsupported_parameter",
                    param = history_param,
                ),
            )
    messages = _normalise_responses_input(payload)
    if not messages:
        raise HTTPException(status_code = 400, detail = "No input provided.")
    # Reject system-only input before the switch, or an invalid request evicts the resident model.
    if not any(m.role not in ("system", "developer") for m in messages):
        raise HTTPException(status_code = 400, detail = "At least one non-system message is required.")
    # Validate function tools before any model load so an invalid request never switches the model; built-in tools with no name are skipped
    for _tool in payload.tools or []:
        if not isinstance(_tool, dict) or _tool.get("type") != "function":
            continue
        _name = _tool.get("name")
        if not isinstance(_name, str) or not _name.strip():
            raise HTTPException(
                status_code = 400,
                detail = openai_error_body(
                    "Invalid 'tools': each function tool must have a 'name'.",
                    status = 400,
                    code = "invalid_value",
                    param = "tools",
                ),
            )
    # Reject a nameless forcing tool_choice before the switch so a malformed request can't evict.
    _tc = payload.tool_choice
    if isinstance(_tc, dict) and _tc.get("type") == "function":
        _tc_name = _tc.get("name")
        if not isinstance(_tc_name, str) or not _tc_name.strip():
            raise HTTPException(
                status_code = 400,
                detail = openai_error_body(
                    "Invalid 'tool_choice': the forced function must have a 'name'.",
                    status = 400,
                    code = "invalid_value",
                    param = "tool_choice",
                ),
            )
    if payload.stream or connection is not None:
        # streaming preflights here; non-streaming delegates its complete preflight to chat.
        if connection is None:
            # Either source may serve the stream, so refuse before loading what chat would refuse.
            _stream_chat_req = _build_chat_request(payload, messages, stream = True)
            _stream_parts = _extract_content_parts(_stream_chat_req.messages, keep_tool_images = True)
            _responses_has_image = _messages_have_image(messages)
            # A text-only GGUF reads a tool result's image as a note, as in chat.
            _tool_images_only = _responses_has_image and not _messages_have_image(
                m for m in messages if m.role != "tool"
            )
            from utils.hardware import DeviceType, get_device

            _stream_needs_grammar = (
                get_device() != DeviceType.MLX
                and _response_format_constrains_decoding(_stream_chat_req)
                and (
                    _explicit_studio_tool_loop_requested(_stream_chat_req)
                    or not _tools_outrank_response_format(_stream_chat_req, _stream_chat_req.tools)
                )
            )
            await _maybe_auto_switch_model(
                _switch_model_for_payload(payload),
                request,
                current_subject,
                require_vision = _responses_has_image,
                claim_resident = False,
                image_preflight = (
                    _chat_image_preflight(_stream_chat_req, _stream_parts[2])
                    if _responses_has_image
                    else None
                ),
                tool_images_only = _tool_images_only,
                # Off an MLX host a non-GGUF target is transformers, which has no grammar engine.
                gguf_only = _stream_needs_grammar,
                gguf_only_reason = (
                    "response_format needs a grammar engine, and the transformers backend has none; "
                    "load an MLX or GGUF model to use it."
                )
                if _stream_needs_grammar
                else None,
            )
        monitor_id = None
        if not getattr(request.state, "skip_api_monitor", False):
            monitor_id = api_monitor.start(
                endpoint = request.url.path,
                via_api_key = _request_used_api_key(request),
                method = request.method,
                model = payload.model,
                prompt = _monitor_prompt_from_messages(messages),
                context_length = None if connection else _monitor_context_length(),
                subject = current_subject,
            )
        try:
            response = await _responses_stream(
                payload, messages, request, monitor_id, current_subject, connection
            )
        except asyncio.CancelledError:
            # Before the stream exists, nothing else finishes the entry.
            api_monitor.finish(monitor_id, "cancelled")
            raise
        except HTTPException as exc:
            detail = exc.detail
            if not isinstance(detail, str):
                detail = json.dumps(detail, default = str)
            api_monitor.fail(monitor_id, detail)
            raise
        except Exception as exc:
            api_monitor.fail(monitor_id, _friendly_error(exc))
            raise
        if payload.stream or not isinstance(response, StreamingResponse):
            return response
        # A Connection streams whatever the client asked for; answer from the terminal event.
        return await _responses_from_stream(response, payload)
    return await _responses_non_streaming(payload, messages, request, current_subject)


async def _responses_from_stream(response: StreamingResponse, payload: ResponsesRequest):
    terminal = None
    async for line in _sse_data_lines(response.body_iterator):
        if line.startswith("data:"):
            try:
                event = json.loads(line[5:])
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") in (
                "response.completed",
                "response.incomplete",
                "response.failed",
            ):
                terminal = event["response"]
    if terminal is None or terminal["status"] == "failed":
        error = (terminal or {}).get("error") or {}
        raise HTTPException(
            status_code = 429 if error.get("code") == "rate_limit_exceeded" else 502,
            detail = error.get("message") or "The connection failed.",
        )
    terminal.update(
        temperature = payload.temperature,
        top_p = payload.top_p,
        max_output_tokens = payload.max_output_tokens,
        instructions = payload.instructions,
    )
    return JSONResponse(terminal)


# =====================================================================

# Anthropic-Compatible Messages API  (/messages → /v1/messages)
# =====================================================================


_STUDIO_ANTHROPIC_TOOL_ALIASES = {
    "web_search": "web_search",
    "web_search_20250305": "web_search",
    "web_search_20260209": "web_search",
    "web_search_20260318": "web_search",
    "web_fetch": "web_search",
    "web_fetch_20250910": "web_search",
    "web_fetch_20260209": "web_search",
    "web_fetch_20260309": "web_search",
    "web_fetch_20260318": "web_search",
    "python": "python",
    "terminal": "terminal",
    "read_skill": "read_skill",
}
# Server tools that never need a confirmation prompt (read-only / non code-
# executing; mirrors the unconditional-safe names in is_potentially_unsafe_tool_call).
# Any other selected tool (terminal, python, render_html) can require the gate
# this channel has no way to present, so an omitted permission_mode ("ask") only
# asks then. render_html is excluded because a networked canvas prompts in auto,
# and this channel invokes the loop without confirm; auto/ask reject, off/full run.
from core.inference.media_chat_tools import MEDIA_CHAT_TOOLS as _MEDIA_CHAT_TOOLS

# The media tools are always-safe too, though this channel never selects them (ALL_TOOLS only).
_ANTHROPIC_UNPROMPTED_SAFE_TOOLS = (
    frozenset(
        {"web_search", "search_knowledge_base", "search_conversation", "read_skill", "view_image"}
    )
    | _MEDIA_CHAT_TOOLS
)


def _anthropic_selects_server_tools(
    payload, requested_studio_tools: set[str], has_client_tool: bool
) -> bool:
    """Process-wide --enable-tools is only a default: only enable_tools, mcp_enabled or a server tool selects tools; --disable-tools or enable_tools false vetoes"""
    if has_client_tool or _effective_enable_tools(payload) is False:
        return False
    # enable_tools only, not mcp_enabled: nothing here loads MCP schemas.
    return payload.enable_tools is True or bool(requested_studio_tools)


def _guard_anthropic_client_tool_catalog(
    openai_client_tools, openai_tool_choice, server_tools, llama_backend
) -> None:
    """Rejects a live client tool catalogue the template would drop, not replayed history alone; the token counter shares this so counts match"""
    if server_tools or not openai_client_tools or openai_tool_choice == "none":
        return
    if getattr(llama_backend, "supports_tool_passthrough", llama_backend.supports_tools):
        return
    raise HTTPException(
        status_code = 400,
        detail = anthropic_error_body(
            "Client-supplied tools require a GGUF chat template with tool-call support; "
            "the current model/template does not advertise tools.",
            status = 400,
            err_type = "invalid_request_error",
        ),
    )


def _anthropic_client_tools_for_turn(openai_client_tools, openai_tool_choice, openai_messages):
    """Withdraw a disabled catalog unless replayed history still needs its schemas."""
    if openai_tool_choice == "none" and not _has_openai_tool_history(openai_messages):
        return []
    return openai_client_tools


def _anthropic_requested_studio_tools(tools: Optional[list]) -> set[str]:
    requested: set[str] = set()
    for tool in tools or []:
        td = tool if isinstance(tool, dict) else tool.model_dump()
        if td.get("input_schema") is not None or anthropic_schema_client_tool_kind(td) is not None:
            continue
        # Dispatch server tools by `type` only, or a client tool named `python` flips to server execution.
        type_ = td.get("type")
        if isinstance(type_, str) and type_ in _STUDIO_ANTHROPIC_TOOL_ALIASES:
            requested.add(_STUDIO_ANTHROPIC_TOOL_ALIASES[type_])
    return requested


def _anthropic_domain_entry(entry):
    # Anthropic accepts an optional path ("example.com/blog", "example.com/*"); Studio limits by domain.
    if isinstance(entry, str) and "://" not in entry:
        return entry.split("/", 1)[0]
    return entry


def _anthropic_website_policy(tools: Optional[list]) -> Optional[dict]:
    from core.inference.web_access_policy import normalize_website_policy

    policy = {"allowedDomains": [], "blockedDomains": []}
    try:
        for tool in tools or []:
            td = tool if isinstance(tool, dict) else tool.model_dump()
            if _STUDIO_ANTHROPIC_TOOL_ALIASES.get(td.get("type")) != "web_search":
                continue
            declared = {}
            for key, field in (
                ("allowedDomains", "allowed_domains"),
                ("blockedDomains", "blocked_domains"),
            ):
                entries = td.get(field)
                if entries is None:
                    entries = []
                elif isinstance(entries, list):
                    entries = [_anthropic_domain_entry(entry) for entry in entries]
                declared[key] = entries
            declared = normalize_website_policy(declared)
            for key in policy:
                policy[key] += declared[key]
        policy = normalize_website_policy(policy)
    except ValueError as exc:
        raise HTTPException(
            status_code = 400,
            detail = anthropic_error_body(str(exc), status = 400, err_type = "invalid_request_error"),
        )
    return policy if policy["allowedDomains"] or policy["blockedDomains"] else None


def _select_anthropic_server_tools(
    all_tools: list[dict],
    requested_studio_tools: set[str],
    enabled_tools: Optional[list[str]],
    *,
    supports_vision: bool = True,
) -> list[dict]:
    """Select Unsloth tools requested through Anthropic tools and extensions."""
    available = [
        tool
        for tool in all_tools
        if (supports_vision or tool["function"]["name"] != "view_image")
        and _check_page_offered(tool)
    ]
    if _enabled_agent_skills():
        from core.inference.tools import READ_SKILL_TOOL
        available.append(READ_SKILL_TOOL)
    if not requested_studio_tools and enabled_tools is None:
        return available

    selected_names = set(requested_studio_tools)
    if enabled_tools is not None:
        selected_names.update(enabled_tools)

    return [tool for tool in available if tool["function"]["name"] in selected_names]


def _pil_to_png_b64(img) -> str:
    buf = io.BytesIO()
    # Composited, not merely converted: convert("RGB") keeps whatever colour sits
    # under the alpha, so a transparent attachment whose background was never painted
    # reaches the worker as black -- and its dark text with it.
    _mcp_flattened_rgb(img).save(buf, format = "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _image_bytes_to_png_b64(raw: bytes) -> str:
    """Convert image bytes to base64 PNG for formats llama-server cannot decode."""
    from PIL import Image

    img = _mcp_flattened_rgb(Image.open(io.BytesIO(raw)))
    buf = io.BytesIO()
    img.save(buf, format = "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _stb_reads_jpeg(raw: bytes) -> bool:
    """Accept 8-bit SOF0-SOF2 JPEG frames with one or three components."""
    i = 2
    while i + 4 <= len(raw):
        if raw[i] != 0xFF:
            return False
        marker = raw[i + 1]
        if marker == 0xFF:  # Fill byte before a marker.
            i += 1
            continue
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if marker not in (0xC0, 0xC1, 0xC2) or i + 10 > len(raw):
                return False
            height = int.from_bytes(raw[i + 5 : i + 7], "big")
            width = int.from_bytes(raw[i + 7 : i + 9], "big")
            return raw[i + 4] == 8 and height > 0 and width > 0 and raw[i + 9] in (1, 3)
        if marker in (0xD9, 0xDA):  # EOI or scan data before any frame header.
            return False
        i += 2 + int.from_bytes(raw[i + 2 : i + 4], "big")
    return False


def _stb_reads_png(raw: bytes) -> bool:
    """Accepts PNGs stb_image reads (IEND reached, IDAT complete); inflation capped near IHDR size so a compressed tail cannot cost unbounded CPU and memory"""
    i = len(_PNG_SIGNATURE)
    inflater = zlib.decompressobj()
    budget = 0
    try:
        while i + 12 <= len(raw):
            kind = raw[i + 4 : i + 8]
            end = i + 12 + int.from_bytes(raw[i : i + 4], "big")
            if end > len(raw) or (kind == b"IHDR") != (i == len(_PNG_SIGNATURE)):
                return False
            if kind == b"IHDR":
                if end - i != 25:
                    return False
                width = int.from_bytes(raw[i + 8 : i + 12], "big")
                height = int.from_bytes(raw[i + 12 : i + 16], "big")
                bits = raw[i + 16] * {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(raw[i + 17], 4)
                # Doubled for Adam7, whose pass rows each add a filter byte and padding.
                budget = 2 * height * ((width * bits + 7) // 8 + 1) + 64
            elif kind == b"IEND":
                return inflater.eof
            elif kind == b"IDAT":
                data = raw[i + 8 : end - 4]
                while data and not inflater.eof:
                    budget -= len(inflater.decompress(data, 1 << 20))
                    if budget < 0:
                        return False
                    data = inflater.unconsumed_tail
            elif kind != b"PLTE" and not kind[0] & 0x20:
                return False
            i = end
    except zlib.error:
        pass
    return False


def _llama_image_data_url(raw: bytes) -> str:
    """Keeps PNG and JPEG bytes stb_image reads; other or EXIF-rotated images are re-encoded; Pillow rejects truncated JPEGs stb_image accepts; failures are HTTP 400"""
    from PIL import Image, JpegImagePlugin

    with Image.open(io.BytesIO(raw)) as img:
        img.load()
        upright = exif_upright(img)
        # 16-bit tRNS keys cannot survive the 8-bit scaling, so those pass through as before.
        if img.has_transparency_data and not img.mode.startswith("I;16"):
            # Alpha band only: no RGBA copy of opaque screenshots.
            bands = img.getbands()
            alpha = img.getchannel("A") if "A" in bands else img.convert("RGBA").getchannel("A")
            if alpha.getextrema()[0] < 255:
                del alpha
                buf = io.BytesIO()
                # Reuse this decode: a second one doubles peak memory on large images.
                _mcp_flattened_rgb(upright).save(buf, format = "PNG")
                return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"
    if upright is not img:
        buf = io.BytesIO()
        if raw.startswith(b"\xff\xd8") and _stb_reads_jpeg(raw):
            upright.save(
                buf,
                format = "JPEG",
                # A list: Pillow keeps only dict keys 0..n-1, and some encoders number tables from 1.
                qtables = [img.quantization[key] for key in sorted(img.quantization)],
                subsampling = JpegImagePlugin.get_sampling(img),
            )
            return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"
        _mcp_flattened_rgb(upright).save(buf, format = "PNG")
        return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"
    if raw.startswith(_PNG_SIGNATURE) and _stb_reads_png(raw):
        return f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}"
    if raw.startswith(b"\xff\xd8") and _stb_reads_jpeg(raw):
        return f"data:image/jpeg;base64,{base64.b64encode(raw).decode('ascii')}"
    return f"data:image/png;base64,{_image_bytes_to_png_b64(raw)}"


# Chat history images are sent again on every turn and the result depends only on the payload.
_LLAMA_IMAGE_MEMO: "collections.OrderedDict[bytes, str]" = collections.OrderedDict()
_LLAMA_IMAGE_MEMO_MAX_CHARS = 64 * 1024 * 1024
# Also bound the entry count: a pass-through entry stores only its short prefix.
_LLAMA_IMAGE_MEMO_MAX_ENTRIES = 256
_llama_image_memo_chars = 0
_llama_image_memo_lock = threading.Lock()


def _llama_image_data_url_from_b64(b64data: str) -> str:
    """_llama_image_data_url(base64.b64decode(b64data)), remembering recent successful results; failures raise as before"""
    global _llama_image_memo_chars
    key = _hashlib.sha256(b64data.encode("utf-8", "surrogatepass")).digest()
    with _llama_image_memo_lock:
        kept = _LLAMA_IMAGE_MEMO.get(key)
        if kept is not None:
            _LLAMA_IMAGE_MEMO.move_to_end(key)
    if kept is not None:
        # A bare prefix means the payload passed through unchanged.
        return kept + b64data if kept.endswith(",") else kept
    data_url = _llama_image_data_url(base64.b64decode(b64data))
    prefix = data_url[: len(data_url) - len(b64data)]
    kept = prefix if data_url.endswith(b64data) and prefix.endswith(";base64,") else data_url
    with _llama_image_memo_lock:
        if key not in _LLAMA_IMAGE_MEMO and len(kept) <= _LLAMA_IMAGE_MEMO_MAX_CHARS:
            _LLAMA_IMAGE_MEMO[key] = kept
            _llama_image_memo_chars += len(kept)
            while (
                _llama_image_memo_chars > _LLAMA_IMAGE_MEMO_MAX_CHARS
                or len(_LLAMA_IMAGE_MEMO) > _LLAMA_IMAGE_MEMO_MAX_ENTRIES
            ):
                _, dropped = _LLAMA_IMAGE_MEMO.popitem(last = False)
                _llama_image_memo_chars -= len(dropped)
    return data_url


# Match llama-server's per-image limit and add a per-request budget.
_REMOTE_IMAGE_MAX_BYTES = 10 * 1024 * 1024
_REMOTE_IMAGE_REQUEST_BUDGET_BYTES = 32 * 1024 * 1024
# Bound DNS, connection and redirect work independently of response size.
_REMOTE_IMAGE_MAX_COUNT = 8
# Wall-clock budget shared by every remote image fetch in one request.
_REMOTE_IMAGE_REQUEST_DEADLINE_S = 60.0

# Do not reveal why a caller-selected host could not be fetched.
_REMOTE_IMAGE_FETCH_REFUSAL = (
    "Could not fetch the remote image URL. Send the image as a base64 data URL instead."
)
# Stands in for a remote image in token counts and in the switch preflight's image checks.
_COUNT_IMAGE_PLACEHOLDER = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe"
    "AAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
)


# A bare base64 payload holds neither a colon nor any of these, so a URL cannot pass as one.
_NOT_BASE64 = _re.compile(r"[^A-Za-z0-9+/=_\s-]")
# urlsplit drops these before it reads a scheme, so skip them the same way.
_URL_LEADING_BLANKS = "".join(map(chr, range(0x21)))
# Wider than any real scheme, so the scan stays bounded without missing one.
_MAX_IMAGE_SCHEME_CHARS = 64


def _image_url_scheme(url: str) -> str:
    """Skips leading blanks and reads a bounded window, so a padded scheme cannot pass a URL as base64."""
    head = url.lstrip(_URL_LEADING_BLANKS)[:_MAX_IMAGE_SCHEME_CHARS]
    if ":" not in head and not _NOT_BASE64.search(head):
        return ""
    return head.split(":", 1)[0][:_MAX_VIDEO_SCHEME_CHARS].lower()


def _remote_image_scheme_rejection(scheme: str) -> Optional[tuple[int, str]]:
    """Allow only the HTTPS scheme supported by the pinned fetcher."""
    if scheme == "https":
        return None
    return (
        400,
        f"Unsupported image URL scheme ('{scheme}:'). Send the image over https, "
        "or as a base64 data URL.",
    )


def _placeholder_remote_images_for_count(openai_messages: list[dict]) -> None:
    """Replace remote images before ``/apply-template`` can fetch them."""
    for msg in openai_messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            image_url = part.get("image_url") or {}
            url = image_url.get("url", "")
            if url.startswith("data:"):
                continue
            scheme = _image_url_scheme(url)
            if not scheme:
                continue  # Bare base64 payload, not a URL. Nothing to dial.
            rejection = _remote_image_scheme_rejection(scheme)
            if rejection is not None:
                raise HTTPException(status_code = rejection[0], detail = rejection[1])
            image_url["url"] = _COUNT_IMAGE_PLACEHOLDER


def _remote_images_as_served(messages) -> list[dict]:
    def _fetchable(part) -> bool:
        url = (
            (part.get("image_url") or {}).get("url", "") if part.get("type") == "image_url" else ""
        )
        return _image_url_scheme(url) == "https"

    served = []
    for message in messages or ():
        plain = message if isinstance(message, dict) else message.model_dump(exclude_none = True)
        content = plain.get("content")
        if isinstance(content, list):
            content = [
                {**part, "image_url": {"url": _COUNT_IMAGE_PLACEHOLDER}}
                if _fetchable(part)
                else part
                for part in content
            ]
            plain = {**plain, "content": content}
        served.append(plain)
    return served


def _inline_remote_image_url(
    url: str, scheme: str, budget_bytes: int, deadline: float
) -> tuple[str, int]:
    """Fetch an image safely and return its data URL and decoded size."""
    from core.inference.external_provider import safe_fetch_remote_image_sync

    rejection = _remote_image_scheme_rejection(scheme)
    if rejection is not None:
        raise HTTPException(status_code = rejection[0], detail = rejection[1])
    # Detect the MIME type from the fetched bytes.
    fetched = safe_fetch_remote_image_sync(
        url,
        "image/png",
        max_bytes = min(_REMOTE_IMAGE_MAX_BYTES, budget_bytes),
        deadline = deadline,
        require_image_content_type = False,
    )
    if fetched is None:
        raise HTTPException(status_code = 400, detail = _REMOTE_IMAGE_FETCH_REFUSAL)
    mime, b64 = fetched
    # Convert the encoded length back to the request budget's byte unit.
    return f"data:{mime};base64,{b64}", (len(b64) * 3) // 4


class _RemoteImageFetches:
    """One request's remote image budget: bytes, URL count and a shared deadline."""

    def __init__(self):
        self.remaining_bytes = _REMOTE_IMAGE_REQUEST_BUDGET_BYTES
        self.remaining_fetches = _REMOTE_IMAGE_MAX_COUNT
        self.deadline: Optional[float] = None

    def inline(self, url: str) -> str:
        """Return a remote image as a data URL; llama-server's bare base64 form is returned as is."""
        scheme = _image_url_scheme(url)
        if not scheme:
            return url
        # A zero max_bytes value means no limit to some fetch callers.
        if self.remaining_bytes <= 0 or self.remaining_fetches <= 0:
            raise HTTPException(
                status_code = 400,
                detail = (
                    f"Too many remote image URLs in one request (max {_REMOTE_IMAGE_MAX_COUNT})."
                    if self.remaining_fetches <= 0
                    else _REMOTE_IMAGE_FETCH_REFUSAL
                ),
            )
        self.remaining_fetches -= 1
        if self.deadline is None:
            self.deadline = time.monotonic() + _REMOTE_IMAGE_REQUEST_DEADLINE_S
        data_url, spent = _inline_remote_image_url(url, scheme, self.remaining_bytes, self.deadline)
        self.remaining_bytes -= spent
        return data_url


def _inline_request_remote_images(payload) -> None:
    """Replace a chat request's remote image URLs with fetched data URLs, in place."""
    fetches = _RemoteImageFetches()
    for message in payload.messages:
        if not isinstance(message.content, list):
            continue
        for part in message.content:
            if isinstance(part, ImageContentPart) and not part.image_url.url.startswith("data:"):
                part.image_url.url = fetches.inline(part.image_url.url)


def _served_image_part(messages):
    """The image part _extract_content_parts selects, counting a remote URL as fetched."""
    latest = latest_user = None
    for message in messages:
        if message.role in ("system", "developer") or not isinstance(message.content, list):
            continue
        part = next(
            (
                p
                for p in message.content
                if isinstance(p, ImageContentPart)
                and (
                    p.image_url.url.partition(",")[2]
                    if p.image_url.url.startswith("data:")
                    else _image_url_scheme(p.image_url.url)
                )
            ),
            None,
        )
        if part is not None:
            latest = part
            if message.role == "user":
                latest_user = part
    return latest_user or latest


def _remote_image_part(part) -> bool:
    return part is not None and not part.image_url.url.startswith("data:")


def _served_remote_parts(messages, several: bool) -> list:
    # Only what renderers read: the selected image, plus each user turn's on multi-image models.
    selected = _served_image_part(messages)
    return [
        part
        for message in messages
        if isinstance(message.content, list)
        for part in message.content
        if isinstance(part, ImageContentPart)
        and _remote_image_part(part)
        and (part is selected or (several and message.role == "user"))
    ]


def _inline_served_remote_images(payload, several: bool) -> None:
    images_on_turn = _images_in_last_user_message(payload.messages)
    if not several and images_on_turn + int(_legacy_image_is_distinct(payload)) > 1:
        return  # The caller refuses it as "one image per message".
    fetches = _RemoteImageFetches()
    for part in _served_remote_parts(payload.messages, several):
        part.image_url.url = fetches.inline(part.image_url.url)


def _normalize_openai_image_parts_for_llama(openai_messages: list[dict], on_image = None) -> bool:
    """Fetches and normalizes image URLs in place, calling on_image per image; returns whether any image was seen; raises HTTP 400 on fetch or decode failure"""
    has_image = False
    fetches = _RemoteImageFetches()
    for msg in openai_messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue

            has_image = True
            if on_image is not None:
                on_image()

            image_url = part.get("image_url") or {}
            url = image_url.get("url", "")
            if not url.startswith("data:"):
                url = fetches.inline(url)
                if url.startswith("data:"):
                    image_url["url"] = url

            try:
                # llama-server also accepts bare base64; decode it here too, or FFmpeg reads it unchecked.
                b64data = url.split(",", 1)[1] if url.startswith("data:") else url
                data_url = _llama_image_data_url_from_b64(b64data)
            except Exception:
                raise HTTPException(
                    status_code = 400,
                    detail = "Failed to process image.",
                )
            # Preserve the client's `detail` setting.
            image_url["url"] = data_url

    return has_image


def _normalize_anthropic_openai_images(openai_messages: list[dict], is_vision: bool) -> bool:
    def _guard():
        if not is_vision:
            raise HTTPException(
                status_code = 400,
                detail = "Image provided but current GGUF model does not support vision.",
            )

    return _normalize_openai_image_parts_for_llama(openai_messages, on_image = _guard)


def _validate_anthropic_client_tools(tools) -> None:
    # Reject malformed client tools before any model load since the converter silently drops them; client tools need input_schema, other types are server tools
    for tool in tools or []:
        td = tool if isinstance(tool, dict) else tool.model_dump()
        name, type_, schema = td.get("name"), td.get("type"), td.get("input_schema")
        schema_client_kind = anthropic_schema_client_tool_kind(td)
        if schema is None and not isinstance(type_, str):
            raise HTTPException(
                status_code = 400,
                detail = f"Tool {name!r} is missing required field 'input_schema'.",
            )
        if (schema is not None or schema_client_kind is not None) and (
            not isinstance(name, str) or not name
        ):
            raise HTTPException(
                status_code = 400,
                detail = "Client tool is missing required field 'name'.",
            )


def _anthropic_response_format(
    payload, *, require_llama_compatibility: bool = True
) -> Optional[dict]:
    output_config = payload.output_config if isinstance(payload.output_config, dict) else {}
    fmt = output_config.get("format")
    if fmt is None:
        fmt = (payload.model_extra or {}).get("output_format")
    if fmt is None:
        return None
    if not (
        isinstance(fmt, dict)
        and fmt.get("type") == "json_schema"
        and isinstance(fmt.get("schema"), dict)
    ):
        logger.warning("Ignoring unsupported Anthropic output format: %r", fmt)
        return None
    schema = fmt["schema"]
    if require_llama_compatibility and _llama_compatible_tool_schema(schema) != schema:
        raise HTTPException(
            status_code = 400,
            detail = anthropic_error_body(
                "The output format schema contains constraints that llama.cpp cannot enforce "
                "without weakening them; use anchored patterns and supported repetition bounds.",
                status = 400,
                err_type = "invalid_request_error",
            ),
        )
    return {"type": "json_schema", "json_schema": {"name": "response", "schema": schema}}


def _append_to_codex_instructions(messages: list[dict], addition: str) -> list[dict]:
    """Only system turns: Responses folds just those into instructions, so developer text would be lost."""
    if not addition:
        return messages
    copied = [dict(msg) for msg in messages]
    for msg in copied:
        if msg.get("role") != "system":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            msg["content"] = content.rstrip() + "\n\n" + addition
            return copied
    return [{"role": "system", "content": addition}, *copied]


def _append_to_system_message(messages: list[dict], addition: str) -> list[dict]:
    """Append text to the leading system/developer message, or prepend one."""
    if not addition:
        return messages
    copied = [dict(msg) for msg in messages]
    for msg in copied:
        if msg.get("role") not in ("system", "developer"):
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            addition = drop_repeated_protocol(content, addition)
            msg["content"] = (content.rstrip() + "\n\n" + addition) if addition else content
            return copied
    return [{"role": "system", "content": addition}, *copied]


def _resident_context_satisfies(model_info: dict, max_seq_length: Any) -> bool:
    """Compares requested lengths, not served windows (which cannot tell asked from backend-chosen); nothing else forces a reload"""
    recorded = _nonnegative_int_or_none(model_info.get("requested_context_length"))
    if recorded is None:
        return True
    return _positive_int_or_none(max_seq_length) == _positive_int_or_none(recorded)


async def _resident_model_reads_images() -> bool:
    """Asks both backends: a resident MLX or safetensors model would otherwise miss a llama-only check."""
    if bool(getattr(get_llama_cpp_backend(), "is_vision", False)):
        return True
    # Off the loop: building the singleton runs the torch import.
    backend = await asyncio.to_thread(get_inference_backend)
    active = getattr(backend, "active_model_name", None)
    if not active:
        return False
    entry = (getattr(backend, "models", {}) or {}).get(active) or {}
    return bool(entry.get("is_vision"))


async def _mlx_count_chat_tokens(
    payload,
    request = None,
    via_api_key = None,
) -> Optional[JSONResponse]:
    """Count with a resident MLX or managed engine tokenizer, otherwise return None.

    This has to answer the question the safetensors completion answers -- which of its two
    paths claims the request, and what each renders -- because a count that decides any of
    it differently prices a prompt the model never sees. Where a helper carries a decision
    it is called rather than restated; the admission conditions themselves are restated,
    so they have to be kept in step with the completion above.
    """
    # Off the loop: building the singleton runs the torch import, and a count is not
    # worth stalling login and the health probe behind it.
    backend = await asyncio.to_thread(get_inference_backend)
    active = getattr(backend, "active_model_name", None)
    # A same-ID reload (template override) keeps the name, so capture the generation and re-check.
    _load_generation = getattr(backend, "load_generation", 0)
    if not active:
        return None
    entry = getattr(backend, "models", {}).get(active) or {}
    # Audio skips the chat render; vision does not, as it serves text turns through the same render.
    managed = entry.get("engine") in ("vllm", "sglang")
    if not (entry.get("is_mlx") or managed) or entry.get("is_audio"):
        return None
    if entry.get("engine") == "sglang":
        raise HTTPException(
            status_code = 503,
            detail = "Exact prompt token counting is unavailable for SGLang.",
        )
    if managed and (
        payload.tools
        or any(m.role == "tool" or m.tool_calls for m in payload.messages)
        or payload.enable_thinking
        or payload.preserve_thinking
        or payload.reasoning_effort not in (None, "none")
    ):
        raise HTTPException(
            status_code = 503,
            detail = "Exact token counting with tools or reasoning controls is unavailable for this engine profile.",
        )

    # Use the completion's own helper; rebuilding the prompt here would price one nobody sends.
    system_prompt, messages, _image = await _extract_content_parts_async(payload.messages)
    # Once for both non-GGUF backends; only with a request, since requestless mode injects the date.
    _user_system_prompt = system_prompt
    # Attachment, clip or promoted MCP picture selects the processor template; checked off-loop (12 MB).
    _renders_media = (
        _request_has_attached_image(payload)
        or _request_has_video(payload)
        or (
            _request_has_promotable_mcp_images(payload, exact = False)
            and await asyncio.to_thread(_request_has_promotable_mcp_images, payload)
        )
    )
    _date_controls = _template_controls(payload)
    if request is not None:
        system_prompt = _apply_current_date_prompt(
            system_prompt, request, image = _renders_media, controls = _date_controls
        )

    from core.inference.chat_template_helpers import (
        forced_tool_name,
        forced_turn_tools,
        mapped_chat_template,
        renderable_tool_catalog,
    )
    from state.tool_policy import get_tool_policy as _get_tool_policy_mlx

    _tools_on = bool(_effective_enable_tools(payload))
    # Use the completion's own helper so a count cannot price a tool_use branch it renders plain.
    if _tools_on and not _launcher_tool_default_applies(
        payload, _ui_stream_events_enabled(request)
    ):
        _tools_on = False
    # tool_choice none withdraws the catalogue, so neither schemas nor MCP discovery is counted.
    if getattr(payload, "tool_choice", None) == "none":
        _tools_on = False
    _mcp_on = (
        getattr(payload, "tool_choice", None) != "none"
        and bool(getattr(payload, "mcp_enabled", False))
        and _get_tool_policy_mlx() is not False
    )

    # Pass the tools so the template's tool_use branch is read, as the completion does;
    # detection only, so it must not follow tool_choice.
    _template_tools = payload.tools or None
    if not _template_tools and (
        _tools_on
        or _explicit_studio_tool_loop_requested(payload)
        or any(m.role == "tool" or m.tool_calls for m in payload.messages)
    ):
        _template_tools = ({},)
    _takes_tools = bool(
        _sf_rendered_features(backend, entry, tools = _template_tools)[0].get("supports_tools", False)
    )
    # A budget of zero never enters the loop, so the relay is what renders.
    _budget = getattr(payload, "max_tool_calls_per_message", None)
    _tools_to_use = None
    if _takes_tools and (_tools_on or _mcp_on) and (_budget is None or _budget > 0):
        # Never MCP discovery on a count (spawns stdio servers): use the completion cache and decline if incomplete; mcp_allowed stays False
        _mcp_tools: list[dict] = []
        if _mcp_on:
            from core.inference.mcp_client import mcp_server_snapshot_guard
            from core.inference.tools import (
                cached_mcp_tools,
                set_mcp_listing_context_tokens,
                set_mcp_project_scope,
            )

            await set_mcp_project_scope(getattr(payload, "session_id", None))
            set_mcp_listing_context_tokens(
                _monitor_context_length(),
                getattr(payload, "thread_id", None),
                payload.messages,
                getattr(payload, "tool_choice", None),
                getattr(payload, "mcp_image", None),
                remember = False,
            )

            # A database read, so off the loop; guarded like the GGUF count, or an interleaving edit pairs a new row with a stale schema
            async with mcp_server_snapshot_guard():
                _mcp_tools, _mcp_complete = await asyncio.to_thread(cached_mcp_tools)
            if not _mcp_complete:
                raise HTTPException(
                    status_code = 503,
                    detail = "Cannot count tokens until enabled MCP tools have been discovered.",
                )
        _tools_to_use = (
            await _select_request_tools(
                payload,
                tools_on = _tools_on,
                mcp_allowed = False,
                supports_vision = bool(entry.get("is_vision")),
                checkpoint_fitted = _rolling_context_policy(payload) is not None,
                engine = backend,
                encoder = functools.partial(_loaded_model_type, active, entry),
            )
        ) + _mcp_tools
        # With no tools left the completion skips the loop, so use the plain render, not an empty catalog.
        if not _tools_to_use:
            _tools_to_use = None

    _nudge = ""
    if (
        not _tools_to_use
        and _takes_tools
        and not _tools_on
        and (payload.tools or _has_openai_tool_history(payload.messages))
    ):
        # The relay renders from a rebuilt message list keeping structured tool_calls and the caller's
        # catalog; counting the flattened conversation underprices it.
        _tool_choice = getattr(payload, "tool_choice", None)
        _forced = (
            _tool_choice["function"].get("name")
            if isinstance(_tool_choice, dict) and isinstance(_tool_choice.get("function"), dict)
            else None
        )
        if _tool_choice == "none":
            _tools_to_use = None
        elif isinstance(_forced, str):
            _tools_to_use = [
                _tool
                for _tool in payload.tools or []
                if isinstance(_tool, dict)
                and isinstance(_tool.get("function"), dict)
                and _tool["function"].get("name") == _forced
            ] or None
        else:
            _tools_to_use = payload.tools or None
        messages = await _promote_mcp_history_images_async(
            _structured_tool_history_for_local_template(
                _flatten_content_parts_for_local_template(
                    _openai_messages_for_passthrough(
                        payload, normalize_images = False, promote_mcp_images = False
                    )
                )
            ),
            vision = False,
        )
        _client_system_prompt = _user_system_prompt
        if request is not None:
            _client_system_prompt = _apply_current_date_prompt(
                _user_system_prompt,
                request,
                image = _renders_media,
                tools = bool(_tools_to_use),
                controls = _date_controls,
            )
        messages = _set_or_prepend_system_message(messages, _client_system_prompt)
        system_prompt = ""
    elif _tools_to_use:
        # A pending turn makes the loop splice in RAG retrieval this cannot see; 'ask' without a
        # bypass holds retrieval behind the confirm gate, so the count stands there.
        _asks_first = (
            payload.permission_mode is not None
            and payload.permission_mode not in ("auto", "off", "full")
            and not payload.bypass_permissions
            and _permission_mode_confirm(payload)
        )
        # Only checked when it matters: answering it opens the DB and this runs on every keystroke.
        if not _asks_first and messages and messages[-1].get("role") in ("user", "tool"):
            from core.inference.tools import rag_autoinject_reaches_retrieval

            # Store-reaching retrieval cannot be priced, so decline the turn; run off the loop (ingest blocks).
            _retrieves, _whole_doc = await asyncio.to_thread(
                rag_autoinject_reaches_retrieval, messages, payload.rag_scope
            )
            if _retrieves or _whole_doc:
                raise HTTPException(
                    status_code = 503,
                    detail = "Cannot count tokens for a pending turn that would retrieve documents.",
                )

        # Tools also add a nudge and strip stale call markup from replayed turns; price both.
        _nudge = await _apply_rag_nudge(
            _build_tool_action_nudge(
                tools = _tools_to_use,
                model_name = public_model_id(active) or payload.model,
                full_access = bool(payload.bypass_permissions),
                user_folder = await _tools_run_in_user_folder(payload, _tools_to_use),
            ),
            _tools_to_use,
            rag_scope = payload.rag_scope,
        )
        messages = await _without_changed_documents(messages, _tools_to_use, payload.rag_scope)
        # Match the MLX completion's preflight policy and rendered nudge.
        _nudge = _apply_compaction_nudge(
            _nudge,
            _tools_to_use,
            checkpoint_fitted = _rolling_context_policy(payload) is not None,
            payload = payload,
        )
        # Tool-loop completion passes include_api_key; the plain call must match or the count runs short.
        if request is not None:
            system_prompt = _apply_current_date_prompt(
                _user_system_prompt,
                request,
                include_api_key = True,
                template_default = False,
                image = _renders_media,
                tools = True,
                controls = _date_controls,
            )
        _nudge = drop_repeated_protocol(system_prompt, _nudge)
        if _nudge:
            system_prompt = (system_prompt.rstrip() + "\n\n" + _nudge) if system_prompt else _nudge
        _auto_heal = (
            payload.auto_heal_tool_calls if payload.auto_heal_tool_calls is not None else True
        )
        _name_gate = _display_tool_name_gate(_tools_to_use)
        messages = [
            {
                **_msg,
                "content": _strip_tool_xml_for_display(
                    _msg["content"],
                    auto_heal_tool_calls = _auto_heal,
                    enabled_tool_names = _name_gate,
                ).strip(),
            }
            if _msg.get("role") == "assistant" and isinstance(_msg.get("content"), str)
            else _msg
            for _msg in messages
        ]
        # The first turn renders only a forced tool, narrowed as the loop narrows the catalog it
        # authorizes: a forced tool the sanitizer drops narrows nothing. The nudge names them all.
        _choice = getattr(payload, "tool_choice", None)
        if forced_tool_name(_choice):
            # Off the loop: the first call may fetch the native template.
            _safe_tools = await asyncio.to_thread(
                lambda: renderable_tool_catalog(
                    _tools_to_use,
                    entry.get("tokenizer"),
                    entry,
                    active_model_name = active,
                    template = mapped_chat_template(entry, active),
                )
            )
            _tools_to_use = forced_turn_tools(_choice, _safe_tools)

    # Nothing to price: the template would render only its generation marker.
    if not messages and not system_prompt and not _tools_to_use:
        raise HTTPException(
            status_code = 503,
            detail = "Cannot count tokens for an empty prompt.",
        )
    # The same normalization the completion applies before it renders.
    _normalize_chat_reasoning_controls(payload)
    # Re-check right before taking the orchestrator lock: a chat may have started since entry.
    if model_slots.routed_generation_count() > 0:
        raise HTTPException(
            status_code = 503,
            detail = "Cannot count tokens while a generation is in progress.",
        )

    def _count(
        count_messages,
        tools,
        *,
        include_system = True,
    ) -> int:
        instructions = system_prompt if include_system else ""
        if instructions and _tools_to_use and not tools:
            instructions = _without_tool_nudge(instructions, _nudge)
        count, _counted = backend.count_chat_tokens(
            count_messages,
            instructions or "",
            tools = tools,
            enable_thinking = payload.enable_thinking,
            reasoning_effort = payload.reasoning_effort,
            preserve_thinking = payload.preserve_thinking,
        )
        return count

    try:
        if payload.breakdown:
            count, breakdown = await asyncio.to_thread(
                _count_breakdown, _count, messages, _tools_to_use
            )
        else:
            count, breakdown = await asyncio.to_thread(_count, messages, _tools_to_use), None
    except Exception:
        raise HTTPException(
            status_code = 503,
            detail = "Unable to count tokens with the loaded model tokenizer.",
        )
    # A load landing mid-count leaves the total attributable to neither model.
    if (
        getattr(backend, "active_model_name", None) != active
        or getattr(backend, "load_generation", 0) != _load_generation
    ):
        raise HTTPException(
            status_code = 503,
            detail = "The loaded model changed while counting tokens.",
        )
    # The id /status publishes as model_identifier (the raw active name, a local folder or
    # snapshot path included): the client drops a count naming any other checkpoint.
    # The MLX worker returns only the total, no rendered prompt.
    return _count_response(
        payload,
        count,
        _count_model_id(active, via_api_key),
        breakdown,
        _monitor_context_length(),
        None,
    )


def _count_breakdown(count, messages: list[dict], tools) -> tuple[int, dict]:
    """Marginal costs of tools and history; messages carry the template framing. Each is capped
    at what remains, since a template can grow when an instruction or catalog is removed."""
    total = count(messages, tools)
    without_tools = count(messages, None) if tools else total
    tool_tokens = max(0, total - without_tools)
    remainder = total - tool_tokens
    history = [m for m in messages if m.get("role") not in ("system", "developer")]
    message_tokens = min(remainder, count(history, None, include_system = False)) if history else 0
    return total, {
        "system": remainder - message_tokens,
        "tools": tool_tokens,
        "messages": message_tokens,
        "tool_names": [(t.get("function") or {}).get("name") for t in tools or []],
    }


def _without_tool_nudge(text: str, nudge: str) -> str:
    """``text`` without the tool nudge, which a breakdown counts under Tools."""
    if not nudge:
        return text
    if "\n\n" + nudge in text:
        return text.replace("\n\n" + nudge, "", 1)
    return text.replace(nudge, "", 1)


def _count_response(
    payload,
    total: int,
    model,
    parts: Optional[dict],
    context_length,
    prompt,
    *,
    passthrough = False,
):
    content = {"input_tokens": int(total), "model": model}
    if parts is not None:
        from core.inference.context_window import prompt_budget
        content.update(
            breakdown = parts,
            context_length = context_length,
            compaction_budget = prompt_budget(context_length, payload.max_tokens)
            if context_length and not passthrough and _rolling_context_policy(payload) is not None
            else None,
            prompt = prompt,
        )
    return JSONResponse(content = content)


def _count_model_id(model_id, via_api_key):
    """A count's ``model``, redacted for an API-key caller exactly as /status redacts its
    ``model_identifier`` (the redactor keys on that field name)."""
    from hub.utils.host_paths import redact_host_paths
    return redact_host_paths({"model_identifier": model_id}, via_api_key = via_api_key)[
        "model_identifier"
    ]


def _count_chat_context_tokens(backend, payload, messages, tools, template_kwargs, nudge):
    """``(total, parts, prompt)``; parts and the rendered prompt only for a breakdown."""
    from core.inference.llama_cpp import (
        _can_reset_epoch,
        _compaction_fit_kwargs,
        _fit_with_instruction_pins,
        _memory_tool_withheld,
        _sticky_compaction_details,
    )

    def count_tokens(
        candidate,
        candidate_tools = tools,
        **extra,
    ):
        return backend.count_chat_tokens(
            candidate,
            None,
            candidate_tools,
            strict = True,
            chat_template_kwargs = template_kwargs,
            # A generation can start between /apply-template and /tokenize.
            should_abort = lambda: model_slots.routed_generation_count() > 0,
            **extra,
        )

    context_length = getattr(backend, "_effective_context_length", None)
    thread_id = getattr(payload, "thread_id", None)
    if (
        _rolling_context_policy(payload) is not None
        and context_length
        and thread_id
        and not _takes_tool_passthrough(payload, backend)
    ):
        policy = _request_context_policy(payload)
        ratio = _request_compaction_headroom_ratio(payload)
        can_reset = _can_reset_epoch(
            thread_id,
            backend.supports_tools,
            tools_withheld = _memory_tool_withheld(thread_id, tools),
        )
        sticky, checkpoint, manual = _sticky_compaction_details(
            thread_id,
            messages,
            context_policy = policy,
            can_reset = can_reset,
            compaction_headroom_ratio = ratio,
        )
        if sticky > 0:
            fitted, truncation = _fit_with_instruction_pins(
                messages,
                context_length = context_length,
                max_tokens = getattr(payload, "max_tokens", None),
                count_tokens = count_tokens,
                sticky_dropped = sticky,
                sticky_is_checkpoint = checkpoint,
                sticky_manual = manual,
                can_reset = can_reset,
                keeps_boundary = True,
                recall_offered = any(
                    (tool.get("function") or {}).get("name") == "search_conversation"
                    for tool in tools or []
                ),
                replay_only = True,
                **_compaction_fit_kwargs(policy, ratio),
            )
            if truncation is not None and not payload.breakdown:
                return int(truncation["prompt_tokens_after"]), None, None
            messages = fitted
    if not payload.breakdown:
        return count_tokens(messages), None, None
    # The first render is the full prompt.
    rendered: dict = {}

    def without_nudge(candidate):
        out = []
        for message in candidate:
            content = message.get("content")
            if message.get("role") in ("system", "developer") and isinstance(content, str):
                stripped = _without_tool_nudge(content, nudge)
                if stripped != content:
                    if not stripped:
                        continue
                    message = {**message, "content": stripped}
            out.append(message)
        return out

    def priced(
        candidate,
        candidate_tools,
        *,
        include_system = True,
    ):
        if include_system and not candidate_tools:
            candidate = without_nudge(candidate)
        return count_tokens(
            candidate,
            candidate_tools,
            on_prompt = lambda text: rendered.setdefault("prompt", text),
        )

    total, parts = _count_breakdown(priced, messages, tools)
    return total, parts, rendered.get("prompt")


@router.post("/chat/count_tokens", dependencies = [Depends(_refuse_ignored_alias_load_settings)])
async def chat_count_tokens(
    payload: ChatCountTokensRequest,
    current_subject: str = Depends(get_current_subject),
    request: Request = None,
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Count prompt tokens for OpenAI-form chat messages using the loaded tokenizer.

    Unlike the /v1 count endpoints this never auto-switches: ``model`` is informational. The
    caller is a background recount with no abort signal, so switching could drag the backend back
    to the model loaded when the count started, a reload the client's guards cannot undo."""
    if account_access.managed_account() and await asyncio.to_thread(
        lambda: account_access.resident_hidden("chat", _loaded_slot_ident())
    ):
        raise HTTPException(status_code = 404, detail = "Model not found")
    # Admitted only while idle, not atomic by design; also blocks second-tab and /api runs the UI misses.
    from core.chat_memory import apply_to_request

    await _route_to_extra_slot(payload.model, touch = False)
    if model_slots.routed_generation_count() > 0:
        raise HTTPException(
            status_code = 503,
            detail = "Cannot count tokens while a generation is in progress.",
        )

    # Same role normalization as /chat/completions: a developer turn is priced as system, as it renders.
    for _m in payload.messages:
        if _m.role == "developer":
            _m.role = "system"
    # Same refusal and lift as the completion, so the audio guard sees a part as it sees the field.
    _reject_unsupported_content_parts(payload)
    _normalise_chat_content_parts(payload)
    # Same default for a function tool missing its discriminator, since templates render the whole entry.
    for _tool in payload.tools or []:
        if (
            isinstance(_tool, dict)
            and _tool.get("type") is None
            and isinstance(_tool.get("function"), dict)
        ):
            _tool["type"] = "function"

    apply_to_request(payload, _monitor_context_length())

    # /apply-template swaps each image for a short media marker, so refuse rather than undercount.
    if _request_has_attached_image(payload):
        raise HTTPException(
            status_code = 503,
            detail = "Cannot count tokens for messages containing images.",
        )
    # Same for audio: the completion injects the recording, this cannot.
    if getattr(payload, "audio_base64", None) or getattr(payload, "extra_audio_base64", None):
        raise HTTPException(
            status_code = 503,
            detail = "Cannot count tokens for messages containing audio.",
        )
    # And video, whose frames llama-server samples at completion time.
    if _request_has_video(payload):
        raise HTTPException(
            status_code = 503,
            detail = "Cannot count tokens for messages containing video.",
        )

    # A replay envelope is countable only on a text-only model; a vision model promotes it to pixels.
    # Checked before the MLX dispatch, which returns its own count.
    if (
        _request_has_promotable_mcp_images(payload, exact = False)
        and await asyncio.to_thread(_request_has_promotable_mcp_images, payload)
        and await _resident_model_reads_images()
    ):
        raise HTTPException(
            status_code = 503,
            detail = "Cannot count tokens for messages containing images.",
        )

    from core.inference.npu_backend import peek_npu_backend

    _npu = peek_npu_backend()
    if _npu is not None and _npu.is_loaded and routed_slot.get() is None:
        # FastFlowLM has no tokenizer endpoint; each reply's usage still reports the prompt size.
        raise HTTPException(
            status_code = 503,
            detail = "Token counting is not available for NPU models.",
        )

    llama_backend = get_llama_cpp_backend()
    if not llama_backend.is_loaded:
        # The refusals above are about the request and so are shared; the ones below are
        # llama.cpp's own render concerns, so this returns rather than falling through.
        _mlx_count = await _mlx_count_chat_tokens(payload, request, via_api_key = via_api_key)
        if _mlx_count is not None:
            return _mlx_count
        raise HTTPException(
            status_code = 503,
            detail = _no_model_loaded_detail("No GGUF model loaded. Load a GGUF model first."),
            headers = problem_headers("not_loaded", kind = "llm"),
        )

    # Route FIRST: the passthrough does not merge adjacent user turns, so coalescing would misprice.
    _takes_passthrough = _takes_tool_passthrough(payload, llama_backend)
    _count_messages = payload.messages
    if _folds_studio_tool_history(payload, llama_backend):
        _count_messages = _folded_studio_tool_messages(_count_messages)
    _count_dumped = [m.model_dump(exclude_none = True) for m in _count_messages]
    if not _takes_passthrough:
        from core.inference.tool_loop_controller import restore_replayed_tool_results

        # As generation sends them; off the loop since restoring may parse an envelope.
        _count_dumped = await asyncio.to_thread(restore_replayed_tool_results, _count_dumped)
    _count_kept = _strip_provider_synthetic_tool_history(
        _drop_empty_assistant_sentinels(_count_dumped)
    )
    if not _takes_passthrough:
        _count_kept = _live_tool_call_ids(_count_kept)
    # Awaited: stripping parses the whole envelope, and this recount runs in the
    # background on every turn, so it must not do that on the shared loop.
    openai_messages = await _promote_mcp_history_images_async(
        _count_kept,
        # Never as pixels: /apply-template prices a media marker, not the image.
        vision = False,
    )
    if not _takes_passthrough:
        openai_messages = _coalesce_consecutive_user_turns(openai_messages)
    _system_prompt, _, _ = await _extract_content_parts_async(payload.messages)
    if not _has_system_turn(payload.messages):
        _system_prompt = await asyncio.to_thread(_resident_ollama_system_prompt, llama_backend)
    # the verbatim passthrough carries no date line, so counting one here would overcount it.
    _user_system_prompt = _system_prompt
    _date_controls = _template_controls(payload)
    if not _takes_passthrough:
        _system_prompt = _apply_current_date_prompt(
            _system_prompt, request, controls = _date_controls
        )
    openai_messages = _set_or_prepend_system_message(openai_messages, _system_prompt)

    # A pending turn (unanswered user or tool result) lets the loop splice in RAG this cannot see.
    if (
        payload.rag_scope
        and openai_messages
        and openai_messages[-1].get("role") in ("user", "tool")
    ):
        raise HTTPException(
            status_code = 503,
            detail = "Cannot count tokens for a pending turn that would retrieve documents.",
        )

    # Only the passthrough sends the caller's own catalog; others render from the selection below.
    openai_tools = _passthrough_client_tools(payload) if _takes_passthrough else None
    _count_nudge = ""
    # The CLI hard-override still applies: _effective_enable_tools resolves it into _tools_on.
    _client_disabled_tool_calls = getattr(payload, "tool_choice", None) == "none" and not (
        _explicit_studio_tool_loop_requested(payload) and llama_backend.supports_tools
    )
    # Schemas and the nudge are a large share of the prompt: price the completion's own selection.
    _tools_on = False if _client_disabled_tool_calls else _effective_enable_tools(payload)
    if _tools_on and not _launcher_tool_default_applies(
        payload, _ui_stream_events_enabled(request)
    ):
        _tools_on = False
    # Same rule as the completion path, so both agree on whether MCP schemas are in the prompt.
    from state.tool_policy import get_tool_policy as _get_tool_policy_ct

    _mcp_on = (
        not _client_disabled_tool_calls
        and bool(getattr(payload, "mcp_enabled", False))
        and _get_tool_policy_ct() is not False
    )
    # Never MCP discovery on a count: spawns stdio servers, blocks on probe; keep _mcp_allowed False.
    _mcp_allowed = False
    _mcp_tools: list[dict] = []
    if _mcp_on and not _takes_passthrough and llama_backend.supports_tools:
        from core.inference.tools import (
            cached_mcp_tools,
            set_mcp_listing_context_tokens,
            set_mcp_project_scope,
        )

        await set_mcp_project_scope(getattr(payload, "session_id", None))
        set_mcp_listing_context_tokens(
            getattr(llama_backend, "context_length", None),
            getattr(payload, "thread_id", None),
            payload.messages,
            getattr(payload, "tool_choice", None),
            getattr(payload, "mcp_image", None),
            remember = False,
        )
        from core.inference.mcp_client import mcp_server_snapshot_guard

        # Keep the SQLite read off-loop while coordinating the row/cache snapshot with edits.
        async with mcp_server_snapshot_guard():
            _mcp_tools, _mcp_complete = await asyncio.to_thread(cached_mcp_tools)
        if not _mcp_complete:
            raise HTTPException(
                status_code = 503,
                detail = "Cannot count tokens until enabled MCP tools have been discovered.",
            )
    if (
        not _takes_passthrough
        and llama_backend.supports_tools
        and (
            _tools_on
            or _mcp_on
            or (
                not _client_disabled_tool_calls
                and payload.max_tool_calls_per_message != 0
                and await asyncio.to_thread(_checkpoint_recall_may_enable_tools, payload)
            )
        )
    ):
        tools_to_use = await _select_request_tools(
            payload,
            tools_on = _tools_on,
            mcp_allowed = _mcp_allowed,
            supports_vision = bool(getattr(llama_backend, "is_vision", False)),
            checkpoint_fitted = _rolling_context_policy(payload) is not None,
            engine = llama_backend,
            encoder = getattr(llama_backend, "_mmproj_projector_type", None) or "",
        )
        # Appended in the position _select_request_tools would have used, so the order matches.
        tools_to_use = tools_to_use + _mcp_tools
        if tools_to_use:
            openai_tools = tools_to_use
            openai_messages = _set_or_prepend_system_message(
                openai_messages,
                _apply_current_date_prompt(
                    _user_system_prompt,
                    request,
                    include_api_key = True,
                    template_default = False,
                    tools = True,
                    controls = _date_controls,
                ),
            )
            _count_nudge = await _apply_rag_nudge(
                _build_tool_action_nudge(
                    tools = tools_to_use,
                    model_name = _llama_public_model_id(llama_backend, payload.model),
                    full_access = bool(payload.bypass_permissions),
                    user_folder = await _tools_run_in_user_folder(payload, tools_to_use),
                ),
                tools_to_use,
                rag_scope = payload.rag_scope,
            )
            openai_messages = await _without_changed_documents(
                openai_messages, tools_to_use, payload.rag_scope
            )
            _count_nudge = _apply_compaction_nudge(
                _count_nudge,
                tools_to_use,
                checkpoint_fitted = _rolling_context_policy(payload) is not None,
                payload = payload,
            )
            openai_messages = _append_to_system_message(openai_messages, _count_nudge)

            # The GGUF tool path strips leaked markup from replayed history, so the count must strip it too.
            _count_auto_heal = (
                payload.auto_heal_tool_calls if payload.auto_heal_tool_calls is not None else True
            )
            _count_history_gate = _display_tool_name_gate(tools_to_use)
            openai_messages = [dict(msg) for msg in openai_messages]
            for _msg in openai_messages:
                if _msg.get("role") == "assistant" and isinstance(_msg.get("content"), str):
                    _msg["content"] = _strip_tool_xml_for_display(
                        _msg["content"],
                        auto_heal_tool_calls = _count_auto_heal,
                        enabled_tool_names = _count_history_gate,
                    ).strip()

    # Nothing survived: the template would render only its generation marker.
    if not openai_messages and not openai_tools:
        raise HTTPException(
            status_code = 503,
            detail = "Cannot count tokens for an empty prompt.",
        )

    # Omitted keys fall back to load-time --chat-template-kwargs, so omitting prices the LOADED mode.
    _normalize_chat_reasoning_controls(payload)
    _template_kwargs = llama_backend._request_reasoning_kwargs(
        payload.enable_thinking,
        payload.reasoning_effort,
        # Off the loop: first use probes the template.
        await asyncio.to_thread(_replay_preserve_thinking, llama_backend, payload, openai_messages),
    )
    _template_kwargs = _with_extra_chat_template_kwargs(payload, _template_kwargs)

    # Another tab's load can swap the tokenizer unseen by the caller's guard, so report the id.
    _tokenizer_model = _llama_status_checkpoint_id(llama_backend)

    # Re-check right before reaching llama-server: a run may have started since entry.
    if model_slots.routed_generation_count() > 0:
        raise HTTPException(
            status_code = 503,
            detail = "Cannot count tokens while a generation is in progress.",
        )

    from core.inference.llama_cpp import CountAborted

    try:
        count, breakdown, prompt = await asyncio.to_thread(
            _count_chat_context_tokens,
            llama_backend,
            payload,
            openai_messages,
            openai_tools,
            _template_kwargs,
            _count_nudge,
        )
    except CountAborted:
        raise HTTPException(
            status_code = 503,
            detail = "Cannot count tokens while a generation is in progress.",
        )
    except Exception:
        raise HTTPException(
            status_code = 503,
            detail = "Unable to count tokens with the loaded model tokenizer.",
        )
    # A load landing mid-count leaves the total attributable to neither model.
    if _llama_status_checkpoint_id(llama_backend) != _tokenizer_model:
        raise HTTPException(
            status_code = 503,
            detail = "The loaded model changed while counting tokens.",
        )
    return _count_response(
        payload,
        count,
        _count_model_id(_tokenizer_model, via_api_key),
        breakdown,
        getattr(llama_backend, "context_length", None),
        prompt,
        passthrough = _takes_passthrough,
    )
