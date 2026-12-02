# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# What a safetensors chat template supports: rendered tool-call features, the generation-prompt probe and its think markers.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.

# Whitespace/escape-tolerant bare-JSON tool marker, mirroring the parser's tolerance.
_BARE_JSON_NAME_MARKER_RE = _re.compile(r'\{\s*\\?"(?:name|function)\\?"\s*:')


def _sf_rendered_features(
    backend,
    model_info: dict,
    tools = None,
    **kwargs,
):
    """Tool turns whose schemas an MLX override drops render via the shipped template; classify from
    that."""
    info = model_info.get("chat_template_info")
    shipped = info.get("template") if isinstance(info, dict) else None
    if tools is not None:
        kwargs["tools"] = tools
    override = model_info.get("chat_template_override_requested")
    if (
        not isinstance(override, str)
        or not override.strip()
        or model_info.get("chat_template_override_reason")
    ):
        return _detect_safetensors_features(backend, shipped, **kwargs), shipped
    features = _detect_safetensors_features(backend, override, **kwargs)
    if features.get("supports_tools") or model_info.get("is_vision"):
        return features, override
    fallback = _detect_safetensors_features(backend, shipped, **kwargs)
    if not fallback.get("supports_tools"):
        return features, override
    if tools:
        return fallback, shipped
    return dict(features, supports_tools = True), override


def _detect_safetensors_features(
    backend,
    chat_template: Optional[str],
    tools = None,
    prefer_tool_use: bool = True,
    reasoning_fallback: bool = True,
) -> dict:
    """Classify reasoning/tool capabilities via the GGUF classifier so flags
    match across backends. gpt-oss is overridden: Harmony routes reasoning and
    tools through tokenizer channels, not template markup."""
    model_id = getattr(backend, "active_model_name", None)
    if (getattr(backend, "models", {}).get(model_id) or {}).get("engine") in ("vllm", "sglang"):
        info = backend.models[model_id]
        if info.get("reasoning_flags"):
            return {**info["reasoning_flags"], "supports_tools": bool(info.get("supports_tools"))}
        return {
            "supports_tools": bool(info.get("supports_tools")),
            "supports_reasoning": False,
            "reasoning_style": "enable_thinking",
            "reasoning_always_on": False,
            "supports_preserve_thinking": False,
        }
    feature_template = chat_template
    try:
        from core.inference.chat_template_helpers import _selected_template_strings_from_value
        selected_templates = _selected_template_strings_from_value(
            chat_template, tools, prefer_tool_use = prefer_tool_use
        )
        if selected_templates:
            feature_template = selected_templates[0]
    except Exception:
        logger.debug("safetensors_named_template_selection_failed", exc_info = True)
    flags = detect_reasoning_flags(
        feature_template,
        model_identifier = model_id,
        log_source = "safetensors",
    )
    # The fallback widens to the tokenizer body, wrong when ONE body was asked about.
    if not flags.get("supports_reasoning") and reasoning_fallback:
        try:
            from core.inference.chat_template_helpers import (
                detect_reasoning_channel_markers_from_template,
            )

            templates = [chat_template]
            models = getattr(backend, "models", None)
            model_info = (
                models.get(model_id, {})
                if isinstance(models, dict) and model_id is not None
                else {}
            )
            if isinstance(model_info, dict):
                templates.extend(
                    (
                        model_info.get("native_chat_template"),
                        (model_info.get("chat_template_info") or {}).get("template"),
                    )
                )
            if any(
                detect_reasoning_channel_markers_from_template(template, tools = tools) is not None
                for template in templates
            ):
                flags["supports_reasoning"] = True
                flags["reasoning_always_on"] = True
                logger.info("safetensors: model always reasons (native channel markers)")
        except Exception:
            logger.debug("safetensors_native_reasoning_marker_check_failed", exc_info = True)
    # Reuse the parser's signal list so this gate never drifts; ``<arg_key>`` is GLM-only.
    _PARSER_MARKERS = (
        *_PARSER_TOOL_SIGNALS,
        "<arg_key>",
    )
    if (
        flags.get("supports_tools")
        and isinstance(feature_template, str)
        and not any(m in feature_template for m in _PARSER_MARKERS)
        and not _BARE_JSON_NAME_MARKER_RE.search(feature_template)
    ):
        logger.info(
            "safetensors: template advertises tools but uses an "
            "emission format the loop cannot parse; suppressing "
            "supports_tools"
        )
        flags["supports_tools"] = False

    # gpt-oss: keep reasoning, drop tools (Harmony channel, not <tool_call> XML).
    try:
        if hasattr(backend, "_is_gpt_oss_model") and backend._is_gpt_oss_model():
            flags["supports_reasoning"] = True
            flags["reasoning_style"] = "reasoning_effort"
            flags["supports_tools"] = False
    except Exception:
        logger.debug("gpt_oss_check_failed", exc_info = True)
    return flags


_PROBE_MESSAGES = ({"role": "user", "content": "hi"},)


@functools.lru_cache(maxsize = 64)
def _compile_generation_prompt_probe(template: str):
    """Cache the compiled template only: rendering is cheap, and messages must vary per request."""
    try:
        from transformers.utils.chat_template_utils import _compile_jinja_template
        return _compile_jinja_template(template)
    except Exception:
        return None


def _render_generation_prompt_probe(
    template: str,
    enable_thinking: Optional[bool],
    reasoning_effort: Optional[str],
    messages: Optional[Collection] = None,
    generation_prompt: bool = True,
) -> Optional[str]:
    """Render the probe generation prompt, or None when it cannot be rendered."""
    reasoning_kwargs: dict = {}
    if enable_thinking is not None:
        reasoning_kwargs["enable_thinking"] = enable_thinking
    if reasoning_effort is not None:
        reasoning_kwargs["reasoning_effort"] = reasoning_effort
    try:
        # Inside the guard: an unhashable template would raise out of the memo key otherwise.
        compiled = _compile_generation_prompt_probe(template)
        if compiled is None:
            return None
        return compiled.render(
            messages = list(messages if messages is not None else _PROBE_MESSAGES),
            add_generation_prompt = generation_prompt,
            bos_token = "",
            eos_token = "",
            tools = None,
            documents = None,
            **reasoning_kwargs,
        )
    except Exception:
        return None


def _generation_prompt_opens_think(
    template: Optional[str],
    enable_thinking: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
    messages: Optional[Collection] = None,
) -> bool:
    """Diffs the no-prompt render so typed think tags do not count; unrenderable returns False."""
    if not template or not isinstance(template, str):
        return False
    args = (template, enable_thinking, reasoning_effort)
    rendered = _render_generation_prompt_probe(*args, messages)
    if rendered is None and messages is not None:
        messages = None
        rendered = _render_generation_prompt_probe(*args)
    if rendered is None:
        return False
    # Ignoring the flag gives an empty prefix, so nothing is prefilled; correct when no block opens.
    body = _render_generation_prompt_probe(*args, messages, generation_prompt = False)
    prefix = (
        rendered[len(os.path.commonprefix((rendered, body))) :] if body is not None else rendered
    )
    # ``<think>`` is not a substring of ``</think>``, so a later open tag means it stays open.
    return prefix.rfind("<think>") > prefix.rfind("</think>")


def _sf_reasoning_prefill_mode(
    features: dict,
    enable_thinking: Optional[bool],
    template: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    messages: Optional[Collection] = None,
) -> bool:
    """Bespoke channels, gpt-oss, thinking-disabled excluded: no closing think tag, answer swallowed."""
    if features.get("reasoning_style") not in ("enable_thinking", "enable_thinking_effort"):
        return False
    tpl = template or ""
    if "</think>" not in tpl and "<think>" not in tpl:
        return False
    if features.get("reasoning_always_on"):
        # enable_thinking_effort keeps thinking on, so always-on wins over reasoning_effort and we prefill.
        if features.get("reasoning_style") == "enable_thinking_effort":
            return True
        # Prefill only when the generation prompt opens <think>; else answers become reasoning_content.
        return _generation_prompt_opens_think(tpl, messages = messages)
    if not features.get("supports_reasoning"):
        return False
    if enable_thinking is False:
        return False
    # enable_thinking_effort models signal thinking-off via reasoning_effort 'none'.
    if features.get("reasoning_style") == "enable_thinking_effort" and reasoning_effort == "none":
        return False
    return _generation_prompt_opens_think(tpl, enable_thinking, reasoning_effort, messages)


def _sf_parse_think_markers(
    features: dict,
    enable_thinking: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
) -> bool:
    """A hybrid template reads enable_thinking before reasoning_effort when both are sent (Kimi-K3)."""
    if features.get("reasoning_always_on"):
        return True
    if not features.get("supports_reasoning"):
        return False
    style = features.get("reasoning_style")
    resolved: dict = {}
    if style == "reasoning_effort":
        if reasoning_effort is not None:
            resolved["reasoning_effort"] = reasoning_effort
    elif enable_thinking is not None:
        resolved["enable_thinking"] = enable_thinking
    elif style == "enable_thinking_effort" and reasoning_effort is not None:
        resolved["reasoning_effort"] = reasoning_effort
    # No launch default on this backend: an empty dict leaves the template's own.
    return _resolved_kwargs_think(None, resolved)
