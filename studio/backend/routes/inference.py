# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""
Inference API routes for model loading and text generation.
"""

from core.inference.tool_budget import DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE
import copy
import math
import os
import shutil
import sys
import time
import uuid
from pathlib import Path
import hashlib as _hashlib
import hmac as _hmac
import secrets as _secrets
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse, JSONResponse, PlainTextResponse, Response
from starlette.requests import ClientDisconnect
from typing import (
    Annotated,
    Any,
    Callable,
    Collection,
    List,
    Literal,
    NamedTuple,
    Iterator,
    Optional,
    TYPE_CHECKING,
    Union,
)
import dataclasses
import functools
import json
import re
import httpx
from hub.services.models import account_access
from core.inference.gpu_coordinator import coordinated_generation
from hub.services.models.account_access import media_link_account, media_link_target
from utils.account_context import (
    OWNER_ACCOUNT_ID,
    account_thread,
    arun_as,
    current_account,
    current_account_id,
    is_owner_context,
    run_as,
)
from utils.security.consent import MANAGED_REMOTE_CODE_REFUSAL, managed_remote_code_refused
from loggers import get_logger
from utils.scan_memo import in_scan_memo
from loggers.media_progress import (
    log_media_generation_progress,
    log_media_load_progress,
    reset_media_generation_progress,
    reset_media_load_progress,
)
import asyncio
import collections
import contextvars
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import (
    AsyncExitStack,
    ExitStack,
    aclosing,
    asynccontextmanager,
    contextmanager,
    nullcontext,
)
from dataclasses import dataclass, fields as dataclass_fields, replace


import re as _re
from pydantic import BaseModel, BeforeValidator, Field
from urllib.parse import quote as _urlquote, unquote as _urlunquote

# Model size extraction (shared with core/inference/llama_cpp.py)
from utils.models import extract_model_size_b as _extract_model_size_b
from core.inference.agentic_protocol import (
    agentic_protocol,
    drop_repeated_protocol,
    with_protocol,
)
from utils.models.checkpoints import is_full_finetune_output

from utils.api_errors import (
    ANTHROPIC_TYPE_BY_STATUS,
    anthropic_error_body,
    error_body_for_path,
    openai_error_body,
    problem_headers,
)
from utils.audio_tokens import GGUF_TTS_AUDIO_TYPES as _GGUF_TTS_AUDIO_TYPES
from utils.first_token_timeout import (
    finish_first_token_wait,
    socket_timeout,
    start_first_token_wait,
    timeout_seconds as configured_first_token_timeout_s,
)
from utils.hidden_models import is_decision_api_model
from utils.upload_limits import STT_AUDIO_B64_MAX_CHARS, STT_AUDIO_RAW_MAX_BYTES
from hub.dependencies import get_hf_token, get_request_hf_token
from hub.utils.hf_errors import modelscope_missing
from hub.utils.hf_tokens import (
    HUB_TOKEN_REJECTED_ERROR,
    is_token_rejection,
    HUB_TOKEN_REJECTED_WARNING,
    HfTokenArg,
    call_hub_with_anonymous_retry,
    collecting_hub_token_rejections,
    hub_refused_cached_copy_warning,
)
from hub.services.models.ollama import (
    acquire_ollama_model_ref,
    is_ollama_manifest_ref,
    materialize_ollama_model_ref,
    ollama_model_ref_public_id,
    ollama_model_ref_system_prompt,
)
from core.inference.audio_errors import (
    AudioBackendUnsupportedError,
    AudioGenerationCancelledError,
    AudioRuntimeError,
    audio_runtime_http_error,
    sanitize_runtime_detail,
)
from core.inference.audio_cpp_outputs import NO_STEMS
from core.inference import context_refusal
from core.inference.gen_stepper import ThreadStepper
from core.inference.context_window import (
    estimate_message_tokens as _estimate_message_tokens,
    estimate_messages_tokens as _estimate_messages_tokens,
    estimate_messages_tokens_dense,
    messages_without_unpriced_media,
    truncate_oldest_messages as _truncate_oldest_messages,
)
from core.inference.llama_tool_schema import llama_grammar_tools
from core.inference.memory_contract import (
    build_memory_estimate,
    project_estimate_memory_response,
)
from core.inference.stream_errors import (
    KV_STARVATION_MESSAGE,
    LlamaStreamError,
    describe_stream_error,
    error_message_from_chunk,
    is_kv_starvation,
    is_media_failure,
)
from core.inference.orchestrator import (
    AUDIO_GENERATION_MAX_TOKENS,
    GenStreamError,
    GenStreamErrorRaised,
    InferenceOrchestrator,
    MINIMAX_MUSIC_MAX_FRAMES,
    MOSS_TTS_MAX_FRAMES,
    _summed_tool_loop_stats,
    routed_slot,
)
from core.inference.inference_gate import gated_async_client, holds_inference
from core.inference.llama_admission import (
    LlamaAdmissionCancelled,
    LlamaAdmissionConfig,
    LlamaAdmissionLease,
    LlamaAdmissionQueueFull,
    LlamaAdmissionReservation,
    LlamaAdmissionTimeout,
    get_llama_admission_queue,
    llama_admission_config_from_env,
    peek_llama_admission_snapshot,
)
from core.inference.tool_stream_exec import TOOL_APPROVAL_FLUSH_DELAY_S
from core.inference.http_stream import SSE_LINE_END, aiter_sse_lines
from core.inference.sse import SSELineDecoder, iter_sse_lines
from core.inference import model_slots
from core.inference.llama_cpp import (
    _DEVICE_FLAGS,
    _TERMINAL_RETIREMENT_HOOKS,
    _extra_args_set_any_flag,
    _llama_chunk_has_generated_output,
    _local_ssl_context,
    register_serving_backend,
    requested_video_fps,
)
from core.inference.model_slots import ExtraSlot as _ExtraSlot
from core.inference.llama_video_input import shrink_video_for_llama


def _positive_int_or_none(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    try:
        value_int = int(value)
    except (TypeError, ValueError):
        return None
    return value_int if value_int > 0 else None


def _nonnegative_int_or_none(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    try:
        value_int = int(value)
    except (TypeError, ValueError):
        return None
    return value_int if value_int >= 0 else None


_MLX_MPI_DISTRIBUTED_ENV_PAIRS = (
    ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"),
    ("PMI_RANK", "PMI_SIZE"),
    ("PMIX_RANK", "PMIX_SIZE"),
    ("MPI_RANK", "MPI_WORLD_SIZE"),
    ("MV2_COMM_WORLD_RANK", "MV2_COMM_WORLD_SIZE"),
)


def _mlx_distributed_launch_detected() -> bool:
    if _nonnegative_int_or_none(os.environ.get("MLX_RANK")) is not None:
        world_size = _positive_int_or_none(os.environ.get("MLX_WORLD_SIZE"))
        if world_size is not None and world_size > 1:
            return True
        return bool(
            os.environ.get("MLX_HOSTFILE")
            or os.environ.get("MLX_IBV_DEVICES")
            or os.environ.get("MLX_JACCL_COORDINATOR")
            or (os.environ.get("NCCL_HOST_IP") and os.environ.get("NCCL_PORT"))
        )
    return any(
        _nonnegative_int_or_none(os.environ.get(rank_env)) is not None
        and (_positive_int_or_none(os.environ.get(size_env)) or 0) > 1
        for rank_env, size_env in _MLX_MPI_DISTRIBUTED_ENV_PAIRS
    )


def _install_httpcore_asyncgen_silencer() -> None:
    """Swallow only the benign httpx asyncgen unraisable on Python 3.13 from anyio cancel scopes; the 200 was already delivered."""
    prior_hook = sys.unraisablehook
    if getattr(prior_hook, "_unsloth_httpcore_silencer", False):
        return

    def _hook(unraisable):
        exc_value = getattr(unraisable, "exc_value", None)
        obj = getattr(unraisable, "object", None)
        obj_repr = repr(obj) if obj is not None else ""
        if (
            isinstance(exc_value, RuntimeError)
            and "HTTP11ConnectionByteStream" in obj_repr
            and (
                "cancel scope" in str(exc_value)
                or "GeneratorExit" in str(exc_value)
                or "no running event loop" in str(exc_value)
            )
        ):
            return
        prior_hook(unraisable)

    _hook._unsloth_httpcore_silencer = True  # type: ignore[attr-defined]
    sys.unraisablehook = _hook


_install_httpcore_asyncgen_silencer()


# Separate pool so status probes do not starve the default executor driving token streams.
_STATUS_PROBE_EXECUTOR = ThreadPoolExecutor(max_workers = 2, thread_name_prefix = "inference-status")


_SCHEMA_VALIDATION_EXECUTOR = ThreadPoolExecutor(
    max_workers = 2, thread_name_prefix = "inference-response-format"
)


# Lease waiters must not consume default workers needed by the current holder.
_OLLAMA_LEASE_EXECUTOR = ThreadPoolExecutor(
    max_workers = 2, thread_name_prefix = "inference-ollama-lease"
)

# Own workers so a cancel is not queued behind generations blocking the default executor; kept off the loop since native cancel kills a process tree.
_CANCEL_EXECUTOR = ThreadPoolExecutor(max_workers = 2, thread_name_prefix = "inference-cancel")

# Queued renders wait for the one-render slot inside their thread; on the default executor they would hold every worker.
_IMAGE_GENERATE_EXECUTOR_ENV = "UNSLOTH_DIFFUSION_GENERATE_EXECUTOR"
_IMAGE_GENERATE_EXECUTOR = ThreadPoolExecutor(max_workers = 32, thread_name_prefix = "image-generate")


async def _image_generate_in_thread(func, /, *args, **kwargs):
    """``asyncio.to_thread`` (same context copy) on the image-generation pool."""
    if (os.environ.get(_IMAGE_GENERATE_EXECUTOR_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return await asyncio.to_thread(func, *args, **kwargs)
    loop = asyncio.get_running_loop()
    call = functools.partial(contextvars.copy_context().run, func, *args, **kwargs)
    return await loop.run_in_executor(_IMAGE_GENERATE_EXECUTOR, call)


def _loaded_chat_template() -> Optional[str]:
    """Chat template llama-server renders for the loaded GGUF: the override when one is set."""
    try:
        backend = get_llama_cpp_backend()
        return backend.chat_template_override or backend.chat_template
    except Exception:
        return None


_LLAMA_ERROR_BODY_RE = _re.compile(r"llama-server returned \d{3}: (.*)", _re.DOTALL)


def _template_raise_message(error_text: str, chat_template: Optional[str]) -> Optional[str]:
    """A chat-template raise_exception message to surface, but only when it appears
    verbatim in chat_template (simple substring check), so we never leak arbitrary
    llama-server text. Anchors on llama.cpp's "Jinja Exception:" prefix."""
    if not chat_template:
        return None
    # Decode the JSON error body first: it escapes quotes inside the raised message.
    stops = ('"', "\n")
    body = _LLAMA_ERROR_BODY_RE.match(error_text)
    if body:
        try:
            decoded = error_message_from_chunk(json.loads(body.group(1)))
        except ValueError:
            decoded = None
        if decoded:
            error_text, stops = decoded, ("\n",)
    marker = "Jinja Exception:"
    idx = error_text.find(marker)
    if idx == -1:
        return None
    candidate = error_text[idx + len(marker) :]
    # Undecoded, llama-server appends JSON after the message; cut at the first boundary.
    for stop in stops:
        cut = candidate.find(stop)
        if cut != -1:
            candidate = candidate[:cut]
    candidate = candidate.strip()
    return candidate if candidate and candidate in chat_template else None


_LOST_CONNECTION_MSG = (
    "Lost connection to the model server. It may have crashed -- try reloading the model."
)


def _recovery_blocked_reason() -> Optional[str]:
    """Ganjalf: why llama-server was left down after crashing repeatedly, if it was."""
    reason = getattr(get_llama_cpp_backend(), "recovery_blocked_reason", None)
    text = reason() if callable(reason) else None
    return text if isinstance(text, str) else None


_OVERSIZE_TOKENS_RE = _re.compile(
    r"request \((\d+) tokens?\) exceeds the available context size \((\d+) tokens?\)"
)
# 501 is llama-server's not_supported_error (e.g. chat on a decision-only model).
_LLAMA_CLIENT_ERROR_RE = _re.compile(r"llama-server returned (?:4\d\d|501): (.*)", _re.DOTALL)
_LLAMA_SERVER_ERROR_RE = _re.compile(r"llama-server returned 5\d\d: (.*)", _re.DOTALL)


def _friendly_error(exc: Exception) -> str:
    """Extract a user-friendly message from known llama-server errors."""
    if isinstance(exc, context_refusal.ContextBudgetExceeded):
        return str(exc)
    if isinstance(exc, httpx.ReadTimeout):
        if "stopped producing tokens" in str(exc).lower():
            return (
                "The model stopped producing tokens before the response "
                "completed. Try stopping and retrying, or reduce max tokens."
            )
        raise_limit = (
            "For a local GGUF model, increase the first-token waiting limit in Settings > Chat"
        )
        if _finite_positive_float_env(_OPENAI_COMPAT_FIRST_TOKEN_TIMEOUT_ENV, None) is not None:
            raise_limit += f" (API requests use {_OPENAI_COMPAT_FIRST_TOKEN_TIMEOUT_ENV} instead while it is set)"
        return (
            "The model did not produce a first token within the waiting limit. "
            f"{raise_limit}. Otherwise reduce context length, use more GPU offload, or load a smaller model."
        )
    if isinstance(exc, httpx.TimeoutException):
        return "Timed out communicating with the model server. Try again shortly."
    # Any httpx RequestError means llama-server is unreachable: crashed or still starting.
    if isinstance(exc, httpx.RequestError):
        return _recovery_blocked_reason() or _LOST_CONNECTION_MSG
    msg = str(exc)
    m = _OVERSIZE_TOKENS_RE.search(msg)
    if m:
        # llama-server only knows the prompt total; let the fit's diagnosis pick the wording.
        return context_refusal.describe_oversize(int(m.group(1)), int(m.group(2)))
    blocked = _recovery_blocked_reason()
    if blocked and msg == blocked:
        return blocked
    if "Lost connection to llama-server" in msg:
        return blocked or _LOST_CONNECTION_MSG
    template_msg = _template_raise_message(msg, _loaded_chat_template())
    if template_msg:
        return f"An internal error occurred: {template_msg}"
    # After the token-count regex, before the catch-all, so stream failures keep their cause.
    if isinstance(exc, LlamaStreamError):
        return exc.friendly
    client_error = _LLAMA_CLIENT_ERROR_RE.match(msg)
    if client_error:
        body = client_error.group(1)
        try:
            body = error_message_from_chunk(json.loads(body)) or body
        except ValueError:
            pass
        return _friendly_upstream_error(body[:500])
    # Other 5xx stay redacted; media/KV failures are fixed strings that name no path.
    server_error = _LLAMA_SERVER_ERROR_RE.match(msg)
    if server_error:
        try:
            body = error_message_from_chunk(json.loads(server_error.group(1)))
        except ValueError:
            body = None
        if body and (is_media_failure(body) or is_kv_starvation(body)):
            return describe_stream_error(body[:500])
    return "An internal error occurred"


def _friendly_gen_stream_error(value) -> str:
    """Return a client-safe message for typed local generation errors."""
    text = str(value)
    if getattr(value, "public", False):
        return text
    logger.error("Local generation failed: %s", text)
    return safe_error_detail(RuntimeError(text), fallback = "An internal error occurred.")


def _refused_parameter(value) -> Optional[str]:
    param = getattr(value, "openai_param", None)
    return param if getattr(value, "public", False) and param else None


def _friendly_upstream_error(text: str) -> str:
    """Rewrite a grammar compile failure from llama-server into advice; other errors keep their own text."""
    lowered = text.lower()
    if "failed to parse grammar" in lowered:
        return (
            "The model couldn't compile a grammar for this request. A top-level grammar or "
            "json_schema is forwarded as sent, so it must compile in llama-server as written. "
            "Otherwise a tool or response_format schema in the request may carry a constraint "
            "llama-server's grammar engine cannot compile, "
            "which does not depend on the model or quant. Update Ganjalf, which drops the "
            "constraints known to break it, and report the schemas if it still fails."
        )
    return f"llama-server error: {text}"


def _oversize_counts(text: str):
    """Prose counts first, then the structured n_prompt_tokens and n_ctx, which hold the real totals."""
    m = _OVERSIZE_TOKENS_RE.search(text)
    if m:
        return int(m.group(1)), int(m.group(2))
    return _parse_overflow_counts(text)


def _anthropic_upstream_error(text: str, counts_source: Optional[str] = None) -> str:
    """`text` is what the client is told; `counts_source` is the fuller body it came
    from, used only to recover token counts the message itself does not spell out."""
    # KV starvation means retry, not shorten the conversation.
    if is_kv_starvation(text):
        return KV_STARVATION_MESSAGE
    if _classify_llama_generation_error(Exception(text)):
        counts = _oversize_counts(text)
        if counts is None and counts_source:
            counts = _oversize_counts(counts_source)
        if counts:
            # Anthropic head wording clients key on to compact, plus the fit remedy; not a flat shorten, which cannot help if the latest turn or system prompt overflows.
            return (
                f"Prompt is too long: {counts[0]} tokens > {counts[1]} maximum. "
                + context_refusal.oversize_advice(counts[1])
            )
        return (
            "Prompt is too long. Try increasing the Context Length in Model settings, "
            "or shorten the conversation."
        )
    return _friendly_upstream_error(text)


def _clamp_finish_reason(value) -> str:
    """Unknown finish_reason values, including None, become stop so upstream quirks do not leak."""
    return (
        value
        if value
        in (
            "stop",
            "length",
            "tool_calls",
            "content_filter",
            "function_call",
        )
        else "stop"
    )


def _recover_cut_thought(payload) -> Optional[tuple[str, bool, bool]]:
    """When this thread's previous reply ended in a thought the window cut, do not resume it (it
    cannot fit): keep it, cut back a few tokens, as a finished thought (the template writes the
    model's own closing marker), force the reset /compact does, archive it for search_conversation,
    write a transcript, and add the note. Returns (note, searchable, note_is_a_user_turn), or None."""
    if getattr(payload, "context_overflow", None) in ("error", "truncate_middle"):
        return None
    from core.inference import cut_thought
    from models.inference import ChatMessage

    thread_id = getattr(payload, "thread_id", None)
    cut = cut_thought.take(thread_id)
    if cut is None:
        return None
    messages = list(getattr(payload, "messages", None) or [])
    closed = ChatMessage(role = "assistant", content = "", reasoning_content = cut.thought)
    resuming = bool(
        getattr(payload, "continue_final_message", None)
        and _continue_final_message(payload, thought = True)
        and not _continue_final_message(payload)
    )
    if resuming:
        # The automatic continuation resends the cut thought to be resumed: finish it instead.
        messages[-1] = closed
    else:
        # A typed next message: the cut reply before it gets its thought back, finished.
        for index in range(len(messages) - 2, -1, -1):
            message = messages[index]
            if getattr(message, "role", None) != "assistant":
                continue
            if not getattr(message, "content", None) and not getattr(message, "tool_calls", None):
                messages[index] = closed
            break
    payload.continue_final_message = False
    payload.compact_context = True
    payload.context_overflow = "truncate_oldest"
    from state.tool_policy import conversation_recall_allowed

    searchable = bool(
        cut_thought.archive(thread_id, cut.thought)
        and conversation_recall_allowed()
        and _checkpoint_needs_search(payload)
    )
    from core.inference import compaction_transcript

    transcript = compaction_transcript.write(
        thread_id, [message.model_dump(exclude_none = True) for message in messages]
    )
    note = cut_thought.note(searchable, transcript)
    if resuming:
        # The first user turn after the reset: the turns before it are compacted away.
        messages.append(ChatMessage(role = "user", content = note))
    payload.messages = messages
    return note, searchable, resuming


def _continue_final_message(payload, *, thought: bool = False) -> bool:
    """Resume the trailing assistant turn, or start a new turn if none is resumable; thought also resumes a reasoning-only turn (llama-server, MLX)."""
    if not getattr(payload, "continue_final_message", None):
        return False
    messages = getattr(payload, "messages", None) or []
    if not messages:
        return False
    last = messages[-1]
    role = last.get("role") if isinstance(last, dict) else getattr(last, "role", None)
    if role != "assistant":
        return False
    tool_calls = (
        last.get("tool_calls") if isinstance(last, dict) else getattr(last, "tool_calls", None)
    )
    if tool_calls:
        return False
    content = last.get("content") if isinstance(last, dict) else getattr(last, "content", None)
    if isinstance(content, str):
        has_text = bool(content)
    elif isinstance(content, list):
        # No resume point inside an image or tool-result part.
        texts = []
        for part in content:
            part_type = part.get("type") if isinstance(part, dict) else getattr(part, "type", None)
            if part_type != "text":
                return False
            texts.append(
                part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
            )
        has_text = any(texts)
    else:
        has_text = False
    if has_text or not thought:
        return has_text
    reasoning = (
        last.get("reasoning_content")
        if isinstance(last, dict)
        else getattr(last, "reasoning_content", None)
    )
    return isinstance(reasoning, str) and bool(reasoning.strip())


def _reject_unresumable_thought(payload, llama_backend, reject) -> None:
    """An older llama-server would treat the thought as finished and answer after it."""
    if (
        _continue_final_message(payload, thought = True)
        and not _continue_final_message(payload)
        and not getattr(llama_backend, "_resumes_thoughts", True)
    ):
        raise reject(
            400,
            "This llama.cpp build cannot resume a response that stopped mid-thought. "
            "Update Ganjalf Studio for a newer llama.cpp, or use Retry.",
        )


def _reject_audio_output_continuation(payload) -> None:
    """Audio output re-speaks the newest user text, so there is no partial to resume
    from; refuse rather than return a fresh clip labelled as a continuation."""
    if _continue_final_message(payload):
        raise HTTPException(
            status_code = 400,
            detail = "continue_final_message is not supported with audio output.",
        )


def _normalize_stop_sequences(raw):
    """Empty stop strings are dropped, since an empty sequence would end generation at position 0."""
    if isinstance(raw, str):
        return [raw] if raw else None
    if isinstance(raw, list):
        return [s for s in raw if isinstance(s, str) and s] or None
    return None


def _effective_max_tokens(payload):
    """max_completion_tokens wins over the deprecated max_tokens when both are set."""
    return (
        payload.max_completion_tokens
        if payload.max_completion_tokens is not None
        else payload.max_tokens
    )


# Below this there is no room for speech worth returning, so an over-context prompt is a
# client error rather than a one-token generation.
_MIN_SPEECH_OUTPUT_TOKENS = 64

# Backends wrap the text in codec delimiters, so reserve headroom beyond the estimate.
_TTS_PROMPT_FORMAT_RESERVE = 32
_MINIMAX_MUSIC3_DEFAULT_FRAMES = 750
# audio_cpp_backend caps a clip at 240 seconds; 25 frames per second.
_AUDIO_CPP_MUSIC_MAX_FRAMES = 240 * 25
# 24 GB cards report slightly under 24 GiB free when idle; keep the floor below that.
_MINIMAX_MUSIC3_RESIDENT_GB = 23.0
_MINIMAX_PROMPT_OVERFLOW = _re.compile(r"The assembled prompt has \d+ tokens; the maximum is \d+")


def _tts_max_new_tokens(
    payload,
    prompt: Optional[str] = None,
    *,
    audio_type: Optional[str] = None,
    speech_api_default_max_tokens: bool = False,
) -> int:
    """Cap TTS tokens so the prompt and output share the loaded context without overflowing it."""
    moss_generation = audio_type in ("moss_tts_local", "moss_tts_nano")
    # audio.cpp music reads the budget at MiniMax's 25 fps, so it shares MiniMax's defaults.
    music_generation = audio_type in ("minimax_music3", "audiocpp_music")
    context_length = _monitor_context_length() if moss_generation or prompt else None
    token_ceiling = (
        context_length or MOSS_TTS_MAX_FRAMES
        if moss_generation
        else (
            MINIMAX_MUSIC_MAX_FRAMES
            if audio_type == "minimax_music3"
            else (
                _AUDIO_CPP_MUSIC_MAX_FRAMES
                if audio_type == "audiocpp_music"
                else AUDIO_GENERATION_MAX_TOKENS
            )
        )
    )
    budget = min(
        token_ceiling,
        max(1, int(_effective_max_tokens(payload) or 2048)),
    )
    if speech_api_default_max_tokens and music_generation:
        budget = min(budget, _MINIMAX_MUSIC3_DEFAULT_FRAMES)
    if prompt and context_length:
        budget = min(
            budget,
            context_length - _prompt_token_estimate(prompt) - _TTS_PROMPT_FORMAT_RESERVE,
        )
    # Zero remaining budget would yield one token and a useless clip, so routes reject it up front.
    return max(1, budget)


def _speech_budget_exhausted(context_length: int, prompt_tokens: int) -> bool:
    """Whether *prompt_tokens* leaves a context with no room to speak."""
    return context_length - prompt_tokens - _TTS_PROMPT_FORMAT_RESERVE < _MIN_SPEECH_OUTPUT_TOKENS


def _raise_if_prompt_leaves_no_speech_budget(text: str) -> None:
    """Return 400 when the prompt alone fills the context; the budget floor of one token would hide it."""
    context_length = _monitor_context_length()
    if not context_length:
        return
    if _speech_budget_exhausted(context_length, _prompt_token_estimate(text)):
        raise HTTPException(
            status_code = 400,
            detail = (
                f"Input is too long for the loaded model's {context_length}-token context. "
                "Shorten it, or load the model with a larger context."
            ),
        )


_EXTRA_PROMPT_FIELD_AUDIO_TYPES = ("higgs_tts2", "moss_tts_local")


def _speech_prompt_for_budget(audio_type: Optional[str], budget: dict) -> str:
    text = budget.get("text") or ""
    if audio_type not in _EXTRA_PROMPT_FIELD_AUDIO_TYPES:
        return text
    return _native_tts_prompt_for_budget(
        text, audio_type, budget.get("instructions"), budget.get("language")
    )


def _native_tts_prompt_for_budget(
    text: str, audio_type: Optional[str], instructions: Optional[str], language: Optional[str]
) -> str:
    """User-controlled text fields tokenized by native TTS prompt builders."""
    if audio_type == "higgs_tts2":
        instructions = instructions or "Audio is recorded from a quiet room."
    parts = [instructions]
    if audio_type == "moss_tts_local":
        parts.append(language)
    parts.append(text)
    return "\n".join(str(part) for part in parts if part)


def _prompt_token_estimate(prompt: str) -> int:
    """Prefer the loaded tokenizer; the len//3 guess undercounts CJK and emoji badly."""
    try:
        backend = _peek_inference_backend()
        if backend is not None and backend.active_model_name:
            models = getattr(backend, "models", {}) or {}
            info = models.get(backend.active_model_name, {}) if isinstance(models, dict) else {}
            tokenizer = info.get("tokenizer") if isinstance(info, dict) else None
            if tokenizer is not None and hasattr(tokenizer, "encode"):
                count = len(tokenizer.encode(prompt))
                if count > 0:
                    return count
    except Exception:  # noqa: BLE001 - an estimate must never fail the request
        pass
    return _byte_fallback_prompt_tokens(prompt)


def _byte_fallback_prompt_tokens(prompt: str) -> int:
    # UTF-8 bytes conservatively bound the unreachable subprocess/llama-server tokenizers.
    return max(1, len(prompt.encode("utf-8")))


_OPENAI_COMPAT_STREAM_STALL_TIMEOUT_ENV = "UNSLOTH_OPENAI_COMPAT_STREAM_STALL_TIMEOUT"
_OPENAI_COMPAT_STREAM_KEEPALIVE_ENV = "UNSLOTH_OPENAI_COMPAT_STREAM_KEEPALIVE_INTERVAL"
_OPENAI_COMPAT_FIRST_TOKEN_TIMEOUT_ENV = "UNSLOTH_OPENAI_COMPAT_FIRST_TOKEN_TIMEOUT"


def _positive_float_env(env_name: str, default):
    """Parse a positive float from an env var. A parseable non-positive value
    returns ``None`` (0 disables the guarded feature); only unparseable or unset
    values fall back to ``default``."""
    raw_value = os.environ.get(env_name)
    if raw_value is None or not raw_value.strip():
        return default
    try:
        value = float(raw_value.strip())
    except ValueError:
        return default
    return value if value > 0 else None


def _effective_openai_max_tokens_from_values(max_tokens, max_completion_tokens = None):
    """Prefer max_completion_tokens; None when both are omitted, so the context window default applies."""

    def _validate_explicit(value, param: str):
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise HTTPException(
                status_code = 400,
                detail = openai_error_body(
                    f"'{param}' must be an integer.",
                    status = 400,
                    code = "invalid_type",
                    param = param,
                ),
            )
        # Legacy completions spec allows max_tokens=0; only negatives are rejected.
        if value < 0:
            raise HTTPException(
                status_code = 400,
                detail = openai_error_body(
                    f"'{param}' must be at least 0.",
                    status = 400,
                    code = "invalid_value",
                    param = param,
                ),
            )
        return value

    max_tokens = _validate_explicit(max_tokens, "max_tokens")
    max_completion_tokens = _validate_explicit(max_completion_tokens, "max_completion_tokens")
    return max_completion_tokens if max_completion_tokens is not None else max_tokens


def _effective_openai_max_tokens(payload):
    return _effective_openai_max_tokens_from_values(
        getattr(payload, "max_tokens", None),
        getattr(payload, "max_completion_tokens", None),
    )


def _wants_multiple_choices(payload) -> bool:
    return (payload.n or 1) > 1


def _has_openai_tool_history(messages) -> bool:
    for message in messages or []:
        if isinstance(message, dict):
            if message.get("role") == "tool" or message.get("tool_calls"):
                return True
            continue
        if getattr(message, "role", None) == "tool" or getattr(message, "tool_calls", None):
            return True
    return False


def _after_newest_user_turn(messages) -> list:
    messages = list(messages or [])
    roles = [m.get("role") if isinstance(m, dict) else getattr(m, "role", None) for m in messages]
    return messages[len(roles) - roles[::-1].index("user") :] if "user" in roles else messages


def _raise_unsupported_openai_parameter(param: str, message: str) -> None:
    raise HTTPException(
        status_code = 400,
        detail = openai_error_body(
            message,
            status = 400,
            code = "unsupported_parameter",
            param = param,
        ),
    )


def _choice_seed(
    seed: Optional[int],
    choice_index: int,
    *,
    negative_is_random: bool = False,
) -> Optional[int]:
    """Each choice gets its own seed; every value congruent to LLAMA_DEFAULT_SEED (0xFFFFFFFF, not just -1) is the random sentinel."""
    if seed is None or not choice_index:
        return seed
    if not negative_is_random:
        return seed + choice_index
    if (seed & 0xFFFFFFFF) == 0xFFFFFFFF:
        return seed
    return ((seed & 0xFFFFFFFF) + choice_index) % 0xFFFFFFFF


def _raise_unsupported_n(path_label: str, monitor_id: Optional[str] = None) -> None:
    """Pass monitor_id to fail an open row, or a refused generation keeps being reported."""
    message = f"n > 1 is not supported for {path_label}."
    if monitor_id:
        api_monitor.fail(monitor_id, message)
    _raise_unsupported_openai_parameter("n", message)


def _sse_streaming_response(
    content,
    *,
    unstarted_cleanup = None,
    monitor_id = None,
) -> StreamingResponse:
    """Standard SSE headers (no cache, no proxy buffering, one-shot); uses _SameTaskStreamingResponse so Python 3.13 + httpx avoids cancel-scope errors."""
    return _SameTaskStreamingResponse(
        content,
        media_type = "text/event-stream",
        headers = _monitor_response_headers(
            {
                "Cache-Control": "no-cache",
                "Connection": "close",
                "X-Accel-Buffering": "no",
            },
            monitor_id,
        ),
        unstarted_cleanup = unstarted_cleanup,
    )


def _monitor_response_headers(headers: Optional[dict], monitor_id: Optional[str]) -> dict:
    result = dict(headers or {})
    if monitor_id:
        result["X-Unsloth-Monitor-ID"] = monitor_id
    return result


def _is_prefill_progress_only(data) -> bool:
    if not isinstance(data, dict) or not isinstance(data.get("prompt_progress"), dict):
        return False
    if data.get("usage") or _llama_chunk_has_generated_output(data):
        return False
    choices = data.get("choices")
    return not (
        isinstance(choices, list)
        and any(isinstance(c, dict) and c.get("finish_reason") for c in choices)
    )


class _ProgressKeepalive:
    """Stand in ``: prefill-progress`` for dropped progress: feeds the relay idle timer and the durable lease."""

    def __init__(self, interval_s: Optional[float]):
        self._interval_s = interval_s
        self._due = time.monotonic() + interval_s if interval_s else None

    def due(self) -> bool:
        if self._due is None or time.monotonic() < self._due:
            return False
        self._due = time.monotonic() + self._interval_s
        return True


def _openai_stream_error_chunk(exc) -> dict:
    """Mid-stream error chunk: status is already sent, so overflows get code context_length_exceeded."""
    from core.inference.engine_transport import EngineHTTPError

    if isinstance(exc, EngineHTTPError):
        error = _openai_passthrough_error(exc.status_code, exc.body)
        return (
            error.detail
            if isinstance(error.detail, dict)
            else openai_error_body(str(error.detail), status = error.status_code)
        )
    _cls = _classify_llama_generation_error(exc)
    if _cls:
        return openai_error_body(
            _friendly_error(exc),
            status = 400,
            code = "context_length_exceeded",
        )
    if _cls is False:
        return openai_error_body(_friendly_error(exc), status = 400)
    return openai_error_body(_friendly_error(exc), status = 500)


def _context_budget_http_error(exc) -> "HTTPException":
    """Context refusal as the same 400 llama.cpp returns (raised before any token)."""
    return HTTPException(
        status_code = 400,
        detail = openai_error_body(
            _friendly_error(exc),
            status = 400,
            code = "context_length_exceeded",
            param = "messages",
        ),
    )


def _refuse_what_ollama_would_cut(provider_type, truncation, window) -> None:
    """Ollama drops the middle of an oversized prompt (instructions included) instead of refusing it."""
    if (
        provider_type != "ollama"
        or not window
        or not truncation
        or truncation.get("fits", True)
        or int(truncation.get("irreducible_tokens") or 0) < window
    ):
        return
    context_refusal.record_fit({**truncation, "context_length": window})
    raise context_refusal.ContextBudgetExceeded(truncation["irreducible_tokens"], window)


def _openai_stream_error_sse(error: dict) -> str:
    # Flag failed so the middleware does not claim a preview-owned model on a failed stream.
    from core.inference.llama_keepwarm import mark_current_response_failed
    mark_current_response_failed()
    return f"data: {json.dumps(error)}\n\ndata: [DONE]\n\n"


def _openai_stream_error_sse_bytes(error: dict) -> bytes:
    return _openai_stream_error_sse(error).encode("utf-8")


def _openai_passthrough_error(status_code, text) -> "HTTPException":
    """Non-200 passthrough error: overflows become 400 context_length_exceeded; grammar errors get
    advice."""
    if _classify_llama_generation_error(Exception(text)):
        return HTTPException(
            status_code = 400,
            detail = openai_error_body(
                _friendly_error(Exception(text)),
                status = 400,
                code = "context_length_exceeded",
                param = "messages",
            ),
        )
    return HTTPException(
        status_code = status_code,
        detail = _friendly_upstream_error(text[:500]),
    )


_OVERFLOW_TRUNCATE_MAX_RETRIES = 3
# Rest is generation headroom so a near-full prompt cannot cut a tool call mid-JSON.
_OVERFLOW_PROMPT_TARGET_FRACTION = 0.75


def _overflow_truncation_policy(payload) -> Optional[str]:
    requested = getattr(payload, "context_overflow", None)
    if requested is not None:
        return requested if requested in ("truncate_middle", "truncate_oldest") else None
    server_default = os.environ.get("UNSLOTH_CONTEXT_OVERFLOW", "").strip().lower()
    return server_default if server_default in ("truncate_middle", "truncate_oldest") else None


def _rolling_context_policy(payload) -> Optional[str]:
    policy = _overflow_truncation_policy(payload)
    return policy if policy == "truncate_oldest" else None


def _request_context_policy(payload) -> Optional[str]:
    requested = getattr(payload, "context_policy", None)
    if isinstance(requested, str):
        value = requested.strip().lower()
        if value in ("checkpoint", "rolling"):
            return value
    return None


def _request_compaction_headroom_ratio(payload) -> Optional[float]:
    from core.inference.context_window import clamp_compaction_headroom_ratio
    return clamp_compaction_headroom_ratio(getattr(payload, "compaction_headroom_ratio", None))


def _overflow_truncation_requested(payload) -> bool:
    """True when the request (or the UNSLOTH_CONTEXT_OVERFLOW server default,
    for clients that cannot send custom fields) opted into truncation."""
    return _overflow_truncation_policy(payload) is not None


def _context_truncated_sse_chunk(completion_id: str, model_name: str, truncation: dict) -> str:
    # Record the fit `_friendly_error` later reads (see `context_refusal`).
    context_refusal.record_fit(truncation)
    data = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": [],
        "context_truncated": truncation,
    }
    return f"data: {json.dumps(data)}\n\n"


def _quote_cut_sse_chunk(
    completion_id: str,
    model_name: str,
    looped: bool = False,
) -> str:
    # Report the warning separately to preserve llama-server's finish reason.
    data = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": [],
        "quote_cut": True,
        **({"looped": True} if looped else {}),
    }
    return f"data: {json.dumps(data)}\n\n"


def _accumulate_context_truncation(current: Optional[dict], event: dict) -> dict:
    incoming = {key: value for key, value in event.items() if key != "type"}
    # Per-fit event, not `combined`, which sums counters across a tool loop.
    context_refusal.record_fit(incoming)
    if current is None:
        return incoming
    combined = {**current, **incoming}
    for counter in ("dropped_messages", "archived_messages", "recalled_chunks"):
        if counter in current or counter in incoming:
            combined[counter] = int(current.get(counter) or 0) + int(incoming.get(counter) or 0)
    if current.get("prompt_tokens_before") is not None:
        combined["prompt_tokens_before"] = current["prompt_tokens_before"]
    return combined


def _parse_overflow_counts(err_text: str):
    """(n_prompt_tokens, n_ctx) from an exceed_context_size_error body, or
    None. Tolerates \\" around keys (body may be a re-wrapped JSON string)."""
    m_prompt = _re.search(r'n_prompt_tokens\\?"?\s*:\s*(\d+)', err_text)
    m_ctx = _re.search(r'n_ctx\\?"?\s*:\s*(\d+)', err_text)
    if m_prompt and m_ctx:
        return int(m_prompt.group(1)), int(m_ctx.group(1))
    return None


def _truncate_middle_messages(messages: list, keep_ratio: float):
    """Drop whole turn groups from the middle, never system messages, the first group or trailing groups; tool calls stay paired with results."""
    if not messages or keep_ratio >= 1.0:
        return messages, 0

    head: list = []
    idx = 0
    while idx < len(messages) and messages[idx].get("role") in ("system", "developer"):
        head.append(messages[idx])
        idx += 1

    groups: list[list] = []
    for msg in messages[idx:]:
        role = msg.get("role")
        if role == "tool" and groups:
            groups[-1].append(msg)
        elif role == "tool":
            groups.append([msg])  # orphan tool result; treat as its own group
        else:
            groups.append([msg])

    # Anchor group plus the last 3 groups stay.
    protected_tail = min(3, max(1, len(groups) - 1))
    if len(groups) <= 1 + protected_tail:
        return messages, 0

    estimates = {id(msg): _estimate_message_tokens(msg) for msg in messages}
    total_est = sum(estimates[id(msg)] for msg in messages)
    target_est = int(total_est * keep_ratio)

    anchor = groups[0]
    middle = groups[1:-protected_tail]
    tail = groups[-protected_tail:]

    current_est = total_est
    dropped = 0
    # Cursor over ``middle``, not pop(0), to avoid quadratic shifting.
    first_kept = 0
    while first_kept < len(middle) and current_est > target_est:
        victim = middle[first_kept]
        first_kept += 1
        dropped += len(victim)
        current_est -= sum(estimates[id(msg)] for msg in victim)

    if dropped == 0:
        return messages, 0

    new_messages = head + anchor
    kept = [msg for grp in middle[first_kept:] + tail for msg in grp]
    # Merge the seam: strict templates (e.g. Mistral) reject two user turns in a row.
    if kept and new_messages[-1].get("role") == kept[0].get("role") == "user":
        new_messages[-1] = {
            **new_messages[-1],
            "content": _merge_user_content(new_messages[-1].get("content"), kept[0].get("content")),
        }
        kept = kept[1:]
    new_messages.extend(kept)
    return new_messages, dropped


_CLIP_MARKER = "\n[... truncated by context_overflow=truncate_middle ...]\n"
# Generous head+tail first; cut harder if the estimate still misses the target.
_CLIP_KEEP_CHARS = (1500, 400)


def _clip_reasoning_contents(messages: list, keep: int = _CLIP_KEEP_CHARS[-1]) -> int:
    """Clip assistant reasoning before dropping turns; it can sit outside the groups eviction reaches."""
    clipped = 0
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        reasoning = msg.get("reasoning_content")
        if not isinstance(reasoning, str) or len(reasoning) <= 2 * keep + len(_CLIP_MARKER):
            continue
        msg["reasoning_content"] = reasoning[:keep] + _CLIP_MARKER + reasoning[-keep:]
        clipped += 1
    return clipped


def _clip_long_contents(messages: list, target_est: int) -> int:
    """Clip middle-out, tool results first, final message last; message count and roles never change."""

    def _candidates():
        tools = [m for m in messages if m.get("role") == "tool"]
        users = [m for m in messages[:-1] if m.get("role") == "user"]
        last = [messages[-1]] if messages else []
        return tools + users + last

    clipped = 0
    for keep in _CLIP_KEEP_CHARS:
        for msg in _candidates():
            if _estimate_messages_tokens(messages) <= target_est:
                return clipped
            content = msg.get("content")
            if not isinstance(content, str) or len(content) <= 2 * keep + len(_CLIP_MARKER):
                continue
            msg["content"] = content[:keep] + _CLIP_MARKER + content[-keep:]
            clipped += 1
    return clipped


def _apply_overflow_truncation(
    body: dict,
    err_text: str,
    policy: str = "truncate_middle",
) -> bool:
    """Shrink a passthrough body after an upstream context overflow: drop
    middle turn-groups, clip still-oversized contents, clamp ``max_tokens``
    to the generation headroom. Returns False when nothing could shrink."""
    counts = _parse_overflow_counts(err_text)
    messages = body.get("messages") or []
    pre_clip_est = _estimate_messages_tokens(messages)
    clipped = 0 if policy == "truncate_oldest" else _clip_reasoning_contents(messages)
    total_est = _estimate_messages_tokens(messages)
    if counts:
        n_prompt, n_ctx = counts
        prompt_target = _OVERFLOW_PROMPT_TARGET_FRACTION * n_ctx
        if clipped:
            # Server counted pre-clip; rescale so the removed trace is not charged again.
            n_prompt = n_prompt * total_est / max(1, pre_clip_est)
        if clipped and n_prompt <= prompt_target:
            keep_ratio = 1.0
        else:
            keep_ratio = min(0.95, prompt_target / max(1.0, n_prompt))
    else:
        n_ctx = None
        keep_ratio = 0.6  # no counts in the error; cut conservatively
    # Scale the server-token target into char-estimate units.
    target_est = int(total_est * keep_ratio)

    truncate = (
        _truncate_oldest_messages if policy == "truncate_oldest" else _truncate_middle_messages
    )
    new_messages, dropped = truncate(messages, keep_ratio)
    if dropped:
        body["messages"] = new_messages
    if (
        policy != "truncate_oldest"
        and _estimate_messages_tokens(body.get("messages") or []) > target_est
    ):
        clipped += _clip_long_contents(body.get("messages") or [], target_est)
    if not dropped and not clipped:
        return False
    if n_ctx:
        headroom = max(1024, int(n_ctx * (1.0 - _OVERFLOW_PROMPT_TARGET_FRACTION)))
        cur_max = body.get("max_tokens")
        body["max_tokens"] = min(cur_max, headroom) if cur_max else headroom
    logger.warning(
        "context_overflow=%s: dropped %d messages, clipped "
        "%d contents (keep_ratio %.2f); retrying within the real window",
        policy,
        dropped,
        clipped,
        keep_ratio,
    )
    return True


def _apply_measured_overflow_truncation(body: dict, err_text: str, policy: str) -> Optional[int]:
    before = len(body.get("messages") or [])
    if not _apply_overflow_truncation(body, err_text, policy):
        return None
    return max(0, before - len(body.get("messages") or []))


def _passthrough_cut_scope(llama_backend, body: dict) -> tuple:
    # A cut measured under another model, window or tool catalogue does not carry over.
    tools = sorted(
        str(((tool or {}).get("function") or {}).get("name")) for tool in body.get("tools") or []
    )
    # getattr, as the rest of this module reads the backend: not every backend object carries both.
    return (
        "passthrough",
        getattr(llama_backend, "model_identifier", None),
        getattr(llama_backend, "context_length", None),
        tuple(tools),
    )


def _replay_passthrough_cut(
    body: dict, policy: Optional[str], context_length: Optional[int], scope
) -> int:
    """Apply this conversation's last cut before sending, while the uncut request would still overflow."""
    if policy != "truncate_oldest" or not context_length:
        return 0
    messages = body.get("messages") or []
    # Tool schemas render into the prompt too, and an agent's can be most of it. Images are media, not prompt text.
    estimate = (
        _estimate_messages_tokens(messages_without_unpriced_media(messages))
        + len(json.dumps(body.get("tools") or [], default = str)) // 4
    )
    if estimate <= _OVERFLOW_PROMPT_TARGET_FRACTION * context_length:
        return 0
    from core.inference import prefix_boundary

    remembered = prefix_boundary.recall(messages, scope)
    if not remembered:
        return 0
    cut, dropped = _truncate_oldest_messages(messages, 1.0, min_dropped = remembered)
    if dropped:
        body["messages"] = cut
    return dropped


def _remember_passthrough_cut(
    original: list, body: dict, policy: Optional[str], dropped: int, scope
) -> None:
    if policy != "truncate_oldest" or dropped <= 0:
        return
    from core.inference import prefix_boundary
    prefix_boundary.remember(original, body.get("messages") or [], dropped, scope)


async def _prepare_passthrough_cut(llama_backend, body: dict, policy: Optional[str]):
    """(uncut messages, cut scope, messages a remembered cut dropped). Only truncate_oldest
    remembers cuts, so every other policy skips the copy, the scope and the thread hop."""
    if policy != "truncate_oldest":
        return None, None, 0
    uncut = list(body.get("messages") or [])
    scope = _passthrough_cut_scope(llama_backend, body)
    # Off the event loop: the history can hold megabytes of images.
    dropped = await asyncio.to_thread(
        _replay_passthrough_cut, body, policy, getattr(llama_backend, "context_length", None), scope
    )
    return uncut, scope, dropped


def _anthropic_stream_error_event(exc, *, force: bool = False):
    """Return an Anthropic in-band stream error event when one is useful."""
    # Flag failed even when returning None: middleware must not claim a preview-owned model.
    from core.inference.llama_keepwarm import mark_current_response_failed

    mark_current_response_failed()
    _cls = _classify_llama_generation_error(exc)
    if _cls is None and not force:
        return None
    status = 400 if _cls is not None else 500
    return build_anthropic_sse_event(
        "error",
        anthropic_error_body(_friendly_error(exc), status = status),
    )


def _json_dumps_safe(value) -> Optional[str]:
    """`json.dumps` for count recovery only; never raises on an odd payload."""
    try:
        return json.dumps(value)
    except (TypeError, ValueError):
        return None


def _anthropic_upstream_stream_error_event(text: str, counts_source: Optional[str] = None):
    """In-band error for a failed 200 stream; oversize refusals keep their wording, not a generic error."""
    from core.inference.llama_keepwarm import mark_current_response_failed

    mark_current_response_failed()
    over = bool(_classify_llama_generation_error(Exception(text)))
    return build_anthropic_sse_event(
        "error",
        anthropic_error_body(
            _anthropic_upstream_error(text, counts_source = counts_source),
            status = 400 if over else 500,
        ),
    )


def _drop_parallel_tool_call_deltas(chunk) -> bool:
    """In-place: drop tool_call deltas whose index >= 1 from a parsed OpenAI
    streaming chunk so only the first tool call survives (parallel_tool_calls=false
    / disable_parallel_tool_use, best-effort). Returns True if anything changed."""
    if not isinstance(chunk, dict):
        return False
    changed = False
    for ch in chunk.get("choices") or []:
        delta = ch.get("delta") or {}
        tcs = delta.get("tool_calls")
        if isinstance(tcs, list):
            kept = [tc for tc in tcs if isinstance(tc, dict) and (tc.get("index") or 0) == 0]
            if len(kept) != len(tcs):
                delta["tool_calls"] = kept
                changed = True
    return changed


def _add_empty_content_to_reasoning_deltas(chunk: dict) -> bool:
    """Strict OpenAI clients drop reasoning-only deltas, so add empty content beside reasoning_content."""
    changed = False
    choices = chunk.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        if "reasoning_content" in delta and "content" not in delta:
            delta["content"] = ""
            changed = True
    return changed


def _normalize_openai_passthrough_sse_line(
    raw_line: str, *, cap_parallel_tool_calls: bool = False
) -> str:
    """Relay comments, [DONE] and unparsable lines as-is; re-serialize only when a compat fix applies."""
    return _normalize_openai_passthrough_sse_line_and_data(
        raw_line, cap_parallel_tool_calls = cap_parallel_tool_calls
    )[0]


_SSE_LINE_UNPARSED = object()


def _normalize_openai_passthrough_sse_line_and_data(
    raw_line: str, *, cap_parallel_tool_calls: bool = False
) -> tuple[str, Any]:
    """The normalized line plus its decoded JSON when the check had to parse it, so the relay need not."""
    if not raw_line.startswith("data:"):
        return raw_line, _SSE_LINE_UNPARSED
    # Fast path: skip the JSON parse when neither key appears in the line.
    if '"reasoning_content"' not in raw_line and not (
        cap_parallel_tool_calls and '"tool_calls"' in raw_line
    ):
        return raw_line, _SSE_LINE_UNPARSED
    payload = raw_line[len("data:") :].lstrip()
    if payload.strip() in ("", "[DONE]"):
        return raw_line, _SSE_LINE_UNPARSED
    try:
        obj = json.loads(payload)
    except Exception:
        return raw_line, _SSE_LINE_UNPARSED
    if not isinstance(obj, dict):
        return raw_line, obj
    changed = _add_empty_content_to_reasoning_deltas(obj)
    if cap_parallel_tool_calls and _drop_parallel_tool_call_deltas(obj):
        changed = True
    if not changed:
        return raw_line, obj
    return "data: " + json.dumps(obj, separators = (",", ":"), ensure_ascii = False), obj


def _prompt_tokens_details(upstream):
    """Surface llama-server's real ``cached_tokens`` (KV-cache prompt hits) while
    keeping the full OpenAI ``prompt_tokens_details`` shape. Defaults to zero when
    the upstream usage doesn't carry it, so the field is always present."""
    out = {"cached_tokens": 0, "audio_tokens": 0}
    if isinstance(upstream, dict):
        out.update({k: v for k, v in upstream.items() if v is not None})
    return out


def _wants_stream_usage(payload) -> bool:
    return bool((payload.stream_options or {}).get("include_usage"))


def _is_openai_usage_only_sse(line: str) -> bool:
    """Matches only standalone empty-choices usage chunks; content chunks with inline usage must relay."""
    if not isinstance(line, str) or not line.startswith("data:"):
        return False
    # Hot path: skip the parse unless the line literally contains the usage key.
    if '"usage"' not in line:
        return False
    body = line[len("data:") :].strip()
    if not body or body == "[DONE]":
        return False
    try:
        obj = json.loads(body)
    except Exception:
        return False
    return (
        isinstance(obj, dict)
        and obj.get("usage") is not None
        and isinstance(obj.get("choices"), list)
        and not obj["choices"]
    )


_OPENAI_PASSTHROUGH_TERMINAL_GRACE_S = 2.0
_OPENAI_INTERNAL_USAGE_GRACE_S = 0.25
_SSE_DONE_LINE = "data: [DONE]"
_SSE_DONE_CHUNK = "data: [DONE]\n\n"


def _openai_passthrough_sse_line_terminal_state(raw_line: str) -> Optional[str]:
    """Detect the final chunk so the stream closes, since llama-server may omit the [DONE] sentinel."""
    if not raw_line.startswith("data:"):
        return None
    data_str = raw_line[5:].lstrip()
    if data_str == "[DONE]":
        return "done"
    try:
        data = json.loads(data_str)
    except json.JSONDecodeError:
        return None
    return _openai_passthrough_terminal_state_from_data(data)


def _openai_passthrough_terminal_state_from_data(data) -> Optional[str]:
    """Dict-level core of ``_openai_passthrough_sse_line_terminal_state`` for
    callers that already parsed the chunk (avoids a re-parse per relayed line)."""
    if not isinstance(data, dict):
        return None
    if _monitor_openai_error_message(data):
        return "error"
    choices = data.get("choices")
    if isinstance(choices, list):
        if not choices and isinstance(data.get("usage"), dict):
            return "usage"
        for choice in choices:
            if isinstance(choice, dict) and choice.get("finish_reason") is not None:
                return "finish"
    elif isinstance(data.get("usage"), dict):
        return "usage"
    return None


def _openai_stream_usage_chunk(
    payload, completion_id, created, model_name, stream_usage, stream_timings
):
    """Build the final OpenAI-standard usage chunk (choices=[], usage populated)
    for a chat stream. Returns the SSE ``data:`` line, or None when the client
    did not opt in via ``stream_options.include_usage`` (or no usage exists)."""
    if not _wants_stream_usage(payload):
        return None
    if not (stream_usage or stream_timings):
        return None
    _usage = stream_usage or {}
    _prompt_tokens = _usage.get("prompt_tokens") or 0
    _completion_tokens = _usage.get("completion_tokens") or 0
    _total_tokens = _usage.get("total_tokens") or (_prompt_tokens + _completion_tokens)
    usage_chunk = ChatCompletionChunk(
        id = completion_id,
        created = created,
        model = model_name,
        choices = [],
        usage = CompletionUsage(
            prompt_tokens = _prompt_tokens,
            completion_tokens = _completion_tokens,
            total_tokens = _total_tokens,
            prompt_tokens_details = _prompt_tokens_details(_usage.get("prompt_tokens_details")),
            context_tokens = _usage.get("context_tokens"),
        ),
        timings = stream_timings,
    )
    return f"data: {usage_chunk.model_dump_json(exclude_none = True)}\n\n"


def _chat_chunk_sse(completion_id, created, model_name, *, delta, finish_reason) -> str:
    """One ``ChatCompletionChunk`` as an SSE ``data:`` line. The role / content /
    final chunks every in-process streamer emits differ only in their ``delta``
    and ``finish_reason``."""
    chunk = ChatCompletionChunk(
        id = completion_id,
        created = created,
        model = model_name,
        choices = [ChunkChoice(delta = delta, finish_reason = finish_reason)],
    )
    return f"data: {chunk.model_dump_json(exclude_none = True)}\n\n"


def _chat_role_chunk(completion_id, created, model_name) -> str:
    """Opening assistant-role chunk for a chat stream."""
    return _chat_chunk_sse(
        completion_id,
        created,
        model_name,
        delta = ChoiceDelta(role = "assistant"),
        finish_reason = None,
    )


def _chat_content_chunk(completion_id, created, model_name, text) -> str:
    """A content-delta chunk carrying ``text``."""
    return _chat_chunk_sse(
        completion_id,
        created,
        model_name,
        delta = ChoiceDelta(content = text),
        finish_reason = None,
    )


def _speech_reply_audio(item: dict) -> dict:
    """A backend speech item as the message / delta ``audio`` part (OpenAI's field, carrying the WAV inline)."""
    return {"data": item.get("speech"), "format": "wav", "sample_rate": item.get("sample_rate")}


def _chat_reasoning_chunk(completion_id, created, model_name, text) -> str:
    """Reasoning delta with empty content alongside, so strict OpenAI adapters do not drop it."""
    return _chat_chunk_sse(
        completion_id,
        created,
        model_name,
        delta = ChoiceDelta(content = "", reasoning_content = text),
        finish_reason = None,
    )


def _chat_final_chunk(completion_id, created, model_name, finish_reason) -> str:
    """Terminal stop chunk (empty delta) carrying the finish reason."""
    return _chat_chunk_sse(
        completion_id,
        created,
        model_name,
        delta = ChoiceDelta(),
        finish_reason = finish_reason,
    )


def _stats_finish_reason(
    stats,
    default: str = "stop",
    *,
    token_budget: int | None = None,
) -> str:
    """Trust the backend finish_reason; a count at the cap cannot tell stop from exhaustion. Callers whose backend says stop at cap may pass the budget."""
    if not isinstance(stats, dict):
        return default
    if stats.get("finish_reason") in ("stop", "length"):
        return stats["finish_reason"]
    if stats.get("truncated"):
        return "length"
    usage = stats.get("usage")
    completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if (
        token_budget is not None
        and isinstance(completion_tokens, int)
        and not isinstance(completion_tokens, bool)
        and completion_tokens >= token_budget
    ):
        return "length"
    return default


def _safetensors_finish_reason(stats, payload, *, is_mlx: bool, durable_run: bool) -> str:
    """Normalize MLX's stop-at-cap only for server-owned Studio runs."""
    token_budget = _effective_openai_max_tokens(payload) if is_mlx and durable_run else None
    return _stats_finish_reason(stats, token_budget = token_budget)


def _chat_tool_calls_chunk(completion_id, created, model_name, tool_calls) -> str:
    """Delta chunk carrying OpenAI tool-call deltas (sibling of ``_chat_content_chunk``)."""
    return _chat_chunk_sse(
        completion_id,
        created,
        model_name,
        delta = ChoiceDelta(tool_calls = tool_calls),
        finish_reason = None,
    )


def _sf_heal_events_to_sse(
    events,
    completion_id,
    created,
    model_name,
    state,
    parallel_tool_calls,
    monitor_id = None,
):
    """parallel_tool_calls False caps promotion at one call; the monitor never sees healed-away markup."""
    lines = []
    for kind, value in events:
        if kind == "text":
            if value:
                lines.append(_chat_content_chunk(completion_id, created, model_name, value))
                api_monitor.append_reply(monitor_id, value)
            continue
        if parallel_tool_calls is False and state["idx"] >= 1:
            continue
        lines.append(
            _chat_tool_calls_chunk(
                completion_id,
                created,
                model_name,
                [
                    {
                        "index": state["idx"],
                        "id": value["id"],
                        "type": "function",
                        "function": value["function"],
                    }
                ],
            )
        )
        _fn = value.get("function") or {}
        api_monitor.append_reply(
            monitor_id,
            ("[tool_calls] " if state["idx"] == 0 else "; ")
            + f"{_fn.get('name', '')}({_fn.get('arguments', '')})",
        )
        state["idx"] += 1
    return lines


def _rewrite_cmpl_id(raw: bytes) -> bytes:
    """Rewrite llama-server's chat-style ``chatcmpl-`` ids to the ``cmpl-``
    prefix OpenAI's legacy /v1/completions use. Anchored on the ``"id":`` key
    (both spacing variants) so the rest of the body stays byte-exact."""
    return raw.replace(b'"id":"chatcmpl-', b'"id":"cmpl-').replace(
        b'"id": "chatcmpl-', b'"id": "cmpl-'
    )


def _cmpl_stream_event_out(event: bytes, include_usage: bool) -> Optional[bytes]:
    """Rewrite chatcmpl- ids to cmpl-; strip usage unless include_usage was requested, even when inline."""
    if include_usage:
        return _rewrite_cmpl_id(event)
    lines = event.split(b"\n")
    changed = False
    for i, ln in enumerate(lines):
        if not ln.startswith(b"data:"):
            continue
        payload = ln[len(b"data:") :].strip()
        if not payload or payload == b"[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        if not isinstance(obj, dict) or obj.get("usage") is None:
            continue
        # Standalone usage-only chunk (chat-style) -> drop the whole event.
        if obj.get("choices") == []:
            return None
        # Usage on a content/finish chunk (completions-style) -> strip it.
        obj.pop("usage", None)
        lines[i] = b"data: " + json.dumps(obj, separators = (",", ":")).encode("utf-8")
        changed = True
    return _rewrite_cmpl_id(b"\n".join(lines) if changed else event)


def _classify_llama_generation_error(exc: Exception) -> Optional[bool]:
    """Checked before the substring test: KV starvation says context window but is no overflow; clients would compact a conversation that was never too long."""
    if isinstance(exc, context_refusal.ContextBudgetExceeded):
        return True
    if isinstance(exc, LlamaStreamError):
        # Only oversize is an overflow; others stay None (500) so clients retry.
        return True if exc.context_oversize else None
    msg = str(exc)
    msg_l = msg.lower()
    # Raw upstream KV starvation text trips the substring test below while meaning the opposite.
    if is_kv_starvation(msg):
        return None
    if "n_ctx" in msg_l or (
        "context" in msg_l and any(t in msg_l for t in ("exceed", "length", "window", "too long"))
    ):
        return True
    if _re.search(r"llama-server returned (4\d\d)", msg):
        return False
    return None


# Add backend directory to path
backend_path = Path(__file__).parent.parent.parent
if str(backend_path) not in sys.path:
    sys.path.insert(0, str(backend_path))

try:
    from core.inference import get_inference_backend
    from core.inference.llama_cpp import (
        GgufDownloadCancelled,
        GgufLoadIntent,
        LlamaCppBackend,
        _DEFAULT_FIRST_TOKEN_TIMEOUT_S,
        _DEFAULT_MAX_TOKENS_FLOOR,
        _DEFAULT_STREAM_STALL_TIMEOUT_S,
        _apply_seeded_llama_request,
        _emitted_n_batch,
        _extra_args_draft_device_pin,
        _extra_args_n_ubatch,
        _hf_offline_if_unreachable,
        _hf_offline_if_unreachable_for,
        _kv_bytes_per_elem,
        _kv_unified_from_args,
        _planned_flash_attn_state,
        _planned_main_cache_types,
        _planned_scratch_cache_type,
        _reserved_flash_attn_state,
        _swa_full_from_args_or_env,
        detect_reasoning_flags,
    )
    from core.inference.llama_server_args import (
        _effective_tensor_parallel,
        drop_managed_flags,
        extra_args_disable_mmproj,
        parse_gpu_layers_override,
        parse_reasoning_budget_message_override,
        parse_reasoning_budget_override,
        parse_split_mode_override,
        parse_tensor_split_override,
        resolve_reasoning_budget,
        resolve_reasoning_budget_message,
        resolve_tensor_parallel,
        strip_shadowing_flags,
        validate_extra_args,
    )
    from core.inference.tensor_fallback import load_with_tensor_fallback
    from utils.models import ModelConfig
    from utils.paths import is_local_path
    from utils.inference import load_inference_config
    from utils.models.model_config import (
        _local_gguf_companion_search_root,
        colocated_split_shards,
        detect_dflash_file,
        detect_dspark_file,
        detect_mtp_file,
        load_model_defaults,
        shared_hub_model_info,
    )
    from utils.native_path_leases import (
        NativePathLeaseError,
        display_label_for_native_path,
        is_registered_native_path_label,
        native_gguf_companion_parent_allowed,
        redact_native_paths,
        verify_native_path_lease,
    )
except ImportError:
    parent_backend = backend_path.parent / "backend"
    if str(parent_backend) not in sys.path:
        sys.path.insert(0, str(parent_backend))
    from core.inference import get_inference_backend
    from core.inference.llama_cpp import (
        GgufDownloadCancelled,
        GgufLoadIntent,
        LlamaCppBackend,
        _DEFAULT_FIRST_TOKEN_TIMEOUT_S,
        _DEFAULT_MAX_TOKENS_FLOOR,
        _DEFAULT_STREAM_STALL_TIMEOUT_S,
        _apply_seeded_llama_request,
        _emitted_n_batch,
        _extra_args_draft_device_pin,
        _extra_args_n_ubatch,
        _hf_offline_if_unreachable,
        _hf_offline_if_unreachable_for,
        _kv_bytes_per_elem,
        _kv_unified_from_args,
        _planned_flash_attn_state,
        _planned_main_cache_types,
        _planned_scratch_cache_type,
        _reserved_flash_attn_state,
        _swa_full_from_args_or_env,
        detect_reasoning_flags,
    )
    from core.inference.llama_server_args import (
        _effective_tensor_parallel,
        drop_managed_flags,
        extra_args_disable_mmproj,
        parse_gpu_layers_override,
        parse_reasoning_budget_message_override,
        parse_reasoning_budget_override,
        parse_split_mode_override,
        parse_tensor_split_override,
        resolve_reasoning_budget,
        resolve_reasoning_budget_message,
        resolve_tensor_parallel,
        strip_shadowing_flags,
        validate_extra_args,
    )
    from core.inference.tensor_fallback import load_with_tensor_fallback
    from utils.models import ModelConfig
    from utils.paths import is_local_path
    from utils.inference import load_inference_config
    from utils.models.model_config import (
        _local_gguf_companion_search_root,
        colocated_split_shards,
        detect_dflash_file,
        detect_dspark_file,
        detect_mtp_file,
        load_model_defaults,
        shared_hub_model_info,
    )
    from utils.native_path_leases import (
        NativePathLeaseError,
        display_label_for_native_path,
        is_registered_native_path_label,
        native_gguf_companion_parent_allowed,
        redact_native_paths,
        verify_native_path_lease,
    )


def _llama_non_streaming_generation_timeout() -> httpx.Timeout:
    return httpx.Timeout(
        _DEFAULT_FIRST_TOKEN_TIMEOUT_S,
        read = socket_timeout(_first_token_timeout_s(whole_reply = True)),
    )


def _llama_streaming_generation_timeout() -> httpx.Timeout:
    return httpx.Timeout(
        _DEFAULT_FIRST_TOKEN_TIMEOUT_S, read = socket_timeout(_first_token_timeout_s())
    )


def _set_stream_response_read_timeout(
    response: httpx.Response, read_timeout_s: Optional[float] = _DEFAULT_STREAM_STALL_TIMEOUT_S
) -> None:
    # read_timeout_s=None (stall guard off) waits indefinitely, so no stale first-token deadline fires.
    try:
        timeout_ext = response.request.extensions.get("timeout")
        if isinstance(timeout_ext, dict):
            timeout_ext["read"] = read_timeout_s
    except Exception:
        pass


_STREAM_DISCONNECT_POLL_TIMEOUT_S = 0.25
_OPENAI_PASSTHROUGH_PREHEADER_STATUS_WINDOW_S = 0.1
_OPENAI_PASSTHROUGH_PENDING_RESPONSE_KEEPALIVE_S = 5.0
_OPENAI_PASSTHROUGH_SSE_KEEPALIVE = ": keep-alive\n\n"
# Whole comment frame incl. blank line: a bare line glues onto the next frame and is dropped; blank line yields empty events only if upstream sends id.


class _LlamaStreamKeepalive:
    """Pump wake-up, translated per call site and never treated as an upstream
    item (no stream state, healer or monitor). An object, not the comment
    string: every site filters relayed lines on ``startswith("data:")``."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<llama-stream-keepalive>"


_LLAMA_STREAM_KEEPALIVE = _LlamaStreamKeepalive()
# Yielded once by stream_response(announce_dispatch = True) right after the request is sent.
_LLAMA_STREAM_DISPATCHED = object()
# Lets a client tell "queued" from "backend silent"; SSE comments, so readers ignore both.
_OPENAI_ADMISSION_SSE_WAIT = ": admission-wait\n\n"
# Paired with the above: the slot is ours, so a suspended client clock starts now.
_OPENAI_ADMISSION_SSE_DONE = ": admission-done\n\n"
# A server-side tool still running, unlike a stall keep-alive: durable runs renew their lease on it.
_OPENAI_TOOL_HEARTBEAT_SSE = ": tool-heartbeat\n\n"
# Prefill advancing with nothing to stream; renews the lease like the tool heartbeat.
_OPENAI_PREFILL_PROGRESS_SSE = ": prefill-progress\n\n"
_OPENAI_LLAMA_ADMISSION_POLL_S = 0.25
# Request.is_disconnected() can swallow cancel(), so teardown abandons the task after this.
_TEARDOWN_TASK_STOP_TIMEOUT_S = 5.0
_TEARDOWN_TASK_RECANCEL_S = 0.01
# Keeps proxies alive during idle tool-loop gaps (Cloudflare drops idle at ~100s).
_LOCAL_TOOL_STREAM_STALL_KEEPALIVE_S = 15.0
# How often a UI stream looks for new prefill progress while the generator is silent.
_LIVE_PROGRESS_POLL_S = 0.25
_LIVE_DECODE_FRAME_INTERVAL_S = 0.25
_APPROVAL_CACHE_RECLAIM_POLL_S = 0.25


def _openai_llama_admission_capacity(request: Optional[Request], llama_backend = None) -> int:
    """Slots from the loaded backend, which may lower --parallel at load; app state is only a fallback."""
    slots = _positive_int_or_none(getattr(llama_backend, "effective_parallel_slots", None))
    if slots is not None:
        return slots
    try:
        slots = getattr(request.app.state, "llama_parallel_slots", None)
    except Exception:
        slots = None
    return _positive_int_or_none(slots) or 1


def _openai_llama_admission_budget(llama_backend) -> Optional[int]:
    """Prefer aggregate KV total (context_length is per-slot after read-back, undercounts N-fold); else context_length; None means slot-only admission."""
    total = _positive_int_or_none(getattr(llama_backend, "_kv_cache_context_total", None))
    return total or _positive_int_or_none(getattr(llama_backend, "context_length", None))


def _openai_llama_admission_can_yield(llama_backend) -> bool:
    """Yield only where llama-server clears idle slot KV; under kv-unified without cache-idle-slots cells stay, so yielding would double-promise capacity."""
    return bool(getattr(llama_backend, "idle_slot_clearing_active", False))


def _openai_llama_admission_extra_prompt_tokens(payload) -> int:
    """Count system, tools and instructions outside messages; JSON schemas use the dense token rate."""
    extra = 0
    for attribute in ("system", "tools", "tool_choice", "instructions"):
        value = getattr(payload, attribute, None)
        if value is None or isinstance(value, (bool, int, float)):
            continue
        try:
            text = value if isinstance(value, str) else json.dumps(value, default = str)
        except Exception:
            continue
        if text:
            extra += estimate_messages_tokens_dense([{"role": "system", "content": text}])
    return extra


# Default per-image upper bound (llama.cpp Qwen-VL); a load may raise it (_openai_llama_admission_image_tokens); under-reserving overcommits KV.
_OPENAI_LLAMA_ADMISSION_IMAGE_EMBEDDING_CAP = 4096
_OPENAI_LLAMA_ADMISSION_IMAGE_WRAPPER_TOKENS = 128
_OPENAI_LLAMA_ADMISSION_IMAGE_TOKENS = (
    _OPENAI_LLAMA_ADMISSION_IMAGE_EMBEDDING_CAP + _OPENAI_LLAMA_ADMISSION_IMAGE_WRAPPER_TOKENS
)

# Upper bound: no mtmd audio projector emits over 25 embeddings per second.
# 30 s: Whisper-style preprocessing appends 30 s of silence before cutting 30 s windows.
_OPENAI_LLAMA_ADMISSION_AUDIO_TOKENS_PER_SECOND = 25
_OPENAI_LLAMA_ADMISSION_AUDIO_WINDOW_SECONDS = 30

# An estimate, not a bound: an uncapped plain chat can still overrun a full cache.
_OPENAI_LLAMA_ADMISSION_UNSTATED_OUTPUT_TOKENS = (
    _positive_int_or_none(os.environ.get("UNSLOTH_LLAMA_ADMISSION_UNSTATED_OUTPUT_TOKENS")) or 1024
)


def _openai_llama_admission_context_window(llama_backend) -> Optional[int]:
    """One slot, which under ``--no-kv-unified`` is 1/N of the aggregate budget."""
    return _positive_int_or_none(getattr(llama_backend, "context_length", None))


def _openai_llama_admission_output_allowance(
    cap: Optional[int],
    *,
    budget: int,
    prompt_tokens: int,
    context_window: Optional[int] = None,
    share: Optional[int] = None,
) -> int:
    """Cap at or above the window means unstated; charging the window serialises the queue, so cost at most the fair share when one is known."""
    window = context_window or budget
    if cap is not None and cap < window:
        return cap
    # Clamped to the WINDOW: a request cannot occupy more KV than its own slot holds.
    allowance = min(_OPENAI_LLAMA_ADMISSION_UNSTATED_OUTPUT_TOKENS, max(0, window - prompt_tokens))
    if share is not None and share > prompt_tokens:
        allowance = min(allowance, share - prompt_tokens)
    return allowance


# What a conversation with tools may add before it is priced again, at its next round.
_TOOL_LOOP_GROWTH_TOKENS = 8192


def _tool_loop_reservation(
    prompt_tokens: int, output_tokens: int, *, budget: int, capacity: int, can_yield: bool
) -> int:
    """Ganjalf: what a conversation with tools holds of the shared context. It held a slot's whole share,
    half of the window with two slots, from its first word: beside a job of 80,000 tokens a small chat
    that had tools at hand waited for the whole job. Now it holds what it fills, and room for a few
    rounds of growth (a quarter of what it has, 8,192 at least), up to that share; each round prices it
    again. Where a conversation that outgrows its place cannot step aside, or if the user asks for it
    (GANJALF_TOOL_RESERVE=share), the share, as before."""
    share = max(1, budget // max(1, capacity))
    needed = prompt_tokens + max(0, output_tokens)
    if capacity > 1 and can_yield and os.environ.get("GANJALF_TOOL_RESERVE") != "share":
        growth = max(_TOOL_LOOP_GROWTH_TOKENS, prompt_tokens // 4)
        return max(1, min(budget, max(needed, min(share, needed + growth))))
    return max(1, min(budget, max(share, needed)))


def _extra_args_image_max_tokens(extra_args) -> Optional[int]:
    """Return the effective ``--image-max-tokens`` value."""
    from core.inference.llama_server_args import extra_args_image_max_tokens
    return extra_args_image_max_tokens(extra_args)


# Per image-tower caps from llama.cpp set_limit_image_tokens; absent families use the default.
_MMPROJ_IMAGE_TOKEN_MAX = {
    "qwen2vl_merger": 4096,
    "qwen2.5vl_merger": 4096,
    "qwen3vl_merger": 4096,
    "glm4v": 4096,
    "kimik25": 4096,
    "muse-glimmer": 4096,
    "youtuvl": 62500,
    "hunyuanvl": 16384,
    "pixtral": 1024,
    "lightonocr": 1024,
    "kimivl": 1024,
    "minimax_m3": 576,
    "gemma4v": 1120,
    "gemma4uv": 1120,
    "lfm2": 256,
}


def _openai_llama_admission_image_tokens(llama_backend) -> int:
    """Per-image KV cost: the larger of projector figure and --image-max-tokens, since llama-server ignores the flag on fixed-resolution projectors."""
    if getattr(llama_backend, "is_vision", True) is False:
        return 0
    projector = getattr(llama_backend, "_mmproj_projector_type", None)
    known = _MMPROJ_IMAGE_TOKEN_MAX.get(str(projector).strip().lower()) if projector else None
    cap = max(
        known or _OPENAI_LLAMA_ADMISSION_IMAGE_EMBEDDING_CAP,
        _extra_args_image_max_tokens(getattr(llama_backend, "_extra_args", None)) or 0,
    )
    return cap + _OPENAI_LLAMA_ADMISSION_IMAGE_WRAPPER_TOKENS


_ADMISSION_IMAGE_PART_TYPES = ("image_url", "image")
# Both spellings: tool-loop recost runs after _translate_video_parts renames the part; video_url alone would price base64 video as prompt text.
_ADMISSION_VIDEO_PART_TYPES = ("video_url", "input_video")


def _openai_llama_admission_compact_image_part(part: dict) -> dict:
    """Swap image base64 for a marker but keep the wrapper; that JSON is real prompt text."""
    if part.get("type") == "image":
        source = part.get("source")
        compact_source = {"type": "base64", "data": "[image]"}
        if isinstance(source, dict) and source.get("media_type") is not None:
            compact_source["media_type"] = source["media_type"]
        return {"type": "image", "source": compact_source}

    image_url = part.get("image_url")
    compact_image_url = {"url": "[image]"}
    if isinstance(image_url, dict) and image_url.get("detail") is not None:
        compact_image_url["detail"] = image_url["detail"]
    return {"type": "image_url", "image_url": compact_image_url}


def _mcp_replay_uncapped(payload) -> bool:
    """A compacting GGUF chat keeps every tool picture: its tool loop does too and lets the fit make
    room, so the follow-up prompt matches what the loop last sent (#18231)."""
    return payload is not None and _rolling_context_policy(payload) == "truncate_oldest"


def _openai_llama_admission_messages_for_estimate(
    messages,
    *,
    vision: bool = True,
    uncapped: bool = False,
) -> tuple[list[dict], int]:
    """Strip image bytes before estimating text; mtmd token counts follow the model, not base64 size."""
    estimate_messages = []
    image_parts = 0
    # Envelope images charged separately so attachments beyond promote_history's cap still count.
    envelope_image_parts = 0
    # Unnamed results tied to non-MCP calls are never promoted, so do not charge them.
    _resolved = _mcp_resolve_tool_names(messages)
    for _index, message in enumerate(messages):
        # exclude_none, or unset optionals serialise as null and get priced as prompt text.
        message_dict = (
            message if isinstance(message, dict) else message.model_dump(exclude_none = True)
        )
        estimate_message = dict(message_dict)
        content = message_dict.get("content")
        if message_dict.get("role") == "tool" and isinstance(content, str):
            # MCP envelope becomes projector images later: strip the base64 and charge images instead.
            head, envelope_images = split_mcp_images(content)
            if envelope_images:
                # Generation strips the suffix for everyone, so it is never priced
                # as prompt text.
                estimate_message["content"] = head
                # Charge only images actually sent: not for text-only models or non-MCP results.
                _correlated = _resolved.get(_index)
                _non_mcp = _names_a_non_mcp_tool(message_dict) or (
                    isinstance(_correlated, str)
                    and bool(_correlated)
                    and not is_image_tool(_correlated)
                )
                if vision and not _non_mcp:
                    # Only Pillow-readable entries; promotion drops the rest.
                    envelope_image_parts += min(
                        _mcp_count_probably_decodable(envelope_images),
                        _MCP_MAX_MODEL_IMAGES,
                    )
            estimate_messages.append(estimate_message)
            continue
        if isinstance(content, list):
            estimate_content = []
            for part in content:
                if not isinstance(part, dict):
                    estimate_content.append(part)
                    continue

                part_type = part.get("type")
                if reference := anthropic_reference_block_text(part):
                    estimate_content.append({"type": "text", "text": reference})
                    continue

                # Match the native tool-result conversion: only the blocks it renders reach the wire.
                if part_type == "tool_result" and isinstance(part.get("content"), list):
                    part = dict(part)
                    tool_content = []
                    for block in part["content"]:
                        if not isinstance(block, dict):
                            continue
                        if block.get("type") == "text":
                            tool_content.append(block)
                        elif reference := anthropic_reference_block_text(block):
                            tool_content.append({"type": "text", "text": reference})
                        elif block.get("type") == "image":
                            image_parts += 1
                            tool_content.append(_openai_llama_admission_compact_image_part(block))
                    part["content"] = tool_content
                    estimate_content.append(part)
                    continue

                # Priced by its own byte allowance, not as an image and not as prompt text.
                if part_type in _ADMISSION_VIDEO_PART_TYPES:
                    estimate_content.append({"type": part_type, part_type: {"url": "[video]"}})
                    continue

                # The recording is charged by duration from ``audio_base64``.
                if part_type == "input_audio":
                    estimate_content.append({"type": part_type, part_type: {"data": "[audio]"}})
                    continue

                if part_type not in _ADMISSION_IMAGE_PART_TYPES:
                    estimate_content.append(part)
                    continue

                image_parts += 1
                estimate_content.append(_openai_llama_admission_compact_image_part(part))
            estimate_message["content"] = estimate_content
        estimate_messages.append(estimate_message)
    # Cap replay images separately from caller attachments, matching GGUF promotion.
    if not uncapped:
        envelope_image_parts = min(envelope_image_parts, _MCP_MAX_TOTAL_MODEL_IMAGES)
    return estimate_messages, image_parts + envelope_image_parts


def _conversation_video_clips(messages) -> list[str]:
    """Find video clips in both spellings, since the loop recosts after the video part has been renamed."""
    clips: list[str] = []
    for msg in messages or []:
        content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            media = part.get(part.get("type") or "")
            if part.get("type") not in _ADMISSION_VIDEO_PART_TYPES or not isinstance(media, dict):
                continue
            value = media.get("data") or media.get("url") or ""
            if isinstance(value, str) and value:
                clips.append(value)
    return clips


def _openai_llama_admission_audio_tokens(b64: str) -> int:
    fallback = max(1, len(b64) // 4)
    if b64.startswith("data:"):
        b64 = b64.split(",", 1)[1] if "," in b64 else ""
    try:
        raw = base64.b64decode(b64)
    except Exception:
        return fallback
    container = _sniff_audio_container(raw)
    seconds = _passthrough_audio_seconds(raw, container, _MAX_AUDIO_SECONDS) if container else None
    if seconds is None:
        return fallback
    return (
        math.ceil(
            _OPENAI_LLAMA_ADMISSION_AUDIO_TOKENS_PER_SECOND
            * (seconds + _OPENAI_LLAMA_ADMISSION_AUDIO_WINDOW_SECONDS)
        )
        + _OPENAI_LLAMA_ADMISSION_IMAGE_WRAPPER_TOKENS
    )


def _openai_llama_admission_picture_tokens(llama_backend, messages, image_parts: int) -> int:
    """Ganjalf: what the pictures of a chat hold, each by its own size where the projector is known, as
    the fit prices them. At the ceiling of 4,224 each, a chat that had looked at thirty film frames of
    192 to 928 tokens reserved the whole cache, and every other account waited for its whole turn."""
    from core.inference.llama_cpp import _image_token_price

    ceiling = _openai_llama_admission_image_tokens(llama_backend)
    if ceiling <= 0 or image_parts <= 0:
        return 0
    priced = [
        min(ceiling, _image_token_price(llama_backend, part))
        for message in messages or []
        for part in (message.get("content") if isinstance(message, dict) else None) or []
        if isinstance(part, dict) and part.get("type") == "image_url"
    ][:image_parts]
    return sum(priced) + (image_parts - len(priced)) * ceiling


def _openai_llama_admission_media_tokens(
    payload,
    *,
    message_image_parts: int = 0,
    picture_tokens: Optional[int] = None,
    image_tokens: int = _OPENAI_LLAMA_ADMISSION_IMAGE_TOKENS,
    message_video_clips: Optional[list[str]] = None,
    legacy_image_in_messages: bool = False,
) -> int:
    """Charge the legacy top-level image only when the messages do not already carry it: no double count."""
    extra = 0
    if picture_tokens is None:
        picture_tokens = max(0, message_image_parts) * image_tokens
    extra += picture_tokens
    if not legacy_image_in_messages and _legacy_image_is_distinct(payload):
        extra += image_tokens
    for audio in _request_audio_clips(payload):
        if isinstance(audio, str) and audio:
            extra += _openai_llama_admission_audio_tokens(audio)
    # _inject_video_part already spliced the legacy clip in, so do not charge it twice.
    if message_video_clips is None:
        value = getattr(payload, "video_base64", None)
        if isinstance(value, str) and value:
            extra += max(1, len(value) // 4)
    # Use the current conversation so evicted clips stop being charged.
    clips = (
        message_video_clips
        if message_video_clips is not None
        else _message_video_urls(getattr(payload, "messages", None))
    )
    for clip in clips:
        extra += max(1, len(clip) // 4)
    return extra


def _openai_llama_admission_injected_tool_tokens(injected_tools) -> int:
    """Price the tool catalogue Unsloth injects itself; the message list cannot see it, about 1250
    tokens."""
    if not injected_tools:
        return 0
    try:
        text = json.dumps(injected_tools, default = str)
    except Exception:
        return 0
    if not text:
        return 0
    return estimate_messages_tokens_dense([{"role": "system", "content": text}])


def _openai_llama_admission_tokens(
    payload,
    *,
    budget: Optional[int],
    capacity: int,
    tool_loop: bool = False,
    image_tokens: int = _OPENAI_LLAMA_ADMISSION_IMAGE_TOKENS,
    injected_tools = None,
    context_window: Optional[int] = None,
    counted_prompt_tokens: Optional[int] = None,
    vision: bool = True,
    messages_override = None,
    can_yield: bool = False,
) -> Optional[int]:
    """Dense estimator (plain one undercounts CJK ~2x); equal cache share when there are no messages."""
    if not budget:
        return None
    # Use translated messages: raw Anthropic blocks bypass envelope handling and misprice.
    messages = (
        messages_override if messages_override is not None else getattr(payload, "messages", None)
    )
    if counted_prompt_tokens is not None:
        prompt_tokens = counted_prompt_tokens
    elif isinstance(messages, list) and messages:
        try:
            estimate_messages, message_image_parts = _openai_llama_admission_messages_for_estimate(
                messages, vision = vision, uncapped = _mcp_replay_uncapped(payload)
            )
            prompt_tokens = estimate_messages_tokens_dense(estimate_messages)
            prompt_tokens += _openai_llama_admission_extra_prompt_tokens(payload)
            prompt_tokens += _openai_llama_admission_injected_tool_tokens(injected_tools)
            prompt_tokens += _openai_llama_admission_media_tokens(
                payload,
                message_image_parts = message_image_parts,
                image_tokens = image_tokens,
            )
        except Exception:
            prompt_tokens = None
    else:
        prompt_tokens = None
    if prompt_tokens is None:
        return max(1, budget // max(1, capacity))
    # Honour max_completion_tokens too, not just the deprecated max_tokens.
    cap = _positive_int_or_none(
        _effective_openai_max_tokens_from_values(
            getattr(payload, "max_tokens", None),
            getattr(payload, "max_completion_tokens", None),
        )
    )
    # Reserving the rest of the budget for either made concurrency 1 for the default chat.
    output_tokens = _openai_llama_admission_output_allowance(
        cap,
        budget = budget,
        prompt_tokens = prompt_tokens,
        context_window = context_window,
        share = max(1, budget // max(1, capacity)),
    )
    # Keyed on resolved path, not payload.tools: Unsloth's own loops run without a client tools array.
    if tool_loop:
        # Not clamped to the share: a first round may use its full output before any re-cost.
        return _tool_loop_reservation(
            prompt_tokens, output_tokens, budget = budget, capacity = capacity, can_yield = can_yield
        )
    # Clamped so an oversized request is admitted alone and llama-server refuses it clearly.
    return max(1, min(budget, prompt_tokens + output_tokens))


def _openai_llama_admission_estimate(
    *,
    request: Optional[Request],
    llama_backend,
    payload,
    tool_loop: bool = False,
    injected_tools = None,
    messages_override = None,
):
    """The token estimate a reservation is sized by. Split from the reservation so a
    caller on the event loop can compute it in a worker: it strips every replayed
    envelope, which json-loads a permitted 12 MB array per result."""
    capacity = _openai_llama_admission_capacity(request, llama_backend)
    budget = _openai_llama_admission_budget(llama_backend)
    return _openai_llama_admission_tokens(
        payload,
        budget = budget,
        capacity = capacity,
        tool_loop = tool_loop,
        image_tokens = _openai_llama_admission_image_tokens(llama_backend),
        injected_tools = injected_tools,
        context_window = _openai_llama_admission_context_window(llama_backend),
        vision = bool(getattr(llama_backend, "is_vision", False)),
        messages_override = messages_override,
        can_yield = _openai_llama_admission_can_yield(llama_backend),
    )


_TOKENS_UNSET = object()


def _openai_llama_admission_reserve(
    *,
    request: Optional[Request],
    llama_backend,
    payload = None,
    tool_loop: bool = False,
    injected_tools = None,
    counted_prompt_tokens: Optional[int] = None,
    messages_override = None,
    tokens = _TOKENS_UNSET,
) -> tuple[LlamaAdmissionReservation, LlamaAdmissionConfig]:
    config = llama_admission_config_from_env()
    capacity = _openai_llama_admission_capacity(request, llama_backend)
    key = str(getattr(llama_backend, "base_url", "llama-server"))
    budget = _openai_llama_admission_budget(llama_backend)
    if counted_prompt_tokens is not None:
        tokens = _openai_llama_admission_tokens(
            payload,
            counted_prompt_tokens = counted_prompt_tokens,
            budget = budget,
            capacity = capacity,
            tool_loop = tool_loop,
            context_window = _openai_llama_admission_context_window(llama_backend),
            can_yield = _openai_llama_admission_can_yield(llama_backend),
        )
    elif tokens is _TOKENS_UNSET:
        tokens = (
            _openai_llama_admission_estimate(
                request = request,
                llama_backend = llama_backend,
                payload = payload,
                tool_loop = tool_loop,
                injected_tools = injected_tools,
                messages_override = messages_override,
            )
            if payload is not None
            else None
        )
    # reserve() binds a waiter to the running loop, so it must stay on the loop.
    reservation = get_llama_admission_queue(key).reserve(
        capacity = capacity,
        config = config,
        budget = budget,
        tokens = tokens,
    )
    return reservation, config


def _preserve_probe_pending(llama_backend) -> bool:
    """Whether resolving preserve_thinking may still make the one-off template probe (HTTP)."""
    if not getattr(llama_backend, "_supports_preserve_thinking", False):
        return False
    cached = getattr(llama_backend, "_empty_think_preserve_probe", None)
    key = getattr(llama_backend, "_empty_think_probe_key", None)
    return key is not None and (cached is None or cached[0] != key())


def _replay_preserve_thinking(llama_backend, payload, messages):
    """The preserve_thinking generation will render with, so counts price the same prompt."""
    resolver = getattr(llama_backend, "_replay_preserve_thinking", None)
    # An Anthropic recount: conversion dropped replayed thinking the resolver would miss.
    if resolver is None or _anthropic_history_has_thinking(payload):
        return payload.preserve_thinking
    return resolver(
        payload.preserve_thinking, messages, payload.enable_thinking, payload.reasoning_effort
    )


def _count_gguf_admission_prompt(
    llama_backend,
    payload,
    messages,
    tools = None,
    cancel_event = None,
    *,
    prepared_body = None,
) -> int:
    """Exact prompt count plus media allowance; the whole pool if counting fails
    (the character estimate undercounts numeric text, #10671)."""
    from core.inference.chat_template_helpers import trailing_assistant_resume_kind

    budget = _openai_llama_admission_budget(llama_backend) or 0
    try:
        text_messages, images = _openai_llama_admission_messages_for_estimate(
            messages,
            vision = bool(getattr(llama_backend, "is_vision", False)),
            uncapped = _mcp_replay_uncapped(payload),
        )
        if prepared_body is None:
            template_kwargs = llama_backend._request_reasoning_kwargs(
                payload.enable_thinking,
                payload.reasoning_effort,
                _replay_preserve_thinking(llama_backend, payload, messages),
            )
            template_kwargs = _with_extra_chat_template_kwargs(payload, template_kwargs)
            continue_final = (
                _continue_final_message(payload, thought = True)
                and trailing_assistant_resume_kind(messages) is not None
            )
        else:
            template_kwargs = prepared_body.get("chat_template_kwargs")
            continue_final = bool(prepared_body.get("continue_final_message"))
        count = llama_backend.count_chat_tokens(
            messages_without_unpriced_media(text_messages),
            tools = tools,
            strict = True,
            prefer_native = images == 0,
            chat_template_kwargs = template_kwargs,
            continue_final_message = continue_final,
            **({"template_options": prepared_body} if prepared_body is not None else {}),
            **({"should_abort": cancel_event.is_set} if cancel_event is not None else {}),
        )
        if type(count) is not int or count <= 0:
            raise ValueError("Invalid prompt token count")
        return count + _openai_llama_admission_media_tokens(
            payload,
            picture_tokens = _openai_llama_admission_picture_tokens(llama_backend, messages, images),
            image_tokens = _openai_llama_admission_image_tokens(llama_backend),
            message_video_clips = _conversation_video_clips(messages),
            legacy_image_in_messages = prepared_body is not None,
        )
    except Exception:
        logger.debug("Prompt count unavailable; reserving the context pool", exc_info = True)
        return budget


async def _reserve_counted_gguf_chat(
    *,
    request,
    llama_backend,
    payload,
    messages,
    injected_tools = None,
    tool_loop: bool = False,
    prepared_body = None,
):
    config = llama_admission_config_from_env()
    if not (config.enabled and config.kv_budget):
        return await _openai_llama_admission_reserve_async(
            request = request,
            llama_backend = llama_backend,
            payload = payload,
            tool_loop = tool_loop,
            injected_tools = injected_tools,
        )
    identity = (
        getattr(llama_backend, "base_url", None),
        _openai_llama_admission_budget(llama_backend),
    )
    counted = await asyncio.to_thread(
        _count_gguf_admission_prompt,
        llama_backend,
        payload,
        messages,
        injected_tools,
        **({"prepared_body": prepared_body} if prepared_body is not None else {}),
    )
    if identity != (
        getattr(llama_backend, "base_url", None),
        _openai_llama_admission_budget(llama_backend),
    ):
        counted = _openai_llama_admission_budget(llama_backend)
    return _openai_llama_admission_reserve(
        request = request,
        llama_backend = llama_backend,
        payload = payload,
        tool_loop = tool_loop,
        injected_tools = injected_tools,
        counted_prompt_tokens = counted,
    )


async def _reserve_counted_gguf_passthrough(
    *,
    request,
    llama_backend,
    payload,
    body = None,
):
    # Price the same prepared messages, tool schemas and template options that
    # generation sends. A character estimate misses numeric text and tool wrappers.
    if body is None:
        body = await _build_openai_passthrough_body_async(
            payload, backend_ctx = llama_backend.context_length, llama_backend = llama_backend
        )
    reservation, config = await _reserve_counted_gguf_chat(
        request = request,
        llama_backend = llama_backend,
        payload = payload,
        messages = body["messages"],
        injected_tools = body.get("tools"),
        prepared_body = body,
    )
    return reservation, config, body


async def _openai_llama_admission_reserve_async(
    *,
    request: Optional[Request],
    llama_backend,
    payload = None,
    tool_loop: bool = False,
    injected_tools = None,
    messages_override = None,
) -> tuple[LlamaAdmissionReservation, LlamaAdmissionConfig]:
    """The same reservation, with the estimate off the loop when a replayed envelope
    would make it parse one, or a recording would make it decode one."""
    tokens = _TOKENS_UNSET
    if payload is not None and (
        getattr(payload, "audio_base64", None)
        or _messages_mention_mcp_images(
            messages_override if messages_override is not None else payload.messages
        )
    ):
        tokens = await asyncio.to_thread(
            _openai_llama_admission_estimate,
            request = request,
            llama_backend = llama_backend,
            payload = payload,
            tool_loop = tool_loop,
            injected_tools = injected_tools,
            messages_override = messages_override,
        )
    return _openai_llama_admission_reserve(
        request = request,
        llama_backend = llama_backend,
        payload = payload,
        tool_loop = tool_loop,
        injected_tools = injected_tools,
        messages_override = messages_override,
        tokens = tokens,
    )


def _openai_llama_admission_recost(
    reservation,
    conversation,
    *,
    request: Optional[Request],
    llama_backend,
    payload = None,
    output_tokens: Optional[int] = None,
    cancel_event = None,
    injected_tools = None,
    count_prepared_prompt: bool = False,
    prepared_body = None,
    cache_is_empty: bool = False,
) -> None:
    """Re-cost each round; growth that does not fit waits; yield gated on _openai_llama_admission_can_yield."""
    if reservation is None or (cancel_event is not None and cancel_event.is_set()):
        return
    config = llama_admission_config_from_env()
    if not (config.enabled and config.kv_budget):
        return
    try:
        lease = reservation.lease_nowait()
        if lease is None:
            return
        budget = _openai_llama_admission_budget(llama_backend)
        if not budget:
            return
        capacity = _openai_llama_admission_capacity(request, llama_backend)
        if count_prepared_prompt:
            prompt_tokens = _count_gguf_admission_prompt(
                llama_backend,
                payload,
                conversation,
                injected_tools,
                cancel_event = cancel_event,
                **({"prepared_body": prepared_body} if prepared_body is not None else {}),
            )
            if cancel_event is not None and cancel_event.is_set():
                return
        else:
            # Charge every term the opening reservation did, or the lease shrinks at round zero.
            estimate_messages, message_image_parts = _openai_llama_admission_messages_for_estimate(
                conversation,
                vision = bool(getattr(llama_backend, "is_vision", False)),
            )
            prompt_tokens = estimate_messages_tokens_dense(estimate_messages)
            prompt_tokens += _openai_llama_admission_injected_tool_tokens(injected_tools)
            # Anthropic keeps `system` and `tools` outside the message list.
            prompt_tokens += _openai_llama_admission_extra_prompt_tokens(payload)
            # mtmd embeddings: image parts compact to "[image]" in the text estimate.
            prompt_tokens += _openai_llama_admission_media_tokens(
                payload,
                picture_tokens = _openai_llama_admission_picture_tokens(
                    llama_backend, conversation, message_image_parts
                ),
                image_tokens = _openai_llama_admission_image_tokens(llama_backend),
                message_video_clips = _conversation_video_clips(conversation),
            )
        # Reading 'Max' literally would put the run back on the whole cache at its first round.
        share = max(1, budget // max(1, capacity))
        output_tokens = _openai_llama_admission_output_allowance(
            output_tokens,
            budget = budget,
            prompt_tokens = prompt_tokens,
            context_window = _openai_llama_admission_context_window(llama_backend),
            share = share,
        )
        want = _tool_loop_reservation(
            prompt_tokens,
            output_tokens,
            budget = budget,
            capacity = capacity,
            can_yield = cache_is_empty or _openai_llama_admission_can_yield(llama_backend),
        )
        lease.recost_waiting(
            want,
            cancel_event = cancel_event,
            allow_yield = cache_is_empty or _openai_llama_admission_can_yield(llama_backend),
        )
    except Exception:  # pragma: no cover - accounting must not break a live run
        logger.debug("llama admission recost failed", exc_info = True)


def _openai_admission_request_path(request: Optional[Request]) -> Optional[str]:
    try:
        return str(request.url.path) if request is not None else None
    except Exception:
        return None


def _llama_admission_log(
    event: str,
    reservation: Optional[LlamaAdmissionReservation] = None,
    *,
    snapshot = None,
    request: Optional[Request],
    mode: str,
    wait_started_at: Optional[float] = None,
    completion_id: Optional[str] = None,
    level: str = "debug",
) -> None:
    if snapshot is None and reservation is not None:
        snapshot = reservation.snapshot_now()
    wait_ms = None
    if wait_started_at is not None:
        wait_ms = int(max(0.0, time.monotonic() - wait_started_at) * 1000)
    log = getattr(logger, level, logger.debug)
    log(
        "llama admission %s: mode=%s path=%s completion_id=%s "
        "pool=%s/%s free=%s queued=%s wait_ms=%s",
        event,
        mode,
        _openai_admission_request_path(request),
        completion_id,
        getattr(snapshot, "active", None),
        getattr(snapshot, "capacity", None),
        getattr(snapshot, "free", None),
        getattr(snapshot, "queued", None),
        wait_ms,
    )


def _openai_admission_error_body(exc: Exception, *, status_code: int) -> dict:
    snapshot = getattr(exc, "snapshot", None)
    message = str(exc)
    if snapshot is not None:
        message = (
            f"{message} "
            f"(active={snapshot.active}, queued={snapshot.queued}, capacity={snapshot.capacity})"
        )
    return openai_error_body(message, status = status_code)


def _openai_admission_http_exception(exc: Exception, *, status_code: int) -> HTTPException:
    return HTTPException(
        status_code = status_code,
        detail = _openai_admission_error_body(exc, status_code = status_code),
    )


def _anthropic_admission_http_exception(exc: Exception, *, status_code: int) -> HTTPException:
    """Anthropic-shaped error for an admission reject/timeout/cancel (429/503/499)."""
    snapshot = getattr(exc, "snapshot", None)
    message = str(exc)
    if snapshot is not None:
        message = (
            f"{message} "
            f"(active={snapshot.active}, queued={snapshot.queued}, capacity={snapshot.capacity})"
        )
    # 429 -> rate_limit_error (SDKs back off on it); overloaded_error is reserved for 529.
    return HTTPException(
        status_code = status_code,
        detail = anthropic_error_body(message, status = status_code),
    )


def _openai_admission_timeout_error(
    reservation: LlamaAdmissionReservation,
) -> LlamaAdmissionTimeout:
    return LlamaAdmissionTimeout(
        "Timed out waiting for an available local llama-server generation slot",
        snapshot = reservation.snapshot_now(),
    )


def _openai_admission_cancelled_error(
    reservation: LlamaAdmissionReservation,
) -> LlamaAdmissionCancelled:
    return LlamaAdmissionCancelled(
        "Client disconnected before an upstream llama-server generation slot was available",
        snapshot = reservation.snapshot_now(),
    )


async def _raise_if_openai_admission_cancelled(
    reservation: LlamaAdmissionReservation, *, request: Optional[Request], cancel_event
) -> None:
    # Cancelled before leasing an upstream, so the model was never used. A streaming caller
    # has flushed the 200 headers and its `except LlamaAdmissionCancelled` just returns, so
    # flag failed: the middleware must not treat that empty 200 as a successful generation and
    # claim a preview-owned slot. Harmless for non-streaming callers (they surface a non-2xx).
    from core.inference.llama_keepwarm import mark_current_response_failed
    if reservation.is_cancelled:
        mark_current_response_failed()
        raise _openai_admission_cancelled_error(reservation)
    if await _preheader_cancelled(cancel_event, request):
        reservation.cancel()
        mark_current_response_failed()
        raise _openai_admission_cancelled_error(reservation)


async def _wait_for_openai_admission_non_streaming(
    reservation: LlamaAdmissionReservation,
    config: LlamaAdmissionConfig,
    *,
    request: Optional[Request],
    cancel_event,
) -> LlamaAdmissionLease:
    lease = reservation.lease_nowait()
    if lease is not None:
        try:
            await _raise_if_openai_admission_cancelled(
                reservation,
                request = request,
                cancel_event = cancel_event,
            )
        except asyncio.CancelledError:
            lease.release()
            raise
        except LlamaAdmissionCancelled:
            lease.release()
            raise
        return lease
    await _raise_if_openai_admission_cancelled(
        reservation,
        request = request,
        cancel_event = cancel_event,
    )
    deadline = None if config.queue_timeout_s is None else time.monotonic() + config.queue_timeout_s
    try:
        while True:
            await _raise_if_openai_admission_cancelled(
                reservation,
                request = request,
                cancel_event = cancel_event,
            )
            lease = reservation.lease_nowait()
            if lease is not None:
                try:
                    await _raise_if_openai_admission_cancelled(
                        reservation,
                        request = request,
                        cancel_event = cancel_event,
                    )
                except asyncio.CancelledError:
                    lease.release()
                    raise
                except LlamaAdmissionCancelled:
                    lease.release()
                    raise
                return lease
            wait_s = _OPENAI_LLAMA_ADMISSION_POLL_S
            if deadline is not None:
                remaining_s = deadline - time.monotonic()
                if remaining_s <= 0:
                    reservation.cancel()
                    raise _openai_admission_timeout_error(reservation)
                wait_s = min(wait_s, max(remaining_s, 0.001))
            try:
                lease = await reservation.wait(wait_s)
            except asyncio.TimeoutError:
                continue
            if lease is not None:
                return lease
            await _raise_if_openai_admission_cancelled(
                reservation,
                request = request,
                cancel_event = cancel_event,
            )
    except asyncio.CancelledError:
        reservation.cancel()
        raise


def _queued_status_sse(ahead: int) -> str:
    """Ganjalf: the chat says that a reply is waiting its turn; 0 means the turn has come."""
    return f"data: {json.dumps({'type': 'tool_status', 'content': f'queued:{ahead}'})}\n\n"


class _RoomNotice:
    """A reply that has its place may still wait for room in the cache, minutes behind a long chat, and the page
    only said that it was working. ``frame`` is the line to send now, if any."""

    def __init__(self, reservation, tell: bool):
        self._lease = reservation.lease_nowait() if tell and reservation is not None else None
        self._said = 0

    def frame(self) -> Optional[str]:
        ahead = getattr(self._lease, "others_ahead", 0)
        if ahead == self._said:
            return None
        self._said = ahead
        return _queued_status_sse(ahead)


async def _announced_admission_wait(
    reservation: LlamaAdmissionReservation,
    config: LlamaAdmissionConfig,
    *,
    request: Optional[Request],
    cancel_event,
    tell: bool,
):
    """`_openai_admission_wait_stream_chunks`, whose comments no reader shows, with a line the chat
    does show. ``tell``: only for the app's own chat; other clients keep a plain OpenAI stream."""
    said = False
    async for item in _openai_admission_wait_stream_chunks(
        reservation, config, request = request, cancel_event = cancel_event
    ):
        if tell and not said and item is _OPENAI_ADMISSION_SSE_WAIT:
            said = True
            now = reservation.snapshot_now()
            ahead = getattr(now, "active", 0) + getattr(now, "queued", 1) - 1
            yield _queued_status_sse(max(1, ahead))
        elif said and item is _OPENAI_ADMISSION_SSE_DONE:
            yield _queued_status_sse(0)
        yield item


async def _openai_admission_wait_stream_chunks(
    reservation: LlamaAdmissionReservation,
    config: LlamaAdmissionConfig,
    *,
    request: Optional[Request],
    cancel_event,
):
    lease = reservation.lease_nowait()
    if lease is not None:
        yield lease
        return

    await _raise_if_openai_admission_cancelled(
        reservation,
        request = request,
        cancel_event = cancel_event,
    )
    deadline = None if config.queue_timeout_s is None else time.monotonic() + config.queue_timeout_s
    keepalive_interval_s = max(0.001, config.keepalive_interval_s)
    # At once, not after a full interval: a caller must not wait one out to learn it queued.
    yield _OPENAI_ADMISSION_SSE_WAIT
    next_keepalive_at = time.monotonic() + keepalive_interval_s
    try:
        while True:
            await _raise_if_openai_admission_cancelled(
                reservation,
                request = request,
                cancel_event = cancel_event,
            )
            lease = reservation.lease_nowait()
            if lease is not None:
                yield _OPENAI_ADMISSION_SSE_DONE
                yield lease
                return

            now = time.monotonic()
            wait_s = min(_OPENAI_LLAMA_ADMISSION_POLL_S, max(next_keepalive_at - now, 0.001))
            if deadline is not None:
                remaining_s = deadline - now
                if remaining_s <= 0:
                    reservation.cancel()
                    raise _openai_admission_timeout_error(reservation)
                wait_s = min(wait_s, max(remaining_s, 0.001))
            try:
                lease = await reservation.wait(wait_s)
            except asyncio.TimeoutError:
                lease = None
            if lease is not None:
                yield _OPENAI_ADMISSION_SSE_DONE
                yield lease
                return
            await _raise_if_openai_admission_cancelled(
                reservation,
                request = request,
                cancel_event = cancel_event,
            )
            now = time.monotonic()
            if now >= next_keepalive_at:
                next_keepalive_at = now + keepalive_interval_s
                yield _OPENAI_ADMISSION_SSE_WAIT
    except asyncio.CancelledError:
        reservation.cancel()
        raise


async def _close_openai_admitted_stream_iterator(iterator, *, cancelled: bool) -> None:
    if iterator is None:
        return
    if cancelled:
        athrow = getattr(iterator, "athrow", None)
        if athrow is not None:
            try:
                await athrow(asyncio.CancelledError())
            except (asyncio.CancelledError, StopAsyncIteration, RuntimeError):
                return
    aclose = getattr(iterator, "aclose", None)
    if aclose is not None:
        await aclose()


def _openai_compat_stream_stall_timeout():
    """Silent gap allowed after SSE data; defaults to the backend stall timeout, and 0 disables it."""
    return _positive_float_env(
        _OPENAI_COMPAT_STREAM_STALL_TIMEOUT_ENV,
        _DEFAULT_STREAM_STALL_TIMEOUT_S,
    )


def _finite_positive_float_env(env_name: str, default):
    """Float env value that rejects inf and NaN: an infinite deadline never fires, so the default
    applies."""
    value = _positive_float_env(env_name, default)
    if isinstance(value, float) and not math.isfinite(value):
        return default
    return value


def _first_token_timeout_s(*, whole_reply: bool = False) -> float:
    """The saved wait limit; a positive UNSLOTH_OPENAI_COMPAT_FIRST_TOKEN_TIMEOUT wins.

    ``whole_reply`` is for a read that spans an entire non-streamed generation, which a
    limit shortened below the default must not cut.
    """
    default = configured_first_token_timeout_s()
    if whole_reply:
        default = max(default, _DEFAULT_FIRST_TOKEN_TIMEOUT_S)
    value = _finite_positive_float_env(_OPENAI_COMPAT_FIRST_TOKEN_TIMEOUT_ENV, default)
    return default if value is None else value


def _openai_passthrough_stream_keepalive_interval():
    """Keepalive gap; llama-server is silent through prefill and undici aborts at 300s; 0 disables."""
    return _finite_positive_float_env(
        _OPENAI_COMPAT_STREAM_KEEPALIVE_ENV,
        _OPENAI_PASSTHROUGH_PENDING_RESPONSE_KEEPALIVE_S,
    )


def _openai_passthrough_upstream_headers(*, llama_backend = None) -> dict:
    headers = {}
    auth_headers = getattr(llama_backend, "_auth_headers", None)
    if isinstance(auth_headers, dict):
        headers.update(auth_headers)
    headers["Connection"] = "close"
    return headers


class _SameTaskStreamingResponse(StreamingResponse):
    """StreamingResponse without Starlette's legacy AnyIO task-group wrapper."""

    def __init__(
        self,
        *args,
        unstarted_cleanup = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        # Run if the client disconnects before the body iterator starts (its finally never runs).
        self._unstarted_cleanup = unstarted_cleanup

    async def __call__(self, scope, receive, send) -> None:
        # No body message means the generator never entered its try/finally.
        body_started = False

        async def _tracking_send(message) -> None:
            nonlocal body_started
            if message.get("type") == "http.response.body":
                body_started = True
            await send(message)

        try:
            await self.stream_response(_tracking_send)
        except OSError:  # client disconnected mid-send
            if body_started:
                # CancelledError, not GeneratorExit, so its handler finishes the api_monitor entry.
                athrow = getattr(self.body_iterator, "athrow", None)
                if athrow is not None:
                    try:
                        await athrow(asyncio.CancelledError())
                    except (asyncio.CancelledError, StopAsyncIteration, RuntimeError):
                        pass
                else:
                    aclose = getattr(self.body_iterator, "aclose", None)
                    if aclose is not None:
                        await aclose()
            else:
                # Never started: aclose/athrow are no-ops, so release eager resources via the hook.
                # getattr: tests may build this via __new__ without __init__.
                aclose = getattr(self.body_iterator, "aclose", None)
                if aclose is not None:
                    await aclose()
                cleanup = getattr(self, "_unstarted_cleanup", None)
                if cleanup is not None:
                    try:
                        await cleanup()
                    except Exception:
                        pass
            raise ClientDisconnect()
        if self.background is not None:
            await self.background()


async def _release_unstarted_anthropic_stream(iterator, prior_cleanup) -> None:
    """aclose() skips an unstarted generator's finally, so the pre-start hook must release eager state."""
    aclose = getattr(iterator, "aclose", None)
    if aclose is not None:
        try:
            await aclose()
        except Exception:
            pass
    if prior_cleanup is not None:
        try:
            await prior_cleanup()
        except Exception:
            pass


def _tracked_cancel_unstarted_cleanup(tracker):
    """unstarted_cleanup that exits ``tracker`` on a pre-start disconnect, when
    the generator's finally (which normally exits it) never runs."""

    async def _cleanup() -> None:
        tracker.__exit__(None, None, None)

    return _cleanup


# Cloudflare quick tunnels drop a request with no body bytes for ~100s; pad with whitespace
# (leading whitespace is legal JSON, so clients parse the body as-is).
_TUNNEL_KEEPALIVE_AFTER_S = 15.0
_TUNNEL_KEEPALIVE_EVERY_S = 20.0

# Underscored so it cannot collide with a real field or the OpenAI ``error`` envelope.
_DEFERRED_ERROR_KEY = "_deferred_error"


# Headers a padded error keeps in its body: the status line and headers were already sent.
_DEFERRED_ERROR_HEADERS = ("x-unsloth-refusal", "x-unsloth-problem", "retry-after")


def _deferred_error_body(
    status_code: int,
    detail,
    headers: Optional[dict] = None,
) -> bytes:
    body = {_DEFERRED_ERROR_KEY: {"status_code": status_code, "detail": detail}}
    kept = {
        name.lower(): value
        for name, value in (headers or {}).items()
        if name.lower() in _DEFERRED_ERROR_HEADERS
    }
    if kept:
        body[_DEFERRED_ERROR_KEY]["headers"] = kept
    return json.dumps(body).encode()


def _handle_restored_http_exception(exc: HTTPException) -> HTTPException:
    """A new exception rather than a mutated one, so status code and headers stay as raised."""
    from hub.utils.host_paths import restore_inventory_handles

    detail = restore_inventory_handles(exc.detail)
    if detail == exc.detail:
        return exc
    return HTTPException(status_code = exc.status_code, detail = detail, headers = exc.headers)


async def _tunnel_safe_json(coro, *, label: str):
    """Pad a slow call's body; early failures keep their status; a disconnect does not cancel the work."""
    from hub.utils.host_paths import restore_inventory_handles

    task = asyncio.ensure_future(coro)
    # Retrieve the exception to avoid 'never retrieved' logs; result() below still raises.
    task.add_done_callback(lambda t: t.cancelled() or t.exception())
    done, _ = await asyncio.wait({task}, timeout = _TUNNEL_KEEPALIVE_AFTER_S)
    if done:
        # Here rather than at each `return LoadResponse`: the one funnel every answer passes.
        try:
            return restore_inventory_handles(task.result())
        except HTTPException as exc:
            raise _handle_restored_http_exception(exc) from None

    logger.info(
        f"{label} exceeded {_TUNNEL_KEEPALIVE_AFTER_S:.0f}s; "
        "padding the response so a proxy cannot time it out"
    )

    async def _body():
        while True:
            finished, _ = await asyncio.wait({task}, timeout = _TUNNEL_KEEPALIVE_EVERY_S)
            if not finished:
                yield b" "
                continue
            try:
                payload = task.result()
            except HTTPException as exc:
                logger.info(f"{label} failed with {exc.status_code} after the response committed")
                yield _deferred_error_body(
                    exc.status_code, restore_inventory_handles(exc.detail), exc.headers
                )
            except Exception as exc:
                logger.exception(f"{label} failed after the response was committed")
                # Exception text may quote a host path; map it back to inventory handles.
                yield _deferred_error_body(
                    500, restore_inventory_handles(f"{type(exc).__name__}: {exc}")
                )
            else:
                yield json.dumps(jsonable_encoder(restore_inventory_handles(payload))).encode()
            return

    return _SameTaskStreamingResponse(
        _body(),
        media_type = "application/json",
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _aclose_stream_resources(
    *,
    watchers = (),
    items = None,
    iterator = None,
    resp = None,
    client = None,
) -> None:
    """Cancel watchers, then aclose pump, iterator, response, client; CancelledError re-raises last."""
    live = [w for w in watchers if w is not None]
    if live:
        # Cancel before the first await, else a cancel here leaves watchers never cancelled.
        for watcher in live:
            watcher.cancel()
        try:
            await asyncio.gather(
                *(_stop_local_disconnect_cancel_watcher(w) for w in live),
                return_exceptions = True,
            )
        except (asyncio.CancelledError, Exception):
            pass
    close_cancelled = False
    # Await the pump first: the iterator stays ag_running until the pump's finally returns.
    if items is not None:
        try:
            await items.aclose()
        except asyncio.CancelledError:
            close_cancelled = True
        except Exception:
            pass
    if iterator is not None:
        try:
            await iterator.aclose()
        except asyncio.CancelledError:
            close_cancelled = True
        except Exception:
            pass
    if resp is not None:
        try:
            await resp.aclose()
        except asyncio.CancelledError:
            close_cancelled = True
        except Exception:
            pass
    if client is not None:
        try:
            await client.aclose()
        except asyncio.CancelledError:
            close_cancelled = True
        except Exception:
            pass
    if close_cancelled:
        raise asyncio.CancelledError()


# The loop holds only weak refs to tasks; keep a strong ref until done.
_LATE_CLOSE_TASKS: set = set()


async def _aclose_quietly(obj) -> None:
    try:
        await obj.aclose()
    except Exception:
        pass


def _discard_task_outcome(task: asyncio.Task) -> None:
    """Done callback; never raises, and closes a late response the send opens after client close."""
    try:
        if task.cancelled():
            return
        if task.exception() is not None:
            return
        result = task.result()
    except Exception:
        return
    if result is not None and hasattr(result, "aclose") and not getattr(result, "is_closed", False):
        try:
            closing = asyncio.ensure_future(_aclose_quietly(result))
        except RuntimeError:
            return
        _LATE_CLOSE_TASKS.add(closing)
        closing.add_done_callback(_LATE_CLOSE_TASKS.discard)


async def _aclose_send_task(task: Optional[asyncio.Task[Optional[httpx.Response]]]) -> None:
    if task is None:
        return
    if not task.done():
        task.cancel()
    # Bound cancellation swallowed by Request.is_disconnected(); close late responses too. #7617
    done, _pending = await asyncio.wait({task}, timeout = _TEARDOWN_TASK_STOP_TIMEOUT_S)
    if not done:
        task.add_done_callback(_discard_task_outcome)
        return
    try:
        task_resp = task.result()
        if task_resp is not None:
            await task_resp.aclose()
    except (asyncio.CancelledError, Exception):
        pass


def _release_admission(admission_lease = None, tracker = None) -> None:
    """Release only after the upstream response closes, or llama-server admits a request past --parallel."""
    try:
        if admission_lease is not None:
            admission_lease.release()
    finally:
        if tracker is not None:
            tracker.__exit__(None, None, None)


async def _preheader_cancelled(cancel_event = None, request: Optional[Request] = None) -> bool:
    if cancel_event is not None and cancel_event.is_set():
        return True
    if request is not None and await request.is_disconnected():
        if cancel_event is not None:
            cancel_event.set()
        return True
    return False


def _mark_cancelled_json_response_failed(request: Request, cancel_event: threading.Event) -> None:
    """Keep a partial JSON response from claiming a preview-owned resident model."""
    if cancel_event.is_set():
        from core.inference.llama_keepwarm import mark_response_failed
        mark_response_failed(getattr(request, "scope", None))


async def _wait_preheader_cancel(cancel_event = None, request: Optional[Request] = None) -> None:
    while not await _preheader_cancelled(cancel_event, request):
        await asyncio.sleep(0.05)


async def _send_stream_with_preheader_cancel(
    client: httpx.AsyncClient,
    req: httpx.Request,
    cancel_event = None,
    request: Optional[Request] = None,
    mark_cancel_on_cancel: bool = True,
) -> Optional[httpx.Response]:
    if cancel_event is None and request is None:
        return await client.send(req, stream = True)
    from core.inference.llama_keepwarm import mark_response_failed

    def _mark_preheader_cancel() -> None:
        # Cancelled before the upstream response started: the caller ends its 200
        # stream without serving tokens, so flag it failed or the middleware claims
        # a preview-owned slot for a request that never used the model.
        mark_response_failed(getattr(request, "scope", None))

    if await _preheader_cancelled(cancel_event, request):
        _mark_preheader_cancel()
        return None

    send_task = asyncio.create_task(client.send(req, stream = True))
    cancel_task = asyncio.create_task(_wait_preheader_cancel(cancel_event, request))

    async def _stop_send_task() -> None:
        try:
            await client.aclose()
        except Exception:
            pass
        # Bounded: the client is already closed, so an abandoned send owns nothing.
        send_task.cancel()
        done, _pending = await asyncio.wait({send_task}, timeout = _TEARDOWN_TASK_STOP_TIMEOUT_S)
        if not done:
            send_task.add_done_callback(_discard_task_outcome)
            return
        try:
            # The aclose() above does not close a response the send produced during it.
            sent = send_task.result()
            if sent is not None:
                await _aclose_quietly(sent)
        except (asyncio.CancelledError, Exception):
            pass

    try:
        done, _pending = await asyncio.wait(
            {send_task, cancel_task},
            return_when = asyncio.FIRST_COMPLETED,
        )
        if send_task in done:
            return await send_task

        await _stop_send_task()
        _mark_preheader_cancel()
        return None
    except asyncio.CancelledError:
        if mark_cancel_on_cancel and cancel_event is not None:
            cancel_event.set()
        await _stop_send_task()
        raise
    finally:
        # Bounded: is_disconnected() can swallow cancel(), and this also runs on the success path.
        try:
            await _stop_local_disconnect_cancel_watcher(cancel_task)
        except (asyncio.CancelledError, Exception):
            pass


def _ceiling_for_first_read(
    first_token_deadline: float, post_first_item_read_timeout_s: Optional[float]
) -> Optional[float]:
    """None when the operator disabled the stall guard, so nothing bounds the socket read."""
    if post_first_item_read_timeout_s is None:
        return None
    return socket_timeout(
        max(first_token_deadline - time.monotonic(), post_first_item_read_timeout_s)
    )


async def _aiter_llama_stream_items(
    async_iter,
    *,
    cancel_event = None,
    request: Optional[Request] = None,
    first_token_deadline: Optional[float] = None,
    response: Optional[httpx.Response] = None,
    track_prefill_progress: bool = False,
    post_first_item_read_timeout_s: Optional[
        Union[float, Callable[[], Optional[float]]]
    ] = _DEFAULT_STREAM_STALL_TIMEOUT_S,
    keepalive_interval_s: Optional[float] = None,
):
    """Keepalives use asyncio.wait, never cancel the read: httpcore closes the body on any stream error."""
    if first_token_deadline is None:
        first_token_deadline = start_first_token_wait(_first_token_timeout_s())
    last_item_at: Optional[float] = None
    last_prefill_progress: Optional[float] = None
    prefill_buffer = b""
    item_task: Optional[asyncio.Future] = None
    if track_prefill_progress:
        from core.inference.llama_cpp import LlamaCppBackend

    def _post_first_timeout_s() -> Optional[float]:
        if callable(post_first_item_read_timeout_s):
            return post_first_item_read_timeout_s()
        return post_first_item_read_timeout_s

    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return
            if request is not None and await request.is_disconnected():
                if cancel_event is not None:
                    cancel_event.set()
                return
            waiting_first_item = last_item_at is None
            if item_task is None:
                if response is not None:
                    # httpcore latches the first read timeout as the ceiling for later reads; a callable bound does not.
                    if waiting_first_item:
                        # progress renews the prefill deadline beyond the initially latched socket ceiling.
                        ceiling = (
                            None
                            if track_prefill_progress or callable(post_first_item_read_timeout_s)
                            else _ceiling_for_first_read(
                                first_token_deadline, post_first_item_read_timeout_s
                            )
                        )
                    else:
                        ceiling = _post_first_timeout_s()
                    _set_stream_response_read_timeout(response, ceiling)
                item_task = asyncio.ensure_future(async_iter.__anext__())

            if waiting_first_item:
                hard_deadline = first_token_deadline
            else:
                stall_timeout_s = _post_first_timeout_s()
                hard_deadline = None if stall_timeout_s is None else last_item_at + stall_timeout_s
            timed_out_message = (
                "The model did not produce a first token in time."
                if waiting_first_item
                else "The model stopped producing tokens mid-response."
            )

            remaining_s = (
                None
                if hard_deadline is None
                else socket_timeout(max(hard_deadline - time.monotonic(), 0.0))
            )
            if keepalive_interval_s:
                wait_s = (
                    keepalive_interval_s
                    if remaining_s is None
                    else min(keepalive_interval_s, remaining_s)
                )
            else:
                wait_s = remaining_s

            if not item_task.done():
                # Yield once before waiting: buffered reads finish here without timer overhead.
                await asyncio.sleep(0)
            if not item_task.done():
                done, _pending = await asyncio.wait({item_task}, timeout = wait_s)
                if not done:
                    # Only on an EMPTY `done`: a read that landed while suspended outranks an expired clock.
                    if hard_deadline is not None and time.monotonic() >= hard_deadline:
                        raise httpx.ReadTimeout(timed_out_message)
                    # Must not advance last_item_at, or the stall guard never fires.
                    if keepalive_interval_s:
                        yield _LLAMA_STREAM_KEEPALIVE
                    continue
            try:
                item = item_task.result()
            except StopAsyncIteration:
                return
            except (httpx.ReadTimeout, asyncio.TimeoutError) as exc:
                raise httpx.ReadTimeout(timed_out_message) from exc
            finally:
                item_task = None
            if track_prefill_progress and last_item_at is None:
                if isinstance(item, bytes):
                    prefill_buffer += item
                    events = re.split(rb"\r\n\r\n|\n\n|\r\r", prefill_buffer)
                    prefill_buffer = events.pop()
                    events = [event.decode("utf-8", "replace") for event in events]
                else:
                    events = [item]
                starts_output = False
                for event in events:
                    data = LlamaCppBackend._sse_event_payload(event)
                    if data is None:
                        continue
                    if _llama_chunk_has_generated_output(data) or any(
                        choice.get("finish_reason")
                        for choice in data.get("choices", [])
                        if isinstance(choice, dict)
                    ):
                        starts_output = True
                        break
                    processed = LlamaCppBackend._sse_event_prefill_progress(event)
                    if processed is not None and (
                        last_prefill_progress is None or processed > last_prefill_progress
                    ):
                        last_prefill_progress = processed
                        first_token_deadline = start_first_token_wait(_first_token_timeout_s())
                if not starts_output:
                    if time.monotonic() >= first_token_deadline:
                        raise httpx.ReadTimeout("The model did not produce a first token in time.")
                    yield item
                    continue
                prefill_buffer = b""
            if last_item_at is None and response is not None:
                # Before yielding: the consumer may sit on this item while the first-token deadline is armed.
                _set_stream_response_read_timeout(response, _post_first_timeout_s())
            finish_first_token_wait()
            last_item_at = time.monotonic()
            yield item
    finally:
        if item_task is not None:
            # Bounded, then abandoned; the callback drains it. Cf _aclose_send_task. #7617
            if not item_task.done():
                item_task.cancel()
            item_task.add_done_callback(_discard_task_outcome)
            stop_cancelled = False
            try:
                await asyncio.wait({item_task}, timeout = _TEARDOWN_TASK_STOP_TIMEOUT_S)
            except asyncio.CancelledError:
                # Recorded, not swallowed: _aclose_stream_resources re-raises it after shutdown.
                stop_cancelled = True
            if stop_cancelled:
                raise asyncio.CancelledError()


from routes import memory_estimate
from models.inference import requested_thinking_budget
from models.inference import (
    _InferenceRuntimeFields,
    LoadRequest,
    UnloadRequest,
    SearchImagesLookupRequest,
    TranscribeRequest,
    SttLoadRequest,
    validate_stt_context_length,
    GenerateRequest,
    DiffusionLoadRequest,
    LoraSpec,
    MediaUnloadOutcome,
    MediaUnloadRequest,
    DiffusionLoadUnloadedResponse,
    DiffusionUnloadResponse,
    DiffusionGenerateRequest,
    DiffusionGenerateResponse,
    MaskSegmentRequest,
    MaskSegmenterDownloadRequest,
    PromptUpsamplerDownloadRequest,
    PromptUpsamplerPreviewRequest,
    PromptUpsamplerPreviewResponse,
    DiffusionGenerateProgressResponse,
    DiffusionStatusResponse,
    DiffusionDownloadPlanResponse,
    DiffusionInferenceInfoResponse,
    DiffusionLoadProgressResponse,
    GalleryFlagsPatch,
    GalleryMoveRequest,
    GalleryProjectRequest,
    GalleryProjectResponse,
    GalleryImage,
    GalleryListResponse,
    ImageGenerationRequest,
    ImageQueueJob,
    ImageQueueMoveRequest,
    ImageQueueResponse,
    ImageGenerationData,
    ImageGenerationResponse,
    AudioSpeechRequest,
    AudioGalleryFlagsPatch,
    AudioGalleryItem,
    AudioGalleryListResponse,
    AudioGenerateRequest,
    AudioInputRecord,
    AudioInputTranscribeRequest,
    AudioInputTranscript,
    AudioRunInputs,
    AudioAnalyzeRequest,
    AudioAnalyzeResponse,
    AudioCancelRequest,
    AudioRunRequest,
    AudioRunResponse,
    AudioSourceRef,
    AudioSpeechVoice,
    AudioVoice,
    AudioVoiceCreate,
    AudioVoiceListResponse,
    AudioVoicePatch,
    AudioCatalogModel,
    AudioCatalogResponse,
    TranscribeSourceRequest,
    TranscriptPatch,
    LoadResponse,
    LoadProgressResponse,
    UnloadResponse,
    InferenceStatusResponse,
    LlamaFlagCatalogResponse,
    ChatCompletionRequest,
    ChatCountTokensRequest,
    ChatCompletionChunk,
    ChatCompletion,
    ToolApprovalStatusRequest,
    ToolConfirmRequest,
    BrowserActionResultRequest,
    ChatMessage,
    ChunkChoice,
    ChoiceDelta,
    CompletionChoice,
    CompletionMessage,
    CompletionUsage,
    ValidateModelRequest,
    ValidateModelResponse,
    EstimateMemoryRequest,
    EstimateMemoryResponse,
    Int8PrefillAvailabilityRequest,
    Int8PrefillAvailabilityResponse,
    AnePrefillAvailabilityRequest,
    AnePrefillAvailabilityResponse,
    FastVerifyAvailabilityRequest,
    FastVerifyAvailabilityResponse,
    MlxDraftersRequest,
    MlxDraftersResponse,
    TransformersUpgradeInfo,
    TransformersUpgradeCheckRequest,
    TransformersUpgradeCheckResponse,
    InstallLatestTransformersRequest,
    InstallLatestTransformersResponse,
    TextContentPart,
    ImageContentPart,
    InputAudioContentPart,
    UnknownContentPart,
    ImageUrl,
    VideoContentPart,
    ResponsesRequest,
    ResponsesInputTextPart,
    ResponsesInputImagePart,
    ResponsesOutputTextPart,
    ResponsesUnknownInputItem,
    ResponsesFunctionCallInputItem,
    ResponsesFunctionCallOutputInputItem,
    ResponsesCustomToolCallInputItem,
    ResponsesCustomToolCallOutputInputItem,
    ResponsesOutputTextContent,
    ResponsesOutputMessage,
    ResponsesOutputReasoning,
    ResponsesOutputReasoningContent,
    ResponsesOutputFunctionCall,
    ResponsesOutputCustomToolCall,
    ResponsesUsage,
    ResponsesResponse,
    AnthropicMessagesRequest,
    AnthropicMessagesResponse,
    AnthropicResponseServerToolUseBlock,
    AnthropicResponseTextBlock,
    AnthropicResponseThinkingBlock,
    AnthropicResponseToolUseBlock,
    AnthropicResponseWebSearchToolResultBlock,
    AnthropicUsage,
    CreateOpenAIContainerBody,
    DeleteOpenAIContainerBody,
    ListOpenAIContainersResponse,
    OpenAIContainerRequest,
    OpenAIContainerSummary,
)
from core.inference.anthropic_compat import (
    TOOL_RESULT_IMAGE_OMITTED,
    anthropic_input_split,
    cached_prompt_tokens,
    anthropic_messages_to_openai,
    anthropic_reference_block_text,
    warm_anthropic_pdf_documents,
    fold_tool_results_into_user,
    anthropic_schema_client_tool_kind,
    anthropic_tools_to_openai,
    anthropic_tool_choice_to_openai,
    openai_finish_to_anthropic_stop,
    anthropic_tool_use_id,
    build_anthropic_sse_event,
    web_search_tool_result_content,
    AnthropicStreamEmitter,
    AnthropicPassthroughEmitter,
)
from auth import policy as auth_policy, storage as auth_storage
from auth.authentication import (
    API_KEY_PREFIX,
    authenticated_via_api_key,
    get_current_subject,
)
from state import active_generations


def _request_api_key_token(request: Any) -> Optional[str]:
    """Return any sk-unsloth bearer used for authentication, including workflow keys."""
    try:
        header = request.headers.get("authorization")
    except Exception:
        return None
    if not isinstance(header, str):
        return None
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.startswith(API_KEY_PREFIX):
        return None
    return token


def _request_has_api_key(request: Any) -> bool:
    """Keyless callers count too: they send no session, so saved-credential rules apply to them as well."""
    if _request_api_key_token(request) is not None:
        return True
    from auth.authentication import admitted_without_session

    return admitted_without_session(request)


def _request_is_internal_workflow(request: Any) -> bool:
    """Matched against stored internal-key hashes, never a prefix, and fails closed on a storage error."""
    token = _request_api_key_token(request)
    if token is None:
        return False
    try:
        return bool(auth_storage.is_internal_api_key(token))
    except Exception:
        logger.debug("external_provider.internal_key_probe_failed", exc_info = True)
        return False


def _request_is_saved_credential_workflow(request: Any) -> bool:
    """Only Deep Research's key may spend a saved credential; other internal keys are confused deputies."""
    if not _request_is_internal_workflow(request):
        return False
    token = _request_api_key_token(request)
    if token is None:
        return False
    try:
        name = auth_storage.internal_api_key_name(token)
    except Exception:
        logger.debug("external_provider.workflow_key_name_probe_failed", exc_info = True)
        return False
    return name == auth_storage.DEEP_RESEARCH_WORKFLOW_KEY_NAME


# A UI session, the Deep Research key, or the key `unsloth start` minted for the owner's coding
# agents. Every other API key, keyless caller and data-recipe key still gets nothing.
def _saved_extra_headers(row: Optional[dict], request: Any) -> dict:
    """A saved row's headers, under the same API-key gate as its saved key."""
    if not row or _request_has_api_key(request):
        return {}
    return row.get("extra_headers") or {}


def _saved_extra_headers_kwarg(row: Optional[dict], request: Any) -> dict:
    headers = _saved_extra_headers(row, request)
    return {"extra_headers": headers} if headers else {}


def _request_may_use_saved_provider_key(request: Any) -> bool:
    if not _request_has_api_key(request) or _request_is_saved_credential_workflow(request):
        return True
    token = _request_api_key_token(request)
    if token is None:
        return False
    try:
        verified = auth_storage.validate_api_key_account(token, touch = False)
        if verified is None or verified[0].get("role") not in (None, "owner"):
            return False
        # The purpose, not the name: a pre-reservation namesake carries no purpose.
        if verified[0].get("key_purpose") != auth_storage.UNSLOTH_START_API_KEY_PURPOSE:
            return False
        return not auth_storage.is_internal_api_key(token)
    except Exception:
        logger.debug("external_provider.start_key_probe_failed", exc_info = True)
        return False


def _request_used_api_key(request: Any) -> bool:
    """Third-party sk-unsloth keys only; internal workflow keys are excluded so the API monitor
    stays shut."""
    # Must never fail a load; indeterminate key origin must not count as an external caller.
    # Not for authorization: saved-secret checks use _request_has_api_key.

    # Durable run requests carry no credentials; use the origin recorded at creation.
    recorded = getattr(getattr(request, "state", None), "api_monitor_via_api_key", None)
    if isinstance(recorded, bool):
        return recorded
    token = _request_api_key_token(request)
    if token is None:
        # keyless traffic is someone using Unsloth as an API server too
        from auth.authentication import admitted_without_session
        return admitted_without_session(request)
    try:
        return not auth_storage.is_internal_api_key(token)
    except Exception:
        logger.debug("api_monitor.internal_key_probe_failed", exc_info = True)
        return False


from state.tool_approvals import (
    resolve_tool_decision,
    tool_decision_grants_host_access,
    tool_decision_is_pending,
)

from core.inference.model_ids import display_model_name, model_id_matches, public_model_id
from core.inference.api_monitor import api_monitor
from core.inference.image_orientation import exif_upright
from core.inference.mcp_images import (
    MAX_MODEL_IMAGES as _MCP_MAX_MODEL_IMAGES,
    count_probably_decodable as _mcp_count_probably_decodable,
    image_marker_parts as mcp_image_marker_parts,
    is_image_tool,
    flattened_rgb as _mcp_flattened_rgb,
    resolve_tool_names as _mcp_resolve_tool_names,
    pixels_in_marker_order as mcp_pixels_in_marker_order,
    trim_image_turns as trim_mcp_image_turns,
    MAX_TOTAL_MODEL_IMAGES as _MCP_MAX_TOTAL_MODEL_IMAGES,
    has_images as mcp_images_sentinel_in,
    mentions_images as mcp_images_mentioned_in,
    text_before_envelope as mcp_text_before_envelope,
    mark_last_user_turn as mark_mcp_image_turn,
    promote_history as promote_mcp_history_images,
    promote_history_local as promote_mcp_history_images_local,
    split_images as split_mcp_images,
)
from core.inference.tool_call_parser import (
    _strip_function_xml_calls,
    _strip_gemma_wrapperless_calls,
    _strip_glm_calls,
    _strip_lfm_calls,
    _strip_minimax_calls,
    _strip_mistral_closed_calls,
)
from core.inference.tool_call_parser import TOOL_XML_SIGNALS as _PARSER_TOOL_SIGNALS
from core.inference.passthrough_healing import (
    StreamToolCallHealer,
    heal_gate,
    heal_openai_message,
    heal_openai_message_events,
    native_tool_format,
    nudge_enabled,
    nudge_messages,
    nudge_should_retry,
    response_has_promotable_calls,
)
from core.inference.providers import (
    HOSTED_TOOL_NAMES,
    answers_decisions_only,
    get_base_url,
    get_provider_info,
    hosted_only_tools,
    LOCAL_STANDINS_FOR_HOSTED_TOOLS,
    provider_hosted_tools,
    provider_model_runs_local_tools,
    provider_runs_local_tools,
    validate_provider_base_url,
)
from core.inference.external_provider import (
    ExternalProviderClient,
    llama_cpp_template_controls,
    _is_kimi_k3,
    _is_openai_family_cloud,
    _ANTHROPIC_COMPACTION_MIN,
    _OPENAI_COMPACTION_MIN,
    compacts_server_side,
)
from core.inference.external_tool_transport import OAICompatTransport
from core.inference.sse_control_frames import (
    _sse_payload,
    is_ui_control_sse_line,
    ServerToolCallStripper,
)
from core.inference.studio_tool_loop import (
    ToolLoopPolicy,
    ToolLoopRun,
    _delta_text,
    stream_with_studio_tools,
)
from core.inference.chat_templates import resolve_effective_chat_template_override
from routes.provider_credentials import provider_config_guard, resolve_provider_api_key_or_400
from storage import providers_db
from models.providers import (
    normalize_provider_reasoning_config,
    validate_provider_reasoning_contract,
)
from utils.utils import is_hf_authentication_error, safe_error_detail, log_and_http_error

import io
import base64
import zlib

from utils.current_date_prompt_settings import (
    CURRENT_DATE_PROMPT_PREFIX,
    PROBE_RENDER_KEYS,
    PROBE_TOOLS,
    contains_current_date_prompt_line,
    current_date_prompt_line,
    template_system_turn,
    replace_current_date_prompt_lines,
)

if TYPE_CHECKING:
    import numpy as np

router = APIRouter()
# Unsloth-only router (not mounted on /v1 OpenAI-compat).
studio_router = APIRouter()


# ──────────────────────────────────────────────────────────────────────────
# Parts of this module, kept in their own files. Each runs here, with this module's globals, in the
# order it held in this file, so the module is the same as when they were inline: same names, same
# route order, and patches on routes.inference.<name> reach them. See scripts/inference_split.
# They are being made modules one at a time: routes/memory_estimate.py is one, called by its name.
# ──────────────────────────────────────────────────────────────────────────


def _run_part(stem: str) -> None:
    path = Path(__file__).with_name("inference_parts") / f"{stem}.py"
    exec(compile(path.read_text(encoding = "utf-8"), str(path), "exec"), globals())


_run_part("artifact_frames")
_run_part("safetensors_probe")
_run_part("tool_gates")
_run_part("cancel_upstream")
_run_part("chat_prompting")
_run_part("display_text")
_run_part("monitor")
_run_part("gguf_launch")
_run_part("switch_gate")
_run_part("request_inputs")
_run_part("auto_switch")
_run_part("preview_gpu_seats")
_run_part("load_support")
_run_part("jobs_permissions")
_run_part("model_lifecycle")
_run_part("run_status")
_run_part("audio_tts")
_run_part("audio_stt")
_run_part("chat_completions")
_run_part("sandbox")
_run_part("openai_models")
_run_part("responses")
_run_part("anthropic")
_run_part("media")
