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
        return _LOST_CONNECTION_MSG
    msg = str(exc)
    m = _OVERSIZE_TOKENS_RE.search(msg)
    if m:
        # llama-server only knows the prompt total; let the fit's diagnosis pick the wording.
        return context_refusal.describe_oversize(int(m.group(1)), int(m.group(2)))
    if "Lost connection to llama-server" in msg:
        return _LOST_CONNECTION_MSG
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
            "which does not depend on the model or quant. Update Unsloth, which drops the "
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
            "Update Unsloth Studio for a newer llama.cpp, or use Retry.",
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


def _quote_cut_sse_chunk(completion_id: str, model_name: str) -> str:
    # Report the warning separately to preserve llama-server's finish reason.
    data = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": [],
        "quote_cut": True,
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


def _openai_llama_admission_media_tokens(
    payload,
    *,
    message_image_parts: int = 0,
    image_tokens: int = _OPENAI_LLAMA_ADMISSION_IMAGE_TOKENS,
    message_video_clips: Optional[list[str]] = None,
    legacy_image_in_messages: bool = False,
) -> int:
    """Charge the legacy top-level image only when the messages do not already carry it: no double count."""
    extra = 0
    extra += max(0, message_image_parts) * image_tokens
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
        share = max(1, budget // max(1, capacity))
        return max(1, min(budget, max(share, prompt_tokens + output_tokens)))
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
            message_image_parts = images,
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
                message_image_parts = message_image_parts,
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
        want = max(1, min(budget, max(share, prompt_tokens + max(0, output_tokens))))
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


# Allow tauri origins plus any localhost dev origin; the shell exposes no server resource.
_ARTIFACT_PREVIEW_FRAME_ANCESTORS = (
    "'self' tauri://localhost http://tauri.localhost http://localhost:* http://127.0.0.1:*"
)
_ARTIFACT_PREVIEW_FRAME_STRICT_CSP = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "img-src data: blob:; "
    "font-src data:; "
    "media-src data: blob:; "
    "connect-src 'none'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'none'; "
    f"frame-ancestors {_ARTIFACT_PREVIEW_FRAME_ANCESTORS}; "
    "sandbox allow-scripts"
)
_ARTIFACT_PREVIEW_FRAME_NETWORK_CSP = (
    "default-src http: https: data: blob:; "
    "script-src 'unsafe-inline' 'unsafe-eval' http: https: data: blob:; "
    "script-src-elem 'unsafe-inline' http: https: data: blob:; "
    "style-src 'unsafe-inline' http: https: data: blob:; "
    "style-src-elem 'unsafe-inline' http: https: data: blob:; "
    "img-src http: https: data: blob:; "
    "font-src http: https: data: blob:; "
    "media-src http: https: data: blob:; "
    "connect-src http: https: ws: wss: data: blob:; "
    "worker-src http: https: blob:; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'none'; "
    f"frame-ancestors {_ARTIFACT_PREVIEW_FRAME_ANCESTORS}; "
    "sandbox allow-scripts"
)
_ARTIFACT_PREVIEW_FRAME_HTML = """<!doctype html>
<html>
  <head><meta charset=\"utf-8\" /></head>
  <body>
    <script>
      (() => {
        const createMemoryStorage = () => {
          const data = new Map();
          return {
            get length() { return data.size; },
            key: (index) => Array.from(data.keys())[index] ?? null,
            getItem: (key) => data.has(String(key)) ? data.get(String(key)) : null,
            setItem: (key, value) => data.set(String(key), String(value)),
            removeItem: (key) => data.delete(String(key)),
            clear: () => data.clear(),
          };
        };
        const installStorageFallback = (name) => {
          try {
            void window[name];
            return;
          } catch {
            // Opaque-origin sandboxed frames throw SecurityError for Web Storage.
          }
          try {
            Object.defineProperty(window, name, {
              value: createMemoryStorage(),
              configurable: true,
            });
          } catch {
            // Leave the sandbox failure contained in the canvas if the
            // browser refuses to shadow the Web Storage accessor.
          }
        };
        const installStorageFallbacks = () => {
          installStorageFallback("localStorage");
          installStorageFallback("sessionStorage");
        };
        // randomUUID is unavailable in this opaque HTTP context. The strict CSP
        // forbids crypto-boot.js, so install the same fallback inline.
        const installRandomUUIDFallback = () => {
          if (!window.crypto || typeof crypto.randomUUID === "function") return;
          const randomByte = () => crypto.getRandomValues(new Uint8Array(1))[0];
          crypto.randomUUID = () =>
            "10000000-1000-4000-8000-100000000000".replace(/[018]/g, (c) =>
              (+c ^ (randomByte() & (15 >> (+c / 4)))).toString(16));
        };
        // Stamp the load this frame was served for. A report still in flight
        // when the canvas is swapped would otherwise be read as the new one's.
        const loadVersion = new URLSearchParams(location.search).get("v") || "";
        const reportBlocked = (event) => {
          parent.postMessage({
            type: "unsloth:artifact-blocked",
            blockedURI: event.blockedURI || "",
            effectiveDirective: event.effectiveDirective || "",
            v: loadVersion,
          }, "*");
        };
        // Runtime errors and console output cross to the parent as plain strings.
        // The parent clips, counts and escapes them; nothing here is trusted.
        const REPORT_MAX_CHARS = 2048;
        // Separate budgets, so a page logging every frame cannot spend the one its crash needs.
        const REPORTS_MAX = { "unsloth:artifact-error": 100, "unsloth:artifact-console": 1000 };
        const reportsLeft = { ...REPORTS_MAX };
        const clip = (value) => String(value).slice(0, REPORT_MAX_CHARS);
        // JSON-like, but stops at the report budget: JSON.stringify would build the whole value first.
        const serialize = (root) => {
          let left = REPORT_MAX_CHARS;
          const seen = new Set();
          const leaf = (out) => {
            left -= out.length;
            return out;
          };
          const walk = (value) => {
            if (left <= 0) return "…";
            if (typeof value === "string") return leaf(JSON.stringify(value.slice(0, left)));
            if (value === null || typeof value !== "object") return leaf(String(value));
            if (seen.has(value)) return leaf("[Circular]");
            seen.add(value);
            const indexed = Array.isArray(value) || ArrayBuffer.isView(value);
            const keys = indexed ? null : Object.keys(value);
            const count = indexed ? value.length : keys.length;
            const parts = [];
            for (let i = 0; i < count; i += 1) {
              if (left <= 0) {
                parts.push("…");
                break;
              }
              // Accessors are shown, not called: a getter may have side effects, and consoles do not run them.
              const field = indexed ? null : Object.getOwnPropertyDescriptor(value, keys[i]);
              const item = indexed ? walk(value[i]) : field && "value" in field ? walk(field.value) : leaf("[Getter]");
              parts.push(indexed ? item : `${JSON.stringify(keys[i])}:${item}`);
              left -= indexed ? 1 : keys[i].length + 4;
            }
            seen.delete(value);
            left -= 2;
            return indexed ? `[${parts.join(",")}]` : `{${parts.join(",")}}`;
          };
          return walk(root);
        };
        const describe = (value) => {
          if (value instanceof Error) return value.stack || `${value.name}: ${value.message}`;
          if (typeof value === "string") return value.slice(0, REPORT_MAX_CHARS);
          try {
            return serialize(value);
          } catch {
            return String(value);
          }
        };
        const report = (fields) => {
          if (!(reportsLeft[fields.type] > 0)) return;
          reportsLeft[fields.type] -= 1;
          parent.postMessage({ ...fields, v: loadVersion }, "*");
        };
        const reportError = (event) => {
          const error = event.error;
          report({
            type: "unsloth:artifact-error",
            message: clip(event.message || (error && error.message) || "Script error"),
            line: event.lineno || 0,
            column: event.colno || 0,
            stack: clip(error && error.stack ? error.stack : ""),
          });
        };
        const reportRejection = (event) => {
          const reason = event.reason;
          report({
            type: "unsloth:artifact-error",
            message: clip(
              reason instanceof Error
                ? `${reason.name}: ${reason.message}`
                : `Unhandled promise rejection: ${describe(reason)}`,
            ),
            line: 0,
            column: 0,
            stack: clip(reason && reason.stack ? reason.stack : ""),
          });
        };
        const captureConsole = () => {
          for (const level of ["error", "warn", "info", "log", "debug"]) {
            const original = console[level];
            console[level] = (...args) => {
              try {
                if (reportsLeft["unsloth:artifact-console"] > 0) report({
                  type: "unsloth:artifact-console",
                  level,
                  text: clip(args.map(describe).join(" ")),
                });
              } catch {
                // A report must never break the page's own logging.
              }
              if (typeof original === "function") original.apply(console, args);
            };
          }
        };
        const annotationFactory = (post) => {
          /* ANNOTATE_JS */
        };
        // No eval under this CSP: the page agent arrives as an inline script, on a one-time key.
        const buildAgent = (() => {
          let apply, create, root, setText, append, detach, random, join, Words;
          try {
            apply = Reflect.apply;
            create = Document.prototype.createElement;
            root = Object.getOwnPropertyDescriptor(Document.prototype, "documentElement").get;
            setText = Object.getOwnPropertyDescriptor(HTMLScriptElement.prototype, "text").set;
            append = Node.prototype.appendChild;
            detach = Element.prototype.remove;
            random = Crypto.prototype.getRandomValues;
            join = Array.prototype.join;
            Words = Uint32Array;
          } catch {
            return () => null;
          }
          return (code) => {
            const parent = apply(root, document, []);
            if (!parent) return null;
            const key = "unslothAgent" + apply(join, apply(random, crypto, [new Words(4)]), ["_"]);
            const script = apply(create, document, ["script"]);
            apply(setText, script, ["window." + key + " = " + code]);
            apply(append, parent, [script]);
            apply(detach, script, []);
            const agent = window[key];
            delete window[key];
            return agent && typeof agent.run === "function" ? agent : null;
          };
        })();
        // Named for canvasStack() in the frontend, which trims from this frame down.
        const unslothRenderArtifact = (html) => {
          installStorageFallbacks();
          document.open();
          // document.open() clears the window's listeners too, and an inline script's
          // error fires during document.write(), so these go between the two.
          window.addEventListener("error", reportError);
          window.addEventListener("unhandledrejection", reportRejection);
          captureConsole();
          document.write(html);
          document.close();
          // Instantiate only on a parent command; the factory predates the page's meta CSP.
          let annotation = null;
          let agent = null;
          const postAnnotation = (message) => parent.postMessage({ source: "unsloth-browser", ...message }, "*");
          window.addEventListener("message", (event) => {
            if (event.source !== parent) return;
            const data = event.data;
            if (!data || data.type !== "unsloth:browser-command") return;
            if (data.command === "annotateInstall") {
              if (!annotation) annotation = annotationFactory(postAnnotation);
            } else if (data.command === "annotate") {
              if (data.on === true) annotation?.start(data.color);
              else annotation?.stop();
            } else if (data.command === "annotateForget") annotation?.forget(Number(data.id));
            else if (data.command === "annotateNumbers") annotation?.number(data.numbers);
            else if (data.command === "agent" && typeof data.id === "string") {
              if (!agent && typeof data.code === "string" && data.code.length <= 262144) agent = buildAgent(data.code);
              postAnnotation({ type: "agent", id: data.id, installed: Boolean(agent), result: agent ? agent.run(data.op || {}) : null });
            }
          });
          postAnnotation({ type: "annotate", event: "ready" });
          // document.open() drops listeners bound before it, so rebind here.
          document.addEventListener("securitypolicyviolation", reportBlocked, true);
        };
        installStorageFallbacks();
        // Survives the document.open() in unslothRenderArtifact(), so once is enough.
        installRandomUUIDFallback();
        window.addEventListener("message", (event) => {
          // The canvas shares this window, so it can post to itself. Only the embedder drives unslothRenderArtifact().
          if (event.source !== parent) return;
          const data = event.data;
          if (!data || data.type !== "unsloth:artifact-html" || typeof data.html !== "string") return;
          unslothRenderArtifact(data.html);
        });
      })();
    </script>
  </body>
</html>"""


def _artifact_preview_frame_html() -> str:
    # Imported at request time: browser also uses the frame-ancestors policy from this module.
    from routes.browser import _ANNOTATE_JS
    return _ARTIFACT_PREVIEW_FRAME_HTML.replace("/* ANNOTATE_JS */", _ANNOTATE_JS, 1)


async def _authenticate_header_or_query(request: Request, token: Optional[str]) -> str:
    """Accepts ?token= (img/iframe cannot send headers); a covering scope needs no key."""
    from auth.authentication import subject_for_header_or_query_token
    return await subject_for_header_or_query_token(request, token)


@studio_router.get("/artifact-preview-frame", include_in_schema = False)
async def artifact_preview_frame(allow_network: bool = False):
    """Serve the opaque sandbox shell for client-side HTML canvases.

    No auth token by design: the URL is readable by the untrusted canvas via
    location.href, and this static shell exposes no server resource (frame-ancestors
    plus the sandbox already gate it), so the CSP is chosen from allow_network alone.
    """

    csp = (
        _ARTIFACT_PREVIEW_FRAME_NETWORK_CSP if allow_network else _ARTIFACT_PREVIEW_FRAME_STRICT_CSP
    )
    return Response(
        content = _artifact_preview_frame_html(),
        media_type = "text/html; charset=utf-8",
        headers = {
            "Cache-Control": "no-store",
            "Content-Security-Policy": csp,
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )


# Chat HTML opened in the user's own browser, at a one-off URL. Same CSP as the in-app frame, so
# the page keeps an opaque origin and the network setting.
_ARTIFACT_PAGE_TTL_SECONDS = 60 * 60
_ARTIFACT_PAGE_MAX_BYTES = 8 * 1024 * 1024
# Per account, so one account cannot evict another's pages; the totals only bound memory.
_ARTIFACT_PAGE_MAX_PAGES = 32
_ARTIFACT_PAGE_MAX_SUBJECT_BYTES = 64 * 1024 * 1024
_ARTIFACT_PAGE_MAX_TOTAL_PAGES = 512
_ARTIFACT_PAGE_MAX_TOTAL_BYTES = 512 * 1024 * 1024
_ARTIFACT_PAGE_SANDBOX = "sandbox allow-scripts allow-modals allow-popups allow-pointer-lock"
# token -> (created, body, allow_network, subject), oldest first.
_artifact_pages: dict[str, tuple[float, bytes, bool, str]] = {}
# Storage and randomUUID fallbacks for the opaque origin, as in _ARTIFACT_PREVIEW_FRAME_HTML.
_ARTIFACT_PAGE_PRELUDE = """<script>(() => {
  const memory = () => { const data = new Map(); return {
    get length() { return data.size; },
    key: (index) => Array.from(data.keys())[index] ?? null,
    getItem: (key) => data.has(String(key)) ? data.get(String(key)) : null,
    setItem: (key, value) => data.set(String(key), String(value)),
    removeItem: (key) => data.delete(String(key)),
    clear: () => data.clear(),
  }; };
  for (const name of ["localStorage", "sessionStorage"]) {
    try { void window[name]; continue; } catch {}
    try { Object.defineProperty(window, name, { value: memory(), configurable: true }); } catch {}
  }
  if (window.crypto && typeof crypto.randomUUID !== "function") {
    const randomByte = () => crypto.getRandomValues(new Uint8Array(1))[0];
    crypto.randomUUID = () => "10000000-1000-4000-8000-100000000000".replace(/[018]/g, (c) =>
      (+c ^ (randomByte() & (15 >> (+c / 4)))).toString(16));
  }
})();</script>"""
# Inserted after a leading doctype (before it means quirks mode), else first. Never after a later
# "<head>": that text may sit in a comment or a script string. The parser opens the head for the
# script and folds a later <html>'s attributes into the root.
# A comment body never contains "-->", so each comment has one match: a lazy `.*?` could also span
# later comments, and a run of `<!---->` without a doctype then backtracks exponentially.
_ARTIFACT_PAGE_PRELUDE_AT = _re.compile(
    r"\A\ufeff?(?:\s|<!--(?:(?!-->).)*-->)*<!doctype[^>]*>", _re.IGNORECASE | _re.DOTALL
)


def _artifact_page_csp(allow_network: bool) -> str:
    base = (
        _ARTIFACT_PREVIEW_FRAME_NETWORK_CSP if allow_network else _ARTIFACT_PREVIEW_FRAME_STRICT_CSP
    )
    directives = [
        part.strip()
        for part in base.split(";")
        if part.strip() and not part.strip().startswith(("frame-ancestors", "sandbox"))
    ]
    return "; ".join([*directives, "frame-ancestors 'none'", _ARTIFACT_PAGE_SANDBOX])


def _artifact_page_with_prelude(html: str) -> str:
    match = _ARTIFACT_PAGE_PRELUDE_AT.match(html)
    at = match.end() if match else 0
    return html[:at] + _ARTIFACT_PAGE_PRELUDE + html[at:]


def _prune_artifact_pages(now: float, subject: str, incoming: int) -> None:
    """Drop expired pages, then the oldest until `incoming` bytes fit the subject's and the total budget."""
    for token, (created, *_) in list(_artifact_pages.items()):
        if now - created > _ARTIFACT_PAGE_TTL_SECONDS:
            _artifact_pages.pop(token, None)

    def mine() -> list[str]:
        return [token for token, entry in _artifact_pages.items() if entry[3] == subject]

    def size(tokens) -> int:
        return sum(len(_artifact_pages[token][1]) for token in tokens)

    own = mine()
    while own and (
        len(own) >= _ARTIFACT_PAGE_MAX_PAGES
        or size(own) + incoming > _ARTIFACT_PAGE_MAX_SUBJECT_BYTES
    ):
        _artifact_pages.pop(own.pop(0))
    while _artifact_pages and (
        len(_artifact_pages) >= _ARTIFACT_PAGE_MAX_TOTAL_PAGES
        or size(_artifact_pages) + incoming > _ARTIFACT_PAGE_MAX_TOTAL_BYTES
    ):
        _artifact_pages.pop(next(iter(_artifact_pages)))


class ArtifactPreviewPageRequest(BaseModel):
    html: str
    allow_network: bool = False


@studio_router.post("/artifact-preview-page", include_in_schema = False)
async def create_artifact_preview_page(
    request: ArtifactPreviewPageRequest, current_subject: str = Depends(get_current_subject)
):
    """Stage chat HTML for the user's own browser; returns the path that serves it."""
    body = _artifact_page_with_prelude(request.html).encode("utf-8")
    if len(body) > _ARTIFACT_PAGE_MAX_BYTES:
        raise HTTPException(status_code = 413, detail = "This page is too large to open")
    now = time.monotonic()
    _prune_artifact_pages(now, current_subject, len(body))
    token = _secrets.token_urlsafe(24)
    _artifact_pages[token] = (now, body, request.allow_network, current_subject)
    return {"path": f"/api/inference/artifact-preview-page/{token}"}


@studio_router.get("/artifact-preview-page/{token}", include_in_schema = False)
async def artifact_preview_page(token: str):
    """Unauthenticated: an outside browser has no Unsloth session, so the token is the capability."""
    entry = _artifact_pages.get(token)
    if entry is None or time.monotonic() - entry[0] > _ARTIFACT_PAGE_TTL_SECONDS:
        _artifact_pages.pop(token, None)
        return Response(
            content = "This preview has expired. Open it again from the chat in Unsloth Studio.",
            status_code = 404,
            media_type = "text/plain; charset=utf-8",
            headers = {"Cache-Control": "no-store"},
        )
    _, body, allow_network, _ = entry
    return Response(
        content = body,
        media_type = "text/html; charset=utf-8",
        headers = {
            "Cache-Control": "no-store",
            "Content-Security-Policy": _artifact_page_csp(allow_network),
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )


from core.inference import react_preview


class ArtifactReactCompileRequest(BaseModel):
    source: str
    lang: Literal["jsx", "tsx"] = "tsx"


@studio_router.post("/artifact-react-compile", include_in_schema = False)
async def compile_artifact_react_preview(
    request: ArtifactReactCompileRequest, current_subject: str = Depends(get_current_subject)
):
    """Compile a chat React component for the preview frame; Node only transpiles, never runs it."""
    if len(request.source.encode("utf-8", "surrogatepass")) > react_preview.MAX_SOURCE_BYTES:
        raise HTTPException(status_code = 413, detail = "This component is too large to preview")
    return await react_preview.compile_react_preview_async(request.source, request.lang)


# A bare "*" is refused: such a template gets the default-deny.
_MCP_APP_DOMAIN_RE = _re.compile(
    r"^(?:(?:https?|wss?)://)?"
    r"(?:\*\.)?"
    r"(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)*"
    r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
    r"(?::[0-9]{1,5})?$"
)
_MCP_APP_MAX_DOMAINS = 24
# Documents/workers from these schemes inherit this policy and origin; bare "https:" would equal "*".
_MCP_APP_LOCAL_SCHEMES = frozenset({"blob:", "data:"})


def _mcp_app_domains(raw: Optional[str], local_schemes: bool = True) -> list:
    """Non-host entries are dropped: these come from the browser and go into a response header."""
    out = []
    for part in (raw or "").split(","):
        candidate = part.strip()
        if local_schemes and candidate.lower() in _MCP_APP_LOCAL_SCHEMES:
            out.append(candidate.lower())
        elif _MCP_APP_DOMAIN_RE.fullmatch(candidate):
            out.append(candidate)
    return out[:_MCP_APP_MAX_DOMAINS]


def _mcp_app_csp(connect: list, resource: list, frame: list, base_uri: list) -> str:
    none = "'none'"
    directives = {
        "default-src": [],
        "script-src": ["'unsafe-inline'", *resource],
        "style-src": ["'unsafe-inline'", *resource],
        "img-src": ["data:", "blob:", *resource],
        "font-src": ["data:", *resource],
        "media-src": ["data:", "blob:", *resource],
        "connect-src": connect,
        "frame-src": frame,
        "worker-src": ["blob:"] if "blob:" in resource else [],
        "object-src": [],
        "base-uri": base_uri,
        "form-action": [],
        "frame-ancestors": [_ARTIFACT_PREVIEW_FRAME_ANCESTORS],
    }
    policy = [f"{name} {' '.join(srcs) or none}" for name, srcs in directives.items()]
    return "; ".join(policy) + "; sandbox allow-scripts"


@studio_router.get("/mcp-app-frame", include_in_schema = False)
async def mcp_app_frame(
    connect: Optional[str] = None,
    resource: Optional[str] = None,
    frame: Optional[str] = None,
    base_uri: Optional[str] = None,
):
    """Unauthenticated like the canvas shell: no server resource here; calls use the authenticated /ui-tool-call."""
    csp = _mcp_app_csp(
        _mcp_app_domains(connect),
        _mcp_app_domains(resource),
        _mcp_app_domains(frame),
        _mcp_app_domains(base_uri, local_schemes = False),
    )
    return Response(
        content = _artifact_preview_frame_html(),
        media_type = "text/html; charset=utf-8",
        headers = {
            "Cache-Control": "no-store",
            "Content-Security-Policy": csp,
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )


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


# ──────────────────────────────────────────────────────────────────────────
# Parts of this module, kept in their own files. Each runs here, with this module's globals, in the
# order it held in this file, so the module is the same as when they were inline: same names, same
# route order, and patches on routes.inference.<name> reach them. See scripts/inference_split.
# ──────────────────────────────────────────────────────────────────────────


def _run_part(stem: str) -> None:
    path = Path(__file__).with_name("inference_parts") / f"{stem}.py"
    exec(compile(path.read_text(encoding = "utf-8"), str(path), "exec"), globals())


_run_part("cancel_upstream")
_run_part("chat_prompting")
_run_part("display_text")
_run_part("monitor")
_run_part("gguf_launch")
_run_part("switch_gate")
_run_part("request_inputs")
_run_part("auto_switch")
_run_part("preview_gpu_seats")
_run_part("memory_estimate")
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
