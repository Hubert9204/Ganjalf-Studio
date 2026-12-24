# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Run control and status: /cancel, tool confirmations, /monitor, /sampling-defaults, /generate/stream, /llama-flags, /status, /load-progress.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.


from fastapi import HTTPException
from pydantic import Field


@studio_router.post("/cancel")
async def cancel_inference(request: Request, current_subject: str = Depends(get_current_subject)):
    """Cancel in-flight inference requests.

    Body (JSON, at least one key required):
      cancel_id    - preferred: per-run UUID, matched exclusively.
      session_id   - fallback when cancel_id is absent.
      completion_id - fallback when cancel_id is absent.

    A cancel_id arriving before its stream registers is stashed briefly and
    replayed on registration. Returns {"cancelled": N}.
    """
    try:
        body = await request.json()
        if not isinstance(body, dict):
            body = {}
    except Exception as e:
        logger.debug("Failed to parse cancel request body: %s", e)
        body = {}

    cancel_id = body.get("cancel_id")
    if isinstance(cancel_id, str) and cancel_id:
        return {"cancelled": _cancel_by_cancel_id_or_stash(cancel_id)}

    keys = []
    # `message_id`: Anthropic passthrough id, so /v1/messages clients can cancel.
    for k in ("completion_id", "session_id", "message_id"):
        v = body.get(k)
        if isinstance(v, str) and v:
            keys.append(v)

    if not keys:
        return {"cancelled": 0}

    n = _cancel_by_keys(keys)
    return {"cancelled": n}


@studio_router.post("/tool-confirm")
async def confirm_tool_call(
    request: ToolConfirmRequest, current_subject: str = Depends(get_current_subject)
):
    full_access = request.permission_mode == "full"
    if full_access and (
        not auth_policy.full_access_permitted() or auth_policy.api_full_access_refused()
    ):
        raise HTTPException(
            status_code = 403,
            detail = "Full access is only available to the installation owner in the Ganjalf UI "
            "(API callers require UNSLOTH_STUDIO_ALLOW_API_FULL_ACCESS=1).",
        )
    # Approving a host-path call unsandboxes it: like Full access, the UI's choice, not an API key's. Deny stays open.
    if (
        request.decision == "allow"
        and auth_policy.api_full_access_refused()
        and tool_decision_grants_host_access(request.approval_id, request.session_id)
    ):
        raise HTTPException(
            status_code = 403,
            detail = "This tool call reaches files outside the sandbox, and API keys cannot approve "
            "that: approve it in the Ganjalf UI, or set UNSLOTH_STUDIO_ALLOW_API_FULL_ACCESS=1 on "
            "the server to allow it.",
        )
    matched = resolve_tool_decision(
        request.approval_id,
        request.decision,
        session_id = request.session_id,
        full_access = full_access,
    )
    if not matched:
        raise HTTPException(status_code = 404, detail = "No pending tool call confirmation")
    # An older backend ignores the new request field; clients require this acknowledgement.
    return {"resolved": True, **({"full_access_granted": True} if full_access else {})}


class SudoPasswordRequest(BaseModel):
    """Ganjalf: the user's answer to a sudo password box. Never logged or stored."""

    prompt_id: str
    session_id: Optional[str] = None
    password: Optional[str] = Field(default = None, max_length = 1024, repr = False)


@studio_router.post("/sudo-password")
async def sudo_password(
    body: SudoPasswordRequest, current_subject: str = Depends(get_current_subject)
):
    from core.inference.sudo_prompt import resolve_prompt
    from utils.account_context import current_account_id

    if not resolve_prompt(body.prompt_id, body.session_id, current_account_id(), body.password):
        raise HTTPException(status_code = 404, detail = "No pending password request")
    return {"resolved": True}


class BrowserActionClaimRequest(BaseModel):
    action_id: str = Field(min_length = 1, max_length = 64)
    session_id: Optional[str] = None


@studio_router.post("/browser-action-claim")
async def browser_action_claim(
    body: BrowserActionClaimRequest, current_subject: str = Depends(get_current_subject)
):
    from state.browser_actions import claim_browser_action
    from utils.account_context import current_account_id

    remaining = claim_browser_action(body.action_id, body.session_id, current_account_id())
    if remaining is None:
        raise HTTPException(status_code = 404, detail = "No unclaimed browser action")
    return {"remaining_s": remaining}


@studio_router.post("/browser-action-result")
async def browser_action_result(
    body: BrowserActionResultRequest, current_subject: str = Depends(get_current_subject)
):
    from state.browser_actions import resolve_browser_action
    from utils.account_context import current_account_id

    if not resolve_browser_action(
        body.action_id, body.result, body.session_id, current_account_id()
    ):
        raise HTTPException(status_code = 404, detail = "No pending browser action")
    return {"resolved": True}


@studio_router.post("/tool-approval-status")
async def tool_approval_status(
    request: ToolApprovalStatusRequest, current_subject: str = Depends(get_current_subject)
):
    """Whether a parked approval is still waiting on a human.

    A reopened tab restores Approve/Deny from a saved card that has no result and an approval id.
    That shape is identical whether the call is still parked or the user already answered it and
    the tool is mid-flight, since the result only arrives with tool_end. Without this the tab
    re-arms the answered one and every press 404s.

    POST rather than GET so the id travels in the body instead of a URL that lands in logs.
    """
    return {"pending": tool_decision_is_pending(request.approval_id, request.session_id)}


@studio_router.get("/monitor")
async def get_api_monitor(current_subject: str = Depends(get_current_subject)):
    """Return recent OpenAI-compatible API activity for Unsloth."""
    # Off-loop: first get_inference_backend() waits on hardware detection.
    active_model, context_length, queue, direct_busy = await asyncio.to_thread(
        lambda: (
            _monitor_active_model(),
            _monitor_context_length(),
            _monitor_queue_state(),
            _direct_llama_is_busy(),
        )
    )
    if account_access.resident_hidden("chat", active_model):
        active_model, context_length = None, None
    active_requests = api_monitor.active_count(subject = current_subject)
    # Direct llama calls (RAG caption/OCR) open no row; count the server-wide queue too.
    queue_busy = bool(queue) and bool(queue.get("active") or queue.get("queued"))
    # direct_busy stands alone: with admission control off the queue readout is None.
    if active_requests or queue_busy or direct_busy:
        operating_status = "generating"
    elif active_model:
        operating_status = "ready"
    else:
        operating_status = "idle"
    # Logging off makes snapshot() empty, like an idle Unsloth; flag disabled so the UI can say why.
    return {
        "status": operating_status,
        # Browser clock may disagree over a tunnel; the monitor dates snapshots against this.
        "server_time": time.time(),
        "active_model": active_model,
        "context_length": context_length,
        "active_requests": active_requests,
        "queue": queue,
        "logging_enabled": api_monitor.enabled,
        "entries": api_monitor.snapshot(include_details = False, subject = current_subject),
    }


@studio_router.get("/sampling-defaults")
async def get_sampling_defaults(model: str, current_subject: str = Depends(get_current_subject)):
    """The sampling a /v1 request naming ``model`` gets for every field it leaves out.

    The same resolution the request path applies (operator ``UNSLOTH_SAMPLING_*`` pins, then the
    model's recommendation, then the schema default), so the API page's example request shows the
    values a client would actually get. Off-loop: the first read of a model loads its YAML.
    """
    # A kept model answers its own requests: route as the request path does, so the backend getters
    # below read that slot rather than the primary.
    await _route_to_extra_slot(model, touch = False)
    return await asyncio.to_thread(_sampling_defaults_for, model)


def _sampling_defaults_for(model: str) -> dict:
    """``resolve_effective_sampling`` as the request path calls it. For the loaded llama model that
    keys on its identifier and passes its default thinking mode: Qwen3-family recommendations
    differ between thinking and non-thinking, and leaving it out shows values a request never gets.
    """
    from utils.inference.inference_config import resolve_effective_sampling

    model_id, thinking = model, None
    llama_backend = get_llama_cpp_backend()
    # Another account's resident stays hidden, as on the monitor: resolving against it would tell
    # the caller which model that account has loaded.
    if getattr(llama_backend, "is_loaded", False) and not account_access.resident_hidden(
        "chat", _monitor_active_model()
    ):
        identifier = getattr(llama_backend, "model_identifier", None)
        names = {n for n in (identifier, _llama_public_model_id(llama_backend)) if n}
        if model in names or model.rsplit(":", 1)[0] in names:
            model_id = identifier or model
            thinking = _sampling_thinking_mode(
                llama_backend,
                ChatCompletionRequest(messages = [{"role": "user", "content": "Hello!"}]),
            )
    return resolve_effective_sampling(model_id, {}, thinking = thinking)


@studio_router.delete("/monitor")
async def clear_api_monitor(current_subject: str = Depends(get_current_subject)):
    """Drop this caller's recorded API history so a debugging session starts clean.

    Scoped to the current subject, like every read on the monitor: an unscoped
    wipe would erase another user's history and zero their active-request count
    while their generation is still streaming.

    The caller's own in-flight requests are dropped from the log too; they keep
    streaming to their client, they just stop being reported here (a later append
    re-adds nothing, since the entry id no longer resolves).
    """
    api_monitor.clear(subject = current_subject)
    return {"cleared": True}


@studio_router.get("/monitor/{entry_id}")
async def get_api_monitor_entry(
    entry_id: str,
    current_subject: str = Depends(get_current_subject),
    include_prompt: bool = True,
):
    """Return full prompt/reply details for one OpenAI-compatible API request."""
    entry = api_monitor.get(entry_id, subject = current_subject, include_prompt = include_prompt)
    if entry is None:
        raise HTTPException(status_code = 404, detail = "Monitor entry not found")
    return entry


def _decoded_resized_image(backend, encoded: str):
    from PIL import Image
    from io import BytesIO

    image_data = base64.b64decode(encoded)
    image = Image.open(BytesIO(image_data))
    image.load()
    image = exif_upright(image)
    # After the resize: converting first resamples interpolated RGB, a different picture.
    return _mcp_flattened_rgb(backend.resize_image(image))


# Every turn resends earlier pictures; re-decoding a 12 MP photo costs hundreds of ms each.
_HISTORY_IMAGE_MEMO: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
_HISTORY_IMAGE_MEMO_MAX_BYTES = 96 * 1024 * 1024
_HISTORY_IMAGE_MEMO_MAX_ENTRIES = 64
_history_image_memo_bytes = 0
_history_image_memo_lock = threading.Lock()


def _history_image_memo_side(backend):
    """The side the backend resizes to, or None when it does not say (nothing is memoized)."""
    side_of = getattr(backend, "image_max_side", None)
    return side_of() if callable(side_of) else None


def _stamped_copy(image, png_b64: str):
    """A private copy for the caller, carrying the PNG so the orchestrator need not encode it."""
    from core.inference.orchestrator import PNG_B64_STAMP

    copy = image.copy()
    setattr(copy, PNG_B64_STAMP, ((copy.mode, copy.size), png_b64))
    return copy


def _decode_and_resize_image(backend, encoded: str):
    """Off the event loop. The decode is forced so a truncated picture is a bad request here, and
    the result is flattened RGB: CMYK, PA, F and LAB decode and none can be saved back, and a plain
    convert would turn a transparent background black under dark ink. Successful results are
    remembered per payload and resize side; failures raise each time."""
    global _history_image_memo_bytes
    side = _history_image_memo_side(backend)
    if side is None:
        return _decoded_resized_image(backend, encoded)
    key = (_hashlib.sha256(encoded.encode("utf-8", "surrogatepass")).digest(), side)
    with _history_image_memo_lock:
        kept = _HISTORY_IMAGE_MEMO.get(key)
        if kept is not None:
            _HISTORY_IMAGE_MEMO.move_to_end(key)
    if kept is not None:
        return _stamped_copy(kept[0], kept[1])
    from core.inference.orchestrator import PNG_B64_STAMP, InferenceOrchestrator

    image = _decoded_resized_image(backend, encoded)
    png_b64 = InferenceOrchestrator._pil_to_base64(image)
    setattr(image, PNG_B64_STAMP, ((image.mode, image.size), png_b64))
    # A model switch mid-decode resized for another side; that result is not this key's.
    if _history_image_memo_side(backend) != side:
        return image
    kept = image.copy()
    # Pillow stores RGB at 4 bytes per pixel.
    size = len(png_b64) + 4 * kept.size[0] * kept.size[1]
    with _history_image_memo_lock:
        if key not in _HISTORY_IMAGE_MEMO and size <= _HISTORY_IMAGE_MEMO_MAX_BYTES:
            _HISTORY_IMAGE_MEMO[key] = (kept, png_b64, size)
            _history_image_memo_bytes += size
            while (
                _history_image_memo_bytes > _HISTORY_IMAGE_MEMO_MAX_BYTES
                or len(_HISTORY_IMAGE_MEMO) > _HISTORY_IMAGE_MEMO_MAX_ENTRIES
            ):
                _, dropped = _HISTORY_IMAGE_MEMO.popitem(last = False)
                _history_image_memo_bytes -= dropped[2]
    return image


# Caps retained rasters: ~4.8 KB base64 can decode to 1.92 MB (391x amplification).
_MAX_SERVED_IMAGES = 64


async def _decode_request_images(
    backend,
    encoded_images,
    decoded = None,
    reject = None,
):
    """Returns images in encoded_images order, decoding one at a time so one full-size raster is held; repeats count each time."""
    total = len(encoded_images)
    if total > _MAX_SERVED_IMAGES:
        detail = (
            f"This request carries {total} images; at most {_MAX_SERVED_IMAGES} are "
            "served per request. Send fewer, or split the conversation."
        )
        # Through the caller's reject, so an open API monitor row is failed, not left running.
        raise (
            reject(400, detail)
            if reject is not None
            else HTTPException(
                status_code = 400,
                detail = detail,
            )
        )
    ready = dict(decoded or {})
    images = []
    for encoded in encoded_images:
        if encoded not in ready:
            ready[encoded] = await asyncio.to_thread(_decode_and_resize_image, backend, encoded)
        images.append(ready[encoded])
    return images


@router.post("/generate/stream")
async def generate_stream(
    request: GenerateRequest,
    fastapi_request: Request,
    current_subject: str = Depends(get_current_subject),
):
    """
    Generate a chat response with Server-Sent Events (SSE) streaming.

    For vision models, provide image_base64 (base64-encoded image).
    """
    if account_access.managed_account() and await asyncio.to_thread(
        lambda: account_access.resident_hidden("chat", _loaded_slot_ident())
    ):
        raise HTTPException(status_code = 404, detail = "Model not found")
    # Enforce the preview-swap reject FIRST: later checks would run on the swapped model.
    # generate_stream skips _maybe_auto_switch_model, where this guard otherwise runs.
    from core.inference.llama_keepwarm import (
        mark_response_failed,
        note_admitted_inference,
        preview_swapped_since_entry,
    )

    _gs_scope = getattr(fastapi_request, "scope", None)
    # Count admitted inference in the tally the preview busy guard uses, not raw _inflight.
    note_admitted_inference(_gs_scope)
    # Reject if a preview swapped in since entry, including requests still pre-admission at the gate.
    if preview_swapped_since_entry(_gs_scope):
        raise HTTPException(
            status_code = 503,
            detail = "A preview is loading a model. Please retry shortly.",
            headers = {"Retry-After": "1"},
        )

    backend = await asyncio.to_thread(get_inference_backend)

    if not backend.active_model_name:
        raise HTTPException(
            status_code = 400,
            detail = "No model loaded. Call POST /inference/load first.",
            headers = problem_headers("not_loaded", kind = "llm"),
        )
    # Decode image if provided (vision models)
    image = None
    if request.image_base64:
        try:
            # Check current model supports vision
            model_info = backend.models.get(backend.active_model_name, {})
            if not model_info.get("is_vision"):
                raise HTTPException(
                    status_code = 400,
                    detail = "Image provided but current model is text-only. Load a vision model.",
                )

            image = await asyncio.to_thread(
                _decode_and_resize_image,
                backend,
                request.image_base64,
            )

        except HTTPException:
            raise
        except Exception as e:
            raise log_and_http_error(
                e,
                400,
                "Failed to decode image",
                event = "inference.decode_image_failed",
                log = logger,
            )

    cancel_event = threading.Event()

    async def stream():
        gen = None
        completed = False
        # Watch for disconnect: the generator only awaits to_thread(next), so it would not notice.
        disconnect_watcher = asyncio.create_task(
            _await_disconnect_then_cancel(fastapi_request, cancel_event)
        )
        # Registered inside the generator, under its unregistering finally, so an unstarted body leaks nothing.
        _tracker = _TrackedCancel(cancel_event, model = backend.active_model_name)
        _tracker.__enter__()
        try:
            gen = backend.generate_chat_response(
                messages = request.messages,
                system_prompt = request.system_prompt,
                image = image,
                temperature = request.temperature,
                top_p = request.top_p,
                top_k = request.top_k,
                min_p = request.min_p,
                max_new_tokens = request.max_new_tokens,
                repetition_penalty = request.repetition_penalty,
                presence_penalty = request.presence_penalty,
                cancel_event = cancel_event,
            )
            gen_step = ThreadStepper(gen).next
            _DONE = object()
            while True:
                if cancel_event.is_set():
                    # Closing the generator does not signal a subprocess backend; reset here.
                    backend.reset_generation_state(cancel_event)
                    # Flag failed so the middleware does not claim the model on a cancelled stream.
                    mark_response_failed(_gs_scope)
                    break
                chunk = await gen_step(_DONE)
                if chunk is _DONE:
                    if cancel_event.is_set():
                        mark_response_failed(_gs_scope)
                        break
                    completed = True
                    break
                if isinstance(chunk, GenStreamError):
                    # In-band backend sentinel under a sent 200: flag failed so the middleware won't claim.
                    mark_response_failed(_gs_scope)
                    yield f"data: {json.dumps({'error': _friendly_gen_stream_error(chunk)})}\n\n"
                    yield "data: [DONE]\n\n"
                    return
                yield f"data: {json.dumps({'content': chunk})}\n\n"
            if completed:
                yield "data: [DONE]\n\n"

        except asyncio.CancelledError:
            cancel_event.set()
            backend.reset_generation_state(cancel_event)
            raise
        except Exception as e:
            cancel_event.set()
            backend.reset_generation_state(cancel_event)
            logger.error(f"Error during generation: {e}", exc_info = True)
            # Already sent 200: flag failure out-of-band so the middleware won't claim the model.
            mark_response_failed(_gs_scope)
            yield f"data: {json.dumps({'error': _friendly_error(e)})}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            # Nested so a teardown failure still unregisters; a phantom entry 409s swaps.
            try:
                await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
                if not completed and not cancel_event.is_set():
                    cancel_event.set()
                    backend.reset_generation_state(cancel_event)
                if gen is not None:
                    try:
                        await asyncio.to_thread(gen.close)
                    except (RuntimeError, ValueError):
                        pass
            finally:
                _tracker.__exit__(None, None, None)

    return _sse_streaming_response(stream())


def _probe_llama_cpp_status(llama_backend) -> tuple[bool, dict]:
    """Read llama.cpp capabilities and release freshness without raising."""
    try:
        binary = type(llama_backend)._find_llama_server_binary()
        capabilities = type(llama_backend).probe_server_capabilities(binary)
        # Treat a discovered but inconclusive binary as MTP-compatible.
        supports_mtp = bool(
            capabilities.get("supports_mtp", False)
            or (
                capabilities.get("found", False)
                and capabilities.get("mtp_probe_inconclusive", False)
            )
        )
    except Exception:
        binary = None
        supports_mtp = False  # no usable binary: MTP genuinely unavailable
    try:
        from utils.llama_cpp_freshness import check_prebuilt_freshness
        freshness = check_prebuilt_freshness(binary)
    except Exception:
        freshness = {}
    return supports_mtp, freshness


def _parallel_slots_are_clamped() -> bool:
    """Whether this build clamps to one slot, asked of the load's own helper so they cannot drift; the editor needs it to accept batches that run."""
    return _effective_parallel_slots(2) == 1


async def _effective_default_slots(fastapi_request) -> tuple[int, bool]:
    """Probes the binary in a thread: a cold cache can take ten seconds and would stall every request."""
    requested = _resolve_parallel_slots(_NoParallelRequest(), fastapi_request)
    if requested <= 1:
        # Still probe: the editor sizes an explicit Slots value by whether this build clamps.
        return requested, await asyncio.to_thread(_parallel_slots_are_clamped)
    effective = await asyncio.to_thread(_effective_parallel_slots, requested)
    return effective, effective == 1


@router.get("/llama-flags", response_model = LlamaFlagCatalogResponse)
async def get_llama_flags(
    fastapi_request: Request = None,
    managed_only: bool = False,
    current_subject: str = Depends(get_current_subject),
):
    """Flags the installed llama-server accepts, for the extra-arguments editor.

    Cheap to call: ``probe_server_capabilities`` caches on the binary's revision, so
    only the first call after an install or an update runs the 10s ``--help`` probe.
    A failed probe answers ``probe_ok = false`` with no flags rather than erroring, so
    the editor degrades to "cannot verify" instead of blocking every argument.

    ``managed_only`` skips the probe entirely. The denylist is Unsloth's own and needs
    no binary to read, while the caller that needs it most is the panel sanitizing a
    stored list before it becomes an explicit request: making that wait on a cold
    ``--help`` would leave a legacy flag in the request for as long as the probe runs.
    """
    from core.inference.llama_server_args import (
        WINDOWS_COMMAND_LIMIT,
        WINDOWS_COMMAND_RESERVE,
        max_extra_args_bytes,
        sorted_managed_flags,
    )

    _default_slots, _slots_clamped = await _effective_default_slots(fastapi_request)
    # Size limits this host enforces, so editors reject what the server would reject with a 400.
    limits = {
        "max_bytes": max_extra_args_bytes(),
        "windows_command_budget": (
            WINDOWS_COMMAND_LIMIT - WINDOWS_COMMAND_RESERVE if sys.platform == "win32" else 0
        ),
        # Effective default slot count after clamps; llama-server aborts on a batch below the slots.
        "default_parallel_slots": _default_slots,
        "parallel_slots_clamped": _slots_clamped,
    }

    if managed_only:
        return LlamaFlagCatalogResponse(
            flags = {},
            managed = sorted_managed_flags(),
            # No probe was attempted, so nothing here can say a flag is a typo.
            probe_ok = False,
            **limits,
        )
    try:
        backend = get_llama_cpp_backend()
        # Off-loop: a cold cache runs `llama-server --help` with a 10s timeout.
        capabilities = await asyncio.to_thread(type(backend).probe_server_capabilities)
        flags = capabilities.get("flags") or {}
        switch_flags = list(capabilities.get("switch_flags") or ())
        # Read the probe's own result: a partial --help catalogue would mark later flags as typos.
        probe_ok = (
            bool(capabilities.get("found"))
            and bool(flags)
            and bool(capabilities.get("help_probe_ok", True))
        )
    except Exception as exc:  # noqa: BLE001 -- an unverifiable flag is not a failed request
        logger.debug(f"llama-server flag catalogue unavailable: {exc}")
        flags = {}
        switch_flags = []
        probe_ok = False
    return LlamaFlagCatalogResponse(
        flags = {str(k): str(v) for k, v in flags.items()},
        managed = sorted_managed_flags(),
        switch_flags = [str(flag) for flag in switch_flags],
        probe_ok = probe_ok,
        **limits,
    )


@router.get("/status", response_model = InferenceStatusResponse)
async def inference_status(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
    model: Optional[str] = None,
):
    """`GET /api/inference/status`, redacted the way the image and video status routes are.

    A chat or GGUF row loaded from an inventory reference RETAINS the resolved absolute path
    as the resident model identity, and it comes back out here through `active_model`,
    `model_identifier` and `loaded`. This route answers long after the request that resolved
    the reference has ended, so there is no handle in the request context to put back and
    `restore_inventory_handles` cannot help: the redactor hands out the same opaque reference
    the caller sent instead. Without it, an API-key caller recovered the path the inventory
    redaction exists to hide by loading the row and then polling status.
    """
    from hub.utils.host_paths import redact_host_paths
    return redact_host_paths(
        await get_status(current_subject = current_subject, model = model),
        via_api_key = via_api_key,
    )


async def get_status(current_subject: str, model: Optional[str] = None):
    """Status of the slot serving ``model`` (the primary one by default), listing every loaded model."""
    slot = await _route_to_extra_slot(model, touch = False)
    response = await _slot_status(current_subject)
    if isinstance(response, InferenceStatusResponse) and response.is_gguf:
        response.resident_mib, response.resident_on_gpu = _llama_resident()
    elif isinstance(response, InferenceStatusResponse) and response.is_npu:
        # Off Linux psutil finds lemond's children by reading every process: not on the loop.
        response.resident_mib, response.resident_on_gpu = await asyncio.to_thread(_npu_resident_mib)
    if isinstance(response, InferenceStatusResponse):
        from utils.multi_model_settings import get_multi_model_mode

        response.multi_model_mode = await asyncio.to_thread(get_multi_model_mode)
        active = response.active_model
        response.serving = [active] if active else []
        served = [(response.model_identifier or active, response.gguf_variant)] if active else []
        for other in (None, *model_slots.visible()):
            if other is not slot:
                entries, checkpoints, quant = await asyncio.to_thread(
                    model_slots.in_slot, other, _slot_entries_and_checkpoints
                )
                response.loaded += [e["id"] for e in entries if e["id"] not in response.loaded]
                for e in entries:
                    # By checkpoint: two local files can share a label.
                    key = (checkpoints.get(e["id"]) or e["id"], quant.get(e["id"]))
                    if key not in served:
                        response.serving.append(e["id"])
                        served.append(key)
        names = [c for c, _ in served]
        response.serving_checkpoints = [
            f"{c}:{q}" if q and names.count(c) > 1 else c for c, q in served
        ]
        response.serving_quants = [q for _, q in served]
        if active and response.model_identifier:
            response.model_identifier = response.serving_checkpoints[0]
    return response


def _llama_resident() -> "tuple[Optional[int], Optional[bool]]":
    """The routed slot's llama-server footprint, and whether it is model buffers on the GPUs /api/system
    reports: True (parsed buffers), False (a CPU-only build's RSS), None (unknown)."""
    try:
        llama = get_llama_cpp_backend()
        if not getattr(llama, "is_loaded", False):
            return None, None
        mib = llama.resident_memory_mib()
        if mib is None:
            return None, None
        # resident_memory_mib() reports these buffers when there are any, else falls back to RSS.
        buffers = getattr(llama, "reclaimable_gpu_memory_gb", None)
        if callable(buffers) and buffers():
            return mib, True
        from core.inference.llama_cpp import LlamaCppBackend as _Llama

        # No parsed buffers proves nothing (Vulkan, SYCL); only a CPU-only build is a CPU run.
        return mib, (False if _Llama._backend_lacks_gpu_lib() else None)
    except Exception:  # noqa: BLE001 - optional decoration on a status read
        return None, None


def _npu_resident_mib() -> "tuple[Optional[int], Optional[bool]]":
    """RSS of lemond's process tree, floored at the catalog size: NPU buffers can miss the working set."""
    try:
        from core.inference.npu_backend import peek_npu_backend

        npu = peek_npu_backend()
        resident = npu.resident() if npu is not None else None
        if resident is None:
            return None, None
        measured = 0
        pid = getattr(getattr(npu, "_server", None), "pid", None)
        if isinstance(pid, int):
            import psutil

            from utils.process_tree import linux_descendant_pids

            try:
                root = psutil.Process(pid)
                descendants = linux_descendant_pids(pid)
                tree = root.children(recursive = True) if descendants is None else descendants
            except psutil.Error:
                root, tree = None, []
            for proc in [root, *tree] if root is not None else []:
                try:
                    proc = psutil.Process(proc) if isinstance(proc, int) else proc
                    measured += proc.memory_info().rss
                except psutil.Error:
                    continue
        # Lemonade lists sizes in decimal GB.
        size_gb = resident.model.size_gb
        catalog = size_gb * 1000**3 if size_gb else 0
        mib = int(max(measured, catalog) // (1024 * 1024))
        return (mib, False) if mib > 0 else (None, None)
    except Exception:  # noqa: BLE001 - optional decoration on a status read
        return None, None


def _slot_entries_and_checkpoints() -> "tuple[list[dict], dict[str, str], dict[str, str]]":
    """This slot's /v1/models entries, the checkpoint each local one is loaded from, and its quant."""
    checkpoints: dict[str, str] = {}
    quant: dict[str, str] = {}
    llama = get_llama_cpp_backend()
    if getattr(llama, "is_loaded", False):
        public = _llama_public_model_id(llama)
        if public:
            checkpoints[public] = _llama_status_model_ids(llama)[1] or public
            if getattr(llama, "hf_variant", None):
                quant[public] = llama.hf_variant
    backend = _peek_inference_backend()
    name = getattr(backend, "active_model_name", None)
    if name:
        checkpoints[_orchestrator_public_model_id(backend) or name] = name
    return _slot_model_objects(), checkpoints, quant


async def _slot_status(current_subject: str):
    """Reports whichever backend (Unsloth or llama-server) is active."""
    on_primary = routed_slot.get() is None
    backend = _peek_inference_backend()
    if getattr(backend, "_managed_engine", None) is not None:
        await asyncio.to_thread(reap_dead_managed_engine, backend)
    if on_primary and account_access.resident_hidden("chat"):
        return account_access.hidden_chat_status_response()
    try:
        llama_backend = get_llama_cpp_backend()
        if (
            on_primary
            and account_access.managed_account()
            and account_access.resident_hidden("chat", _loaded_slot_ident())
        ):
            return account_access.hidden_chat_status_response()

        # Cold subprocess/GitHub probes must not block the loop or the default executor.
        _supports_mtp, _freshness = await asyncio.get_running_loop().run_in_executor(
            _STATUS_PROBE_EXECUTOR,
            run_as,
            current_account(),
            _probe_llama_cpp_status,
            llama_backend,
        )
        _stale = bool(_freshness.get("stale"))
        _installed_tag = _freshness.get("installed_tag")
        _latest_tag = _freshness.get("latest_tag")

        with _scoped_load_attempts_lock:

            def visible_attempt(attempt):
                return attempt is not None and (
                    not account_access.managed_account() or attempt.subject == current_account_id()
                )

            _tracked_loading_id = (
                _running_load_attempt.model_path if visible_attempt(_running_load_attempt) else ""
            )
            if not _tracked_loading_id:
                _queued = next(
                    (a for a in _pending_load_attempts.values() if visible_attempt(a)), None
                )
                _tracked_loading_id = _queued.model_path if _queued is not None else ""
        # The attempt holds what the client sent, which for an on-device model is a path.
        _tracked_loading_id = _loading_public_id(_tracked_loading_id) or ""
        _loading = [_tracked_loading_id] if _tracked_loading_id else []
        backend = _peek_inference_backend()

        from core.inference.npu_backend import peek_npu_backend
        from core.inference.npu_flm_args import flm_args_status

        _npu = peek_npu_backend()
        _npu_resident = _npu.resident() if _npu is not None and routed_slot.get() is None else None
        if _npu_resident is not None:
            _npu_model = _npu_resident.model
            return InferenceStatusResponse(
                active_model = _npu_model.id,
                model_identifier = _npu_model.model_path,
                is_npu = True,
                is_vision = _npu_model.vision,
                loading = _loading,
                loaded = [_npu_model.model_path],
                inference = load_inference_config(_npu_model.sampling_id),
                context_length = _npu_resident.context_length,
                requested_context_length = _npu_resident.requested_context_length,
                **flm_args_status(_npu_resident.flm_args),
                max_context_length = _npu_resident.max_context_length,
                npu_context_fit = _npu_resident.fitted_context_length,
                native_context_length = _npu_model.max_context_length,
                context_length_enforced = True,
                context_length_fitted = None,
                supports_reasoning = _npu_model.reasoning,
                reasoning_style = "enable_thinking",
                supports_tools = _npu_model.tools,
                llama_cpp_supports_mtp = _supports_mtp,
            )

        # If a GGUF model is loaded via llama-server, report that
        if llama_backend.is_loaded:
            _model_id = llama_backend.model_identifier
            # is_local_model below needs the flag; the helper reports identities, not provenance.
            _native_grant_backed = getattr(llama_backend, "_native_grant_backed", False)
            # Shared with /chat/count_tokens, so a client can tell whose tokenizer counted.
            _display_model_id, _reported_model_identifier = _llama_status_model_ids(llama_backend)
            _inference_cfg = load_inference_config(_model_id) if _model_id else None
            # Hide Unsloth's auto-applied bundled template: the frontend would re-send it as an override.
            _reported_chat_template_override = llama_backend.chat_template_override
            _auto_chat_template_override = resolve_effective_chat_template_override(
                model_identifier = _model_id,
                user_override = None,
            )
            if (
                _auto_chat_template_override is not None
                and _reported_chat_template_override == _auto_chat_template_override
            ):
                _reported_chat_template_override = None
            # Overwrite in the dict rather than pass as a second keyword (TypeError).
            _runtime_fields = _llama_runtime_fields(llama_backend)
            _runtime_fields["chat_template_override"] = _reported_chat_template_override
            return InferenceStatusResponse(
                active_model = _display_model_id,
                model_identifier = _reported_model_identifier,
                is_gguf = True,
                is_local_model = _loaded_is_local_model(
                    llama_backend, _native_grant_backed, _model_id
                ),
                gguf_variant = llama_backend.hf_variant,
                memory_warning = _status_load_warning(llama_backend),
                loading = _loading,
                # The GGUF load unloaded only the ACTIVE model; registry-cached ones stay in VRAM.
                loaded = ([_display_model_id] if _display_model_id else [])
                + [name for name in _standard_models_still_held() if name != _display_model_id],
                inference = _inference_cfg,
                **_runtime_fields,
                requested_context_length = llama_backend.requested_n_ctx,
                llama_cpp_supports_mtp = _supports_mtp,
                spec_fallback_binary_changed = _spec_fallback_binary_changed(llama_backend),
                spec_probe_retry_pending = _spec_probe_retry_pending(llama_backend),
                spec_dflash_retry_pending = _spec_dflash_retry_pending(llama_backend),
                spec_dspark_sidecar_absent = _spec_dspark_sidecar_absent(llama_backend),
                gpu_placement_paravirtual = _gpu_placement_paravirtual(),
                audio_probe_pending = _audio_probe_pending(llama_backend),
                diffusion_split_supported = _diffusion_split_supported(llama_backend),
                tensor_parallel_dropped_by_arch_gate = _arch_gate_dropped_tensor_parallel(
                    llama_backend
                ),
                llama_cpp_prebuilt_stale = _stale,
                llama_cpp_installed_tag = _installed_tag,
                llama_cpp_latest_tag = _latest_tag,
            )

        # Peek rather than build: the chat UI polls this from first paint.
        if backend is None:
            return InferenceStatusResponse(
                loading = _loading,
                llama_cpp_supports_mtp = _supports_mtp,
                llama_cpp_prebuilt_stale = _stale,
                llama_cpp_installed_tag = _installed_tag,
                llama_cpp_latest_tag = _latest_tag,
            )

        is_vision = False
        is_audio = False
        audio_type = None
        has_audio_input = False
        has_video_input = False
        # Snapshot before the await below: a load landing mid-await must not mix two models.
        _active = backend.active_model_name
        _loaded = list(backend.models.keys())
        model_info = {}
        if _active:
            model_info = backend.models.get(_active, {})
            is_vision = model_info.get("is_vision", False)
            is_audio = model_info.get("is_audio", False)
            audio_type = model_info.get("audio_type")
            has_audio_input = model_info.get("has_audio_input", False)
            has_video_input = model_info.get("has_video_input", False)
        chat_template_info = model_info.get("chat_template_info", {})
        chat_template = (
            chat_template_info.get("template") if isinstance(chat_template_info, dict) else None
        )

        # Non-GGUF: classify from the loaded template.
        _sf_flags, _ = _sf_rendered_features(backend, model_info)
        inference_config = load_inference_config(_active) if _active else None

        # Backend and attempt registry name one load, so compare public ids or path loads show twice.
        _loading_models = list(getattr(backend, "loading_models", set()))
        if _tracked_loading_id and not any(
            _loading_public_id(_name) == _tracked_loading_id for _name in _loading_models
        ):
            _loading_models.append(_tracked_loading_id)

        # Only the auto_map fallback can reach the Hub; skip the guard's probe otherwise.
        _requires_trc = False
        if _active:
            _known = _stored_trust_remote_code(model_info, inference_config)
            if _known is not None:
                _requires_trc = _known
            else:
                _requires_trc = await asyncio.get_running_loop().run_in_executor(
                    _STATUS_PROBE_EXECUTOR,
                    functools.partial(
                        _offline_guarded, [_active], _auto_map_trust_remote_code, _active
                    ),
                )

        return InferenceStatusResponse(
            engine = model_info.get("engine", "auto"),
            engine_parallelism = model_info.get("engine_parallelism", "tensor"),
            engine_precision = model_info.get("engine_precision", "auto"),
            **_managed_engine_launch_fields(model_info),
            gpu_ids = model_info.get("gpu_ids"),
            tensor_parallel = bool(model_info.get("tensor_parallel", False)),
            active_model = _active,
            model_identifier = _active,
            is_vision = is_vision,
            is_gguf = False,
            is_local_model = bool(_active and is_local_path(_active)),
            is_audio = is_audio,
            audio_type = audio_type,
            has_audio_input = has_audio_input,
            has_video_input = has_video_input,
            speaks = bool(model_info.get("speaks", False)),
            audio_family = model_info.get("audio_family"),
            audio_options = model_info.get("audio_options"),
            audio_workflows = model_info.get("audio_workflows"),
            audio_options_by_workflow = model_info.get("audio_options_by_workflow"),
            audio_workflow_tasks = model_info.get("audio_workflow_tasks"),
            audio_server_task = model_info.get("audio_server_task"),
            audio_convert = model_info.get("audio_convert"),
            audio_convert_route = model_info.get("audio_convert_route"),
            audio_clone = model_info.get("audio_clone"),
            audio_reference_text = model_info.get("audio_reference_text"),
            audio_required_inputs = model_info.get("audio_required_inputs"),
            audio_request_inputs = model_info.get("audio_request_inputs"),
            audio_device_fallback = model_info.get("audio_device_fallback"),
            audio_music = model_info.get("audio_music"),
            gguf_variant = model_info.get("gguf_variant"),
            is_mlx = bool(model_info.get("is_mlx", False)),
            mlx_kv_quant = model_info.get("mlx_kv_quant"),
            mlx_kv_quant_requested = model_info.get("mlx_kv_quant_requested"),
            **_unsloth_serving_fields(model_info),
            mlx_kv_bits = model_info.get("mlx_kv_bits"),
            mlx_kv_bits_requested = model_info.get("mlx_kv_bits_requested"),
            mlx_kv_quant_eligibility = model_info.get("mlx_kv_quant_eligibility"),
            mlx_kv_quant_reason = model_info.get("mlx_kv_quant_reason"),
            mlx_kv_quant_note = model_info.get("mlx_kv_quant_note"),
            mlx_int8_prefill = model_info.get("mlx_int8_prefill"),
            mlx_int8_prefill_requested = model_info.get("mlx_int8_prefill_requested"),
            mlx_int8_prefill_reason = model_info.get("mlx_int8_prefill_reason"),
            mlx_ane_prefill = model_info.get("mlx_ane_prefill"),
            mlx_ane_prefill_requested = model_info.get("mlx_ane_prefill_requested"),
            mlx_ane_prefill_reason = model_info.get("mlx_ane_prefill_reason"),
            mlx_fast_verify = model_info.get("mlx_fast_verify"),
            mlx_fast_verify_requested = model_info.get("mlx_fast_verify_requested"),
            mlx_fast_verify_reason = model_info.get("mlx_fast_verify_reason"),
            mlx_offload = model_info.get("mlx_offload"),
            # Ganjalf: with nothing loaded, say if a crashing llama-server is the reason.
            memory_warning = memory_estimate._mlx_offload_warning(model_info)
            or (None if _active else _recovery_blocked_reason()),
            chat_template_override = model_info.get("chat_template_override_requested"),
            chat_template_override_reason = model_info.get("chat_template_override_reason"),
            loading = _loading_models,
            loaded = _loaded,
            inference = inference_config,
            requires_trust_remote_code = _requires_trc,
            supports_reasoning = _sf_flags["supports_reasoning"],
            reasoning_style = _sf_flags["reasoning_style"],
            reasoning_effort_levels = _sf_flags.get("reasoning_effort_levels", []),
            reasoning_always_on = _sf_flags["reasoning_always_on"],
            supports_preserve_thinking = _sf_flags["supports_preserve_thinking"],
            preserve_thinking_default = _sf_flags.get("preserve_thinking_default", False),
            supports_tools = _sf_flags["supports_tools"],
            context_length = _positive_int_or_none(model_info.get("context_length")),
            native_context_length = _positive_int_or_none(model_info.get("native_context_length")),
            max_context_length = _positive_int_or_none(model_info.get("max_context_length")),
            mlx_context_budget = model_info.get("mlx_context_budget"),
            # 0 means size it yourself, None means none recorded; read requested_context_length or max_seq_length_requested, which non-GGUF loads stamp.
            requested_context_length = _nonnegative_int_or_none(
                model_info.get("requested_context_length")
                if model_info.get("requested_context_length") is not None
                else model_info.get("max_seq_length_requested")
            ),
            load_in_4bit = model_info.get("load_in_4bit_requested"),
            requested_gpu_ids = model_info.get("gpu_ids_requested"),
            chat_template = chat_template,
            llama_cpp_supports_mtp = _supports_mtp,
            llama_cpp_prebuilt_stale = _stale,
            llama_cpp_installed_tag = _installed_tag,
            llama_cpp_latest_tag = _latest_tag,
        )

    except Exception as e:
        logger.error(f"Error getting status: {e}", exc_info = True)
        raise HTTPException(status_code = 500, detail = "Failed to get status")


_load_progress_lock = threading.Lock()
_last_load_progress_step = -1


def _log_load_progress_step(fraction, phase):
    """One inference_load_progress line per 10% step, so a model load shows
    progress without a line per poll. Reset per load by _reset_load_progress_step."""
    global _last_load_progress_step
    step = int(max(0.0, min(float(fraction), 1.0)) * 10)
    with _load_progress_lock:
        prev = _last_load_progress_step
        if step == prev:
            return
        _last_load_progress_step = step
        if step < prev:
            return  # load regressed/restarted mid-poll; resync without logging
    logger.info("inference_load_progress", phase = phase or "", percent = step * 10)


def _reset_load_progress_step():
    """Arm the throttle for a new load so its first sampled step always logs,
    even a cached load that already reports fraction=1.0 on the first poll."""
    global _last_load_progress_step
    with _load_progress_lock:
        _last_load_progress_step = -1


@router.get("/load-progress", response_model = LoadProgressResponse)
async def get_load_progress(current_subject: str = Depends(get_current_subject)):
    """
    Return the active GGUF load's mmap/upload progress.

    During the warmup window after a GGUF download -- when llama-server pages
    ~tens-to-hundreds of GB of shards into the page cache before pushing layers
    to VRAM -- ``/api/inference/status`` only shows a generic spinner. This
    exposes sampled progress so the UI can render a real bar plus rate/ETA.

    Returns an empty payload (``phase=null, bytes=0``) when no load is in
    flight. The frontend should stop polling once ``phase`` becomes ``ready``.
    """
    loading = model_slots.visible_loading()
    if loading is None and account_access.resident_hidden("chat"):
        return account_access.hidden_resident_response()
    try:
        backend = loading[0].orchestrator if loading else _peek_inference_backend()
        managed = getattr(backend, "_managed_engine", None)
        if managed is not None and backend.loading_models:
            return LoadProgressResponse(phase = managed.phase)
        llama_backend = loading[0].llama if loading else get_llama_cpp_backend()
        progress = llama_backend.load_progress()
        if progress is None:
            return LoadProgressResponse()
        resp = LoadProgressResponse(**progress)
        _log_load_progress_step(resp.fraction, resp.phase)
        return resp
    except Exception as e:
        logger.warning(f"Error sampling load progress: {e}")
        return LoadProgressResponse()
