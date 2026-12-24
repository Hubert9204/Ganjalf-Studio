# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Model lifecycle: /load, /validate, /unload, memory estimates, runtime availability checks and the transformers upgrade.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.


def _mlx_runtime_settings_match(backend, request) -> bool:
    """match normalized MLX settings without forcing reloads for backends that do not record them."""
    entry = backend.models.get(backend.active_model_name, {}) or {}
    if "mlx_kv_quant_requested" not in entry:
        return True
    from core.inference.mlx_inference import (
        encode_mlx_kv_quant,
        normalize_mlx_offload,
        parse_mlx_kv_quant,
    )

    from core.inference.mlx_speculative import mlx_spec_mode

    requested = encode_mlx_kv_quant(*parse_mlx_kv_quant(getattr(request, "mlx_kv_quant", None)))
    return (
        entry["mlx_kv_quant_requested"] == requested
        and (entry.get("chat_template_override_requested") or None)
        == (request.chat_template_override or None)
        and bool(entry.get("mlx_int8_prefill_requested"))
        == bool(getattr(request, "mlx_int8_prefill", False))
        and bool(entry.get("mlx_ane_prefill_requested"))
        == bool(getattr(request, "mlx_ane_prefill", False))
        and bool(entry.get("mlx_fast_verify_requested"))
        == bool(getattr(request, "mlx_fast_verify", False))
        and bool(entry.get("disable_vision")) == bool(getattr(request, "disable_vision", False))
        and entry.get("reasoning_budget", -1) == request.reasoning_budget
        and entry.get("reasoning_budget_message", "") == request.reasoning_budget_message
        and entry.get("n_ubatch") == request.n_ubatch
        and entry.get("n_batch") == request.n_batch
        # MLX has no unlimited prompt cache: -1 loads with the default, as blank does.
        and entry.get("cache_ram") == (request.cache_ram if (request.cache_ram or 0) >= 0 else None)
        and all(
            normalize_mlx_offload(
                ((entry.get("mlx_offload") or {}).get(part) or {}).get("requested")
            )
            == normalize_mlx_offload(getattr(request, f"mlx_{knob}_offload", None))
            for part, knob in (("ple", "ple"), ("experts", "expert"))
        )
        and entry.get("speculative_type", "auto") == mlx_spec_mode(request.speculative_type)
        and entry.get("spec_draft_model") == (getattr(request, "spec_draft_model", None) or None)
        and entry.get("spec_draft_n_max") == _positive_int_or_none(request.spec_draft_n_max)
    )


def _inherit_resident_load_in_4bit(backend, request, model_identifier: str) -> None:
    """An omitted load_in_4bit keeps the resident precision, not the 4-bit default."""
    if "load_in_4bit" in (getattr(request, "model_fields_set", set()) or set()):
        return
    if not _same_loaded_identifier(backend.active_model_name, model_identifier):
        return
    entry = backend.models.get(backend.active_model_name, {}) or {}
    if entry.get("engine", "auto") != getattr(request, "engine", "auto"):
        return
    resident = entry.get("load_in_4bit_requested")
    if resident is not None:
        request.load_in_4bit = bool(resident)


# Managed-engine launch options a load records and a status echoes; the value is "not set".
_MANAGED_ENGINE_LAUNCH_DEFAULTS = {
    "engine_kv_cache_dtype": "auto",
    "engine_seed": None,
    "engine_gpu_memory_utilization": None,
}


def _managed_engine_launch_fields(model_info) -> dict:
    return {
        field: (model_info or {}).get(field, default)
        for field, default in _MANAGED_ENGINE_LAUNCH_DEFAULTS.items()
    }


def _non_gguf_runtime_settings_match(backend, request) -> bool:
    """Unrecorded resident value counts as a match (UI loads send these anyway); max_seq_length 0 reset is honoured on GGUF only, not here."""
    if getattr(request, "engine", "auto") != "auto" and (
        backend.models.get(backend.active_model_name) or {}
    ).get("engine_precision", "auto") != getattr(request, "engine_precision", "auto"):
        return False

    if getattr(request, "force_reload", False):
        return False
    fields_set = getattr(request, "model_fields_set", set()) or set()
    entry = backend.models.get(backend.active_model_name, {}) or {}
    if entry.get("engine") in ("vllm", "sglang"):
        if entry.get("engine_parallelism", "tensor") != getattr(
            request, "engine_parallelism", "tensor"
        ):
            return False
        for field, default in _MANAGED_ENGINE_LAUNCH_DEFAULTS.items():
            if entry.get(field, default) != getattr(request, field, default):
                return False
        if list(request.gpu_ids or [0]) != list(entry.get("gpu_ids_requested") or [0]):
            return False
    if "max_seq_length" in fields_set and int(request.max_seq_length or 0) > 0:
        resident = entry.get("max_seq_length_requested")
        if resident is not None and int(resident) != int(request.max_seq_length):
            return False
    if "load_in_4bit" in fields_set:
        # As REQUESTED, not resolved: memory_estimate._effective_load_in_4bit rewrites it (LoRA, latest tier), so comparing resolved values would never match.
        resident = entry.get("load_in_4bit_requested")
        if resident is not None and bool(resident) != bool(request.load_in_4bit):
            return False
    return True


class _ScopedLoadAttempt(NamedTuple):
    token: str
    request_id: Optional[str]
    model_path: str
    subject: str
    cancel_event: threading.Event
    cancel_complete: threading.Event
    # The model_path as the client sent it; a scoped cancel may name either spelling.
    submitted: str = ""


def _names_attempt(attempt: _ScopedLoadAttempt, model_path: str) -> bool:
    wanted = model_path.strip().casefold()
    return wanted in {p.strip().casefold() for p in (attempt.model_path, attempt.submitted) if p}


_scoped_load_attempts_lock = threading.Lock()
_scoped_load_attempts: dict[tuple[str, str], _ScopedLoadAttempt] = {}
_scoped_load_cancel_tombstones: dict[tuple[str, str], tuple[str, float]] = {}
_running_load_attempt: Optional[_ScopedLoadAttempt] = None
_pending_load_attempts: dict[str, _ScopedLoadAttempt] = {}
# Latched by cancel_pending_loads, cleared by begin_load_lifecycle; catches admitted-but-unscheduled
# requests during shutdown. Lifecycle-scoped so an embedded host can run_server again.
_loads_shutting_down = False
_SCOPED_LOAD_CANCEL_TOMBSTONE_TTL_S = 60.0
# Bound: nobody may set cancel_complete after a disconnect; an unbounded wait blocks exit.
_SCOPED_LOAD_CANCEL_HANDSHAKE_TIMEOUT_S = 15.0
_SCOPED_LOAD_CANCEL_TOMBSTONE_LIMIT_PER_SUBJECT = 256


def cancel_pending_loads() -> int:
    """Cancels in-flight /load attempts through their own events at shutdown, since the backend flag only guards its own spawn; never blocks on teardown."""
    global _loads_shutting_down
    with _scoped_load_attempts_lock:
        _loads_shutting_down = True
        attempts = list(_pending_load_attempts.values())
        running = _running_load_attempt
    if running is not None and all(a.token != running.token for a in attempts):
        attempts.append(running)
    for attempt in attempts:
        _cancel_for_shutdown(attempt)
    return len(attempts)


def _cancel_for_shutdown(attempt: _ScopedLoadAttempt) -> None:
    """Sets cancel_complete too: at shutdown no /unload will, so the handshake wait would block exit."""
    attempt.cancel_event.set()
    attempt.cancel_complete.set()


def retire_account_loads(account_id: str) -> int:
    """Cancel every /load the account owns. Runs after its tombstone, which refuses later ones."""
    with _scoped_load_attempts_lock:
        attempts = {
            attempt.token: attempt
            for attempt in (*_pending_load_attempts.values(), *_scoped_load_attempts.values())
            if attempt.subject == account_id
        }
        running = _running_load_attempt
        if running is not None and running.subject == account_id:
            attempts[running.token] = running
    for attempt in attempts.values():
        _cancel_for_shutdown(attempt)
    return len(attempts)


def begin_load_lifecycle() -> None:
    """Clear the shutdown latch so a restarted server accepts loads again."""
    global _loads_shutting_down
    with _scoped_load_attempts_lock:
        _loads_shutting_down = False


def _prune_scoped_load_cancel_tombstones(now: float) -> None:
    expired = [
        key for key, (_, expires_at) in _scoped_load_cancel_tombstones.items() if expires_at <= now
    ]
    for key in expired:
        _scoped_load_cancel_tombstones.pop(key, None)


def _begin_load_attempt(request: LoadRequest, current_subject: str) -> _ScopedLoadAttempt:
    if account_access.account_scope() is not None:
        current_subject = current_account_id()
    attempt = _ScopedLoadAttempt(
        token = uuid.uuid4().hex,
        request_id = request.load_request_id,
        model_path = request.model_path,
        subject = current_subject,
        cancel_event = threading.Event(),
        cancel_complete = threading.Event(),
        submitted = getattr(request, "_submitted_model_path", None) or request.model_path,
    )
    if attempt.request_id is None:
        return attempt
    key = (current_subject, attempt.request_id)
    with _scoped_load_attempts_lock:
        now = time.monotonic()
        _prune_scoped_load_cancel_tombstones(now)
        if key in _scoped_load_attempts:
            raise HTTPException(
                status_code = 409,
                detail = "A load with this request ID is already in progress",
            )
        tombstone = _scoped_load_cancel_tombstones.pop(key, None)
        if tombstone is not None and _names_attempt(attempt, tombstone[0]):
            attempt.cancel_event.set()
            attempt.cancel_complete.set()
        _scoped_load_attempts[key] = attempt
    return attempt


def _finish_load_attempt(attempt: _ScopedLoadAttempt) -> None:
    if attempt.request_id is None:
        return
    key = (attempt.subject, attempt.request_id)
    with _scoped_load_attempts_lock:
        if _scoped_load_attempts.get(key) is attempt:
            _scoped_load_attempts.pop(key, None)


def _cancel_scoped_load_attempt(
    request: UnloadRequest, current_subject: str
) -> tuple[Optional[_ScopedLoadAttempt], bool]:
    if account_access.account_scope() is not None:
        current_subject = current_account_id()
    request_id = request.cancel_load_request_id
    if request_id is None:
        return None, False
    key = (current_subject, request_id)
    with _scoped_load_attempts_lock:
        now = time.monotonic()
        _prune_scoped_load_cancel_tombstones(now)
        attempt = _scoped_load_attempts.get(key)
        if attempt is None:
            subject_tombstones = [
                tombstone_key
                for tombstone_key in _scoped_load_cancel_tombstones
                if tombstone_key[0] == current_subject
            ]
            if len(subject_tombstones) >= _SCOPED_LOAD_CANCEL_TOMBSTONE_LIMIT_PER_SUBJECT:
                oldest = min(
                    subject_tombstones,
                    key = lambda item: _scoped_load_cancel_tombstones[item][1],
                )
                _scoped_load_cancel_tombstones.pop(oldest, None)
            _scoped_load_cancel_tombstones[key] = (
                request.model_path,
                now + _SCOPED_LOAD_CANCEL_TOMBSTONE_TTL_S,
            )
            return None, False
        if not _names_attempt(attempt, request.model_path):
            return None, False
        attempt.cancel_event.set()
        is_running = _running_load_attempt is attempt
        if not is_running:
            # No backend teardown will signal a queued/completed attempt, so complete it here.
            attempt.cancel_complete.set()
        return attempt, is_running


def _hub_access_warnings(token_rejections) -> list[str]:
    """What this request's Hub reads tell the user: a refused token, a refused repo's copy."""
    warnings = [HUB_TOKEN_REJECTED_WARNING] if token_rejections.recovered else []
    warnings += [
        hub_refused_cached_copy_warning(repo)
        for repo in dict.fromkeys(token_rejections.served_from_cache)
    ]
    return warnings


def _with_token_rejected_warning(response, token_rejections):
    """Tell the user the model loaded without their token, or from a copy the Hub now refuses."""
    warnings = _hub_access_warnings(token_rejections)
    if not warnings or not isinstance(response, LoadResponse):
        return response
    existing = response.memory_warning
    warning = " ".join(([existing] if existing else []) + warnings)
    return response.model_copy(update = {"memory_warning": warning})


def _remember_hub_access_warning(response, token_rejections) -> None:
    """Keep a GGUF load's Hub notice for /status, whose warning the client re-shows after a load."""
    if isinstance(response, LoadResponse) and response.is_gguf:
        warnings = _hub_access_warnings(token_rejections)
        get_llama_cpp_backend().hub_access_warning = " ".join(warnings) or None


def _status_load_warning(llama_backend) -> Optional[str]:
    """The running GGUF's load warning as its load response carried it."""
    notices = (llama_backend.last_load_warning, getattr(llama_backend, "hub_access_warning", None))
    return " ".join(notice for notice in notices if notice) or None


# True only in the user's /load, the one that shows the warning; background loads stay refused.
_load_warnings_reach_user: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "load_warnings_reach_user", default = False
)


def _owner_session(fastapi_request) -> bool:
    """Owner UI session: no managed account and no API key of any kind, internal workflow keys included."""
    if fastapi_request is None or account_access.managed_account():
        return False
    return not _request_has_api_key(fastapi_request)


def _raise_if_load_cancelled(attempt: _ScopedLoadAttempt, impl_kwargs: Optional[dict]) -> None:
    request_cancel = (impl_kwargs or {}).get("load_cancel_event")
    if attempt.cancel_event.is_set() or (request_cancel is not None and request_cancel.is_set()):
        raise HTTPException(status_code = 409, detail = "Model load cancelled")


async def _run_tracked_load_model_impl(
    request: LoadRequest,
    fastapi_request: Request,
    current_subject: str,
    *,
    attempt: Optional[_ScopedLoadAttempt] = None,
    current_request_counted: bool = False,
    on_reload_confirmed = None,
    impl_kwargs: Optional[dict] = None,
    background: bool = False,
):
    global _running_load_attempt

    owned_attempt = attempt is None
    attempt = attempt or _begin_load_attempt(request, current_subject)
    impl_kwargs = dict(impl_kwargs or {})
    request_cancel = impl_kwargs.pop("load_cancel_event", None)
    follow = None
    with _scoped_load_attempts_lock:
        _running_load_attempt = attempt
    try:
        if request_cancel is not None:
            # /unload, shutdown and account retirement cancel through the attempt's event.
            async def _follow_request_cancel():
                while not attempt.cancel_event.is_set():
                    if request_cancel.is_set():
                        _cancel_for_shutdown(attempt)
                        return
                    await asyncio.sleep(0.1)

            if request_cancel.is_set():
                _cancel_for_shutdown(attempt)
            follow = asyncio.create_task(_follow_request_cancel())
        if attempt.cancel_event.is_set():
            raise HTTPException(status_code = 409, detail = "Model load cancelled")
        warnings_token = _load_warnings_reach_user.set(not background)
        try:
            with collecting_hub_token_rejections() as token_rejections:
                response = await _load_model_impl(
                    request,
                    fastapi_request,
                    current_subject,
                    current_request_counted = current_request_counted,
                    on_reload_confirmed = on_reload_confirmed,
                    load_cancel_event = attempt.cancel_event,
                    **impl_kwargs,
                )
        finally:
            _load_warnings_reach_user.reset(warnings_token)
        response = _with_token_rejected_warning(response, token_rejections)
        _remember_hub_access_warning(response, token_rejections)
        return response
    finally:
        if follow is not None:
            follow.cancel()
        if attempt.cancel_event.is_set() and not attempt.cancel_complete.is_set():
            if not await asyncio.to_thread(
                attempt.cancel_complete.wait, _SCOPED_LOAD_CANCEL_HANDSHAKE_TIMEOUT_S
            ):
                logger.warning(
                    "Scoped load cancel did not report back in %.0fs; releasing the load: %s",
                    _SCOPED_LOAD_CANCEL_HANDSHAKE_TIMEOUT_S,
                    request.model_path,
                )
        with _scoped_load_attempts_lock:
            if _running_load_attempt is attempt:
                _running_load_attempt = None
        if owned_attempt:
            _finish_load_attempt(attempt)


@router.post("/load", response_model = LoadResponse)
@account_access.gpu_busy_route
async def load_model(
    request: LoadRequest,
    fastapi_request: Request,
    current_subject: str = Depends(get_current_subject),
):
    """
    Load a model for inference.

    model_path is a clean identifier from GET /models/list. Returns inference
    config (temperature, top_p, top_k, min_p) from the model's YAML, falling
    back to default.yaml for missing values.

    GGUF models load via llama-server (llama.cpp) instead of Unsloth.
    """
    # Ganjalf: a load replaces the model a foreground plan may be running on; its cancel is a switch,
    # not the user stopping the plan.
    from core.inference import unload_intent

    unload_intent.mark()
    named = request.model_path
    if _resolve_trained_run_request(request):
        # keeps the job's name as the served id, so chat and /v1/models answer to it
        request._advertised_id = request._advertised_id or named

    async def _load(request):
        # Inside the padded call: a cold index makes the saved-settings lookup scan every model folder.
        if request.use_saved_settings:
            request = await _with_saved_settings(request)
        return await load_model_gated(
            request, fastapi_request, current_subject, user_initiated = True
        )

    return await _tunnel_safe_json(_load(request), label = "Model load")


def _repo_is_in_the_hub_cache(model_ref) -> Optional[bool]:
    """``None`` when the question does not arise or cannot be answered."""
    try:
        from hub.utils import hf_tokens as _hf_tokens

        repo = (model_ref or "").strip()
        if not repo or "/" not in repo or repo.startswith((".", "/", "~")) or ":" in repo[:3]:
            return None
        return bool(_hf_tokens._repo_present_on_disk(repo, "model"))
    except Exception:  # noqa: BLE001 -- a load never fails on its own bookkeeping
        return None


def _hub_cache_footprint(model_ref) -> Optional[tuple]:
    """Only ``blobs/`` counts: ``refs/`` and ``.no_exist`` are written by a cache HIT too."""
    try:
        from hub.utils.hf_cache_state import iter_repo_cache_dirs

        repo = (model_ref or "").strip()
        if not repo or "/" not in repo or repo.startswith((".", "/", "~")) or ":" in repo[:3]:
            return None
        count = total = 0
        errors: list = []
        for repo_dir in iter_repo_cache_dirs("model", repo, scan_errors = errors):
            for blob in (repo_dir / "blobs").iterdir():
                if blob.is_symlink() or not blob.is_file():
                    continue
                count += 1
                total += blob.stat().st_size
        # A root that could not be listed makes the comparison meaningless rather than equal.
        return None if errors else (count, total)
    except FileNotFoundError:
        return (0, 0)
    except Exception:  # noqa: BLE001 -- a load never fails on its own bookkeeping
        return None


def _load_fetched_bytes(model_ref, cached_before, footprint_before) -> bool:
    """Only usable where the caller AWAITED the fetch; the media loads decide at entry instead.
    A wrong record withholds a public cached copy permanently, so a reading that could not be
    taken is not evidence, and GROWTH is the test, not difference (a SHRUNK cache was pruned)."""
    if cached_before is False and _repo_is_in_the_hub_cache(model_ref):
        return True
    if cached_before is not True or footprint_before is None:
        return False
    footprint_after = _hub_cache_footprint(model_ref)
    if footprint_after is None:
        return False
    # Per component, so a prune racing an arrival still reads as a fetch.
    return any(after > before for after, before in zip(footprint_after, footprint_before))


def _lora_base_already_in_the_hub_cache(model_ref) -> Optional[str]:
    """Resolvable only once the adapter itself is cached; otherwise this load brings both in."""
    try:
        from utils.transformers_version import _adapter_base_from_hf_cache
        base = _adapter_base_from_hf_cache(model_ref) if model_ref else None
    except Exception:  # noqa: BLE001 -- a load never fails on its own bookkeeping
        return None
    return base if base and _repo_is_in_the_hub_cache(base) else None


def _note_lora_base_fetched_with_a_request_token(
    model_ref,
    hf_token,
    already_cached = None,
) -> None:
    """Read from the hub cache, not the network: an unresolvable base has no record, so REFUSES."""
    try:
        from utils.transformers_version import _adapter_base_from_hf_cache
        base = _adapter_base_from_hf_cache(model_ref) if model_ref else None
    except Exception:  # noqa: BLE001 -- a load never fails on its own bookkeeping
        return
    # A base ALREADY here was not fetched by this load; recording it withholds a public model.
    if base and base != model_ref and base != already_cached and _repo_is_in_the_hub_cache(base):
        _note_load_fetched_with_a_request_token(base, hf_token)


def _note_load_fetched_with_a_request_token(model_ref, hf_token) -> None:
    """A load auto-downloads through its own loader, not the download lifecycle. Never local."""
    try:
        from hub.utils import hf_tokens as _hf_tokens

        repo = (model_ref or "").strip()
        if not repo or "/" not in repo or repo.startswith((".", "/", "~")) or ":" in repo[:3]:
            return
        _hf_tokens.note_repo_fetched_with_a_request_token(hf_token, repo, "model")
    except Exception:  # noqa: BLE001 -- a load never fails on its own bookkeeping
        pass


async def load_model_gated(
    request: LoadRequest,
    fastapi_request: Request,
    current_subject: str,
    *,
    user_initiated: bool = False,
    current_request_counted: bool = False,
    impl_kwargs: Optional[dict] = None,
    background: bool = False,
):
    """Everything ``POST /load`` does except the tunnel-safe padding.

    In-process callers (preview) must await THIS, not the route: the route's slow
    path returns a StreamingResponse nobody in-process drains, so awaiting it would
    return mid-load and hide a late failure in an unread body. This blocks until the
    model is resident and raises the real exception.
    """
    if is_decision_api_model(request.model_path):
        raise HTTPException(
            status_code = 400,
            detail = (
                "This is a Decision API model, not a chat model. "
                "Use it from Settings > API > Decision API (POST /v1/systemone)."
            ),
        )
    # A sidecar install that has reserved the swap must not lose to a load that
    # then gets unloaded by the pre-swap teardown. Rechecked under the gate: an
    # install can reserve while this request queues on the gate, so the pre-gate
    # check alone is only a fast path.
    from core.inference.gpu_arbiter import (
        MultiModelAlwaysRefusal,
        eviction_sink,
        note_evictions,
        refusal_for,
    )
    from core.inference.llama_cpp import GpuMemoryShortError
    from core.inference.llama_keepwarm import inference_lifecycle_gate, model_load_gate

    extra = None
    evicted: list[str] = []
    # Every model this load unloads, as {kind, model}: kept slots dropped here and anything the arbiter evicts.
    evicted_slots: list[dict] = []
    replaced_slots: list[dict] = []
    replaced_token = None
    # Indices of evicted_slots that already have a legacy ``_model_key`` entry in ``evicted``.
    keyed: set[int] = set()

    def note_keyed(reports) -> None:
        start = len(evicted_slots)
        note_evictions(reports)
        keyed.update(range(start, len(evicted_slots)))

    sink_token = None
    attempt = _begin_load_attempt(request, current_subject)
    with _scoped_load_attempts_lock:
        _pending_load_attempts[attempt.token] = attempt
        # Under the latch lock; a load registered after the shutdown sweep snapshot is never cancelled by it, so check the latch here too.
        _shutting_down_now = _loads_shutting_down
    if _shutting_down_now:
        _cancel_for_shutdown(attempt)
    try:
        _raise_if_sidecar_swap_in_progress()
        # Hold the gate so idle auto-unload can't unload mid-load; auto-switch already holds it.
        async with model_load_gate():
            sink_token = eviction_sink.set(evicted_slots)
            replaced_token = _replaced_primary_sink.set(replaced_slots)
            # Chosen under the gate, so two loads cannot both claim an empty primary.
            extra = await _select_load_slot(request)
            model_slots.mark_used(extra)
            new_slot = extra is not None and extra not in model_slots.slots
            if new_slot:
                model_slots.slots.append(extra)
            if extra is not None:
                model_slots.loading = (extra, request.model_path)
                extra.llama._llama_update_in_progress = getattr(
                    _llama_cpp_backend, "_llama_update_in_progress", False
                )
            async with nullcontext() if new_slot else inference_lifecycle_gate():
                _raise_if_sidecar_swap_in_progress()
                if not new_slot:
                    # An auto-switch beside checked before this gate: this load replaces a loaded model.
                    _check_switch_precondition(fastapi_request)
                    # Reloading a kept slot, or replacing a loaded primary.
                    if not _loads_anything() and (
                        extra is not None
                        or await asyncio.to_thread(
                            functools.partial(_chat_model_resident, kept = False)
                        )
                    ):
                        _require_load_keeps_chat(fastapi_request, request)
                # The 409 gate runs inside _load_model_impl, under the lifecycle gate, atomic with teardown.
                if new_slot:
                    reload_gate = None
                elif extra is not None:
                    reload_gate = functools.partial(
                        _raise_or_cancel_slot_generations,
                        extra,
                        force = request.force_cancel_active,
                        action = "Reloading this model",
                    )
                elif background:
                    # Under the lifecycle gate the load waits for running chats instead.
                    reload_gate = None
                else:
                    reload_gate = functools.partial(
                        _raise_or_cancel_active_generations,
                        force = request.force_cancel_active,
                        action = "Loading a model",
                    )

                _primary_can_retry_fit.set(True)
                while True:
                    try:
                        response = await _run_tracked_load_model_impl(
                            request,
                            fastapi_request,
                            current_subject,
                            attempt = attempt,
                            current_request_counted = current_request_counted,
                            on_reload_confirmed = reload_gate,
                            impl_kwargs = impl_kwargs,
                            background = background,
                        )
                        break
                    except (GpuMemoryShortError, HTTPException) as exc:
                        # Before any eviction below: a cancelled load unloads nothing to make room.
                        _raise_if_load_cancelled(attempt, impl_kwargs)
                        measured = isinstance(exc, GpuMemoryShortError)
                        if not measured:
                            if extra is None and _ran_out_of_memory(exc):
                                await asyncio.to_thread(_refuse_oom_beside_media_under_always)
                            # A non-GGUF load reports no fit up front: its out-of-memory failure
                            # makes room the same way, one idle kept model at a time.
                            if extra is None or not _ran_out_of_memory(exc):
                                raise
                            detail = exc.detail
                            exc = GpuMemoryShortError(
                                str(detail.get("message") or detail)
                                if isinstance(detail, dict)
                                else str(detail)
                            )
                        if extra is None:
                            # Only a primary beside an image or video model refuses a partial fit.
                            request = await _make_room_for_primary(request, exc, evicted)
                            continue
                        if (
                            new_slot
                            and request.gguf_variant
                            and await asyncio.to_thread(
                                _repo_loaded_beside, request.model_path, extra
                            )
                        ):
                            if exc.capped and not request.force_alongside:
                                request = request.model_copy(update = {"force_alongside": True})
                                continue
                            raise _QuantShortBesideItsRepo() from exc
                        from utils.multi_model_settings import get_multi_model_mode

                        if await asyncio.to_thread(get_multi_model_mode) == "always":
                            # Always unloads nothing: try once more beside the others, else refuse.
                            if (
                                exc.capped or getattr(exc, "host", False)
                            ) and not request.force_alongside:
                                request = request.model_copy(update = {"force_alongside": True})
                                continue
                            if measured and not account_access.managed_account():
                                # Its Always copy already says nothing is unloaded to make room.
                                # No kind: it names the model to unload, and this message names none.
                                raise MultiModelAlwaysRefusal(str(exc)) from exc
                            raise refusal_for(
                                await asyncio.to_thread(chat_eviction_reports)
                            ) from exc
                        # The new slot loads with no gate against chats: recheck before anything is unloaded.
                        _check_switch_precondition(fastapi_request)
                        # An idle image or video model goes before any chat model, as gpu_residency orders it.
                        if await _free_for_chat(exc, evicted, media_only = True):
                            continue
                        # No chat may start on a victim between its pick and teardown.
                        async with inference_lifecycle_gate() if new_slot else nullcontext():
                            _check_switch_precondition(fastapi_request)
                            _require_load_keeps_chat(fastapi_request, request)
                            victims = await asyncio.to_thread(
                                model_slots.eviction_victims,
                                extra,
                                exc.short_mib,
                                exc.gpu_indices,
                                exc.discrete,
                            )
                            # Named before the drop, while their public ids are still live.
                            reports = await asyncio.to_thread(
                                lambda: {slot: _kept_slot_reports(slot) for slot in victims}
                            )
                            dropped = await asyncio.to_thread(model_slots.evict_these, victims)
                        note_keyed([r for slot in dropped for r in reports.get(slot, ())])
                        if not dropped:
                            # An active model off the short GPUs frees nothing there: load beside it.
                            if exc.capped or (
                                not request.force_alongside
                                and await asyncio.to_thread(
                                    model_slots.in_slot,
                                    None,
                                    lambda: _active_model_holds_none_of(exc),  # noqa: F821 (runs in the except arm)
                                )
                            ):
                                request = request.model_copy(update = {"force_alongside": True})
                                continue
                            # Fits nowhere: replace the active model; its chats refuse first.
                            _require_load_keeps_chat(fastapi_request, request)
                            routed_slot.set(None)
                            if not background:
                                _raise_or_cancel_active_generations(
                                    force = request.force_cancel_active,
                                    action = "Loading a model",
                                    cancel = False,
                                )
                            await asyncio.to_thread(model_slots.drop, extra)
                            model_slots.loading, extra = None, None
                            replaced = _primary_model_label()
                            replaced_reports = await asyncio.to_thread(
                                model_slots.in_slot, None, _primary_chat_reports
                            )
                            request = request.model_copy(
                                update = {"alongside": False, "force_alongside": False}
                            )
                            async with inference_lifecycle_gate() if new_slot else nullcontext():
                                if background:
                                    await _wait_for_model_switch_idle(
                                        current_request_counted = current_request_counted
                                    )
                                    # The drain can outlast a sidecar install or a cancel: never unload for nothing.
                                    _raise_if_sidecar_swap_in_progress()
                                    _raise_if_load_cancelled(attempt, impl_kwargs)
                                    # A user back during the drain keeps their model.
                                    _check_switch_precondition(fastapi_request)
                                else:
                                    _raise_or_cancel_active_generations(
                                        force = request.force_cancel_active,
                                        action = "Loading a model",
                                    )
                                victims = await asyncio.to_thread(
                                    model_slots.in_slot,
                                    None,
                                    lambda: _kept_victims_beside_primary(exc),  # noqa: F821 (runs in the except arm)
                                )
                                reports = await asyncio.to_thread(
                                    lambda: {slot: _kept_slot_reports(slot) for slot in victims}
                                )
                                dropped = await asyncio.to_thread(model_slots.evict_these, victims)
                                note_keyed([r for slot in dropped for r in reports.get(slot, ())])
                                evicted += [
                                    _model_key(s.request) for s in dropped if s.request is not None
                                ]
                                # As a pick does before a switch: the active model goes first, so
                                # the new one is placed on a GPU it no longer shares.
                                await asyncio.to_thread(_unload_primary)
                                note_keyed(replaced_reports)
                                # No retry follows this load, so it must not refuse a partial fit beside media.
                                _primary_can_retry_fit.set(False)
                                response = await _run_tracked_load_model_impl(
                                    request,
                                    fastapi_request,
                                    current_subject,
                                    attempt = attempt,
                                    current_request_counted = current_request_counted,
                                    on_reload_confirmed = None,
                                    impl_kwargs = impl_kwargs,
                                    background = background,
                                )
                            evicted += [replaced] if replaced else []
                            break
                        evicted += [_model_key(s.request) for s in dropped if s.request is not None]
                        logger.info(
                            "Unloaded %d model(s) loaded alongside to fit %s",
                            len(dropped),
                            request.model_path,
                        )
                        extra.llama._last_kill_monotonic = time.monotonic()
            twin, survivor = (
                await asyncio.to_thread(_served_twice, extra)
                if new_slot and extra is not None
                else (False, None)
            )
            from core.inference.llama_keepwarm import _note_activity

            # A request that already reached the new copy keeps it.
            if twin and model_slots.claim_victim(extra):
                # A low-disk fallback can land on a quant already served beside it: keep that one.
                model_slots.loading = None
                await asyncio.to_thread(model_slots.drop, extra)
                await asyncio.to_thread(release_chat_gpu_claim)
                routed_slot.set(survivor)
                model_slots.mark_used(survivor)
                _note_activity()
                extra = None
            if extra is not None:
                extra.request = request
                extra.last_used = time.monotonic()
                # A fresh load is use: without it the idle loop drops the slot on its next tick.
                _note_activity()
        # Record provenance once resident, here so the fast paths are covered; outside the gate. Preview keeps False: only an explicit UI load pins.
        get_llama_cpp_backend()._loaded_by_user_action = user_initiated
        standard = _peek_inference_backend()
        if getattr(standard, "active_model_name", None):
            standard._loaded_by_user_action = user_initiated
        # Every other model this load unloaded is listed too, under its model id: idle kept models,
        # kept models a vLLM/SGLang load retired and media a chat load freed.
        evicted += [
            slot["model"]
            for index, slot in enumerate(evicted_slots)
            if slot.get("model") and index not in keyed
        ]
        if isinstance(response, LoadResponse):
            if evicted:
                response.evicted = evicted
            # A retried attempt can name the same model twice.
            response.evicted_slots = [
                dict(pair)
                for pair in dict.fromkeys(
                    tuple(slot.items()) for slot in [*evicted_slots, *replaced_slots]
                )
            ]
        return response
    except MultiModelAlwaysRefusal as exc:
        path = getattr(getattr(fastapi_request, "url", None), "path", None)
        raise exc.as_http_exception(path) from exc
    except _QuantShortBesideItsRepo:
        pass
    finally:
        if sink_token is not None:
            eviction_sink.reset(sink_token)
        if replaced_token is not None:
            _replaced_primary_sink.reset(replaced_token)
        try:
            if extra is not None:
                model_slots.loading = None
                if extra not in model_slots.slots or not model_slots.in_use(extra):
                    await asyncio.to_thread(model_slots.drop, extra)
                    await asyncio.to_thread(release_chat_gpu_claim)
        finally:
            _primary_can_retry_fit.set(False)
            # A slot that would not stop stays stuck, but this attempt is over either way.
            with _scoped_load_attempts_lock:
                _pending_load_attempts.pop(attempt.token, None)
            _finish_load_attempt(attempt)
    token = _replaces_its_repo.set(True)
    try:
        return await load_model_gated(
            request.model_copy(update = {"force_alongside": False}),
            fastapi_request,
            current_subject,
            user_initiated = user_initiated,
            current_request_counted = current_request_counted,
            impl_kwargs = impl_kwargs,
            background = background,
        )
    finally:
        _replaces_its_repo.reset(token)


class _QuantShortBesideItsRepo(Exception):
    pass


_TWIN_SETTINGS = (
    "n_ctx",
    "chat_template_override",
    "cache_type_kv",
    "disable_vision",
    "speculative_type",
    "spec_draft_n_max",
    "n_parallel",
    "reasoning_budget",
    "reasoning_budget_message",
    "engram_precision",
    "extra_args",
)


def _served_twice(slot) -> tuple[bool, Optional[_ExtraSlot]]:
    """Whether another slot serves this one's exact checkpoint and quant, and which."""

    def identity(llama):
        if not getattr(llama, "is_loaded", False) or not getattr(llama, "hf_variant", None):
            return None
        # Request-visible settings only, not placement or admission flags.
        intent = getattr(llama, "last_load_intent", None)
        served = tuple(getattr(intent, name, None) for name in _TWIN_SETTINGS)
        # The resolved files too: an updated cache entry is other weights under the same quant.
        files = getattr(llama, "_gguf_load_identity", None)
        # Case kept: two local paths differing only in case are two files on most filesystems.
        return (str(llama.model_identifier), llama.hf_variant.casefold(), served, files)

    own = identity(slot.llama)
    for other in (None, *model_slots.visible()):
        if other is not slot and own is not None:
            if identity(model_slots.in_slot(other, get_llama_cpp_backend)) == own:
                return True, other
    return False, None


def _repo_loaded_beside(repo: str, exclude) -> bool:
    return any(
        model_slots.in_slot(slot, lambda: _loaded_satisfies(repo))
        for slot in (None, *model_slots.visible())
        if slot is not exclude
    )


def _refuse_oom_beside_media_under_always() -> None:
    """Under Always a chat load that ran out of memory beside an image or video model is refused, not retried."""
    from core.inference import gpu_arbiter, gpu_residency

    held = gpu_arbiter.residents()
    chat_gpus = held.get(gpu_arbiter.CHAT)
    # Only a model sharing a GPU with chat could have caused it; None (unknown) shares every GPU.
    slots = [
        s
        for o in gpu_residency.MEDIA_OWNERS
        if o in held and (chat_gpus is None or held[o] is None or held[o] & chat_gpus)
        for s in gpu_arbiter.resident_slots(o)
    ]
    if slots and gpu_residency.current_policy() == "always":
        raise gpu_arbiter.refusal_for(slots)


_MANAGED_ENGINE_LOAD_FAILURE = "managed_engine_load_failed"


def _ran_out_of_memory(exc: HTTPException) -> bool:
    detail = exc.detail
    if isinstance(detail, dict):
        if detail.get("code") != _MANAGED_ENGINE_LOAD_FAILURE:
            # Classified audio.cpp failure. Evicting GPU models frees no CPU RAM.
            return detail.get("code") == "out_of_memory" and detail.get("device") != "cpu"
        detail = detail.get("message", "")
    return exc.status_code == 500 and "out of memory" in str(detail).lower()


def _gate_kept_models(request: LoadRequest, cancel: bool = True) -> None:
    for slot in list(model_slots.slots):
        _raise_or_cancel_slot_generations(
            slot, force = request.force_cancel_active, cancel = cancel, action = "Loading a model"
        )


async def _retire_kept_models(request: LoadRequest) -> None:
    """vLLM and SGLang reserve the GPU, so a load of either takes the kept models down too: gated
    before any chat is cancelled, torn down once nothing can still reject the load."""
    from core.inference.gpu_arbiter import note_evictions

    _gate_kept_models(request)
    # Named before the teardown, while their public ids are still live.
    kept = await asyncio.to_thread(
        lambda: {slot: _kept_slot_reports(slot) for slot in list(model_slots.slots)}
    )
    await asyncio.to_thread(model_slots.unload_extra_models, strict = True)
    note_evictions(
        [r for slot, found in kept.items() if slot not in model_slots.slots for r in found]
    )


def _unload_primary() -> None:
    llama = get_llama_cpp_backend()
    if llama.is_active:
        llama.unload_model()
    backend = _peek_inference_backend()
    name = getattr(backend, "active_model_name", None)
    if name:
        backend.unload_model(name)


def _active_model_holds_none_of(exc) -> bool:
    """The active llama-server holds nothing on the discrete GPUs ``exc`` was short on; call via
    ``in_slot(None, ...)``. Only a placement the child cannot leave counts: an explicit pin (its
    device mask, widened for companion devices) or no GPU at all. Anything else answers False."""
    llama = get_llama_cpp_backend()
    if not (exc.discrete and exc.gpu_indices and llama.is_active):
        return False
    if getattr(_peek_inference_backend(), "active_model_name", None):
        return False
    if not getattr(llama, "_planned_vram_mib", None) and model_slots.cpu_only(llama):
        return True
    pin = getattr(llama, "_gpu_ids", None)
    return bool(getattr(llama, "_requested_gpu_ids", None) and pin) and not set(pin) & set(
        exc.gpu_indices
    )


def _kept_victims_beside_primary(exc) -> list:
    """Idle kept slots that cover ``exc``'s shortfall together with the active server; call via ``in_slot(None, ...)``."""
    if getattr(exc, "host", False) or not exc.short_mib:
        return []
    gpus = exc.gpu_indices or None
    held = sum(
        mib
        for idx, mib in (getattr(get_llama_cpp_backend(), "_planned_vram_mib", None) or {}).items()
        if not gpus or idx in gpus
    )
    if not held or held >= exc.short_mib:
        return []
    return model_slots.eviction_victims(None, exc.short_mib - held, gpus, exc.discrete)


def _primary_model_label() -> Optional[str]:
    llama = get_llama_cpp_backend()
    if getattr(llama, "is_loaded", False):
        return _llama_public_model_id(llama)
    return getattr(_peek_inference_backend(), "active_model_name", None)


def _orchestrator_chat_report(backend, account) -> Optional[dict]:
    from core.inference.native_audio import NATIVE_AUDIO_TYPES

    name = getattr(backend, "active_model_name", None)
    if not name:
        return None
    entry = (getattr(backend, "models", None) or {}).get(name) or {}
    kind = "audio" if entry.get("audio_type") in NATIVE_AUDIO_TYPES else "chat"
    return {"kind": kind, "model": _orchestrator_public_model_id(backend) or "", "account": account}


def _primary_chat_reports() -> list[dict]:
    """Reports for the loaded primary chat model; call through ``model_slots.in_slot(None, ...)``."""
    from core.inference.npu_backend import peek_npu_backend
    from hub.services.models.account_access import _resident_loader

    account = _resident_loader("chat")
    found = []
    llama = get_llama_cpp_backend()
    if getattr(llama, "is_loaded", False):
        found.append(
            {"kind": "chat", "model": _llama_status_model_ids(llama)[0] or "", "account": account}
        )
    report = _orchestrator_chat_report(_peek_inference_backend(), account)
    if report is not None:
        found.append(report)
    npu = peek_npu_backend()
    npu_model = npu.loaded_model if npu is not None else None
    if npu_model is not None:
        found.append({"kind": "chat", "model": npu_model.id or "", "account": account})
    return found


def _kept_slot_reports(slot) -> list[dict]:
    """Reports for one kept slot, evaluated in the slot as the status code does."""

    def collect() -> list[dict]:
        found = []
        if getattr(slot.llama, "is_loaded", False):
            model = _llama_public_model_id(slot.llama) or ""
            found.append({"kind": "chat", "model": model, "account": slot.account})
        report = _orchestrator_chat_report(slot.orchestrator, slot.account)
        if report is not None:
            found.append(report)
        return found

    try:
        return model_slots.in_slot(slot, collect)
    except Exception as exc:  # noqa: BLE001 - a report never blocks an eviction
        logger.warning("Could not list a model kept alongside: %s", exc)
        return []


def chat_eviction_reports() -> list[dict]:
    """``{kind, model, account}`` for every loaded chat model, read before an eviction tears it down.

    The GPU arbiter calls this under its lock, so it never calls back into the arbiter, never
    takes ``model_slots.lock`` and never raises. Models still loading and stuck slots are skipped.
    """
    reports: list[dict] = []
    try:
        reports += model_slots.in_slot(None, _primary_chat_reports)
    except Exception as exc:  # noqa: BLE001 - a report never blocks an eviction
        logger.warning("Could not list the active chat model: %s", exc)
    try:
        filling = model_slots.loading[0] if model_slots.loading else None
        for slot in list(model_slots.slots):
            if slot is not filling:
                reports += _kept_slot_reports(slot)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not list the models kept alongside: %s", exc)
    return reports


# The serving primary an ordinary load replaces, reported in ``evicted_slots`` only: the legacy
# ``evicted`` list drives the "to make room" toast, which an ordinary switch must not show.
# Set for the retry of a quant that did not fit beside its repo's loaded quant: it replaces that one.
_replaces_its_repo: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_replaces_its_repo", default = False
)
_replaced_primary_sink: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar(
    "replaced_primary_sink", default = None
)


async def _guard_primary_replacement(request: LoadRequest, names) -> None:
    """Before any teardown: under Always, refuse a load that would replace the serving primary with
    another repo, or whose vLLM/SGLang engine would retire a kept model. Otherwise report the
    primary such a load replaces."""
    from core.inference.gpu_arbiter import public_slots, refusal_for
    from core.inference.openai_auto_download import split_model_ref
    from utils.multi_model_settings import get_multi_model_mode

    always = await asyncio.to_thread(get_multi_model_mode) == "always"
    sink = _replaced_primary_sink.get()
    if not always and sink is None:
        return
    if always and request.engine != "auto":
        for slot in list(model_slots.slots):
            if model_slots.in_use(slot):
                raise refusal_for(await asyncio.to_thread(_kept_slot_reports, slot))
        # A slot that failed to stop still holds its model, and the retire retries its unload.
        stuck = list(model_slots.stuck)
        if stuck:
            raise refusal_for(await asyncio.to_thread(_kept_slot_reports, stuck[0]), "chat")
    try:
        reports = await asyncio.to_thread(model_slots.in_slot, None, _primary_chat_reports)
    except Exception:  # noqa: BLE001 - unreadable: Always keeps it, as for media
        if always:
            raise refusal_for([], "chat")
        reports = []
    if not reports:
        # A primary restarting after a crash reports no row yet, but Always still keeps it.
        if not (always and await asyncio.to_thread(model_slots.in_slot, None, _primary_respawning)):
            return
    # The bare repo id, so another quant of the same repo is allowed; the full name for an NPU id.
    candidates = dict.fromkeys(
        ref for name in names if name for ref in (split_model_ref(name)[0], name) if ref
    )
    for ref in candidates:
        if await asyncio.to_thread(
            model_slots.in_slot, None, functools.partial(_loaded_satisfies, ref)
        ):
            return
    if always:
        raise refusal_for(reports)
    sink.extend(public_slots(reports))


def _primary_respawning() -> bool:
    llama_backend = get_llama_cpp_backend()
    return bool(getattr(llama_backend, "is_active", False)) and not getattr(
        llama_backend, "is_loaded", False
    )


def _reassert_chat_claim(policy: str) -> None:
    """Re-assert CHAT for a chat model already loaded. Under Always a refusal is ignored: the
    model stays usable and nothing is unloaded."""
    from core.inference.gpu_arbiter import (
        CHAT,
        MultiModelAlwaysRefusal,
        acquire_for_request,
        policy_kwargs,
    )
    try:
        acquire_for_request(CHAT, **policy_kwargs(policy))
    except MultiModelAlwaysRefusal:
        pass


async def _select_load_slot(request: LoadRequest) -> Optional[_ExtraSlot]:
    """The extra slot already serving the model, or a new one for ``alongside``. None is the primary."""
    from core.inference.npu_backend import is_npu_model_path

    # Before the early return: the NPU and managed-engine guards read the primary's name.
    await _reap_exited_workers()
    # The NPU backend is one per process and replaces the primary, so it never takes a slot. vLLM
    # and SGLang reserve a fixed share of the GPU up front, so neither shares it with a kept model.
    if is_npu_model_path(request.model_path) or request.engine != "auto":
        routed_slot.set(None)
        return None
    from utils.multi_model_settings import get_multi_model_enabled

    keeps = await asyncio.to_thread(get_multi_model_enabled)
    requested = _model_key(request)
    slot = await _route_to_extra_slot(requested)
    beside = keeps and request.alongside and not _replaces_its_repo.get()
    if slot is None and request.gguf_variant and not beside:
        # Another quant replaces its repo in place unless models are kept loaded and it fits beside it.
        slot = await _route_to_extra_slot(request.model_path)
        if slot is not None or await asyncio.to_thread(_loaded_satisfies, request.model_path):
            return slot
    if slot is not None:
        return slot
    # Off unless enabled in Settings; a kept model left busy when disabled is evicted once idle.
    if not keeps:
        if model_slots.slots:
            from core.inference.gpu_arbiter import note_evictions

            kept = await asyncio.to_thread(
                lambda: {slot: _kept_slot_reports(slot) for slot in list(model_slots.slots)}
            )
            await asyncio.to_thread(model_slots.unload_idle)
            note_evictions(
                [r for slot, found in kept.items() if slot not in model_slots.slots for r in found]
            )
        return None
    if not request.alongside:
        return None
    orchestrator = _peek_inference_backend()
    if getattr(orchestrator, "_managed_engine", None) is not None:
        return None
    occupied = _llama_cpp_backend.is_active or getattr(orchestrator, "active_model_name", None)
    if not occupied or await asyncio.to_thread(_loaded_satisfies, requested):
        return None
    slot = _ExtraSlot(
        await asyncio.to_thread(LlamaCppBackend),
        await asyncio.to_thread(InferenceOrchestrator),
        current_account_id(),
    )
    slot.llama._owns_pidfile = False
    register_serving_backend(slot.llama)
    routed_slot.set(slot)
    return slot


def _restore_alias_if_failed_load_left_the_prior_model(
    backend, prior_alias: Optional[str], prior_active: Optional[str]
) -> None:
    """Restores the alias a load cleared, when a failed load leaves the prior model still serving."""
    if prior_active is None or getattr(backend, "active_model_name", None) != prior_active:
        return
    backend._openai_advertised_id = prior_alias


def _gguf_load_cancelled(llama_backend, load_cancel_event: Optional[threading.Event]) -> bool:
    return llama_backend.load_cancelled() or bool(
        load_cancel_event is not None and load_cancel_event.is_set()
    )


async def _run_gguf_load_attempt(
    llama_backend,
    intent,
    load_cancel_event,
    codec_failures: Optional[list] = None,
) -> bool:
    def load() -> bool:
        loaded = llama_backend.load_model(intent = intent, load_cancel_event = load_cancel_event)
        failure = getattr(llama_backend, "codec_failure", lambda: None)()
        if isinstance(failure, str) and codec_failures is not None:
            codec_failures.append(failure)
        return loaded

    try:
        return await asyncio.to_thread(load)
    except GgufDownloadCancelled:
        return False


async def _require_drafter_access(request) -> None:
    """A named MLX drafter is a second model reference, so the caller needs access to it too."""
    drafter = getattr(request, "spec_draft_model", None)
    if account_access.managed_account() and isinstance(drafter, str) and drafter.strip():
        await asyncio.to_thread(account_access.require_model_access, drafter.strip())


def _discoverable_drafters(model_path: str) -> Optional[list]:
    """The cached drafters a load may attach on its own: any for the owner, else those the account may see."""
    if not account_access.managed_account():
        return None
    return [row["repo_id"] for row in _mlx_cached_drafters(model_path)]


def _require_loaded_base_access() -> None:
    """A resident adapter answers with its base model, so sharing it needs the base grant too."""
    if not account_access.managed_account():
        return
    backend = _peek_inference_backend()
    active = getattr(backend, "active_model_name", None) if backend is not None else None
    info = (getattr(backend, "models", None) or {}).get(active) or {}
    base = info.get("base_model") if isinstance(info, dict) else None
    if isinstance(base, str) and base.strip():
        account_access.require_model_access(base.strip())


def _require_resolved_base_access(config) -> None:
    """Grants apply to the base in an adapter's config, so it cannot pull a foreign cached base."""
    if not account_access.managed_account():
        return
    base = getattr(config, "base_model", None)
    if isinstance(base, str) and base.strip():
        account_access.require_model_access(base.strip())
        account_access.require_adapter_chain_access(base.strip())
    account_access.require_listed_adapters_access(getattr(config, "identifier", None))
    # A local merged vision export's processor comes from the base_model its export_metadata.json names;
    # text exports are self-contained and never open it.
    if (
        getattr(config, "is_vision", False)
        and getattr(config, "is_local", False)
        and not getattr(config, "is_lora", False)
    ):
        meta_base = _export_metadata_base(getattr(config, "path", None))
        if meta_base:
            account_access.require_model_access(meta_base)


def _export_metadata_base(folder) -> Optional[str]:
    if not folder:
        return None
    try:
        meta = json.loads((Path(folder) / "export_metadata.json").read_text(encoding = "utf-8-sig"))
    except (OSError, ValueError, TypeError):
        return None
    base = meta.get("base_model") if isinstance(meta, dict) else None
    return base.strip() if isinstance(base, str) and base.strip() else None


async def _managed_engine_request(request):
    """Normalize an optional-engine request; /validate and /load must judge the same one."""
    from core.inference.managed_engine import validate_load

    precision = request.engine_precision
    if (
        "engine_precision" not in request.model_fields_set
        and "load_in_4bit" in request.model_fields_set
        and request.load_in_4bit
    ):
        precision = "int4"
    # Validate the precision the engine will be started with, before anything is unloaded.
    request = request.model_copy(update = {"load_in_4bit": False, "engine_precision": precision})
    try:
        gpu_ids = await asyncio.to_thread(validate_load, request.engine, request)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    return request.model_copy(update = {"gpu_ids": gpu_ids})


def _managed_engine_unsupported_controls(payload, model_info = None) -> bool:
    reasoning = (model_info or {}).get("reasoning_flags") is not None
    return bool(
        payload.use_adapter is not None
        or (
            not reasoning
            and (
                payload.enable_thinking
                or payload.preserve_thinking
                or payload.reasoning_effort not in (None, "none")
            )
        )
    )


def _reject_unsupported_managed_kind(request, config) -> None:
    if not (config.is_gguf or config.is_lora or config.is_audio):
        return
    detected_kind = (
        "GGUF" if config.is_gguf else "a LoRA adapter" if config.is_lora else "an audio model"
    )
    raise HTTPException(
        status_code = 400,
        detail = (
            f"This model was detected as {detected_kind}. "
            f"The Ganjalf {request.engine} integration currently supports text and vision checkpoints. "
            "Choose Default for this model, or select a supported text checkpoint."
        ),
    )


async def _managed_engine_options(request, config, hf_token) -> dict:
    """Metadata checks that must reject before the resident model is released."""
    from core.inference.managed_engine import validate_model
    try:
        return await asyncio.to_thread(
            validate_model,
            config,
            hf_token,
            request.gpu_ids,
            request.engine,
            request.engine_precision,
            request.engine_parallelism,
            kv_cache_dtype = getattr(request, "engine_kv_cache_dtype", "auto"),
            seed = getattr(request, "engine_seed", None),
            gpu_memory_utilization = getattr(request, "engine_gpu_memory_utilization", None),
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc


def _npu_load_response(
    resident,
    status: str,
    flm_args: Optional[str] = None,
) -> LoadResponse:
    from core.inference.npu_flm_args import flm_args_status
    model = resident.model
    return LoadResponse(
        status = status,
        model = model.model_path,
        display_name = model.id,
        is_npu = True,
        is_vision = model.vision,
        inference = load_inference_config(model.sampling_id),
        context_length = resident.context_length,
        **flm_args_status(flm_args),
        # The free-RAM estimate where one was made, as llama.cpp reports its fit.
        max_context_length = resident.max_context_length,
        npu_context_fit = resident.fitted_context_length,
        native_context_length = model.max_context_length,
        context_length_enforced = True,
        context_length_fitted = None,
        supports_reasoning = model.reasoning,
        reasoning_style = "enable_thinking",
        supports_tools = model.tools,
    )


async def _unload_npu_before_local_load() -> None:
    """Unload the NPU model before loading another local model into the primary's seat."""
    from core.inference.npu_backend import peek_npu_backend

    if routed_slot.get() is not None:
        return
    npu = peek_npu_backend()
    if npu is not None and npu.is_loaded:
        logger.info("Unloading the NPU model before loading a local model")
        await asyncio.to_thread(npu.unload)


def _npu_flm_args(request: LoadRequest, model, requested_ctx: Optional[int]) -> Optional[str]:
    """The ``flm_args`` this load asks for; a bad value is the client's 400. npu.load holds the
    prefill chunk to the context it resolves, which under Auto only the load knows."""
    from core.inference.npu_flm_args import NPU_FLM_FIELDS, build_flm_args

    if all(getattr(request, field) is None for field in NPU_FLM_FIELDS):
        return None
    try:
        return build_flm_args(
            power_mode = request.npu_power_mode,
            prefill_chunk_len = request.npu_prefill_chunk_len,
            img_pre_resize = request.npu_img_pre_resize if model.vision else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None


async def _load_npu_model(
    request: LoadRequest,
    *,
    current_request_counted: bool,
    on_reload_confirmed,
    load_cancel_event: Optional[threading.Event],
) -> LoadResponse:
    """``/load`` for a ``lemonade:<id>`` model: the same swap rules as any local model."""
    from core.inference.npu_backend import (
        NpuError,
        NpuLoadCancelled,
        get_npu_backend,
        model_id_from_path,
    )
    from core.inference.llama_keepwarm import note_model_unloaded
    from core.inference.npu_flm_args import clamp_prefill_chunk

    if account_access.managed_account():
        raise HTTPException(
            status_code = 403,
            detail = "The AMD NPU runtime is available to this installation's owner only.",
        )
    npu = get_npu_backend()
    try:
        model_id = model_id_from_path(request.model_path)
    except NpuError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    requested_ctx = (
        request.max_seq_length if request.max_seq_length and request.max_seq_length > 0 else None
    )
    resident = npu.resident()
    if (
        resident is not None
        and resident.model.id == model_id
        and not request.force_reload
        # Exact: Auto after a pin, or a pin after Auto, is a different load.
        and requested_ctx == resident.requested_context_length
        # Both held to the resident's context, as a load would: a chunk past it runs the same.
        and clamp_prefill_chunk(
            _npu_flm_args(request, resident.model, requested_ctx), resident.context_length
        )
        == clamp_prefill_chunk(resident.flm_args, resident.context_length)
    ):
        account_access.join_resident("chat")
        return _npu_load_response(resident, "already_loaded", resident.flm_args)
    try:
        model = await asyncio.to_thread(npu.loadable_model, model_id)
    except NpuError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    flm_args = _npu_flm_args(request, model, requested_ctx)
    # The NPU model replaces the primary: under Always only the one already serving may reload.
    # After the checks above, so a request that can only fail never asks to unload a model.
    if routed_slot.get() is None:
        await _guard_primary_replacement(request, (request.model_path,))
    llama_backend = get_llama_cpp_backend()
    unsloth_backend = _peek_inference_backend()
    serving = bool(
        getattr(llama_backend, "is_active", getattr(llama_backend, "is_loaded", False))
        or (unsloth_backend is not None and unsloth_backend.active_model_name)
        or resident is not None
    )
    _raise_if_sidecar_swap_in_progress()
    if serving:
        # Drain active inference before unloading, as for GGUF: an auto-switch has no
        # on_reload_confirmed, so this drain alone keeps it from cutting a reply short.
        if on_reload_confirmed is not None:
            on_reload_confirmed(cancel = False)
        await _wait_for_model_switch_idle(
            current_request_counted = current_request_counted,
            cancel_pending = on_reload_confirmed is not None and bool(request.force_cancel_active),
        )
    # The rechecks the GGUF and standard paths make before their point of no return: an
    # auto-switch has no scoped attempt for the shutdown sweep to cancel.
    _raise_if_sidecar_swap_in_progress()
    with _scoped_load_attempts_lock:
        shutting_down = _loads_shutting_down
    if shutting_down or (load_cancel_event is not None and load_cancel_event.is_set()):
        raise HTTPException(status_code = 409, detail = "Model load cancelled")
    if on_reload_confirmed is not None:
        on_reload_confirmed(cancel = True)
        if request.force_cancel_active:
            await _wait_for_model_switch_idle(
                current_request_counted = current_request_counted,
                timeout_s = _POST_CANCEL_DRAIN_TIMEOUT_S,
            )
    _set_preview_resident(None)
    await _unload_llama_before_standard_load(llama_backend)
    backend = _peek_inference_backend()
    if backend is not None and backend.active_model_name:
        logger.info(
            f"Unloading Unsloth model '{backend.active_model_name}' before loading on the NPU"
        )
        await asyncio.to_thread(backend.unload_model, backend.active_model_name)
    # Nothing to reload once idle: this model is not the one the idle stash names.
    note_model_unloaded()
    await asyncio.to_thread(release_chat_gpu_claim)
    if load_cancel_event is not None and load_cancel_event.is_set():
        raise HTTPException(status_code = 409, detail = "Model load cancelled")
    load = asyncio.ensure_future(
        asyncio.to_thread(
            npu.load, model_id, requested_ctx, **({"flm_args": flm_args} if flm_args else {})
        )
    )
    if load_cancel_event is not None:
        # Stop the load mid-way, as a GGUF load polls its cancel event.
        while not load.done():
            await asyncio.wait({load}, timeout = 0.25)
            # False until npu.load marks itself in flight, so keep asking.
            if load_cancel_event.is_set() and not load.done():
                if await asyncio.to_thread(npu.cancel_load, model_id):
                    break
    try:
        await load
    except NpuLoadCancelled:
        raise HTTPException(status_code = 409, detail = "Model load cancelled") from None
    except NpuError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    if load_cancel_event is not None and load_cancel_event.is_set():
        # Cancelled before npu.load marked itself in flight, so cancel_load found nothing to stop.
        await asyncio.to_thread(npu.unload)
        raise HTTPException(status_code = 409, detail = "Model load cancelled")
    resident = npu.resident()
    if resident is None:
        raise HTTPException(status_code = 409, detail = "Model load cancelled")
    account_access.publish_resident("chat", request.model_path)
    api_monitor.record_lifecycle(event = "load", model = request.model_path)
    return _npu_load_response(resident, "loaded", resident.flm_args)


async def _load_model_impl(
    request: LoadRequest,
    fastapi_request: Request,
    current_subject: str,
    *,
    current_request_counted: bool = False,
    on_reload_confirmed = None,
    allow_gpu_owner_eviction: bool = True,
    load_cancel_event: Optional[threading.Event] = None,
    cache_environment: Optional[dict[str, str]] = None,
    anonymous_hf_access: bool = False,
    speech_codec_path: Optional[str] = None,
):
    from core.inference.npu_backend import is_npu_model_path

    if is_npu_model_path(request.model_path):
        return await _load_npu_model(
            request,
            current_request_counted = current_request_counted,
            on_reload_confirmed = on_reload_confirmed,
            load_cancel_event = load_cancel_event,
        )

    engine_options = None
    if request.engine != "auto":
        request = await _managed_engine_request(request)
    native_access_deferred = _defers_access_to_native_grant(request)
    if account_access.managed_account() and not native_access_deferred:
        await asyncio.to_thread(account_access.require_model_access, request.model_path)
    await _require_drafter_access(request)
    request = await asyncio.to_thread(_as_ollama_manifest_request, request)
    request = await asyncio.to_thread(run_as, current_account(), _as_ollama_mlx_request, request)
    _requested_model_id = request.model_path
    request = await asyncio.to_thread(
        _as_local_scan_folder_request, request, _owner_session(fastapi_request)
    )
    # The client keeps the repo id it picked as the checkpoint; only the load reads the copy.
    scan_folder_public_id = (
        _requested_model_id if request.model_path != _requested_model_id else None
    )
    if account_access.managed_account():
        request = request.model_copy(
            update = {"hf_token": account_access.account_hf_token(request.hf_token)}
        )
    # A one-off X-Unsloth-HF-Token keeps no record, so record provenance in the finally; header presence alone is not the test (an existing repo can gain blobs).
    _cached_before_this_load = _repo_is_in_the_hub_cache(request.model_path)
    _cache_footprint_before = _hub_cache_footprint(request.model_path)
    _lora_base_before_this_load = _lora_base_already_in_the_hub_cache(request.model_path)
    from core.inference.llama_cpp import GpuMemoryShortError, LlamaServerNotFoundError
    from core.inference.gpu_arbiter import MultiModelAlwaysRefusal

    def _raise_if_scoped_load_cancelled() -> None:
        if load_cancel_event is not None and load_cancel_event.is_set():
            raise HTTPException(status_code = 409, detail = "Model load cancelled")
        # Retirement sweeps registered attempts; a load it raced is refused here, before the GPU.
        account_access.require_live_account()

        # Auto-switch and preview have no _ScopedLoadAttempt; read the shutdown latch here.
        with _scoped_load_attempts_lock:
            _shutting_down_now = _loads_shutting_down
        if _shutting_down_now:
            raise HTTPException(status_code = 409, detail = "Model load cancelled")

    def _load_error_detail(exc: Exception, message: str):
        path = getattr(exc, "managed_engine_log_path", None)
        if path and _owner_session(fastapi_request) and _load_warnings_reach_user.get():
            return {
                "code": _MANAGED_ENGINE_LOAD_FAILURE,
                "message": message,
                "log_family": request.engine,
                "log_path": path,
            }
        return message

    # Arm the throttle so even an instant 100% load logs its first step.
    _reset_load_progress_step()

    # Live "loading" row: discarded if already loaded, relabelled on the real id, closed on exit.
    _load_event = api_monitor.record_lifecycle(
        event = "load",
        model = _lifecycle_model_label(request.model_path, request.gguf_variant),
        running = True,
        # Auto-switch loads run before the request row opens, so a failure leaves only this.
        via_api_key = _request_used_api_key(fastapi_request),
        # The row is shared, so name its owner or the overlay pops open in unrelated tabs.
        subject = current_subject,
    )

    native_grant_backed = False
    model_log_label = request.model_path
    gguf_load_stack = ExitStack()
    token_rejections = gguf_load_stack.enter_context(collecting_hub_token_rejections())
    try:
        # Validate up front so a managed-flag collision 400s before any model work.
        try:
            extra_llama_args = validate_extra_args(request.llama_extra_args)
        except ValueError as exc:
            # Keep the curated validation message (names the flag); just strip paths.
            logger.warning("inference.validate_extra_args_failed: %s", exc)
            raise HTTPException(
                status_code = 400,
                detail = redact_native_paths(str(exc)),
            )
        # Restore None so inheritance can tell 'omitted' from explicit [].
        extra_llama_args: Optional[list[str]] = (
            None if request.llama_extra_args is None else extra_llama_args
        )
        _refuse_managed_custom_projector(
            extra_llama_args, request.model_path, request._override_alias_id, request.gguf_variant
        )

        _reasoning_updates = {}
        _reasoning_budget_override = parse_reasoning_budget_override(extra_llama_args)
        if _reasoning_budget_override is not None:
            _reasoning_updates["reasoning_budget"] = _reasoning_budget_override
        _reasoning_message_override = parse_reasoning_budget_message_override(extra_llama_args)
        if _reasoning_message_override is not None:
            _reasoning_updates["reasoning_budget_message"] = _reasoning_message_override

        # Manual owns offload flags: promote -ngl/-ts into fields before stripping.
        if request.gpu_memory_mode == "manual" and extra_llama_args:
            _manual_updates: dict[str, Any] = {}
            _gpu_layers_override = parse_gpu_layers_override(extra_llama_args)
            if _gpu_layers_override is not None:
                _manual_updates["gpu_layers"] = _gpu_layers_override
            # Reserialize only where the launcher rewrites the ratio (_should_strip_tensor_split); Auto layers drop both copies before argv. Return 400, not 500.
            _resolved_layers = (
                _gpu_layers_override
                if _gpu_layers_override is not None
                else getattr(request, "gpu_layers", -1)
            )
            try:
                _tensor_split_override = parse_tensor_split_override(
                    extra_llama_args, reserialized = _resolved_layers >= 0
                )
            except ValueError as exc:
                raise HTTPException(status_code = 400, detail = redact_native_paths(str(exc))) from exc
            if _tensor_split_override is not None:
                _manual_updates["tensor_split"] = _tensor_split_override
            if _manual_updates:
                request = request.model_copy(update = _manual_updates)
            _stripped_explicit = strip_shadowing_flags(
                extra_llama_args,
                strip_context = False,
                strip_cache = False,
                strip_spec = False,
                strip_template = False,
                strip_split_mode = False,
                strip_tensor_split = _should_strip_tensor_split(request),
                strip_offload = True,
            )
            if _stripped_explicit != extra_llama_args:
                logger.info(
                    "Manual GPU memory owns the offload flags; stripping them "
                    "from explicit llama_extra_args: %s -> %s",
                    extra_llama_args,
                    _stripped_explicit,
                )
                extra_llama_args = _stripped_explicit

        # Downstream (incl. already-loaded comparison) must see the normalized list.
        request = request.model_copy(update = {"llama_extra_args": extra_llama_args})
        if _reasoning_updates:
            request = request.model_copy(update = _reasoning_updates)

        resolved_ollama_path = await _lease_ollama_model_ref(
            request,
            operation = "load-model",
            stack = gguf_load_stack,
        )
        model_identifier, model_log_label, native_grant_backed = (
            _resolve_model_identifier_for_request(
                request,
                operation = "load-model",
                resolved_ollama_path = resolved_ollama_path,
            )
        )
        if native_access_deferred:
            await asyncio.to_thread(account_access.require_model_access, model_identifier)

        # Keep the inventory ref public while loading the materialized artifact.
        public_model_identifier = _public_model_identifier(request.model_path, model_identifier)
        # Only when unset: auto-switch and the idle stash own their scope. Walks snapshots/, so off-loop.
        if not request._gguf_companion_roots and not request._gguf_companion_roots_set:
            request._gguf_companion_roots = await asyncio.to_thread(
                _path_load_companion_roots, model_identifier, native_grant_backed
            )
            request._gguf_companion_roots_set = True
        ollama_advertised_id = (
            await asyncio.to_thread(ollama_model_ref_public_id, request.model_path)
            if resolved_ollama_path is not None
            else request._advertised_id
        )
        # Resolve once so the reload-dedup check and load_model compare the same template.
        effective_chat_template_override = resolve_effective_chat_template_override(
            model_identifier = model_identifier,
            user_override = request.chat_template_override,
        )

        # Reclaim the GPU only once the load is known viable, so a doomed load evicts nothing.
        from core.inference.gpu_arbiter import (
            acquire_for_request,
            holds,
            policy_kwargs,
            CHAT,
            DIFFUSION,
            VIDEO,
        )

        # ── Already-loaded check: skip reload if the exact model is active ──
        backend = await asyncio.to_thread(get_inference_backend)
        llama_backend = get_llama_cpp_backend()
        replacing = routed_slot.get() is None
        serving = bool(
            getattr(llama_backend, "is_active", getattr(llama_backend, "is_loaded", False))
            or getattr(backend, "active_model_name", None)
            or (replacing and _resident_npu_model() is not None)
        )
        # Under Always, a load that would unload the serving primary or a kept model is refused
        # here, before any teardown; another quant, context or engine of the same repo is not.
        if replacing and (
            serving or (request.engine != "auto" and (model_slots.slots or model_slots.stuck))
        ):
            # A native lease's model_path is only its display label; the granted path is the identity.
            await _guard_primary_replacement(
                request,
                (model_identifier,)
                if native_grant_backed
                else (
                    _model_key(request),
                    request.model_path,
                    _requested_model_id,
                    scan_folder_public_id,
                    model_identifier,
                ),
            )
        from utils.multi_model_settings import get_multi_model_mode

        multi_model_mode = await asyncio.to_thread(get_multi_model_mode)

        # Resolve once so dedupe, admission and launch use the same slot count.
        _n_parallel = _resolve_parallel_slots(request, fastapi_request)
        from core.inference.local_model_resolver import local_gguf_companion_state

        # Capture before metadata resolution; a download completing during launch must be noticed next time.
        gguf_companion_state = (
            await asyncio.to_thread(
                local_gguf_companion_state, tuple(request._gguf_companion_roots)
            )
            if request._gguf_companion_roots
            else ()
        )

        def _reuse_loaded_gguf(
            intent: GgufLoadIntent, *, display_name: Optional[str] = None
        ) -> Optional[LoadResponse]:
            if not (
                # Case-sensitive paths must not dedup onto the fast path; checked before adopting placement.
                _same_loaded_identifier(llama_backend.model_identifier, public_model_identifier)
                and tuple(getattr(llama_backend, "_openai_gguf_companion_roots", ()) or ())
                == tuple(request._gguf_companion_roots)
                and getattr(llama_backend, "_openai_gguf_companion_state", ())
                == gguf_companion_state
                and (
                    llama_backend.adopt_load_intent_if_matched(intent)
                    # Another account's capacity mismatch is its defaults, not a reconfig (#12365).
                    or (
                        replacing
                        and account_access.joins_resident_runtime(
                            "chat", llama_backend.model_identifier
                        )
                        and llama_backend.components_match_intent(intent)
                    )
                )
                and getattr(llama_backend, "_audio_probed", True)
            ):
                return None
            api_monitor.discard(_load_event)
            logger.info("Model already loaded (GGUF): %s, skipping reload", model_log_label)
            # A no-op Unsloth load of a preview-owned checkpoint still claims it.
            _set_preview_resident(None)
            if ollama_advertised_id:
                llama_backend._openai_advertised_id = ollama_advertised_id
            if replacing:
                account_access.join_resident("chat")
            return _gguf_load_response(
                llama_backend,
                "already_loaded",
                model_log_label
                if native_grant_backed
                else scan_folder_public_id or llama_backend.model_identifier,
                display_name = model_log_label if native_grant_backed else display_name,
                is_local_model = _loaded_is_local_model(
                    llama_backend, native_grant_backed, llama_backend.model_identifier
                ),
                inference_identifier = model_identifier,
            )

        is_direct_gguf_request = model_identifier.lower().endswith(".gguf")
        if llama_backend.is_loaded and (request.gguf_variant or is_direct_gguf_request):
            reused = _reuse_loaded_gguf(
                _active_gguf_intent(
                    request,
                    llama_backend,
                    model_identifier = public_model_identifier,
                    chat_template_override = effective_chat_template_override,
                    n_parallel = _n_parallel,
                    native_grant_backed = native_grant_backed,
                )
            )
            if reused is not None:
                # Reassert CHAT ownership unless the resident server is zero-VRAM.
                if not llama_backend.holds_no_vram:
                    await asyncio.to_thread(_reassert_chat_claim, multi_model_mode)
                return reused
        from hub.utils.mlx_variants import is_precision_folder

        if not is_direct_gguf_request and (
            not request.gguf_variant or is_precision_folder(request.gguf_variant)
        ):
            _inherit_resident_load_in_4bit(backend, request, model_identifier)
            await asyncio.to_thread(reap_dead_worker, backend)
            if (
                not request.max_seq_length
                and _same_loaded_identifier(backend.active_model_name, model_identifier)
                and _mlx_slots_outgrow_price(backend, _n_parallel)
            ):
                # A reload for more rows keeps the context the resident was asked for.
                request.max_seq_length = (
                    int(
                        (backend.models.get(backend.active_model_name) or {}).get(
                            "max_seq_length_requested"
                        )
                        or 0
                    )
                    or request.max_seq_length
                )
            if (
                _same_loaded_identifier(backend.active_model_name, model_identifier)
                and (backend.models.get(backend.active_model_name) or {}).get("engine", "auto")
                == request.engine
                # Folder names are case-sensitive, so 6-BIT is not the resident 6-bit/.
                and (request.gguf_variant or "").strip()
                == str(
                    (backend.models.get(backend.active_model_name) or {}).get("precision_folder")
                    or ""
                )
                and _mlx_runtime_settings_match(backend, request)
                and _non_gguf_runtime_settings_match(backend, request)
                and _resident_context_satisfies(
                    backend.models.get(backend.active_model_name) or {},
                    request.max_seq_length,
                )
                # Without this the route reports already_loaded and nothing moves.
                and _resident_audio_placement_matches(backend, request)
                and not _mlx_slots_outgrow_price(backend, _n_parallel)
            ):
                api_monitor.discard(_load_event)  # nothing loaded, no monitor row
                logger.info(f"Model already loaded (Ganjalf): {model_log_label}, skipping reload")
                _note_mlx_slots(backend, backend.set_parallel_slots(_n_parallel))
                # A no-op Unsloth load of a preview-owned checkpoint still claims it.
                _set_preview_resident(None)
                inference_config = load_inference_config(backend.active_model_name)
                _model_info = backend.models.get(backend.active_model_name, {})
                _chat_template = None
                try:
                    _tpl_info = _model_info.get("chat_template_info", {})
                    _chat_template = _tpl_info.get("template")
                except Exception as e:
                    logger.warning(
                        f"Could not retrieve chat template for {backend.active_model_name}: {e}"
                    )
                # Classify via the same path as GGUF.
                _sf_flags, _ = _sf_rendered_features(backend, _model_info)
                _sf_supports_reasoning = _sf_flags["supports_reasoning"]
                _sf_reasoning_style = _sf_flags["reasoning_style"]
                # Reassert CHAT ownership; skip when it owns no GPU (would cancel a generation for nothing).
                if not _resident_audio_holds_no_gpu(backend):
                    await asyncio.to_thread(_reassert_chat_claim, multi_model_mode)
                if replacing:
                    await asyncio.to_thread(_require_loaded_base_access)
                    account_access.join_resident("chat")
                if request._advertised_id:
                    backend._openai_advertised_id = request._advertised_id
                _requires_rc = await asyncio.to_thread(
                    _resolve_loaded_trust_remote_code,
                    backend.active_model_name,
                    _model_info,
                    inference_config,
                )
                return LoadResponse(
                    engine = request.engine,
                    engine_parallelism = request.engine_parallelism,
                    engine_precision = request.engine_precision,
                    **_managed_engine_launch_fields(_model_info),
                    gpu_ids = _model_info.get("gpu_ids"),
                    requested_gpu_ids = _model_info.get("gpu_ids_requested"),
                    tensor_parallel = bool(_model_info.get("tensor_parallel", False)),
                    status = "already_loaded",
                    model = model_log_label if native_grant_backed else backend.active_model_name,
                    display_name = model_log_label
                    if native_grant_backed
                    else backend.active_model_name,
                    is_vision = _model_info.get("is_vision", False),
                    is_lora = _model_info.get("is_lora", False),
                    is_gguf = False,
                    is_local_model = native_grant_backed or is_local_path(backend.active_model_name),
                    is_audio = _model_info.get("is_audio", False),
                    audio_type = _model_info.get("audio_type"),
                    has_audio_input = _model_info.get("has_audio_input", False),
                    has_video_input = _model_info.get("has_video_input", False),
                    speaks = bool(_model_info.get("speaks", False)),
                    is_mlx = bool(_model_info.get("is_mlx", False)),
                    mlx_kv_quant = _model_info.get("mlx_kv_quant"),
                    mlx_kv_quant_requested = _model_info.get("mlx_kv_quant_requested"),
                    **_unsloth_serving_fields(_model_info),
                    mlx_kv_bits = _model_info.get("mlx_kv_bits"),
                    mlx_kv_bits_requested = _model_info.get("mlx_kv_bits_requested"),
                    mlx_kv_quant_eligibility = _model_info.get("mlx_kv_quant_eligibility"),
                    mlx_kv_quant_reason = _model_info.get("mlx_kv_quant_reason"),
                    mlx_kv_quant_note = _model_info.get("mlx_kv_quant_note"),
                    mlx_int8_prefill = _model_info.get("mlx_int8_prefill"),
                    mlx_int8_prefill_requested = _model_info.get("mlx_int8_prefill_requested"),
                    mlx_int8_prefill_reason = _model_info.get("mlx_int8_prefill_reason"),
                    mlx_ane_prefill = _model_info.get("mlx_ane_prefill"),
                    mlx_ane_prefill_requested = _model_info.get("mlx_ane_prefill_requested"),
                    mlx_ane_prefill_reason = _model_info.get("mlx_ane_prefill_reason"),
                    mlx_fast_verify = _model_info.get("mlx_fast_verify"),
                    mlx_fast_verify_requested = _model_info.get("mlx_fast_verify_requested"),
                    mlx_fast_verify_reason = _model_info.get("mlx_fast_verify_reason"),
                    mlx_offload = _model_info.get("mlx_offload"),
                    memory_warning = memory_estimate._mlx_offload_warning(_model_info),
                    # Requested, as /status reports it: a null override would read
                    # as "using the default".
                    chat_template_override = _model_info.get("chat_template_override_requested"),
                    chat_template_override_reason = _model_info.get("chat_template_override_reason"),
                    inference = inference_config,
                    requires_trust_remote_code = _requires_rc,
                    supports_reasoning = _sf_supports_reasoning,
                    reasoning_style = _sf_reasoning_style,
                    reasoning_effort_levels = _sf_flags.get("reasoning_effort_levels", []),
                    reasoning_always_on = _sf_flags["reasoning_always_on"],
                    supports_preserve_thinking = _sf_flags["supports_preserve_thinking"],
                    preserve_thinking_default = _sf_flags.get("preserve_thinking_default", False),
                    supports_tools = _sf_flags["supports_tools"],
                    context_length = _positive_int_or_none(_model_info.get("context_length")),
                    native_context_length = _positive_int_or_none(
                        _model_info.get("native_context_length")
                    ),
                    max_context_length = _positive_int_or_none(_model_info.get("max_context_length")),
                    mlx_context_budget = _model_info.get("mlx_context_budget"),
                    chat_template = _chat_template,
                )

        _caller_is_owner = _owner_session(fastapi_request) and _load_warnings_reach_user.get()

        # Offline guard skips soft-failed network checks before the worker starts; off-loop, as its DNS/HEAD can take seconds.

        def _resolve_config():
            with _hf_offline_if_unreachable_for(model_identifier), shared_hub_model_info():
                return ModelConfig.from_identifier(
                    model_id = model_identifier,
                    hf_token = request.hf_token,
                    gguf_variant = request.gguf_variant,
                    owner_session = _caller_is_owner,
                    # A native grant covers one directory; pass the boundary to the first drafter pass.
                    drafter_accept = _native_drafter_accept if native_grant_backed else None,
                    mmproj_accept = _native_mmproj_accept if native_grant_backed else None,
                    gguf_companion_roots = request._gguf_companion_roots or None,
                )

        # Guard and call go to the worker together (transformers import, network probe).
        config = await asyncio.to_thread(_resolve_config)

        if not config:
            raise HTTPException(
                status_code = 400,
                detail = f"Invalid model identifier: {model_log_label}",
            )
        await asyncio.to_thread(_require_resolved_base_access, config)

        # Resolve inherited extras once before command-dependent preflights.
        extra_llama_args = _resolve_inherited_extra_args(
            request,
            config,
            public_model_identifier,
            extra_llama_args,
            effective_chat_template_override,
        )

        # Invalid GPU IDs must fail before the training coexistence guard.
        placement = await _prepare_load_placement(config, request, extra_llama_args)
        # Ahead of the diffusion drop: an explicit reasoning flag is a refusal, not a no-op.
        await memory_estimate._validate_reasoning_budget_preflight(
            config, placement.diffusion_kind, extra_llama_args, request
        )
        if placement.diffusion_kind is True and extra_llama_args:
            # The visual runner appends none of these; drop them so the load isn't recorded with them.
            logger.info(
                "Dropping %d extra llama-server arg(s) for %s: the diffusion runner takes none.",
                len(extra_llama_args),
                model_log_label,
            )
            extra_llama_args = []
        if config.is_gguf and extra_llama_args:
            # After the slot count is known; a bad batch floor kills the server at startup, so 400 early.
            from core.inference.llama_server_args import check_batch_floor
            try:
                check_batch_floor(
                    extra_llama_args,
                    # Use the slot count that will launch (no --kv-unified means one slot).
                    _effective_parallel_slots(_n_parallel, diffusion_kind = placement.diffusion_kind),
                )
            except ValueError as exc:
                # --embedding caps batch at micro-batch; read lazily: it only turns a refusal into acceptance.
                if not await memory_estimate._batch_floor_survives_embedding_clamp(
                    config,
                    extra_llama_args,
                    _n_parallel,
                    request,
                    diffusion_kind = placement.diffusion_kind,
                ):
                    raise HTTPException(status_code = 400, detail = str(exc)) from exc
        gguf_intent: Optional[GgufLoadIntent] = None
        _tensor_intent_overall = False
        if request.engine != "auto":
            _reject_unsupported_managed_kind(request, config)
        if config.is_gguf:
            gguf_intent = _resolve_gguf_load_intent(
                config,
                request,
                native_grant_backed = native_grant_backed,
                chat_template_override = effective_chat_template_override,
                extra_args = extra_llama_args,
                placement = placement,
                n_parallel = _n_parallel,
            )
            if speech_codec_path is not None:
                gguf_intent = replace(gguf_intent, audio_codec_path = speech_codec_path)
            if not request.force_alongside and (
                not replacing or _primary_refuses_partial_fit(serving, multi_model_mode, placement)
            ):
                gguf_intent = replace(gguf_intent, refuse_partial_gpu_fit = True)
            same_loaded_model = llama_backend.matches_load_source(gguf_intent)
            _loaded_companion_roots = tuple(
                getattr(llama_backend, "_openai_gguf_companion_roots", ()) or ()
            )
            if same_loaded_model and config.gguf_hf_repo and llama_backend.gguf_path:
                gguf_intent = replace(
                    gguf_intent,
                    mtp_draft_path = _mtp_draft_for_path(
                        llama_backend.gguf_path, False, companion_roots = _loaded_companion_roots
                    ),
                    dspark_draft_path = _dspark_draft_for_path(
                        llama_backend.gguf_path, False, companion_roots = _loaded_companion_roots
                    ),
                    dflash_draft_path = _dflash_draft_for_path(
                        llama_backend.gguf_path, False, companion_roots = _loaded_companion_roots
                    ),
                    compare_mtp_draft = True,
                )
            _effective_tensor = _effective_tensor_parallel(
                extra_llama_args, request.tensor_parallel
            )
            _tensor_intent_overall = _effective_tensor or _carry_preserved_tensor_intent(
                preserved = getattr(llama_backend, "layer_preserves_tensor_intent", False),
                same_model = same_loaded_model,
                explicit_drop = _is_explicit_tensor_drop(request),
            )
            gguf_intent = replace(
                gguf_intent,
                preserve_multi_gpu_on_layer = (_tensor_intent_overall and not _effective_tensor),
            )
            reused = _reuse_loaded_gguf(
                gguf_intent,
                display_name = config.display_name,
            )
            if reused is not None:
                return reused

        if request.engine != "auto":
            engine_options = await _managed_engine_options(
                request, config, False if anonymous_hf_access else request.hf_token
            )

        # Dedupe first; refusal is non-destructive, forced cancellation deferred past every rejection.
        account_access.require_idle_other_accounts()
        if serving and on_reload_confirmed is not None:
            on_reload_confirmed(cancel = False)
        cancel_pending = (
            serving and on_reload_confirmed is not None and bool(request.force_cancel_active)
        )

        if not config.is_gguf and _mlx_distributed_launch_detected():
            raise HTTPException(
                status_code = 400,
                detail = (
                    "Ganjalf does not support distributed MLX inference under "
                    "mlx.launch. Use `mlx.launch ... unsloth chat` or run Ganjalf "
                    "without the distributed launcher."
                ),
            )

        if request.engram_precision and not config.is_gguf:
            raise HTTPException(
                status_code = 400,
                detail = "An Engram table precision applies only to a GGUF model run by llama.cpp.",
            )

        # Effective quantization (LoRA can flip 4-bit -> 16-bit); guard + load reuse it.
        effective_load_in_4bit = memory_estimate._effective_load_in_4bit(
            config, request.load_in_4bit
        )
        if effective_load_in_4bit != request.load_in_4bit:
            logger.info(
                f"Resolved load_in_4bit={effective_load_in_4bit} for '{model_log_label}' "
                f"from adapter_config.json / base model (requested {request.load_in_4bit})"
            )
        # Latest-sidecar models load 16-bit (worker refuses bnb 4-bit); size the guard to match.
        if effective_load_in_4bit and not config.is_gguf:
            from utils.transformers_version import latest_tier_active_for
            if await asyncio.to_thread(
                _offline_guarded,
                (model_identifier, config.identifier, getattr(config, "base_model", None)),
                latest_tier_active_for,
                config.identifier,
                request.hf_token,
            ):
                effective_load_in_4bit = False
                logger.info(
                    f"Latest-transformers sidecar active for '{model_log_label}' - "
                    "sizing and loading in 16-bit (4-bit is disabled for brand-new "
                    "architectures)"
                )

        placement = await _preflight_native_audio_placement(config, request, placement)

        async def _guard_training(guard_placement: _LoadPlacement):
            return await asyncio.to_thread(
                _offline_guarded,
                (model_identifier, config.identifier, getattr(config, "base_model", None)),
                _guard_chat_load_against_training,
                config,
                request,
                load_in_4bit = effective_load_in_4bit,
                placement = guard_placement,
                llama_extra_args = extra_llama_args,
                n_parallel = _n_parallel,
            )

        # Apply the training coexistence policy before the unload below frees the resident model.
        initial_training_info = await _guard_training(placement)

        # Refuse a repo the download manager owns BEFORE eviction; after inheritance (--no-mmproj matters).
        interlock_repo = config.is_gguf and (
            config.gguf_hf_repo or getattr(config, "gguf_cache_repo", None)
        )
        if interlock_repo:
            from core.inference.llama_cpp import gguf_load_in_flight

            gguf_load_stack.enter_context(gguf_load_in_flight(interlock_repo))

            from core.inference.llama_cpp import _hub_download_blocks_gguf_load

            if await asyncio.to_thread(
                _hub_download_blocks_gguf_load,
                interlock_repo,
                config.gguf_variant,
                # Same predicate as the loader's download gate; vision-off must not relax it, or it bypasses the 409 and downloads into the shared cache beside a running job.
                require_mmproj = bool(
                    config.is_vision and not extra_args_disable_mmproj(extra_llama_args)
                ),
                hf_token = request.hf_token,
            ):
                raise HTTPException(
                    status_code = 409,
                    detail = (
                        f"'{model_log_label}' is currently being downloaded "
                        "by the download manager. Wait for the download to "
                        "finish (or cancel it), then load the model."
                    ),
                )

        # Marker entered UNDER the arbiter lock: a chat load holds no process until its GGUF lands.
        from core.inference.llama_cpp import chat_load_in_flight, zero_vram_chat_load

        # Only take the arbiter when the load uses the GPU (gpu_layers=0 runs on CPU).
        chat_load_needs_gpu = not (
            # The non-GGUF case of the same thing: no VRAM, so no arbiter.
            _native_audio_cpu_load(config, request)
            or config.is_gguf
            and await asyncio.to_thread(
                zero_vram_chat_load,
                request.gpu_memory_mode,
                request.gpu_layers,
                extra_llama_args,
                # Vision off: no projector, no arbiter, unless audio-only is kept; remote claims GPU (safe).
                bool(
                    config.is_vision
                    and not extra_args_disable_mmproj(extra_llama_args)
                    and memory_estimate._load_keeps_a_projector(
                        config,
                        disable_vision = bool(getattr(request, "disable_vision", False)),
                    )
                ),
                request.speculative_type,
            )
        )
        # Ahead of the arbiter, which evicts pipelines and cancels generations. Fails open.
        if config.is_gguf:
            _not_audio = await asyncio.to_thread(_audio_intent_gguf_refusal, config, request)
            if _not_audio:
                logger.error("Refusing a non-audio GGUF loaded for audio: %s", _not_audio)
                raise HTTPException(status_code = 400, detail = _not_audio)
        if config.is_gguf and gguf_intent is not None:
            _non_chat = await asyncio.to_thread(
                llama_backend.non_chat_gguf_refusal_for_intent, gguf_intent
            )
            if _non_chat:
                logger.error("Refusing non-chat GGUF before the GPU handoff: %s", _non_chat)
                raise HTTPException(status_code = 400, detail = _non_chat)
            # Advisory only, never a gate: an oversized GGUF pages from disk. Asked here too because load_model's copy runs too deep to reach the response.
            _host_offload_warning = await asyncio.to_thread(
                llama_backend.host_offload_warning_for_intent, gguf_intent
            )
            if _host_offload_warning:
                logger.warning("Loading an oversized GGUF: %s", _host_offload_warning)

        expected_native_owner = None
        mlx_chat_need = None
        post_media_handoff_gpu = None
        post_media_handoff_needed_gb = None
        post_chat_handoff_expected_free_gb = None
        if chat_load_needs_gpu and placement.native_post_handoff_free_gb is not None:
            # Refresh right before handoff and bind the epoch so a smaller same-owner swap can't sneak in.
            final_availability = await asyncio.to_thread(_native_audio_post_handoff_free_gb)
            selected = list(placement.resolved_gpu_ids or ())
            required = placement.native_required_gb
            if final_availability is None or len(selected) != 1 or required is None:
                raise HTTPException(
                    status_code = 409,
                    detail = "GPU residency changed while preparing this audio model. Retry the load.",
                )
            selected_gpu = selected[0]
            effective_free = final_availability.effective_free_gb.get(selected_gpu)
            if effective_free is None or effective_free < required:
                raise HTTPException(
                    status_code = 409,
                    detail = "GPU residency changed and the audio model no longer fits. Retry the load.",
                )
            final_placement = placement._replace(
                native_post_handoff_free_gb = {selected_gpu: effective_free}
            )
            final_training_info = await _guard_training(final_placement)
            expected_native_owner = final_availability.owner_snapshot
            post_handoff_needed_gb = float(
                (final_training_info or initial_training_info or {}).get("needed_gb") or required
            )
            if final_availability.credited in (DIFFUSION, VIDEO):
                post_media_handoff_gpu = selected_gpu
                post_media_handoff_needed_gb = post_handoff_needed_gb
            elif final_availability.credited == CHAT:
                post_chat_handoff_expected_free_gb = {selected_gpu: post_handoff_needed_gb}

        if chat_load_needs_gpu:
            try:
                handoff_kwargs = {}
                if expected_native_owner is not None:
                    handoff_kwargs["expected_current"] = expected_native_owner
                if not allow_gpu_owner_eviction:
                    handoff_kwargs["allow_evict"] = False
                if not replacing:
                    handoff_kwargs["alongside"] = True
                handoff_kwargs.update(policy_kwargs(multi_model_mode))
                outgoing_chat_gb, chat_wait_gb = await asyncio.to_thread(
                    _outgoing_chat_credit_gb,
                    placement,
                    multi_model_mode,
                    replacing,
                    final_availability if expected_native_owner is not None else None,
                )
                if post_chat_handoff_expected_free_gb is None:
                    post_chat_handoff_expected_free_gb = chat_wait_gb
                mlx_chat_need = await asyncio.to_thread(
                    memory_estimate._mlx_chat_need, request, config, model_identifier, _n_parallel
                )
                mlx_credit_mib = 0
                if mlx_chat_need is not None:
                    from core.inference.gpu_residency import mlx_replaced_credit_mib

                    # No llama-server credit: its footprint mixes CPU-only buffers with Metal ones.
                    mlx_credit_mib = await asyncio.to_thread(mlx_replaced_credit_mib, backend)
                handoff_kwargs.update(
                    _chat_fit_kwargs(
                        config,
                        placement,
                        multi_model_mode,
                        outgoing_chat_gb,
                        mlx_need_mib = None if mlx_chat_need is None else mlx_chat_need[0],
                        mlx_credit_mib = mlx_credit_mib,
                    )
                )
                await asyncio.to_thread(
                    acquire_for_request,
                    CHAT,
                    lambda: gguf_load_stack.enter_context(chat_load_in_flight()),
                    **handoff_kwargs,
                )
            except Exception as exc:
                from core.inference.gpu_arbiter import OwnerChangedError
                if isinstance(exc, OwnerChangedError):
                    raise HTTPException(status_code = 409, detail = str(exc)) from exc
                raise
            if post_media_handoff_gpu is not None and post_media_handoff_needed_gb is not None:
                # Wait for the freed VRAM only when the media model was actually evicted.
                settled = holds(expected_native_owner[0]) or await asyncio.to_thread(
                    _wait_for_native_audio_gpu_free_gb,
                    post_media_handoff_gpu,
                    post_media_handoff_needed_gb,
                )
                if not settled:
                    raise HTTPException(
                        status_code = 409,
                        detail = (
                            "GPU memory was not released after the resident media model "
                            "was stopped. Retry the audio-model load."
                        ),
                    )
                # Re-run the training policy against live free VRAM only: the
                # media allocation is gone, or was kept beside and never freed,
                # and a concurrent training change cannot hide behind the
                # earlier reclaimable snapshot.
                live_placement = placement._replace(
                    # Bind to the chosen card, or a roomy second GPU could approve it.
                    requested_gpu_ids = [post_media_handoff_gpu],
                    native_post_handoff_free_gb = None,
                )
                await _guard_training(live_placement)
        else:
            # The marker still goes up (the download-manager handshake reads it, and it keeps this load cancellable). A stale CHAT claim is dropped AFTER the load.
            gguf_load_stack.enter_context(chat_load_in_flight())

        # capture the prior marker before either load path reaches its point of no return.
        _prior_preview_marker = _get_preview_resident()

        def _restore_marker_if_prior_preview_still_resident() -> None:
            # A failed load can leave the prior preview checkpoint resident; restore its marker if so.
            if _prior_preview_marker is not None and _loaded_slot_ident() == _prior_preview_marker:
                _set_preview_resident(_prior_preview_marker)

        # ── GGUF path: load via llama-server ──────────────────────
        if config.is_gguf:
            llama_backend = get_llama_cpp_backend()
            unsloth_backend = await asyncio.to_thread(get_inference_backend)

            # Fast path only: a swap can still be reserved during the drain.
            _raise_if_sidecar_swap_in_progress()

            # Drain generations first; a forced swap excludes the ones it will cancel.
            if replacing and serving:
                await _wait_for_model_switch_idle(
                    current_request_counted = current_request_counted,
                    cancel_pending = cancel_pending,
                )
            # Last rejection point, so it runs BEFORE the cancel.
            _raise_if_sidecar_swap_in_progress()

            # Point of no return for the GGUF path: nothing after this can reject, so cancel the chats the swap interrupts (or refuse if not opted in).
            _raise_if_scoped_load_cancelled()
            if serving and on_reload_confirmed is not None:
                on_reload_confirmed(cancel = True)

            # Bounded: TTS observes no cancel event.
            if cancel_pending:
                await _wait_for_model_switch_idle(
                    current_request_counted = current_request_counted,
                    timeout_s = _POST_CANCEL_DRAIN_TIMEOUT_S,
                )

            # every rejection and drain has completed. the load now owns the slot for studio.
            _set_preview_resident(None)

            # Save slot KV before replacing llama-server, as /unload does (#9037).
            if replacing and llama_backend.is_loaded:
                from core.inference.chat_swap_kv import save_chat_kv_before_unload
                await save_chat_kv_before_unload()

            # Unload any active Unsloth model only after every hub conflict check.
            if unsloth_backend.active_model_name:
                logger.info(
                    f"Unloading Unsloth model '{unsloth_backend.active_model_name}' before loading GGUF"
                )
                try:
                    await asyncio.to_thread(
                        unsloth_backend.unload_model, unsloth_backend.active_model_name
                    )
                except Exception:
                    # On teardown failure, restore the prior preview owner so later previews are not 503'd.
                    _restore_marker_if_prior_preview_still_resident()
                    raise
            await _unload_npu_before_local_load()

            # After all checks, the intent resolved before teardown is the only launch input.
            if gguf_intent is None:
                raise RuntimeError("GGUF load intent was not resolved")
            load_intent = gguf_intent
            codec_failures: list[str] = []

            # Run a single load attempt with the given tensor flag + extras.
            async def _attempt_gguf_load(
                tensor_parallel: bool, attempt_extra_args: Optional[list[str]]
            ) -> bool:
                attempt = replace(
                    load_intent,
                    extra_args = (
                        tuple(attempt_extra_args) if attempt_extra_args is not None else None
                    ),
                    tensor_parallel = tensor_parallel,
                    preserve_multi_gpu_on_layer = bool(
                        _tensor_intent_overall
                        and not _effective_tensor_parallel(attempt_extra_args, tensor_parallel)
                    ),
                )
                return await _run_gguf_load_attempt(
                    llama_backend,
                    attempt,
                    load_cancel_event,
                    codec_failures,
                )

            # Tensor parallelism crashes some loads (Gemma 3n GGML_ASSERT); helper falls back to layer split, and the response reports the actual TP state.
            try:
                success = await load_with_tensor_fallback(
                    _attempt_gguf_load,
                    requested_tensor = request.tensor_parallel,
                    extra_args = extra_llama_args,
                    label = config.identifier,
                    cancelled = lambda: _gguf_load_cancelled(llama_backend, load_cancel_event),
                )
            except Exception:
                # A GGUF load can raise before killing the old server; restore the preview marker.
                _restore_marker_if_prior_preview_still_resident()
                raise

            if not success:
                _restore_marker_if_prior_preview_still_resident()
                # A cancelled load is not a failed one; don't build a 500.
                if _gguf_load_cancelled(llama_backend, load_cancel_event):
                    raise HTTPException(status_code = 409, detail = "Model load cancelled")
                raise HTTPException(
                    status_code = 500,
                    detail = codec_failures[-1]
                    if codec_failures
                    else f"Failed to load GGUF model: {model_log_label if native_grant_backed else config.display_name}",
                )

            # An Images/Video acquire can slip between acquire and cancel-event clear; undo this load.
            if llama_backend.holds_no_vram:
                chat_load_needs_gpu = False
            if chat_load_needs_gpu and not holds(CHAT):
                await asyncio.to_thread(llama_backend.unload_model)
                raise HTTPException(
                    status_code = 409,
                    detail = (
                        "An image or video model took the GPU while this model was loading, "
                        "so the load was cancelled. Unload that model, then try again."
                    ),
                )
            if replacing and not chat_load_needs_gpu:
                # Drop the stale CHAT claim after any zero-VRAM load.
                await asyncio.to_thread(_release_chat_for_zero_vram_primary)

            logger.info(
                f"Loaded GGUF model via llama-server: {model_log_label if native_grant_backed else config.identifier}"
            )
            _close_load_event(
                _load_event,
                model_log_label if native_grant_backed else public_model_identifier,
                request.gguf_variant or getattr(llama_backend, "hf_variant", None),
            )
            # Clear any idle-unload reload stash now, not only on the next poll.
            from core.inference.llama_keepwarm import note_model_loaded

            llama_backend._openai_gguf_companion_roots = tuple(request._gguf_companion_roots)
            llama_backend._openai_gguf_companion_state = gguf_companion_state
            _note_replay_launch(llama_backend, request)
            if replacing:
                await asyncio.to_thread(note_model_loaded, llama_backend)
            # Else None, or the catalog id a /models/load named: only those loads have an alias to keep.
            llama_backend._openai_advertised_id = ollama_advertised_id

            # Audio detection moved into load_model under _serial_load_lock (#5642).
            _gguf_audio = llama_backend._audio_type
            _gguf_is_audio = llama_backend._is_audio
            llama_backend._native_display_label = model_log_label if native_grant_backed else None
            llama_backend._native_grant_backed = bool(native_grant_backed)
            # Provenance is load-time; re-deriving per poll flips if the dir disappears.
            llama_backend._is_local_model = bool(native_grant_backed or config.is_local)
            if _gguf_is_audio:
                logger.info(f"GGUF model detected as audio: audio_type={_gguf_audio}")
            if replacing:
                account_access.publish_resident(
                    "chat",
                    request.model_path,
                    model_log_label if native_grant_backed else public_model_identifier,
                )

            return _gguf_load_response(
                llama_backend,
                "loaded",
                model_log_label
                if native_grant_backed
                else scan_folder_public_id or public_model_identifier,
                display_name = model_log_label if native_grant_backed else config.display_name,
                is_local_model = config.is_local,
                inference_identifier = config.identifier,
            )

        # ── Standard path: load via Unsloth/transformers ──────────
        backend = await asyncio.to_thread(get_inference_backend)

        # Same sidecar rejection as GGUF: fast path ahead of the drain, rechecked after.
        _raise_if_sidecar_swap_in_progress()

        llama_backend = get_llama_cpp_backend()
        if replacing and serving:
            await _wait_for_model_switch_idle(
                current_request_counted = current_request_counted,
                cancel_pending = cancel_pending,
            )
        _raise_if_sidecar_swap_in_progress()

        # Point of no return for the Unsloth path: cancel only once nothing can still reject the load.
        _raise_if_scoped_load_cancelled()
        retire_kept = (
            request.engine != "auto" and replacing and bool(model_slots.slots or model_slots.stuck)
        )
        if retire_kept:
            # vLLM and SGLang take every kept model down, which a beside-only credential may not do.
            _require_load_keeps_chat(fastapi_request, request)
            _gate_kept_models(request, cancel = False)
        if serving and on_reload_confirmed is not None:
            on_reload_confirmed(cancel = True)
        if retire_kept:
            await _retire_kept_models(request)

        # Let the cancelled generations unwind before the teardown; no check follows. Bounded like GGUF.
        if cancel_pending:
            await _wait_for_model_switch_idle(
                current_request_counted = current_request_counted,
                timeout_s = _POST_CANCEL_DRAIN_TIMEOUT_S,
            )
        # every rejection and drain has completed. the load now owns the slot for studio.
        _set_preview_resident(None)
        # Save slot KV before teardown, as /unload does (#9037).
        if replacing and llama_backend.is_loaded:
            from core.inference.chat_swap_kv import save_chat_kv_before_unload
            await save_chat_kv_before_unload()
        # Off-loop: a 600 GB teardown takes ~160s.
        try:
            await _unload_llama_before_standard_load(llama_backend)
        except Exception:
            # On teardown failure, restore the prior preview GGUF's ownership so later previews are not 503'd.
            _restore_marker_if_prior_preview_still_resident()
            raise
        await _unload_npu_before_local_load()

        # Free the export's VRAM only when this load wants VRAM: a CPU load masks the accelerators.
        try:
            from core.export import get_export_backend
            exp_backend = get_export_backend()
            if chat_load_needs_gpu and exp_backend.current_checkpoint:
                logger.info("Shutting down export subprocess to free GPU memory for inference")
                exp_backend._shutdown_subprocess()
                exp_backend.current_checkpoint = None
                exp_backend.is_vision = False
                exp_backend.is_peft = False
        except Exception as e:
            logger.warning("Could not shut down export subprocess: %s", e)

        # Resolved before the guard so both size the same load.
        load_in_4bit = effective_load_in_4bit

        # Clear the alias before the load, or a request matching the old alias hits the new weights.
        _prior_alias = getattr(backend, "_openai_advertised_id", None)
        _prior_active = getattr(backend, "active_model_name", None)
        backend._openai_advertised_id = None
        # Released mid-load by load_model: after would cancel this load, before would allow a double alloc.
        _release_chat_after_teardown = (
            _release_chat_for_zero_vram_primary if replacing and not chat_load_needs_gpu else None
        )
        anonymous_hf_kw = {"anonymous_hf_access": True} if anonymous_hf_access else {}
        speech_codec_kw = (
            {"audio_codec_path": speech_codec_path} if speech_codec_path is not None else {}
        )
        # The inference worker is not bound to the account, so refuse here.
        if request.trust_remote_code and managed_remote_code_refused():
            raise HTTPException(status_code = 403, detail = MANAGED_REMOTE_CODE_REFUSAL)
        try:
            success = await asyncio.to_thread(
                backend.load_model,
                **(
                    {"engine": request.engine, "engine_options": engine_options}
                    if request.engine != "auto"
                    else {}
                ),
                config = config,
                max_seq_length = request.max_seq_length,
                load_in_4bit = load_in_4bit,
                hf_token = request.hf_token,
                trust_remote_code = request.trust_remote_code,
                approved_remote_code_fingerprint = request.approved_remote_code_fingerprint,
                gpu_ids = (
                    placement.resolved_gpu_ids
                    if placement.resolved_gpu_ids is not None
                    else placement.requested_gpu_ids
                ),
                subject = current_subject,
                mlx_kv_quant = request.mlx_kv_quant,
                mlx_int8_prefill = request.mlx_int8_prefill,
                mlx_ane_prefill = request.mlx_ane_prefill,
                mlx_fast_verify = request.mlx_fast_verify,
                mlx_offload = (request.mlx_ple_offload, request.mlx_expert_offload),
                speculative_type = request.speculative_type,
                spec_draft_n_max = request.spec_draft_n_max,
                spec_draft_model = request.spec_draft_model,
                spec_drafters_allowed = await asyncio.to_thread(
                    _discoverable_drafters, request.model_path
                ),
                chat_template_override = request.chat_template_override,
                disable_vision = request.disable_vision,
                reasoning_budget = request.reasoning_budget,
                reasoning_budget_message = request.reasoning_budget_message,
                mlx_prefill_step = request.n_ubatch,
                mlx_prefill_batch = request.n_batch,
                mlx_prompt_cache_mib = request.cache_ram,
                load_cancel_event = load_cancel_event,
                on_prior_worker_released = _release_chat_after_teardown,
                post_handoff_expected_free_gb = post_chat_handoff_expected_free_gb,
                audio_device = request.audio_device,
                n_parallel = _n_parallel,
                cache_environment = cache_environment,
                **anonymous_hf_kw,
                **speech_codec_kw,
            )
        except Exception:
            _restore_marker_if_prior_preview_still_resident()
            _restore_alias_if_failed_load_left_the_prior_model(backend, _prior_alias, _prior_active)
            if request.engine != "auto":
                # Cancelled managed startup raises; report the scoped-cancel 409.
                _raise_if_scoped_load_cancelled()
            raise

        if not success:
            _restore_marker_if_prior_preview_still_resident()
            _restore_alias_if_failed_load_left_the_prior_model(backend, _prior_alias, _prior_active)
            # Check if YAML says this model needs trust_remote_code.
            if not request.trust_remote_code:
                model_defaults = load_model_defaults(config.identifier)
                yaml_trust = model_defaults.get("inference", {}).get("trust_remote_code", False)
                if yaml_trust:
                    raise HTTPException(
                        status_code = 400,
                        detail = (
                            f"Model '{config.display_name}' requires trust_remote_code to be enabled. "
                            f"Please enable 'Trust remote code' in Chat Settings and try again."
                        ),
                    )
            raise HTTPException(
                status_code = 500,
                detail = f"Failed to load model: {model_log_label if native_grant_backed else config.display_name}",
            )

        # Same guard the GGUF branch runs above: an Images/Video acquire can land between this load's cancellation and its publish, so this load undoes itself.
        # On a clean server the owner is None, so ungated this unloads what it loaded.
        if chat_load_needs_gpu and not holds(CHAT):
            await asyncio.to_thread(backend.unload_model, config.identifier)
            # The worker's base CUDA context outlives the model unload, so kill it too.
            await asyncio.to_thread(backend._shutdown_subprocess, 5.0)
            raise HTTPException(
                status_code = 409,
                detail = (
                    "An image or video model took the GPU while this model was loading, "
                    "so the load was cancelled. Unload that model, then try again."
                ),
            )
        if replacing and not chat_load_needs_gpu:
            # Otherwise the next Images/Video acquire evicts a model that never used the GPU.
            await asyncio.to_thread(_release_chat_for_zero_vram_primary)

        # Stamped here: backend.load_model runs in the subprocess, its entry never crosses back.
        _resident_entry = backend.models.get(backend.active_model_name)
        if isinstance(_resident_entry, dict):
            _resident_entry["max_seq_length_requested"] = int(request.max_seq_length or 0)
            _resident_entry["load_in_4bit_requested"] = bool(request.load_in_4bit)
            # Persist placement so a reload doesn't land on a different GPU.
            _resident_entry["gpu_ids_requested"] = (
                list(request.gpu_ids) if request.gpu_ids else None
            )
            if mlx_chat_need is not None and _mlx_cache_bounded(
                _resident_entry, mlx_chat_need[1]["slots"]
            ):
                from core.inference.gpu_residency import mlx_worker_footprint_mib
                _resident_entry["mlx_growth"] = {
                    **mlx_chat_need[1],
                    "footprint_mib": mlx_worker_footprint_mib(backend),
                }
            elif mlx_chat_need is not None:
                # Admitted at a price the loaded cache does not keep to: settle as an unpriced load would have.
                from core.inference.gpu_arbiter import (
                    GpuBusyForAnotherAccountError,
                    MultiModelAlwaysRefusal,
                )
                from core.inference.gpu_residency import settle_unpriced_chat_beside_media
                try:
                    await asyncio.to_thread(settle_unpriced_chat_beside_media, multi_model_mode)
                except (MultiModelAlwaysRefusal, GpuBusyForAnotherAccountError) as exc:
                    await asyncio.to_thread(backend.unload_model, config.identifier)
                    await asyncio.to_thread(backend._shutdown_subprocess, 5.0)
                    if isinstance(exc, GpuBusyForAnotherAccountError):
                        raise exc.as_http_exception() from exc
                    raise

        if request._advertised_id:
            backend._openai_advertised_id = request._advertised_id
        logger.info(
            f"Loaded model: {model_log_label if native_grant_backed else config.identifier}"
        )
        _close_load_event(
            _load_event, model_log_label if native_grant_backed else config.identifier, None
        )
        # Consume the reload stash: an MLX swap's chat context is restored, anything else dropped.
        from core.inference.llama_keepwarm import note_model_loaded

        if replacing:
            await asyncio.to_thread(note_model_loaded, backend)
            account_access.publish_resident(
                "chat",
                request.model_path,
                model_log_label if native_grant_backed else config.identifier,
            )

        # Load inference configuration parameters
        inference_config = load_inference_config(config.identifier)

        # Get chat template from tokenizer
        _chat_template = None
        try:
            _model_info = backend.models.get(config.identifier, {})
            _tpl_info = _model_info.get("chat_template_info", {})
            _chat_template = _tpl_info.get("template")
        except Exception:
            pass

        # Classify reasoning/tool flags via the GGUF sniffer.
        _sf_flags, _ = _sf_rendered_features(backend, _model_info)

        # Persist trust_remote_code so a retry/rollback doesn't send false for a custom-code model.
        _requires_rc = await asyncio.to_thread(
            _resolve_loaded_trust_remote_code,
            config.identifier,
            None,
            inference_config,
            request.hf_token,
            trust_remote_code_used = bool(getattr(request, "trust_remote_code", False)),
            loaded_auto_map = _model_info.get("loaded_auto_map"),
        )
        try:
            backend.models.setdefault(config.identifier, {})["requires_trust_remote_code"] = (
                _requires_rc
            )
        except Exception:
            pass

        if replacing and chat_load_needs_gpu:
            # A GPU start that fell back to the CPU holds no VRAM, so the claim it took would evict media for nothing.
            await asyncio.to_thread(release_chat_after_cpu_fallback, backend, config.identifier)

        return LoadResponse(
            engine = request.engine,
            engine_parallelism = request.engine_parallelism,
            engine_precision = request.engine_precision,
            **_managed_engine_launch_fields(_model_info),
            gpu_ids = _model_info.get("gpu_ids"),
            requested_gpu_ids = _model_info.get("gpu_ids_requested"),
            tensor_parallel = bool(_model_info.get("tensor_parallel", False)),
            status = "loaded",
            model = model_log_label if native_grant_backed else config.identifier,
            display_name = model_log_label if native_grant_backed else config.display_name,
            is_vision = _model_info.get("is_vision", config.is_vision),
            is_lora = config.is_lora,
            is_gguf = False,
            is_local_model = config.is_local,
            # Post-load classification (mirrored from the worker) wins here.
            is_audio = _model_info.get("is_audio", config.is_audio),
            audio_type = _model_info.get("audio_type", config.audio_type),
            has_audio_input = _model_info.get("has_audio_input", config.has_audio_input),
            has_video_input = _model_info.get("has_video_input", False),
            speaks = bool(_model_info.get("speaks", False)),
            audio_family = _model_info.get("audio_family"),
            audio_options = _model_info.get("audio_options"),
            audio_workflows = _model_info.get("audio_workflows"),
            audio_reference_text = _model_info.get("audio_reference_text"),
            audio_options_by_workflow = _model_info.get("audio_options_by_workflow"),
            audio_workflow_tasks = _model_info.get("audio_workflow_tasks"),
            audio_server_task = _model_info.get("audio_server_task"),
            audio_convert = _model_info.get("audio_convert"),
            audio_convert_route = _model_info.get("audio_convert_route"),
            audio_clone = _model_info.get("audio_clone"),
            audio_required_inputs = _model_info.get("audio_required_inputs"),
            audio_request_inputs = _model_info.get("audio_request_inputs"),
            audio_device_fallback = _model_info.get("audio_device_fallback"),
            audio_music = _model_info.get("audio_music"),
            is_mlx = bool(_model_info.get("is_mlx", False)),
            mlx_kv_quant = _model_info.get("mlx_kv_quant"),
            mlx_kv_quant_requested = _model_info.get("mlx_kv_quant_requested"),
            **_unsloth_serving_fields(_model_info),
            mlx_kv_bits = _model_info.get("mlx_kv_bits"),
            mlx_kv_bits_requested = _model_info.get("mlx_kv_bits_requested"),
            mlx_kv_quant_eligibility = _model_info.get("mlx_kv_quant_eligibility"),
            mlx_kv_quant_reason = _model_info.get("mlx_kv_quant_reason"),
            mlx_kv_quant_note = _model_info.get("mlx_kv_quant_note"),
            mlx_int8_prefill = _model_info.get("mlx_int8_prefill"),
            mlx_int8_prefill_requested = _model_info.get("mlx_int8_prefill_requested"),
            mlx_int8_prefill_reason = _model_info.get("mlx_int8_prefill_reason"),
            mlx_ane_prefill = _model_info.get("mlx_ane_prefill"),
            mlx_ane_prefill_requested = _model_info.get("mlx_ane_prefill_requested"),
            mlx_ane_prefill_reason = _model_info.get("mlx_ane_prefill_reason"),
            mlx_fast_verify = _model_info.get("mlx_fast_verify"),
            mlx_fast_verify_requested = _model_info.get("mlx_fast_verify_requested"),
            mlx_fast_verify_reason = _model_info.get("mlx_fast_verify_reason"),
            mlx_offload = _model_info.get("mlx_offload"),
            memory_warning = memory_estimate._mlx_offload_warning(_model_info),
            # Requested, as /status reports it: a null override would read as
            # "using the default".
            chat_template_override = _model_info.get("chat_template_override_requested"),
            chat_template_override_reason = _model_info.get("chat_template_override_reason"),
            inference = inference_config,
            requires_trust_remote_code = _requires_rc,
            supports_reasoning = _sf_flags["supports_reasoning"],
            reasoning_style = _sf_flags["reasoning_style"],
            reasoning_effort_levels = _sf_flags.get("reasoning_effort_levels", []),
            reasoning_always_on = _sf_flags["reasoning_always_on"],
            supports_preserve_thinking = _sf_flags["supports_preserve_thinking"],
            preserve_thinking_default = _sf_flags.get("preserve_thinking_default", False),
            supports_tools = _sf_flags["supports_tools"],
            context_length = _positive_int_or_none(_model_info.get("context_length")),
            native_context_length = _positive_int_or_none(_model_info.get("native_context_length")),
            max_context_length = _positive_int_or_none(_model_info.get("max_context_length")),
            mlx_context_budget = _model_info.get("mlx_context_budget"),
            chat_template = _chat_template,
        )

    except HTTPException:
        raise
    except ValueError as e:
        redacted_msg = redact_native_paths(str(e))
        _unsupported_quantization = _unsupported_quantization_detail(
            redacted_msg, getattr(request, "engine", None)
        )
        if _unsupported_quantization is not None:
            logger.warning(
                "Unsupported quantization while loading '%s': %s",
                model_log_label,
                _unsupported_quantization,
            )
            raise HTTPException(
                status_code = 500,
                detail = _load_error_detail(e, _unsupported_quantization),
            )
        if native_grant_backed:
            logger.warning(
                "Rejected inference selection for native model %s: %s",
                model_log_label,
                redacted_msg,
            )
            raise HTTPException(status_code = 400, detail = _load_error_detail(e, redacted_msg))
        logger.warning("Rejected inference GPU selection: %s", e)
        # User-facing validation (e.g. "Invalid gpu_ids [99]"): redact paths, keep detail.
        raise HTTPException(status_code = 400, detail = _load_error_detail(e, redacted_msg))
    except GpuMemoryShortError:
        raise  # load_model_gated makes room and retries
    except MultiModelAlwaysRefusal:
        raise  # the route answers 409 with the refusal header
    except LlamaServerNotFoundError as e:
        # Missing GGUF runtime: 400 with the install message, not a generic 500.
        logger.warning("GGUF runtime missing while loading '%s': %s", model_log_label, e)
        raise HTTPException(status_code = 400, detail = str(e))
    except Exception as e:
        from core.inference.audio_cpp_failures import failure_of
        from core.inference.gpu_arbiter import DECISIONS, GpuOwnerBusyError
        from utils.transformers_version import SidecarSwapInProgress

        if (failure := failure_of(e)) is not None:
            logger.warning(
                "Load of '%s' failed (%s): %s",
                model_log_label,
                failure.code,
                redact_native_paths(str(e)),
            )
            raise HTTPException(status_code = failure.status, detail = failure.detail()) from e
        if isinstance(e, account_access.GpuBusyForAnotherAccountError):
            raise account_access.gpu_busy_error() from e
        if isinstance(e, GpuOwnerBusyError) and e.owner == DECISIONS:
            # A llama.cpp decision server loading or deciding refuses eviction until it is idle.
            raise HTTPException(
                status_code = 409,
                detail = "The Decision API is using the GPU; retry shortly.",
                headers = {"Retry-After": "5"},
            ) from e
        if isinstance(e, GpuOwnerBusyError):
            raise
        if isinstance(e, SidecarSwapInProgress):
            # Lost the spawn-time race to a sidecar install/repair: retryable 409.
            raise HTTPException(status_code = 409, detail = str(e))
        if token_rejections.refused and (is_hf_authentication_error(e) or is_token_rejection(e)):
            logger.warning("Load of '%s' failed: Hugging Face rejected the token", model_log_label)
            raise HTTPException(status_code = 400, detail = HUB_TOKEN_REJECTED_ERROR)
        # Friendlier message for models Unsloth cannot load.
        redacted_msg = redact_native_paths(str(e))
        _unsupported_quantization = _unsupported_quantization_detail(
            redacted_msg, getattr(request, "engine", None)
        )
        if _unsupported_quantization is not None:
            logger.warning(
                "Unsupported quantization while loading '%s': %s",
                model_log_label,
                _unsupported_quantization,
            )
            raise HTTPException(
                status_code = 500,
                detail = _load_error_detail(e, _unsupported_quantization),
            )
        if native_grant_backed:
            logger.error(
                "Error loading native model %s: %s",
                model_log_label,
                redacted_msg,
            )
            msg = _maybe_unsupported_message(redacted_msg)
            raise HTTPException(
                status_code = 500,
                detail = _load_error_detail(
                    e, f"Failed to load native model {model_log_label}: {msg}"
                ),
            )
        logger.error(f"Error loading model: {e}", exc_info = True)
        msg = _maybe_unsupported_message(redacted_msg)
        raise HTTPException(
            status_code = 500,
            detail = _load_error_detail(e, f"Failed to load model: {msg}"),
        )
    finally:
        gguf_load_stack.close()
        # Runs for a load that failed part way too: the bytes it pulled are cached anyway.
        if _load_fetched_bytes(
            request.model_path, _cached_before_this_load, _cache_footprint_before
        ):
            _note_load_fetched_with_a_request_token(request.model_path, request.hf_token)
        # The LoRA base, unknown until the adapter's config is on disk.
        _note_lora_base_fetched_with_a_request_token(
            request.model_path, request.hf_token, already_cached = _lora_base_before_this_load
        )
        # Catch-all: an error or cancelled load would otherwise leave the row "loading".
        api_monitor.fail_open(_load_event, "Load did not complete")


def _any_remote(targets) -> bool:
    """True unless every target is a local path. Falsy entries are skipped (no base to
    read); anything unresolvable counts as remote, since guarding a local read costs one
    memoised verdict while missing a remote one costs the retry backoff."""
    from utils.paths import is_local_path

    for target in (targets,) if isinstance(targets, str) else targets or ():
        if not target:
            continue  # no base is not an unknown base: nothing to read, nothing to guard
        try:
            if not (isinstance(target, str) and is_local_path(target)):
                return True
        except Exception:
            return True  # unresolvable: guard, since missing a remote read costs the backoff
    return False


def _offline_guarded(targets, fn, /, *args, **kwargs):
    """Runs a preflight in the forced-offline window, from a worker thread (it can block); targets = what is read, as an adapter may resolve to a remote base."""
    from contextlib import nullcontext

    # Module-level symbol: route tests patch routes.inference._hf_offline_if_unreachable.
    ctx = _hf_offline_if_unreachable() if _any_remote(targets) else nullcontext()
    with ctx:
        return fn(*args, **kwargs)


def _requires_trust_remote_code_for_model(
    model_identifier: str, hf_token: Optional[str] = None
) -> bool:
    """True if the YAML default or any raw config auto_map runs remote code; reads JSON, never imports. Must run before the consent dialog."""
    from utils.inference import load_inference_config

    try:
        if bool(load_inference_config(model_identifier).get("trust_remote_code", False)):
            return True
    except Exception:
        pass
    try:
        from utils.security.consent import _config_has_auto_map
        from utils.security import load_scan_target, security_load_subdirs

        load_subdirs = security_load_subdirs(model_identifier, hf_token)
        target, load_subdirs = load_scan_target(model_identifier, load_subdirs)
        return (
            _config_has_auto_map(
                target,
                hf_token,
                load_subdirs = load_subdirs,
            )
            is True
        )
    except Exception:
        return False


def _stored_trust_remote_code(
    model_info,
    inference_config,
    trust_remote_code_used = False,
) -> Optional[bool]:
    """Network-free part of the resolution order; None = only ``auto_map`` can answer."""
    stored = (model_info or {}).get("requires_trust_remote_code")
    if stored is not None:
        return bool(stored)
    if trust_remote_code_used or bool((inference_config or {}).get("trust_remote_code", False)):
        return True
    return None


def _auto_map_trust_remote_code(model_id, hf_token = None) -> bool:
    """Raw ``auto_map`` check; can reach the Hub, so keep it off the event loop."""
    try:
        return bool(_requires_trust_remote_code_for_model(model_id, hf_token))
    except Exception:
        return False


def _resolve_loaded_trust_remote_code(
    model_id,
    model_info,
    inference_config,
    hf_token = None,
    trust_remote_code_used = False,
    loaded_auto_map = None,
) -> bool:
    """Resolves a loaded model's TRC: stored value, value used, YAML default, then raw auto_map,
    which `loaded_auto_map` answers without the Hub when the worker read it from the loaded files."""
    known = _stored_trust_remote_code(model_info, inference_config, trust_remote_code_used)
    if known is not None:
        return known
    if loaded_auto_map is not None:
        return bool(loaded_auto_map)
    return _auto_map_trust_remote_code(model_id, hf_token)


def _requires_security_review_for_model(
    model_identifier: str, hf_token: Optional[str] = None
) -> bool:
    """Whether Hugging Face's security scan flagged unsafe files for this repo, so
    the consent dialog must open as a hard block before loading. Metadata-only;
    never downloads the flagged files. Fails open (False) on any error."""
    try:
        from utils.security import (
            evaluate_file_security,
            load_scan_target,
            security_load_subdirs,
        )

        # Normalize the `<name>/LLM` alias so subdirs resolve against the same repo.
        load_subdirs = security_load_subdirs(model_identifier, hf_token)
        target, load_subdirs = load_scan_target(model_identifier, load_subdirs)
        return evaluate_file_security(
            target,
            hf_token,
            load_subdirs = load_subdirs,
        ).blocked
    except Exception:
        return False


def _mlx_base_for_config(config) -> Optional[str]:
    from core.inference.model_ids import mlx_host_bnb_base_repo
    for candidate in (getattr(config, "identifier", None), getattr(config, "base_model", None)):
        base = mlx_host_bnb_base_repo(candidate)
        if base:
            return base
    return None


@router.post("/validate", response_model = ValidateModelResponse)
async def validate_model(
    request: ValidateModelRequest,
    fastapi_request: Request = None,
    current_subject: str = Depends(get_current_subject),
):
    """
    Lightweight validation endpoint for model identifiers.

    Checks that ModelConfig.from_identifier() can resolve model_path, but does
    NOT load model weights into GPU memory.
    """
    # Return the incoming string, not the resolved path.
    from hub.utils.host_paths import restore_inventory_handles

    if account_access.managed_account():
        request = request.model_copy(
            update = {"hf_token": account_access.account_hf_token(request.hf_token)}
        )
    if request.engine != "auto":
        request = await _managed_engine_request(request)
    native_access_deferred = _defers_access_to_native_grant(request)
    if account_access.managed_account() and not native_access_deferred:
        await asyncio.to_thread(account_access.require_model_access, request.model_path)
    request = await asyncio.to_thread(_as_ollama_manifest_request, request)
    request = await asyncio.to_thread(run_as, current_account(), _as_ollama_mlx_request, request)
    # The chat flow validates before /load; offline the remote probe would refuse the id.
    request = await asyncio.to_thread(
        _as_local_scan_folder_request, request, _owner_session(fastapi_request)
    )
    from core.inference.llama_cpp import (
        LlamaServerNotFoundError,
        _hf_offline_if_unreachable_for,
    )

    native_grant_backed = False
    model_log_label = request.model_path

    ollama_load_stack = ExitStack()
    token_rejections = ollama_load_stack.enter_context(collecting_hub_token_rejections())
    try:
        resolved_ollama_path = await _lease_ollama_model_ref(
            request,
            operation = "validate-model",
            stack = ollama_load_stack,
        )
        model_identifier, model_log_label, native_grant_backed = (
            _resolve_model_identifier_for_request(
                request,
                operation = "validate-model",
                resolved_ollama_path = resolved_ollama_path,
            )
        )
        if native_access_deferred:
            await asyncio.to_thread(account_access.require_model_access, model_identifier)

        # Same roots /load will use, or a sibling-revision projector is missed.
        _validate_companion_roots = await asyncio.to_thread(
            _path_load_companion_roots, model_identifier, native_grant_backed
        )

        # The frontend validates before loading, so this needs /load's offline guard; off-loop.
        _caller_is_owner = _owner_session(fastapi_request)

        def _resolve_config():
            with _hf_offline_if_unreachable_for(model_identifier), shared_hub_model_info():
                return ModelConfig.from_identifier(
                    model_id = model_identifier,
                    hf_token = request.hf_token,
                    gguf_variant = request.gguf_variant,
                    owner_session = _caller_is_owner,
                    # A native grant covers one directory; pass the boundary to the first drafter pass.
                    drafter_accept = _native_drafter_accept if native_grant_backed else None,
                    mmproj_accept = _native_mmproj_accept if native_grant_backed else None,
                    gguf_companion_roots = _validate_companion_roots or None,
                )

        config = await asyncio.to_thread(_resolve_config)

        if not config:
            raise HTTPException(
                status_code = 400,
                detail = f"Invalid model identifier: {model_log_label}",
            )
        if request.engine != "auto":
            # The picker unloads the resident once this passes, so /load's engine checks run here too.
            _reject_unsupported_managed_kind(request, config)
            await _managed_engine_options(request, config, request.hf_token)

        # Pass the caller's list, or a --ctx-size the load uses is missing from the estimate.
        effective_extra_args = _resolve_inherited_extra_args(
            request,
            config,
            _public_model_identifier(request.model_path, model_identifier),
            getattr(request, "llama_extra_args", None),
        )

        # Validate the caller's list BEFORE translation, as /load does.
        if config.is_gguf and effective_extra_args:
            from core.inference.llama_server_args import validate_extra_args
            try:
                validate_extra_args(effective_extra_args)
            except ValueError as exc:
                raise HTTPException(status_code = 400, detail = str(exc)) from exc
            if getattr(request, "llama_extra_args", None) is not None:
                _refuse_managed_custom_projector(
                    effective_extra_args,
                    _public_model_identifier(request.model_path, model_identifier),
                    config.identifier,
                    getattr(request, "gguf_variant", None) or getattr(config, "gguf_variant", None),
                )

        # Translate -ngl/-ts and strip as /load does, so the guard judges the same command; run after the validation above, so no refused token gets parsed.
        if getattr(request, "gpu_memory_mode", None) == "manual" and effective_extra_args:
            from core.inference.llama_server_args import (
                parse_gpu_layers_override,
                parse_tensor_split_override,
                strip_shadowing_flags,
            )

            _validate_manual_updates: dict[str, Any] = {}
            _validate_ngl_override = parse_gpu_layers_override(effective_extra_args)
            if _validate_ngl_override is not None:
                _validate_manual_updates["gpu_layers"] = _validate_ngl_override
            # Same reserialized judgement, and the same 400, as the load path above.
            _validate_resolved_layers = (
                _validate_ngl_override
                if _validate_ngl_override is not None
                else getattr(request, "gpu_layers", -1)
            )
            try:
                _validate_ts_override = parse_tensor_split_override(
                    effective_extra_args, reserialized = _validate_resolved_layers >= 0
                )
            except ValueError as exc:
                raise HTTPException(status_code = 400, detail = str(exc)) from exc
            if _validate_ts_override is not None:
                _validate_manual_updates["tensor_split"] = _validate_ts_override
            if _validate_manual_updates:
                request = request.model_copy(update = _validate_manual_updates)
            effective_extra_args = strip_shadowing_flags(
                effective_extra_args,
                strip_context = False,
                strip_cache = False,
                strip_spec = False,
                strip_template = False,
                strip_split_mode = False,
                strip_tensor_split = _should_strip_tensor_split(request),
                strip_offload = True,
            )

        # Same placement policy as /load, before the frontend unloads the current model.
        placement = await _prepare_load_placement(config, request, effective_extra_args)
        # Before the diffusion drop, or an explicit flag is ignored rather than refused.
        await memory_estimate._validate_reasoning_budget_preflight(
            config, placement.diffusion_kind, effective_extra_args, request
        )
        if placement.diffusion_kind is True and effective_extra_args:
            # Same drop as /load: the diffusion runner appends none of these; decide only after placement, or a ctx-size estimate approves a load it never gets.
            logger.info(
                "Ignoring %d extra llama-server arg(s) for %s: the diffusion runner takes none.",
                len(effective_extra_args),
                model_log_label,
            )
            effective_extra_args = []
        if config.is_gguf and effective_extra_args:
            # Same checks as /load: the picker unloads on a successful validate. Only the floor here.
            from core.inference.llama_server_args import check_batch_floor
            _requested_slots = _resolve_parallel_slots(request, fastapi_request)
            try:
                check_batch_floor(
                    effective_extra_args,
                    _effective_parallel_slots(
                        _requested_slots,
                        diffusion_kind = placement.diffusion_kind,
                    ),
                )
            except ValueError as exc:
                # The same embedding clamp /load allows for.
                if not await memory_estimate._batch_floor_survives_embedding_clamp(
                    config,
                    effective_extra_args,
                    _requested_slots,
                    request,
                    diffusion_kind = placement.diffusion_kind,
                ):
                    raise HTTPException(status_code = 400, detail = str(exc)) from exc
        effective_load_in_4bit = memory_estimate._effective_load_in_4bit(
            config, request.load_in_4bit
        )
        placement = await _preflight_native_audio_placement(config, request, placement)

        # Cover [adapter, base]: either repo can ship auto_map code or a poisoned pickle.
        from core.inference.native_audio import native_audio_security_targets

        security_targets = native_audio_security_targets(
            config.identifier, getattr(config, "audio_type", None), request.hf_token
        )
        try:
            from utils.models.model_config import get_base_model_from_lora_identifier

            # Resolve a LOCAL or REMOTE adapter's base so its code/weights are reviewed too.
            _base = await asyncio.to_thread(
                _offline_guarded,
                model_identifier,
                get_base_model_from_lora_identifier,
                model_identifier,
                request.hf_token,
            )
            if _base:
                security_targets.append(_base)
        except Exception:
            pass
        security_targets = list(dict.fromkeys(security_targets))

        is_gguf = getattr(config, "is_gguf", False)
        # Never fails validation; runs before the training guard so an upgrade sizes as 16-bit.
        transformers_upgrade: Optional[TransformersUpgradeInfo] = None
        if not is_gguf:
            from utils.transformers_latest import check_upgrade_for_model

            # Cover [adapter, base]: the worker activates transformers for the base model.
            for _target in security_targets:
                _upgrade = await asyncio.to_thread(
                    _offline_guarded,
                    _target,
                    check_upgrade_for_model,
                    _target,
                    request.hf_token,
                )
                if _upgrade is not None:
                    transformers_upgrade = TransformersUpgradeInfo(**_upgrade)
                    break

        # Computed before the 16-bit flip: a remote-code fallback still loads 4-bit.
        requires_trust_remote_code = False
        if not is_gguf:
            # Reads raw config/tokenizer JSON, so guarded and off-loop like the rest.
            requires_trust_remote_code = await asyncio.to_thread(
                _offline_guarded,
                security_targets,
                lambda: any(
                    _requires_trust_remote_code_for_model(_t, request.hf_token)
                    for _t in security_targets
                ),
            )

        # Mirror /load's latest-sidecar 16-bit flip: an active sidecar forces 16-bit; an offered upgrade
        # only without a custom-code (auto_map) fallback, which still loads 4-bit.
        if effective_load_in_4bit and not is_gguf:
            from utils.transformers_version import latest_tier_active_for
            _install_only_upgrade = (
                transformers_upgrade is not None
                and transformers_upgrade.installable
                and not requires_trust_remote_code
            )
            if _install_only_upgrade or await asyncio.to_thread(
                _offline_guarded,
                (model_identifier, config.identifier, getattr(config, "base_model", None)),
                latest_tier_active_for,
                config.identifier,
                request.hf_token,
            ):
                effective_load_in_4bit = False
        # A metadata-only probe allocates no VRAM, so skip the training guard; /load guards again.
        if not (request.include_context_length or request.include_chat_template):
            # Off-loop and guarded: the guard does sync nvidia-smi / HF work.
            await asyncio.to_thread(
                _offline_guarded,
                (model_identifier, config.identifier, getattr(config, "base_model", None)),
                _guard_chat_load_against_training,
                config,
                request,
                load_in_4bit = effective_load_in_4bit,
                placement = placement,
                llama_extra_args = effective_extra_args,
                n_parallel = _resolve_parallel_slots(request, fastapi_request),
            )

        # GGUF loads ignore auto_map/pickles, so the security preflight is non-GGUF only.
        requires_security_review = False
        if not is_gguf:
            # Network timeouts (10s, 20s): needs the same offline window and worker thread as the preflights above.
            requires_security_review = await asyncio.to_thread(
                _offline_guarded,
                security_targets,
                lambda: any(
                    _requires_security_review_for_model(_t, request.hf_token)
                    for _t in security_targets
                ),
            )
        # Staged header dims let the context, GPU-layers and --n-cpu-moe sliders size before load.
        context_length: Optional[int] = None
        layer_count: Optional[int] = None
        moe_layer_count: Optional[int] = None
        chat_template: Optional[str] = None
        # Both header probes read the same local GGUF, so resolve it once.
        if (request.include_context_length or request.include_chat_template) and is_gguf:
            from hub.utils.gguf import resolve_local_gguf_path
            from picker.schemas import MAX_CHAT_TEMPLATE_BYTES
            from utils.models.gguf_metadata import (
                read_gguf_chat_template,
                read_gguf_staged_dims,
            )

            # Best-effort: a header-read failure must never fail validation.
            try:
                if native_grant_backed:
                    # model_identifier is the resolved canonical .gguf path.
                    local_gguf = model_identifier
                else:
                    # gguf_file is None for HF repos, which fall back to the HF-cache lookup.
                    local_gguf = config.gguf_file or resolve_local_gguf_path(
                        model_identifier, request.gguf_variant
                    )
                if local_gguf:
                    if request.include_context_length:
                        # Header walk reads tokenizer arrays (tens of ms); keep it off the event loop.
                        dims = await asyncio.to_thread(read_gguf_staged_dims, local_gguf)
                        if dims:
                            context_length = dims["context_length"]
                            layer_count = dims["layer_count"]
                            moe_layer_count = dims["moe_layer_count"]
                    if request.include_chat_template:
                        # Only the leased GGUF's embedded template: the grant covers this path, not siblings.
                        raw_template = await asyncio.to_thread(read_gguf_chat_template, local_gguf)
                        if (
                            raw_template is not None
                            and len(raw_template.encode("utf-8")) <= MAX_CHAT_TEMPLATE_BYTES
                        ):
                            chat_template = raw_template
            except Exception as e:
                logger.debug("Header probe failed for %s: %s", model_log_label, e)

        managed_engine_offer = None
        if request.engine == "auto" and not is_gguf:
            managed_engine_offer = await asyncio.to_thread(
                _offline_guarded,
                (model_identifier, config.identifier, getattr(config, "base_model", None)),
                _managed_engine_offer_for,
                config,
                request.hf_token,
            )

        return restore_inventory_handles(
            ValidateModelResponse(
                valid = True,
                message = " ".join(
                    ["Model identifier is valid."] + _hub_access_warnings(token_rejections)
                ),
                identifier = model_log_label if native_grant_backed else config.identifier,
                resident = await asyncio.to_thread(
                    _validated_target_is_resident,
                    request,
                    model_identifier = model_identifier,
                    config = config,
                    is_gguf = is_gguf,
                    native_grant_backed = native_grant_backed,
                ),
                display_name = model_log_label
                if native_grant_backed
                else getattr(config, "display_name", config.identifier),
                is_gguf = is_gguf,
                is_diffusion = is_gguf and placement.diffusion_kind is True,
                # An unavailable header is inconclusive, not proof of an ordinary GGUF.
                diffusion_unknown = is_gguf and placement.diffusion_kind is None,
                is_lora = getattr(config, "is_lora", False),
                is_vision = getattr(config, "is_vision", False),
                requires_trust_remote_code = requires_trust_remote_code,
                requires_security_review = requires_security_review,
                context_length = context_length,
                layer_count = layer_count,
                moe_layer_count = moe_layer_count,
                chat_template = chat_template,
                requires_transformers_upgrade = transformers_upgrade is not None,
                transformers_upgrade = transformers_upgrade,
                mlx_loads_base_model = await asyncio.to_thread(_mlx_base_for_config, config),
                managed_engine_offer = managed_engine_offer,
            )
        )

    except HTTPException as http_error:
        # The `model_log_label` in the detail is the RESOLVED path.
        raise _handle_restored_http_exception(http_error) from http_error
    except LlamaServerNotFoundError as e:
        # Missing GGUF runtime: 400 with the install message, not a generic "Invalid model".
        logger.warning("GGUF runtime missing while validating '%s': %s", request.model_path, e)
        raise HTTPException(status_code = 400, detail = restore_inventory_handles(str(e)))
    except Exception as e:
        # Restored here rather than at each raise below: every branch quotes this string.
        redacted_msg = restore_inventory_handles(redact_native_paths(str(e)))
        if token_rejections.refused and (is_hf_authentication_error(e) or is_token_rejection(e)):
            raise HTTPException(status_code = 400, detail = HUB_TOKEN_REJECTED_ERROR)
        if is_hf_authentication_error(e):
            raise HTTPException(
                status_code = 400,
                detail = (
                    "Hugging Face authentication failed. Check or clear the token "
                    "in Settings, and confirm access to this gated repository."
                ),
            )
        if _raised_repository_not_found(e):
            # The Hub answers alike for a missing repo and a private one, so the message names both.
            raise HTTPException(
                status_code = 400,
                detail = (
                    f"'{model_log_label}' was not found on Hugging Face, or it is private. "
                    "Check the name, or add a token with access to it in Settings."
                ),
            )
        _unsupported_quantization = _unsupported_quantization_detail(
            redacted_msg, getattr(request, "engine", None)
        )
        if _unsupported_quantization is not None:
            logger.warning(
                "Unsupported quantization while validating '%s': %s",
                model_log_label,
                _unsupported_quantization,
            )
            raise HTTPException(
                status_code = 400,
                detail = _unsupported_quantization,
            )
        if native_grant_backed:
            logger.error(
                "Error validating native model %s: %s",
                model_log_label,
                redacted_msg,
            )
            msg = _maybe_unsupported_message(redacted_msg)
            raise HTTPException(
                status_code = 400,
                detail = f"Invalid native model {model_log_label}: {msg}",
            )
        logger.error(
            f"Error validating model identifier '{request.model_path}': {e}",
            exc_info = True,
        )
        # Surface actionable RuntimeError/ValueError messages (path-redacted); keep others generic.
        if isinstance(e, (RuntimeError, ValueError)):
            msg = redacted_msg.strip()
            if msg:
                msg = _maybe_unsupported_message(msg)
                raise HTTPException(
                    status_code = 400,
                    detail = msg,
                )
        raise HTTPException(
            status_code = 400,
            detail = "Invalid model",
        )

    finally:
        ollama_load_stack.close()


def _raised_repository_not_found(error: BaseException) -> bool:
    seen: set[int] = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ == "RepositoryNotFoundError":
            return True
        if isinstance(current, (ValueError, RuntimeError)):
            return False
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    return False


def _upgrade_check_config_target(request: TransformersUpgradeCheckRequest) -> str:
    """The config.json to read, as the remote-code scan does (a pinned snapshot wins); falls back to the identifier and never raises."""
    from utils.paths import is_local_path, normalize_path

    model_name = request.model_name
    try:
        if is_local_path(model_name):
            normalized = normalize_path(model_name)
            try:
                return str(Path(normalized).expanduser().resolve(strict = False))
            except (OSError, RuntimeError, ValueError):
                return normalized
        snapshot_path = (request.model_snapshot_path or "").strip()
        if snapshot_path:
            from routes.models import _model_config_inspection_target
            return _model_config_inspection_target(
                (request.model_snapshot_repo_id or "").strip() or model_name,
                True,
                normalize_path(snapshot_path),
            )
        local_path = (request.model_local_path or "").strip()
        if request.prefer_local_cache:
            # A null cachePath is a valid cached selection; _resolve_model_snapshot searches all roots.
            from utils.models.model_snapshot import _resolve_model_snapshot
            return (
                _resolve_model_snapshot(
                    model_name, normalize_path(local_path) if local_path else None
                )
                or model_name
            )
    except Exception as exc:
        logger.debug("Cache pin resolution failed for '%s': %s", model_name, exc)
    return model_name


def _install_breaks_exact_resume(run_id: str) -> bool:
    """Ganjalf has no training runs to resume."""
    return False


# studio_router only: an Unsloth preflight, kept off the OpenAI-compatible /v1 mount.
@studio_router.post("/transformers-upgrade-check", response_model = TransformersUpgradeCheckResponse)
async def check_transformers_upgrade_route(
    request: TransformersUpgradeCheckRequest, current_subject: str = Depends(get_current_subject)
):
    """
    Does loading this model need a newer transformers than any installed overlay?

    /validate answers this for a chat load, but only as one field of a check that also
    resolves a ModelConfig, picks a GPU placement and runs the coexistence guard, none of
    which apply to a training start and several of which refuse while a run is active. So
    training asks on its own here, before spawning a worker that would otherwise die at
    model load with an unrecognized-architecture error the user cannot act on.

    Answers the same way /validate does: check_upgrade_for_model across [adapter, base],
    inside the same forced-offline window, on a worker thread. Also reports whether the
    run would load 16-bit instead of bnb 4-bit, which is what the latest sidecar means
    for training. Never raises: an unreadable model reports "no upgrade needed" and the
    caller proceeds exactly as it did before.
    """
    from utils.transformers_version import latest_tier_active_for

    if account_access.managed_account():
        for ref in (
            request.model_name,
            request.model_local_path,
            request.model_snapshot_path,
            request.model_snapshot_repo_id,
        ):
            if isinstance(ref, str) and ref:
                await asyncio.to_thread(account_access.require_model_access, ref)
        # None reads as ambient-authorized downstream and keeps the hub-cache fallback open.
        request = request.model_copy(
            update = {"hf_token": account_access.account_hf_token(request.hf_token)}
        )
    model_name = request.model_name
    # Inspect what the load will open, not what the identifier resolves to today.
    load_target = await asyncio.to_thread(_upgrade_check_config_target, request)
    targets = [load_target]
    try:
        from utils.models.model_config import get_base_model_from_lora_identifier

        # Worker activates transformers for the BASE model; resolve it from the load target, not the identifier, since a repo may have repointed its base.
        base = await asyncio.to_thread(
            _offline_guarded,
            load_target,
            get_base_model_from_lora_identifier,
            load_target,
            request.hf_token,
        )
        if base:
            targets.append(base)
    except Exception:
        pass
    targets = list(dict.fromkeys(targets))

    transformers_upgrade: Optional[TransformersUpgradeInfo] = None
    try:
        from utils.transformers_latest import check_upgrade_for_model
        for target in targets:
            upgrade = await asyncio.to_thread(
                _offline_guarded,
                target,
                check_upgrade_for_model,
                target,
                request.hf_token,
            )
            if upgrade is not None:
                transformers_upgrade = TransformersUpgradeInfo(**upgrade)
                break
    except Exception as exc:
        logger.debug("Transformers upgrade check failed for '%s': %s", model_name, exc)

    requires_trust_remote_code = False
    try:
        requires_trust_remote_code = await asyncio.to_thread(
            _offline_guarded,
            targets,
            lambda: any(
                _requires_trust_remote_code_for_model(target, request.hf_token)
                for target in targets
            ),
        )
    except Exception as exc:
        logger.debug("Custom-code check failed for '%s': %s", model_name, exc)

    latest_tier_active = False
    try:
        latest_tier_active = await asyncio.to_thread(
            _offline_guarded,
            # latest_tier_active_for resolves a remote adapter's base itself, so fetch it too.
            tuple(targets),
            latest_tier_active_for,
            load_target,
            request.hf_token,
        )
    except Exception as exc:
        logger.debug("Latest-tier check failed for '%s': %s", model_name, exc)

    # Only install-only upgrades or active sidecars force 16-bit; offered ones do not (bnb 4-bit feeds unvalidated paths for new architectures).
    install_only_upgrade = bool(
        transformers_upgrade is not None
        and transformers_upgrade.installable
        and not requires_trust_remote_code
    )
    # Already on the sidecar: the install does not strand the checkpoint; resume is refused regardless.
    install_breaks_exact_resume = False
    if request.resume_run_id and not latest_tier_active:
        install_breaks_exact_resume = await asyncio.to_thread(
            _install_breaks_exact_resume, request.resume_run_id
        )
    from hub.utils.host_paths import restore_inventory_handles

    return TransformersUpgradeCheckResponse(
        model_name = restore_inventory_handles(model_name),
        requires_transformers_upgrade = transformers_upgrade is not None,
        transformers_upgrade = transformers_upgrade,
        # Already booleans; bool() here would trip the GGUF consistency guard's raw-YAML check.
        requires_trust_remote_code = requires_trust_remote_code,
        latest_tier_active = latest_tier_active,
        forces_16bit = latest_tier_active or install_only_upgrade,
        install_breaks_exact_resume = install_breaks_exact_resume,
    )


@studio_router.post(
    "/install-latest-transformers",
    response_model = InstallLatestTransformersResponse,
    dependencies = [Depends(get_current_subject), Depends(auth_policy.require_owner)],
)
async def install_latest_transformers_route(
    request: InstallLatestTransformersRequest, current_subject: str = Depends(get_current_subject)
):
    """
    Consented install of the latest transformers release into the persistent
    .venv_t5_latest sidecar.

    Called after the user confirms the transformers-upgrade dialog raised by /validate
    (requires_transformers_upgrade). The requested version must match the current latest
    PyPI release, or transformers main when only main ships the architecture (both
    re-verified server-side); the sidecar then participates in routing on
    this and every future start. A pip install runs off-loop, so this can take a minute.
    """
    from utils.transformers_latest import install_latest_transformers
    from utils.transformers_version import end_sidecar_swap, try_begin_sidecar_swap

    # Reserve the swap FIRST, before any await: training/export starts check this reservation,
    # and a live worker would lazy-import from the swapped .venv_t5_latest.
    if not try_begin_sidecar_swap():
        raise HTTPException(
            status_code = 409,
            detail = "A transformers installation is already in progress.",
        )
    # Owns the reservation until the installer thread takes over; release on early exit.
    owns_reservation = True
    try:
        from core.export import get_export_backend

        _export = get_export_backend()
        if _export.is_export_active():
            raise HTTPException(
                status_code = 409,
                detail = (
                    "An export is running. Wait for it to finish before "
                    "installing a new transformers version."
                ),
            )
        # Swap cleanup would tear down a loaded export checkpoint with no rollback; require unload.
        if getattr(_export, "current_checkpoint", None):
            raise HTTPException(
                status_code = 409,
                detail = (
                    "An export checkpoint is loaded. Unload it from the Export "
                    "page before installing a new transformers version."
                ),
            )
        # In-flight streams already passed the middleware; the swap's unload would kill them.
        from core.inference.llama_keepwarm import (
            inference_lifecycle_gate,
            model_load_gate,
            note_model_unloaded,
            other_inference_request_count,
        )

        # A confirmed swap skips only this fast path; the gate recheck still applies to everyone.
        if (
            not request.force_cancel_active
            and other_inference_request_count(current_request_counted = False, include_pending = False)
            > 0
        ):
            raise HTTPException(
                status_code = 409,
                detail = (
                    "Another inference request is in progress. Wait for it to "
                    "finish before installing a new transformers version."
                ),
            )

        # Hold the /load lifecycle gate during the swap; teardown runs only after the staged install
        # succeeds. GGUF stays loaded (llama-server never imports transformers).
        backend = await asyncio.to_thread(get_inference_backend)
        export_backend = get_export_backend()

        unloaded_chat = {"v": False}

        def _unload_before_swap() -> None:
            # Export teardown FIRST so its failure aborts while chat is loaded; judge by worker liveness.
            export_backend.cleanup_memory()
            export_alive = getattr(export_backend, "is_worker_alive", None)
            if callable(export_alive) and export_alive():
                raise RuntimeError("Export worker still alive before the transformers swap")
            active = getattr(backend, "active_model_name", None)
            if active:
                if not backend.unload_model(active):
                    # A failed unload still clears orchestrator state, so report it for client rollback.
                    if getattr(backend, "active_model_name", None) != active:
                        unloaded_chat["v"] = True
                        note_model_unloaded()
                    raise RuntimeError(f"Could not unload '{active}' before the transformers swap")
                note_model_unloaded()
                unloaded_chat["v"] = True
                logger.info(
                    "Unloaded '%s' before swapping in transformers %s",
                    active,
                    request.version,
                )
            # A failed load can leave a live worker holding sidecar modules (blocks rename on Windows).
            worker_alive = getattr(backend, "is_worker_alive", None)
            if callable(worker_alive) and worker_alive():
                # _shutdown_subprocess keeps the handle if the worker survives SIGKILL; check both results.
                stopped = backend._shutdown_subprocess()
                if not stopped or worker_alive():
                    raise RuntimeError("Inference worker still alive before the transformers swap")
            model_slots.stop_orchestrator_workers()

        def _run_install() -> dict:
            # Release in the thread, not the route, so cancellation keeps the reservation held.
            try:
                return install_latest_transformers(request.version, _unload_before_swap, True)
            finally:
                end_sidecar_swap()

        # Snapshot before the gate wait: a /load may finish meanwhile; generation catches reloads.
        active_before_gate = (
            getattr(backend, "active_model_name", None),
            getattr(backend, "load_generation", 0),
        )

        async def _gated_install() -> dict:
            # Held by THIS task: a cancelled POST unwinding `async with` would drop /load's guard.
            async with model_load_gate(), inference_lifecycle_gate():
                _active_now = (
                    getattr(backend, "active_model_name", None),
                    getattr(backend, "load_generation", 0),
                )
                if _active_now != active_before_gate:
                    end_sidecar_swap()
                    raise HTTPException(
                        status_code = 409,
                        detail = (
                            "A model load completed while the install was waiting. "
                            "Retry the install."
                        ),
                    )
                # Deliberately LAST: cancel only once nothing can still reject the install (/load's rule).
                if request.force_cancel_active:
                    await _cancel_and_drain_for_sidecar_swap()
                # Recheck under the gate: new streams bump their count while holding it.
                if (
                    other_inference_request_count(
                        current_request_counted = False, include_pending = False
                    )
                    > 0
                ):
                    end_sidecar_swap()
                    raise HTTPException(
                        status_code = 409,
                        detail = (
                            "Another inference request is in progress. Wait for "
                            "it to finish before installing a new transformers "
                            "version."
                        ),
                    )
                return await asyncio.to_thread(_run_install)

        install_task = asyncio.ensure_future(_gated_install())
        owns_reservation = False
        # shield: the installer runs to completion even if the request is cancelled.
        result = await asyncio.shield(install_task)
    finally:
        if owns_reservation:
            end_sidecar_swap()
    if not result["success"]:
        if result.get("latest_version") or result.get("latest_main_version"):
            # Structured failure so the dialog can update to the newer release
            # and offer a retry that can actually succeed.
            return InstallLatestTransformersResponse(**result, model_unloaded = unloaded_chat["v"])
        if unloaded_chat["v"]:
            # Chat model already gone; structured failure lets the client restore its state.
            return InstallLatestTransformersResponse(**result, model_unloaded = True)
        raise HTTPException(status_code = 400, detail = result["message"])
    return InstallLatestTransformersResponse(**result, model_unloaded = unloaded_chat["v"])


# Short TTL: cached config goes stale when a download finishes mid-panel.
_ESTIMATE_CONFIG_TTL_SECONDS = 30.0
_ESTIMATE_CONFIG_CACHE_MAX = 8
_estimate_config_cache: "dict[tuple, tuple[float, Any]]" = {}


def _cached_estimate_config(
    model_identifier: str,
    gguf_variant: Optional[str],
    hf_token: Optional[str],
    native_grant_backed: bool,
):
    """Briefly caches ModelConfig.from_identifier; failures are not cached, as a download may be pending."""
    key = (
        model_identifier,
        gguf_variant,
        native_grant_backed,
        # Same reason as the file cache: a gated repo resolves per token.
        memory_estimate._estimate_token_fingerprint(hf_token),
    )
    now = time.monotonic()
    hit = _estimate_config_cache.get(key)
    if hit is not None and now - hit[0] < _ESTIMATE_CONFIG_TTL_SECONDS:
        return hit[1]
    if not memory_estimate._estimate_target_is_on_this_disk(model_identifier):
        # Must run before from_identifier, which hits the Hub and writes cache for remote ids.
        # Not cached: an absent repo usually means a download is in flight.
        return memory_estimate._ESTIMATE_NOT_ON_DISK
    from core.inference.llama_cpp import _hf_offline_if_unreachable_for

    # Same roots /load will use: a sibling-revision head or projector is weight it maps.
    _estimate_companion_roots = _path_load_companion_roots(model_identifier, native_grant_backed)

    def _resolve():
        return ModelConfig.from_identifier(
            model_id = model_identifier,
            hf_token = hf_token,
            gguf_variant = gguf_variant,
            drafter_accept = _native_drafter_accept if native_grant_backed else None,
            mmproj_accept = _native_mmproj_accept if native_grant_backed else None,
            gguf_companion_roots = _estimate_companion_roots or None,
        )

    # Offline FIRST: repo is on disk, so avoid Hub round trips per tick; the reachable retry stays as fallback, since a slow right answer beats a blank row.
    config = None
    try:
        from utils.utils import force_hf_offline
        with force_hf_offline():
            config = _resolve()
    except Exception as exc:
        logger.debug(
            "Offline resolve of %s did not answer, retrying online: %s", model_identifier, exc
        )
    # Skip the network retry when the fail-open gate could not answer: route promises no downloads.
    if (
        config is None
        and memory_estimate._estimate_disk_residency(model_identifier)
        != memory_estimate._ESTIMATE_DISK_UNKNOWN
    ):
        try:
            with _hf_offline_if_unreachable_for(model_identifier):
                config = _resolve()
        except Exception as exc:
            logger.debug("Memory estimate could not resolve %s: %s", model_identifier, exc)
            return None
    if config is None:
        return None
    # Same lock, same reason as the files cache: see the note at its eviction.
    with memory_estimate._ESTIMATE_CACHE_LOCK:
        if len(_estimate_config_cache) >= _ESTIMATE_CONFIG_CACHE_MAX:
            # Oldest first; the panel works one model at a time, so this is housekeeping.
            oldest = min(_estimate_config_cache, key = lambda k: _estimate_config_cache[k][0])
            _estimate_config_cache.pop(oldest, None)
        # Stamp after the slow part, or slow repos are inserted already expired.
        _estimate_config_cache[key] = (time.monotonic(), config)
    return config


async def _mlx_prefill_option_availability(request, response, checkpoint_status):
    """`response` for an MLX prefill option that `checkpoint_status(model_dir)` judges from the
    downloaded checkpoint, without loading it."""
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_model_access, request.model_path)
    if is_ollama_manifest_ref(request.model_path):
        return response(available = False, reason = "unsupported_model")

    def _check():
        if not memory_estimate._mlx_estimate_available():
            return response(available = False, reason = "unsupported_model")
        config = _cached_estimate_config(request.model_path, None, request.hf_token, False)
        if config is memory_estimate._ESTIMATE_NOT_ON_DISK:
            return response(available = False, reason = "not_downloaded")
        from core.inference.native_audio import is_native_audio_model

        if (
            config is None
            or getattr(config, "is_gguf", False)
            or getattr(config, "is_lora", False)
            or is_native_audio_model(request.model_path)
        ):
            return response(available = False, reason = "unsupported_model")
        model_dir = memory_estimate._local_mlx_model_dir(config)
        if not model_dir:
            return response(available = False, reason = "not_downloaded")
        available, reason = checkpoint_status(model_dir)
        return response(available = available, reason = reason or None)

    return await asyncio.to_thread(_check)


@router.post("/int8-prefill-availability", response_model = Int8PrefillAvailabilityResponse)
async def int8_prefill_availability(
    request: Int8PrefillAvailabilityRequest, current_subject: str = Depends(get_current_subject)
):
    """Whether MLX int8 prefill would apply to this model, judged from its downloaded checkpoint
    without loading it. The first answer on a new macOS or MLX version builds the kernels once."""
    from core.inference.mlx_inference import mlx_int8_prefill_checkpoint_status
    return await _mlx_prefill_option_availability(
        request, Int8PrefillAvailabilityResponse, mlx_int8_prefill_checkpoint_status
    )


@router.post("/ane-prefill-availability", response_model = AnePrefillAvailabilityResponse)
async def ane_prefill_availability(
    request: AnePrefillAvailabilityRequest, current_subject: str = Depends(get_current_subject)
):
    """Whether MLX Neural Engine prefill could apply to this model, judged from its downloaded
    checkpoint without loading it; calibration and free memory still decide at load."""
    from core.inference.mlx_inference import mlx_ane_prefill_checkpoint_status
    return await _mlx_prefill_option_availability(
        request, AnePrefillAvailabilityResponse, mlx_ane_prefill_checkpoint_status
    )


@router.post("/fast-verify-availability", response_model = FastVerifyAvailabilityResponse)
async def fast_verify_availability(
    request: FastVerifyAvailabilityRequest, current_subject: str = Depends(get_current_subject)
):
    """Whether MLX Fast Verify could apply to this model, judged from its downloaded checkpoint
    without loading it; whether a drafter attaches still decides at load."""
    from core.inference.mlx_inference import mlx_fast_verify_checkpoint_status
    return await _mlx_prefill_option_availability(
        request, FastVerifyAvailabilityResponse, mlx_fast_verify_checkpoint_status
    )


@router.post("/estimate-memory", response_model = EstimateMemoryResponse)
async def estimate_memory(
    request: EstimateMemoryRequest,
    fastapi_request: Request = None,
    current_subject: str = Depends(get_current_subject),
):
    """Price a prospective load from its metadata, before the load allocates anything.

    Reads GGUF metadata and file sizes -- or, for an MLX repo, safetensors headers and the
    shapes of an architecture built and never evaluated -- so it is safe to call on every
    settings change: no model is loaded, no tensor data is read, nothing is downloaded.

    The arithmetic is the loader's own KV, compute-buffer and companion sizing. Weights
    times a constant is fine until the KV cache stops being a rounding error: at 262k
    tokens the cache can outweigh the weights. Where the metadata cannot supply the dims
    this answers ``kv_estimable = false`` rather than quoting an assumed total.
    """
    native_access_deferred = _defers_access_to_native_grant(request)
    if account_access.managed_account() and not native_access_deferred:
        await asyncio.to_thread(account_access.require_model_access, request.model_path)
    await _require_drafter_access(request)
    from core.inference.llama_cpp import _args_place_tensors_on_cpu
    from core.inference.llama_server_args import (
        _effective_tensor_parallel,
        strip_split_mode_only,
    )

    # Sizing reads the files those flags name, so a path the load would refuse is not sized either.
    try:
        _refuse_managed_custom_projector(
            request.llama_extra_args, request.model_path, None, request.gguf_variant
        )
    except HTTPException:
        return EstimateMemoryResponse(available = False, reason = "unsizable")
    if is_ollama_manifest_ref(request.model_path):
        # Resolving one writes a .gguf link to disk; that belongs to the load path.
        return EstimateMemoryResponse(available = False, reason = "unsupported_source")
    try:
        model_identifier, _model_log_label, native_grant_backed = (
            # "validate-model": leases verify against their signed op; estimate-memory cannot be minted.
            _resolve_model_identifier_for_request(request, operation = "validate-model")
        )
    except HTTPException:
        # An expired lease is not worth a red error under a settings panel.
        return EstimateMemoryResponse(available = False, reason = "unsupported_source")
    if native_access_deferred:
        await asyncio.to_thread(account_access.require_model_access, model_identifier)

    # Blank slots means the server default (4), as /load resolves it. The clamp runs in the worker:
    # it may run `llama-server --help` (10s timeout) and must not stall the loop.
    requested_slots = _resolve_parallel_slots(request, fastapi_request)

    def _estimate() -> EstimateMemoryResponse:
        config = _cached_estimate_config(
            model_identifier,
            request.gguf_variant,
            request.hf_token,
            native_grant_backed,
        )
        if config is memory_estimate._ESTIMATE_NOT_ON_DISK:
            return EstimateMemoryResponse(available = False, reason = "not_downloaded")
        if config is None:
            return EstimateMemoryResponse(available = False, reason = "unsizable")
        if not getattr(config, "is_gguf", False):
            reason, mlx = memory_estimate._mlx_load_estimate(request, config, model_identifier)
            if mlx is None:
                return EstimateMemoryResponse(available = False, reason = reason)
            return EstimateMemoryResponse(
                **project_estimate_memory_response(
                    build_memory_estimate(
                        dataclasses.replace(mlx.breakdown, offloadable = mlx.offloadable),
                        quant_file_bytes = 0,
                        context_fitted = mlx.fitted_ctx,
                    )
                )
            )
        gguf_path = memory_estimate._local_gguf_main_path(config)
        if not gguf_path:
            return EstimateMemoryResponse(available = False, reason = "not_downloaded")
        resolved_slots = _effective_parallel_slots(
            requested_slots,
            diffusion_kind = False,
        )
        # Price the files on this disk, not the repository they came from.
        config = memory_estimate._localized_estimate_config(config, gguf_path)

        # A CPU-only launch drops the split flags, so a pin charges no per-device buffers.
        pinned_gpu_ids = (
            None
            if memory_estimate._gguf_offloaded_layer_fraction(
                request.gpu_memory_mode,
                request.gpu_layers,
                None,
                request.llama_extra_args,
                device_pin_governs = bool(request.selected_gpu_ids),
            )
            == 0.0
            else request.selected_gpu_ids or None
        )
        # Resolved as the breakdown does: extras --split-mode wins, Manual fixed layers drop tensor.
        tensor_split = (
            _effective_tensor_parallel(request.llama_extra_args, bool(request.tensor_parallel))
            and memory_estimate._tensor_split_possible(request.selected_gpu_ids or None)
            and memory_estimate._manual_keeps_tensor_split(
                request.gpu_memory_mode,
                request.gpu_layers,
                request.llama_extra_args,
            )
        )
        # The probed inventory is the pool: a Vulkan build's _effective_gpu_count sees none of it.
        device_count = memory_estimate._guard_device_count(
            pinned_gpu_ids,
            memory_estimate._cached_inference_devices(),
            tensor_parallel = tensor_split,
        )
        price = functools.partial(
            memory_estimate._gguf_memory_breakdown,
            config,
            gguf_path,
            hf_token = request.hf_token,
            llama_extra_args = request.llama_extra_args,
            speculative_type = request.speculative_type,
            n_parallel = resolved_slots,
            cache_type_kv = request.cache_type_kv,
            tensor_parallel = bool(request.tensor_parallel),
            n_batch = request.n_batch,
            n_ubatch = request.n_ubatch,
            ctx_checkpoints = request.ctx_checkpoints,
            n_devices = device_count,
            disable_vision = bool(request.disable_vision),
            gpu_memory_mode = request.gpu_memory_mode,
            gpu_layers = request.gpu_layers,
            spec_draft_n_max = request.spec_draft_n_max,
            spec_draft_cache_type = request.spec_draft_cache_type,
            tensor_split_possible = memory_estimate._tensor_split_possible(
                request.selected_gpu_ids or None
            ),
            # A pin names the cards; the launch strips conflicting device flags.
            device_pin_governs = bool(request.selected_gpu_ids),
            selected_gpu_ids = pinned_gpu_ids,
        )
        breakdown = price(n_ctx = request.n_ctx or 0)
        if breakdown is None:
            return EstimateMemoryResponse(available = False, reason = "unsizable")
        context_floor = memory_estimate._estimate_context_floor(
            request.n_ctx,
            request.llama_extra_args,
            request.gpu_memory_mode,
            request.gpu_layers,
            breakdown,
        )
        floor = None
        if context_floor is not None and breakdown.n_ctx > context_floor.ctx:
            floor = price(n_ctx = context_floor.ctx)
            # Tensor launch can fall back to layer split, replicating compute buffers: take the larger.
            if floor is not None and tensor_split:
                layer = price(
                    n_ctx = context_floor.ctx,
                    tensor_parallel = False,
                    # As tensor_fallback.py relaunches.
                    llama_extra_args = [
                        *(strip_split_mode_only(request.llama_extra_args) or []),
                        "--split-mode",
                        "layer",
                    ],
                    n_devices = device_count,
                )
                if layer is not None and layer.gpu_bytes > floor.gpu_bytes:
                    floor = layer
        elif context_floor is not None:
            floor = breakdown
        # Shaped via canonical MemoryEstimate (core/inference/memory_contract.py) to stay in sync; weights_bytes here means every resident file, not the quant alone.
        estimate = build_memory_estimate(
            breakdown,
            # 0, not a stand-in: nothing here measured the single quant file.
            quant_file_bytes = 0,
            gpu_floor_bytes = (
                None if floor is None else min(int(floor.gpu_bytes), int(breakdown.gpu_bytes))
            ),
            floor_can_offload = context_floor is not None and context_floor.can_offload,
            context_is_pinned = context_floor is None,
            moe_offload_unmodelled = bool(
                (request.gpu_memory_mode == "manual" and (request.n_cpu_moe or 0) > 0)
                # Outside Manual extras keep expert-placement flags (-ncmoe, -cmoe, -ot); /load strips them only on Manual, where the field owns them.
                or (
                    request.gpu_memory_mode != "manual"
                    and (
                        _args_place_tensors_on_cpu(request.llama_extra_args)
                        or memory_estimate._fitter_moves_experts(
                            gguf_path,
                            int(breakdown.gpu_bytes),
                            request.llama_extra_args,
                            request.selected_gpu_ids or None,
                        )
                    )
                )
            ),
        )
        return EstimateMemoryResponse(**project_estimate_memory_response(estimate))

    # Blocking header walks and stats; keep off the loop so slider drags don't stall chats.
    return await asyncio.to_thread(_estimate)


def _mlx_cached_drafters(model_path: str) -> list:
    from core.inference import mlx_speculative
    from utils.utils import hf_cache_snapshot_dir

    model_dir = model_path if os.path.isdir(model_path) else hf_cache_snapshot_dir(model_path)
    if model_dir is None:
        return []
    config = mlx_speculative._read_config(model_dir)
    # The cache is shared between accounts: list only what this one may see.
    return account_access.filter_model_rows(
        [
            {"repo_id": repo, "kind": source.kind, "named": named}
            for repo, source, named in mlx_speculative.cached_drafters(model_path, config)
        ]
    )


@router.post("/mlx-drafters", response_model = MlxDraftersResponse)
async def mlx_drafters(
    request: MlxDraftersRequest, current_subject: str = Depends(get_current_subject)
):
    """Cached drafters an MLX load of this model could name. Reads only local config files."""
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_model_access, request.model_path)
    return MlxDraftersResponse(
        drafters = await asyncio.to_thread(_mlx_cached_drafters, request.model_path)
    )


@router.post("/unload", response_model = UnloadResponse)
@account_access.gpu_busy_route
async def unload_model(request: UnloadRequest, current_subject: str = Depends(get_current_subject)):
    """Unload a model from memory.

    Padded like /load: a 600 GB GGUF teardown measures 160s, past the proxy timer.
    See ``_tunnel_safe_json``. No in-process caller today; a future one must await
    ``_unload_model_impl`` (as preview awaits ``load_model_gated``), since the padded
    path returns a StreamingResponse, not the payload.
    """
    # /load records a run name as its folder, so unload and cancel by the same spelling
    _resolve_trained_run_request(request)
    return await _tunnel_safe_json(
        _unload_model_impl(request, current_subject), label = "Model unload"
    )


async def _unload_model_impl(request: UnloadRequest, current_subject: str):
    """Routes the unload to llama-server for GGUF models and to Unsloth otherwise."""
    if request.cancel_load_request_id is None:
        # Ganjalf: before anything is cancelled, so a plan stopped by it is interrupted, not "stopped
        # by the user".
        from core.inference import unload_intent
        unload_intent.mark()
    extra = (
        await _route_to_extra_slot(request.model_path, touch = False)
        if request.cancel_load_request_id is None
        else None
    )
    if extra is not None:
        from core.inference.llama_keepwarm import inference_lifecycle_gate, model_load_gate

        # Load gate first: a reload holds its ref while waiting on the lifecycle gate.
        async with model_load_gate(), inference_lifecycle_gate():
            _raise_or_cancel_slot_generations(extra, force = request.force_cancel_active)
            # Other refs are requests already routed here: let them start or finish, then gate what they start.
            deadline = time.monotonic() + _POST_CANCEL_DRAIN_TIMEOUT_S
            while (extra.generations or extra.refs > 1) and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
                _raise_or_cancel_slot_generations(extra, force = request.force_cancel_active)
            await asyncio.to_thread(model_slots.drop, extra)
        await asyncio.to_thread(release_chat_after_kept_models)
        api_monitor.record_lifecycle(
            event = "unload", model = _lifecycle_model_label(request.model_path), reason = "manual"
        )
        return UnloadResponse(status = "unloaded", model = request.model_path)
    filling = model_slots.visible_loading()
    if filling and _names_the_loading_model(filling[1], request.model_path):
        routed_slot.set(filling[0])
    on_primary = routed_slot.get() is None
    if on_primary:
        sharing = (
            request.cancel_load_request_id is None
            and account_access.managed_account()
            and account_access.shares_resident_with_others("chat")
        )
        if sharing and not await asyncio.to_thread(_loaded_satisfies, request.model_path):
            # Another model's name must not drop this share, and the generic teardown below would
            # clear every sharer's record of the shared model: answer the idempotent no-op.
            return UnloadResponse(status = "unloaded", model = request.model_path)
        if sharing:
            # Leaving a share stops only this account's chats on it; the others keep theirs.
            scope = account_access.account_scope()
            elsewhere = model_slots.all_generations()
            running = active_generations.count(scope, elsewhere, include_external = False)
            if running and not request.force_cancel_active:
                raise _active_generations_conflict(
                    "Unloading the model",
                    running,
                    active_generations.active_thread_ids(scope, elsewhere, include_external = False),
                )
            if account_access.release_shared_resident("chat"):
                if running:
                    active_generations.cancel_all(scope, elsewhere, include_external = False)
                return UnloadResponse(status = "unloaded", model = request.model_path)
        account_access.require_resident_control(
            "chat", _loaded_slot_ident() if account_access.managed_account() else None
        )
    # Drop the idle reload stash so a /v1 request can't resurrect a deliberately unloaded model.
    from core.inference.llama_keepwarm import inference_lifecycle_gate, note_model_unloaded
    from core.inference.npu_backend import MODEL_PREFIX, is_npu_model_path, peek_npu_backend

    if not on_primary:
        note_model_unloaded = lambda: None

    try:
        if is_npu_model_path(request.model_path):
            if account_access.managed_account():
                # Only the owner loads NPU models, so no managed account shares or stops one.
                raise HTTPException(status_code = 404, detail = "Model not found")
            npu = peek_npu_backend()
            requested_id = request.model_path[len(MODEL_PREFIX) :].strip()
            if request.cancel_load_request_id is not None:
                # Bound to that attempt: an early cancel leaves a tombstone, a stale one stops nothing newer.
                attempt, is_running = _cancel_scoped_load_attempt(request, current_subject)
                if attempt is not None and is_running:
                    try:
                        if npu is not None and await asyncio.to_thread(
                            npu.cancel_load, requested_id
                        ):
                            logger.info(
                                f"Cancelled scoped in-flight NPU load: {request.model_path}"
                            )
                    finally:
                        attempt.cancel_complete.set()
                return UnloadResponse(status = "unloaded", model = request.model_path)
            # "Stop loading": /load holds the lifecycle gate until /v1/load returns.
            if npu is not None and await asyncio.to_thread(npu.cancel_load, requested_id):
                logger.info(f"Cancelled in-flight NPU load: {request.model_path}")
                return UnloadResponse(status = "unloaded", model = request.model_path)
            async with inference_lifecycle_gate():
                # Only the named model: another tab may have replaced it since.
                npu_model = npu.loaded_model if npu is not None else None
                if npu_model is not None and npu_model.id == requested_id:
                    _raise_or_cancel_active_generations(
                        force = request.force_cancel_active, action = "Unloading the model"
                    )
                    await _drain_and_recancel_before_teardown(
                        force = request.force_cancel_active, action = "Unloading the model"
                    )
                    await asyncio.to_thread(npu.unload)
                    note_model_unloaded()
                    account_access.clear_resident("chat")
                    api_monitor.record_lifecycle(
                        event = "unload", model = request.model_path, reason = "manual"
                    )
                    logger.info(f"Unloaded NPU model: {request.model_path}")
            return UnloadResponse(status = "unloaded", model = request.model_path)

        # Bound to the exact load attempt so a delayed cancel never stops a newer load.
        if request.cancel_load_request_id is not None:
            attempt, is_running = _cancel_scoped_load_attempt(request, current_subject)
            if attempt is None or not is_running:
                return UnloadResponse(status = "unloaded", model = request.model_path)
            try:
                backend = await asyncio.to_thread(get_inference_backend)
                loading = getattr(backend, "get_loading_model", lambda: None)()
                if (
                    loading is not None
                    and hasattr(backend, "cancel_load")
                    and _names_the_loading_model(loading, attempt.model_path)
                    and await asyncio.to_thread(backend.cancel_load, loading)
                ):
                    note_model_unloaded()
                    logger.info("Cancelled scoped in-flight load: %s", request.model_path)
                    return UnloadResponse(status = "unloaded", model = request.model_path)

                llama_backend = get_llama_cpp_backend()
                if (
                    llama_backend.is_active
                    and not llama_backend.is_loaded
                    and (
                        llama_backend.model_identifier == attempt.model_path
                        or is_registered_native_path_label(
                            llama_backend.model_identifier, attempt.model_path
                        )
                        or _names_the_resident_model(
                            llama_backend.model_identifier, attempt.model_path
                        )
                    )
                ):
                    await asyncio.to_thread(llama_backend.unload_model)
                    note_model_unloaded()
                    logger.info("Cancelled scoped in-flight GGUF load: %s", request.model_path)
                return UnloadResponse(status = "unloaded", model = request.model_path)
            finally:
                attempt.cancel_complete.set()

        # cancel_load only kills the loading subprocess, so it runs off-gate and must stay ahead of the active-generation refusal.
        backend = await asyncio.to_thread(get_inference_backend)
        loading = getattr(backend, "get_loading_model", lambda: None)()
        if (
            loading is not None
            and hasattr(backend, "cancel_load")
            and _names_the_loading_model(loading, request.model_path)
        ):
            # Cancel under the name the load runs as, which a pinned row states as a path.
            if await asyncio.to_thread(backend.cancel_load, loading):
                note_model_unloaded()
                logger.info(f"Cancelled in-flight load: {request.model_path}")
                return UnloadResponse(status = "unloaded", model = request.model_path)

        # Still-loading GGUF: unload_model sets cancel_event with no worker command, safe off-gate; gated on the loading model so other unloads cannot cancel it.
        llama_backend = get_llama_cpp_backend()
        if (
            llama_backend.is_active
            and not llama_backend.is_loaded
            and (
                llama_backend.model_identifier == request.model_path
                or is_registered_native_path_label(
                    llama_backend.model_identifier, request.model_path
                )
                or _names_the_resident_model(llama_backend.model_identifier, request.model_path)
            )
        ):
            await asyncio.to_thread(llama_backend.unload_model)
            note_model_unloaded()
            logger.info(f"Cancelled in-flight GGUF load: {request.model_path}")
            return UnloadResponse(status = "unloaded", model = request.model_path)
        if not on_primary:
            return UnloadResponse(status = "unloaded", model = request.model_path)

        # Must stay BEHIND the stop-loading fast paths: they cannot interrupt a chat.
        if await asyncio.to_thread(_unload_may_evict, request.model_path):
            _raise_or_cancel_active_generations(
                force = request.force_cancel_active,
                action = "Unloading the model",
                cancel = False,
            )

        # Serialize with /load: otherwise a new subprocess could receive this unload command.
        async with inference_lifecycle_gate():
            # Rechecked under the gate, like /load: a chat can register while this queues.
            if await asyncio.to_thread(_unload_may_evict, request.model_path):
                _raise_or_cancel_active_generations(
                    force = request.force_cancel_active,
                    action = "Unloading the model",
                    cancel = False,
                )
            # Check if the GGUF backend has this model loaded or is loading it.
            llama_backend = get_llama_cpp_backend()
            if llama_backend.is_active and (
                _names_the_resident_gguf(llama_backend, request.model_path)
                or not llama_backend.is_loaded
            ):
                # Read the identity before teardown clears it, so the row reads repo:QUANT.
                _unloaded = _llama_public_model_id(llama_backend, request.model_path)
                _unloaded_variant = getattr(llama_backend, "hf_variant", None)
                # Manual unload replaces the running server, so it cancels mid-stream chats; idle unload defers.
                _raise_or_cancel_active_generations(
                    force = request.force_cancel_active, action = "Unloading the model"
                )
                # Drain cancelled streams first, like /load, or they end as dropped connections; the wait is bounded since a manual unload is deliberate.
                await _drain_and_recancel_before_teardown(
                    force = request.force_cancel_active, action = "Unloading the model"
                )
                from core.inference.chat_swap_kv import save_chat_kv_before_unload

                await save_chat_kv_before_unload()
                # Off the loop: a long teardown would block the event loop and this route's own padding.
                await asyncio.to_thread(llama_backend.unload_model)
                note_model_unloaded()
                account_access.clear_resident("chat")
                await asyncio.to_thread(release_chat_gpu_claim)
                api_monitor.record_lifecycle(
                    event = "unload",
                    model = _lifecycle_model_label(_unloaded, _unloaded_variant),
                    reason = "manual",
                )
                # No log here: unload_model logs every unload, and duplicates break the reload count grep.
                return UnloadResponse(status = "unloaded", model = request.model_path)

            # Off-loop: unload takes _gen_lock, which a paused SSE stream may hold.
            backend = await asyncio.to_thread(get_inference_backend)
            evicts = _unload_evicts_standard_backend(backend, request.model_path)
            if evicts:
                # Point of no return for the standard path, same rule as above.
                _raise_or_cancel_active_generations(
                    force = request.force_cancel_active, action = "Unloading the model"
                )
                await _drain_and_recancel_before_teardown(
                    force = request.force_cancel_active, action = "Unloading the model"
                )
            managed = getattr(backend, "_managed_engine", None) is not None
            stopped = await asyncio.to_thread(
                backend.unload_model, _resident_standard_model_name(backend, request.model_path)
            )
            # A live engine still holds its VRAM, so keep the chat claim, as training does.
            if managed and stopped is False:
                raise HTTPException(status_code = 500, detail = "The inference engine did not stop.")
            note_model_unloaded()
            account_access.clear_resident("chat")
            await asyncio.to_thread(release_chat_gpu_claim)
            # The no-op stays a 200 for stale tabs, but logging it read as an unload of whatever is resident.
            if evicts:
                api_monitor.record_lifecycle(
                    event = "unload",
                    model = _lifecycle_model_label(request.model_path),
                    reason = "manual",
                )
                logger.info(f"Unloaded model: {request.model_path}")
            return UnloadResponse(status = "unloaded", model = request.model_path)

    except HTTPException:
        # Typed refusals (the gate's 409) must not be rewritten as a 500 below.
        raise
    except Exception as e:
        logger.error(f"Error unloading model: {e}", exc_info = True)
        raise HTTPException(status_code = 500, detail = "Failed to unload model")
