# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# The preview slot, GPU seats for chat and media (claims, releases, fit and room-making), dead-worker reaping and load_model_for_preview.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.

_preview_slot_lock = threading.Lock()
_preview_resident_ident: Optional[str] = None


def _set_preview_resident(ident: Optional[str]) -> None:
    global _preview_resident_ident
    if routed_slot.get() is not None:
        return  # a model kept alongside never takes the preview seat
    with _preview_slot_lock:
        _preview_resident_ident = ident


def _is_preview_resident(ident: str) -> bool:
    with _preview_slot_lock:
        marked = _preview_resident_ident
    return marked is not None and marked.lower() == ident.lower()


def _preview_slot_is_owned() -> bool:
    """True when the resident slot is currently preview-owned, so a non-preview turn
    adopting it would clear that ownership."""
    with _preview_slot_lock:
        return _preview_resident_ident is not None


def _get_preview_resident() -> Optional[str]:
    """The current preview-ownership marker, for callers that must restore it (e.g. a
    preview reload that fails after _load_model_impl already cleared it)."""
    with _preview_slot_lock:
        return _preview_resident_ident


def _same_loaded_identifier(loaded: Optional[str], requested: str) -> bool:
    """Paths compare with normcase (case matters on disk); repo ids compare case-insensitively."""
    if not loaded:
        return False

    # Local = absolute or existing relative path; only repo ids get the lower() compare.
    def _is_local_path(ident: str) -> bool:
        return os.path.isabs(ident) or os.path.exists(ident)

    if _is_local_path(loaded) or _is_local_path(requested):
        return os.path.normcase(loaded) == os.path.normcase(requested)
    return loaded.lower() == requested.lower()


def _should_validate_before_switch() -> bool:
    """Validate first: claiming a preview-owned slot, then rejecting, would strand the next preview."""
    return _automatic_model_load_may_run() or _preview_slot_is_owned()


def _loaded_slot_ident() -> Optional[str]:
    backend = _peek_inference_backend()
    active = getattr(backend, "active_model_name", None) if backend is not None else None
    if active:
        return str(active)
    llama_backend = get_llama_cpp_backend()
    if llama_backend.is_loaded and llama_backend.model_identifier:
        return str(llama_backend.model_identifier)
    npu_model = _resident_npu_model()
    return npu_model.model_path if npu_model is not None else None


def release_chat_gpu_claim() -> bool:
    """Drop the CHAT claim once nothing is resident or loading, else the arbiter hides an empty GPU
    from other accounts. release_if runs under the arbiter lock, so a re-registered load keeps it."""
    from core.inference.gpu_arbiter import CHAT, release_if
    from core.inference.llama_cpp import chat_load_active

    def chat_idle() -> bool:
        if model_slots.busy():
            return False
        llama = get_llama_cpp_backend()
        # is_active, not is_loaded: a starting model holds VRAM, and an HF load has no process yet.
        if llama.is_active or chat_load_active():
            return False
        backend = _peek_inference_backend()
        # A managed engine whose stop failed keeps its VRAM with no model name left.
        if getattr(backend, "_managed_engine", None) is not None:
            return False
        return not getattr(backend, "active_model_name", None) and not tuple(
            getattr(backend, "loading_models", ()) or ()
        )

    return model_slots.in_slot(None, lambda: release_if(CHAT, chat_idle))


def _release_chat_for_zero_vram_primary() -> None:
    """A primary that holds no VRAM drops CHAT, unless a model kept alongside still holds it."""
    from core.inference.gpu_arbiter import CHAT, release, release_if

    if not model_slots.slots and not model_slots.stuck and model_slots.loading is None:
        release(CHAT)
        return
    release_if(CHAT, lambda: not model_slots.holds_vram())


def release_chat_after_kept_models() -> bool:
    """Once kept models are gone, drop CHAT if nothing is left or only a primary that holds no VRAM."""
    from core.inference.gpu_arbiter import CHAT, release_if
    from core.inference.llama_cpp import chat_load_active

    if release_chat_gpu_claim():
        return True

    def zero_vram_primary_only() -> bool:
        llama = get_llama_cpp_backend()
        return (
            not model_slots.holds_vram()
            and llama.is_loaded
            and llama.holds_no_vram
            and not chat_load_active()
        )

    return model_slots.in_slot(None, lambda: release_if(CHAT, zero_vram_primary_only))


def release_chat_after_cpu_fallback(backend, identifier) -> bool:
    """A primary whose GPU start fell back to the CPU drops CHAT, unless something else still holds VRAM."""
    from core.inference.gpu_arbiter import CHAT, release_if

    def only_cpu_left() -> bool:
        if getattr(backend, "active_model_name", None) != identifier:
            return False
        entry = (getattr(backend, "models", None) or {}).get(identifier)
        if not isinstance(entry, dict) or entry.get("audio_device_fallback") != "cpu":
            return False
        llama = get_llama_cpp_backend()
        return not model_slots.holds_vram() and (not llama.is_active or llama.holds_no_vram)

    return model_slots.in_slot(None, lambda: release_if(CHAT, only_cpu_left))


# True while load_model_gated can free memory and retry, so only there does a primary refuse a partial GPU fit.
_primary_can_retry_fit: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "primary_can_retry_fit", default = False
)


def _placement_gpu_ids(placement) -> Optional[list[int]]:
    # Only GGUF and native audio resolve their GPUs; any other chat load keeps the ids it asked for.
    if placement.resolved_gpu_ids is not None:
        return placement.resolved_gpu_ids
    return placement.requested_gpu_ids


def _media_on_target_gpus(placement) -> bool:
    """Whether an image or video model kept loaded beside chat holds memory on the GPUs this load targets."""
    from core.inference.gpu_residency import media_held_mib

    held = media_held_mib()
    gpus = None if placement.gpu_ids_are_vulkan_ordinals else _placement_gpu_ids(placement)
    return bool(held) and (not gpus or bool(set(held) & set(gpus)))


def _idle_kept_chat_on_target_gpus(placement) -> bool:
    gpus = None if placement.gpu_ids_are_vulkan_ordinals else _placement_gpu_ids(placement)
    return bool(model_slots.eviction_victims(None, 0, set(gpus) if gpus else None, discrete = True))


def _primary_refuses_partial_fit(serving: bool, policy: str, placement) -> bool:
    """Whether a primary GGUF load refuses a partial fit so room can be made first. Not under Always while a primary
    serves: the refusal lands after its teardown, leaving nothing loaded."""
    return (
        _primary_can_retry_fit.get()
        and not (serving and policy == "always")
        and (
            _media_on_target_gpus(placement)
            or (policy == "fit" and _idle_kept_chat_on_target_gpus(placement))
        )
    )


def _visible_ordinals(physical_ids) -> Optional[list[int]]:
    """Visible device ordinals for physical GPU ids, or None when one isn't visible (then every GPU counts)."""
    try:
        from utils.hardware.hardware import get_parent_visible_gpu_ids
        parent = list(get_parent_visible_gpu_ids() or ())
    except Exception:  # noqa: BLE001
        return None
    if not parent:
        return [int(g) for g in physical_ids]
    if any(int(g) not in parent for g in physical_ids):
        return None
    return [parent.index(int(g)) for g in physical_ids]


def _chat_fit_kwargs(
    config,
    placement,
    policy: Optional[str] = None,
    credit_gb: Optional[dict] = None,
    mlx_need_mib: Optional[int] = None,
    mlx_credit_mib: int = 0,
) -> dict:
    """How the CHAT acquire shares the GPU under When they fit / Always.

    audio.cpp and native audio are priced from the placement estimate, an MLX load on Apple Silicon from
    ``mlx_need_mib``. A GGUF launch prices itself (it refuses a partial fit and load_model_gated makes room).
    Anything else has no estimate before launch: When they fit evicts first, Always tries the load and turns an
    out-of-memory failure into its refusal. ``credit_gb`` is what the outgoing primary frees per GPU when this
    load replaces it.
    """
    if policy is None:
        from core.inference.gpu_residency import current_policy
        policy = current_policy()
    if policy == "off":
        return {}
    kwargs: dict = {"policy": policy}
    gpus = _placement_gpu_ids(placement)
    ordinals = (
        _visible_ordinals(gpus) if gpus and not placement.gpu_ids_are_vulkan_ordinals else None
    )
    if ordinals is not None:
        # Only residents on these GPUs are weighed or unloaded; the arbiter maps them back to physical ids.
        kwargs["gpu_ids"] = ordinals
    if placement.native_required_gb and gpus and not placement.gpu_ids_are_vulkan_ordinals:
        credit = credit_gb or {}
        # Net of the outgoing primary, so it may be negative: a smaller replacement needs no extra room.
        kwargs["need_mib"] = {
            int(g): int((placement.native_required_gb / len(gpus) - credit.get(int(g), 0.0)) * 1024)
            for g in gpus
        }
    elif mlx_need_mib is not None:
        from core.inference.gpu_residency import ChatNeed
        kwargs["need_mib"] = ChatNeed({0: int(mlx_need_mib)}, credit_mib = mlx_credit_mib)
    elif not (config.is_gguf and _primary_can_retry_fit.get()) and (
        policy == "fit" or (not config.is_gguf and _unified_metal_host())
    ):
        # Unified memory pages past the budget: Always gets no OOM to refuse on.
        kwargs["evict_first"] = True
    return kwargs


def _unified_metal_host() -> bool:
    from core.inference.gpu_residency import _on_metal
    return _on_metal()


def _mlx_cache_bounded(entry: dict, slots: int = 1) -> bool:
    from core.inference.gpu_residency import mlx_cache_bounded
    return mlx_cache_bounded(entry, slots)


def _note_mlx_slots(backend, slots: int) -> None:
    """A batch opened at a wider setting keeps its width after the setting drops, so the reservation never shrinks."""
    entry = backend.models.get(backend.active_model_name or "") or {}
    growth = entry.get("mlx_growth")
    if isinstance(growth, dict):
        growth["slots"] = max(int(growth.get("slots", 1)), int(slots))
        if not _mlx_cache_bounded(entry, growth["slots"]):
            entry.pop("mlx_growth")


def _mlx_slots_outgrow_price(backend, n_parallel) -> bool:
    from core.inference.gpu_residency import mlx_slots_outgrow_price
    return mlx_slots_outgrow_price(backend, n_parallel)


def _outgoing_chat_credit_gb(
    placement, policy: str, replacing: bool, availability: "Optional[_NativeAudioAvailability]"
) -> tuple[Optional[dict], Optional[dict]]:
    """VRAM the primary chat model frees per GPU when a priced native load replaces it beside an image or video model.

    Returns (credit, wait): the CHAT acquire charges the new load less the credit, and the load waits for ``wait`` GB
    to be free after the teardown. (None, None) when nothing is credited.
    """
    if not (
        replacing
        and policy != "off"
        and placement.native_required_gb
        and placement.resolved_gpu_ids
        and _media_on_target_gpus(placement)
    ):
        return None, None
    from core.inference.gpu_arbiter import CHAT

    if availability is not None and availability.credited == CHAT:
        # The automatic placement already measured the outgoing chat model and waits for it.
        return availability.reclaimable_gpu_gb, None
    chat = _native_audio_post_handoff_free_gb(CHAT)
    if chat is None:
        return None, None
    target = list(placement.resolved_gpu_ids)
    share = float(placement.native_required_gb) / len(target)
    return chat.reclaimable_gpu_gb, {int(g): share for g in target}


async def _make_room_for_primary(request: LoadRequest, exc, evicted: list) -> LoadRequest:
    """A primary chat load refused a partial GPU fit beside other models: return the request to retry.

    When they fit frees the cheapest residents, else lets llama-server fit what it can. Always only accepts a
    smaller context or a host RAM spill, else refuses.
    """
    from core.inference import gpu_arbiter, gpu_residency

    policy = await asyncio.to_thread(gpu_residency.current_policy)
    if exc.capped or (policy == "always" and getattr(exc, "host", False)):
        return request.model_copy(update = {"force_alongside": True})
    if policy == "always":
        rows = (await asyncio.to_thread(gpu_residency._free_mib_by_gpu))[0] or {}
        gpus = [g for g in exc.gpu_indices or () if "free_mib" in rows.get(g, {})]
        free = sum(rows[g]["free_mib"] for g in gpus)
        info = {
            "need_mib": {0: free + exc.short_mib},
            "free_mib": {0: free},
            "short_mib": {0: exc.short_mib},
        }
        held, short = gpu_arbiter.residents(), set(exc.gpu_indices or ())
        # Name only models that could be in the way: skip one known to sit on other GPUs.
        slots = [
            s
            for o in gpu_residency.MEDIA_OWNERS
            if not (short and held.get(o) and not held[o] & short)
            for s in gpu_arbiter.resident_slots(o)
        ]
        raise gpu_residency.need_free_refusal(info if gpus else {}, slots)
    # A beside-only credential frees image and video models only; a kept chat model stays loaded.
    freed = await _free_for_chat(exc, evicted, media_only = not _loads_anything())
    # Anything freed (an idle video server counts) earns a retry at full size; else llama-server fits what it can.
    return request if freed else request.model_copy(update = {"force_alongside": True})


async def _free_for_chat(
    exc,
    evicted: list,
    media_only: bool = False,
) -> list[str]:
    """Free the cheapest residents on the GPUs a chat load came up short on; ``media_only`` keeps every chat model."""
    from core.inference import gpu_arbiter, gpu_residency

    # The route's eviction sink when it keeps one (it reports the slots itself), else the plain list.
    sink = gpu_arbiter.eviction_sink.get()
    slots: list = sink if sink is not None else []
    before = len(slots)
    freed = await asyncio.to_thread(
        gpu_residency.free_for,
        gpu_arbiter.CHAT,
        exc.gpu_indices,
        "a chat model",
        slots,
        short_mib = exc.short_mib,
        media_only = media_only,
    )
    if sink is None:
        evicted += [s["model"] for s in slots[before:] if s.get("model")]
    return freed


def reap_dead_managed_engine(backend) -> None:
    """A crashed engine leaves nothing resident, so its claim and sharers go with it."""
    from core.inference.gpu_arbiter import CHAT, holds
    if backend.reap_dead_managed_engine() and (release_chat_gpu_claim() or not holds(CHAT)):
        account_access.clear_resident("chat")


def _orchestrator_occupied(orchestrator) -> bool:
    """A standard, MLX or managed-engine model held or loading, as release_chat_gpu_claim counts it."""
    if orchestrator is None:
        return False
    return bool(
        getattr(orchestrator, "_managed_engine", None) is not None
        or getattr(orchestrator, "active_model_name", None)
        or tuple(getattr(orchestrator, "loading_models", ()) or ())
    )


def _primary_seat_occupied() -> bool:
    """A non-GGUF model holds or is loading into the primary seat (call in the primary's slot)."""
    return _orchestrator_occupied(_peek_inference_backend()) or _resident_npu_model() is not None


def _release_after_terminal_retirement(backend, epoch) -> None:
    """A llama-server stopped for good by a second Metal out-of-memory strike unloads itself
    (llama_cpp._retire_device_lost_server); finish it as a manual unload would. A kept slot is
    dropped at once (dead, it holds nothing a request could still use, so its refs do not keep
    it) and leaves the primary's residency alone; the primary clears its own sharers. CHAT goes
    once nothing else holds it. A reload that landed since the strike owns the slot and the
    residency now, so nothing is touched then (checked under the lock every load takes).
    A non-GGUF model holding or loading into the seat (primary or kept slot) owns it too."""
    primary = backend is _llama_cpp_backend
    with backend._while_still_retired(epoch) as retired:
        filling = model_slots.loading[0] if model_slots.loading else None
        if not retired or (filling is not None and filling.llama is backend):
            return
        for slot in [
            s
            for s in list(model_slots.slots)
            if s.llama is backend and not _orchestrator_occupied(s.orchestrator)
        ]:
            try:
                model_slots.drop(slot)
            except Exception as exc:  # noqa: BLE001 -- drop() keeps a stuck slot for retry
                logger.warning("Could not drop a kept model after its Metal out-of-memory: %s", exc)
        if primary and not model_slots.in_slot(None, _primary_seat_occupied):
            account_access.clear_resident("chat")
    # The arbiter lock comes before the backend's: released outside it, and release_if
    # re-checks that nothing is resident.
    if primary:
        release_chat_gpu_claim()
    else:
        release_chat_after_kept_models()


_TERMINAL_RETIREMENT_HOOKS.append(_release_after_terminal_retirement)


def reap_dead_worker(backend) -> None:
    """Cleared, never respawned: every routed request runs this, so an OOM respawn would loop."""
    from core.inference.gpu_arbiter import CHAT, holds

    if getattr(backend, "_proc", None) is None:
        return
    if backend.reap_dead_worker() and (release_chat_after_kept_models() or not holds(CHAT)):
        account_access.clear_resident("chat")


def _preview_same_checkpoint(loaded: str, requested: str) -> bool:
    """Falls back to resolved paths so an equivalent spelling matches; case is never folded."""
    if loaded == requested:
        return True
    try:
        return Path(loaded).resolve() == Path(requested).resolve()
    except OSError:
        return False


def _claim_slot_for_non_preview(fastapi_request) -> None:
    """Non-preview use clears the preview marker so a later preview cannot swap out an active turn; /p requests keep it, decided by path not handler."""
    from core.inference.llama_keepwarm import _is_preview_path

    scope = getattr(fastapi_request, "scope", None)
    path = scope.get("path") if isinstance(scope, dict) else None
    if _is_preview_path(path or ""):
        return
    _set_preview_resident(None)


async def load_model_for_preview(
    request: LoadRequest, fastapi_request: Request, current_subject: str
) -> None:
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_model_access, request.model_path)
    await _require_drafter_access(request)
    account_access.require_idle_other_accounts()
    from core.inference.llama_keepwarm import (
        inference_lifecycle_gate,
        model_load_gate,
        note_preview_swap,
        note_preview_swap_begin,
        note_preview_swap_end,
        other_admitted_inference_count,
        untrack_current_request,
    )
    from utils.transformers_version import sidecar_swap_in_progress

    # A refused preview must not stamp keep-warm activity, or public /p spam could pin an idle model in VRAM; untrack balances the counter.
    scope = getattr(fastapi_request, "scope", None)
    async with _auto_switch_lock():
        await _acquire_swap_gate()
        _swap_begun = False
        try:
            async with model_load_gate(), inference_lifecycle_gate():
                # Preview loads bypass load_model(), so re-apply its sidecar install guard: a load must not finish mid-install or the installer later aborts.
                if sidecar_swap_in_progress():
                    untrack_current_request(scope)
                    raise HTTPException(
                        status_code = 409,
                        detail = "A transformers installation is in progress. Retry when it completes.",
                        headers = {"Retry-After": "10"},
                    )
                # Else a dead worker's name refuses every preview as Studio-owned.
                await _reap_exited_workers()
                loaded = _loaded_slot_ident()
                # Match equivalent spellings via realpath; never lowercase distinct paths.
                same_target = loaded is not None and _preview_same_checkpoint(
                    loaded, request.model_path
                )

                def _refuse_studio_owned_model() -> None:
                    if loaded is None or _is_preview_resident(loaded):
                        return
                    # Borrowing an Unsloth-owned LoRA would mutate shared adapter state.
                    if (
                        same_target
                        and not (Path(request.model_path) / "adapter_config.json").is_file()
                    ):
                        return
                    untrack_current_request(scope)
                    raise HTTPException(
                        status_code = 503,
                        detail = "Unsloth already has a different model loaded. Unload it before using this preview.",
                        headers = {"Retry-After": "10"},
                    )

                _refuse_studio_owned_model()
                # Mark the swap BEFORE the admitted-count check so the two are atomic.
                # Skip for a same-target borrow, which changes nothing.
                if not same_target:
                    note_preview_swap_begin()
                    _swap_begun = True
                # Count only admitted (post-auth) inference, or pre-auth requests would starve previews.
                if other_admitted_inference_count() > 0:
                    untrack_current_request(scope)
                    raise HTTPException(
                        status_code = 503,
                        detail = "The preview model is busy. Please try again shortly.",
                        headers = {"Retry-After": "10"},
                    )
                # recheck after the admitted count because another loop may have claimed the slot.
                _refuse_studio_owned_model()
                if same_target:
                    # Borrow as-is: reloading with bare preview settings would restart an idle GGUF. Ownership is unchanged: Unsloth stays Unsloth, preview stays preview.
                    return
                # Refuse if Images/Video own the GPU: they bypass the admitted-count guard, and the load would evict their in-flight generation.
                from core.inference.gpu_arbiter import (
                    DIFFUSION,
                    VIDEO,
                    GpuOwnerBusyError,
                    MultiModelAlwaysRefusal,
                    holds,
                )

                if holds(DIFFUSION) or holds(VIDEO):
                    untrack_current_request(scope)
                    raise HTTPException(
                        status_code = 503,
                        detail = (
                            "Unsloth is using the GPU for image or video generation. "
                            "Unload that model before using this preview."
                        ),
                        headers = {"Retry-After": "10"},
                    )
                # Restore the prior preview owner if the load fails: a stale marker would make the next preview see this model as Unsloth-owned and 503.
                prior_marker = _get_preview_resident()
                loaded_ok = False
                try:
                    await _load_model_impl(
                        request,
                        fastapi_request,
                        current_subject,
                        # The preview is itself in-flight; exclude it or the drain waits on itself.
                        current_request_counted = True,
                        # Never forced: a public preview must refuse rather than stop Unsloth chats.
                        on_reload_confirmed = lambda *, cancel: _raise_or_cancel_active_generations(
                            force = False,
                            action = "Loading a model",
                            cancel = cancel,
                        ),
                        allow_gpu_owner_eviction = False,
                    )
                    loaded_ok = True
                except (GpuOwnerBusyError, MultiModelAlwaysRefusal) as exc:
                    untrack_current_request(scope)
                    raise HTTPException(
                        status_code = 503,
                        detail = (
                            "Unsloth is using the GPU for image or video generation. "
                            "Unload that model before using this preview."
                        ),
                        headers = {"Retry-After": "10"},
                    ) from exc
                finally:
                    resident_after = _loaded_slot_ident()
                    # Ownership follows what is resident: the load may succeed then raise.
                    if loaded_ok or resident_after == request.model_path:
                        _set_preview_resident(request.model_path)
                    else:
                        _set_preview_resident(prior_marker)
                    # A failed atomic GPU acquisition changes no chat model state. Only
                    # publish a swap when a load succeeded or the resident identifier
                    # actually changed during a partial failure.
                    if loaded_ok or resident_after != loaded:
                        note_preview_swap()
        finally:
            # Cleared only after the lifecycle gate is released, so window arrivals are rejected.
            if _swap_begun:
                note_preview_swap_end()
            _auto_switch_process_lock.release()
