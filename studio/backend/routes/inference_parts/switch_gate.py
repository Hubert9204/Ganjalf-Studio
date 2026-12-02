# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Extra model slots and the swap gate: dead-worker reaping, routing to an extra slot, the auto-switch lock and waiters, and the public model ids status and catalog report.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.


def _worker_exited(slot: Optional[_ExtraSlot]) -> bool:
    proc = getattr(model_slots.in_slot(slot, _peek_inference_backend), "_proc", None)
    return proc is not None and not proc.is_alive()


def _reap_dead_workers(slots: list) -> None:
    for slot in slots:
        model_slots.in_slot(slot, lambda: reap_dead_worker(_peek_inference_backend()))


async def _reap_exited_workers() -> None:
    # A killed worker stays named until reaped; is_alive() is a non-blocking waitpid.
    exited = [slot for slot in (None, *model_slots.slots) if _worker_exited(slot)]
    if exited:
        await asyncio.to_thread(_reap_dead_workers, exited)


async def _route_to_extra_slot(
    requested: Optional[str], touch: bool = True
) -> Optional[_ExtraSlot]:
    """Route this request to the kept model serving *requested*, if any. The primary wins a tie."""
    await _reap_exited_workers()
    return await model_slots.route(requested, _loaded_satisfies, touch)


def _model_key(request: LoadRequest) -> str:
    return (
        f"{request.model_path}:{request.gguf_variant}"
        if request.gguf_variant
        else request.model_path
    )


def _raise_or_cancel_slot_generations(
    slot: _ExtraSlot,
    *,
    force: bool,
    cancel: bool = True,
    action: str = "Unloading this model",
) -> int:
    """The primary's 409 for a slot: only the generations this slot serves are in the way."""
    events = list(slot.generations)
    if not events:
        return 0
    if not force:
        raise _active_generations_conflict(
            action, len(events), active_generations.active_thread_ids(None, (), events)
        )
    if not cancel:
        return 0
    for event in events:
        event.set()
    return len(events)


# Serializes opt-in auto-switch loads per running loop: a module-level asyncio.Lock binds to one loop and breaks multi-loop runners.
_auto_switch_locks: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_auto_switch_locks_guard = threading.Lock()


def _auto_switch_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    # WeakKeyDictionary mutation is not thread-safe.
    with _auto_switch_locks_guard:
        lock = _auto_switch_locks.get(loop)
        if lock is None:
            lock = _auto_switch_locks[loop] = asyncio.Lock()
        return lock


# Process-wide gate: the asyncio lock is per loop but the model slot is process-wide.
# threading.Lock, not RLock: it may be released from a different thread.
_auto_switch_process_lock = threading.Lock()


async def _acquire_swap_gate() -> None:
    # Poll, not to_thread(acquire): a cancelled to_thread still acquires and deadlocks later swaps.
    while not _auto_switch_process_lock.acquire(blocking = False):
        await asyncio.sleep(0.02)


# Queued auto-switch requests are not generating; the drain wait excludes them.
_auto_switch_waiters: dict[tuple[str, str], int] = {}
_auto_switch_waiters_guard = threading.Lock()


def _switch_key(override_id: str, variant: Optional[str]) -> tuple[str, str]:
    return (override_id.lower(), (variant or "").lower())


def _note_switch_waiter(key: tuple[str, str], delta: int) -> None:
    with _auto_switch_waiters_guard:
        n = _auto_switch_waiters.get(key, 0) + delta
        if n > 0:
            _auto_switch_waiters[key] = n
        else:
            _auto_switch_waiters.pop(key, None)


def _switch_waiter_count() -> int:
    with _auto_switch_waiters_guard:
        return sum(max(0, count) for count in _auto_switch_waiters.values())


async def _wait_for_model_switch_idle(
    *,
    current_request_counted: bool,
    cancel_pending: bool = False,
    timeout_s: Optional[float] = None,
) -> None:
    """Excludes queued waiters and to-be-cancelled generations; only post-cancel drains set timeout_s (pre-cancel waits stay unbounded)."""
    from core.inference.llama_keepwarm import other_inference_request_count
    from core.inference.gpu_arbiter import require_no_foreign_generations

    # account_scope(), not login mode: deactivation only signals its generation, not the decode.
    account_id = account_access.account_scope()
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    while True:
        if account_id is not None:
            require_no_foreign_generations(account_id)
        queued_switches = _switch_waiter_count()
        if current_request_counted and queued_switches > 0:
            queued_switches -= 1
        active_others = other_inference_request_count(
            current_request_counted = current_request_counted,
            include_pending = False,
        )
        elsewhere = model_slots.all_generations()
        active_others -= min(active_others, len(elsewhere))
        if cancel_pending:
            cancellable = active_generations.count(account_id, elsewhere, include_external = False)
            active_others -= min(active_others, cancellable)
        if active_others <= queued_switches:
            return
        if deadline is not None and time.monotonic() >= deadline:
            logger.warning(
                "model_switch_drain_timed_out",
                extra = {
                    "event": "inference.switch_drain_timeout",
                    "remaining": active_others - queued_switches,
                },
            )
            return
        await asyncio.sleep(0.02)


def _llama_public_model_id(llama_backend, fallback: Optional[str] = None) -> Optional[str]:
    """API-facing id for the loaded GGUF: a recorded advertised id, else the public id, never a path."""
    return (
        getattr(llama_backend, "_openai_advertised_id", None)
        or public_model_id(getattr(llama_backend, "model_identifier", None))
        or public_model_id(fallback)
        or fallback
    )


def _loading_public_id(model_path: Optional[str]) -> Optional[str]:
    """Mid-load status is path-free like a finished load: native label if redeemed, else public id."""
    if not model_path:
        return model_path
    label = display_label_for_native_path(model_path)
    if label != model_path:
        return label
    return public_model_id(model_path) or model_path


def _orchestrator_public_model_id(backend) -> Optional[str]:
    """Advertised repo id from an auto-switch load, else the public id; read only while a model is
    active."""
    return getattr(backend, "_openai_advertised_id", None) or public_model_id(
        getattr(backend, "active_model_name", None)
    )


def _llama_status_model_ids(llama_backend) -> "tuple[Optional[str], Optional[str]]":
    """The ``(active_model, model_identifier)`` pair ``/api/inference/status`` publishes
    for a loaded GGUF. A native-lease load reports only the display label, never the
    leased on-disk path."""
    model_id = getattr(llama_backend, "model_identifier", None)
    native_grant_backed = getattr(llama_backend, "_native_grant_backed", False)
    display_model_id = getattr(
        llama_backend, "_native_display_label", None
    ) or display_label_for_native_path(model_id)
    if (
        native_grant_backed
        and model_id
        and display_model_id == model_id
        and os.path.isabs(model_id)
    ):
        display_model_id = os.path.basename(model_id)
    elif not native_grant_backed and display_model_id == model_id:
        # No label registered, so report the clean public id, not the snapshot's sha.
        display_model_id = _llama_public_model_id(llama_backend) or display_model_id
    return display_model_id, (None if native_grant_backed else model_id)


def _llama_status_checkpoint_id(llama_backend) -> Optional[str]:
    """The exact string an Unsloth client holds as ``params.checkpoint`` for the loaded
    GGUF: ``status.model_identifier ?? status.active_model``. Built from the same pair the
    status handler returns so the two cannot drift."""
    display_model_id, model_identifier = _llama_status_model_ids(llama_backend)
    return display_model_id if model_identifier is None else model_identifier
