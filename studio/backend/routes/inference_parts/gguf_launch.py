# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Launching a GGUF the way its owner chose: saved and replayed load settings, native GGUF companions and drafters, tensor-split intent, serving fields, Ollama leases, model identifier resolution, and the llama-server backend instance.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.


def _owner_chosen_launch(
    identifier,
    config_identifier = None,
    variant = None,
):
    """Only the owner's saved override or resident same-model load; replaying these is not a new path."""
    from core.inference.llama_server_args import owner_only_path_args
    from utils.account_context import OWNER
    from utils.openai_auto_switch_settings import resolve_override_for_load

    sources = []
    if identifier:
        # The owner's row only: a managed account's own saved override is not the owner's choice.
        _, override = run_as(
            OWNER, resolve_override_for_load, identifier, config_identifier, variant
        )
        sources.append(override.get("llama_extra_args"))
        intent = getattr(get_llama_cpp_backend(), "last_load_intent", None)
        if intent is not None and _same_launch_target(
            getattr(intent, "model_identifier", None),
            getattr(intent, "hf_variant", None),
            identifier,
            variant,
        ):
            sources.append(getattr(intent, "extra_args", None))
        # The idle-freed launch passed this check when it loaded, as the resident one did.
        from core.inference.llama_keepwarm import get_last_unloaded_intent, get_last_unloaded_model

        last = get_last_unloaded_model()
        launch = get_last_unloaded_intent(last) if last else None
        if launch and _same_launch_target(last[0], last[1], identifier, variant):
            sources.append(launch["kwargs"].get("llama_extra_args"))
    pairs: set[tuple[str, str]] = set()
    for args in sources:
        pairs.update(owner_only_path_args(args))
    return pairs


def _same_launch_target(loaded_id, loaded_variant, identifier, variant) -> bool:
    # A snapshot path and its repo id are one model; no variant named resolves the same quant.
    return _same_loaded_identifier(
        _snapshot_repo_or_self(loaded_id, require_cache = True),
        _snapshot_repo_or_self(identifier, require_cache = True),
    ) and (variant is None or (loaded_variant or "").casefold() == variant.casefold())


_REPLAY_LOAD_FIELDS = frozenset(
    {
        "max_seq_length",
        "max_seq_length_auto_derived",
        "chat_template_override",
        "cache_type_kv",
        "gpu_ids",
        "speculative_type",
        "spec_draft_n_max",
        "n_parallel",
        "n_batch",
        "n_ubatch",
        "load_mode",
        "spec_draft_cache_type",
        "ctx_checkpoints",
        "cache_ram",
        "tensor_parallel",
        "disable_vision",
        "engram_precision",
        "gpu_memory_mode",
        "gpu_layers",
        "n_cpu_moe",
        "tensor_split",
        "llama_extra_args",
        "reasoning_budget",
        "reasoning_budget_message",
    }
)
_PLACEMENT_FIELDS = (
    "gpu_memory_mode",
    "gpu_layers",
    "n_cpu_moe",
    "gpu_ids",
    "tensor_split",
    "tensor_parallel",
)


def _note_replay_launch(llama_backend, request: LoadRequest) -> None:
    from utils.openai_auto_switch_settings import (
        model_override_load_kwargs,
        resolve_override_for_load,
    )

    # Saved settings are re-read on reload, so a reset one must not come back from here.
    _, override = resolve_override_for_load(
        request.model_path,
        request._override_alias_id
        or request._advertised_id
        or _snapshot_repo_or_self(request.model_path, require_cache = True),
        request.gguf_variant,
    )
    owned = model_override_load_kwargs(override, is_gguf = True)
    fields = (request.model_fields_set & _REPLAY_LOAD_FIELDS) - owned.keys()
    llama_backend.replay_launch = request.model_dump(include = fields)


def _replay_load_kwargs(launch, override_kwargs) -> dict[str, Any]:
    kwargs = dict(launch["kwargs"])
    # A CPU fallback is per launch: reload with automatic placement.
    if launch.get("cpu_fallback"):
        for name in _PLACEMENT_FIELDS:
            kwargs.pop(name, None)
    if "gpu_ids" in override_kwargs:
        kwargs.pop("tensor_split", None)
    if "max_seq_length" in override_kwargs:
        kwargs.pop("max_seq_length_auto_derived", None)
    if "gpu_memory_mode" in override_kwargs:
        kwargs.pop("gpu_layers", None)
    if kwargs.get("llama_extra_args") and "llama_extra_args" not in override_kwargs:
        from utils.openai_auto_switch_settings import strip_args_shadowed_by
        kwargs["llama_extra_args"] = strip_args_shadowed_by(
            kwargs["llama_extra_args"],
            override_kwargs,
            strip_offload = override_kwargs.get("gpu_memory_mode") == "manual",
            strip_tensor_split = "gpu_ids" in override_kwargs,
            strip_load_mode = "load_mode" in override_kwargs,
            strip_load_mode_aliases = "load_mode" in override_kwargs,
        )
    return kwargs


async def _with_saved_settings(request: LoadRequest) -> LoadRequest:
    """``request`` with its unset fields filled from the model's saved launch settings, as auto-switch resolves them."""
    from core.inference.local_model_resolver import (
        local_target_is_gguf,
        resolve_local_gguf,
        resolve_trusted_cached_local_gguf,
    )
    from utils.openai_auto_switch_settings import (
        model_override_load_kwargs,
        resolve_override_for_load,
        stored_gpu_index_kind,
    )

    load_path, variant = request.model_path, request.gguf_variant
    alias = _snapshot_repo_or_self(load_path, require_cache = True)
    # A row may be keyed by the snapshot path; the scan also warms the index local_target_is_gguf reads.
    ref = f"{load_path}:{variant}" if variant else load_path
    local = resolve_trusted_cached_local_gguf(ref) or await asyncio.to_thread(
        resolve_local_gguf, ref
    )
    if local:
        from core.inference.openai_auto_download import looks_like_quant, split_model_ref

        # A bare id may resolve to a cached quant the load itself would not pick.
        named = variant or looks_like_quant(split_model_ref(load_path)[1])
        variant = (local[1] or variant) if named else None
        load_path = local[0]
        alias = local[2] or alias
    key, override = await asyncio.to_thread(resolve_override_for_load, load_path, alias, variant)
    if not override:
        return request
    is_gguf = await asyncio.to_thread(local_target_is_gguf, load_path, alias)
    sent = request.model_dump(include = request.model_fields_set)
    fill = {
        name: value
        for name, value in model_override_load_kwargs(override, is_gguf = is_gguf).items()
        if name not in sent
    }
    # A sent 4-bit choice is the engine precision (_managed_engine_request maps it only when none is set).
    if "load_in_4bit" in sent:
        fill.pop("engine_precision", None)
    # Placement is one choice: saved layers or split would contradict the sent mode or GPUs.
    if any(name in sent for name in _PLACEMENT_FIELDS):
        for name in _PLACEMENT_FIELDS:
            fill.pop(name, None)
    # A filled gpu_ids would strip the sent --device / --main-gpu (_gpu_ids_own_placement).
    if _extra_args_set_any_flag(request.llama_extra_args, _DEVICE_FLAGS):
        fill.pop("gpu_ids", None)
        fill.pop("tensor_split", None)
    if fill.get("llama_extra_args"):
        fill["llama_extra_args"] = _strip_inherited_extras(request, fill["llama_extra_args"])
    if fill.get("gpu_ids") and not await _override_gpu_ids_still_resolve(
        fill["gpu_ids"], stored_gpu_index_kind(override)
    ):
        fill.pop("gpu_ids", None)
        fill.pop("tensor_split", None)
    if not fill:
        return request
    filled = LoadRequest(**request.model_dump(exclude_unset = True), **fill)
    filled.__pydantic_private__ = dict(request.__pydantic_private__ or {})
    # Replay and the managed path check re-read the row by this alias: a repo id misses a snapshot-keyed one.
    filled._override_alias_id = key or alias
    return filled


def _snapshot_repo_or_self(model_id, require_cache = False):
    from core.inference.model_ids import hf_cache_repo_id

    repo = hf_cache_repo_id(model_id) if model_id else None
    # A caller's look-alike models--org--name/snapshots path outside the HF cache is not that repo.
    if repo and (not require_cache or _inside_hf_cache(model_id)):
        return repo
    return model_id


def _inside_hf_cache(path) -> bool:
    from utils.hf_cache_settings import known_hf_hub_caches

    target = os.path.normcase(os.path.abspath(str(path)))
    for root in known_hf_hub_caches():
        root = os.path.normcase(os.path.abspath(str(root)))
        try:
            if os.path.commonpath([root, target]) == root:
                return True
        except ValueError:
            continue
    return False


def _refuse_managed_custom_projector(
    extra_args: Optional[list[str]],
    identifier: Optional[str] = None,
    config_identifier: Optional[str] = None,
    variant: Optional[str] = None,
) -> None:
    """A pass-through path (projector, drafter, adapter, template, grammar...) skips account model
    access, so only the owner may name one. Values the owner already chose for this model pass."""
    from core.inference.llama_server_args import owner_only_path_args

    if not account_access.managed_account():
        return
    found = owner_only_path_args(extra_args)
    if not found:
        return
    owner_pairs = _owner_chosen_launch(identifier, config_identifier, variant)
    flags = list(dict.fromkeys(flag for flag, value in found if (flag, value) not in owner_pairs))
    if {"--mmproj", "-mm"} & set(flags):
        raise HTTPException(
            status_code = 403,
            detail = "A custom --mmproj path is available to this installation's owner only.",
        )
    if flags:
        raise HTTPException(
            status_code = 403,
            detail = f"File path options ({', '.join(flags)}) are available to this installation's owner only.",
        )


def _validate_native_gguf_companion(
    companion_path: str | None,
    gguf_path: str | None,
    label: str,
    *,
    allowed_subdirs: Collection[str] = (),
    mtp_search_root: str | Path | None = None,
) -> None:
    """Reject a companion GGUF (mmproj / MTP drafter) that a native-lease load
    would otherwise hand to llama-server: must be a regular file (no symlink
    escaping the leased directory) in a permitted location."""
    if not companion_path or not gguf_path:
        return
    import stat as _stat_module

    companion = Path(companion_path)
    gguf = Path(gguf_path)
    try:
        companion_lstat = os.lstat(companion)
    except OSError as exc:
        raise HTTPException(
            status_code = 400,
            detail = f"Native {label} is no longer accessible.",
        ) from exc
    if _stat_module.S_ISLNK(companion_lstat.st_mode) or not _stat_module.S_ISREG(
        companion_lstat.st_mode
    ):
        raise HTTPException(
            status_code = 400,
            detail = f"Native {label} must be a regular file.",
        )
    try:
        if not native_gguf_companion_parent_allowed(
            companion,
            gguf,
            allowed_subdirs = allowed_subdirs,
            mtp_search_root = mtp_search_root,
        ):
            location = (
                "beside the selected GGUF or in its companion directory"
                if allowed_subdirs
                else "next to the selected GGUF"
            )
            raise HTTPException(
                status_code = 400,
                detail = f"Native {label} must live {location}.",
            )
    except OSError as exc:
        raise HTTPException(
            status_code = 400,
            detail = f"Native {label} is no longer accessible.",
        ) from exc


def _loaded_is_local_model(
    llama_backend: LlamaCppBackend, native_grant_backed: bool, model_id: str | None
) -> bool:
    """Prefers the recorded load flag; older servers without it fall back to the filesystem."""
    if native_grant_backed:
        return True
    stored = getattr(llama_backend, "_is_local_model", None)
    if stored is not None:
        return bool(stored)
    return bool(model_id and is_local_path(model_id))


# (display label, companion subdir), keyed by the kinds llama_cpp._drafter_path_kind reports.
_DRAFTER_NATIVE_RULES = {
    "mtp": ("MTP drafter", "mtp"),
    "dspark": ("DSpark drafter", "dspark"),
    # dflash/ may be a user family name, so only root-level sidecars are in bounds.
    "dflash": ("DFlash drafter", None),
}


def _validate_native_mtp_drafter(
    companion_path: str | None,
    gguf_path: str | None,
    *,
    kind: str = "mtp",
    mtp_search_root: str | Path | None = None,
) -> None:
    """Checks every shard: llama-server opens sibling shards, so a later one could be a symlink out of bounds; kinds keep separate subdirectories."""
    if not companion_path or not gguf_path:
        return
    label, subdir = _DRAFTER_NATIVE_RULES[kind]
    shards, _ = colocated_split_shards(Path(companion_path))
    for shard in shards or [Path(companion_path)]:
        _validate_native_gguf_companion(
            str(shard),
            gguf_path,
            label,
            allowed_subdirs = (subdir,) if subdir else (),
            mtp_search_root = mtp_search_root,
        )


def _native_gguf_companion_usable(
    companion_path: str | None,
    gguf_path: str | None,
    *,
    kind: str = "mtp",
    mtp_search_root: str | Path | None = None,
    log_rejection: bool = False,
) -> bool:
    """Whether a native load would accept this drafter, as a predicate for
    reload dedup. Same rules, so the two cannot disagree."""
    try:
        _validate_native_mtp_drafter(
            companion_path, gguf_path, kind = kind, mtp_search_root = mtp_search_root
        )
    except HTTPException as exc:
        if log_rejection:
            logger.warning(
                "Dropping %s for native load: %s",
                _DRAFTER_NATIVE_RULES[kind][0],
                exc.detail,
            )
        return False
    return True


def _should_strip_split_mode(request: LoadRequest, backend_extra: Optional[list[str]]) -> bool:
    """Strip --split-mode only when the tensor toggle overrides it; row, none and layer modes survive."""
    fields_set = getattr(request, "model_fields_set", set())
    return "tensor_parallel" in fields_set and (
        request.tensor_parallel or resolve_tensor_parallel(backend_extra, False)
    )


def _should_strip_tensor_split(request: LoadRequest) -> bool:
    """Manual offload owns the split: promote extras into request.tensor_split before stripping them, and leave --split-mode alone."""
    return (
        getattr(request, "gpu_memory_mode", "auto") == "manual"
        and getattr(request, "gpu_layers", -1) >= 0
    )


def _strip_inherited_extras(
    request: LoadRequest,
    stored_args: list[str],
    effective_chat_template_override: Optional[str] = None,
) -> list[str]:
    """``stored_args`` without the flags that would beat a field ``request`` set in llama.cpp's last-wins parse."""
    # Strip only groups whose field was set; a bundled family template also strips --chat-template-file, else the stale arg shadows the bundled template.
    fields_set = getattr(request, "model_fields_set", set())
    # A matching inherited -c is the user's opt-in to exceed the fit estimate; keep it.
    from core.inference.llama_server_args import matches_explicit_ctx_override

    return strip_shadowing_flags(
        stored_args,
        strip_context = "max_seq_length" in fields_set
        and not matches_explicit_ctx_override(
            stored_args, getattr(request, "max_seq_length", None)
        ),
        strip_cache = "cache_type_kv" in fields_set,
        strip_spec = ("speculative_type" in fields_set or "spec_draft_n_max" in fields_set),
        strip_template = (
            "chat_template_override" in fields_set or effective_chat_template_override is not None
        ),
        strip_split_mode = _should_strip_split_mode(request, stored_args),
        # Manual per-GPU ratio emits its own --tensor-split; drop the inherited one (appended last wins), but keep the user's --split-mode choice.
        strip_tensor_split = _should_strip_tensor_split(request),
        # Manual emits its own --fit/--gpu-layers, so an inherited offload flag must not win last; auto keeps the user's -ngl. getattr: validate lacks fields.
        strip_offload = getattr(request, "gpu_memory_mode", "auto") == "manual",
        strip_reasoning_budget = "reasoning_budget" in fields_set,
        strip_reasoning_budget_message = "reasoning_budget_message" in fields_set,
        strip_batch = "n_batch" in fields_set,
        strip_ubatch = "n_ubatch" in fields_set,
        strip_ctx_checkpoints = "ctx_checkpoints" in fields_set,
        strip_cache_ram = "cache_ram" in fields_set,
        strip_spec_draft_cache = "spec_draft_cache_type" in fields_set,
        # The load mode also strips its deprecated aliases: a trailing one resets the mode.
        strip_load_mode = "load_mode" in fields_set,
        strip_load_mode_aliases = "load_mode" in fields_set,
    )


def _carry_preserved_tensor_intent(
    *, preserved: bool, same_model: bool, explicit_drop: bool
) -> bool:
    """Multi-GPU fallback carries over only to a same-model reload that does not explicitly drop tensor."""
    return preserved and same_model and not explicit_drop


def _is_explicit_tensor_drop(request: LoadRequest) -> bool:
    """Only an explicit non-tensor --split-mode is a drop; a bare tensor_parallel=false echo is not."""
    override = parse_split_mode_override(request.llama_extra_args)
    return override is not None and override.strip().lower() != "tensor"


def _unsloth_serving_fields(model_info: dict) -> dict:
    """What a non-GGUF load says about serving replies, for the replies that report it."""
    slots = model_info.get("parallel_slots")
    batches = model_info.get("can_batch")
    effective = None if slots is None or batches is None else (slots if batches else 1)
    return {
        "requested_parallel_slots": slots,
        "parallel_slots": effective,
        "context_length_enforced": model_info.get("context_length_enforced"),
        "context_length_fitted": _positive_int_or_none(model_info.get("context_length_fitted")),
        "context_unbounded_when_batched": bool(model_info.get("context_unbounded_when_batched")),
        "speculative_type": model_info.get("speculative_type"),
        "spec_draft_n_max": model_info.get("spec_draft_n_max"),
        "spec_draft_model": model_info.get("spec_draft_model"),
        "spec_drafter_kind": model_info.get("spec_drafter_kind"),
        "spec_fallback_reason": model_info.get("spec_fallback_reason"),
        "disable_vision": bool(model_info.get("disable_vision")),
        "vision_disabled_by_user": bool(model_info.get("vision_disabled_by_user")),
        **{
            f"{prefix}{name}": model_info.get(name, default)
            for name, default in (("reasoning_budget", -1), ("reasoning_budget_message", ""))
            for prefix in ("", "requested_")
        },
        "requested_n_ubatch": model_info.get("n_ubatch"),
        "requested_n_batch": model_info.get("n_batch"),
        "requested_cache_ram": model_info.get("cache_ram"),
    }


def _llama_runtime_fields(llama_backend: LlamaCppBackend) -> dict:
    """Runtime state shared by load, dedupe, and status; duplicates echo active settings."""
    from core.inference.chat_template_helpers import tts_voice_options

    fields = {
        name: getattr(llama_backend, name, getattr(llama_backend, f"_{name}", None))
        for name in _InferenceRuntimeFields.model_fields
        if hasattr(llama_backend, name) or hasattr(llama_backend, f"_{name}")
    }
    fields.update(
        engine = "auto",
        engine_parallelism = "tensor",
        engine_precision = "auto",
        **_MANAGED_ENGINE_LAUNCH_DEFAULTS,
        # Not MLX, so the MLX runtime fields report as absent.
        is_mlx = False,
        is_npu = False,
        npu_context_fit = None,
        npu_power_mode = None,
        npu_prefill_chunk_len = None,
        npu_img_pre_resize = None,
        speaks = False,
        mlx_kv_quant = None,
        mlx_kv_quant_requested = None,
        mlx_kv_bits = None,
        mlx_kv_bits_requested = None,
        mlx_kv_quant_eligibility = None,
        mlx_kv_quant_reason = None,
        mlx_kv_quant_note = None,
        mlx_int8_prefill = None,
        mlx_int8_prefill_requested = None,
        mlx_int8_prefill_reason = None,
        mlx_ane_prefill = None,
        mlx_ane_prefill_requested = None,
        mlx_ane_prefill_reason = None,
        mlx_fast_verify = None,
        mlx_fast_verify_requested = None,
        mlx_fast_verify_reason = None,
        mlx_offload = None,
        mlx_context_budget = None,
        spec_draft_model = None,
        chat_template_override_reason = None,
        context_length_enforced = True,
        context_length_fitted = None,
        context_unbounded_when_batched = False,
        # audio.cpp GGUFs load through the audio worker; llama-server serves only codec TTS.
        audio_family = None,
        audio_options = (
            tts_voice_options(getattr(llama_backend, "_audio_type", None))
            if getattr(llama_backend, "_is_audio", False)
            else None
        ),
        audio_workflows = None,
        audio_reference_text = None,
        audio_required_inputs = None,
        audio_request_inputs = None,
        audio_device_fallback = None,
        audio_options_by_workflow = None,
        audio_workflow_tasks = None,
        audio_server_task = None,
        audio_convert = None,
        audio_convert_route = None,
        audio_clone = None,
        audio_music = None,
        # Older/custom backend doubles predate this additive runtime field.
        preserve_thinking_default = bool(getattr(llama_backend, "preserve_thinking_default", False)),
        speculative_type = llama_backend.requested_spec_mode,
        requested_parallel_slots = (
            None if llama_backend.is_diffusion else llama_backend.requested_parallel_slots
        ),
        parallel_slots = (
            None if llama_backend.is_diffusion else llama_backend.effective_parallel_slots
        ),
        # What the load was INVOKED with; [] differs from None so a rollback does not inherit; getattr so the drift check's clear error is not pre-empted.
        requested_llama_extra_args = (
            None
            if llama_backend.is_diffusion
            else (
                None
                if getattr(llama_backend, "requested_extra_args", None) is None
                else list(llama_backend.requested_extra_args)
            )
        ),
    )
    unresolved = (
        set(_InferenceRuntimeFields.model_fields) - fields.keys() - {"requires_trust_remote_code"}
    )
    if unresolved:
        raise AttributeError(
            f"GGUF backend is missing runtime response fields: {sorted(unresolved)}"
        )
    return fields


def _live_carveout_advice(llama_backend: LlamaCppBackend) -> Optional[dict]:
    """Re-read here, not cleared on dismissal: the settings route holds no backend reference, and a resident reuse skips the launch-time gate."""
    advice = getattr(llama_backend, "last_carveout_advice", None)
    if not advice:
        return None
    try:
        from utils.igpu_carveout_notice_settings import notice_already_dismissed
        if notice_already_dismissed(advice.get("current_gb")):
            return None
    except Exception:
        # A failure here must not affect a load that succeeded, and showing the notice
        # once more is the safe side.
        pass
    return advice


def _gguf_load_response(
    llama_backend: LlamaCppBackend,
    status: str,
    model: str,
    *,
    display_name: Optional[str] = None,
    is_local_model: bool,
    inference_identifier: Optional[str] = None,
) -> LoadResponse:
    return LoadResponse(
        status = status,
        model = model,
        # Already-resident path leaves display_name unset; cached repos load from snapshot dirs.
        display_name = display_name or display_model_name(model) or model,
        is_lora = False,
        is_gguf = True,
        is_local_model = is_local_model,
        inference = load_inference_config(
            inference_identifier or llama_backend.model_identifier or model
        ),
        # Advisory, None on most loads; load_model sets it when weights outgrow fast memory.
        memory_warning = getattr(llama_backend, "last_load_warning", None),
        # Usually None: iGPU dedicated memory is below the weights; rechecked as resident loads return it.
        carveout_advice = _live_carveout_advice(llama_backend),
        **_llama_runtime_fields(llama_backend),
    )


def _gguf_request_intent(
    source: GgufLoadIntent,
    request: LoadRequest,
    *,
    chat_template_override: Optional[str],
    extra_args: Optional[list[str]],
    gpu_ids: Optional[list[int]],
    n_parallel: int,
    **changes,
) -> GgufLoadIntent:
    # ``dataclass_fields``, not ``vars``: same names, but no reliance on ``__dict__``.
    settings = {
        name: getattr(request, name)
        for name in (f.name for f in dataclass_fields(source))
        if hasattr(request, name) and (name != "hf_token" or source.hf_repo)
    }
    settings.update(
        n_ctx = request.max_seq_length,
        chat_template_override = chat_template_override,
        extra_args = extra_args,
        gpu_ids = gpu_ids,
        n_parallel = n_parallel,
        n_parallel_from_default = getattr(request, "n_parallel", None) is None,
    )
    settings.update(changes)
    return replace(source, **settings)


def _drafter_for_path(
    gguf_path: Optional[str],
    native_grant_backed: bool,
    *,
    kind: str = "mtp",
    log_native_fallback: bool = False,
    companion_roots: tuple[str, ...] = (),
) -> Optional[str]:
    """A rejected root drafter falls through to the in-bounds subdir copy, not to none; companion roots must match the launch or Apply reloads it every time."""
    if not gguf_path:
        return None
    detect = {"dspark": detect_dspark_file, "dflash": detect_dflash_file}.get(kind, detect_mtp_file)
    root = _local_gguf_companion_search_root(gguf_path, gguf_path)
    rejected = False
    accept = None
    if native_grant_backed:

        def accept(candidate):
            nonlocal rejected
            usable = _native_gguf_companion_usable(
                candidate,
                gguf_path,
                kind = kind,
                mtp_search_root = root,
                log_rejection = log_native_fallback,
            )
            rejected |= not usable
            return usable

    detected = next(
        (
            found
            for search_root in (companion_roots or (root,))
            if (found := detect(gguf_path, search_root = search_root, accept = accept))
        ),
        None,
    )
    if log_native_fallback and rejected and detected:
        logger.info(
            "Using %s subdirectory drafter for native load: %s",
            _DRAFTER_NATIVE_RULES[kind][0],
            detected,
        )
    return detected


def _path_load_companion_roots(model_identifier: str, native_grant_backed: bool) -> tuple[str, ...]:
    """A native grant covers one directory and is never widened, so it gets no companion roots."""
    if native_grant_backed or not model_identifier:
        return ()
    from core.inference.local_model_resolver import local_path_gguf_companion_roots

    return local_path_gguf_companion_roots(model_identifier)


def _native_mmproj_accept(candidate: str, gguf_path: str) -> bool:
    """Apply native projector authorization before discovery reads its header."""
    try:
        _validate_native_gguf_companion(candidate, gguf_path, "vision companion")
    except HTTPException:
        return False
    return True


def _native_drafter_accept(candidate: str, gguf_path: str, kind: str, search_root: str) -> bool:
    """Discovery must honor the native boundary: a sidecar read before rejection cannot be undone; same predicate as the rescan so passes agree."""
    return _native_gguf_companion_usable(
        candidate,
        gguf_path,
        kind = kind,
        mtp_search_root = search_root,
        log_rejection = True,
    )


def _mtp_draft_for_path(
    gguf_path: Optional[str],
    native_grant_backed: bool,
    *,
    log_native_fallback: bool = False,
    companion_roots: tuple[str, ...] = (),
) -> Optional[str]:
    return _drafter_for_path(
        gguf_path,
        native_grant_backed,
        log_native_fallback = log_native_fallback,
        companion_roots = companion_roots,
    )


def _dspark_draft_for_path(
    gguf_path: Optional[str],
    native_grant_backed: bool,
    *,
    log_native_fallback: bool = False,
    companion_roots: tuple[str, ...] = (),
) -> Optional[str]:
    return _drafter_for_path(
        gguf_path,
        native_grant_backed,
        kind = "dspark",
        log_native_fallback = log_native_fallback,
        companion_roots = companion_roots,
    )


def _dflash_draft_for_path(
    gguf_path: Optional[str],
    native_grant_backed: bool,
    *,
    log_native_fallback: bool = False,
    companion_roots: tuple[str, ...] = (),
) -> Optional[str]:
    return _drafter_for_path(
        gguf_path,
        native_grant_backed,
        kind = "dflash",
        log_native_fallback = log_native_fallback,
        companion_roots = companion_roots,
    )


def _active_gguf_intent(
    request: LoadRequest,
    llama_backend: LlamaCppBackend,
    *,
    model_identifier: str,
    chat_template_override: Optional[str],
    n_parallel: int,
    native_grant_backed: bool,
) -> GgufLoadIntent:
    backend_extra = list(llama_backend.extra_args or ())
    request_fields_set = getattr(request, "model_fields_set", set())
    inherits_extras = request.llama_extra_args is None
    if inherits_extras:
        effective_extra = strip_shadowing_flags(
            backend_extra,
            strip_split_mode = _should_strip_split_mode(request, backend_extra),
            strip_tensor_split = _should_strip_tensor_split(request),
            strip_offload = request.gpu_memory_mode == "manual",
        )
        # mirror _resolve_inherited_extra_args, or a stale inherited -b / -ub reads as equal
        batch_stripped_extra = strip_shadowing_flags(
            effective_extra,
            strip_context = False,
            strip_cache = False,
            strip_spec = False,
            strip_template = False,
            strip_split_mode = False,
            strip_reasoning_budget = "reasoning_budget" in request_fields_set,
            strip_reasoning_budget_message = "reasoning_budget_message" in request_fields_set,
            strip_batch = "n_batch" in request_fields_set,
            strip_ubatch = "n_ubatch" in request_fields_set,
            strip_ctx_checkpoints = "ctx_checkpoints" in request_fields_set,
            strip_cache_ram = "cache_ram" in request_fields_set,
            strip_spec_draft_cache = "spec_draft_cache_type" in request_fields_set,
            strip_load_mode = "load_mode" in request_fields_set,
            strip_load_mode_aliases = "load_mode" in request_fields_set,
        )
        # a strip that changed the list is an override, so the dedupe compares the stripped one
        batch_overrides_inherit = batch_stripped_extra != effective_extra
        effective_extra = batch_stripped_extra
    else:
        effective_extra = request.llama_extra_args
        batch_overrides_inherit = False
    source = llama_backend.last_load_intent or GgufLoadIntent(
        model_identifier = model_identifier,
        gguf_path = None if llama_backend.hf_repo else llama_backend.gguf_path,
        hf_repo = llama_backend.hf_repo,
        hf_variant = llama_backend.hf_variant,
    )
    # What the launch searched, recorded at load, not what one snapshot holds.
    _loaded_roots = tuple(getattr(llama_backend, "_openai_gguf_companion_roots", ()) or ())
    return _gguf_request_intent(
        source,
        request,
        model_identifier = model_identifier,
        # Unresolved variant: do not inherit the resident file or a quant switch is ignored.
        gguf_path = (
            source.gguf_path
            if is_ollama_manifest_ref(model_identifier)
            or model_identifier.lower().endswith(".gguf")
            else None
        ),
        hf_variant = request.gguf_variant or source.hf_variant,
        chat_template_override = chat_template_override,
        extra_args = effective_extra,
        gpu_ids = request.gpu_ids,
        n_parallel = n_parallel,
        preserve_multi_gpu_on_layer = (
            llama_backend.layer_preserves_tensor_intent and not _is_explicit_tensor_drop(request)
        ),
        mtp_draft_path = _mtp_draft_for_path(
            llama_backend.gguf_path, native_grant_backed, companion_roots = _loaded_roots
        ),
        dspark_draft_path = _dspark_draft_for_path(
            llama_backend.gguf_path, native_grant_backed, companion_roots = _loaded_roots
        ),
        dflash_draft_path = _dflash_draft_for_path(
            llama_backend.gguf_path, native_grant_backed, companion_roots = _loaded_roots
        ),
        compare_mtp_draft = True,
        extra_args_inherited = inherits_extras and not batch_overrides_inherit,
    )


def _public_model_identifier(requested: str, resolved: str) -> str:
    return requested if is_ollama_manifest_ref(requested) else resolved


def _canonical_model_identity(model_id: Optional[str]) -> str:
    """Case-folded *model_id*, reading an HF cache snapshot path as its ``org/name`` repo id.
    Other local paths stay distinct: two files sharing a stem are two models."""
    from core.inference.model_ids import hf_cache_repo_id

    if not model_id:
        return ""
    return (hf_cache_repo_id(model_id) or str(model_id)).lower()


def _as_ollama_mlx_request(request):
    """*request* advertised as the Ollama MLX tag whose checkpoint path it names. The build happens
    under the load's lease, on its own executor: a lease held by a running load must not park a
    default-executor thread here."""
    from hub.services.models.ollama import ollama_mlx_ref_for_path

    # A leased request is authorized only once its lease verifies.
    if getattr(request, "native_path_lease", None):
        return request
    ref = isinstance(request.model_path, str) and ollama_mlx_ref_for_path(request.model_path)
    if not ref or not hasattr(request, "_advertised_id") or request._advertised_id:
        return request
    try:
        public_id = ollama_model_ref_public_id(ref)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code = 400, detail = redact_native_paths(str(exc))) from exc
    resolved = request.model_copy()
    resolved._advertised_id = public_id
    return resolved


def _as_ollama_manifest_request(request):
    """*request* with a materialized Ollama ``.gguf`` link rewritten to the tag that produced it."""
    from hub.services.models.ollama import ollama_manifest_ref_for_path, ollama_model_ref_files

    # Authorized requests keep their path: a tag may now name weights the check never saw.
    if account_access.managed_account() or getattr(request, "native_path_lease", None):
        return request
    ref = ollama_manifest_ref_for_path(request.model_path)
    if not ref or ref == request.model_path:
        return request
    try:
        ollama_model_ref_files(ref)
    except Exception:
        # A tag whose manifest no longer reads is no improvement on a link that still resolves.
        return request
    return request.model_copy(update = {"model_path": ref})


def _as_local_scan_folder_request(request, owner_session: bool):
    """*request* with a repo id whose GGUF copy sits outside the active hub cache (e.g. a scan folder) rewritten to it."""
    from core.inference.local_model_resolver import _is_abs_path_id, resolve_local_gguf
    from core.inference.model_ids import hf_cache_repo_id

    identifier = (request.model_path or "").strip()
    # Bare names mean unsloth/<name> remotely; a same-stemmed local file must not win them.
    if (
        not identifier
        or "/" not in identifier
        or is_ollama_manifest_ref(identifier)
        or _is_abs_path_id(identifier)
    ):
        return request
    # Owner session only (as _refused_repo_cached_gguf); a native lease names one exact artifact.
    if not owner_session or getattr(request, "native_path_lease", None):
        return request
    wanted = f"{identifier}:{request.gguf_variant}" if request.gguf_variant else identifier
    try:
        resolved = resolve_local_gguf(wanted)
    except Exception:
        return request
    if resolved is None:
        return request
    load_path, variant = str(resolved[0]), resolved[1]
    # Only a GGUF snapshot of this repo: its path maps back to the repo id (status, unload, consent).
    if not variant or (hf_cache_repo_id(load_path) or "").lower() != identifier.lower():
        return request
    # A repo directly in the active hub cache already loads by repo id without downloading.
    try:
        from hub.utils.hf_cache_state import same_existing_path
        from routes.models import _resolve_hf_cache_dir

        repo_dir = next(p for p in Path(load_path).parents if p.name.startswith("models--"))
        if same_existing_path(repo_dir.parent, Path(_resolve_hf_cache_dir())):
            return request
    except Exception:
        return request
    logger.info(
        "Resolved repo id '%s' to local path %s instead of downloading",
        identifier,
        load_path,
    )
    return request.model_copy(update = {"model_path": load_path, "gguf_variant": variant})


def _names_ollama_tag(path: str) -> bool:
    return is_ollama_manifest_ref(path) or any(
        part in (".studio_links", "ollama_links") for part in Path(path).parts
    )


def _acquire_ollama_lease(model_path: str, native_path_lease):
    """The GGUF tag's lease, or an MLX tag's whose checkpoint path *model_path* is, else None."""
    from hub.services.models.ollama import acquire_ollama_mlx_ref, ollama_mlx_ref_for_path

    if is_ollama_manifest_ref(model_path):
        return acquire_ollama_model_ref(model_path)
    ref = not native_path_lease and ollama_mlx_ref_for_path(model_path)
    return acquire_ollama_mlx_ref(ref) if ref else None


async def _lease_ollama_model_ref(
    request: LoadRequest | ValidateModelRequest, *, operation: str, stack: ExitStack
) -> Optional[str]:
    path = request.model_path
    # Only Ollama tags take the lease pool: an unrelated load must not queue behind a held lease.
    if not isinstance(path, str) or not _names_ollama_tag(path):
        return None
    loop = asyncio.get_running_loop()
    lease_future = loop.run_in_executor(
        _OLLAMA_LEASE_EXECUTOR,
        run_as,
        current_account(),
        _acquire_ollama_lease,
        request.model_path,
        getattr(request, "native_path_lease", None),
    )
    try:
        lease = await asyncio.shield(lease_future)
    except asyncio.CancelledError:

        def _release_cancelled_lease(done):
            try:
                if done.result() is not None:
                    done.result().release()
            except BaseException:
                pass

        lease_future.add_done_callback(_release_cancelled_lease)
        raise
    except (OSError, ValueError) as exc:
        logger.warning("inference.ollama_materialize_failed: %s", exc)
        raise HTTPException(
            status_code = 400,
            detail = redact_native_paths(str(exc)),
        ) from exc
    if lease is None:
        return None
    stack.callback(lease.release)
    # An MLX tag loads by its checkpoint path, which the request already names.
    return lease.path if is_ollama_manifest_ref(request.model_path) else None


def _defers_access_to_native_grant(request) -> bool:
    """A native selection sends a label, so the check waits for the lease's canonical path."""
    return bool(
        account_access.managed_account()
        and getattr(request, "native_path_lease", None)
        and not is_ollama_manifest_ref(request.model_path)
    )


def _resolve_model_identifier_for_request(
    request: LoadRequest | ValidateModelRequest,
    *,
    operation: str,
    resolved_ollama_path: Optional[str] = None,
) -> tuple[str, str, bool]:
    if is_ollama_manifest_ref(request.model_path):
        # The read-only scan returns an opaque manifest ref; the load path does the .gguf link write.
        if resolved_ollama_path is None:
            try:
                resolved_ollama_path = materialize_ollama_model_ref(request.model_path)
            except ValueError as exc:
                logger.warning("inference.ollama_materialize_failed: %s", exc)
                raise HTTPException(
                    status_code = 400,
                    detail = redact_native_paths(str(exc)),
                ) from exc
        return resolved_ollama_path, Path(resolved_ollama_path).name, False
    if not request.native_path_lease:
        return request.model_path, request.model_path, False
    try:
        grant = verify_native_path_lease(
            request.native_path_lease,
            operation = operation,
            expected_kind = "model",
            expected_path_type = "file",
            allowed_suffixes = (".gguf",),
        )
    except NativePathLeaseError as exc:
        # Client-fixable lease error: keep the actionable message but redact paths.
        logger.warning("inference.native_path_lease_failed: %s", exc)
        raise HTTPException(
            status_code = 400,
            detail = redact_native_paths(str(exc)),
        ) from exc
    display_label = grant.display_label or Path(request.model_path).name or "Native model"
    return str(grant.canonical_path), display_label, True


# GGUF inference backend (llama-server)
_llama_cpp_backend = LlamaCppBackend()
register_serving_backend(_llama_cpp_backend)


def get_llama_cpp_backend() -> LlamaCppBackend:
    slot = routed_slot.get()
    return slot.llama if slot is not None else _llama_cpp_backend
