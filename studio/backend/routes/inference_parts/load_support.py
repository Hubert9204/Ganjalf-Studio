# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Helpers for loading and unloading: GPU ids and placement, native audio placement, inherited load flags, error messages, active-generation guards and unload predicates.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.


async def _override_gpu_ids_still_resolve(
    gpu_ids: List[int], stored_index_kind: Optional[str] = "physical"
) -> bool:
    """Checks the pin's stored index space first: Vulkan ordinals and CUDA ids name different devices."""
    try:
        from utils.hardware import DeviceType, get_device
        from utils.hardware.hardware import resolve_requested_gpu_ids

        # One hop: resolve_requested_gpu_ids() calls get_device() and waits on the detection lock.
        def _device_and_resolution() -> tuple[object, bool, list]:
            is_vulkan = LlamaCppBackend._is_vulkan_backend()
            return (
                get_device(),
                is_vulkan,
                resolve_requested_gpu_ids(gpu_ids, is_vulkan = is_vulkan),
            )

        device, is_vulkan, resolved = await asyncio.to_thread(_device_and_resolution)
        from utils.hardware.hardware import current_gpu_index_kind

        current_kind = await asyncio.to_thread(current_gpu_index_kind, is_vulkan)
        if stored_index_kind is not None and stored_index_kind != current_kind:
            return False
        if device == DeviceType.XPU and not is_vulkan:
            # Rejected outright on XPU.
            return False
        if is_vulkan and resolved:
            # Vulkan ordinals are their own index space, so presence needs the ggml probe.
            binary = LlamaCppBackend._find_llama_server_binary()
            if binary:
                probed = {
                    gpu[0]
                    for gpu in await asyncio.to_thread(LlamaCppBackend._get_gpu_memory, binary)
                }
                if not {int(gpu_id) for gpu_id in resolved}.issubset(probed):
                    return False
        return True
    except Exception:
        return False


def _reject_draft_device_with_gpu_ids(
    gpu_ids: Optional[List[int]],
    extra_args: Optional[list[str]],
    *,
    gpu_ids_are_vulkan_ordinals: bool,
) -> None:
    """Reject a physical drafter pin beside Vulkan-ordinal main placement."""
    if not gpu_ids or not gpu_ids_are_vulkan_ordinals:
        return
    draft_device = _extra_args_draft_device_pin(extra_args)
    if draft_device is not None:
        raise HTTPException(
            status_code = 400,
            detail = (
                f"A draft-model device override ('{draft_device}') cannot be combined "
                "with explicit gpu_ids: it would place the speculative drafter outside "
                "the pinned GPUs the training guard budgeted. Remove the draft-device "
                "flag to follow gpu_ids, or set it to none."
            ),
        )


_DIFFUSION_KIND_UNSET = object()


async def _resolve_gguf_gpu_ids_for_request(
    config: ModelConfig,
    gpu_ids: Optional[List[int]],
    *,
    diffusion_kind: Optional[bool] | object = _DIFFUSION_KIND_UNSET,
) -> tuple[Optional[List[int]], bool]:
    """Validate GGUF GPU IDs and report whether they are Vulkan ordinals."""
    if not gpu_ids:
        return None, False

    from utils.hardware import DeviceType, get_device
    from utils.hardware.hardware import resolve_requested_gpu_ids

    llama_backend = get_llama_cpp_backend()
    is_vulkan_build = await asyncio.to_thread(llama_backend.is_vulkan_build)
    if diffusion_kind is _DIFFUSION_KIND_UNSET:
        diffusion_kind = memory_estimate._classify_diffusion_gguf(config)
    confirmed_diffusion = diffusion_kind is True
    definitively_non_diffusion = diffusion_kind is False
    # Off-loop: get_device() waits on the detection lock, i.e. the cold torch import.
    device = await asyncio.to_thread(get_device)
    lacks_gpu_lib = getattr(llama_backend, "_backend_lacks_gpu_lib", None)

    # ROCm is DeviceType.CUDA internally (torch.cuda.*), so this accepts CUDA and ROCm physical IDs.
    diffusion_physical_ids_supported = device == DeviceType.CUDA
    if confirmed_diffusion and not diffusion_physical_ids_supported:
        raise HTTPException(
            status_code = 400,
            detail = (
                "GPU selection (gpu_ids) for DiffusionGemma requires CUDA or ROCm. "
                "Omit gpu_ids on this host."
            ),
        )

    if confirmed_diffusion and is_vulkan_build:
        raise HTTPException(
            status_code = 400,
            detail = (
                "GPU selection (gpu_ids) is not supported for a DiffusionGemma "
                "GGUF on a Vulkan llama.cpp build: the picker uses Vulkan ordinals, "
                "which have no defined mapping to CUDA physical indices. Omit gpu_ids "
                "to use the default device."
            ),
        )

    ids_are_vulkan_ordinals = is_vulkan_build

    if device == DeviceType.XPU and not ids_are_vulkan_ordinals:
        raise HTTPException(
            status_code = 400,
            detail = (
                "GPU selection (gpu_ids) is not supported on Intel XPU. "
                "Omit gpu_ids to use all devices."
            ),
        )

    if (
        device == DeviceType.CUDA
        and not ids_are_vulkan_ordinals
        and definitively_non_diffusion
        and callable(lacks_gpu_lib)
        and await asyncio.to_thread(lacks_gpu_lib)
    ):
        raise HTTPException(
            status_code = 400,
            detail = (
                f"Requested gpu_ids {list(gpu_ids)} but the llama.cpp build has "
                "no GPU backend (CPU-only build); it would ignore the pin and run "
                "on CPU. Omit gpu_ids to run on CPU."
            ),
        )

    try:
        resolved = resolve_requested_gpu_ids(
            gpu_ids,
            is_vulkan = ids_are_vulkan_ordinals,
        )
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc

    if ids_are_vulkan_ordinals and resolved:
        binary = LlamaCppBackend._find_llama_server_binary()
        if binary:
            probed = {
                gpu[0] for gpu in await asyncio.to_thread(LlamaCppBackend._get_gpu_memory, binary)
            }
            wanted = {int(gpu_id) for gpu_id in resolved}
            if not wanted.issubset(probed):
                raise HTTPException(
                    status_code = 400,
                    detail = (
                        f"Requested Vulkan GPU ordinal(s) {sorted(wanted)} not "
                        f"present. Available Vulkan devices: {sorted(probed)}."
                    ),
                )

    return resolved, ids_are_vulkan_ordinals


class _LoadPlacement(NamedTuple):
    requested_gpu_ids: Optional[List[int]]
    resolved_gpu_ids: Optional[List[int]]
    gpu_ids_are_vulkan_ordinals: bool
    diffusion_kind: Optional[bool]
    native_required_gb: Optional[float] = None
    native_post_handoff_free_gb: Optional[dict[int, float]] = None


class _NativeAudioAvailability(NamedTuple):
    effective_free_gb: dict[int, float]
    reclaimable_gpu_gb: dict[int, float]
    owner_snapshot: tuple[Optional[str], int] = (None, 0)
    # The owner whose memory is credited, when not the last claimant (owner_snapshot[0]).
    credited_owner: Optional[str] = None

    @property
    def credited(self) -> Optional[str]:
        return self.credited_owner or self.owner_snapshot[0]


def _visible_gpu_memory_gb() -> dict[int, tuple[float, float]]:
    """(free, total) GiB per visible GPU, read fresh, keyed as GPU selection keys them."""
    import utils.hardware as hardware
    from utils.hardware import gpu_query

    with gpu_query.fresh_reads():
        utilization = hardware.get_visible_gpu_utilization()
    live: dict[int, tuple[float, float]] = {}
    for device in utilization.get("devices", []):
        try:
            index = int(device["index"])
            total = float(device["vram_total_gb"])
            used = float(device["vram_used_gb"])
        except (KeyError, TypeError, ValueError):
            continue
        live[index] = (max(total - used, 0.0), total)
    return live


def _native_audio_post_handoff_free_gb(
    outgoing: Optional[str] = None,
) -> Optional[_NativeAudioAvailability]:
    """Free VRAM after the outgoing Studio owner (``outgoing``, default the last claimant) is torn down, or ``None``.

    Only memory attributable to a backend this CHAT handoff provably evicts is
    credited.  Training, STT, export and unknown/external processes remain in
    the live-used figure.  Missing attribution fails closed.
    """
    import utils.hardware as hardware
    from core.inference.gpu_arbiter import CHAT, DIFFUSION, VIDEO, holds, owner_snapshot

    outgoing_owner = owner_snapshot()
    if (
        outgoing is None
        and outgoing_owner[0] in (DIFFUSION, VIDEO)
        and routed_slot.get() is None
        and holds(CHAT)
    ):
        # A primary load replaces the chat model; an image or video model claimed after it may stay beside.
        chat = _native_audio_post_handoff_free_gb(CHAT)
        if chat is not None:
            return chat
    owner = outgoing or outgoing_owner[0]
    live: dict[int, tuple[float, float]] = {}
    reclaimable: dict[int, float] = {}

    def _read_live() -> bool:
        live.clear()
        live.update(_visible_gpu_memory_gb())
        return bool(live)

    def _merge_report(reported) -> bool:
        if not isinstance(reported, dict):
            return False
        try:
            parsed = {
                int(index): max(float(value), 0.0)
                for index, value in reported.items()
                if int(index) in live
            }
        except (TypeError, ValueError, OverflowError):
            return False
        if any(value >= 1_000_000 for value in parsed.values()):
            return False
        for index, value in parsed.items():
            reclaimable[index] = reclaimable.get(index, 0.0) + value
        return True

    if owner == CHAT:
        # llama-server contributes only its stable startup model-buffer floor.
        backend = get_inference_backend()
        worker_snapshot = None
        if getattr(backend, "active_model_name", None):
            worker_snapshot = getattr(backend, "post_handoff_gpu_availability_gb", lambda: None)()
        if worker_snapshot is not None:
            free_by_index, total_by_index, worker_reclaimable = worker_snapshot
            live = {
                int(index): (float(free), float(total_by_index[index]))
                for index, free in free_by_index.items()
                if index in total_by_index
            }
            if not live:
                return None
            _merge_report(worker_reclaimable)
        elif not _read_live():
            return None
        llama_backend = get_llama_cpp_backend()
        if getattr(llama_backend, "is_loaded", False):
            _merge_report(getattr(llama_backend, "reclaimable_gpu_memory_gb", lambda: None)())
    elif owner in (DIFFUSION, VIDEO):
        # Hold the generation barrier across both readings so freed activations are not double counted.
        if owner == DIFFUSION:
            from core.inference.diffusion_engine_router import get_active_diffusion_engine
            media_backend = get_active_diffusion_engine()
        else:
            from core.inference.video import get_video_backend
            media_backend = get_video_backend()
        generate_lock = getattr(media_backend, "_generate_lock", None)
        state_lock = getattr(media_backend, "_lock", None)
        if generate_lock is None or state_lock is None:
            return None
        acquired = generate_lock.acquire(blocking = False)
        if not acquired:
            return None
        try:
            with state_lock:
                # begin_load publishes before replacing state; sampling the old state would overspend.
                if getattr(media_backend, "_loading", None) is not None:
                    return None
                if owner == DIFFUSION and (
                    getattr(media_backend, "_pending_server", None) is not None
                    or int(getattr(media_backend, "_stopping_servers", 0) or 0) > 0
                ):
                    return None
                state = getattr(media_backend, "_state", None)
                if state is None or not _read_live():
                    return None
                if hasattr(state, "server"):
                    # Native sd.cpp owns VRAM in a child; only its startup floor is attributable.
                    server = getattr(state, "server", None)
                    if (
                        server is None
                        or getattr(media_backend, "_cpu_backend_forced", False)
                        or "--offload-to-cpu" in tuple(getattr(state, "offload_flags", ()) or ())
                    ):
                        return None
                    reported = getattr(server, "reclaimable_params_vram_gb", lambda _gpu: None)(
                        getattr(state, "physical_gpu_id", None)
                    )
                    if not _merge_report(reported):
                        return None
                else:
                    import torch

                    device_type = hardware.get_device()
                    if device_type == hardware.DeviceType.CUDA:
                        device_module = torch.cuda
                    elif device_type == hardware.DeviceType.XPU:
                        device_module = torch.xpu
                    else:
                        return None
                    memory_reserved = getattr(device_module, "memory_reserved", None)
                    device_count = int(device_module.device_count())
                    if not callable(memory_reserved) or device_count <= 0:
                        return None
                    physical_ids = hardware.get_parent_visible_gpu_ids()
                    if not physical_ids:
                        physical_ids = sorted(live) if len(live) == device_count else None
                    if not physical_ids or len(physical_ids) < device_count:
                        return None
                    reclaimable = {
                        int(physical_ids[ordinal]): max(
                            int(memory_reserved(ordinal)) / float(1024**3), 0.0
                        )
                        for ordinal in range(device_count)
                    }
        except Exception as exc:
            logger.warning("Could not attribute resident media GPU memory: %s", exc)
            return None
        finally:
            generate_lock.release()
    else:
        return None

    # Fail closed on a concurrent media handoff or unload.
    if owner_snapshot() != outgoing_owner:
        return None
    if not any(value > 0 for value in reclaimable.values()):
        return None
    return _NativeAudioAvailability(
        effective_free_gb = {
            index: min(free + reclaimable.get(index, 0.0), total)
            for index, (free, total) in live.items()
        },
        reclaimable_gpu_gb = reclaimable,
        owner_snapshot = outgoing_owner,
        credited_owner = owner,
    )


def _wait_for_native_audio_gpu_free_gb(
    gpu_index: int,
    required_gb: float,
    *,
    max_wait: float = 5.0,
    interval: float = 0.25,
) -> bool:
    """Wait until an evicted media backend's credited VRAM is actually free."""
    from utils.hardware import get_visible_gpu_utilization

    deadline = time.monotonic() + max(max_wait, 0.0)
    while True:
        try:
            from utils.hardware import gpu_query
            with gpu_query.fresh_reads():
                devices = get_visible_gpu_utilization().get("devices", [])
            for device in devices:
                if int(device["index"]) != int(gpu_index):
                    continue
                total = float(device["vram_total_gb"])
                used = float(device["vram_used_gb"])
                if max(total - used, 0.0) >= required_gb:
                    return True
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(interval, remaining))


async def _unload_llama_before_standard_load(llama_backend) -> None:
    """Tear down llama-server and wait for asynchronous driver VRAM reclaim.

    Unloads even when nothing is loaded, under the lock that every GGUF load and a terminal
    Metal retirement's cleanup (_release_after_terminal_retirement) hold: the unload advances
    the epoch, so a cleanup still pending sees this load replaced the retired server, and one
    already past its check finishes first."""

    def handoff():
        # getattr: a stand-in backend has no load to order against.
        lock = getattr(llama_backend, "_serial_load_lock", None)
        if lock is not None:
            # As the unload would: a recovery reload holding the lock stops instead of finishing.
            llama_backend._cancel_event.set()
        with lock or nullcontext():
            was_loaded = llama_backend.is_loaded
            if not was_loaded and lock is None:
                return None, None
            if was_loaded:
                logger.info("Unloading GGUF model before loading Unsloth model")
            kill_started = time.monotonic()
            llama_backend.unload_model()
            # Read under the lock: a baseline from an older kill is stale.
            killed = (getattr(llama_backend, "_last_kill_monotonic", 0.0) or 0.0) >= kill_started
            if not killed:
                # A starting or recovering server that was killed is waited for like a loaded one.
                return (kill_started, None) if was_loaded else (None, None)
            return kill_started, getattr(llama_backend, "_last_kill_vram_baseline", None)

    kill_started, baseline = await asyncio.to_thread(handoff)
    if kill_started is None:
        return
    # Baseline: wait for the server's VRAM to show freed, not two equal pre-release samples.
    await asyncio.to_thread(
        llama_backend._wait_for_vram_settle,
        since_kill = kill_started,
        baseline = baseline,
    )


def _spec_fallback_binary_changed(llama_backend) -> Optional[bool]:
    """Only binary_no_mtp and binary_outdated can be repaired by reloading; a replacement must still
    pass."""
    if getattr(llama_backend, "spec_fallback_reason", None) not in (
        "binary_no_mtp",
        "binary_outdated",
    ):
        return None
    try:
        return bool(llama_backend.spec_binary_fallback_can_retry())
    except Exception:
        return None


def _spec_probe_retry_pending(llama_backend) -> Optional[bool]:
    """Mirrors the inconclusive-probe arm of _runtime_matches_intent; reloads once the probe is decisive."""
    if not getattr(llama_backend, "_capability_probe_inconclusive", False):
        return False
    if getattr(llama_backend, "_is_diffusion", False):
        return False
    try:
        return not llama_backend.probe_server_capabilities().get("mtp_probe_inconclusive")
    except Exception:
        return None


def _diffusion_split_supported(llama_backend) -> Optional[bool]:
    """Whether a resident diffusion runner now honours --ngl, so a reload can apply a split it dropped."""
    if not getattr(llama_backend, "_is_diffusion", False):
        return None
    try:
        return bool(llama_backend.diffusion_split_supported())
    except Exception:
        return None


def _audio_probe_pending(llama_backend) -> bool:
    """Blocks reuse until the audio probe runs; nothing else re-probes if the client skips /load."""
    return not getattr(llama_backend, "_audio_probed", True)


def _gpu_placement_paravirtual() -> Optional[bool]:
    """On a paravirtual Metal device every placement is rewritten to CPU, so raw placement cannot differ."""
    try:
        from core.inference.llama_cpp import _metal_device_is_paravirtual
        return bool(_metal_device_is_paravirtual())
    except Exception:
        return None


def _arch_gate_dropped_tensor_parallel(llama_backend) -> Optional[bool]:
    """True when the arch gate rewrote a tensor-parallel request to layer mode, which must still match."""
    try:
        return bool(llama_backend._arch_gate_dropped_tensor_parallel)
    except Exception:
        return None


def _spec_dspark_sidecar_absent(llama_backend) -> Optional[bool]:
    """An absent DSpark sidecar is permanent for most repos; reloading it would relaunch the same server."""
    try:
        return bool(llama_backend._dspark_sidecar_absent)
    except Exception:
        return None


def _spec_dflash_retry_pending(llama_backend) -> Optional[bool]:
    """A retryable DFlash sidecar fetch failure, which Auto records no spec_fallback_reason for."""
    try:
        return bool(llama_backend._dflash_retry_needed)
    except Exception:
        return None


class _NoParallelRequest:
    """A stand-in for a load that named no slot count, for reading the default."""

    n_parallel = None


def _resolve_parallel_slots(request, fastapi_request: Optional[Request]) -> int:
    if request.n_parallel is not None:
        return request.n_parallel
    state = getattr(getattr(fastapi_request, "app", None), "state", None)
    return getattr(state, "llama_parallel_slots", 1)


def _effective_parallel_slots(n_parallel: int, *, diffusion_kind: Optional[bool] = None) -> int:
    """Slots a launch really serves: one without --kv-unified, and always one for diffusion runners."""
    if n_parallel <= 1:
        return max(1, n_parallel)
    if diffusion_kind is True:
        return 1  # allow-slot-clamp: diffusion never receives --parallel
    try:
        caps = LlamaCppBackend.probe_server_capabilities()
        if caps.get("found") and not caps.get("supports_kv_unified"):
            return 1  # allow-slot-clamp: mirrors the load_model clamp
    except Exception as exc:
        # Unreadable capabilities never refuse: keep the ask.
        logger.warning("Could not probe llama-server slots: %s", exc)
    return n_parallel


async def _prepare_load_placement(
    config: ModelConfig,
    request: LoadRequest | ValidateModelRequest,
    extra_args: Optional[list[str]],
) -> _LoadPlacement:
    requested = request.gpu_ids or None
    if not config.is_gguf:
        return _LoadPlacement(requested, None, False, False)
    diffusion_kind = memory_estimate._classify_diffusion_gguf(config)
    resolved, is_vulkan = await _resolve_gguf_gpu_ids_for_request(
        config, requested, diffusion_kind = diffusion_kind
    )
    _reject_draft_device_with_gpu_ids(resolved, extra_args, gpu_ids_are_vulkan_ordinals = is_vulkan)
    return _LoadPlacement(requested, resolved, is_vulkan, diffusion_kind)


def _audio_intent_gguf_refusal(config, request) -> Optional[str]:
    """Refuses a GGUF sent with audio_device unless it is a speech-codec model; judged from the header."""
    if getattr(request, "audio_device", None) is None:
        return None
    path = getattr(config, "gguf_file", None)
    verified = getattr(config, "gguf_verified", None)
    if not path and verified:
        path = verified[2]
    repo = getattr(config, "gguf_hf_repo", None)
    variant = getattr(config, "gguf_variant", None)
    if not path and repo and variant:
        try:
            from hub.utils.gguf import resolve_local_gguf_path
            path = resolve_local_gguf_path(repo, variant)
        except Exception:  # noqa: BLE001 - unresolvable locally: nothing to judge yet
            path = None
    if not path or not Path(path).is_file():
        return None
    from hub.services.models.catalog_classification import _arch_to_audio_type
    from utils.gguf_archs import is_audio_cpp_gguf_architecture, is_speech_gguf_architecture
    from utils.models.gguf_metadata import read_gguf_architecture, read_gguf_tts_audio_type

    arch = read_gguf_architecture(str(path))
    if arch is None or is_speech_gguf_architecture(arch) or is_audio_cpp_gguf_architecture(arch):
        # Unreadable, or a speech arch the chat gate already refuses with its own message.
        return None
    if read_gguf_tts_audio_type(str(path)) or _arch_to_audio_type(
        arch, (config.identifier, Path(path).name)
    ):
        return None
    return (
        f"This GGUF is not an audio model (architecture '{arch}'), so the Audio page cannot run it. "
        "Load it from Chat instead."
    )


from core.inference.audio_cpp_failures import estimate_resident_gb as audio_cpp_resident_gb


def _native_audio_cpu_load(config, request) -> bool:
    """Gated on audio type: a chat model cannot send audio_device to skip the VRAM guards."""
    from core.inference.audio_device import audio_load_runs_on_cpu
    from core.inference.native_audio import NATIVE_AUDIO_TYPES

    audio_type = getattr(config, "audio_type", None)
    return audio_type in NATIVE_AUDIO_TYPES and audio_load_runs_on_cpu(
        audio_type, getattr(request, "audio_device", None), getattr(config, "audio_cpp", None)
    )


def _resident_audio_placement_matches(backend, request) -> bool:
    """Reads the resident entry; entries without a placement key are read as GPU, as those loads were."""
    from core.inference.audio_device import audio_load_runs_on_cpu
    from core.inference.native_audio import NATIVE_AUDIO_TYPES

    resident = backend.models.get(backend.active_model_name, {})
    audio_type = resident.get("audio_type")
    if audio_type not in NATIVE_AUDIO_TYPES:
        return True
    if resident.get("audio_cpu_only"):
        # A CPU-only package lands on the CPU whatever the device, so no request moves it.
        return True
    device = getattr(request, "audio_device", None)
    if resident.get("audio_device_fallback") == "cpu":
        # Its GPU start failed: Auto would land on the CPU again, so only a pinned GPU reloads.
        from core.inference.audio_device import audio_device_default, normalize_audio_device
        return (
            normalize_audio_device(device) != "gpu" if device else audio_device_default() != "gpu"
        )
    return bool(resident.get("audio_cpu", False)) == audio_load_runs_on_cpu(audio_type, device)


def _resident_audio_holds_no_gpu(backend) -> bool:
    """True only for native audio recorded as CPU-placed, so only a real CPU placement skips the arbiter."""
    from core.inference.native_audio import NATIVE_AUDIO_TYPES

    resident = backend.models.get(backend.active_model_name, {})
    return resident.get("audio_type") in NATIVE_AUDIO_TYPES and bool(
        resident.get("audio_cpu", False)
    )


async def _preflight_native_audio_placement(
    config: ModelConfig, request: LoadRequest | ValidateModelRequest, placement: _LoadPlacement
) -> _LoadPlacement:
    """Resolve native-audio placement before a resident model can be evicted."""
    from core.inference.native_audio import NATIVE_AUDIO_TYPES

    audio_type = getattr(config, "audio_type", None)
    if audio_type not in NATIVE_AUDIO_TYPES:
        return placement
    from core.inference.audio_cpp_models import AUDIO_CPP_AUDIO_TYPES

    if audio_type in AUDIO_CPP_AUDIO_TYPES:
        from core.inference.audio_cpp_server import model_runtime_problem

        audio_cpp_model = getattr(config, "audio_cpp", None)
        problem = (
            await asyncio.to_thread(model_runtime_problem, audio_cpp_model)
            if audio_cpp_model is not None
            else None
        )
        if problem:
            # Refused here, before the orchestrator evicts the resident model for a load that cannot start.
            from core.inference.audio_cpp_failures import problem_http_exception
            raise problem_http_exception(problem, audio_cpp_model)
    if getattr(config, "is_lora", False):
        raise HTTPException(
            status_code = 400,
            detail = (
                "Native audio LoRA adapters are not supported yet. "
                "Load a merged checkpoint instead."
            ),
        )
    if audio_type in ("higgs_tts2", "higgs_tts3") and sys.version_info < (3, 10):
        raise HTTPException(
            status_code = 400,
            detail = "Higgs TTS requires Python 3.10 or newer in Ganjalf.",
        )

    # Before every VRAM question: sizing a CPU load refuses it on a full GPU.
    if _native_audio_cpu_load(config, request):
        if audio_type == "minimax_music3":
            # The switch already evicted the resident model, so a doomed load costs it.
            raise HTTPException(
                status_code = 400,
                detail = (
                    "MiniMax Music 3 cannot be loaded into CPU RAM: its official local "
                    "runtime requires an NVIDIA CUDA GPU. Set the audio device back to "
                    "Auto to load this model."
                ),
            )
        return placement

    automatic = not placement.requested_gpu_ids
    availability = (
        await asyncio.to_thread(_native_audio_post_handoff_free_gb) if automatic else None
    )

    def _resolve() -> tuple[Optional[List[int]], Optional[float], Optional[dict[int, float]]]:
        import utils.hardware as hardware
        from core.inference.native_audio import (
            native_audio_kv_memory_gb,
            native_audio_security_targets,
        )

        device = hardware.get_device()
        if audio_type == "minimax_music3":
            if device != hardware.DeviceType.CUDA or hardware.IS_ROCM:
                raise ValueError(
                    "MiniMax Music 3 requires an NVIDIA CUDA GPU in its official local runtime."
                )
            if sys.version_info < (3, 10):
                raise ValueError("MiniMax Music 3 requires Python 3.10 or newer in Ganjalf.")
        if device not in (hardware.DeviceType.CUDA, hardware.DeviceType.XPU):
            if placement.requested_gpu_ids:
                raise ValueError(
                    "Native audio GPU selection is only supported on CUDA and Intel XPU."
                )
            return None, None, None

        model_source = getattr(config, "path", None) or config.identifier
        targets = list(
            dict.fromkeys(
                native_audio_security_targets(
                    model_source,
                    audio_type,
                    request.hf_token,
                )
            )
        )
        # Repo is ~67 GB but the BF16 pipeline is resident on one 24 GB GPU; repo bytes over-place.
        required_gb = _MINIMAX_MUSIC3_RESIDENT_GB if audio_type == "minimax_music3" else None
        from core.inference.audio_cpp_models import AUDIO_CPP_AUDIO_TYPES

        if audio_type in AUDIO_CPP_AUDIO_TYPES:
            # Umbrella id: size from the one variant it loads, not repository bytes.
            audio_cpp_model = getattr(config, "audio_cpp", None)
            if audio_cpp_model is not None:
                required_gb = audio_cpp_resident_gb(
                    audio_cpp_model.size_bytes, audio_cpp_model.family
                )
        elif len(targets) > 1:
            required_gb = 0.0
            for target in targets:
                target_required_gb, _metadata = hardware.estimate_required_model_memory_gb(
                    target,
                    hf_token = request.hf_token,
                    training_type = None,
                    load_in_4bit = False,
                    max_seq_length = request.max_seq_length,
                )
                if target_required_gb is None:
                    raise ValueError(
                        f"Could not estimate GPU memory for native audio component '{target}'."
                    )
                required_gb += target_required_gb
            required_gb += native_audio_kv_memory_gb(
                model_source,
                audio_type,
                request.hf_token,
            )
        resolved, metadata = hardware.prepare_gpu_selection(
            placement.requested_gpu_ids,
            model_name = config.identifier,
            hf_token = request.hf_token,
            load_in_4bit = False,
            max_seq_length = request.max_seq_length,
            required_override_gb = required_gb,
            # Past one card, fallback_all lets the branch below weigh every card after the handoff.
            max_gpus = 1,
        )
        post_handoff_free_gb = None
        if required_gb is None:
            required_gb = metadata.get("required_gb")
        if metadata.get("selection_mode") == "fallback_all":
            candidates = set(resolved or ())
            fitting = sorted(
                (
                    (index, free_gb)
                    for index, free_gb in (
                        availability.effective_free_gb if availability is not None else {}
                    ).items()
                    if index in candidates and required_gb is not None and free_gb >= required_gb
                ),
                key = lambda item: (-item[1], item[0]),
            )
            if not fitting:
                refusal = ValueError(
                    "No single GPU has enough free memory for this native audio model. "
                    + (
                        "Free GPU memory and try again."
                        if audio_type == "minimax_music3"
                        else "Free GPU memory, or load it into CPU RAM, and try again."
                    )
                )
                if audio_type in AUDIO_CPP_AUDIO_TYPES and audio_cpp_model is not None:
                    from core.inference.audio_cpp_failures import (
                        attach_failure,
                        classify_audio_cpp_failure,
                    )

                    # With nothing to unload, the cards' free memory as it is now.
                    if availability is not None:
                        free_by_gpu = availability.effective_free_gb
                    else:
                        free_by_gpu = {i: free for i, (free, _) in _visible_gpu_memory_gb().items()}
                    free = [gb for index, gb in free_by_gpu.items() if index in candidates]
                    failure = classify_audio_cpp_failure(
                        str(refusal),
                        model = audio_cpp_model,
                        free_gb = max(free, default = None),
                        required_gb = required_gb,
                    )
                    attach_failure(refusal, failure)
                raise refusal
            resolved = [fitting[0][0]]
        if automatic and availability is not None and resolved and len(resolved) == 1:
            selected_gpu = resolved[0]
            reported = availability.effective_free_gb.get(selected_gpu)
            if reported is not None:
                post_handoff_free_gb = {selected_gpu: reported}
        if resolved and len(resolved) > 1:
            raise ValueError(
                "Native audio models currently require one GPU. Select a single GPU; "
                "multi-GPU sharding is not supported yet."
            )
        return resolved, required_gb, post_handoff_free_gb

    try:
        resolved, required_gb, post_handoff_free_gb = await asyncio.to_thread(_resolve)
    except ValueError as exc:
        from core.inference.audio_cpp_failures import failure_of

        failure = failure_of(exc)
        detail = failure.detail() if failure is not None else str(exc)
        raise HTTPException(status_code = 400, detail = detail) from exc
    return placement._replace(
        resolved_gpu_ids = resolved,
        native_required_gb = required_gb,
        native_post_handoff_free_gb = post_handoff_free_gb,
    )


def _inherited_batch_flags_stripped(request) -> bool:
    """Inherited -b/-ub superseded by a set field are stripped, else an Apply reports already_loaded."""
    if getattr(request, "llama_extra_args", None) is not None:
        return False
    fields_set = getattr(request, "model_fields_set", set())
    strip_batch = "n_batch" in fields_set
    strip_ubatch = "n_ubatch" in fields_set
    # Tuning flags shadow the same way: an inherited copy counts as an override here too.
    strip_ctx_checkpoints = "ctx_checkpoints" in fields_set
    strip_cache_ram = "cache_ram" in fields_set
    strip_spec_draft_cache = "spec_draft_cache_type" in fields_set
    strip_load_mode = "load_mode" in fields_set
    if not (
        strip_batch
        or strip_ubatch
        or strip_ctx_checkpoints
        or strip_cache_ram
        or strip_spec_draft_cache
        or strip_load_mode
    ):
        return False
    stored = list(getattr(get_llama_cpp_backend(), "extra_args", None) or ())
    if not stored:
        return False
    return (
        strip_shadowing_flags(
            stored,
            strip_context = False,
            strip_cache = False,
            strip_spec = False,
            strip_template = False,
            strip_split_mode = False,
            strip_batch = strip_batch,
            strip_ubatch = strip_ubatch,
            strip_ctx_checkpoints = strip_ctx_checkpoints,
            strip_cache_ram = strip_cache_ram,
            strip_spec_draft_cache = strip_spec_draft_cache,
            strip_load_mode = strip_load_mode,
            strip_load_mode_aliases = strip_load_mode,
        )
        != stored
    )


def _resolve_gguf_load_intent(
    config: ModelConfig,
    request: LoadRequest,
    *,
    native_grant_backed: bool,
    chat_template_override: Optional[str],
    extra_args: Optional[list[str]],
    placement: _LoadPlacement,
    n_parallel: int,
) -> GgufLoadIntent:
    """Resolve source, companions, settings, and placement into one load value."""

    public_model_identifier = _public_model_identifier(request.model_path, config.identifier)
    if config.gguf_hf_repo:
        source = GgufLoadIntent(
            model_identifier = public_model_identifier,
            hf_repo = config.gguf_hf_repo,
            hf_variant = config.gguf_variant,
            hf_token = request.hf_token,
            verified_gguf = getattr(config, "gguf_verified", None),
        )
    else:
        if native_grant_backed:
            if config.gguf_mmproj_file:
                _validate_native_gguf_companion(
                    config.gguf_mmproj_file, config.gguf_file, "vision companion"
                )
            if config.gguf_mtp_file:
                config.gguf_mtp_file = _mtp_draft_for_path(
                    config.gguf_file,
                    True,
                    log_native_fallback = True,
                )
            if config.gguf_dspark_file:
                config.gguf_dspark_file = _dspark_draft_for_path(
                    config.gguf_file,
                    True,
                    log_native_fallback = True,
                )
            if config.gguf_dflash_file:
                config.gguf_dflash_file = _dflash_draft_for_path(
                    config.gguf_file,
                    True,
                    log_native_fallback = True,
                )
        source = GgufLoadIntent(
            model_identifier = public_model_identifier,
            gguf_path = config.gguf_file,
            mmproj_path = config.gguf_mmproj_file,
            mtp_draft_path = config.gguf_mtp_file,
            dspark_draft_path = config.gguf_dspark_file,
            dflash_draft_path = config.gguf_dflash_file,
            hf_variant = config.gguf_variant,
        )

    return _gguf_request_intent(
        source,
        request,
        chat_template_override = chat_template_override,
        extra_args = extra_args,
        gpu_ids = placement.resolved_gpu_ids,
        n_parallel = n_parallel,
        is_vision = config.is_vision,
        gpu_ids_are_vulkan_ordinals = placement.gpu_ids_are_vulkan_ordinals,
        extra_args_inherited = (
            getattr(request, "llama_extra_args", None) is None
            # a strip that changed the list is an override, so the dedupe compares it
            and not _inherited_batch_flags_stripped(request)
        ),
    )


def _guard_chat_load_against_training(
    config: ModelConfig,
    request: LoadRequest | ValidateModelRequest,
    *,
    load_in_4bit: bool,
    placement: _LoadPlacement,
    llama_extra_args: Optional[list[str]] = None,
    n_parallel: int = 1,
) -> Optional[dict[str, Any]]:
    """Ganjalf has no training runs a chat load could compete with: always allowed."""
    return None


def _resolve_inherited_extra_args(
    request,
    config: ModelConfig,
    model_identifier: str,
    extra_llama_args: Optional[list[str]],
    effective_chat_template_override: Optional[str] = None,
) -> Optional[list[str]]:
    """Effective pass-through extras for a GGUF request that omitted the field:
    the previous same-model load's extras, shadow-stripped, so a settings-Apply
    reload (which does not round-trip the extras field) keeps them (#5401)."""
    if getattr(request, "llama_extra_args", None) is not None:
        return extra_llama_args
    if not getattr(config, "is_gguf", False):
        return extra_llama_args
    llama_backend = get_llama_cpp_backend()
    stored_args = getattr(llama_backend, "extra_args", None)
    if not stored_args:
        return extra_llama_args
    # Inherit previous extras only for the same model; explicit [] clears them; strip shadowed flags so an inherited one can't win the last-wins parse.
    source = getattr(llama_backend, "extra_args_source", None)
    # Compare the resolved variant: callers often omit gguf_variant.
    resolved_variant = (config.gguf_variant or "").lower()
    request_variant = (request.gguf_variant or "").lower()
    stored_variant = (source[1] or "").lower() if source else ""
    # A picker load records the snapshot path, an API auto-switch loads the repo id.
    stored_identity = _canonical_model_identity(source[0]) if source else ""
    same_model = bool(
        stored_identity and stored_identity == _canonical_model_identity(model_identifier)
    )
    if request.gguf_variant:
        variant_mismatch = request_variant != stored_variant
    else:
        variant_mismatch = bool(stored_variant and resolved_variant != stored_variant)
    same_source = same_model and not variant_mismatch
    if not same_source:
        logger.info(
            "Not inheriting llama_extra_args: stored args came from %s, loading %s",
            source,
            (model_identifier, resolved_variant),
        )
        # Clear explicitly so the backend doesn't inherit via 'no opinion'.
        extra_llama_args = []
    else:
        stripped = _strip_inherited_extras(request, stored_args, effective_chat_template_override)
        # Drop only denylisted flags, not the whole inherited list.
        extra_llama_args, _dropped = drop_managed_flags(stripped)
        if _dropped:
            logger.warning(
                "Stored llama_extra_args are no longer allowed; dropped %s",
                ", ".join(_dropped),
            )
        else:
            if extra_llama_args:
                logger.info(
                    "Inheriting llama_extra_args from previous "
                    "load (same model, shadow-stripped): %s",
                    extra_llama_args,
                )
        # Inherited path options get the same owner-only check as a sent list.
        _refuse_managed_custom_projector(
            extra_llama_args,
            getattr(request, "model_path", None),
            getattr(request, "_override_alias_id", None),
            getattr(config, "gguf_variant", None),
        )
    return extra_llama_args


def _model_json_response(model, status_code: int = 200) -> Response:
    """Serializes via model_dump_json, skipping the dict round-trip and Starlette's second json.dumps."""
    return Response(
        content = model.model_dump_json(),
        media_type = "application/json",
        status_code = status_code,
    )


def _model_json_response_with_context_truncation(
    model, context_truncation: Optional[dict]
) -> Response:
    if context_truncation is None:
        return _model_json_response(model)
    content = model.model_dump()
    content["context_truncated"] = context_truncation
    return JSONResponse(content = content)


_NOT_SUPPORTED_HINTS = (
    "No config file found",
    "not yet supported",
    "is not supported",
    "does not support",
)

# The frontend keys its "Open settings" button on this wording (model-memory-action.ts).
_GPU_QUANT_ENGINE_MESSAGE = (
    "{fmt} models run on the vLLM or SGLang engine.\nInstall one in Settings > System > "
    "More engines, then choose it as Inference engine in this model's run settings."
)
_GPU_QUANT_NO_ENGINE_MESSAGE = (
    "{fmt} models run on the vLLM or SGLang engine.\nThose need Linux or Windows with an "
    "NVIDIA GPU. On this computer, try a GGUF or MLX build of this model instead."
)
_NVFP4_ENGINE_MESSAGE = _GPU_QUANT_ENGINE_MESSAGE.format(fmt = "NVFP4")
_NVFP4_NO_ENGINE_MESSAGE = _GPU_QUANT_NO_ENGINE_MESSAGE.format(fmt = "NVFP4")


def _gpu_quant_inference_message(fmt: str) -> str:
    try:
        from core.inference.engine_install import gpu_platform, support_reason
        if gpu_platform() != "rocm" and support_reason("vllm", wait = False) is None:
            return _GPU_QUANT_ENGINE_MESSAGE.format(fmt = fmt)
    except Exception:
        pass
    return _GPU_QUANT_NO_ENGINE_MESSAGE.format(fmt = fmt)


# Users cannot pip install into Studio's environment, so give our own message.
_COMPRESSED_TENSORS_INFERENCE_UNSUPPORTED_MESSAGE = (
    "This model is quantized with compressed-tensors, which Ganjalf cannot run yet. "
    "Installing compressed-tensors will not help. Try a GGUF or a bitsandbytes 4-bit "
    "build of this model instead."
)

# The optional vLLM engine loads compressed-tensors checkpoints (#11728); said only where it can run.
_COMPRESSED_TENSORS_VLLM_HINT = (
    " Or run it with vLLM: open this model's run settings and set Inference engine to vLLM."
)


def _vllm_engine_hint(engine: Optional[str]) -> str:
    """Empty unless this host can run vLLM; ``wait = False`` keeps the GPU probe off this path."""
    if engine not in (None, "auto"):
        return ""
    try:
        from core.inference.engine_install import support_reason
        return _COMPRESSED_TENSORS_VLLM_HINT if support_reason("vllm", wait = False) is None else ""
    except Exception:
        return ""


# Quantizations the Default engine cannot run, with the packages that would let it (Studio ships none).
_MANAGED_ENGINE_QUANTIZATIONS = {
    "compressed-tensors": (),
    "awq": ("gptqmodel", "awq"),
    "gptq": ("gptqmodel", "auto_gptq"),
    "auto-round": ("auto_round",),
    # Plain "fp8" and ModelOpt (unsloth rewrites it to native FP8 / NVFP4) stay on Default.
    "fbgemm_fp8": ("fbgemm_gpu",),
}
_OFFERED_ENGINES = ("vllm", "sglang")
# SGLang registers auto-round too, but only vLLM has been run on it (#7997).
_OFFERED_ENGINES_FOR = {
    "auto-round": ("vllm",),
    "fbgemm_fp8": ("vllm",),
}


def _managed_engine_offer(
    metadata, *, engine, is_gguf, is_lora, is_audio, supported
) -> Optional[dict]:
    """Offers optional engines only where Default cannot run it; supported() is asked last so the GPU probe runs only for these; GGUF/adapters/audio refused."""
    if (
        engine not in (None, "auto")
        or is_gguf
        or is_lora
        or is_audio
        or not isinstance(metadata, dict)
    ):
        return None
    text_config = metadata.get("text_config")
    quant = metadata.get("quantization_config") or (
        text_config.get("quantization_config") if isinstance(text_config, dict) else None
    )
    method = quant.get("quant_method") if isinstance(quant, dict) else None
    if not isinstance(method, str):
        return None
    method = method.strip().lower()
    if method not in _MANAGED_ENGINE_QUANTIZATIONS:
        return None
    import importlib.util

    for module in _MANAGED_ENGINE_QUANTIZATIONS[method]:
        try:
            if importlib.util.find_spec(module) is not None:
                return None
        except (ImportError, ValueError):
            pass
    engines = [
        name
        for name in _OFFERED_ENGINES_FOR.get(method, _OFFERED_ENGINES)
        if supported(name, method)
    ]
    return {"quantization": method, "engines": engines} if engines else None


def _managed_engine_offer_for(config, hf_token) -> Optional[dict]:
    """``_managed_engine_offer`` from the checkpoint's own config.json; None on any failure."""
    try:
        if config.is_local:
            path = Path(config.path) / "config.json"
        else:
            from huggingface_hub import hf_hub_download, try_to_load_from_cache

            # Resolving the model already cached config.json; the Hub round trip costs ~45 ms per pick.
            cached = try_to_load_from_cache(config.identifier, "config.json")
            path = Path(
                cached
                if isinstance(cached, str)
                else hf_hub_download(config.identifier, "config.json", token = hf_token)
            )
        metadata = json.loads(path.read_text(encoding = "utf-8"))
        from core.inference.engine_install import (
            _driver_rows,
            gpu_platform,
            rocm_loads_quantization,
            support_reason,
        )

        def supported(name, method):
            if support_reason(name) is not None:
                return False
            if gpu_platform() == "rocm":
                if method in ("auto-round", "fbgemm_fp8"):
                    # Unmeasured on ROCm vLLM; an explicit vLLM load still gets to try (#7997).
                    return False
                text_config = metadata.get("text_config")
                return rocm_loads_quantization(
                    metadata.get("quantization_config")
                    or (
                        text_config.get("quantization_config")
                        if isinstance(text_config, dict)
                        else None
                    )
                )
            if name != "sglang" or method != "compressed-tensors":
                return True
            # SGLang 0.5.20's compressed-tensors NVFP4 needs SM 10.0; vLLM falls back to Marlin from 7.5.
            try:
                return any(
                    float(row[1]) >= 10.0 for row in _driver_rows(None) or () if len(row) == 2
                )
            except ValueError:
                return False

        return _managed_engine_offer(
            metadata,
            engine = "auto",
            is_gguf = getattr(config, "is_gguf", False),
            is_lora = getattr(config, "is_lora", False),
            is_audio = getattr(config, "is_audio", False),
            supported = supported,
        )
    except Exception as exc:
        logger.debug("Managed engine offer check failed for '%s': %s", config.identifier, exc)
        return None


def _diagnosis_text(msg: str) -> str:
    """Cuts msg before llama-server output or log path (untrusted child text); never match phrases past the cut, they say nothing about the model."""
    for marker in ("\n\nllama-server output:", "\n\nFull log: "):
        head, sep, _ = msg.partition(marker)
        if sep:
            msg = head
    return msg


def _is_unsupported_nvfp4_inference_error(msg: str) -> bool:
    """Whether ``msg`` is the verbose MLX per-module metadata error emitted
    while loading an NVFP4 checkpoint."""
    lower_msg = _diagnosis_text(msg).lower()
    return "nvfp4" in lower_msg and "per-module mlx quantization metadata" in lower_msg


# The metadata repr names the scheme: compressed-tensors "float-quantized", HF / ModelOpt "fp8".
_FP8_METADATA_MARKERS = ("fp8", "float-quantized")


def _is_unsupported_fp8_inference_error(msg: str) -> bool:
    """The same MLX error for an FP8 checkpoint; NVFP4 is checked first, as mixed ones carry both."""
    lower_msg = _diagnosis_text(msg).lower()
    return "per-module mlx quantization metadata" in lower_msg and any(
        marker in lower_msg for marker in _FP8_METADATA_MARKERS
    )


# The two transformers sites, reworded in 5.10 to add a version: match only what survived.
_MISSING_COMPRESSED_TENSORS_SIGNATURES = (
    "is required for compressed-tensors quantization",
    "`compressed_tensors` quantized models requires",
)


def _is_missing_compressed_tensors_error(msg: str) -> bool:
    """Matches the missing compressed-tensors error on CUDA, ROCm and CPU, where transformers raises it."""
    lower_msg = _diagnosis_text(msg).lower()
    return any(sig in lower_msg for sig in _MISSING_COMPRESSED_TENSORS_SIGNATURES)


def _unsupported_quantization_detail(msg: str, engine: Optional[str] = None) -> Optional[str]:
    """The refusal to show for a quantization error, or None; the one place signatures are added."""
    if _is_unsupported_nvfp4_inference_error(msg):
        return _gpu_quant_inference_message("NVFP4")
    if _is_unsupported_fp8_inference_error(msg):
        return _gpu_quant_inference_message("FP8")
    if _is_missing_compressed_tensors_error(msg):
        return _COMPRESSED_TENSORS_INFERENCE_UNSUPPORTED_MESSAGE + _vllm_engine_hint(engine)
    return None


def _maybe_unsupported_message(msg: str) -> str:
    """Rewrite a load/validate error into the friendly "not supported yet"
    message when it matches a known unsupported-model signature; otherwise
    return ``msg`` unchanged."""
    from core.inference.mlx_model_support import upstream_unsupported_message

    # mlx-vlm / mlx-lm lacking the architecture: say so, without their registry's import error.
    mlx_refusal = upstream_unsupported_message(_diagnosis_text(msg))
    if mlx_refusal is not None:
        return mlx_refusal
    hay = _diagnosis_text(msg).lower()
    if any(h.lower() in hay for h in _NOT_SUPPORTED_HINTS):
        return f"This model is not supported yet. Try a different model. (Original error: {msg})"
    return msg


def _raise_if_sidecar_swap_in_progress() -> None:
    from utils.transformers_version import sidecar_swap_in_progress
    if sidecar_swap_in_progress():
        raise HTTPException(
            status_code = 409,
            detail = "A transformers installation is in progress. Retry when it completes.",
        )


def _active_generations_conflict(action: str, running: int, thread_ids) -> HTTPException:
    return HTTPException(
        status_code = 409,
        detail = {
            "error": "active_generations",
            "message": (
                f"{action} would stop {running} chat"
                f"{'s' if running != 1 else ''} that "
                f"{'are' if running != 1 else 'is'} still generating. "
                "Stop them first, or retry with force_cancel_active."
            ),
            "running": running,
            "thread_ids": thread_ids,
        },
    )


def _raise_or_cancel_active_generations(
    *,
    force: bool,
    action: str,
    cancel: bool = True,
) -> int:
    """refuse model swaps that would stop managed chats, or cancel them only after preflight."""
    from core.inference.gpu_arbiter import require_no_foreign_generations

    scope = account_access.account_scope()
    if scope is not None:
        # account_scope() catches deactivated GPU use; check it before any destructive cancellation.
        require_no_foreign_generations(scope)
    elsewhere = model_slots.all_generations()
    if not active_generations.count(scope, elsewhere, include_external = False):
        return 0
    if not force:
        raise _active_generations_conflict(
            action,
            active_generations.count(scope, elsewhere, include_external = False),
            active_generations.active_thread_ids(scope, elsewhere, include_external = False),
        )
    if not cancel:
        # the caller cancels only after preflight can no longer reject the load.
        return 0
    cancelled = active_generations.cancel_all(scope, elsewhere, include_external = False)
    if cancelled:
        logger.info(
            "model_swap_cancelled_active_generations",
            extra = {"event": "inference.reload_cancelled_generations", "count": cancelled},
        )
    return cancelled


_POST_CANCEL_DRAIN_TIMEOUT_S = 5.0


async def _cancel_and_drain_for_sidecar_swap(timeout_s: Optional[float] = None) -> None:
    """drain unrelated requests before cancellation so a rejected install cannot stop chats for nothing."""
    from core.inference.llama_keepwarm import other_inference_request_count

    budget = _POST_CANCEL_DRAIN_TIMEOUT_S if timeout_s is None else timeout_s

    async def _drain(deadline: float, *, discount_registered: bool) -> bool:
        while True:
            counted = other_inference_request_count(
                current_request_counted = False, include_pending = False
            )
            if discount_registered:
                counted -= min(counted, active_generations.count(None, include_external = False))
            if counted <= 0:
                return True
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.02)

    # reserve most of the unchanged budget for chats that have been cancelled and are unwinding.
    if not await _drain(time.monotonic() + budget / 5, discount_registered = True):
        return
    _raise_or_cancel_active_generations(force = True, action = "Installing a new transformers version")
    await _drain(time.monotonic() + budget * 4 / 5, discount_registered = False)


async def _drain_and_recancel_before_teardown(*, force: bool, action: str) -> None:
    """Drains on the middleware count, not the registry, so admitted requests are caught; never raises."""
    await _wait_for_model_switch_idle(
        current_request_counted = False,
        timeout_s = _POST_CANCEL_DRAIN_TIMEOUT_S,
    )
    if force:
        _raise_or_cancel_active_generations(force = True, action = action)


_UNRESOLVED_BACKEND_STATE = object()


def _names_the_resident_model(resident: Optional[str], model_path: str) -> bool:
    """A pinned snapshot path and the repo id it maps to name the same model, so either must match."""
    if not resident:
        return False
    if model_id_matches(model_path, resident):
        return True
    # A load rewrites a materialized Ollama link to its tag; compare by ref.
    return is_ollama_manifest_ref(resident) and _ollama_ref_for_link(model_path) == resident


def _has_system_turn(messages) -> bool:
    return any(m.role in ("system", "developer") for m in messages)


def _resident_ollama_system_prompt(llama_backend) -> str:
    ref = getattr(llama_backend, "model_identifier", None) or ""
    if not is_ollama_manifest_ref(ref):
        return ""
    try:
        return ollama_model_ref_system_prompt(ref)
    except (OSError, ValueError):
        return ""


async def _with_ollama_system(messages: list[dict], llama_backend) -> list[dict]:
    # Ollama's Messages endpoint falls back to the Modelfile SYSTEM when no system text is sent.
    if any(m.get("role") == "system" and str(m.get("content") or "").strip() for m in messages):
        return messages
    system = await asyncio.to_thread(_resident_ollama_system_prompt, llama_backend)
    return _set_or_prepend_system_message(messages, system)


def _ollama_ref_for_link(model_path: str) -> Optional[str]:
    from hub.services.models.ollama import ollama_manifest_ref_for_path
    try:
        return ollama_manifest_ref_for_path(model_path)
    except (OSError, ValueError):
        return None


def _names_the_resident_gguf(llama_backend, model_path: str) -> bool:
    """Whether a client's ``model_path`` names the GGUF ``llama_backend`` runs.

    A scan-folder load runs as its directory while /v1/models, status and the monitor publish its
    repo id (the monitor as ``repo:QUANT``), and chat is served under that id, so /unload must
    accept it too or it answers success and leaves the model loaded (#13766).
    """
    identifier = llama_backend.model_identifier
    if (
        identifier == model_path
        or is_registered_native_path_label(identifier, model_path)
        or _names_the_resident_model(identifier, model_path)
    ):
        return True
    # A load in flight can still carry the previous model's advertised id.
    if not getattr(llama_backend, "is_loaded", False):
        return False
    from core.inference.openai_auto_download import split_model_ref

    published = [
        getattr(llama_backend, "_openai_advertised_id", None),
        _llama_public_model_id(llama_backend),
    ]
    if _matches_any(model_path, published):
        return True
    base, variant = split_model_ref(model_path)
    resident_variant = getattr(llama_backend, "hf_variant", None) or ""
    return (
        bool(variant)
        and variant.lower() == resident_variant.lower()
        and _matches_any(base, published)
    )


def _names_the_resident_standard_model(backend, active: str, model_path: str) -> bool:
    """``_names_the_resident_model`` plus the repo id auto-switch advertises for ``active``."""
    return _names_the_resident_model(active, model_path) or _matches_any(
        model_path, [getattr(backend, "_openai_advertised_id", None)]
    )


def _names_the_loading_model(loading: str, model_path: str) -> bool:
    """Matches the picker id too: a pinned row's id is not the path the load runs as."""
    return (
        model_path == loading
        or model_path.lower() == loading.lower()
        or _names_the_resident_model(loading, model_path)
    )


def _resident_standard_model_name(backend, model_path: str) -> str:
    """Returns the registry name to unload, since the backend refuses names it never loaded."""
    active = getattr(backend, "active_model_name", None)
    if isinstance(active, str) and _names_the_resident_standard_model(backend, active, model_path):
        return active
    loaded = getattr(backend, "models", None)
    if isinstance(loaded, dict):
        for name in loaded:
            if isinstance(name, str) and _names_the_resident_model(name, model_path):
                return name
    return model_path


def _unload_evicts_standard_backend(backend, model_path: str) -> bool:
    """Mirrors the backend's refusal to unload a name it never loaded; a stale /unload is not a teardown."""
    active = getattr(backend, "active_model_name", _UNRESOLVED_BACKEND_STATE)
    loaded = getattr(backend, "models", _UNRESOLVED_BACKEND_STATE)
    if active is _UNRESOLVED_BACKEND_STATE and loaded is _UNRESOLVED_BACKEND_STATE:
        return True
    if isinstance(active, str) and active and active.lower() == (model_path or "").lower():
        return True
    if (
        isinstance(active, str)
        and active
        and _names_the_resident_standard_model(backend, active, model_path)
    ):
        return True
    if not isinstance(loaded, dict):
        return False
    return model_path in loaded or any(
        isinstance(name, str) and _names_the_resident_model(name, model_path) for name in loaded
    )


def _unload_may_evict(model_path: str) -> bool:
    """Attribute reads only, no lifecycle gate; True means a branch may fire, never that unload succeeds. A stale answer is safe: each branch re-refuses."""
    backend = get_inference_backend()
    loading = getattr(backend, "get_loading_model", lambda: None)()
    if (
        loading is not None
        and hasattr(backend, "cancel_load")
        and _names_the_loading_model(loading, model_path)
    ):
        return True
    llama_backend = get_llama_cpp_backend()
    if llama_backend.is_active and (
        _names_the_resident_gguf(llama_backend, model_path)
        # Up but not serving is mid-load, evicted whatever model was named.
        or not llama_backend.is_loaded
    ):
        return True
    return _unload_evicts_standard_backend(backend, model_path)
