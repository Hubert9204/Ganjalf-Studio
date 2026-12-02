# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Diffusion, image, gallery and media routes split out of routes/inference.py.

Loaded by routes.inference (never imported on its own), against whose globals it runs: see
_load_split_routes there."""

import asyncio
import base64
import functools
import hashlib as _hashlib
import hmac as _hmac
import io
import json
import re
import re as _re
import secrets as _secrets
from contextlib import ExitStack, contextmanager, nullcontext
from types import ModuleType
from typing import Any, Literal, Optional

import httpx
from auth.authentication import authenticated_via_api_key
from core.inference.audio_cpp_failures import estimate_resident_gb as audio_cpp_resident_gb
from core.inference.image_orientation import exif_upright
from core.inference.mcp_images import flattened_rgb as _mcp_flattened_rgb
from core.inference.model_ids import public_model_id
from core.inference.providers import get_base_url
from fastapi import Depends, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response
from hub.dependencies import get_request_hf_token
from hub.services.models import account_access
from hub.services.models.account_access import media_link_account, media_link_target
from hub.utils.hf_tokens import HfTokenArg
from models.inference import (
    AudioCatalogModel,
    AudioCatalogResponse,
    AudioGalleryFlagsPatch,
    AudioGalleryItem,
    AudioGalleryListResponse,
    AudioInputRecord,
    AudioInputTranscribeRequest,
    AudioInputTranscript,
    AudioVoice,
    AudioVoiceCreate,
    AudioVoiceListResponse,
    AudioVoicePatch,
    DiffusionDownloadPlanResponse,
    DiffusionGenerateProgressResponse,
    DiffusionGenerateRequest,
    DiffusionGenerateResponse,
    DiffusionInferenceInfoResponse,
    DiffusionLoadProgressResponse,
    DiffusionLoadRequest,
    DiffusionLoadUnloadedResponse,
    DiffusionStatusResponse,
    DiffusionUnloadResponse,
    GalleryFlagsPatch,
    GalleryImage,
    GalleryListResponse,
    GalleryMoveRequest,
    GalleryProjectRequest,
    GalleryProjectResponse,
    ImageGenerationData,
    ImageGenerationRequest,
    ImageGenerationResponse,
    ImageQueueJob,
    ImageQueueMoveRequest,
    ImageQueueResponse,
    LoraSpec,
    MaskSegmenterDownloadRequest,
    MaskSegmentRequest,
    MediaUnloadOutcome,
    MediaUnloadRequest,
    PromptUpsamplerDownloadRequest,
    PromptUpsamplerPreviewRequest,
    PromptUpsamplerPreviewResponse,
    SearchImagesLookupRequest,
    TranscriptPatch,
)
from routes.provider_credentials import provider_config_guard
from storage import providers_db
from utils.account_context import run_as
from utils.api_errors import openai_error_body, problem_headers
from utils.utils import log_and_http_error

# routes.inference puts itself here before this file runs (see _load_split_routes there): the
# module whose globals these routes read, so a test that patches routes.inference.X reaches them.
_inf: ModuleType = globals()["_inf"]

# Bound once: nothing patches or rebinds these on routes.inference.
_CANCEL_EXECUTOR = _inf._CANCEL_EXECUTOR
_audio_source_error = _inf._audio_source_error
_image_generate_in_thread = _inf._image_generate_in_thread
_refuse_decision_connection = _inf._refuse_decision_connection
_saved_extra_headers_kwarg = _inf._saved_extra_headers_kwarg
_v1_url = _inf._v1_url
router = _inf.router
studio_router = _inf.studio_router

# ──────────────────────────────────────────────────────────────────────────
# Diffusion (local text-to-image). Unsloth-only routes (not mounted under /v1); the backend is
# synchronous, so blocking calls use asyncio.to_thread.
# ──────────────────────────────────────────────────────────────────────────


@contextmanager
def _diffusion_training_admission():
    """Ganjalf has no diffusion training to admit a load against."""
    yield


def _training_is_active() -> bool:
    """Ganjalf has no training runs holding the GPU."""
    return False


def _unload_native_video_sharing_the_sd_cpp_tree(policy: str = "off", evicted = None) -> None:
    """An off-torch image load skips the arbiter, a native H3 model's only evictor, yet may reinstall
    the managed sd.cpp tree that model runs from. Under Always that is refused instead."""
    from core.inference import gpu_arbiter
    from core.inference.video import get_video_backend
    from core.inference.video_minimax_h3 import H3_GGUF_REPO

    video = get_video_backend()
    # engine is published at commit; a downloading H3 load shows only in _loading, from begin_load on.
    loading = getattr(video, "_loading", None)
    h3_loading = (
        loading is not None
        and loading.error is None
        and H3_GGUF_REPO in (getattr(loading, "asset_repos", None) or ())
    )
    if h3_loading or video.status().get("engine") == "sd_cpp":
        slots = gpu_arbiter.resident_slots(gpu_arbiter.VIDEO) or [{"kind": "video", "model": ""}]
        if policy == "always":
            raise gpu_arbiter.refusal_for(slots, "video")
        _inf.logger.info(
            "Unloading the native video model: the Images load replaces its sd.cpp build"
        )
        video.unload()
        gpu_arbiter.release(gpu_arbiter.VIDEO)
        gpu_arbiter.note_evictions(slots, evicted)


def _activate_checked(check, activate):
    """``activate()`` with ``check`` run before an engine switch unloads the active engine."""
    from core.inference.diffusion_engine_router import before_engine_switch

    token = before_engine_switch.set(check)
    try:
        return activate()
    finally:
        before_engine_switch.reset(token)


def _activate_unless_cancelled(preflight, check, activate):
    """``_activate_checked``, refused before an engine switch unloads the active engine once an unload
    cancelled this load's preflight. The preflight lock is taken at that check and held until the
    switch is done (not through an sd-cli install before it), so a cancel lands before or after it."""
    if preflight is None:
        return _activate_checked(check, activate)
    from core.inference.chat_swap_kv import raise_if_load_cancelled

    held = []

    def _check():
        if not held:
            preflight.lock.acquire()
            held.append(True)
        raise_if_load_cancelled(_DIFFUSION_LOAD_CANCELLED)
        if check is not None:
            check()

    try:
        return _activate_checked(_check, activate)
    finally:
        if held:
            preflight.lock.release()


def _guard_diffusion_load_against_training() -> None:
    """Ganjalf has no training runs an image load could compete with: always allowed."""
    return None


def _fallback_refusal_http(exc: BaseException) -> HTTPException:
    from core.inference.gpu_arbiter import MultiModelAlwaysRefusal
    from core.inference.gpu_residency import ChatLoadInFlightRefusal

    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, account_access.GpuBusyForAnotherAccountError):
        return account_access.gpu_busy_error()
    if isinstance(exc, (MultiModelAlwaysRefusal, ChatLoadInFlightRefusal)):
        return exc.as_http_exception()
    return HTTPException(status_code = 409, detail = str(exc))


def _mlx_fallback_load_gate(request, gpu_ordinal, multi_model_mode):
    """The image-load gates, for the MLX engine's diffusers fallback (which runs inside a generation).

    Fit check refuses instead of evicting: a generation must not unload another model. No
    note_resident_account / media_load_lock: the resident record and DIFFUSION claim stay the MLX
    load's, and the lock would stall against retire_media_load."""
    from core.inference.gpu_arbiter import DIFFUSION
    from core.inference.gpu_residency import (
        ChatLoadInFlightRefusal,
        forget_media_price,
        media_fit_kwargs,
        refuse_unless_fits,
    )
    from core.inference.mlx_diffusion_routing import FallbackLoadRefusedError

    def gate(start, cancel = None):
        with ExitStack() as stack:
            try:
                account_access.require_live_account()
                _inf._guard_diffusion_load_against_training()
                fit = media_fit_kwargs(DIFFUSION, request, gpu_ordinal, multi_model_mode)
                stack.enter_context(_diffusion_training_admission())
                refuse_unless_fits(
                    DIFFUSION,
                    policy = fit.get("policy", "off"),
                    gpu_ids = fit.get("gpu_ids"),
                    # The price is the MLX load's; this diffusers load has none.
                    need_mib = None,
                    cancel = cancel,
                )
            except (HTTPException, ChatLoadInFlightRefusal, RuntimeError) as exc:
                if cancel is not None and cancel.is_set():
                    raise
                raise FallbackLoadRefusedError(_fallback_refusal_http(exc)) from exc
            for ref in (
                request.model_path,
                request.base_repo,
                *(
                    r
                    for r in account_access.media_component_file_references(request)
                    if r and not _inf.Path(r).is_absolute()
                ),
            ):
                if ref and _inf._repo_is_in_the_hub_cache(ref) is not True:
                    _inf._note_load_fetched_with_a_request_token(ref, request.hf_token)
            forget_media_price(DIFFUSION, cancel)
            return start()

    return gate


def _fallback_gate_kwarg(begin_load, gate) -> dict:
    try:
        import inspect
        if "fallback_gate" in inspect.signature(begin_load).parameters:
            return {"fallback_gate": gate}
    except (TypeError, ValueError):
        pass
    return {}


async def _selected_gpu_ordinal(gpu_ids, *, allow_ranking: bool = True) -> Optional[int]:
    """The torch ordinal for a request's ``gpu_ids``, or None when there is nothing to honour.

    Physical ids have no applicator off CUDA / ROCm, which the contract says to ignore rather than
    refuse, so the resolver only runs once the target reports a CUDA device. Raises ValueError for
    a bad pick, which every caller maps to a 400.

    ``allow_ranking = False`` drops only the free-VRAM comparison, for the plan routes while a
    trainer holds the cards: the ids are still validated and translated (mask plus nvidia-smi, no
    CUDA context), so a bad pick is refused at the plan rather than tens of gigabytes later.
    """
    from core.inference import diffusion_device
    from core.inference.diffusion_device import (
        resolve_diffusion_device_target,
        resolve_selected_cuda_ordinal,
    )
    from core.inference.diffusion_memory import snapshot_upcoming_load_budget

    snapshot_upcoming_load_budget()
    if not gpu_ids:
        if not allow_ranking:
            return None
        # An auto-switch load uses the card its locality check planned against.
        from core.inference.media_locality import planned_gpu_ordinal

        pinned, ordinal = planned_gpu_ordinal()
        if pinned:
            return ordinal
        # Zero / one GPU, ROCm, Apple and CPU: nothing to rank, so no device or dtype probe either.
        possible = diffusion_device.auto_cuda_ranking_possible_cached()
        if possible is None:  # would probe: off the event loop
            possible = await asyncio.to_thread(diffusion_device.auto_cuda_ranking_possible)
        if not possible:
            return None
        device = await asyncio.to_thread(lambda: resolve_diffusion_device_target().device)
        if device != "cuda":
            return None
        # Automatic ranks the visible cards too (#8235); the current device is PCI slot 0.
        # Pinned for this request, so begin_load's own fallback reuses it (None included).
        ordinal = await asyncio.to_thread(diffusion_device.resolve_auto_cuda_ordinal)
        diffusion_device._PLANNED_ORDINAL.set(ordinal)
        return ordinal
    device = await asyncio.to_thread(lambda: resolve_diffusion_device_target().device)
    if device != "cuda":
        return None
    # Pass the keyword only when non-default, so a monkeypatched one-arg resolver still fits.
    if allow_ranking:
        return await asyncio.to_thread(resolve_selected_cuda_ordinal, gpu_ids)
    return await asyncio.to_thread(
        lambda: resolve_selected_cuda_ordinal(gpu_ids, allow_ranking = False)
    )


async def _route_nvfp4_request(
    request: Any,
    media: str = "image",
    *,
    user_initiated: bool = True,
) -> tuple:
    """Runs after authorization, before any check or download plan reads the request."""
    from core.inference.diffusion_nvfp4_route import route_load_request

    # Before the training interlock: cards are then read without a CUDA context.
    routed, route = await asyncio.to_thread(
        route_load_request,
        request,
        media = media,
        replace_checkpoint = user_initiated,
        allow_cuda_init = lambda: not _inf._training_is_active(),
    )
    if (
        route is not None
        and routed.model_path != request.model_path
        and account_access.managed_account()
    ):
        await asyncio.to_thread(account_access.require_model_access, routed.model_path)
    return routed, route


def _nvfp4_route_kwarg(begin_load: Any, route: Any) -> dict:
    """Unchanged decisions are passed too so the backend does not re-decide; native engines take no such argument."""
    from core.inference.diffusion_nvfp4_route import ROUTE_UNCHANGED

    try:
        import inspect
        if "nvfp4_route" in inspect.signature(begin_load).parameters:
            return {"nvfp4_route": route if route is not None else ROUTE_UNCHANGED}
    except (TypeError, ValueError):
        pass
    return {}


def _refuse_disabled_nvfp4_request(request: Any) -> None:
    """Refuses NVFP4 with 400 while UNSLOTH_NVFP4_DIFFUSION is off, ahead of any precision fallback."""
    from core.inference.diffusion_nvfp4_flag import refuse_disabled_nvfp4
    try:
        refuse_disabled_nvfp4(
            transformer_quant = getattr(request, "transformer_quant", None),
            text_encoder_quant = getattr(request, "text_encoder_quant", None),
        )
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))


async def _refuse_disabled_nvfp4_checkpoint(request: Any) -> None:
    """400 on an NVFP4 checkpoint named as the model while the switch is off; runs after account checks"""
    from core.inference.diffusion_nvfp4_flag import (
        nvfp4_diffusion_enabled,
        refuse_disabled_nvfp4_checkpoint,
    )

    if nvfp4_diffusion_enabled():
        return
    try:
        await asyncio.to_thread(
            refuse_disabled_nvfp4_checkpoint,
            getattr(request, "model_path", None),
            getattr(request, "base_repo", None),
        )
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))


def _component_file_kwargs(request: DiffusionLoadRequest) -> dict:
    """Empty when none, so the native engine and older callers see the same keywords as before."""
    files = getattr(request, "text_encoder_file", None)
    files = [files] if isinstance(files, str) else list(files or ())
    out: dict = {}
    if files:
        out["text_encoder_files"] = files
    vae_file = getattr(request, "vae_file", None)
    if vae_file:
        out["vae_file"] = vae_file
    return out


def _refuse_native_component_files(request: DiffusionLoadRequest) -> None:
    if _component_file_kwargs(request):
        raise HTTPException(
            status_code = 400,
            detail = "Separate text-encoder / VAE files load on the diffusers engine (a CUDA / ROCm GPU); "
            "this host routes the pick to the native engine. Omit text_encoder_file / vae_file.",
        )


def _mlx_load_blocker(request: DiffusionLoadRequest) -> Optional[str]:
    from core.inference.diffusion_engine_router import mlx_load_blocker
    return mlx_load_blocker(
        component_files = _component_file_kwargs(request),
        transformer_quant = request.transformer_quant,
        text_encoder_quant = request.text_encoder_quant,
    )


def _has_active_loras(loras: Any) -> bool:
    from core.inference.diffusion_engine_router import has_active_loras
    return has_active_loras(loras)


def _refuse_mlx_loras(request: DiffusionLoadRequest, fam: Any) -> None:
    # Zero-weight entries are dropped before loading, so only an applied adapter is refused.
    from core.inference.mlx_diffusion_routing import mlx_capabilities
    name = getattr(fam, "name", None)
    if _has_active_loras(request.loras) and not mlx_capabilities(name).loras:
        raise HTTPException(
            status_code = 400,
            detail = f"LoRA adapters are not supported on the MLX engine for {name} yet.",
        )


@studio_router.post("/images/download-plan", response_model = DiffusionDownloadPlanResponse)
async def diffusion_download_plan(
    request: DiffusionLoadRequest, current_subject: str = Depends(_inf.get_current_subject)
):
    """The repos + files this pick needs, so the frontend can stage them through the Hub
    download manager (one mechanism, one panel) instead of the loader downloading inline.

    Validates the same way /images/load does, so an unloadable pick fails here rather than
    after a multi-GB download."""
    _refuse_disabled_nvfp4_request(request)
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_media_references, request)
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_media_model_access, request)
    if account_access.managed_account():
        request = request.model_copy(
            update = {"hf_token": account_access.account_hf_token(request.hf_token)}
        )
    await _refuse_disabled_nvfp4_checkpoint(request)
    request, _ = await _inf._route_nvfp4_request(request, "image")
    from core.inference.diffusion import (
        get_diffusion_backend,
        resolve_model_kind,
        split_local_checkpoint_path,
    )
    from core.inference.diffusion_engine_router import predict_engine
    from core.inference.diffusion_hub_evidence import prefetch_for_pick
    from core.inference.diffusion_local_files import resolve_local_single_file
    from core.inference.sd_cpp_engine import ENGINE_MLX, ENGINE_SD_CPP
    from utils.native_path_leases import redact_native_paths

    backend = get_diffusion_backend()
    try:
        kind = resolve_model_kind(request.gguf_filename, request.model_kind)
        # Same bare-single-file-directory reinterpretation as the load route, so the plan describes the load that will actually run.
        if kind == "pipeline" and not request.gguf_filename:
            split = await asyncio.to_thread(split_local_checkpoint_path, request.model_path)
            if split is not None:
                request.model_path, request.gguf_filename = split
                kind = resolve_model_kind(split[1])
            sole = (
                None
                if split is not None
                else await asyncio.to_thread(resolve_local_single_file, request.model_path)
            )
            if sole is not None:
                request.gguf_filename = sole
                kind = resolve_model_kind(sole)
        # A Hub repo named for no family (an SDXL fine-tune) says what it is in its own model_index.json or checkpoint
        # header; fetch that small evidence first so the network-free validation below can read it.
        await asyncio.to_thread(
            prefetch_for_pick,
            request.model_path,
            request.gguf_filename,
            request.family_override,
            request.hf_token,
        )
        fam = await asyncio.to_thread(
            backend.validate_load_request,
            request.model_path,
            gguf_filename = request.gguf_filename,
            family_override = request.family_override,
            model_kind = kind,
            base_repo = request.base_repo,
            **_component_file_kwargs(request),
        )
        # The same refusal the load gives an engine pick that cannot serve this model, before anything is staged.
        from core.inference.diffusion_engine_router import refuse_engine_pick

        refuse_engine_pick(fam, engine = request.engine, model_kind = kind)
        planner = backend
        # Precision is checked BEFORE staging so an unsupported FP8 isn't downloaded then refused, but not
        # while training (an uncached probe initialises CUDA). Ranking also waits until training is idle.
        gpu_ordinal = None
        training = fam is not None and await asyncio.to_thread(_inf._training_is_active)
        if fam is not None:
            gpu_ordinal = await _inf._selected_gpu_ordinal(
                request.gpu_ids, allow_ranking = not training
            )
        # Plan for the engine /images/load will pick: a GGUF on a GPU-less host routes to native
        # sd.cpp, which reads different files. Card-scoped, since the failure records are per card.
        predicted = (
            predict_engine(
                fam,
                model_kind = kind,
                gpu_ordinal = gpu_ordinal,
                gguf_filename = request.gguf_filename,
                engine = request.engine,
                with_loras = _has_active_loras(request.loras),
                mlx_blocker = _mlx_load_blocker(request),
            )
            if fam is not None
            else None
        )
        if predicted == ENGINE_SD_CPP:
            _refuse_native_component_files(request)
            from core.inference.sd_cpp_backend import get_sd_cpp_backend
            planner = get_sd_cpp_backend()
        elif predicted == ENGINE_MLX:
            _refuse_native_component_files(request)
            _refuse_mlx_loras(request, fam)
            from core.inference.mlx_diffusion_backend import get_mlx_diffusion_backend

            planner = get_mlx_diffusion_backend()
        # The native refusal is value-only (no GPU), so it runs during training too: only the diffusers probe waits.
        if fam is not None and planner is not backend:
            _inf._assert_native_precision_unset(
                transformer_quant = request.transformer_quant,
                text_encoder_quant = request.text_encoder_quant,
            )
        if fam is not None and not training:
            if planner is backend:
                await asyncio.to_thread(
                    backend.assert_precision_available,
                    fam,
                    model_kind = kind,
                    transformer_quant = request.transformer_quant,
                    text_encoder_quant = request.text_encoder_quant,
                    # Memory mode settles offload policy before measuring; an offloaded transformer skips dense quant.
                    memory_mode = getattr(request, "memory_mode", None),
                    cpu_offload = bool(getattr(request, "cpu_offload", False)),
                    # An uncompiled torchao transformer is slower than bf16, so eager stays dense.
                    speed_mode = getattr(request, "speed_mode", None),
                    # Judged on the card this pick would load on, as the loader does.
                    gpu_ordinal = gpu_ordinal,
                    repo_id = request.model_path,
                    base_repo = request.base_repo,
                    text_encoder_files = request.supplied_text_encoder_files(),
                    gguf_filename = request.gguf_filename,
                )
        from core.inference.diffusion_memory import unified_oversize_scoped

        plan = await asyncio.to_thread(
            unified_oversize_scoped(request.allow_oversized_load, planner.download_plan),
            request.model_path,
            gpu_ordinal = gpu_ordinal,
            gguf_filename = request.gguf_filename,
            base_repo = request.base_repo,
            family_override = request.family_override,
            model_kind = kind,
            hf_token = request.hf_token,
            transformer_quant = request.transformer_quant,
            # An fp8 encoder request loads a hosted pre-cast checkpoint, so the plan must stage that file instead of the dense encoder shards.
            text_encoder_quant = request.text_encoder_quant,
            speed_mode = request.speed_mode,
            # The dense-quant prefetch decision also reads the memory policy, prequant path and adapter selection, so the plan must see the same values the load will.
            memory_mode = request.memory_mode,
            cpu_offload = request.cpu_offload,
            transformer_prequant_path = request.transformer_prequant_path,
            # Forced accumulate the checkpoint cannot bake declines the seed, else the plan stages a refused file
            transformer_quant_fast_accum = request.transformer_quant_fast_accum,
            loras = request.loras,
            **_component_file_kwargs(request),
            # Keeps the probe: a capability read, never an allocation; without it a GGUF pick reports 21 GB short
            memory_verdict = not training,
        )
        return DiffusionDownloadPlanResponse(**plan)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code = 400, detail = redact_native_paths(str(exc)))
    except RuntimeError as exc:
        # 409 like the load route: this is a deliberate refusal, not a server fault.
        raise HTTPException(status_code = 409, detail = redact_native_paths(str(exc)))


def _assert_native_precision_unset(
    *, transformer_quant: Optional[str] = None, text_encoder_quant: Optional[str] = None
) -> None:
    """Refuses an explicit precision on sd.cpp, which ignores precision knobs; auto and none pass through."""
    from core.inference.diffusion_auto_policy import precision_fallback_allowed
    from core.inference.diffusion_nvfp4_flag import refuse_disabled_nvfp4
    from core.inference.diffusion_precision import normalize_te_quant
    from core.inference.diffusion_transformer_quant import TQ_AUTO, normalize_transformer_quant

    refuse_disabled_nvfp4(
        transformer_quant = transformer_quant, text_encoder_quant = text_encoder_quant
    )
    if precision_fallback_allowed():
        return
    pinned = normalize_transformer_quant(transformer_quant)
    te_mode = normalize_te_quant(text_encoder_quant)
    asked = []
    if pinned is not None and pinned != TQ_AUTO:
        asked.append(f"transformer_quant={pinned!r}")
    if te_mode is not None and te_mode != TQ_AUTO:
        asked.append(f"text_encoder_quant={te_mode!r}")
    if not asked:
        return
    raise RuntimeError(
        # The frontend classifies precision refusals by the phrase 'could not be used'.
        f"{' and '.join(asked)} could not be used: this pick runs on the native engine, which "
        "loads a GGUF checkpoint as it is and has no torchao quantisation path. Leave the "
        "precision on 'auto', or pick a model that loads through diffusers."
    )


_DIFFUSION_LOAD_CANCELLED = "Diffusion load was cancelled."


@studio_router.post("/images/load", response_model = DiffusionStatusResponse)
@account_access.gpu_busy_route
async def load_diffusion_model(
    request: DiffusionLoadRequest,
    current_subject: str = Depends(_inf.get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    # Status may be the PREVIOUS model; keep this in the route, not the gated body (keyless callers)
    from core.inference.chat_swap_kv import preparing_load
    from hub.utils.host_paths import (
        raised_inventory_detail,
        redact_host_paths,
        restore_inventory_handles,
    )

    try:
        with preparing_load("image", request.load_token):
            loaded = await _inf.load_diffusion_model_gated(
                request, current_subject, user_initiated = True
            )
        from core.inference.chat_media_swap import remember_image_model
        remember_image_model(request.display_repo_id or request.model_path)
    except HTTPException as exc:
        # A raising load skips both wrappers, and the inner loader doesn't know inventory handles.
        exc.detail = raised_inventory_detail(exc.detail, via_api_key = via_api_key)
        raise
    return redact_host_paths(
        restore_inventory_handles(loaded),
        via_api_key = via_api_key,
    )


def _require_resolved_image_base_access(request, fam, kind: str, engine_name) -> None:
    """A managed account must clear the base the predicted engine will publish as ``base_repo``, the same
    ``require_model_access`` that /images/generate runs on it. Without it a cached gated base loads and every
    generate then 404s. Refuses only when every base that engine could publish is refused (#16178)."""
    if (
        fam is None
        or kind == "pipeline"
        or engine_name is None
        or not account_access.managed_account()
    ):
        return
    from core.inference.diffusion import _resolve_base_repo
    from core.inference.diffusion_families import named_variant_base, resolve_base_repo
    from core.inference.sd_cpp_engine import ENGINE_MLX, ENGINE_SD_CPP

    explicit = bool((request.base_repo or "").strip())

    def _diffusers_base():
        return _resolve_base_repo(
            request.model_path, request.base_repo, fam, request.hf_token, request.gguf_filename
        )

    if engine_name == ENGINE_SD_CPP:
        candidates = [resolve_base_repo(fam, request.base_repo)]
        from core.inference.sd_cpp_backend import _SAMPLE_SIGMAS_FAMILIES
        if not explicit and fam.name in _SAMPLE_SIGMAS_FAMILIES:
            # With a sampling grid sd.cpp publishes the card's or the named variant's base instead.
            candidates += [
                _diffusers_base(),
                named_variant_base(fam, request.model_path, request.gguf_filename),
            ]
    elif engine_name == ENGINE_MLX and not explicit:
        from core.inference.mlx_diffusion_backend import resolve_variant_base
        candidates = [
            resolve_variant_base(
                request.model_path,
                fam,
                request.hf_token,
                request.gguf_filename,
                fallback = resolve_base_repo(fam, None),
            )
        ]
    else:
        candidates = [_diffusers_base()]
    candidates = [b for b in dict.fromkeys(candidates) if b and b != request.model_path]
    refused = None
    for base in candidates:
        try:
            account_access.require_model_access(base, hf_token = request.hf_token)
            return
        except HTTPException as exc:
            refused = refused or (base, exc)
    if refused is None:
        return
    base, exc = refused
    if exc.status_code != 404:
        raise exc
    raise HTTPException(
        status_code = 403,
        detail = (
            f"This image model loads its base components from {base}, which this account "
            "cannot access. Download that repository with your own Hugging Face token first, "
            "or pick a model whose base you can access."
        ),
    ) from exc


async def load_diffusion_model_gated(
    request: DiffusionLoadRequest,
    current_subject: str,
    *,
    user_initiated: bool = False,
):
    """Media auto-switch awaits this so the idle unload can tell API loads from user-picked ones."""
    _refuse_disabled_nvfp4_request(request)
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_media_references, request)
    account_access.require_idle_other_accounts()
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_media_model_access, request)
    if account_access.managed_account():
        request = request.model_copy(
            update = {"hf_token": account_access.account_hf_token(request.hf_token)}
        )
    await _refuse_disabled_nvfp4_checkpoint(request)
    request, nvfp4_route = await _inf._route_nvfp4_request(
        request, "image", user_initiated = user_initiated
    )
    # Tested at ENTRY since begin_load returns early; the write waits, as validation can 400 first
    _media_repos_to_record = [
        ref
        for ref in (
            request.model_path,
            request.base_repo,
            # Hub-hosted text-encoder / VAE files are fetched with this request's token too.
            *(
                r
                for r in account_access.media_component_file_references(request)
                if r and not _inf.Path(r).is_absolute()
            ),
        )
        if ref and _inf._repo_is_in_the_hub_cache(ref) is not True
    ]
    from core.inference import media_load_ids
    from core.inference.diffusion import (
        get_diffusion_backend,
        resolve_model_kind,
        split_local_checkpoint_path,
    )
    from core.inference.diffusion_device import (
        resolve_diffusion_device_target,
        resolve_selected_cuda_ordinal,
    )
    from core.inference.diffusion_engine_router import (
        active_engine_name,
        annotate_status,
        begin_load_on,
        engine_for,
        image_install_accelerator,
        loaded_state_of,
        note_engine_pick,
        off_torch_sd_cpp_device,
        predict_engine,
        select_and_activate_engine,
    )
    from core.inference.diffusion_hub_evidence import prefetch_for_pick
    from core.inference.diffusion_local_files import resolve_local_single_file
    from core.inference.gpu_arbiter import (
        DIFFUSION,
        MultiModelAlwaysRefusal,
        acquire_for_request,
        begin_media_load,
        eviction_sink,
        guarded_media_begin,
        note_evictions,
        refuse_replacing_media,
        release,
        require_no_foreign_generations,
    )
    from core.inference.media_keepwarm import note_load_origin as note_media_load_origin
    from core.inference.sd_cpp_args import forces_cpu_backend
    from core.inference.sd_cpp_backend import (
        managed_sd_cpp_accelerator,
        preferred_accelerator,
        sd_cpp_binaries_all_cpu,
        selected_card_identity,
    )
    from core.inference.sd_cpp_engine import ENGINE_DIFFUSERS, ENGINE_MLX, ENGINE_SD_CPP
    from hub.utils.gguf import extract_quant_token
    from utils.native_path_leases import redact_native_paths

    backend = get_diffusion_backend()
    try:
        # A load an unload already cancelled by its token starts nothing (checked again at admission).
        media_load_ids.refuse_cancelled("diffusion", request.load_token)
        # Resolve the load kind once (gguf / single_file / pipeline) so validation, engine selection and the load agree. A bad kind raises here, so a 400.
        kind = resolve_model_kind(request.gguf_filename, request.model_kind)
        # A local On-Device pick can be a bare single-file .safetensors directory; if it holds exactly one checkpoint, reinterpret it as a single_file load so all three paths agree.
        if kind == "pipeline" and not request.gguf_filename:
            split = await asyncio.to_thread(split_local_checkpoint_path, request.model_path)
            if split is not None:
                request.model_path, request.gguf_filename = split
                kind = resolve_model_kind(split[1])
            sole = (
                None
                if split is not None
                else await asyncio.to_thread(resolve_local_single_file, request.model_path)
            )
            if sole is not None:
                request.gguf_filename = sole
                kind = resolve_model_kind(sole)
        # A Hub repo named for no family (an SDXL fine-tune) says what it is in its own model_index.json or checkpoint
        # header; fetch that small evidence first so the network-free validation below can read it.
        await asyncio.to_thread(
            prefetch_for_pick,
            request.model_path,
            request.gguf_filename,
            request.family_override,
            request.hf_token,
            # An automatic (API auto-switch) load is cache-only, like the rest of this path.
            user_initiated,
        )
        # Validate cheaply BEFORE touching the GPU: an unloadable pick must not evict a working chat model and then 400. The family also drives engine selection.
        fam = await asyncio.to_thread(
            backend.validate_load_request,
            request.model_path,
            gguf_filename = request.gguf_filename,
            family_override = request.family_override,
            model_kind = kind,
            base_repo = request.base_repo,
            **_component_file_kwargs(request),
        )
        # An explicit engine pick that cannot serve this load is refused here, before anything is evicted.
        from core.inference.diffusion_engine_router import refuse_engine_pick

        refuse_engine_pick(fam, engine = request.engine, model_kind = kind)
        # Off-torch native shares no VRAM with training or chat; re-settled after selection (diffusers lands on torch's card).
        off_torch = await asyncio.to_thread(off_torch_sd_cpp_device)
        # Refuse while training is running: a multi-GB pipeline would compete with the training subprocess for VRAM.
        if off_torch is None:
            _inf._guard_diffusion_load_against_training()
        # Gate on the device, not the engine name; pure resolve, so it can precede selection.
        device = await asyncio.to_thread(lambda: resolve_diffusion_device_target().device)
        needs_gpu = device != "cpu"
        # Refuse bad picks before eviction or staging; begin_load re-checks only after the arbiter takes GPU
        gpu_ordinal = await _inf._selected_gpu_ordinal(request.gpu_ids)

        def _preflight(target):
            # Gated/unreadable-companion refusal, asked of ONE engine (they check different repos).
            return target.preflight_base_access(
                request.model_path,
                fam,
                gguf_filename = request.gguf_filename,
                model_kind = kind,
                base_repo = request.base_repo,
                hf_token = request.hf_token,
                allow_network = user_initiated,
            )

        # Last refusal before teardown: a gated companion repo. Must precede selection, which unloads the
        # current engine. Fails open on offline/transient errors.
        try:
            # Card-scoped like the activation below, or the wrong engine's preflight runs.
            pending_name = (
                predict_engine(
                    fam,
                    model_kind = kind,
                    gpu_ordinal = gpu_ordinal,
                    gguf_filename = request.gguf_filename,
                    engine = request.engine,
                    with_loras = _has_active_loras(request.loras),
                    mlx_blocker = _mlx_load_blocker(request),
                )
                if fam is not None
                else None
            )
        except Exception:  # noqa: BLE001 -- a probe failure must not refuse a loadable pick
            pending_name = None
        # MLX drives the Apple GPU itself even where torch resolved "cpu": take the arbiter.
        if pending_name == ENGINE_MLX:
            needs_gpu = True
        # So does a GPU sd.cpp build a CPU torch is routed to (Vulkan beside AMD / Arc, CUDA beside
        # NVIDIA) or retains, unless the ladder has moved it to the CPU build.
        gpu_build_on_cpu_torch = (
            device == "cpu"
            and off_torch is None
            and await asyncio.to_thread(
                lambda: preferred_accelerator(image_install_accelerator("cpu"), None)
                in ("vulkan", "cuda")
                or managed_sd_cpp_accelerator() in ("vulkan", "cuda")
            )
        )
        if pending_name == ENGINE_SD_CPP and gpu_build_on_cpu_torch:
            needs_gpu = True

        # A GPU torch whose GPU builds have all failed here runs the managed CPU bundle: no claim.
        def _runs_cpu_rung() -> bool:
            try:
                torch_backend = getattr(resolve_diffusion_device_target(), "backend", device)
                return (
                    preferred_accelerator(
                        image_install_accelerator(torch_backend),
                        selected_card_identity(gpu_ordinal),
                    )
                    == "cpu"
                    and sd_cpp_binaries_all_cpu()
                )
            except Exception:  # noqa: BLE001 -- unknown keeps the claim
                return False

        cpu_rung_on_gpu_torch = (
            device not in ("cpu", "mps")
            and off_torch is None
            and await asyncio.to_thread(_runs_cpu_rung)
        )
        if pending_name == ENGINE_SD_CPP and cpu_rung_on_gpu_torch:
            needs_gpu = False
        # Before selection: switching to diffusers would unload the resident off-torch model, then refuse.
        if off_torch is not None and pending_name != ENGINE_SD_CPP:
            _inf._guard_diffusion_load_against_training()
        # begin_load repeats this check, but only after evicting chat and switching engines.
        if fam is not None and pending_name == ENGINE_DIFFUSERS:
            await asyncio.to_thread(
                backend.assert_precision_available,
                fam,
                model_kind = kind,
                transformer_quant = request.transformer_quant,
                text_encoder_quant = request.text_encoder_quant,
                memory_mode = getattr(request, "memory_mode", None),
                cpu_offload = bool(getattr(request, "cpu_offload", False)),
                speed_mode = getattr(request, "speed_mode", None),
                gpu_ordinal = gpu_ordinal,
                repo_id = request.model_path,
                base_repo = request.base_repo,
                local_files_only = not user_initiated,
                text_encoder_files = request.supplied_text_encoder_files(),
                gguf_filename = request.gguf_filename,
            )
        elif fam is not None and pending_name in (ENGINE_SD_CPP, ENGINE_MLX):
            # The opt-in MLX engine shares the native contract: one GGUF, no dense-quant knobs.
            _refuse_native_component_files(request)
            if pending_name == ENGINE_MLX:
                _refuse_mlx_loras(request, fam)
            # The native engine accepts both knobs for interface parity and ignores them. It was
            # excluded from the gate above so as not to refuse loads that work today, but the
            # loads it "works" for are precisely the silent mismatch this whole change exists to
            # remove: an explicit FP8 succeeds, quantises nothing, and reports null. Refusing is
            # also what the diffusers path already does on the same CPU-only host, so leaving the
            # two engines disagreeing was the worse of the options.
            _inf._assert_native_precision_unset(
                transformer_quant = request.transformer_quant,
                text_encoder_quant = request.text_encoder_quant,
            )
        # Refuse a speech GGUF here; the engines' own checks run only after eviction.
        from core.inference.diffusion_compat import assert_pick_is_not_speech

        await asyncio.to_thread(
            assert_pick_is_not_speech,
            request.model_path,
            request.gguf_filename,
            request.hf_token,
            user_initiated,
        )
        # The base a GGUF / single-file pick resolves to is what generate rechecks, so refuse it before any teardown.
        await asyncio.to_thread(
            _require_resolved_image_base_access, request, fam, kind, pending_name
        )
        preflighted = None
        if pending_name is not None and (needs_gpu or pending_name != active_engine_name()):
            preflighted = engine_for(pending_name)
            await asyncio.to_thread(_preflight, preflighted)

        from utils.multi_model_settings import get_multi_model_mode

        # Read outside the arbiter lock.
        multi_model_mode = await asyncio.to_thread(get_multi_model_mode)
        media_names = (request.model_path,)
        # Before the engine switch below: on any device the load replaces the loaded image model.
        replaced_media = await asyncio.to_thread(
            refuse_replacing_media, DIFFUSION, multi_model_mode, media_names
        )
        # Every model this load unloads, as {kind, model}.
        evicted_slots: list[dict] = []
        note_evictions(replaced_media, evicted_slots)
        # begin_load signals whatever generation is running, so guard on every device, not just GPU.
        require_no_foreign_generations()
        from core.inference.chat_swap_kv import (
            preparing_load_token,
            raise_if_load_cancelled,
            run_unless_load_cancelled,
        )

        raise_if_load_cancelled(_DIFFUSION_LOAD_CANCELLED)
        preflight = preparing_load_token()
        if off_torch is not None and pending_name == ENGINE_SD_CPP:
            # Checked under the preflight lock, so a cancelled load never unloads the video model.
            await asyncio.to_thread(
                run_unless_load_cancelled,
                _DIFFUSION_LOAD_CANCELLED,
                _unload_native_video_sharing_the_sd_cpp_tree,
                multi_model_mode,
                evicted_slots,
            )
        raise_if_load_cancelled(_DIFFUSION_LOAD_CANCELLED)
        # Pick the engine for this host (diffusers on GPU, native sd.cpp otherwise), installing sd-cli if needed, BEFORE evicting chat.
        # Under Always the switch re-checks under the router's transition lock: another load may have landed meanwhile.
        engine = await asyncio.to_thread(
            _activate_unless_cancelled,
            preflight,
            functools.partial(refuse_replacing_media, DIFFUSION, multi_model_mode, media_names)
            if multi_model_mode == "always"
            else None,
            functools.partial(
                select_and_activate_engine,
                fam,
                hf_token = request.hf_token,
                model_kind = kind,
                # The ordinal resolved above: re-resolving re-ranks by free VRAM and can pick another card.
                gpu_ordinal = gpu_ordinal,
                # A fallback lands on torch's card: refuse it during training before it unloads anything.
                before_fallback = (
                    _inf._guard_diffusion_load_against_training if off_torch is not None else None
                ),
                # Only the opt-in MLX engine reads it (to judge the GGUF quant).
                gguf_filename = request.gguf_filename,
                # The load's own engine pick (auto when absent); refused there rather than swapped.
                engine = request.engine,
                with_loras = _has_active_loras(request.loras),
                # A load option the MLX engine cannot honour keeps an auto-routed Apple Silicon load on diffusers.
                mlx_blocker = _mlx_load_blocker(request),
            ),
        )
        # predict_engine never installs, so a failed sd-cli install lands on the OTHER engine: re-preflight.
        if (needs_gpu or preflighted is not None) and engine is not preflighted:
            await asyncio.to_thread(_preflight, engine)
        # Gate on the activated engine: if predict_engine raised, pending_name stayed None and skipped arms
        activated = active_engine_name()
        if fam is not None and activated != pending_name:
            if activated in (ENGINE_SD_CPP, ENGINE_MLX):
                _refuse_native_component_files(request)
                if activated == ENGINE_MLX:
                    _refuse_mlx_loras(request, fam)
                _inf._assert_native_precision_unset(
                    transformer_quant = request.transformer_quant,
                    text_encoder_quant = request.text_encoder_quant,
                )
            elif activated == ENGINE_DIFFUSERS:
                await asyncio.to_thread(
                    backend.assert_precision_available,
                    fam,
                    model_kind = kind,
                    transformer_quant = request.transformer_quant,
                    text_encoder_quant = request.text_encoder_quant,
                    memory_mode = getattr(request, "memory_mode", None),
                    cpu_offload = bool(getattr(request, "cpu_offload", False)),
                    speed_mode = getattr(request, "speed_mode", None),
                    gpu_ordinal = gpu_ordinal,
                    repo_id = request.model_path,
                    base_repo = request.base_repo,
                    local_files_only = not user_initiated,
                    text_encoder_files = request.supplied_text_encoder_files(),
                    gguf_filename = request.gguf_filename,
                )
        if off_torch is not None:
            if activated == ENGINE_SD_CPP:
                needs_gpu = False
            else:
                _inf._guard_diffusion_load_against_training()
        if device == "cpu" and off_torch is None:
            # Re-settled on what selection activated and installed: a CPU diffusers fallback, or a
            # retained CPU bundle after a failed Vulkan or CUDA install, takes no GPU.
            needs_gpu = (
                activated == ENGINE_SD_CPP
                and gpu_build_on_cpu_torch
                and not await asyncio.to_thread(sd_cpp_binaries_all_cpu)
            )
        if activated == ENGINE_MLX:
            needs_gpu = True
        if activated == ENGINE_SD_CPP and cpu_rung_on_gpu_torch:
            needs_gpu = False
        # sd.cpp runs a paravirtual Mac GPU on the CPU backend, so it takes no DIFFUSION claim.
        if (
            activated == ENGINE_SD_CPP
            and device == "mps"
            and await asyncio.to_thread(forces_cpu_backend, device)
        ):
            needs_gpu = False

        def _start_engine_load():
            # Recorded here: past the busy guard, arbiter and retirement check, before the worker gets the token.
            for _ref in _media_repos_to_record:
                _inf._note_load_fetched_with_a_request_token(_ref, request.hf_token)
            # Past admission: the upsampler serves the model being replaced, and a same-owner swap runs no eviction.
            from core.inference.flux3_prompt_upsampler import stop_for_handover

            stop_for_handover()
            # Snapshotted BEFORE the worker starts: a cached load can publish before begin_load returns.
            prior_state = loaded_state_of(engine)
            # Kicks the slow load onto a background thread and returns at once (the client polls images/load-progress).
            prior_load = media_load_ids.admitting("diffusion", engine, request.load_token)
            started = engine.begin_load(
                request.model_path,
                display_repo_id = request.display_repo_id,
                # A load nobody asked for must not reach the hub.
                local_files_only = not user_initiated,
                gguf_filename = request.gguf_filename,
                base_repo = request.base_repo,
                family_override = request.family_override,
                hf_token = request.hf_token,
                cpu_offload = request.cpu_offload,
                memory_mode = request.memory_mode,
                speed_mode = request.speed_mode,
                text_encoder_quant = request.text_encoder_quant,
                transformer_quant = request.transformer_quant,
                transformer_quant_fast_accum = request.transformer_quant_fast_accum,
                transformer_prequant_path = request.transformer_prequant_path,
                attention_backend = request.attention_backend,
                # Only when set: older engines and test doubles take no such argument.
                **({"int8_attention": request.int8_attention} if request.int8_attention else {}),
                transformer_cache = request.transformer_cache,
                transformer_cache_threshold = request.transformer_cache_threshold,
                model_kind = kind,
                loras = [(s.id, s.weight) for s in request.loras] if request.loras else None,
                gpu_ids = request.gpu_ids,
                # Uses the winner this route ranked and preflighted, not a card picked from VRAM that moved since.
                gpu_ordinal = gpu_ordinal,
                **_component_file_kwargs(request),
                # Only when set: the native engines take no such argument.
                **({"allow_oversized_load": True} if request.allow_oversized_load else {}),
                **_fallback_gate_kwarg(
                    engine.begin_load,
                    _mlx_fallback_load_gate(request, gpu_ordinal, multi_model_mode),
                ),
                **_nvfp4_route_kwarg(engine.begin_load, nvfp4_route),
            )
            media_load_ids.admitted("diffusion", engine, request.load_token, prior_load)
            # A warm start that took the generation slot between the stop above and begin_load publishing the load would
            # bring the old model's upsampler up beside this one: cancel it now that the load is visible.
            _cancel_upsampler_warm_start()
            # Only once the engine accepted the load, committed when it lands, so a refused or failed pick never
            # relabels the resident model.
            note_engine_pick(request.engine, engine, prior_state)
            return started

        def _begin_load():
            # Under the router transition lock: begin_load on a deactivated engine leaves a resident model nothing can reach.
            def _register():
                return begin_load_on(
                    engine,
                    lambda: account_access.admit_media_load(
                        "diffusion", _start_engine_load, request.model_path
                    ),
                )

            if preflight is None:
                return _register()
            # A cancel lands before this check or after registration, where the engine unload stops it.
            with preflight.lock:
                raise_if_load_cancelled(_DIFFUSION_LOAD_CANCELLED)
                return _register()

        if needs_gpu:
            from core.inference.gpu_residency import media_fit_kwargs

            fit_kwargs = await asyncio.to_thread(
                media_fit_kwargs, DIFFUSION, request, gpu_ordinal, multi_model_mode
            )
            from core.inference.ensure_model import chat_kept_refusal, media_load_spares_chat
            from core.inference.gpu_arbiter import GpuOwnerBusyError

            # A chat's own tools key loads beside the chat model, never in its place.
            spare_chat = await asyncio.to_thread(
                media_load_spares_chat, DIFFUSION, "image", request.model_path, multi_model_mode
            )

            # Register the in-flight load UNDER the arbiter lock: otherwise a competing acquire in that gap evicts DIFFUSION before
            # the load is marked, finds nothing to cancel, and both allocate at once. The training admission wraps the same span.
            def _acquire_and_begin():
                raise_if_load_cancelled(_DIFFUSION_LOAD_CANCELLED)
                admitted = []

                def _admit():
                    if preflight is None:
                        return
                    preflight.lock.acquire()
                    admitted.append(True)
                    raise_if_load_cancelled(_DIFFUSION_LOAD_CANCELLED)

                sink_token = eviction_sink.set(evicted_slots)
                try:
                    with _diffusion_training_admission():
                        return acquire_for_request(
                            DIFFUSION,
                            guarded_media_begin(
                                DIFFUSION, multi_model_mode, media_names, _begin_load
                            ),
                            admit = _admit,
                            **({"spare_chat": True} if spare_chat else {}),
                            **fit_kwargs,
                        )
                except GpuOwnerBusyError as exc:
                    if not spare_chat:
                        raise
                    raise chat_kept_refusal(
                        "image",
                        request.model_path,
                        multi_model_mode,
                        priced = fit_kwargs.get("need_mib") is not None,
                    ) from exc
                finally:
                    if admitted:
                        preflight.lock.release()
                    eviction_sink.reset(sink_token)

            from core.inference.chat_swap_kv import acquire_then_close, save_chat_kv_before_swap

            swap = await save_chat_kv_before_swap(DIFFUSION, "image", **fit_kwargs)
            try:
                raise_if_load_cancelled(_DIFFUSION_LOAD_CANCELLED)
            except BaseException:
                swap.close()
                raise
            status_dict = await acquire_then_close(swap, _acquire_and_begin)
        else:
            # A CPU-only native load never touches the GPU, but switching FROM a previous GPU load leaves DIFFUSION marked as owner, so release (owner-guarded).
            await asyncio.to_thread(release, DIFFUSION)
            status_dict = await asyncio.to_thread(
                begin_media_load, DIFFUSION, multi_model_mode, media_names, _begin_load
            )
        # Keyed to the target: this load can still fail with the previous model resident, and
        # its origin must not be read off that model.
        note_media_load_origin(
            DIFFUSION,
            request.model_path,
            extract_quant_token(request.gguf_filename) if kind == "gguf" else None,
            user_action = user_initiated,
        )
        account_access.note_resident_components(
            "diffusion",
            request.model_path,
            request.base_repo,
            *account_access.media_adapter_references(request),
            *(r for r in account_access.media_component_file_references(request) if r),
        )
        _inf.reset_media_load_progress("image")
        status_dict = {
            **status_dict,
            "evicted": [slot["model"] for slot in evicted_slots if slot.get("model")],
            "evicted_slots": evicted_slots,
        }
        return DiffusionStatusResponse(**(await asyncio.to_thread(annotate_status, status_dict)))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code = 400, detail = redact_native_paths(str(exc)))
    except account_access.GpuBusyForAnotherAccountError as exc:
        raise account_access.gpu_busy_error() from exc
    except MultiModelAlwaysRefusal as exc:
        raise exc.as_http_exception() from exc
    except RuntimeError as exc:
        # A load is already in progress.
        raise HTTPException(status_code = 409, detail = str(exc))


def _expected_load_loras_kwarg(generate: Any, signature: Optional[tuple]) -> dict:
    """``expected_load_loras`` for an engine whose generate() takes it (the diffusers backend), else nothing."""
    if signature is None:
        return {}
    try:
        import inspect
        params = inspect.signature(generate).parameters
        if "expected_load_loras" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            return {"expected_load_loras": signature}
    except (TypeError, ValueError):
        pass
    return {}


def _live_preview_kwarg(generate: Any, requested: Optional[bool]) -> dict:
    """``live_preview`` for an engine whose generate() takes it (sd.cpp's does not), else nothing."""
    try:
        import inspect
        if "live_preview" in inspect.signature(generate).parameters:
            return {"live_preview": requested}
    except (TypeError, ValueError):
        pass
    return {}


def _sampler_kwargs(generate: Any, sampler: Optional[str], schedule_type: Optional[str]) -> dict:
    """``sampler`` / ``schedule_type`` for an engine whose generate() takes them (diffusers only).

    A real choice sent to another engine is refused (ValueError -> 400) rather than ignored, so a
    recipe never records a sampler that did not run."""
    try:
        import inspect
        if "sampler" in inspect.signature(generate).parameters:
            return {"sampler": sampler, "schedule_type": schedule_type}
    except (TypeError, ValueError):
        pass
    if sampler not in (None, "default") or schedule_type not in (None, "automatic"):
        raise ValueError("Choosing a sampler is supported on the diffusers engine only.")
    return {}


def _sd_controls_kwargs(generate: Any, request: Any) -> dict:
    """``sd_controls`` (prompt weighting, CLIP skip, CFG rescale, variation seed) for an engine whose generate() takes
    them (diffusers only). A value that changes the render, sent to another engine, is refused (ValueError -> 400)
    rather than ignored, so a recipe never records a control that did not run."""
    from core.inference.diffusion_sd_controls import SdControls

    controls = SdControls(
        prompt_weighting = getattr(request, "prompt_weighting", None),
        clip_skip = getattr(request, "clip_skip", None),
        cfg_rescale = getattr(request, "cfg_rescale", None),
        variation_seed = getattr(request, "variation_seed", None),
        variation_strength = getattr(request, "variation_strength", None),
    )
    try:
        import inspect
        if "sd_controls" in inspect.signature(generate).parameters:
            return {"sd_controls": controls}
    except (TypeError, ValueError):
        pass
    if controls.requested():
        raise ValueError(
            "Prompt weighting, CLIP skip, CFG rescale and variation seeds are supported on the "
            "diffusers engine only."
        )
    if controls.prompt_weighting is False and getattr(
        getattr(generate, "__self__", None), "parses_prompt_attention", False
    ):
        # sd.cpp reads (word:1.5) itself, so the prompt would still render weighted.
        raise ValueError(
            "Turning prompt weighting off is supported on the diffusers engine only: the native "
            "sd.cpp engine always reads (word:1.2) attention syntax."
        )
    return {}


def _shift_kwargs(generate: Any, request: Any) -> dict:
    """``shift`` / ``base_shift`` / ``max_shift`` for an engine whose generate() takes them (diffusers only).

    Omitted on every engine when unset, so an older call is unchanged; a value sent to another engine
    is refused (ValueError -> 400) rather than silently ignored."""
    values = {
        "shift": getattr(request, "shift", None),
        "base_shift": getattr(request, "base_shift", None),
        "max_shift": getattr(request, "max_shift", None),
    }
    if all(v is None for v in values.values()):
        return {}
    try:
        import inspect
        if "shift" in inspect.signature(generate).parameters:
            return values
    except (TypeError, ValueError):
        pass
    raise ValueError("Shift is supported on the diffusers engine only.")


def _cfg_interval_kwargs(generate: Any, request: Any) -> dict:
    """``cfg_interval_end`` (Fast CFG) for an engine whose generate() takes it; omitted when unset, refused
    (ValueError -> 400) on an engine without it."""
    value = getattr(request, "cfg_interval_end", None)
    if value is None:
        return {}
    try:
        import inspect
        if "cfg_interval_end" in inspect.signature(generate).parameters:
            return {"cfg_interval_end": value}
    except (TypeError, ValueError):
        pass
    raise ValueError("Fast CFG is supported on the diffusers engine only.")


def _inpaint_mask_kwargs(generate: Any, request: Any) -> dict:
    """Inpaint mask kwargs generate() accepts; only the set ones, so an untouched request is unchanged."""
    try:
        import inspect
        params = inspect.signature(generate).parameters
    except (TypeError, ValueError):
        return {}
    out = {}
    for name in ("mask_blur", "inpaint_only_masked", "inpaint_padding"):
        value = getattr(request, name, None)
        if value is not None and name in params:
            out[name] = value
    return out


def _hires_kwargs(generate: Any, request: Any) -> dict:
    """Only the set Hires fix / upscaler kwargs; an engine that takes neither refuses (ValueError -> 400)."""
    try:
        import inspect
        params = inspect.signature(generate).parameters
    except (TypeError, ValueError):
        params = {}
    out: dict = {}
    hires = getattr(request, "hires", None)
    if hires is not None:
        if "hires" not in params:
            raise ValueError("Hires fix is not available on this image engine.")
        from core.inference.diffusion_hires import HiresParams
        out["hires"] = HiresParams(
            scale = float(hires.scale),
            denoise = float(hires.denoise),
            steps = hires.steps,
            upscaler = hires.upscaler,
            guidance = hires.guidance,
        )
    upscale_model = getattr(request, "upscale_model", None)
    if upscale_model:
        if "upscale_model" not in params:
            raise ValueError("Model upscalers are not available on this image engine.")
        out["upscale_model"] = upscale_model
    return out


# Count of finished generations still writing their PNG/gallery records; generate-progress reports active while above 0. Mutated only on the event loop, so no lock.
_diffusion_persist_active = 0


def generation_in_flight() -> bool:
    """Stays true past marker clearing while gallery records are written; else watchdog cuts a live job"""
    return _inf._diffusion_persist_active > 0


_GENERATE_FAILURE_FALLBACK = "Image generation failed."
# Failure classes worth naming in the UI, as FIXED text: the engine's own message can embed local paths and argv, so only the class is reported.
_GENERATE_FAILURE_CLASSES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        # The last one is stable-diffusion.cpp's model manager: classified here only for a render that failed.
        ("out of memory", "outofmemory", "oom", "cannot make enough memory available"),
        "The device ran out of memory. Try a smaller size, fewer steps, or a smaller batch.",
    ),
    (
        ("decoded image contains nan",),
        "The model or VAE overflowed at this resolution and precision. Try a smaller resolution or another "
        "quant of this model.",
    ),
    (
        ("sd-server connection lost", "sd-cli exited", "process exited", "ggml_abort", "signal"),
        "The native image renderer stopped unexpectedly. Switch the engine to diffusers, or see "
        "the server log for its output.",
    ),
)


def _generate_failure_detail(message: str) -> str:
    """A user-facing reason for a failed generation, built only from fixed text.

    The bare literal left a real failure undiagnosable from the UI: on a Metal host the native
    renderer aborts inside its own text encoder, and the page showed "Image generation failed."
    with nothing to act on. Naming the CLASS of failure keeps the message useful without echoing
    the engine's text, which can carry local paths and argv."""
    text = str(message or "").lower()
    for needles, detail in _GENERATE_FAILURE_CLASSES:
        if any(_failure_text_mentions(text, n) for n in needles):
            return f"{_GENERATE_FAILURE_FALLBACK} {detail}"
    return _GENERATE_FAILURE_FALLBACK


def _failure_text_mentions(text: str, needle: str) -> bool:
    """Bare ``oom`` only as a word: a native renderer's log tail can echo the prompt ("a cozy room")."""
    if needle == "oom":
        return re.search(r"(?<![a-z0-9])oom(?![a-z0-9])", text) is not None
    return needle in text


# Keyed by account id, not account_scope(): the scope moves when the first managed account appears.
_external_image_runs: dict[str, set] = {}
_stopped_external_image_runs: set = set()


def _external_image_run_active() -> bool:
    return bool(_external_image_runs.get(_inf.current_account_id()))


def _stop_external_image_runs() -> bool:
    runs = [
        task
        for task in _external_image_runs.get(_inf.current_account_id()) or ()
        if not task.done()
    ]
    for task in runs:
        _stopped_external_image_runs.add(task)
        task.cancel()
    return bool(runs)


def _decode_external_images(encoded: list) -> list:
    from PIL import Image

    images = []
    for item in encoded:
        image = Image.open(io.BytesIO(base64.b64decode(item)))
        image.load()
        images.append(image)
    return images


# decode_b64_image's per-side limit, restated so a connection run does not import the diffusion stack.
_EXTERNAL_EDIT_MAX_SIDE = 4096


def _external_edit_uploads(sources: list[str]) -> list[bytes]:
    """Each base64 or data-URL source as an upright, flattened PNG (sd-server ignores EXIF orientation)."""
    from PIL import Image

    uploads = []
    for source in sources:
        raw = source.strip()
        if raw.startswith("data:"):
            raw = raw.partition(",")[2]
        try:
            image = Image.open(io.BytesIO(base64.b64decode(raw)))
            width, height = image.size
            # Checked from the header so a huge image is never loaded.
            oversized = max(width, height) > _EXTERNAL_EDIT_MAX_SIDE
            if not oversized:
                image.load()
                image = _mcp_flattened_rgb(exif_upright(image))
        except Exception as exc:  # noqa: BLE001 - surfaced as a 400
            # Not str(exc): Pillow's message includes the buffer's repr.
            raise ValueError("Could not decode the image to edit.") from exc
        if oversized:
            raise ValueError(
                f"Image is too large ({width}x{height}); maximum is "
                f"{_EXTERNAL_EDIT_MAX_SIDE}px per side."
            )
        buffer = io.BytesIO()
        image.save(buffer, format = "PNG", compress_level = 1)
        uploads.append(buffer.getvalue())
    return uploads


async def _external_image_generation(
    body: DiffusionGenerateRequest, request: Request
) -> DiffusionGenerateResponse:
    from core.inference import image_gallery
    from core.inference.llama_keepwarm import (
        untrack_current_media_request,
        untrack_current_request,
    )

    untrack_current_request(request.scope)
    untrack_current_media_request(request.scope)
    provider_id = body.provider_id.strip()
    external_model = (body.model or "").strip()
    if not external_model:
        raise HTTPException(
            status_code = 400,
            detail = "model is required when using an external image connection.",
        )
    editing = body.workflow == "edit"
    if (
        (not editing and (body.init_image or body.reference_images or body.workflow))
        or body.reference_resolution is not None
        or body.loras
        or body.controlnet
        or body.prompts
        or body.seeds
        or body.negative_prompt
        or body.mask_image
        or body.strength is not None
        or body.upscale is not None
        or body.localized_edit
        or body.sampler
        or body.schedule_type
        or body.shift is not None
        or body.base_shift is not None
        or body.max_shift is not None
        or body.mask_blur is not None
        or body.inpaint_only_masked is not None
        or body.inpaint_padding is not None
        or body.hires is not None
        or body.upscale_model
        or body.detailer is not None
        or body.cfg_interval_end is not None
    ):
        raise HTTPException(
            status_code = 400,
            detail = "An external image connection only supports text to image and image edits.",
        )
    if editing and not body.init_image:
        raise HTTPException(
            status_code = 400,
            detail = "init_image is required to edit an image through an external connection.",
        )

    config = await asyncio.to_thread(providers_db.get_provider, provider_id)
    if config is None:
        raise HTTPException(status_code = 404, detail = f"Provider config not found: {provider_id}")
    account_access.require_connection_model_allowed(config, external_model)
    _refuse_decision_connection(config["provider_type"], config.get("api_type"))
    if not config["is_enabled"]:
        raise HTTPException(
            status_code = 400,
            detail = f"Provider '{config['display_name']}' is disabled.",
        )
    base_url = config["base_url"] or get_base_url(config["provider_type"])
    if not base_url:
        raise HTTPException(status_code = 400, detail = "The connection has no base URL.")
    try:
        base_url = _inf.validate_provider_base_url(base_url)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None

    async with provider_config_guard(
        provider_id, shared_by_owner = bool(config.get("shared_by_owner"))
    ):
        current = await asyncio.to_thread(providers_db.get_provider, provider_id)
        routing_fields = ("provider_type", "base_url", "is_enabled")
        if current is None or any(
            current.get(field) != config.get(field) for field in routing_fields
        ):
            raise HTTPException(
                status_code = 409,
                detail = "Provider changed while the request was starting; retry.",
            )
        account_access.require_connection_model_allowed(current, external_model)
        api_key = await asyncio.to_thread(
            _inf.resolve_provider_api_key_or_400,
            provider_id,
            None,
            allow_saved_key = not _inf._request_has_api_key(request),
        )
        latest = await asyncio.to_thread(providers_db.get_provider, provider_id)
        if latest is None or any(
            latest.get(field) != current.get(field) for field in routing_fields
        ):
            raise HTTPException(
                status_code = 409,
                detail = "Provider changed while the request was starting; retry.",
            )

    client = _inf.ExternalProviderClient(
        provider_type = config["provider_type"],
        base_url = base_url,
        api_key = api_key,
        **_saved_extra_headers_kwarg(current, request),
        timeout = 600.0,
    )

    async def _edit() -> list[str]:
        try:
            uploads = await asyncio.to_thread(
                _inf._external_edit_uploads, [body.init_image, *(body.reference_images or [])]
            )
        except ValueError as exc:
            raise HTTPException(status_code = 400, detail = str(exc)) from None
        return await client.create_image_edits(
            prompt = body.prompt, model = external_model, n = body.batch_size, images = uploads
        )

    owner = _inf.current_account_id()
    generation_started = _inf.time.perf_counter()
    # Source normalization runs inside the tracked task, so a Stop during it cancels the edit.
    task = asyncio.create_task(
        _edit()
        if editing
        else client.create_images(
            prompt = body.prompt,
            model = external_model,
            n = body.batch_size,
            size = f"{body.width}x{body.height}",
        )
    )
    _external_image_runs.setdefault(owner, set()).add(task)
    try:
        try:
            try:
                encoded = await task
            except asyncio.CancelledError:
                if task not in _stopped_external_image_runs:
                    task.cancel()
                    raise
                from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
                raise HTTPException(status_code = 409, detail = DIFFUSION_CANCELLED_MSG) from None
            # Decode blocks for tens of ms per image: off the loop, like the save below.
            images = await asyncio.to_thread(_decode_external_images, encoded)
        except HTTPException:
            raise
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code = 502,
                detail = (
                    f"Image {'edit ' if editing else ''}endpoint returned HTTP "
                    f"{exc.response.status_code}: {exc.response.text[:300]}"
                ),
            ) from exc
        except httpx.HTTPError as exc:
            raise log_and_http_error(
                exc,
                502,
                "Could not reach the image endpoint.",
                event = "external_images.transport_error",
                log = _inf.logger,
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code = 502, detail = "The image endpoint did not return a usable image."
            ) from exc

        generation_seconds = _inf.time.perf_counter() - generation_started
        created_at = _inf.time.time()

        def _persist() -> list[dict]:
            return list(
                image_gallery.save_many(
                    (
                        image,
                        {
                            "prompt": body.prompt,
                            "width": image.width,
                            "height": image.height,
                            "steps": body.steps,
                            "guidance": body.guidance,
                            "seed": body.seed or 0,
                            "batch_index": index,
                            "batch_size": body.batch_size,
                            "generation_seconds": generation_seconds,
                            "generation_count": len(images),
                            "model": external_model,
                            "model_kind": "connection",
                            "created_at": created_at,
                            # Recorded like a local edit, so Restore reopens Edit.
                            **(
                                {
                                    "workflow": "edit",
                                    "reference_image_count": len(body.reference_images or [])
                                    or None,
                                }
                                if editing
                                else {}
                            ),
                        },
                    )
                    for index, image in enumerate(images)
                )
            )

        try:
            records = await asyncio.to_thread(_persist)
        except Exception as exc:
            _inf.logger.error("diffusion.persist_failed: %s", exc)
            raise HTTPException(status_code = 500, detail = "Failed to save the generated image.")
        return DiffusionGenerateResponse(images = [GalleryImage(**r) for r in records])
    finally:
        runs = _external_image_runs.get(owner)
        if runs is not None:
            runs.discard(task)
            if not runs:
                _external_image_runs.pop(owner, None)
        _stopped_external_image_runs.discard(task)


async def _enhance_generate_prompts(
    backend,
    request: DiffusionGenerateRequest,
    probe: Optional[dict] = None,
):
    """FLUX.3 prompt upsampling for one generate call (``EnhanceOutcome``). Every other family, and FLUX.3 with
    ``enhance_prompt=false``, passes its prompts through untouched. Never fails the generation: only a Stop during
    the upsampling surfaces, as the cancelled 409."""
    from core.inference import flux3_prompt_upsampler as pup
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG

    try:
        status = await asyncio.to_thread(backend.status)
        family = status.get("family") if status.get("loaded") else None
    except Exception as exc:  # noqa: BLE001 -- no status, no upsampling
        _inf.logger.debug("flux3.prompt_upsampler: status probe failed: %s", exc)
        status, family = {}, None
    if probe is not None and status:
        probe["status"] = status
    if not pup.supports_family(family):
        return pup.EnhanceOutcome(status = None)
    # A workflow the family refuses fails in the run anyway: no upsampler start (or vision load) ahead of that 400.
    workflows = status.get("workflows") or []
    if request.workflow and workflows and request.workflow not in workflows:
        return pup.EnhanceOutcome(status = None)
    if not pup.resolve_enhance(family, request.enhance_prompt):
        return pup.EnhanceOutcome(status = pup.STATUS_OFF)
    if account_access.managed_account():
        # The run below refuses a resident model this account may not use; refuse before the sidecar works for it.
        await asyncio.to_thread(account_access.require_media_generation_access, status, "diffusion")
    references = ([request.init_image] if request.init_image else []) + list(
        request.reference_images or []
    )
    # The sidecar takes GPU memory of its own: never beside another account's chat, image or video run.
    try:
        account_access.require_idle_other_accounts()
    except (HTTPException, account_access.GpuBusyForAnotherAccountError):
        return pup.EnhanceOutcome(status = pup.STATUS_UNAVAILABLE)
    try:
        with account_access.media_generation("diffusion"):
            outcome = await asyncio.to_thread(
                pup.enhance_for_generation,
                list(request.prompts or [request.prompt]),
                family_name = family,
                enhance_prompt = request.enhance_prompt,
                reference_images = references or None,
            )
    except pup.UpsamplerCancelledError:
        raise HTTPException(status_code = 409, detail = DIFFUSION_CANCELLED_MSG)
    if outcome.status not in (None, pup.STATUS_OFF):
        # Every attempted enhancement, a fallback too: a model swapped in meanwhile retries with its own default.
        from core.inference.diffusion_families import load_identity
        outcome.load = load_identity(status.get("repo_id"), status.get("base_repo"), family)
    return outcome


@studio_router.post("/images/generate", response_model = DiffusionGenerateResponse)
@account_access.gpu_busy_route
async def generate_diffusion_image(
    request: DiffusionGenerateRequest,
    http_request: Request,
    current_subject: str = Depends(_inf.get_current_subject),
):
    if request.provider_id:
        return await _inf._external_image_generation(request, http_request)
    # A run admitted mid-switch renders the old model with the new pick's settings, or is cancelled by the swap.
    # A load that already published its pipeline only finishes its tail (encoder pins): wait that out instead.
    if await asyncio.to_thread(_image_load_in_flight):
        stops_before = _inf._direct_stops
        waited = await _wait_image_load_tail(lambda: _inf._direct_stops != stops_before)
        if waited is None:
            # Stop while waiting: this run never reached the engine, so cancel_generate could not end it.
            from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
            raise HTTPException(status_code = 409, detail = DIFFUSION_CANCELLED_MSG)
        if not waited:
            raise HTTPException(
                status_code = 409,
                detail = IMAGE_LOAD_IN_FLIGHT_MSG,
                headers = problem_headers("loading", kind = "image"),
            )
    _inf._direct_image_runs += 1
    headers = http_request.headers if http_request is not None else {}
    more = headers.get("x-unsloth-more-runs") == "1"
    sequence = headers.get("x-unsloth-run-sequence") or ""
    # This run is the continuation its sequence was holding the queue for.
    _inf._direct_sequences.pop(sequence, None)
    stops = _inf._direct_stops
    finished = False
    try:
        if request.xy is not None:
            response = await _generate_xy_grid(request)
        else:
            response = await _inf._generate_diffusion_image_core(request)
        finished = True
        return response
    finally:
        _inf._direct_image_runs -= 1
        _inf._direct_image_last_end = _inf.time.monotonic()
        # A stopped or failed run ends the sequence: the page sends no more.
        if more and finished and stops == _inf._direct_stops:
            _inf._direct_sequences[sequence] = _inf._direct_image_last_end + _DIRECT_SEQUENCE_HOLD_S


# Running grids by account: a Stop between cells or before a queued cell finds no denoise to land on.
_xy_grid_stops: list[tuple[Optional[str], Any]] = []


def _stop_xy_grids() -> bool:
    account = _inf.current_account_id()
    tickets = [ticket for owner, ticket in _inf._xy_grid_stops if owner == account]
    for ticket in tickets:
        ticket.stop()
    return bool(tickets)


def _loaded_diffusion_layer_count() -> int:
    from core.inference.diffusion_engine_router import get_active_diffusion_engine
    from core.inference.diffusion_families import detect_family

    try:
        name = get_active_diffusion_engine().status().get("family")
    except Exception:  # noqa: BLE001 -- nothing loaded: the cell run answers that
        return 0
    family = detect_family("", name) if name else None
    return int(getattr(family, "layer_count", 0) or 0)


async def _generate_xy_grid(request: DiffusionGenerateRequest) -> DiffusionGenerateResponse:
    """Render every X/Y cell as its own gallery image, then save the labelled grid. A Stop or a failing cell ends the
    grid with that cell's error; the cells before it stay in the gallery."""
    from core.inference import diffusion_xy, image_gallery
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
    from core.inference.diffusion_segment import render_fence
    from core.inference.generation_ticket import GenerationTicket, generation_ticket

    try:
        plan = diffusion_xy.expand(request)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))
    layers = _loaded_diffusion_layer_count()
    if layers:
        raise HTTPException(
            status_code = 400,
            detail = f"xy needs one image per cell; the loaded model returns {layers} layers per image",
        )
    records: list[Optional[GalleryImage]] = [None] * len(plan.cells)
    pictures: list[Any] = [None] * len(plan.cells)
    # Progress stays active between cells and through the grid save, so a reload does not settle the run early.
    ticket = GenerationTicket()
    stop = (_inf.current_account_id(), ticket)
    _inf._diffusion_persist_active += 1
    try:
        _inf._xy_grid_stops.append(stop)
        with render_fence():
            for index in plan.order:
                if ticket.cancelled():
                    raise HTTPException(status_code = 409, detail = DIFFUSION_CANCELLED_MSG)
                captured: list[Any] = []
                # The engine binds each cell's cancel to the ticket before it waits for the slot.
                with generation_ticket(ticket):
                    result = await _inf._generate_diffusion_image_run(
                        plan.cells[index].request, captured = captured
                    )
                records[index] = result.images[0]
                # LANCZOS on a large render would block the event loop.
                pictures[index] = await asyncio.to_thread(diffusion_xy.fit_cell, captured[0], plan)
        # No await between these two: a Stop after the last cell ends the grid, one after this is not acknowledged.
        _inf._xy_grid_stops.remove(stop)
        if ticket.cancelled():
            raise HTTPException(status_code = 409, detail = DIFFUSION_CANCELLED_MSG)
        first = records[0]

        def _save_grid() -> dict:
            grid = diffusion_xy.compose_grid(pictures, plan)
            meta = first.model_dump(
                exclude = {"id", "url", "pinned", "archived", "order_at", "schema_version"}
            )
            meta.update(
                width = grid.width,
                height = grid.height,
                batch_index = 0,
                batch_size = 1,
                xy_grid = {
                    **plan.describe([request.xy.x, request.xy.y]),
                    "cells": [r.id for r in records],
                    "cell_width": first.width,
                    "cell_height": first.height,
                },
                created_at = _inf.time.time(),
            )
            return image_gallery.save(grid, meta)

        try:
            grid_record = await asyncio.to_thread(_save_grid)
        except Exception as exc:
            _inf.logger.error("diffusion.xy_grid_failed: %s", exc, exc_info = True)
            raise HTTPException(
                status_code = 500,
                detail = "The grid cells are in the gallery, but the grid image could not be saved.",
            )
    finally:
        if stop in _inf._xy_grid_stops:
            _inf._xy_grid_stops.remove(stop)
        _inf._diffusion_persist_active -= 1
    return DiffusionGenerateResponse(images = records, grid = GalleryImage(**grid_record))


async def _generate_diffusion_image_core(
    request: DiffusionGenerateRequest, pinned_load = None
) -> DiffusionGenerateResponse:
    """The local-engine image run, shared by the route and the chat generate_image tool."""
    from core.inference.diffusion_segment import render_fence

    # From before the run releases the mask segmenter until it ends: a Find cannot reload SAM 3 in the gap before the
    # render takes the engine's generation slot.
    with render_fence():
        return await _inf._generate_diffusion_image_run(request, pinned_load = pinned_load)


async def _generate_diffusion_image_run(
    request: DiffusionGenerateRequest,
    captured: Optional[list] = None,
    pinned_load = None,
) -> DiffusionGenerateResponse:
    from core.inference import image_gallery
    from core.inference.diffusion_conditioning import LocalizedEdit, omitted_txt2img_size
    from core.inference.diffusion_engine_router import get_active_diffusion_engine
    from core.inference.diffusion_families import (
        DIFFUSION_CANCELLED_MSG,
        DIFFUSION_NOT_LOADED_MSG,
        DiffusionModelReplacedError,
        load_identity,
        load_lora_signature,
    )
    from core.inference.diffusion_hires import record_fields as hires_record_fields
    from core.inference.diffusion_lora import LoraReloadRequiredError
    from core.inference.diffusion_memory import (
        IMAGE_REFUSAL_HEADER,
        IMAGE_REFUSAL_MEMORY_ESTIMATE,
        ImageActivationShortfallError,
        unified_memory_refusal_code,
    )
    from core.inference.mlx_diffusion_routing import FallbackLoadRefusedError

    backend = get_active_diffusion_engine()
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_media_adapters, request)
    # Validate before the render so an unrunnable pass never costs one.
    detailer = (
        await asyncio.to_thread(_detailer_settings, backend, request.detailer)
        if request.detailer is not None
        else None
    )
    # An edit that names no size matches Image 1 in the backend instead of the schema's 1024 square default.
    size_omitted = request.workflow == "edit" and not (
        {"width", "height"} & request.model_fields_set
    )
    txt2img_size_omitted = (
        request.workflow is None
        and request.init_image is None
        and not ({"width", "height"} & request.model_fields_set)
    )
    localized_edit = (
        LocalizedEdit(mode = request.localized_edit.mode, image = request.localized_edit.image)
        if request.localized_edit is not None
        else None
    )
    submitted = request
    generation_started = _inf.time.perf_counter()
    # FLUX.3 prompt upsampling runs ahead of the run, so the sidecar can leave the VRAM before the DiT denoises.
    # reuse the enhance step's status read (no second read)
    probe: dict = {}
    enhancement = await _enhance_generate_prompts(backend, request, probe)
    if enhancement.status != "applied":
        # A warm start still launching holds the engine's generation slot: a run that is not using the upsampler does
        # not wait it out.
        _cancel_upsampler_warm_start()
    # As the upsampler leaves before the DiT denoises, so does the mask segmenter (Find's SAM 3 on its keep-alive).
    await asyncio.to_thread(_inf._release_mask_segmenter_for_render)
    result = None
    for attempt in range(2):
        request = submitted
        status = None
        expected_load = None
        expected_load_loras = None
        if account_access.managed_account():
            status = backend.status()
            await asyncio.to_thread(
                account_access.require_media_generation_access, status, "diffusion"
            )
            if status.get("loaded"):
                expected_load = load_identity(
                    status.get("repo_id"), status.get("base_repo"), status.get("family")
                )
        # Omitted steps or guidance follow the loaded model, read again each attempt so a replacement brings its own.
        omitted = {"steps", "guidance"} - request.model_fields_set
        if omitted:
            if status is None:
                status = await asyncio.to_thread(backend.status)
            if status.get("loaded"):
                steps, guidance = await asyncio.to_thread(_image_generation_defaults, status)
                resolved = {"steps": steps, "guidance": guidance}
                request = request.model_copy(update = {key: resolved[key] for key in omitted})
                if expected_load is None:
                    expected_load = load_identity(
                        status.get("repo_id"), status.get("base_repo"), status.get("family")
                    )
            elif expected_load is None:
                # A load in flight would admit this run on its new model with the schema's values.
                # Pin to "nothing loaded" so that model is refused and the retry reads its defaults.
                expected_load = load_identity(None, None, None)
        if request.loras is None:
            # Omitted = the load's adapters (as /v1/images/generations); [] renders without any.
            if status is None:
                status = probe.pop("status", None) if attempt == 0 else None
            if status is None:
                try:
                    status = await asyncio.to_thread(backend.status)
                except Exception as exc:  # noqa: BLE001 -- no status, no load adapters: the engine's default stands
                    _inf.logger.debug(
                        "images.generate: status read for the omitted loras failed: %s", exc
                    )
        if request.loras is None and status is not None:
            loaded = bool(status.get("loaded"))
            pairs = _load_lora_defaults(status) if loaded else []
            # The pin above is repo / base / family only: a same-model reload with other adapters must retry too.
            expected_load_loras = (
                load_lora_signature(status.get("load_lora_specs")) if loaded else ()
            )
            if pairs:
                request = request.model_copy(
                    update = {"loras": [LoraSpec(id = i, weight = w) for (i, w) in pairs]}
                )
            if expected_load is None:
                # Pinned even when it resolved to none: a load swapped in before the slot retries with its own set.
                expected_load = (
                    load_identity(
                        status.get("repo_id"), status.get("base_repo"), status.get("family")
                    )
                    if loaded
                    else load_identity(None, None, None)
                )
        if txt2img_size_omitted:
            if status is None:
                status = probe.pop("status", None) if attempt == 0 else None
            if status is None:
                try:
                    status = await asyncio.to_thread(backend.status)
                except Exception as exc:  # noqa: BLE001 -- no status, no family size: the schema's stands
                    _inf.logger.debug(
                        "images.generate: status read for the omitted size failed: %s", exc
                    )
            size = (
                omitted_txt2img_size(status.get("family"))
                if status is not None and status.get("loaded")
                else None
            )
            if size is not None:
                request = request.model_copy(update = {"width": size[0], "height": size[1]})
                if expected_load is None:
                    # a replaced model retries with its own default size
                    expected_load = load_identity(
                        status.get("repo_id"), status.get("base_repo"), status.get("family")
                    )
        if enhancement.load is not None:
            # Captions are written for one family: a model swapped in since then retries with fresh ones.
            expected_load = enhancement.load
        if pinned_load is not None:
            expected_load = pinned_load
        # Ahead of the run: milestones key off the previous poll, so a resumed range logs nothing.
        _inf.reset_media_generation_progress("image")
        try:
            with account_access.media_generation("diffusion"):
                result = await _image_generate_in_thread(
                    backend.generate,
                    expected_load = expected_load,
                    **_expected_load_loras_kwarg(backend.generate, expected_load_loras),
                    prompt = enhancement.encoded(request.prompt),
                    negative_prompt = request.negative_prompt,
                    width = None if size_omitted else request.width,
                    height = None if size_omitted else request.height,
                    steps = request.steps,
                    guidance = request.guidance,
                    seed = request.seed,
                    batch_size = request.batch_size,
                    prompts = (
                        [enhancement.encoded(p) for p in request.prompts]
                        if request.prompts
                        else request.prompts
                    ),
                    seeds = request.seeds,
                    init_image = request.init_image,
                    mask_image = request.mask_image,
                    strength = request.strength,
                    upscale = request.upscale,
                    reference_images = request.reference_images,
                    workflow = None if request.workflow == "outpaint" else request.workflow,
                    reference_resolution = request.reference_resolution,
                    localized_edit = localized_edit,
                    # Owner only: oversized runs spill into RAM on Windows and can stall the host; env var applies to all
                    allow_oversized = request.allow_oversized
                    and not account_access.managed_account(),
                    loras = [(l.id, l.weight) for l in request.loras] if request.loras else None,
                    controlnet = (
                        (
                            request.controlnet.id,
                            request.controlnet.image,
                            request.controlnet.control_type,
                            request.controlnet.strength,
                            request.controlnet.guidance_start,
                            request.controlnet.guidance_end,
                        )
                        if request.controlnet
                        else None
                    ),
                    **_live_preview_kwarg(backend.generate, request.live_preview),
                    **_sampler_kwargs(backend.generate, request.sampler, request.schedule_type),
                    **_sd_controls_kwargs(backend.generate, request),
                    **_shift_kwargs(backend.generate, request),
                    **_cfg_interval_kwargs(backend.generate, request),
                    **_inpaint_mask_kwargs(backend.generate, request),
                    **_hires_kwargs(backend.generate, request),
                )
            break
        except ImageActivationShortfallError as exc:
            # Tagged so the Images page can offer "Generate anyway".
            raise HTTPException(
                status_code = 400,
                detail = str(exc),
                headers = {IMAGE_REFUSAL_HEADER: IMAGE_REFUSAL_MEMORY_ESTIMATE},
            )
        except LoraReloadRequiredError as exc:
            raise HTTPException(
                status_code = 400,
                detail = str(exc),
                headers = {IMAGE_REFUSAL_HEADER: exc.refusal},
            )
        except ValueError as exc:
            raise HTTPException(status_code = 400, detail = str(exc))
        except FallbackLoadRefusedError as exc:
            raise exc.http from exc
        except DiffusionModelReplacedError as exc:
            if attempt > 0 or pinned_load is not None:
                raise HTTPException(status_code = 409, detail = str(exc)) from exc
            # The caption was written for the replaced model's family.
            enhancement = await _enhance_generate_prompts(backend, request)
            continue
        except RuntimeError as exc:
            # Match these two EXACT client-state messages (409); other RuntimeErrors are failures.
            msg = str(exc)
            if msg == DIFFUSION_NOT_LOADED_MSG:
                raise HTTPException(
                    status_code = 409,
                    detail = msg,
                    headers = problem_headers("not_loaded", kind = "image"),
                )
            if msg == DIFFUSION_CANCELLED_MSG:
                raise HTTPException(status_code = 409, detail = msg)
            refusal = unified_memory_refusal_code(exc)
            if refusal is not None:
                raise HTTPException(
                    status_code = 400,
                    detail = msg,
                    headers = {IMAGE_REFUSAL_HEADER: refusal},
                )
            _inf.logger.error("diffusion.generate_failed: %s", exc, exc_info = True)
            raise HTTPException(status_code = 500, detail = _generate_failure_detail(msg))
        except Exception as exc:
            _inf.logger.error("diffusion.generate_failed: %s", exc, exc_info = True)
            raise HTTPException(status_code = 500, detail = _generate_failure_detail(str(exc)))

    if detailer is not None:
        # The render's active marker is down: hold "active" through the persist so recovery never sees it finished.
        _inf._diffusion_persist_active += 1
        try:
            with account_access.media_generation("diffusion"):
                # Crop inpaints wait on the render slot too, so use the same pool.
                await _image_generate_in_thread(
                    _run_detailer, backend, request, result, enhancement, detailer
                )
        except BaseException:
            _inf._diffusion_persist_active -= 1
            raise

    generation_seconds = _inf.time.perf_counter() - generation_started
    # After the Detailer, so an X/Y cell is the picture the gallery keeps.
    if captured is not None:
        captured.extend(result["images"])
    # Persist each image with its full recipe. BOTH engines batch with a distinct seed per image, returned in ``seeds``, so each is individually reproducible.
    created_at = _inf.time.time()
    per_image_seeds = result.get("seeds")
    # A prompts/seeds LIST drives the image count and each image's own seed, so persist those as single-image recipes keyed on that seed.
    list_driven = bool(request.prompts or request.seeds)

    def _persist() -> list[dict]:
        items = []
        for index, image in enumerate(result["images"]):
            seed = (
                per_image_seeds[index]
                if per_image_seeds and index < len(per_image_seeds)
                else result["seed"]
            )
            # A prompts-list batch records each image's OWN prompt so its recipe replays exactly.
            typed_prompt = (
                request.prompts[index]
                if request.prompts and index < len(request.prompts)
                else request.prompt
            )
            items.append(
                (
                    image,
                    {
                        "prompt": typed_prompt,
                        # The caption actually encoded (FLUX.3 prompt upsampling); replaying it with
                        # enhance_prompt=false reproduces the image.
                        "enhanced_prompt": enhancement.caption_for(typed_prompt),
                        "prompt_enhancement": enhancement.status_for(typed_prompt),
                        "negative_prompt": result.get("negative_prompt"),
                        # Persist the ACTUAL output size, not the request sliders: the conditioned workflows derive it from the upload.
                        "width": getattr(image, "width", None) or request.width,
                        "height": getattr(image, "height", None) or request.height,
                        "steps": request.steps,
                        "guidance": request.guidance,
                        "seed": seed,
                        # Base seed the batch launched with. The native engine derives per-image seeds as base + index, so restore replays from this base. A list-driven image carries its OWN seed.
                        "batch_seed": seed if list_driven else result["seed"],
                        # Position within the batch (shared timestamp), so the export filename stays unique.
                        "batch_index": index,
                        # The batch shares one seed, so reproducing a batch_index>0 image needs the original batch_size.
                        "batch_size": 1 if list_driven else request.batch_size,
                        "generation_seconds": generation_seconds,
                        "generation_count": len(result["images"]),
                        "model": result.get("repo_id"),
                        **({"engine": result["engine"]} if result.get("engine") else {}),
                        # The BUILD the image came off, not just the repo id: a GGUF repo holds many quants, a dense load may be torchao-
                        # quantised, and a bake is not the same build as the adapter-less one. Absent on records written before this existed.
                        "model_kind": result.get("model_kind"),
                        "gguf_filename": result.get("gguf_filename"),
                        "transformer_quant": result.get("transformer_quant"),
                        # Text encoder quant changes conditioning, is often the largest part; memory mode gates torchao TE.
                        "text_encoder_quant": result.get("text_encoder_quant"),
                        "memory_mode": result.get("memory_mode"),
                        "offload_policy": result.get("offload_policy"),
                        "denoiser_offload": result.get("denoiser_offload"),
                        "speed_mode": result.get("speed_mode"),
                        "attention_backend": result.get("attention_backend"),
                        "transformer_cache": result.get("transformer_cache"),
                        "cpu_offload": result.get("cpu_offload"),
                        "baked_loras": list(result.get("baked_loras") or []),
                        # The adapters APPLIED to this generation. A baked-but-disabled adapter is recorded above as part of the build instead.
                        "loras": [f"{l.id}:{l.weight:g}" for l in request.loras or []],
                        "controlnet": (
                            f"{request.controlnet.id}:{request.controlnet.control_type}:"
                            f"{request.controlnet.strength:g}"
                            # strength 0 is disabled and skipped before loading/conditioning, so do not claim a ControlNet was applied in the recipe/metadata.
                            if request.controlnet and request.controlnet.strength > 0
                            else None
                        ),
                        # Uploaded images are deliberately not persisted; the client asks for them again on restore.
                        "workflow": (
                            "outpaint"
                            if request.workflow == "outpaint"
                            and result.get("workflow") == "inpaint"
                            else result.get("workflow")
                        ),
                        "strength": request.strength,
                        "upscale": request.upscale,
                        "upscale_model": result.get("upscale_model"),
                        **hires_record_fields(result.get("hires")),
                        "controlnet_guidance": (
                            f"{request.controlnet.guidance_start:g}:{request.controlnet.guidance_end:g}"
                            if request.controlnet and request.controlnet.strength > 0
                            else None
                        ),
                        "reference_image_count": len(request.reference_images or []) or None,
                        # From the engine, not the request: an omitted resolution resolves to the family default.
                        "reference_resolution": result.get("reference_resolution"),
                        "localized_edit": result.get("localized_edit"),
                        "sampler": result.get("sampler"),
                        "schedule_type": result.get("schedule_type"),
                        "prompt_weighting": result.get("prompt_weighting"),
                        "clip_skip": result.get("clip_skip"),
                        "cfg_rescale": result.get("cfg_rescale"),
                        "variation_seed": (
                            result["variation_seeds"][index]
                            if result.get("variation_seeds")
                            and index < len(result["variation_seeds"])
                            else None
                        ),
                        "variation_strength": result.get("variation_strength"),
                        **{
                            key: result[key]
                            for key in (
                                "cfg_interval_end",
                                "shift",
                                "base_shift",
                                "max_shift",
                                "embeddings",
                                "mask_blur",
                                "inpaint_only_masked",
                                "inpaint_padding",
                            )
                            if result.get(key) not in (None, [])
                        },
                        **(
                            {"detailer": result["detailer"][index]}
                            if result.get("detailer") and index < len(result["detailer"])
                            else {}
                        ),
                        "created_at": created_at,
                    },
                )
            )
        return list(image_gallery.save_many(items))

    # Hold generate-progress "active" across the persist so a reload mount probe cannot refresh the gallery before these records exist.
    _inf._diffusion_persist_active += 1
    try:
        with account_access.media_generation("diffusion"):
            records = await asyncio.to_thread(_persist)
    except Exception as exc:
        _inf.logger.error("diffusion.persist_failed: %s", exc)
        raise HTTPException(status_code = 500, detail = "Failed to save the generated image.")
    finally:
        _inf._diffusion_persist_active -= 2 if detailer is not None else 1

    return DiffusionGenerateResponse(images = [GalleryImage(**r) for r in records])


@studio_router.get("/images/gallery", response_model = GalleryListResponse)
async def list_gallery_images(
    limit: int = 50,
    offset: int = 0,
    archived: bool = False,
    current_subject: str = Depends(_inf.get_current_subject),
):
    from core.inference import image_gallery
    from pydantic import ValidationError

    limit = max(1, min(limit, 200))
    offset = max(0, offset)

    # Validate inside the pager so offset/limit/has_more count only valid rows (else scroll stalls).
    def _valid_gallery_image(record: dict) -> bool:
        try:
            GalleryImage(**record)
        except ValidationError:
            return False
        return True

    # Fetch one extra to learn whether more remain, without a second scan.
    records = await asyncio.to_thread(
        image_gallery.list_images,
        limit + 1,
        offset,
        valid = _valid_gallery_image,
        archived = archived,
    )
    has_more = len(records) > limit
    images = [GalleryImage(**r) for r in records[:limit]]
    return GalleryListResponse(images = images, has_more = has_more)


@studio_router.get("/images/gallery/{image_id}/file")
async def get_gallery_image_file(
    image_id: str,
    thumb: Optional[int] = None,
    current_subject: str = Depends(_inf.get_current_subject),
):
    """Serve the original PNG or a WebP thumbnail when ``thumb`` is set."""
    from core.inference import image_gallery

    # Ownership-gate the serve like delete/clear: resolve only an Unsloth-owned PNG, so a guessed stem cannot stream out a foreign file.
    path = await asyncio.to_thread(image_gallery.owned_image_path, image_id)
    if path is None:
        raise HTTPException(status_code = 404, detail = "Image not found.")
    # Immutable content (id is unique per image), so let the browser cache it.
    headers = {"Cache-Control": "private, max-age=31536000, immutable"}
    if thumb is not None:
        size = max(32, min(1024, thumb))
        try:
            data = await asyncio.to_thread(image_gallery.thumbnail, path, size)
        except Exception as exc:  # noqa: BLE001 -- fall back to the PNG
            _inf.logger.warning("Gallery thumbnail failed for %s: %s", image_id, exc)
        else:
            return Response(content = data, media_type = "image/webp", headers = headers)
    data = await asyncio.to_thread(path.read_bytes)
    return Response(content = data, media_type = "image/png", headers = headers)


@studio_router.post("/search-images/lookup")
async def lookup_search_images(
    payload: SearchImagesLookupRequest, current_subject: str = Depends(_inf.get_current_subject)
):
    # Illustrates a finished answer whose model never asked; same lookup as the tool.
    from core.inference import search_images
    from core.inference.tools import IMAGE_SEARCH_DISABLED, _image_search

    if not search_images.search_images_enabled():
        raise HTTPException(status_code = 403, detail = IMAGE_SEARCH_DISABLED)
    raw = await asyncio.to_thread(_image_search, payload.subjects, 20)
    text, images = search_images.split_images_envelope(raw)
    return {"text": text, "images": images}


@studio_router.get("/search-images/{image_id}")
async def get_search_image_thumbnail(
    image_id: str, current_subject: str = Depends(_inf.get_current_subject)
):
    # Id-only on purpose: no URL parameter, so this cannot become a generic image proxy.
    from core.inference import search_images

    # fullmatch, as the store does: `$` also matches before a trailing newline.
    if not search_images.IMAGE_ID_RE.fullmatch(image_id or ""):
        raise HTTPException(status_code = 404, detail = "Image not found.")
    data = await asyncio.to_thread(search_images.thumbnail_bytes, image_id)
    if data is None:
        raise HTTPException(status_code = 404, detail = "Image not found.")
    return Response(
        content = data,
        media_type = "image/jpeg",
        headers = {
            "Cache-Control": "private, max-age=86400",
            "X-Content-Type-Options": "nosniff",
            "Content-Disposition": f'inline; filename="{image_id}.jpg"',
        },
    )


@studio_router.post("/images/gallery/{image_id}/move", response_model = GalleryImage)
async def move_gallery_image(
    image_id: str,
    body: GalleryMoveRequest,
    current_subject: str = Depends(_inf.get_current_subject),
):
    """Move one image to just after ``after_id``. Dropping among pins pins it, elsewhere unpins it."""
    from core.inference import image_gallery

    try:
        record = await asyncio.to_thread(image_gallery.move, image_id, body.after_id)
    except KeyError:
        # The neighbour left the shelf; the client resyncs.
        raise HTTPException(status_code = 409, detail = "The gallery changed; try the move again.")
    except OSError as exc:
        _inf.logger.warning("image_gallery.move_failed: %s", exc)
        raise HTTPException(status_code = 500, detail = "Could not save the new order.")
    if record is None:
        raise HTTPException(status_code = 404, detail = "Image not found.")
    return GalleryImage(**record)


@studio_router.post("/images/gallery/{image_id}/project", response_model = GalleryProjectResponse)
async def add_gallery_image_to_project(
    image_id: str,
    body: GalleryProjectRequest,
    current_subject: str = Depends(_inf.get_current_subject),
):
    """Copy one image into a chat project's folder."""
    from core.inference import image_gallery
    from core.inference.gallery_projects import ProjectNotFound, copy_into_project

    path = await asyncio.to_thread(image_gallery.owned_image_path, image_id)
    if path is None:
        raise HTTPException(status_code = 404, detail = "Image not found.")
    try:
        result = await asyncio.to_thread(copy_into_project, path, body.project_id, "images")
    except ProjectNotFound:
        raise HTTPException(status_code = 404, detail = "Project not found.")
    except OSError as exc:
        _inf.logger.warning("image_gallery.add_to_project_failed: %s", exc)
        raise HTTPException(status_code = 500, detail = "Could not copy the image into the project.")
    return GalleryProjectResponse(**result)


@studio_router.patch("/images/gallery/{image_id}", response_model = GalleryImage)
async def update_gallery_image_flags(
    image_id: str,
    patch: GalleryFlagsPatch,
    current_subject: str = Depends(_inf.get_current_subject),
):
    """Pin/unpin or archive/restore one image. Omitted fields are left alone."""
    from core.inference import image_gallery

    try:
        record = await asyncio.to_thread(
            image_gallery.set_flags, image_id, pinned = patch.pinned, archived = patch.archived
        )
    except OSError as exc:
        # The client applied this optimistically, so a silent miss would undo on reload.
        _inf.logger.warning("image_gallery.set_flags_failed: %s", exc)
        raise HTTPException(status_code = 500, detail = "Could not save the change to this image.")
    if record is None:
        raise HTTPException(status_code = 404, detail = "Image not found.")
    return GalleryImage(**record)


@studio_router.delete("/images/gallery/{image_id}")
async def delete_gallery_image(
    image_id: str, current_subject: str = Depends(_inf.get_current_subject)
):
    from core.inference import image_gallery

    deleted = await asyncio.to_thread(image_gallery.delete, image_id)
    if not deleted:
        raise HTTPException(status_code = 404, detail = "Image not found.")
    return {"deleted": True}


@studio_router.delete("/images/gallery")
async def clear_gallery_images(current_subject: str = Depends(_inf.get_current_subject)):
    from core.inference import image_gallery
    from core.inference.gallery_flags import FlagsUnavailable

    try:
        removed = await asyncio.to_thread(image_gallery.clear)
    except FlagsUnavailable as exc:
        # Refuse rather than delete the archive we cannot prove is archived.
        _inf.logger.warning("image_gallery.clear_blocked: %s", exc)
        raise HTTPException(
            status_code = 503,
            detail = "Could not read the gallery's pin/archive data, so clearing was stopped to "
            "avoid deleting archived images.",
        )
    return {"removed": removed}


@studio_router.get("/audio/gallery", response_model = AudioGalleryListResponse)
async def list_gallery_audio(
    limit: int = 50,
    offset: int = 0,
    before_mtime: Optional[float] = None,
    before_id: Optional[str] = None,
    before_pin: Optional[float] = None,
    archived: bool = False,
    current_subject: str = Depends(_inf.get_current_subject),
):
    from core.inference import audio_gallery
    from pydantic import ValidationError

    limit = max(1, min(limit, 200))
    offset = max(0, offset)
    if (before_mtime is None) != (before_id is None):
        raise HTTPException(status_code = 400, detail = "Incomplete audio gallery cursor.")
    before = None
    if before_mtime is not None and before_id is not None:
        # A cursor without before_pin (older clients, or an unpinned clip) takes the clip's own rank.
        if before_pin is None:
            before_pin = await asyncio.to_thread(audio_gallery.pin_rank, before_id)
        before = (before_pin, before_mtime, before_id)

    # validate inside the pager so offset, limit and has_more count over the accepted domain
    def _valid_gallery_audio(record: dict) -> bool:
        try:
            AudioGalleryItem(**record)
        except ValidationError:
            return False
        return True

    # fetch one extra to learn whether more remain, without a second scan
    entries = await asyncio.to_thread(
        audio_gallery.list_audio_page,
        limit + 1,
        offset,
        before = before,
        valid = _valid_gallery_audio,
        archived = archived,
    )
    has_more = len(entries) > limit
    visible = entries[:limit]
    audio = [AudioGalleryItem(**record) for record, _ in visible]
    next_cursor = visible[-1][1] if has_more and visible else None
    return AudioGalleryListResponse(
        audio = audio,
        has_more = has_more,
        next_before_mtime = next_cursor[1] if next_cursor else None,
        next_before_id = next_cursor[2] if next_cursor else None,
        next_before_pin = next_cursor[0] if next_cursor and next_cursor[0] > float("-inf") else None,
    )


@router.get("/audio/gallery/{audio_id}/file")
async def get_gallery_audio_file(
    audio_id: str, current_subject: str = Depends(_inf.get_current_subject)
):
    from core.inference import audio_gallery

    # ownership-gate the serve like delete/clear, so a guessed stem cannot stream out a foreign file
    path = await asyncio.to_thread(audio_gallery.owned_audio_path, audio_id)
    if path is None:
        raise HTTPException(status_code = 404, detail = "Audio not found.")
    from fastapi.responses import FileResponse

    # immutable content (id is unique per clip), so let the browser cache it
    return FileResponse(
        path,
        media_type = "audio/wav",
        headers = {"Cache-Control": "private, max-age=31536000, immutable"},
    )


@router.get("/audio/gallery/{audio_id}/signed-url")
async def get_gallery_audio_signed_url(
    audio_id: str,
    request: Request,
    current_subject: str = Depends(_inf.get_current_subject),
):
    """A key-free link to one clip (bearer-gated to mint, HMAC to use), on the mount called."""
    from auth.authentication import request_admitted_without_credential

    if request_admitted_without_credential(request):
        raise HTTPException(
            status_code = 403,
            detail = "Audio links can only be created from the Unsloth UI or with an API key.",
        )
    from core.inference import audio_gallery

    if await asyncio.to_thread(audio_gallery.owned_audio_path, audio_id) is None:
        raise HTTPException(status_code = 404, detail = "Audio not found.")
    token = _sign_audio_id(audio_id)
    return {
        "url": _v1_url(
            request, f"/api/inference/audio/gallery/{audio_id}/file-signed?token={token}"
        )
    }


@router.get("/audio/gallery/{audio_id}/file-signed")
async def get_gallery_audio_file_signed(audio_id: str, token: str = Query(...)):
    """Serve one clip gated by the HMAC token instead of the bearer. No auth dependency, so the
    token's account is bound with run_as: without it the owner's gallery would resolve."""
    from core.inference import audio_gallery

    account = media_link_account(_verify_audio_link_token(token), audio_id)
    if account is None:
        raise HTTPException(status_code = 401, detail = "Invalid or expired audio link.")
    path = await asyncio.to_thread(run_as, account, audio_gallery.owned_audio_path, audio_id)
    if path is None:
        raise HTTPException(status_code = 404, detail = "Audio not found.")
    from fastapi.responses import FileResponse

    return FileResponse(
        path,
        media_type = "audio/wav",
        headers = {"Cache-Control": "private, max-age=31536000, immutable"},
    )


@studio_router.get("/audio/gallery/{audio_id}/source/file")
async def get_gallery_audio_source_file(
    audio_id: str, current_subject: str = Depends(_inf.get_current_subject)
):
    """The upload a conversion clip converted, when it kept a copy."""
    from core.inference import audio_gallery

    path = await asyncio.to_thread(audio_gallery.owned_source_path, audio_id)
    if path is None:
        raise HTTPException(status_code = 404, detail = "Audio not found.")
    from fastapi.responses import FileResponse

    return FileResponse(
        path,
        media_type = "audio/wav",
        headers = {"Cache-Control": "private, max-age=31536000, immutable"},
    )


@studio_router.patch("/audio/gallery/{audio_id}", response_model = AudioGalleryItem)
async def update_gallery_audio_flags(
    audio_id: str,
    patch: AudioGalleryFlagsPatch,
    current_subject: str = Depends(_inf.get_current_subject),
):
    from core.inference import audio_gallery

    try:
        record = await asyncio.to_thread(
            audio_gallery.set_flags, audio_id, pinned = patch.pinned, archived = patch.archived
        )
    except OSError as exc:
        _inf.logger.warning("audio_gallery.set_flags_failed: %s", exc)
        raise HTTPException(status_code = 500, detail = "Could not save the change to this clip.")
    if record is None:
        raise HTTPException(status_code = 404, detail = "Audio not found.")
    return AudioGalleryItem(**record)


@studio_router.post("/audio/gallery/{audio_id}/move", response_model = AudioGalleryItem)
async def move_gallery_audio(
    audio_id: str,
    body: GalleryMoveRequest,
    current_subject: str = Depends(_inf.get_current_subject),
):
    """Move one clip to just after ``after_id``. Dropping among pins pins it, elsewhere unpins it."""
    from core.inference import audio_gallery

    try:
        record = await asyncio.to_thread(audio_gallery.move, audio_id, body.after_id)
    except KeyError:
        # The neighbour left history; the client resyncs.
        raise HTTPException(status_code = 409, detail = "The gallery changed; try the move again.")
    except OSError as exc:
        _inf.logger.warning("audio_gallery.move_failed: %s", exc)
        raise HTTPException(status_code = 500, detail = "Could not save the new order.")
    if record is None:
        raise HTTPException(status_code = 404, detail = "Audio not found.")
    return AudioGalleryItem(**record)


@studio_router.post("/audio/gallery/{audio_id}/project", response_model = GalleryProjectResponse)
async def add_gallery_audio_to_project(
    audio_id: str,
    body: GalleryProjectRequest,
    current_subject: str = Depends(_inf.get_current_subject),
):
    """Copy one clip into a chat project's folder."""
    from core.inference import audio_gallery
    from core.inference.gallery_projects import ProjectNotFound, copy_into_project

    path = await asyncio.to_thread(audio_gallery.owned_audio_path, audio_id)
    if path is None:
        raise HTTPException(status_code = 404, detail = "Audio not found.")
    try:
        result = await asyncio.to_thread(copy_into_project, path, body.project_id, "audio")
    except ProjectNotFound:
        raise HTTPException(status_code = 404, detail = "Project not found.")
    except OSError as exc:
        _inf.logger.warning("audio_gallery.add_to_project_failed: %s", exc)
        raise HTTPException(status_code = 500, detail = "Could not copy the clip into the project.")
    return GalleryProjectResponse(**result)


@studio_router.delete("/audio/gallery/{audio_id}")
async def delete_gallery_audio(
    audio_id: str, current_subject: str = Depends(_inf.get_current_subject)
):
    from core.inference import audio_gallery

    deleted = await asyncio.to_thread(audio_gallery.delete, audio_id)
    if not deleted:
        raise HTTPException(status_code = 404, detail = "Audio not found.")
    return {"deleted": True}


@studio_router.delete("/audio/gallery/group/{group_id}")
async def delete_gallery_audio_group(
    group_id: str, current_subject: str = Depends(_inf.get_current_subject)
):
    """A run's clips in one call, so the page drops them together instead of stem by stem."""
    from core.inference import audio_gallery
    from core.inference.gallery_flags import FlagsUnavailable

    try:
        removed = await asyncio.to_thread(audio_gallery.delete_group, group_id)
    except FlagsUnavailable as exc:
        _inf.logger.warning("audio_gallery.delete_group_blocked: %s", exc)
        raise HTTPException(
            status_code = 503,
            detail = "Could not read the gallery's archive data, so deleting was stopped to "
            "avoid deleting archived clips.",
        )
    if not removed:
        raise HTTPException(status_code = 404, detail = "Audio not found.")
    return {"removed": removed}


@studio_router.delete("/audio/gallery")
async def clear_gallery_audio(
    workflow: Optional[Literal["speak", "clone", "edit", "convert", "music", "separate"]] = None,
    current_subject: str = Depends(_inf.get_current_subject),
):
    from core.inference import audio_gallery
    from core.inference.gallery_flags import FlagsUnavailable

    try:
        removed = await asyncio.to_thread(audio_gallery.clear, workflow = workflow)
    except FlagsUnavailable as exc:
        _inf.logger.warning("audio_gallery.clear_blocked: %s", exc)
        raise HTTPException(
            status_code = 503,
            detail = "Could not read the gallery's archive data, so clearing was stopped to "
            "avoid deleting archived clips.",
        )
    return {"removed": removed}


@router.post("/audio/inputs", status_code = 201, response_model = AudioInputRecord)
async def upload_audio_input(
    request: Request,
    response: Response,
    name: str = Query("audio", max_length = 255),
    current_subject: str = Depends(_inf.get_current_subject),
):
    """Store a raw audio body (any container), decoded once to WAV; a re-upload of the same audio
    returns the existing record with 200."""
    from core.inference import audio_inputs
    from utils.upload_limits import audio_input_max_bytes

    cap = audio_input_max_bytes()
    declared = request.headers.get("content-length")
    try:
        if cap is not None and declared is not None and int(declared) > cap:
            raise HTTPException(status_code = 413, detail = "Audio is too large.")
    except ValueError:
        pass
    try:
        record, created = await audio_inputs.save_stream(request.stream(), name)
    except audio_inputs.AudioInputError as exc:
        raise _audio_source_error(exc) from None
    if not created:
        response.status_code = 200
    return AudioInputRecord(**{**record, "url": _v1_url(request, record["url"])})


@router.get("/audio/inputs/{input_id}/file")
async def get_audio_input_file(
    input_id: str, current_subject: str = Depends(_inf.get_current_subject)
):
    from core.inference import audio_inputs
    from fastapi.responses import FileResponse

    path = await asyncio.to_thread(audio_inputs.input_path, input_id)
    if path is None:
        raise HTTPException(status_code = 404, detail = "This reference expired. Add it again.")
    return FileResponse(
        path, media_type = "audio/wav", headers = {"Cache-Control": "private, max-age=3600"}
    )


@router.delete("/audio/inputs/{input_id}")
async def delete_audio_input(
    input_id: str, current_subject: str = Depends(_inf.get_current_subject)
):
    from core.inference import audio_inputs
    if not await asyncio.to_thread(audio_inputs.delete, input_id):
        raise HTTPException(status_code = 404, detail = "Audio not found.")
    return {"removed": True}


@studio_router.post("/audio/inputs/{input_id}/transcribe", response_model = AudioInputTranscript)
async def transcribe_audio_input(
    input_id: str,
    body: AudioInputTranscribeRequest,
    request: Request,
    clip_id: Optional[str] = Query(None, max_length = 128),
    voice_id: Optional[str] = Query(None, max_length = 128),
    current_subject: str = Depends(_inf.get_current_subject),
):
    """What is said in an input (or, with the path id ``source``, a history clip or saved voice),
    over the first 30 s a clone uses. Saves nothing to the transcript history."""
    from core.inference import audio_inputs
    from core.inference.audio_cpp_convert import CONVERT_SOURCE_MAX_SECONDS

    ref = {
        # ``source`` (or ``-``) means the query's clip_id/voice_id; a real input id with one is refused.
        "input_id": None if input_id in ("source", "-") else input_id,
        "clip_id": clip_id,
        "voice_id": voice_id,
    }

    def _prepare() -> bytes:
        source = audio_inputs.resolve_source(ref)
        if body.purpose == "convert":
            cap = CONVERT_SOURCE_MAX_SECONDS
        else:
            cap = None if source.kind == "voice" else audio_inputs.REFERENCE_MAX_SECONDS
        path = audio_inputs.prepared_path(source, 16000, max_seconds = cap)
        return path.read_bytes()

    try:
        raw = await asyncio.to_thread(_prepare)
    except audio_inputs.AudioInputError as exc:
        raise _audio_source_error(exc) from None
    result = await _inf._transcribe_audio_result(
        raw,
        body.model,
        body.language,
        False,
        body.engine,
        request,
        body.device,
        context_length = body.context_length,
    )
    return AudioInputTranscript(
        text = str(result.get("text") or "").strip(),
        language = result.get("language") or None,
        model = body.model,
    )


@studio_router.get("/audio/catalog", response_model = AudioCatalogResponse)
async def audio_catalog(current_subject: str = Depends(_inf.get_current_subject)):
    """The audio.cpp models Unsloth Studio can offer, filtered to what this account may see."""
    from core.inference.audio_cpp_catalog import audio_catalog_payload

    try:
        payload = await asyncio.to_thread(audio_catalog_payload)
        # Filter per request: the builder caches one unfiltered catalog for every account.
        rows = await asyncio.to_thread(
            account_access.filter_model_rows, [m.model_dump() for m in payload.models]
        )
    except Exception:  # noqa: BLE001 - no exception text reaches the client
        _inf.logger.debug("audio.cpp catalog failed", exc_info = True)
        raise HTTPException(
            status_code = 503,
            detail = "Unsloth Studio could not list audio models right now.",
        ) from None

    def _estimate_rows() -> None:
        from core.inference.audio_cpp_failures import gpu_estimate_applies
        from core.inference.audio_cpp_models import audio_type_for_task

        # Off the event loop: YuE2's estimate reads the cards through nvidia-smi.
        applies = {
            task: gpu_estimate_applies(audio_type_for_task(task))
            for task in {row.get("task") for row in rows}
        }
        for row in rows:
            if not applies[row.get("task")]:
                continue
            for size_key, estimate_key in (
                ("size_bytes", "estimated_resident_gb"),
                ("smallest_size_bytes", "smallest_estimated_resident_gb"),
            ):
                if row.get(size_key):
                    row[estimate_key] = audio_cpp_resident_gb(row[size_key], row.get("family"))

    await asyncio.to_thread(_estimate_rows)
    return payload.model_copy(update = {"models": [AudioCatalogModel(**r) for r in rows]})


@studio_router.get("/media/catalog")
async def media_catalog(current_subject: str = Depends(_inf.get_current_subject)):
    """The image and video models Unsloth Studio can offer, filtered to what this account may see."""
    from core.inference.diffusion_device import resolve_diffusion_device_target
    from core.inference.media_catalog import MediaCatalogResponse, media_catalog_payload

    def device() -> Optional[str]:
        # The Video page hides families the device can't run (Apple Silicon); so does the catalog.
        try:
            return resolve_diffusion_device_target().device
        except Exception:  # noqa: BLE001 - no device read: list every family
            return None

    try:
        payload = await asyncio.to_thread(lambda: media_catalog_payload(device()))
        rows = await asyncio.to_thread(
            account_access.filter_model_rows, [m.model_dump() for m in payload.models]
        )
    except Exception:  # noqa: BLE001 - no exception text reaches the client
        _inf.logger.debug("media catalog failed", exc_info = True)
        raise HTTPException(
            status_code = 503,
            detail = "Unsloth Studio could not list image and video models right now.",
        ) from None
    return MediaCatalogResponse(models = rows)


@router.get("/audio/voices", response_model = AudioVoiceListResponse)
async def list_audio_voices(
    request: Request, current_subject: str = Depends(_inf.get_current_subject)
):
    from core.inference import audio_voices
    voices = await asyncio.to_thread(audio_voices.list_voices)
    return AudioVoiceListResponse(
        voices = [{**voice, "url": _v1_url(request, voice["url"])} for voice in voices]
    )


@router.post("/audio/voices", status_code = 201, response_model = AudioVoice)
async def create_audio_voice(
    body: AudioVoiceCreate,
    request: Request,
    current_subject: str = Depends(_inf.get_current_subject),
):
    from core.inference import audio_inputs, audio_voices

    def _create() -> dict:
        source = audio_inputs.resolve_source(body.source.model_dump(exclude_none = True))
        return audio_voices.create(
            source.path,
            {"name": body.name, "transcript": body.transcript, "language": body.language},
        )

    try:
        record = await asyncio.to_thread(_create)
    except audio_inputs.AudioInputError as exc:
        raise _audio_source_error(exc) from None
    return AudioVoice(**{**record, "url": _v1_url(request, record["url"])})


@router.patch("/audio/voices/{voice_id}", response_model = AudioVoice)
async def update_audio_voice(
    voice_id: str,
    body: AudioVoicePatch,
    request: Request,
    current_subject: str = Depends(_inf.get_current_subject),
):
    from core.inference import audio_inputs, audio_voices

    try:
        record = await asyncio.to_thread(
            audio_voices.update, voice_id, body.model_dump(exclude_unset = True)
        )
    except audio_inputs.AudioInputError as exc:
        raise _audio_source_error(exc) from None
    if record is None:
        raise HTTPException(status_code = 404, detail = "Voice not found.")
    return AudioVoice(**{**record, "url": _v1_url(request, record["url"])})


@router.delete("/audio/voices/{voice_id}")
async def delete_audio_voice(
    voice_id: str, current_subject: str = Depends(_inf.get_current_subject)
):
    from core.inference import audio_voices
    if not await asyncio.to_thread(audio_voices.delete, voice_id):
        raise HTTPException(status_code = 404, detail = "Voice not found.")
    return {"removed": True}


@router.get("/audio/voices/{voice_id}/file")
async def get_audio_voice_file(
    voice_id: str, current_subject: str = Depends(_inf.get_current_subject)
):
    from core.inference import audio_voices
    from fastapi.responses import FileResponse

    path = await asyncio.to_thread(audio_voices.voice_path, voice_id)
    if path is None:
        raise HTTPException(status_code = 404, detail = "Voice not found.")
    return FileResponse(
        path, media_type = "audio/wav", headers = {"Cache-Control": "private, max-age=3600"}
    )


@studio_router.get("/audio/transcripts")
async def list_gallery_transcripts(
    limit: int = Query(50, ge = 1, le = 200),
    before: Optional[str] = Query(None, max_length = 100),
    archived: bool = False,
    current_subject: str = Depends(_inf.get_current_subject),
):
    from core.inference import transcript_gallery
    return await asyncio.to_thread(transcript_gallery.list_transcripts, limit, before, archived)


@studio_router.get("/audio/transcripts/{transcript_id}")
async def get_gallery_transcript(
    transcript_id: str, current_subject: str = Depends(_inf.get_current_subject)
):
    """One transcript in full: its segments, words and speakers included."""
    from core.inference import transcript_gallery

    record = await asyncio.to_thread(transcript_gallery.get, transcript_id)
    if record is None:
        raise HTTPException(status_code = 404, detail = "Transcript not found.")
    return record


@studio_router.patch("/audio/transcripts/{transcript_id}")
async def archive_gallery_transcript(
    transcript_id: str,
    patch: TranscriptPatch,
    current_subject: str = Depends(_inf.get_current_subject),
):
    """Archive or restore a transcript, and name its speakers; returns its list row."""
    from core.inference import transcript_gallery

    if patch.archived is None and patch.speaker_names is None:
        raise HTTPException(status_code = 422, detail = "Specify whether to archive this transcript.")
    record = None
    if patch.speaker_names is not None:
        try:
            record = await asyncio.to_thread(
                transcript_gallery.set_speaker_names, transcript_id, patch.speaker_names
            )
        except transcript_gallery.TranscriptPatchError as exc:
            raise HTTPException(status_code = 422, detail = str(exc)) from None
        if record is None:
            raise HTTPException(status_code = 404, detail = "Transcript not found.")
    if patch.archived is not None:
        archived = await asyncio.to_thread(
            transcript_gallery.set_archived, transcript_id, patch.archived
        )
        if archived is None:
            raise HTTPException(status_code = 404, detail = "Transcript not found.")
        record = archived
    return transcript_gallery.summary(record)


@studio_router.delete("/audio/transcripts/{transcript_id}")
async def delete_gallery_transcript(
    transcript_id: str, current_subject: str = Depends(_inf.get_current_subject)
):
    from core.inference import transcript_gallery
    if not await asyncio.to_thread(transcript_gallery.delete, transcript_id):
        raise HTTPException(status_code = 404, detail = "Transcript not found.")
    return {"deleted": True}


@studio_router.delete("/audio/transcripts")
async def clear_gallery_transcripts(current_subject: str = Depends(_inf.get_current_subject)):
    from core.inference import transcript_gallery
    from core.inference.gallery_flags import FlagsUnavailable

    try:
        removed = await asyncio.to_thread(transcript_gallery.clear)
    except FlagsUnavailable as exc:
        _inf.logger.warning("transcript_gallery.clear_blocked: %s", exc)
        raise HTTPException(
            status_code = 503,
            detail = "Could not read the transcript archive data, so clearing was stopped "
            "to avoid deleting archived transcripts.",
        )
    return {"removed": removed}


@studio_router.post("/images/unload", response_model = DiffusionUnloadResponse)
@account_access.gpu_busy_route
async def unload_diffusion_model(
    request: Optional[MediaUnloadRequest] = None,
    current_subject: str = Depends(_inf.get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    expected_load_id = request.expected_load_id if request is not None else None
    if not expected_load_id:
        account_access.require_resident_control("diffusion")
    from core.inference.diffusion_engine_router import annotate_status, get_active_diffusion_engine
    from core.inference.gpu_arbiter import DIFFUSION, release_if

    if not expected_load_id and account_access.managed_account():
        account_access.require_resident_control(
            "diffusion", get_active_diffusion_engine().status().get("repo_id")
        )
    if not expected_load_id:
        # Load POSTs still in preflight for this account (all, when the unload is not account scoped).
        # A token unload ends only the load it names, and refuses that one if it has not started.
        from core.inference.chat_swap_kv import cancel_preparing_loads
        await asyncio.to_thread(
            cancel_preparing_loads,
            "image",
            _inf.current_account_id(),
            any_account = account_access.account_scope() is None,
        )
    else:
        from core.inference.chat_swap_kv import cancel_preparing_loads

        # The POST carrying this token, if it is still in preflight: stopped, or registered (which the
        # check below then names), before any engine switch or eviction it would run. The engine is
        # resolved after that settles: a POST that finished switching registered on the new one.
        await asyncio.to_thread(
            cancel_preparing_loads,
            "image",
            _inf.current_account_id(),
            load_token = expected_load_id,
        )
    active = get_active_diffusion_engine()
    unload = active.unload
    if account_access.account_scope() is not None:
        unload = functools.partial(unload, expected_account = _inf.current_account_id())
    if expected_load_id:
        from core.inference import media_load_ids

        def guarded_unload(only_if):
            account_access.require_resident_control("diffusion")
            if account_access.managed_account():
                account_access.require_resident_control("diffusion", active.status().get("repo_id"))
            _cancel_upsampler_warm_start()
            return unload(only_if = only_if)

        # Only the load that token started, checked and unloaded under the admission lock; any other
        # load (a newer one, the UI's, another account's) is left alone and not described.
        outcome, status_dict = await asyncio.to_thread(
            media_load_ids.unload_if_current, "diffusion", active, expected_load_id, guarded_unload
        )
        if outcome != "unloaded":
            return MediaUnloadOutcome(unloaded = False, outcome = outcome)
    else:
        # Before the teardown waits on the generation slot a launching warm start holds.
        _cancel_upsampler_warm_start()
        status_dict = await asyncio.to_thread(unload)
    # The FLUX.3 prompt upsampler serves the image model: it leaves with it instead of holding VRAM to its keep-alive.
    from core.inference import flux3_prompt_upsampler as pup

    # Blocking: DIFFUSION ownership is dropped below, so a sidecar still starting or answering would sit beside the
    # next owner without an eviction to stop it.
    await asyncio.to_thread(pup.stop_for_handover)
    # Drop DIFFUSION ownership only if nothing is resident AND no load is in flight, or a later chat load skips eviction and
    # OOMs the new pipeline. An in-flight load reads is_loaded False, so gate on loading_repo_ids() and use release_if.
    engine = get_active_diffusion_engine()
    await asyncio.to_thread(
        release_if,
        DIFFUSION,
        lambda: not engine.loading_repo_ids() and not engine.is_loaded,
    )
    # An unload answers with the state it left behind, which still names the model it dropped.
    from hub.utils.host_paths import redact_host_paths, restore_inventory_handles

    answer = redact_host_paths(
        restore_inventory_handles(
            DiffusionStatusResponse(**(await asyncio.to_thread(annotate_status, status_dict)))
        ),
        via_api_key = via_api_key,
    )
    if expected_load_id:
        return DiffusionLoadUnloadedResponse(
            **jsonable_encoder(answer), unloaded = True, outcome = "unloaded"
        )
    return answer


@studio_router.get("/images/status", response_model = DiffusionStatusResponse)
async def diffusion_status(
    current_subject: str = Depends(_inf.get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    if account_access.resident_hidden("diffusion"):
        return account_access.hidden_resident_response()
    from core.inference import media_load_ids
    from core.inference.diffusion_engine_router import annotate_status, get_active_diffusion_engine
    from hub.utils.host_paths import redact_host_paths

    engine = get_active_diffusion_engine()
    # What active_status() answers, with the load id of the same state, so an unload can name
    # exactly what this answer shows.
    raw_status, load_id, resident_load_id = await asyncio.to_thread(
        media_load_ids.snapshot_ids, "diffusion", engine, engine.status
    )
    status_dict = await asyncio.to_thread(annotate_status, raw_status)
    if account_access.resident_hidden("diffusion", status_dict.get("repo_id")):
        return account_access.hidden_resident_response()
    # Step-skip counters show only to the generating account, from one owner-then-stats read
    if (
        status_dict.get("transformer_cache_stats") is not None
        and account_access.account_scope() is not None
    ):
        from core.inference.diffusion_engine_router import get_active_diffusion_engine

        view = getattr(get_active_diffusion_engine(), "static_skip_view", None)
        owner, stats = view() if callable(view) else (None, status_dict["transformer_cache_stats"])
        visible = owner is None or owner == _inf.current_account_id()
        status_dict = {**status_dict, "transformer_cache_stats": stats if visible else None}
    if status_dict.get("loaded") and status_dict.get("resident_mib") is None:
        from core.inference.gpu_residency import media_owner_held_mib
        status_dict = {**status_dict, "resident_mib": media_owner_held_mib("diffusion")}
    status_dict = {**status_dict, "load_id": load_id, "resident_load_id": resident_load_id}
    # Answered long after the resolving request ended, so no handle is in context.
    return redact_host_paths(DiffusionStatusResponse(**status_dict), via_api_key = via_api_key)


@studio_router.get("/images/info", response_model = DiffusionInferenceInfoResponse)
async def diffusion_inference_info(current_subject: str = Depends(_inf.get_current_subject)):
    """Static per-family footprint summary for the Advanced Dtype tradeoff.

    Hardware-independent (served from the pure auto-policy tables, no GPU probing), so it
    is cheap and safe to fetch before anything is loaded."""
    from core.inference.diffusion_inference_info import family_inference_infos
    return DiffusionInferenceInfoResponse(families = family_inference_infos())


IMAGE_LOAD_IN_FLIGHT_MSG = "An image model is loading. Generate again once the load finishes."


def _image_load_in_flight() -> bool:
    """Image load in flight: POST preflight, chat-context save, or engine downloading / building."""
    from core.inference.chat_swap_kv import load_preparing, saving_progress
    from core.inference.diffusion_engine_router import get_active_diffusion_engine

    try:
        if load_preparing("image") or saving_progress("image") is not None:
            return True
        return get_active_diffusion_engine().load_progress().get("phase") in (
            "downloading",
            "finalizing",
        )
    except Exception:  # noqa: BLE001 -- no readable load state: the engine's own guards decide
        return False


# Cap on the wait for a published load's tail; the encoder pins it waits for take seconds, not minutes.
IMAGE_LOAD_TAIL_WAIT_S = 300.0
_IMAGE_LOAD_TAIL_POLL_S = 0.1


def _image_load_tail_only() -> bool:
    """The image load in flight already published its pipeline (status reads loaded) and only finishes its tail."""
    from core.inference.diffusion_engine_router import get_active_diffusion_engine
    try:
        tail = getattr(get_active_diffusion_engine(), "load_tail_pending", None)
        return bool(tail()) if callable(tail) else False
    except Exception:  # noqa: BLE001 -- unreadable: refuse as before
        return False


async def _wait_image_load_tail(stopped = None) -> Optional[bool]:
    """True once the in-flight image load is over, when all that was left was its tail. False (refuse with 409, as
    before) for a load or switch that has not published its pipeline yet, or a tail that outlasts the cap. None when
    ``stopped()`` turns true (a Stop) during the wait."""
    deadline = _inf.time.monotonic() + _inf.IMAGE_LOAD_TAIL_WAIT_S
    while await asyncio.to_thread(_image_load_in_flight):
        if stopped is not None and stopped():
            return None
        if _inf.time.monotonic() >= deadline or not await asyncio.to_thread(
            _inf._image_load_tail_only
        ):
            return False
        await asyncio.sleep(_inf._IMAGE_LOAD_TAIL_POLL_S)
    if stopped is not None and stopped():
        return None
    return True


def _image_load_preparing_progress() -> Optional[DiffusionLoadProgressResponse]:
    """A load POST of the caller's still in preflight reads as starting: the engine's "ready",
    "error" or null then describes the previous load. Once the engine runs this one, its phase wins."""
    from core.inference.chat_swap_kv import load_preparing

    if not load_preparing("image"):
        return None
    from core.inference.diffusion_engine_router import get_active_diffusion_engine

    if get_active_diffusion_engine().load_progress().get("phase") in ("downloading", "finalizing"):
        return None
    return DiffusionLoadProgressResponse(phase = "downloading")


@studio_router.get("/images/load-progress", response_model = DiffusionLoadProgressResponse)
async def diffusion_load_progress(
    current_subject: str = Depends(_inf.get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    from core.inference.chat_swap_kv import saving_progress

    saving = saving_progress("image")
    if saving is not None:
        return DiffusionLoadProgressResponse(**saving)
    preparing = _image_load_preparing_progress()
    if preparing is not None:
        return preparing
    if account_access.resident_hidden("diffusion"):
        return account_access.hidden_resident_response()
    from core.inference.diffusion_engine_router import get_active_diffusion_engine

    if account_access.managed_account() and account_access.resident_hidden(
        "diffusion", get_active_diffusion_engine().status().get("repo_id")
    ):
        return account_access.hidden_resident_response()
    progress = get_active_diffusion_engine().load_progress()
    _inf.log_media_load_progress("image", progress.get("phase"), progress.get("fraction"))
    from hub.utils.host_paths import redact_load_progress

    return DiffusionLoadProgressResponse(**redact_load_progress(progress, via_api_key = via_api_key))


@studio_router.get("/images/generate-progress", response_model = DiffusionGenerateProgressResponse)
async def diffusion_generate_progress(current_subject: str = Depends(_inf.get_current_subject)):
    external = _external_image_run_active()

    def _hidden():
        if external:
            return DiffusionGenerateProgressResponse(active = True, target = "connection")
        return account_access.hidden_generate_progress_response(DiffusionGenerateProgressResponse)

    if account_access.managed_account() and account_access.generation_is_foreign("diffusion"):
        return _hidden()
    mine = account_access.generation_is_mine("diffusion")
    if not mine and account_access.resident_hidden("diffusion"):
        return _hidden()
    from core.inference.diffusion_engine_router import get_active_diffusion_engine

    if (
        not mine
        and account_access.managed_account()
        and account_access.resident_hidden(
            "diffusion", get_active_diffusion_engine().status().get("repo_id")
        )
    ):
        return _hidden()

    progress = get_active_diffusion_engine().generate_progress()
    _inf.log_media_generation_progress("image", progress)
    if not progress["active"]:
        from core.inference.flux3_prompt_upsampler import progress as upsampler_progress
        enhancing = upsampler_progress()
        if enhancing is not None:
            progress = {
                **progress,
                "active": True,
                "phase": "enhance",
                "message": enhancing.get("message"),
            }
    if external and not progress["active"]:
        progress = {**progress, "active": True, "target": "connection"}
    # A finished generation still persisting its gallery record counts as active, so a reload probe keeps polling.
    if _inf._diffusion_persist_active > 0 and not progress["active"]:
        progress = {**progress, "active": True}
    return DiffusionGenerateProgressResponse(**progress)


@studio_router.post("/images/generate/cancel")
async def cancel_diffusion_generation(
    target: Optional[str] = None, current_subject: str = Depends(_inf.get_current_subject)
):
    """Stop the in-flight image generation, mirroring POST /video/generate/cancel.

    Resolved through the engine router, so it stops a diffusers denoise (at its next step
    boundary) and a native sd.cpp run (which kills the sd-cli process tree) alike. The
    generation's OWN request is what reports the outcome: it unwinds with the cancelled
    sentinel, which this module already maps to a 409. ``cancelled`` is False when nothing was
    running, so the page can settle its button back to Generate rather than wait for a
    generation that already finished. ``target=connection`` stops this account's runs on a
    saved image connection instead."""
    if target == "connection":
        return {"cancelled": _stop_external_image_runs()}
    grids = _stop_xy_grids()
    if account_access.generation_is_foreign("diffusion"):
        return {"cancelled": grids}
    mine = account_access.generation_is_mine("diffusion")
    if not mine and (
        account_access.foreign_work_active() or account_access.resident_hidden("diffusion")
    ):
        return {"cancelled": grids}
    from core.inference.diffusion_engine_router import get_active_diffusion_engine

    if (
        not mine
        and account_access.managed_account()
        and account_access.resident_hidden(
            "diffusion", get_active_diffusion_engine().status().get("repo_id")
        )
    ):
        return {"cancelled": grids}

    # Past the account checks: a refused Stop must not end someone else's multi-run sequence.
    _inf._direct_sequences.clear()
    _inf._direct_stops += 1

    # A run still upsampling its prompt has not reached the engine yet.
    from core.inference.flux3_prompt_upsampler import cancel_active as cancel_upsampling

    # Both: another tab's request may be enhancing while this one denoises.
    upsampling = cancel_upsampling()
    # A Detailer pass between two inpaints has no denoise for the engine to stop.
    detailer = _inf.sys.modules.get("core.inference.diffusion_detailer")
    # The slot can change hands before the executor callback, so the engine rechecks under the lock.
    expected = account_access.tracked_generation_account()
    detailing = bool(detailer is not None and detailer.cancel_active(expected))
    cancel = get_active_diffusion_engine().cancel_generate
    if expected is not None:
        cancel = functools.partial(cancel, expected_account = expected)
    cancelled = await asyncio.get_running_loop().run_in_executor(_CANCEL_EXECUTOR, cancel)
    return {"cancelled": bool(cancelled or upsampling or detailing or grids)}


# Direct /images/generate runs in flight: the queue waits them out, so a job queued behind one starts after it.
_direct_image_runs = 0
_direct_image_last_end = 0.0
# The page sends a multi-run Generate one request at a time: a queued job must not slip into the gap between two.
# A request marked X-Unsloth-More-Runs holds the queue until the next run of its X-Unsloth-Run-Sequence arrives (or
# Stop, or the hold lapses); holds are per sequence, so another client's run never releases one.
_DIRECT_RUN_SETTLE_S = 1.5
_DIRECT_SEQUENCE_HOLD_S = 60.0
_direct_sequences: dict[str, float] = {}
# Bumped by Stop: a run that still returns (a Detailer keeps its render) must not re-arm the hold.
_direct_stops = 0
_image_queue = None
_QUEUE_MODEL_CHANGED_MSG = (
    "The image model changed since this job was queued. Queue it again on the loaded model."
)


def _resident_load(status: dict):
    """(load identity, checkpoint file): a GGUF swapped for another quant of the same repo is a different model."""
    from core.inference.diffusion_families import load_identity

    if not status.get("loaded"):
        return None
    return (
        load_identity(status.get("repo_id"), status.get("base_repo"), status.get("family")),
        status.get("gguf_filename"),
    )


def _engine_rendering() -> bool:
    """Any render on the engine, a chat image included, so a job only reports running once it can render."""
    from core.inference.gpu_arbiter import DIFFUSION
    from core.inference.media_keepwarm import engine_if_imported

    progress = getattr(engine_if_imported(DIFFUSION), "generate_progress", None)
    try:
        return bool(progress is not None and progress().get("active"))
    except Exception:  # noqa: BLE001 -- no progress reading: do not hold the queue on it
        return False


def _sequence_held() -> bool:
    now = _inf.time.monotonic()
    for sequence, until in list(_inf._direct_sequences.items()):
        if until <= now:
            _inf._direct_sequences.pop(sequence, None)
    return bool(_inf._direct_sequences)


async def _wait_for_direct_image_runs() -> None:
    while (
        _inf._direct_image_runs > 0
        or _inf._diffusion_persist_active > 0
        or _inf.time.monotonic() - _inf._direct_image_last_end < _inf._DIRECT_RUN_SETTLE_S
        or _sequence_held()
        or _inf._engine_rendering()
    ):
        await asyncio.sleep(0.25)


async def _run_queued_image_job(job) -> list[str]:
    from core.inference import media_keepwarm
    from core.inference.diffusion_engine_router import get_active_diffusion_engine
    from core.inference.diffusion_families import (
        DIFFUSION_CANCELLED_MSG,
        DiffusionModelReplacedError,
        pin_checkpoint,
    )
    from core.inference.generation_ticket import generation_ticket
    from core.inference.gpu_arbiter import DIFFUSION
    from core.inference.image_queue import JobCancelled
    from core.inference.llama_keepwarm import InferenceActivityReservation

    async def _run() -> list[str]:
        # v1 never reloads: a job runs only on the model that was resident when it was queued.
        status = await asyncio.to_thread(get_active_diffusion_engine().status)
        if _resident_load(status) != job.load:
            raise RuntimeError(_QUEUE_MODEL_CHANGED_MSG)
        if job.ticket.cancelled():
            raise JobCancelled()
        # No HTTP request carries a queued job: keep-warm, training guards and account checks need it (as video's queue).
        activity = InferenceActivityReservation()
        activity.reserve()
        try:
            await activity.start()
            await media_keepwarm.begin_request(DIFFUSION)
        except BaseException:
            activity.finish()
            raise
        try:
            account_access.require_live_account()
            with generation_ticket(job.ticket), pin_checkpoint(job.load[1]):
                response = await _inf._generate_diffusion_image_core(job.request, job.load[0])
        except HTTPException as exc:
            if exc.status_code == 409 and exc.detail == DIFFUSION_CANCELLED_MSG:
                raise JobCancelled() from exc
            if exc.status_code == 409 and isinstance(exc.__cause__, DiffusionModelReplacedError):
                raise RuntimeError(_QUEUE_MODEL_CHANGED_MSG) from exc
            detail = exc.detail
            if isinstance(detail, dict):
                detail = detail.get("message") or detail.get("detail") or json.dumps(detail)
            raise RuntimeError(str(detail)) from exc
        finally:
            media_keepwarm.end_request(DIFFUSION)
            activity.finish()
        job.seed_used = next(
            (
                image.batch_seed if image.batch_seed is not None else image.seed
                for image in response.images
            ),
            None,
        )
        return [image.id for image in response.images]

    return await _inf.arun_as(job.account, _run())


def retire_account_image_jobs(account_id: str) -> None:
    """Called from a worker thread by account disable / delete; the queue lives on the event loop."""
    queue = _inf._image_queue
    if queue is not None and queue.loop is not None and not queue.loop.is_closed():
        queue.loop.call_soon_threadsafe(queue.retire, account_id)


def _get_image_queue():
    if _inf._image_queue is None:
        from core.inference.image_queue import ImageGenerationQueue
        _inf._image_queue = ImageGenerationQueue(_run_queued_image_job, _wait_for_direct_image_runs)
    return _inf._image_queue


def _image_queue_job(queue, job) -> ImageQueueJob:
    request = job.request
    return ImageQueueJob(
        id = job.id,
        status = job.status,
        position = queue.position(job),
        prompt = request.prompt,
        width = request.width,
        height = request.height,
        steps = request.steps if "steps" in request.model_fields_set else None,
        seed = request.seed,
        batch_size = request.batch_size,
        workflow = request.workflow,
        loras = [f"{l.id}:{l.weight:g}" for l in request.loras or []],
        created_at = job.created_at,
        started_at = job.started_at,
        finished_at = job.finished_at,
        error = job.error,
        image_ids = job.image_ids,
        seed_used = job.seed_used,
    )


def _image_queue_response(queue) -> ImageQueueResponse:
    from core.inference.image_queue import FINISHED, QUEUED, RUNNING

    jobs = queue.jobs(_inf.current_account_id())
    ordered = (
        [job for job in jobs if job.status == RUNNING]
        + [job for job in jobs if job.status == QUEUED]
        + [job for job in reversed(jobs) if job.status in FINISHED]
    )
    return ImageQueueResponse(jobs = [_image_queue_job(queue, job) for job in ordered])


def _queued_job_or_404(queue, job_id: str):
    job = queue.get(_inf.current_account_id(), job_id)
    if job is None:
        raise HTTPException(status_code = 404, detail = "Queued image job not found.")
    return job


@studio_router.post("/images/queue", response_model = ImageQueueJob)
async def enqueue_diffusion_image(
    request: DiffusionGenerateRequest, current_subject: str = Depends(_inf.get_current_subject)
):
    """Add a generate request to the queue. Jobs run one at a time, in queue order, through the same path as
    POST /images/generate, and their images land in the gallery. A job runs only on the model loaded when it was
    queued: nothing loaded is a 409 here, and a model swapped in meanwhile fails the job instead of reloading."""
    from core.inference.diffusion_engine_router import get_active_diffusion_engine
    from core.inference.diffusion_families import DIFFUSION_NOT_LOADED_MSG
    from core.inference.image_queue import QueueFull

    if request.provider_id:
        raise HTTPException(
            status_code = 400,
            detail = "The queue runs on the loaded image model; a saved connection generates directly.",
        )
    if request.xy is not None:
        raise HTTPException(
            status_code = 400, detail = "An XY grid generates directly; it cannot be queued."
        )
    status = await asyncio.to_thread(get_active_diffusion_engine().status)
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_media_generation_access, status, "diffusion")
        await asyncio.to_thread(account_access.require_media_adapters, request)
    load = _resident_load(status)
    if load is None:
        raise HTTPException(status_code = 409, detail = DIFFUSION_NOT_LOADED_MSG)
    queue = _get_image_queue()
    try:
        job = queue.enqueue(_inf.current_account(), request, load)
    except QueueFull as exc:
        raise HTTPException(status_code = 409, detail = str(exc))
    return _image_queue_job(queue, job)


@studio_router.get("/images/queue", response_model = ImageQueueResponse)
async def list_diffusion_queue(current_subject: str = Depends(_inf.get_current_subject)):
    return _image_queue_response(_get_image_queue())


@studio_router.post("/images/queue/{job_id}/cancel", response_model = ImageQueueJob)
async def cancel_diffusion_queue_job(
    job_id: str, current_subject: str = Depends(_inf.get_current_subject)
):
    """Cancel one job. A queued job never runs; the running one stops its own render, and the queue moves on."""
    queue = _get_image_queue()
    job = _queued_job_or_404(queue, job_id)
    queue.cancel(job.account_id, job.id)
    return _image_queue_job(queue, job)


@studio_router.post("/images/queue/{job_id}/move", response_model = ImageQueueResponse)
async def move_diffusion_queue_job(
    job_id: str,
    payload: ImageQueueMoveRequest,
    current_subject: str = Depends(_inf.get_current_subject),
):
    queue = _get_image_queue()
    job = _queued_job_or_404(queue, job_id)
    if queue.move(job.account_id, job.id, payload.index) is None:
        raise HTTPException(status_code = 409, detail = "Only a queued job can be moved.")
    return _image_queue_response(queue)


@studio_router.delete("/images/queue", response_model = ImageQueueResponse)
async def clear_diffusion_queue(current_subject: str = Depends(_inf.get_current_subject)):
    """Drop your queued and finished jobs. A running job finishes; Stop it to end it early."""
    queue = _get_image_queue()
    queue.clear(_inf.current_account_id())
    return _image_queue_response(queue)


# ── FLUX.3 prompt upsampler (llama.cpp sidecar) ──────────────────────────────────────────────────────────


async def _upsampler_for(family: Optional[str]) -> Any:
    """The enhancer module serving ``family`` (the loaded family when None): MiniMax-H3-Image's own, else the FLUX.3
    upsampler."""
    from core.inference import flux3_prompt_upsampler as pup

    if family is None:
        try:
            from core.inference.diffusion_engine_router import get_active_diffusion_engine
            status = await asyncio.to_thread(get_active_diffusion_engine().status)
            family = status.get("family") if status.get("loaded") else None
        except Exception:  # noqa: BLE001 -- nothing loaded reads as FLUX.3
            family = None
    if pup.uses_h3_image_enhancer(family):
        from core.inference import h3_image_prompt_enhancer
        return h3_image_prompt_enhancer
    return pup


@studio_router.get("/images/prompt-upsampler/status")
async def prompt_upsampler_status(
    family: Optional[str] = Query(None, max_length = 64),
    current_subject: str = Depends(_inf.get_current_subject),
):
    """Whether the prompt upsampler of ``family`` (the loaded family's; FLUX.3's by default) can run (llama-server
    present), is downloaded, is loaded, and the download progress (the dictation download's shape)."""
    module = await _upsampler_for(family)
    return JSONResponse(content = await asyncio.to_thread(module.status))


@studio_router.post("/images/prompt-upsampler/download")
async def prompt_upsampler_download(
    payload: Optional[PromptUpsamplerDownloadRequest] = None,
    family: Optional[str] = Query(None, max_length = 64),
    current_subject: str = Depends(_inf.get_current_subject),
    hf_token: HfTokenArg = Depends(get_request_hf_token),
):
    """Start the background download of the upsampler GGUF and its vision projector; progress on /status."""
    from core.inference import flux3_prompt_upsampler as pup
    from core.inference.stt_sidecar import SttDownloadCacheError, SttModelIdError

    account_access.require_installation_owner()
    upsampler = await _upsampler_for(family)
    if upsampler is not pup:
        if upsampler.overridden():
            raise HTTPException(
                status_code = 409,
                detail = "The prompt enhancer files come from UNSLOTH_H3_IMAGE_ENHANCER_GGUF / _MMPROJ; set both instead.",
            )
    elif upsampler._overridden():
        raise HTTPException(
            status_code = 409,
            detail = "The prompt upsampler files come from UNSLOTH_FLUX3_UPSAMPLER_GGUF / _MMPROJ; set both instead.",
        )
    token = account_access.account_hf_token(
        (payload.hf_token if payload is not None and payload.hf_token else None) or hf_token
    )
    try:
        download_id = await asyncio.to_thread(upsampler.start_download, token)
    except (SttModelIdError, SttDownloadCacheError) as exc:
        raise HTTPException(status_code = 409, detail = str(exc))
    return JSONResponse(content = {**upsampler.download_status(), "download_id": download_id})


@studio_router.post("/images/prompt-upsampler/cancel")
async def prompt_upsampler_cancel(
    family: Optional[str] = Query(None, max_length = 64),
    current_subject: str = Depends(_inf.get_current_subject),
):
    """Stop the upsampler download; partial files stay cached, so the next download resumes."""
    account_access.require_installation_owner()
    upsampler = await _upsampler_for(family)
    cancelled = await asyncio.to_thread(upsampler.cancel_download)
    return JSONResponse(content = {**upsampler.download_status(), "cancelled": cancelled})


def _cancel_upsampler_warm_start() -> None:
    """Cancel a FLUX.3 upsampler warm start before a teardown or an unenhanced run waits on the generation slot it
    holds. Only if Images ever started the sidecar; never blocks."""
    module = _inf.sys.modules.get("core.inference.flux3_prompt_upsampler")
    if module is not None:
        try:
            module.cancel_warm_start()
        except Exception as exc:  # noqa: BLE001 -- the start times out on its own
            _inf.logger.warning("flux3.prompt_upsampler: could not cancel a warm start: %s", exc)


def _detailer_settings(backend: Any, spec: Any) -> Any:
    from core.inference import diffusion_detailer
    try:
        settings = diffusion_detailer.DetailerSettings.from_request(spec)
        diffusion_detailer.check_available(backend.status())
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))
    return settings


def _run_detailer(
    backend: Any, request: Any, result: dict, enhancement: Any, settings: Any
) -> None:
    """Detailer pass on the same load, LoRAs and sampler; no live preview (it would show a crop)."""
    from types import SimpleNamespace

    from core.inference import diffusion_detailer
    from core.inference.diffusion_families import load_identity

    status = backend.status()
    if result.get("repo_id") != (status.get("display_repo_id") or status.get("repo_id")):
        result["detailer"] = [
            {**diffusion_detailer.settings_record(settings), "error": "the model changed"}
            for _ in result.get("images") or []
        ]
        return

    def _prompt_for(index: int) -> str:
        typed = (
            request.prompts[index]
            if request.prompts and index < len(request.prompts)
            else request.prompt
        )
        return enhancement.encoded(typed)

    sd_controls = SimpleNamespace(
        prompt_weighting = getattr(request, "prompt_weighting", None),
        clip_skip = getattr(request, "clip_skip", None),
        cfg_rescale = getattr(request, "cfg_rescale", None),
    )
    diffusion_detailer.detail_result(
        backend.generate,
        result,
        settings,
        prompt_for = _prompt_for,
        # The submitted one: the render's is None when the base CFG left it off, but the Detailer's CFG may use it.
        negative_prompt = request.negative_prompt,
        account = account_access.tracked_generation_account(),
        steps = request.steps,
        guidance = request.guidance,
        generate_kwargs = {
            "expected_load": load_identity(
                status.get("repo_id"), status.get("base_repo"), status.get("family")
            ),
            "allow_oversized": request.allow_oversized and not account_access.managed_account(),
            "loras": [(l.id, l.weight) for l in request.loras] if request.loras else None,
            **_live_preview_kwarg(backend.generate, False),
            **_sampler_kwargs(backend.generate, request.sampler, request.schedule_type),
            **_sd_controls_kwargs(backend.generate, sd_controls),
            **_shift_kwargs(backend.generate, request),
        },
    )


def _release_mask_segmenter_for_render() -> None:
    """Drop the text-to-mask segmenter's weights before a render: a resident image model renders without an arbiter
    acquire, so no handover would unload it. Only if Images ever loaded it; a Find in flight finishes first."""
    module = _inf.sys.modules.get("core.inference.diffusion_segment")
    if module is not None:
        try:
            # Park, not drop: unparking takes well under a second.
            module.release_segmenter("image generation", wait = True, park = True)
        except Exception as exc:  # noqa: BLE001 -- never fail a render on this
            _inf.logger.warning("images.segment: could not release before a render: %s", exc)


@studio_router.post("/images/prompt-upsampler/release")
async def prompt_upsampler_release(current_subject: str = Depends(_inf.get_current_subject)):
    """Enhance prompt was turned off: cancel a warm start still launching and stop an idle server instead of holding it
    for the keep-alive. A request using it is left alone. Never an error."""
    from auth import policy
    from core.inference import flux3_prompt_upsampler as pup

    if policy.installation_has_managed_accounts():
        return {"released": False}
    cancelled = await asyncio.to_thread(pup.cancel_warm_start)
    await asyncio.to_thread(pup.unload_sidecar, False)
    return {"released": True, "cancelled_warm": bool(cancelled)}


@studio_router.post("/images/prompt-upsampler/warm")
async def prompt_upsampler_warm(current_subject: str = Depends(_inf.get_current_subject)):
    """Start the upsampler's llama-server in the background for the resident FLUX.3 model while Enhance prompt is on,
    so the first enhanced run does not pay the start. Best effort: ``{"warm": <outcome>}``, never an error. Single-user
    installations only (``shared`` with managed accounts)."""
    from auth import policy
    from core.inference import flux3_prompt_upsampler as pup
    from core.inference.diffusion_engine_router import get_active_diffusion_engine

    # Not with managed accounts: another account's render could begin while the server starts, and a warm start
    # holding a cross-account reservation for that long would block it instead. Their first enhanced run starts it.
    if policy.installation_has_managed_accounts():
        return {"warm": "shared"}
    # Read before the resident: a handover after this point bumps it, and the start is dropped.
    epoch = pup.get_sidecar().stop_epoch
    try:
        status = await asyncio.to_thread(get_active_diffusion_engine().status)
    except Exception:  # noqa: BLE001 -- no engine reads as nothing loaded
        status = {}
    if not status.get("loaded"):
        return {"warm": "not_loaded"}
    outcome = await asyncio.to_thread(
        functools.partial(
            pup.warm_for_family,
            status.get("family"),
            expected_epoch = epoch,
            resident = (status.get("repo_id"), status.get("family")),
        )
    )
    return {"warm": outcome}


@studio_router.post(
    "/images/prompt-upsampler/preview", response_model = PromptUpsamplerPreviewResponse
)
@account_access.gpu_busy_route
async def prompt_upsampler_preview(
    request: PromptUpsamplerPreviewRequest, current_subject: str = Depends(_inf.get_current_subject)
):
    """The caption the upsampler writes for ``prompt`` (and references), so the page can show or edit it before
    generating. 409 when not downloaded, 501 without llama-server."""
    from core.inference import flux3_prompt_upsampler as pup

    variant = request.variant
    family = request.family
    if variant is None or family is None:
        try:
            from core.inference.diffusion_engine_router import get_active_diffusion_engine
            status = await asyncio.to_thread(get_active_diffusion_engine().status)
            loaded_family = status.get("family") if status.get("loaded") else None
        except Exception:  # noqa: BLE001 -- nothing loaded reads as distilled
            loaded_family = None
        family = loaded_family if family is None else family
        if variant is None:
            variant = pup.variant_for_family(loaded_family)
    account_access.require_idle_other_accounts()
    try:
        with account_access.media_generation("diffusion"):
            if pup.uses_h3_image_enhancer(family):
                from core.inference import h3_image_prompt_enhancer
                caption = await asyncio.to_thread(
                    h3_image_prompt_enhancer.upsample,
                    request.prompt,
                    reference_images = request.reference_images or None,
                )
            else:
                caption = await asyncio.to_thread(
                    pup.upsample,
                    request.prompt,
                    variant = variant,
                    reference_images = request.reference_images or None,
                )
    except pup.UpsamplerNotDownloadedError as exc:
        raise HTTPException(status_code = 409, detail = str(exc))
    except pup.UpsamplerUnavailableError as exc:
        raise HTTPException(status_code = 501, detail = str(exc))
    except pup.UpsamplerCancelledError as exc:
        raise HTTPException(status_code = 409, detail = str(exc))
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))
    except Exception as exc:  # noqa: BLE001
        _inf.logger.error("flux3.prompt_upsampler.preview_failed: %s", exc, exc_info = True)
        raise HTTPException(status_code = 500, detail = "The prompt upsampler failed.")
    finally:
        try:
            await asyncio.to_thread(pup.get_sidecar().release_if_tight)
        except Exception:  # noqa: BLE001 -- the keep-alive reclaims it anyway
            pass
    return PromptUpsamplerPreviewResponse(enhanced_prompt = caption)


# ── Text-to-mask segmenter (SAM 3.1 / SAM 3) ─────────────────────────────────────────────────────────────────────


@studio_router.get("/images/segment/status")
async def mask_segmenter_status(current_subject: str = Depends(_inf.get_current_subject)):
    """Whether SAM 3 can run here, which variant is active (repo, size, gated or not), whether it is downloaded and
    loaded (and where), and the download progress (the dictation download's shape)."""
    from core.inference import diffusion_segment
    return JSONResponse(content = await asyncio.to_thread(diffusion_segment.status))


@studio_router.post("/images/segment/download")
async def mask_segmenter_download(
    payload: Optional[MaskSegmenterDownloadRequest] = None,
    current_subject: str = Depends(_inf.get_current_subject),
    hf_token: HfTokenArg = Depends(get_request_hf_token),
):
    """Start the background download of the active segmenter variant's transformers weights; progress on /status."""
    from core.inference import diffusion_segment
    from core.inference.stt_sidecar import SttDownloadCacheError, SttModelIdError

    account_access.require_installation_owner()
    if not diffusion_segment.transformers_supports_sam3():
        status = await asyncio.to_thread(diffusion_segment.status)
        raise HTTPException(status_code = 501, detail = status["reason"])
    variant = await asyncio.to_thread(diffusion_segment.active_variant)
    if (_inf.os.environ.get(diffusion_segment.ENV_PATH_OVERRIDE) or "").strip():
        raise HTTPException(
            status_code = 409,
            detail = (
                f"The segmenter weights come from {diffusion_segment.ENV_PATH_OVERRIDE}; "
                f"unset it to download {variant.repo}."
            ),
        )
    # An ungated variant needs no token; one the user set is still sent.
    token = account_access.account_hf_token(
        (payload.hf_token if payload is not None and payload.hf_token else None) or hf_token
    )
    try:
        download_id = await asyncio.to_thread(diffusion_segment.start_download, token, variant.id)
    except (SttModelIdError, SttDownloadCacheError) as exc:
        raise HTTPException(status_code = 409, detail = str(exc))
    plan = await asyncio.to_thread(diffusion_segment.download_plan, variant)
    return JSONResponse(
        content = {
            **diffusion_segment.download_status(),
            **diffusion_segment.variant_summary(variant),
            # The one weights file this host fetches (a pre-quantized one, or bf16) and its download size.
            "precision": plan["precision"],
            "weights_file": plan["file"],
            "size_bytes": plan["size_bytes"],
            "download_id": download_id,
        }
    )


@studio_router.post("/images/segment/cancel")
async def mask_segmenter_cancel(current_subject: str = Depends(_inf.get_current_subject)):
    """Stop the segmenter download; partial files stay cached, so the next download resumes."""
    from core.inference import diffusion_segment

    account_access.require_installation_owner()
    cancelled = await asyncio.to_thread(diffusion_segment.cancel_download)
    return JSONResponse(content = {**diffusion_segment.download_status(), "cancelled": cancelled})


@studio_router.post("/images/segment/release")
async def mask_segmenter_release(current_subject: str = Depends(_inf.get_current_subject)):
    """The mask painter closed: drop the segmenter now instead of holding it for the keep-alive. A call in flight
    unloads when it ends. Never an error."""
    from auth import policy
    from core.inference import diffusion_segment

    if policy.installation_has_managed_accounts():
        return {"released": False}
    released = await asyncio.to_thread(diffusion_segment.release_segmenter, "mask painter closed")
    return {"released": bool(released)}


@studio_router.post("/images/segment")
@account_access.gpu_busy_route
async def mask_segment(
    request: MaskSegmentRequest, current_subject: str = Depends(_inf.get_current_subject)
):
    """A white-on-black mask (PNG data URL, source size) of what ``prompt`` names in ``image``, plus each kept
    instance's box and score. 409 when not downloaded or the image model is busy, 501 without SAM 3 support."""
    from core.inference import diffusion_segment as seg

    account_access.require_idle_other_accounts()
    # Training holds the GPU: the segmenter runs on the CPU rather than beside it. On the GPU the diffusion trainer's
    # admission is held for the call, so a start cannot free the GPU under it.
    allow_gpu = not _inf._training_is_active()
    admission = _diffusion_training_admission() if allow_gpu else nullcontext()
    try:
        with account_access.media_generation("diffusion"), admission:
            body = await asyncio.to_thread(
                functools.partial(
                    seg.segment_image,
                    request.image,
                    request.prompt,
                    threshold = request.threshold,
                    allow_gpu = allow_gpu,
                )
            )
    except seg.SegmenterNotDownloadedError as exc:
        raise HTTPException(status_code = 409, detail = str(exc))
    except seg.SegmenterUnavailableError as exc:
        raise HTTPException(status_code = 501, detail = str(exc))
    except seg.SegmenterBusyError as exc:
        raise HTTPException(status_code = 409, detail = f"{exc} Try again when it finishes.")
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        if type(exc).__name__ == "TrainingActiveError":
            # A diffusion training start won the race for the admission.
            raise HTTPException(status_code = 409, detail = str(exc))
        _inf.logger.error("images.segment_failed: %s", exc, exc_info = True)
        raise HTTPException(status_code = 500, detail = "Making the mask failed.")
    return JSONResponse(content = body)


# ──────────────────────────────────────────────────────────────────────────

# OpenAI-compatible images API (POST /v1/images/generations). The inference router is mounted at both /api/inference and /v1, so this
# also answers /v1/images/generations for OpenAI clients. The Unsloth Image tab uses the richer /images/generate above; this is the spec shape.
# ──────────────────────────────────────────────────────────────────────────


# Dims must be in [256, 2048] on a multiple of 16; mirrors DiffusionGenerateRequest.
_IMAGE_SIZE_RE = _re.compile(r"^(\d{1,5})\s*x\s*(\d{1,5})$")
_IMAGE_DIM_MIN, _IMAGE_DIM_MAX = 256, 2048
# Sanitized 503 detail shared by the pre-check and the unload-race branch, so both "no image model" responses stay identical.
_NO_IMAGE_MODEL_MSG = "No image model loaded. Load an image model first."


def _parse_openai_image_size(size: str) -> tuple[int, int]:
    """OpenAI ``size`` -> (width, height). ``auto``/empty -> 1024x1024 (~1MP, what
    these models target). Raises ValueError with a client-facing message."""
    text = (size or "").strip().lower()
    if text in ("", "auto"):
        return 1024, 1024
    match = _IMAGE_SIZE_RE.match(text)
    if not match:
        raise ValueError("size must be 'auto' or '<width>x<height>', e.g. '1024x1024'.")
    width, height = int(match.group(1)), int(match.group(2))
    for label, value in (("width", width), ("height", height)):
        if not _IMAGE_DIM_MIN <= value <= _IMAGE_DIM_MAX:
            raise ValueError(f"size {label} must be between {_IMAGE_DIM_MIN} and {_IMAGE_DIM_MAX}.")
        if value % 16 != 0:
            raise ValueError(f"size {label} must be a multiple of 16.")
    return width, height


def _openai_image_dims(body: ImageGenerationRequest) -> tuple[int, int]:
    """(width, height) from ``size``, or from the width/height extension when sent. Raises
    ValueError with a client-facing message."""
    if body.width is None and body.height is None:
        return _parse_openai_image_size(body.size)
    if body.width is None or body.height is None:
        raise ValueError("Send width and height together, or size.")
    dims = _parse_openai_image_size(f"{body.width}x{body.height}")
    if (body.size or "").strip().lower() not in ("", "auto") and (
        _parse_openai_image_size(body.size) != dims
    ):
        raise ValueError("size and width/height disagree; send one of them.")
    return dims


# response_format=url links must be fetchable by whoever received them: a client downloads data[].url with a plain GET
# and no Authorization header, so mint a short-lived HMAC link (1h, like OpenAI) and leave the gallery route bearer-only.
_IMAGE_LINK_TTL = 3600
_IMAGE_LINK_SECRET = _secrets.token_bytes(32)


def _sign_image_id(image_id: str) -> str:
    exp = int(_inf.time.time()) + _inf._IMAGE_LINK_TTL
    payload = f"{media_link_target(image_id)}.{exp}"
    sig = _hmac.new(_IMAGE_LINK_SECRET, payload.encode(), _hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def _verify_image_link_token(token: str) -> Optional[str]:
    """The image id a valid, unexpired token names, else None. Gallery ids are
    ``[A-Za-z0-9_-]`` so the two dots always split id / expiry / signature."""
    try:
        image_id, exp_s, sig = token.rsplit(".", 2)
    except ValueError:
        return None
    expected = _hmac.new(
        _IMAGE_LINK_SECRET, f"{image_id}.{exp_s}".encode(), _hashlib.sha256
    ).hexdigest()
    if not _hmac.compare_digest(sig, expected):
        return None
    try:
        if int(exp_s) < int(_inf.time.time()):
            return None
    except ValueError:
        return None
    return image_id


# Audio gallery links for clients without the bearer (MCP hands them to agents): own secret, so a
# token minted for one media type never serves another. TTL is read at call time.
_AUDIO_LINK_TTL = 3600
_AUDIO_LINK_SECRET = _secrets.token_bytes(32)


def _sign_audio_id(audio_id: str) -> str:
    exp = int(_inf.time.time()) + _AUDIO_LINK_TTL
    payload = f"{media_link_target(audio_id)}.{exp}"
    sig = _hmac.new(_AUDIO_LINK_SECRET, payload.encode(), _hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def _verify_audio_link_token(token: str) -> Optional[str]:
    """The link target a valid, unexpired audio token names, else None."""
    try:
        target, exp_s, sig = token.rsplit(".", 2)
    except ValueError:
        return None
    expected = _hmac.new(
        _AUDIO_LINK_SECRET, f"{target}.{exp_s}".encode(), _hashlib.sha256
    ).hexdigest()
    # Bytes: compare_digest raises TypeError on a non-ASCII str, a 500 where a bad link owes a 401.
    if not _hmac.compare_digest(sig.encode(), expected.encode()):
        return None
    try:
        if int(exp_s) < int(_inf.time.time()):
            return None
    except ValueError:
        return None
    return target


def _absolute_image_url(request: Request, image_id: str) -> str:
    """The absolute, directly fetchable link for one gallery image, on the request's own
    scheme+host. Signed rather than bearer-gated (see above), so a standard image client can
    download it; b64_json still avoids the round trip entirely."""
    relative = (
        f"/api/inference/images/gallery/{image_id}/file-signed?token={_sign_image_id(image_id)}"
    )
    return str(request.base_url).rstrip("/") + relative


@studio_router.get("/images/gallery/{image_id}/file-signed")
async def get_gallery_image_file_signed(image_id: str, token: str = Query(...)):
    """Serve one gallery PNG gated by the HMAC token instead of the bearer, for the
    response_format=url links a plain image client downloads. Same ownership gate as the
    authenticated route, and the token names the single image it may serve."""
    from core.inference import image_gallery

    account = media_link_account(_verify_image_link_token(token), image_id)
    if account is None:
        raise HTTPException(status_code = 401, detail = "Invalid or expired image link.")
    path = await asyncio.to_thread(run_as, account, image_gallery.owned_image_path, image_id)
    if path is None:
        raise HTTPException(status_code = 404, detail = "Image not found.")
    data = await asyncio.to_thread(path.read_bytes)
    return Response(
        content = data,
        media_type = "image/png",
        headers = {"Cache-Control": "private, max-age=31536000, immutable"},
    )


@studio_router.get("/images/gallery/{image_id}/signed-url")
async def get_gallery_image_signed_url(
    image_id: str,
    request: Request,
    current_subject: str = Depends(_inf.get_current_subject),
):
    """A key-free link to one gallery PNG (bearer-gated to mint, HMAC to use), relative like the
    video one so it works behind any proxy."""
    from auth.authentication import request_admitted_without_credential

    if request_admitted_without_credential(request):
        raise HTTPException(
            status_code = 403,
            detail = "Image links can only be created from the Unsloth UI or with an API key.",
        )
    from core.inference import image_gallery

    if await asyncio.to_thread(image_gallery.owned_image_path, image_id) is None:
        raise HTTPException(status_code = 404, detail = "Image not found.")
    token = _sign_image_id(image_id)
    return {"url": f"/api/inference/images/gallery/{image_id}/file-signed?token={token}"}


@router.post(
    "/images/generations",
    response_model = ImageGenerationResponse,
    response_model_exclude_none = True,
)
@account_access.gpu_busy_route
async def openai_image_generations(
    body: ImageGenerationRequest,
    request: Request,
    current_subject: str = Depends(_inf.get_current_subject),
    hf_token: Optional[str] = Depends(_inf.get_hf_token),
):
    """OpenAI-compatible text-to-image (POST /v1/images/generations).

    Generates ``n`` images from ``prompt`` on the loaded diffusion model and
    returns them as URLs (default) or base64 PNGs per ``response_format``. Steps
    and guidance have no OpenAI knob: the x-unsloth fields set them (and width, height,
    seed, negative_prompt), else they default per loaded model.

    With media auto-switch on, ``model`` names the image model to serve on and is loaded
    when it is not the resident one; with it off ``model`` stays informational."""
    if body.stream:
        raise HTTPException(
            status_code = 400,
            detail = openai_error_body(
                "Streaming image generation is not supported.", status = 400, param = "stream"
            ),
        )
    if body.response_format != "b64_json":
        from auth.authentication import request_admitted_without_credential
        if request_admitted_without_credential(request):
            raise HTTPException(
                status_code = 403,
                detail = openai_error_body(
                    "URL image responses require an API key. Use response_format='b64_json' for keyless access.",
                    status = 403,
                    param = "response_format",
                ),
            )
    try:
        width, height = _openai_image_dims(body)
    except ValueError as exc:
        raise HTTPException(
            status_code = 400, detail = openai_error_body(str(exc), status = 400, param = "size")
        )
    # Wrap the whole handler: a failure would otherwise leave a raw (possibly path) label on the row.
    async with _inf._monitored_media_request(
        request,
        model = public_model_id(body.model) or body.model,
        prompt = body.prompt,
        subject = current_subject,
    ) as monitor_id:
        return await _generate_openai_images(
            body, request, current_subject, hf_token, monitor_id, width, height
        )


def _openai_image_loras(body: ImageGenerationRequest, status: dict) -> list[tuple[str, float]]:
    """The request's adapters; omitted = the load's baked, else requested, adapters, so a deployed LoRA is never dropped."""
    if body.loras is not None:
        return [(spec.id, float(spec.weight)) for spec in body.loras]
    return _load_lora_defaults(status)


def _load_lora_defaults(status: dict) -> list[tuple[str, float]]:
    """Adapters an omitted ``loras`` stands for: baked set, else the load's named set (none once compiled
    adapter-free). The engine reads a missing selection as "none", which on a bake zeroes the adapters."""
    pairs = []
    specs = status.get("baked_lora_specs") or (
        status.get("load_lora_specs") if status.get("supports_lora", True) else None
    )
    for spec in specs or ():
        try:
            lora_id, weight = str(spec["id"]), float(spec["weight"])
        except Exception:  # noqa: BLE001 - a malformed status row names no adapter
            continue
        if lora_id and weight:
            pairs.append((lora_id, weight))
    return pairs


def _image_generation_defaults(status: dict) -> tuple[int, float]:
    """Steps and guidance for the loaded image model: the diffusers recipe when the status reports one, else the family table (sd.cpp and MLX report none). It reads checkpoint headers, so call it off the event loop."""
    from core.inference.diffusion_content import content_variant_hint
    from core.inference.diffusion_families import default_generation_params

    defaults = status.get("generation_defaults")
    if isinstance(defaults, dict) and defaults.get("steps"):
        return int(defaults["steps"]), float(defaults["guidance"])
    # Same order as the load (FLUX.1's base is schnell).
    return default_generation_params(
        status.get("gguf_filename"),
        content_variant_hint(status.get("repo_id"), status.get("gguf_filename")),
        status.get("repo_id"),
        status.get("base_repo"),
    )


async def _batched_openai_images(
    backend: Any,
    status: dict,
    body: ImageGenerationRequest,
    width: int,
    height: int,
    steps: int,
    guidance: float,
    expected_load: Any,
    loras: Optional[list[tuple[str, float]]] = None,
    expected_load_loras: Optional[tuple] = None,
) -> Optional[dict]:
    from core.inference import image_request_batching
    from core.inference.diffusion_engine_router import ENGINE_DIFFUSERS, active_engine_name
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
    from core.inference.diffusion_flux3 import FLUX3_FAMILY_NAMES
    from core.inference.generation_ticket import (
        GenerationTicket,
        TicketStopEvent,
        generation_ticket,
    )

    holder = getattr(backend, "generation_holder", None)
    if (
        holder is None
        or active_engine_name() != ENGINE_DIFFUSERS
        or status.get("family") in FLUX3_FAMILY_NAMES
    ):
        return None

    ticket = GenerationTicket()
    stopped = TicketStopEvent(ticket)

    # Wait only for the generation found on arrival, so a later one taking the slot cannot starve the batch.
    arrived_behind: list = []

    def busy() -> bool:
        if stopped.is_set():
            raise RuntimeError(DIFFUSION_CANCELLED_MSG)
        try:
            current = holder()
        except Exception:  # noqa: BLE001 -- no busy signal; render individually
            return False
        if current is None:
            return False
        if not arrived_behind:
            arrived_behind.append(current)
        return current is arrived_behind[0]

    async def run_batch(prompts: list[str], seeds: list[int]) -> dict:
        with generation_ticket(ticket):
            try:
                return await _image_generate_in_thread(
                    backend.generate,
                    prompt = prompts[0],
                    negative_prompt = body.negative_prompt,
                    width = width,
                    height = height,
                    steps = steps,
                    guidance = guidance,
                    prompts = prompts,
                    seeds = seeds,
                    batch_size = len(seeds),
                    expected_load = expected_load,
                    **_expected_load_loras_kwarg(backend.generate, expected_load_loras),
                    **({"loras": loras} if loras else {}),
                )
            except Exception as exc:
                # An engine Stop sets the bound event, not ``stopped``: no member may retry alone.
                if ticket.cancelled() and not cancelled(exc):
                    raise RuntimeError(DIFFUSION_CANCELLED_MSG) from exc
                raise

    key = (
        _inf.current_account_id(),
        expected_load,
        expected_load_loras,
        width,
        height,
        steps,
        guidance,
        body.negative_prompt or None,
        tuple(loras or ()),
    )

    def cancelled(exc: BaseException) -> bool:
        return isinstance(exc, RuntimeError) and str(exc) == DIFFUSION_CANCELLED_MSG

    waiter = getattr(backend, "generation_waiter", None)
    with waiter(stopped) if waiter is not None else nullcontext():
        result = await image_request_batching.generate(
            key,
            body.prompt,
            body.n,
            body.seed,
            busy = busy,
            run_batch = run_batch,
            shared_outcome = cancelled,
        )
        # A Stop recorded while the batch ran is final: never fall back to rendering alone or retry.
        if result is None and stopped.is_set():
            raise RuntimeError(DIFFUSION_CANCELLED_MSG)
        return result


# Split out so the monitor row can wrap the whole handler without reindenting it.
async def _generate_openai_images(
    body: ImageGenerationRequest,
    request: Request,
    current_subject: str,
    hf_token: Optional[str],
    monitor_id: Optional[str],
    width: int,
    height: int,
):
    from core.inference import image_gallery
    from core.inference.diffusion_engine_router import get_active_diffusion_engine
    from core.inference.gpu_arbiter import DIFFUSION
    from core.inference.media_auto_switch import maybe_auto_switch_media_model

    # Before the loaded check: the requested model may be the one this brings up.
    await maybe_auto_switch_media_model(
        body.model,
        owner = DIFFUSION,
        current_subject = current_subject,
        openai_errors = True,
        hf_token = hf_token,
    )
    generation_started = _inf.time.perf_counter()

    # Use the active engine (diffusers OR native sd.cpp), the same accessor /images/generate uses.
    backend = get_active_diffusion_engine()
    from core.inference.diffusion_families import (
        DiffusionModelReplacedError,
        load_identity,
        load_lora_signature,
    )
    from core.inference.diffusion_lora import LoraSelectionError
    from core.inference.diffusion_memory import ImageActivationShortfallError

    # A replacement can commit between status() and generate(): pin the read to the generation and
    # re-decide from fresh state once.
    result = None
    for attempt in range(2):
        status = backend.status()
        if not status.get("loaded"):
            # Mirror /v1/completions and /v1/embeddings, which 503 when their backend is not loaded.
            raise HTTPException(
                status_code = 503,
                detail = _NO_IMAGE_MODEL_MSG,
                headers = problem_headers("not_loaded", kind = "image"),
            )

        if account_access.managed_account():
            await asyncio.to_thread(
                account_access.require_media_generation_access, status, "diffusion"
            )
            # Explicit adapters authorize like /images/generate; the baked set was authorized by its load.
            if body.loras:
                await asyncio.to_thread(account_access.require_media_adapters, body)

        # An edit-only model needs an input image this API cannot supply; refuse with a 400 rather than a backend 500.
        workflows = status.get("workflows") or []
        if workflows and "txt2img" not in workflows:
            raise HTTPException(
                status_code = 400,
                detail = openai_error_body(
                    "The loaded image model is edit-only (it requires an input image); "
                    "load a text-to-image model to use this endpoint.",
                    status = 400,
                    param = "model",
                ),
            )

        steps, guidance = await asyncio.to_thread(_image_generation_defaults, status)
        steps = steps if body.steps is None else body.steps
        guidance = guidance if body.guidance is None else body.guidance
        expected_load = load_identity(
            status.get("repo_id"), status.get("base_repo"), status.get("family")
        )
        loras = _openai_image_loras(body, status)
        # An omitted loras was resolved from this load's adapters: the identity pin above is repo / base /
        # family only, so a same-model reload with other adapters must be refused and retried too (#17993).
        # Only an engine reporting its load's adapters (diffusers) can check the pin.
        expected_load_loras = (
            load_lora_signature(status.get("load_lora_specs"))
            if body.loras is None and "load_lora_specs" in status
            else None
        )
        _inf.reset_media_generation_progress("image")
        try:
            with account_access.media_generation("diffusion"):
                result = await _batched_openai_images(
                    backend,
                    status,
                    body,
                    width,
                    height,
                    steps,
                    guidance,
                    expected_load,
                    loras,
                    expected_load_loras,
                )
                if result is None:
                    result = await _image_generate_in_thread(
                        backend.generate,
                        prompt = body.prompt,
                        negative_prompt = body.negative_prompt,
                        width = width,
                        height = height,
                        steps = steps,
                        guidance = guidance,
                        seed = body.seed,
                        batch_size = body.n,
                        expected_load = expected_load,
                        **_expected_load_loras_kwarg(backend.generate, expected_load_loras),
                        # Only when set, so engines without the parameter keep their call shape.
                        **({"loras": loras} if loras else {}),
                    )
            break
        except DiffusionModelReplacedError:
            if attempt > 0:
                raise HTTPException(
                    status_code = 503,
                    detail = openai_error_body(
                        "The image model was replaced while this request waited; retry with fresh parameters.",
                        status = 503,
                        param = "model",
                    ),
                )
            continue
        except Exception as exc:  # noqa: BLE001 (single boundary, sanitized envelope)
            # A RuntimeError with the model now unloaded means it was evicted mid-call (a race): 503. Every other failure is a real 500 whose raw message must not reach the client.
            if isinstance(exc, RuntimeError) and not backend.is_loaded:
                raise HTTPException(
                    status_code = 503,
                    detail = _NO_IMAGE_MODEL_MSG,
                    headers = problem_headers("not_loaded", kind = "image"),
                )
            # Typed: these refusals are written for the caller; no other ValueError text escapes.
            if isinstance(exc, LoraSelectionError):
                raise HTTPException(
                    status_code = 400,
                    detail = openai_error_body(
                        str(exc),
                        status = 400,
                        param = "loras",
                        code = getattr(exc, "openai_code", None),
                    ),
                )
            if isinstance(exc, ImageActivationShortfallError):
                raise HTTPException(
                    status_code = 400,
                    detail = openai_error_body(str(exc), status = 400, param = "size"),
                )
            _inf.logger.error("openai_images.generate_failed: %s", exc)
            raise HTTPException(status_code = 500, detail = _generate_failure_detail(str(exc)))

    generation_seconds = _inf.time.perf_counter() - generation_started
    # A local-directory load puts the host path in repo_id, and the monitor row is tunnelled.
    _served_repo = str(result.get("repo_id") or "")
    _inf.api_monitor.relabel(monitor_id, public_model_id(_served_repo) or _served_repo)
    created = int(_inf.time.time())
    want_b64 = body.response_format == "b64_json"
    # Persist each image with its full recipe, like /images/generate, so url links resolve and images show in the gallery.
    recipe = {
        **({"engine": result["engine"]} if result.get("engine") else {}),
        "prompt": body.prompt,
        "negative_prompt": result.get("negative_prompt"),
        "width": width,
        "height": height,
        "steps": steps,
        "guidance": guidance,
        # The batch shares one base seed, so restoring a batch_index>0 sibling needs the original batch_size.
        "batch_size": body.n,
        "generation_seconds": generation_seconds,
        "generation_count": len(result["images"]),
        "model": result.get("repo_id"),
        # Same build record as /images/generate, so the gallery entry can name the GGUF quant and precision.
        "model_kind": result.get("model_kind"),
        "gguf_filename": result.get("gguf_filename"),
        "transformer_quant": result.get("transformer_quant"),
        "text_encoder_quant": result.get("text_encoder_quant"),
        "memory_mode": result.get("memory_mode"),
        "offload_policy": result.get("offload_policy"),
        "denoiser_offload": result.get("denoiser_offload"),
        "speed_mode": result.get("speed_mode"),
        "attention_backend": result.get("attention_backend"),
        "transformer_cache": result.get("transformer_cache"),
        "cpu_offload": result.get("cpu_offload"),
        "baked_loras": list(result.get("baked_loras") or []),
        "loras": [f"{lora_id}:{weight:g}" for lora_id, weight in loras],
        "workflow": result.get("workflow"),
        "created_at": float(created),
    }
    per_image_seeds = result.get("seeds")

    def _persist() -> list[ImageGenerationData]:
        items: list[ImageGenerationData] = []
        saves = []
        for index, image in enumerate(result["images"]):
            seed = (
                per_image_seeds[index]
                if per_image_seeds and index < len(per_image_seeds)
                else result["seed"]
            )
            # batch_seed is the base the native engine derives per-image seeds from, so restore does not double-advance.
            saves.append(
                (
                    image,
                    {**recipe, "batch_index": index, "seed": seed, "batch_seed": result["seed"]},
                )
            )
        for record in image_gallery.save_many(saves):
            if want_b64:
                encoded = image_gallery.image_b64(record["id"])
                if encoded is None:  # vanished between write and read — fail the call
                    raise RuntimeError("generated image could not be read back for encoding")
                items.append(ImageGenerationData(b64_json = encoded))
            else:
                items.append(ImageGenerationData(url = _absolute_image_url(request, record["id"])))
        return items

    # Same counter as /images/generate: liveness reads it until these records exist.
    _inf._diffusion_persist_active += 1
    try:
        with account_access.media_generation("diffusion"):
            data = await asyncio.to_thread(_persist)
    except Exception as exc:  # noqa: BLE001
        _inf.logger.error("openai_images.persist_failed: %s", exc)
        raise HTTPException(status_code = 500, detail = "Failed to save the generated image.")
    finally:
        _inf._diffusion_persist_active -= 1

    return ImageGenerationResponse(created = created, data = data)


# Re-exported on routes.inference, where callers and tests have always found them.
_REEXPORTED = (
    "IMAGE_LOAD_IN_FLIGHT_MSG",
    "IMAGE_LOAD_TAIL_WAIT_S",
    "_AUDIO_LINK_SECRET",
    "_AUDIO_LINK_TTL",
    "_DIFFUSION_LOAD_CANCELLED",
    "_DIRECT_RUN_SETTLE_S",
    "_DIRECT_SEQUENCE_HOLD_S",
    "_EXTERNAL_EDIT_MAX_SIDE",
    "_GENERATE_FAILURE_CLASSES",
    "_GENERATE_FAILURE_FALLBACK",
    "_IMAGE_DIM_MAX",
    "_IMAGE_DIM_MIN",
    "_IMAGE_LINK_SECRET",
    "_IMAGE_LINK_TTL",
    "_IMAGE_LOAD_TAIL_POLL_S",
    "_IMAGE_SIZE_RE",
    "_NO_IMAGE_MODEL_MSG",
    "_QUEUE_MODEL_CHANGED_MSG",
    "_absolute_image_url",
    "_activate_checked",
    "_activate_unless_cancelled",
    "_assert_native_precision_unset",
    "_batched_openai_images",
    "_cancel_upsampler_warm_start",
    "_cfg_interval_kwargs",
    "_component_file_kwargs",
    "_decode_external_images",
    "_detailer_settings",
    "_diffusion_persist_active",
    "_diffusion_training_admission",
    "_direct_image_last_end",
    "_direct_image_runs",
    "_direct_sequences",
    "_direct_stops",
    "_engine_rendering",
    "_enhance_generate_prompts",
    "_expected_load_loras_kwarg",
    "_external_edit_uploads",
    "_external_image_generation",
    "_external_image_run_active",
    "_external_image_runs",
    "_failure_text_mentions",
    "_fallback_gate_kwarg",
    "_fallback_refusal_http",
    "_generate_diffusion_image_core",
    "_generate_diffusion_image_run",
    "_generate_failure_detail",
    "_generate_openai_images",
    "_generate_xy_grid",
    "_get_image_queue",
    "_guard_diffusion_load_against_training",
    "_has_active_loras",
    "_hires_kwargs",
    "_image_generation_defaults",
    "_image_load_in_flight",
    "_image_load_preparing_progress",
    "_image_load_tail_only",
    "_image_queue",
    "_image_queue_job",
    "_image_queue_response",
    "_inpaint_mask_kwargs",
    "_live_preview_kwarg",
    "_load_lora_defaults",
    "_loaded_diffusion_layer_count",
    "_mlx_fallback_load_gate",
    "_mlx_load_blocker",
    "_nvfp4_route_kwarg",
    "_openai_image_dims",
    "_openai_image_loras",
    "_parse_openai_image_size",
    "_queued_job_or_404",
    "_refuse_disabled_nvfp4_checkpoint",
    "_refuse_disabled_nvfp4_request",
    "_refuse_mlx_loras",
    "_refuse_native_component_files",
    "_release_mask_segmenter_for_render",
    "_require_resolved_image_base_access",
    "_resident_load",
    "_route_nvfp4_request",
    "_run_detailer",
    "_run_queued_image_job",
    "_sampler_kwargs",
    "_sd_controls_kwargs",
    "_selected_gpu_ordinal",
    "_sequence_held",
    "_shift_kwargs",
    "_sign_audio_id",
    "_sign_image_id",
    "_stop_external_image_runs",
    "_stop_xy_grids",
    "_stopped_external_image_runs",
    "_training_is_active",
    "_unload_native_video_sharing_the_sd_cpp_tree",
    "_upsampler_for",
    "_verify_audio_link_token",
    "_verify_image_link_token",
    "_wait_for_direct_image_runs",
    "_wait_image_load_tail",
    "_xy_grid_stops",
    "add_gallery_audio_to_project",
    "add_gallery_image_to_project",
    "archive_gallery_transcript",
    "audio_catalog",
    "cancel_diffusion_generation",
    "cancel_diffusion_queue_job",
    "clear_diffusion_queue",
    "clear_gallery_audio",
    "clear_gallery_images",
    "clear_gallery_transcripts",
    "create_audio_voice",
    "delete_audio_input",
    "delete_audio_voice",
    "delete_gallery_audio",
    "delete_gallery_audio_group",
    "delete_gallery_image",
    "delete_gallery_transcript",
    "diffusion_download_plan",
    "diffusion_generate_progress",
    "diffusion_inference_info",
    "diffusion_load_progress",
    "diffusion_status",
    "enqueue_diffusion_image",
    "generate_diffusion_image",
    "generation_in_flight",
    "get_audio_input_file",
    "get_audio_voice_file",
    "get_gallery_audio_file",
    "get_gallery_audio_file_signed",
    "get_gallery_audio_signed_url",
    "get_gallery_audio_source_file",
    "get_gallery_image_file",
    "get_gallery_image_file_signed",
    "get_gallery_image_signed_url",
    "get_gallery_transcript",
    "get_search_image_thumbnail",
    "list_audio_voices",
    "list_diffusion_queue",
    "list_gallery_audio",
    "list_gallery_images",
    "list_gallery_transcripts",
    "load_diffusion_model",
    "load_diffusion_model_gated",
    "lookup_search_images",
    "mask_segment",
    "mask_segmenter_cancel",
    "mask_segmenter_download",
    "mask_segmenter_release",
    "mask_segmenter_status",
    "media_catalog",
    "move_diffusion_queue_job",
    "move_gallery_audio",
    "move_gallery_image",
    "openai_image_generations",
    "prompt_upsampler_cancel",
    "prompt_upsampler_download",
    "prompt_upsampler_preview",
    "prompt_upsampler_release",
    "prompt_upsampler_status",
    "prompt_upsampler_warm",
    "retire_account_image_jobs",
    "transcribe_audio_input",
    "unload_diffusion_model",
    "update_audio_voice",
    "update_gallery_audio_flags",
    "update_gallery_image_flags",
    "upload_audio_input",
)
