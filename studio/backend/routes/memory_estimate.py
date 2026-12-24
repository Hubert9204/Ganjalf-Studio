# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Memory estimates for a load: GGUF runtime bytes, KV cache, drafters and projectors, disk residency,
MLX estimates, embedding slot clamps, diffusion GGUF classification and the reasoning-budget preflight.

A module of its own: what it uses is imported here. The few things it asks of routes.inference (the
running server, how the hub is asked) are the functions right below the imports, looked up when called
because routes.inference imports this file.
"""

from __future__ import annotations

import asyncio
import hashlib as _hashlib
import json
import os
import re as _re
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

from fastapi import HTTPException

from core.inference.llama_cpp import (
    LlamaCppBackend,
    _emitted_n_batch,
    _extra_args_n_ubatch,
    _kv_bytes_per_elem,
    _kv_unified_from_args,
    _planned_flash_attn_state,
    _planned_main_cache_types,
    _planned_scratch_cache_type,
    _reserved_flash_attn_state,
    _swa_full_from_args_or_env,
)
from core.inference.llama_server_args import (
    resolve_reasoning_budget,
    resolve_reasoning_budget_message,
)
from hub.utils.hf_tokens import call_hub_with_anonymous_retry
from loggers import get_logger
from models.inference import LoadRequest, ValidateModelRequest
from utils.models import ModelConfig
from utils.models.checkpoints import is_full_finetune_output

logger = get_logger(__name__)

if TYPE_CHECKING:
    from types import ModuleType


def _inference() -> ModuleType:
    from routes import inference
    return inference


def get_llama_cpp_backend() -> LlamaCppBackend:
    return _inference().get_llama_cpp_backend()


def _offline_guarded(targets, fn, /, *args, **kwargs):
    return _inference()._offline_guarded(targets, fn, *args, **kwargs)


def _discoverable_drafters(model_path: str) -> Optional[list]:
    return _inference()._discoverable_drafters(model_path)


def _effective_parallel_slots(n_parallel: int, *, diffusion_kind: Optional[bool] = None) -> int:
    return _inference()._effective_parallel_slots(n_parallel, diffusion_kind = diffusion_kind)


def _gpu_placement_paravirtual() -> Optional[bool]:
    return _inference()._gpu_placement_paravirtual()


def _unified_metal_host() -> bool:
    return _inference()._unified_metal_host()


def _effective_load_in_4bit(config: ModelConfig, requested: bool) -> bool:
    """Effective quantization the loader will use: a LoRA adapter can flip 4-bit to
    16-bit via adapter_config.json, so the guard sizes this, not the raw request."""
    from core.inference.native_audio import NATIVE_AUDIO_TYPES

    if getattr(config, "audio_type", None) in NATIVE_AUDIO_TYPES:
        return False
    load_in_4bit = requested
    if not getattr(config, "is_lora", False) and is_full_finetune_output(
        getattr(config, "path", None)
    ):
        return False
    if not getattr(config, "is_lora", False) or not getattr(config, "path", None):
        return load_in_4bit
    adapter_cfg_path = Path(config.path) / "adapter_config.json"
    if not adapter_cfg_path.exists():
        return load_in_4bit
    try:
        with open(adapter_cfg_path, encoding = "utf-8-sig") as f:
            adapter_cfg = json.load(f)
        if not isinstance(adapter_cfg, dict):  # malformed -> keep requested
            return load_in_4bit
    except Exception as e:
        logger.warning(f"Could not read adapter_config.json: {e}")
        return load_in_4bit
    trained_in_4bit = adapter_cfg.get("unsloth_load_in_4bit")
    if isinstance(trained_in_4bit, bool):
        return trained_in_4bit
    training_method = adapter_cfg.get("unsloth_training_method")
    if training_method == "lora":
        return False
    if training_method == "qlora":
        return True
    if not training_method and config.base_model and "-bnb-4bit" not in config.base_model.lower():
        return False
    return load_in_4bit


def _projector_survives_vision_off(mmproj_path: str) -> bool:
    """Whether the Vision switch leaves *mmproj_path* loaded (audio-only projectors
    stay). Unreadable reads as image-capable, hence suppressed, matching the loader."""
    try:
        from utils.models.gguf_metadata import mmproj_accepts_image
        return not mmproj_accepts_image(str(mmproj_path))
    except Exception as exc:
        logger.debug(f"mmproj capability read failed: {exc}")
        return False


def _load_keeps_a_projector(config, *, disable_vision: bool) -> bool:
    """Projector not on disk yet counts as kept: over-claiming is recoverable, under-claiming is not."""
    if not getattr(config, "is_vision", False):
        return False
    if not disable_vision:
        return True
    mmproj = getattr(config, "gguf_mmproj_file", None) or getattr(
        config, "gguf_local_mmproj_file", None
    )
    return True if not mmproj else _projector_survives_vision_off(str(mmproj))


def _remote_gguf_companion_bytes(
    repo: str,
    *,
    hf_token: Optional[str],
    include_mmproj: bool,
    include_mtp: bool = True,
    include_dspark: bool = False,
    include_dflash: bool = False,
    dspark_first: bool = False,
    weight_bytes: int = 0,
    local_mmproj_bytes: int = 0,
) -> int:
    """Charges one drafter in promotion order (DSpark, DFlash, MTP): the loader launches only one."""
    try:
        from core.inference.llama_cpp import (
            _gguf_extra_shards,
            _is_dspark_drafter_path,
            _is_root_dflash_drafter_path,
        )
        from huggingface_hub import model_info
        from utils.models.drafters import dflash_budget_bytes, split_listing_is_complete
        from utils.models.model_config import dspark_preference_key

        # A refused token must not zero the companion bytes and slip past the training budget.
        info = call_hub_with_anonymous_retry(model_info, hf_token, repo, files_metadata = True)
        listed_mmproj_bytes = 0
        mtp_bytes = 0
        dspark_candidates: list[tuple[str, int]] = []
        dflash_sizes: dict[str, int] = {}
        from hub.utils.gguf import drop_shadowed_appledouble_siblings

        # Same listing the downloader uses, so a sidecar cannot outrank the real drafter.
        for sibling in drop_shadowed_appledouble_siblings(list(info.siblings or [])):
            name = sibling.rfilename or ""
            base = Path(name).name.lower()
            if not base.endswith(".gguf"):
                continue
            size = getattr(sibling, "size", 0) or 0
            # Root-level mtp- only: -hf auto-fetches the root drafter, not MTP/ subdir copies.
            is_root_mtp = "/" not in name and base.startswith("mtp-")
            if include_mtp and is_root_mtp:
                mtp_bytes += size
            elif include_mmproj and "mmproj" in base:
                listed_mmproj_bytes += size
            if include_dspark and _is_dspark_drafter_path(name):
                dspark_candidates.append((name, size))
            # Root level only, matching _download_dflash's picker.
            if include_dflash and _is_root_dflash_drafter_path(name):
                dflash_sizes[name] = size
        # Price whole shard sets (llama-server maps every shard); drop incomplete sets.
        _dspark_sizes = dict(dspark_candidates)
        dspark_families = [
            (
                name,
                size
                + sum(_dspark_sizes.get(s, 0) for s in _gguf_extra_shards(_dspark_sizes, name)),
            )
            for name, size in dspark_candidates
            if split_listing_is_complete(_dspark_sizes, name)
        ]
        dspark_bytes = (
            min(dspark_families, key = lambda c: dspark_preference_key(c[0]))[1]
            if dspark_families
            else 0
        )
        # Max over whole shard sets, capped by target, so drafters the fetch refuses are not charged.
        dflash_bytes = dflash_budget_bytes(dflash_sizes, _gguf_extra_shards, weight_bytes)
        # Alternatives, never both: the fetch uses the local one only when none is listed.
        total = max(int(local_mmproj_bytes), listed_mmproj_bytes)
        if not dspark_first:
            return total + mtp_bytes + dspark_bytes + dflash_bytes
        if dspark_families:
            # A complete DSpark set wins Auto promotion, so DFlash/MTP are not charged.
            return total + dspark_bytes
        if dflash_sizes:
            # DFlash replaces MTP when accepted, but may be rejected; charge the larger.
            return total + max(dflash_bytes, mtp_bytes)
        return total + mtp_bytes
    except Exception as e:
        logger.warning(f"Could not size GGUF companions for {repo}: {e}")
        return int(local_mmproj_bytes)


# Unreadable remote drafter: sized to the largest known class (DSpark ~11 GB);
# over-estimating is this guard's safe direction.
_REMOTE_DRAFTER_RESERVE_BYTES = 12 * 1024**3


def _split_hf_draft_spec(spec: str) -> tuple[Optional[str], str]:
    """Splits user/model:quant, also reading the repo from a trailing /file.gguf that llama.cpp rejects."""
    repo, sep, tag = (spec or "").strip().partition(":")
    parts = [p for p in repo.split("/") if p]
    hint = tag.strip().lower() if sep else ""
    if len(parts) > 2 and parts[-1].lower().endswith(".gguf"):
        hint = parts[-1].lower()
        parts = parts[:2]
    if len(parts) != 2:
        return None, ""
    return "/".join(parts), hint


def _remote_drafter_repo_bytes(spec: str, *, hf_token: Optional[str]) -> int:
    """Largest whole shard set; a failed listing charges the flat reserve, never zero."""
    repo, hint = _split_hf_draft_spec(spec)
    if not repo:
        return _REMOTE_DRAFTER_RESERVE_BYTES
    try:
        from core.inference.llama_cpp import _gguf_extra_shards
        from huggingface_hub import model_info
        from utils.models.drafters import dflash_budget_bytes, split_listing_is_complete

        from hub.utils.gguf import drop_shadowed_appledouble_siblings
        from hub.utils.hf_tokens import call_hub_with_anonymous_retry

        info = call_hub_with_anonymous_retry(model_info, hf_token, repo, files_metadata = True)
        sizes: dict[str, int] = {}
        # A sidecar's few KB is not the drafter the launch fetches; this figure gates loads beside training.
        for sibling in drop_shadowed_appledouble_siblings(list(info.siblings or [])):
            name = sibling.rfilename or ""
            if not Path(name).name.lower().endswith(".gguf"):
                continue
            sizes[name] = getattr(sibling, "size", 0) or 0
        if hint:
            # Mirror llama.cpp's quant-tag narrowing on the full relative name; a tag matching
            # nothing returns every candidate (repos label quants inconsistently).
            matched = {n: s for n, s in sizes.items() if hint in n.lower()}
            sizes = matched or sizes
        # require_full_sizes: a partial sum undercounts, so cache measurement or the reserve wins instead.
        bounded = dflash_budget_bytes(sizes, _gguf_extra_shards, require_full_sizes = True)
        if bounded:
            return bounded
        # Zero from a GGUF listing is right only if every family is an incomplete split.
        if sizes and not any(split_listing_is_complete(sizes, name) for name in sizes):
            return 0
    except Exception as e:
        logger.warning(f"Could not size remote drafter repo {spec}: {e}")
    # Unreadable listing is usually a locally cached repo; measure it, the flat reserve undercounts.
    cached = _cached_repo_gguf_bytes(repo, hint)
    if cached:
        return cached
    # Not listable or cached: llama-server would fetch it, so the reserve is a cushion, not a bound.
    return _REMOTE_DRAFTER_RESERVE_BYTES


def _cached_repo_gguf_bytes(repo: str, hint: str = "") -> int:
    """Largest cached shard set, narrowed by the quant hint so a multi-quant repo isn't charged its F16."""
    try:
        from huggingface_hub import scan_cache_dir

        from core.inference.llama_cpp import _gguf_extra_shards
        from utils.models.drafters import dflash_budget_bytes

        # Use the current cache dir, not the one huggingface_hub resolved at import.
        try:
            from utils.hf_cache_settings import active_hf_hub_cache
            _cache_dir: Optional[str] = active_hf_hub_cache()
        except Exception:
            _cache_dir = None

        sizes: dict[str, int] = {}
        for cached_repo in scan_cache_dir(cache_dir = _cache_dir).repos:
            if (cached_repo.repo_id or "").lower() != repo.lower():
                continue
            # One revision only (the ref, else newest): merging stale snapshots over-charges.
            revisions = list(cached_repo.revisions)
            chosen = next(
                (
                    r
                    for r in revisions
                    if "main" in {str(x) for x in (getattr(r, "refs", None) or ())}
                ),
                None,
            ) or max(revisions, key = lambda r: getattr(r, "last_modified", 0) or 0, default = None)
            from hub.services.models.cache_inventory import cached_repo_files

            # Quant subdirectories share a basename, so the largest file carrying one is charged.
            for f in cached_repo_files(chosen):
                name = str(f.file_name)
                if name.lower().endswith(".gguf"):
                    sizes[name] = max(sizes.get(name, 0), int(f.size_on_disk or 0))
        if hint:
            sizes = {n: b for n, b in sizes.items() if hint in n.lower()} or sizes
        return dflash_budget_bytes(sizes, _gguf_extra_shards)
    except Exception as e:
        logger.warning(f"Could not measure the cached drafter repo {repo}: {e}")
        return 0


# Modes where _build_speculative_flags returns before emitting --model-draft.
_SPEC_MODES_WITHOUT_A_DRAFTER = frozenset({"off", "ngram", "ngram-simple"})


class _GgufRuntimeBytes(NamedTuple):
    """The context-dependent half of a GGUF's footprint, itemized.

    ``_estimate_gguf_kv_gb`` sums this into the single number the training guard
    needs; the Load-Model estimate shows the items separately.
    """

    kv_bytes: int
    compute_bytes: int
    # False when header lacks dims: kv_bytes is 'unknown', not 'none'; the UI must tell them apart.
    kv_estimable: bool
    # What was actually priced, after the ctx override and the slot/cache clamps.
    n_ctx: int
    cache_type_kv: Optional[str]
    n_parallel: int
    # GGUF block_count, carried out of the header walk this already paid for.
    layer_count: Optional[int] = None
    # Cache layout used for pricing, so a drafter's cache is sized the same way.
    swa_full: bool = False
    kv_unified: bool = True
    n_ubatch: Optional[int] = None
    # Host-heap checkpoint share of kv_bytes (bounded by --cache-ram); never reaches the GPU.
    kv_checkpoint_bytes: int = 0


_GGUF_RUNTIME_UNKNOWN = _GgufRuntimeBytes(0, 0, False, 0, None, 1)


def _inherited_ctx_size() -> int:
    """Positive LLAMA_ARG_CTX_SIZE is kept by the launch, so the estimate uses it, not native length."""
    raw = (os.environ.get("LLAMA_ARG_CTX_SIZE") or "").strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


class _EstimateContextFloor(NamedTuple):
    """Minimum Auto context and whether GPU layers can move to the CPU."""

    ctx: int
    can_offload: bool


def _estimate_context_floor(
    n_ctx: Optional[int],
    llama_extra_args: Optional[list[str]],
    gpu_memory_mode: Optional[str],
    gpu_layers: Optional[int],
    breakdown: Any,
) -> Optional[_EstimateContextFloor]:
    """Returns None for a pinned context; manual with Auto layers floors at --fit-ctx."""
    from core.inference.llama_cpp import (
        _FIT_FLOOR_MIN_CTX,
        _FIT_MIN_CTX,
        _LLAMA_FIT_MIN_CTX,
        LlamaCppBackend,
        _env_asks_for_the_native_context,
        _env_fixes_gpu_layers,
    )
    from core.inference.llama_server_args import (
        _GPU_LAYER_FLAGS,
        _last_flag_value,
        fit_ctx_in,
        fit_is_effectively_on,
        parse_ctx_override,
        parse_gpu_layers_override,
    )
    from utils.hardware import is_apple_silicon

    if (n_ctx or 0) > 0 or not breakdown.kv_on_gpu or not breakdown.kv_estimable:
        return None
    extras = list(llama_extra_args or [])
    try:
        # Keep -c 0 pinned even on Metal: checking its fit budget would require MLX.
        if parse_ctx_override(extras) is not None:
            return None
        # The last -ngl wins. llama.cpp also takes "auto" and "all" here.
        layer_arg = _last_flag_value(extras, _GPU_LAYER_FLAGS)
    except ValueError:
        return None
    if _inherited_ctx_size() > 0:
        return None
    if gpu_memory_mode != "manual":
        # The launch's own --fit on precedes the extras, so only they can turn it off.
        try:
            fitter_runs = fit_is_effectively_on(["--fit", "on", *extras], os.environ)
        except ValueError:
            return None
        # Arguments beat the environment; only auto/-1 let the fitter move layers.
        layers_fixed = _env_fixes_gpu_layers(
            os.environ if layer_arg is None else {"LLAMA_ARG_N_GPU_LAYERS": layer_arg}
        )
        floor_ctx = _FIT_FLOOR_MIN_CTX if is_apple_silicon() else _FIT_MIN_CTX
        return _EstimateContextFloor(floor_ctx, fitter_runs and not layers_fixed)
    # Manual /load folds -ngl into gpu_layers and strips --fit.
    try:
        layer_override = parse_gpu_layers_override(extras)
    except ValueError:
        return None
    if layer_override is not None:
        gpu_layers = layer_override
    if gpu_layers is not None and gpu_layers >= 0:
        return None
    # Manual clears inherited fit/layer settings: argv, then launcher's 8192, then llama.cpp's 4096.
    try:
        fit_ctx = fit_ctx_in(extras)
    except ValueError:
        return None
    if fit_ctx is None and LlamaCppBackend.probe_server_capabilities().get("supports_fit_ctx"):
        fit_ctx = _FIT_MIN_CTX
    if fit_ctx is None:
        # Without --fit-ctx, an inherited zero keeps native context.
        if _env_asks_for_the_native_context():
            return None
        fit_ctx = _LLAMA_FIT_MIN_CTX
    # Negative wraps unsigned; zero resolves to native context. Neither shrinks.
    if fit_ctx <= 0:
        return None
    return _EstimateContextFloor(fit_ctx, True)


def _launch_required_ubatch_for_config(
    config,
    llama_extra_args: Optional[list[str]] = None,
    disable_vision: bool = False,
) -> int:
    """Return the required micro-batch for a local GGUF config."""
    from core.inference.llama_cpp import _launch_required_ubatch
    from utils.models.gguf_metadata import read_gguf_embedding_length

    gguf_file = str(getattr(config, "gguf_file", "") or "")
    own = getattr(config, "gguf_mmproj_file", None)
    resolved = None
    if own and getattr(config, "is_vision", False) and not disable_vision:
        resolved = _probe_backend()._resolve_launch_mmproj_path(
            model_path = gguf_file,
            mmproj_path = str(own),
        )
    return _launch_required_ubatch(
        resolved,
        # The text embedding size identifies the causal Gemma 4 variants.
        read_gguf_embedding_length(gguf_file) if gguf_file else None,
        llama_extra_args,
        is_vision = bool(getattr(config, "is_vision", False)),
        vision_off = disable_vision,
    )


def _remote_required_ubatch(
    config,
    llama_extra_args: Optional[list[str]] = None,
    disable_vision: bool = False,
) -> int:
    """Return a conservative micro-batch for an undownloaded GGUF config."""
    from core.inference.llama_cpp import _launch_required_ubatch, extra_args_disable_mmproj

    from core.inference.llama_cpp import _extra_args_device, _unknown_projector_ubatch

    # A local --mmproj replaces the repo projector, so size from that file instead.
    if (
        bool(getattr(config, "is_vision", False))
        and not disable_vision
        and not extra_args_disable_mmproj(llama_extra_args)
        and _extra_args_device(llama_extra_args, {"--mmproj", "-mm"}) is None
    ):
        # Match the worst-case post-download allocation.
        return _unknown_projector_ubatch(llama_extra_args)
    # No repo projector in play, but the extras or the environment may still name one.
    return _launch_required_ubatch(
        None,
        None,
        llama_extra_args,
        is_vision = False,
        vision_off = disable_vision,
    )


def _gguf_runtime_bytes(
    gguf_path: str,
    max_seq_length: int,
    llama_extra_args: Optional[list[str]] = None,
    n_parallel: int = 1,
    cache_type_kv: Optional[str] = None,
    tensor_parallel: bool = False,
    n_batch: Optional[int] = None,
    n_ubatch: Optional[int] = None,
    ctx_checkpoints: Optional[int] = None,
    n_devices: int = 1,
    is_diffusion: bool = False,
    ctx_last_wins: bool = False,
    model_identifier: Optional[str] = None,
    launch_required_ubatch: int = 0,
    # True also reserves for a flash-attention-off respawn the fitter cannot re-place (guard use).
    reserve_no_flash_respawn: bool = False,
) -> _GgufRuntimeBytes:
    """Max of max_seq_length and -c; 0 if metadata unreadable; diffusion skips compute. ctx_last_wins uses the -c the launch runs, not the over-reserving guard rule"""
    try:
        from core.inference.llama_cpp import (
            _ASSUMED_MAX_VOCAB,
            _batch_ubatch_for_mmproj,
            _embedding_batch_ubatch,
        )
        from core.inference.llama_cpp import effective_ctx_checkpoints_for_caps
        from core.inference.llama_server_args import (
            parse_ctx_override,
            resolve_requested_ctx,
        )

        probe = _probe_backend()
        probe._model_identifier = model_identifier
        probe._read_gguf_metadata(gguf_path)
        # Older llama.cpp reserves an output row per micro-batch token. getattr: stand-ins lack the probe.
        try:
            probe._reserves_micro_batch_outputs = bool(
                getattr(LlamaCppBackend, "reserves_micro_batch_outputs", lambda: False)()
            )
        except Exception as _rows_exc:
            logger.debug("llama-server build probe failed: %s", _rows_exc)
        # Keep block_count even when the cache is unsized, or --gpu-layers 0 prices as fully GPU-resident.
        unknown = _GGUF_RUNTIME_UNKNOWN._replace(layer_count = _probe_offload_layers(probe) or None)
        if not probe._can_estimate_kv():
            return unknown
        try:
            _raw_ctx_override = parse_ctx_override(llama_extra_args)
        except Exception:
            _raw_ctx_override = None  # malformed extras are rejected upstream; fall back
        ctx_override = _raw_ctx_override or 0
        # Explicit -c 0 requests native context and beats an inherited LLAMA_ARG_CTX_SIZE at the child.
        _extras_ask_for_native_ctx = _raw_ctx_override == 0
        if ctx_last_wins:
            # Resolve ctx as load_model does so a quoted number is what the launch runs; extras win either way; not the guard max.
            try:
                ctx = resolve_requested_ctx(llama_extra_args, max_seq_length or 0)
            except Exception:
                ctx = max_seq_length or 0
            ctx = (
                ctx
                or (0 if _extras_ask_for_native_ctx else _inherited_ctx_size())
                or (probe._context_length or 0)
            )
        else:
            ctx = (
                max(max_seq_length or 0, ctx_override)
                or (0 if _extras_ask_for_native_ctx else _inherited_ctx_size())
                or (probe._context_length or 0)
            )
        if ctx <= 0:
            return unknown
        # Same batch sizes, in the same order, as load_model.
        if getattr(probe, "_pooling_type", None) in (1, 2):
            n_batch, n_ubatch = _embedding_batch_ubatch(ctx, n_batch, n_ubatch, llama_extra_args)
        n_batch, n_ubatch = _batch_ubatch_for_mmproj(
            0 if is_diffusion else launch_required_ubatch,
            n_batch,
            n_ubatch,
            llama_extra_args,
        )
        slots = max(1, n_parallel or 1)
        planned_cache_types = _planned_main_cache_types(cache_type_kv, llama_extra_args)
        # KV bytes use the heavier cache type; dequant scratch the lighter (any quantized axis allocates it).
        cache_type_for_budget = max(planned_cache_types, key = _kv_bytes_per_elem)
        cache_type_for_scratch = _planned_scratch_cache_type(cache_type_kv, llama_extra_args)
        # Quantized V cache forces flash attention on in llama.cpp. Loader raises --batch-size to
        # max(slots, 2); diffusion takes neither flag.
        effective_ubatch = (
            None
            if is_diffusion
            else _extra_args_n_ubatch(
                llama_extra_args,
                n_ctx = ctx,
                n_batch = _emitted_n_batch(n_batch, slots),
                n_ubatch = n_ubatch,
            )
        )
        # --embedding caps n_batch to n_ubatch; the loader reduces slots to match before fitting.
        if (
            getattr(probe, "is_embedding_gguf", False)
            and effective_ubatch is not None
            and effective_ubatch < slots
        ):
            slots = max(1, effective_ubatch)
            effective_ubatch = _extra_args_n_ubatch(
                llama_extra_args,
                n_ctx = ctx,
                n_batch = _emitted_n_batch(n_batch, slots),
                n_ubatch = n_ubatch,
            )
        # Probe only when slots > 1: it shells out and a raise loses the whole runtime estimate.
        _kv_caps = LlamaCppBackend.probe_server_capabilities() if slots > 1 else {}
        _supports_kv_unified = bool(_kv_caps.get("supports_kv_unified", False))
        if slots > 1 and _kv_caps.get("found") and not _supports_kv_unified:
            # Without --kv-unified load_model drops to one slot before sizing, since an explicit --parallel N would split -c into N windows.
            slots = 1
        managed_kv_unified = bool(slots > 1 and _supports_kv_unified)
        swa_full = _swa_full_from_args_or_env(llama_extra_args)
        kv_unified = _kv_unified_from_args(
            llama_extra_args,
            default = managed_kv_unified,
        )
        # load_model adds --flash-attn when supported, so default ON; off pads V to the model-wide max and can overflow. Grok forced off first.
        _fa_supported = True
        try:
            _fa_caps = LlamaCppBackend.probe_server_capabilities()
            # Check 'found': the defaults dict reports nothing supported.
            if _fa_caps.get("found") and not _fa_caps.get("supports_flash_attn", True):
                _fa_supported = False
        except Exception as _fa_exc:
            logger.debug("flash-attention capability probe failed: %s", _fa_exc)
        # Shared with load_model so the estimate and the launch cannot disagree.
        flash_attn = _planned_flash_attn_state(
            llama_extra_args,
            planned_cache_types = planned_cache_types,
            supports_flash_attn = _fa_supported,
            tensor_parallel = bool(tensor_parallel),
            architecture = getattr(probe, "_architecture", None),
            env = os.environ,
        )
        if reserve_no_flash_respawn:
            # Guard admits the worst case, incl. a flash-attention-off respawn; the panel keeps the plan.
            flash_attn = _reserved_flash_attn_state(
                flash_attn,
                llama_extra_args,
                tensor_parallel = bool(tensor_parallel),
                env = os.environ,
            )
        _cc_caps: dict = {}
        try:
            _cc_caps = LlamaCppBackend.probe_server_capabilities() or {}
        except Exception as _cc_exc:
            logger.debug("ctx-checkpoints capability probe failed: %s", _cc_exc)
        _per_checkpoint = getattr(probe, "_ctx_checkpoint_bytes", lambda *_a, **_k: 0)(
            cache_type_for_budget, swa_full = swa_full, flash_attn = flash_attn
        )
        _host_mib = getattr(probe, "_host_memory_capacity_mib", lambda: None)()
        _resolved_checkpoints = effective_ctx_checkpoints_for_caps(
            _cc_caps,
            llama_extra_args,
            ctx_checkpoints,
            per_checkpoint_bytes = _per_checkpoint,
            n_parallel = slots,
            total_host_bytes = (_host_mib * 1024 * 1024) if _host_mib else None,
        )
        kv = probe._estimate_kv_cache_bytes(
            ctx,
            cache_type_for_budget,
            n_parallel = slots,
            swa_full = swa_full,
            kv_unified = kv_unified,
            n_ubatch = effective_ubatch,
            # Extras beat the field, as at launch.
            ctx_checkpoints = _resolved_checkpoints,
            flash_attn = flash_attn,
        )
        # Checkpoint share by difference: the only term separating the two calls.
        kv_checkpoint_bytes = 0
        if _resolved_checkpoints:
            _kv_without = probe._estimate_kv_cache_bytes(
                ctx,
                cache_type_for_budget,
                n_parallel = slots,
                swa_full = swa_full,
                kv_unified = kv_unified,
                n_ubatch = effective_ubatch,
                ctx_checkpoints = 0,
                flash_attn = flash_attn,
            )
            kv_checkpoint_bytes = max(0, int(kv) - int(_kv_without))
        _resolved = dict(
            kv_checkpoint_bytes = kv_checkpoint_bytes,
            kv_estimable = True,
            n_ctx = ctx,
            cache_type_kv = cache_type_for_budget,
            n_parallel = slots,
            layer_count = _probe_offload_layers(probe) or None,
            swa_full = swa_full,
            kv_unified = kv_unified,
            n_ubatch = effective_ubatch,
        )
        # the load reserves ubatch-scaled compute buffers, so they count against training too
        if is_diffusion:
            return _GgufRuntimeBytes(kv_bytes = int(kv), compute_bytes = 0, **_resolved)
        devices = max(1, int(n_devices))

        def _flat_buffer(per_device_tensor: bool) -> int:
            """Use a vocabulary ceiling when a truncated header omits the token array."""
            return probe._estimate_compute_buffer_bytes(
                n_ubatch = effective_ubatch,
                n_parallel = slots,
                per_device_tensor = per_device_tensor,
                vocab_ceiling = _ASSUMED_MAX_VOCAB,
            )

        if tensor_parallel:
            # mirrors _plan_tensor_parallel: per-device buffer and ctx growth on every device
            compute = devices * (
                _flat_buffer(True)
                + probe._compute_buffer_ctx_bytes(
                    ctx,
                    effective_ubatch,
                    cache_type_for_scratch,
                    n_parallel = slots,
                    swa_full = swa_full,
                )
            )
        else:
            # layer_split follows the loader: -ot, -ncmoe, --no-kv-offload disable pipeline parallelism.
            from core.inference.llama_cpp import _pipeline_parallel_disabled_by_args
            pipeline_parallel_off = _pipeline_parallel_disabled_by_args(
                llama_extra_args, n_layers = _probe_offload_layers(probe)
            )
            compute = (
                _flat_buffer(False)
                + (devices - 1) * probe._PIPELINE_PER_DEVICE_OVERHEAD_MIB * 1024 * 1024
                + devices
                * probe._compute_buffer_ctx_bytes(
                    ctx,
                    effective_ubatch,
                    cache_type_for_scratch,
                    layer_split = devices > 1 and not pipeline_parallel_off,
                    flash_attn = flash_attn,
                    n_parallel = slots,
                    swa_full = swa_full,
                )
            )
        if compute <= 0:
            # No embedding_length: floor at the loader flat reserve, charged once; it is an invented number with no basis to scale per device.
            compute = int(getattr(probe, "_TENSOR_PARALLEL_BUFFER_RESERVE_MIB", 0)) * 1024**2
        return _GgufRuntimeBytes(kv_bytes = int(kv), compute_bytes = int(compute), **_resolved)
    except Exception as e:
        logger.warning(f"Could not size GGUF KV cache for training guard: {e}")
        return _GGUF_RUNTIME_UNKNOWN


def _estimate_gguf_kv_gb(
    gguf_path: str,
    max_seq_length: int,
    llama_extra_args: Optional[list[str]] = None,
    n_parallel: int = 1,
    cache_type_kv: Optional[str] = None,
    tensor_parallel: bool = False,
    n_batch: Optional[int] = None,
    n_ubatch: Optional[int] = None,
    ctx_checkpoints: Optional[int] = None,
    n_devices: int = 1,
    is_diffusion: bool = False,
    model_identifier: Optional[str] = None,
    launch_required_ubatch: int = 0,
    shared_memory_pool: bool = True,
) -> float:
    """Checkpoints drop out only if shared_memory_pool is False (iGPU VRAM is host RAM); an unreadable header is 0 GB, never a refusal alone."""
    runtime = _gguf_runtime_bytes(
        gguf_path,
        max_seq_length,
        llama_extra_args,
        n_parallel,
        cache_type_kv,
        tensor_parallel,
        n_batch,
        n_ubatch,
        ctx_checkpoints = ctx_checkpoints,
        n_devices = n_devices,
        is_diffusion = is_diffusion,
        model_identifier = model_identifier,
        launch_required_ubatch = launch_required_ubatch,
        reserve_no_flash_respawn = True,
    )
    gpu_kv_bytes = (
        runtime.kv_bytes
        if shared_memory_pool
        else max(0, runtime.kv_bytes - runtime.kv_checkpoint_bytes)
    )
    return (gpu_kv_bytes + runtime.compute_bytes) / (1024**3)


def _remote_gguf_compute_reserve_gb(
    llama_extra_args: Optional[list[str]] = None,
    max_seq_length: int = 0,
    n_parallel: int = 1,
    n_batch: Optional[int] = None,
    n_ubatch: Optional[int] = None,
    n_devices: int = 1,
    tensor_parallel: bool = False,
    is_diffusion: bool = False,
    required_ubatch: int = 0,
) -> float:
    """Split out so a caller pricing something else, like a drafter, can hold compute reserve at zero."""
    from core.inference.llama_cpp import (
        _ASSUMED_MAX_ACTIVATION_WIDTH,
        _ASSUMED_MAX_VOCAB,
        _batch_ubatch_for_mmproj,
    )
    from core.inference.llama_server_args import parse_ctx_override

    n_batch, n_ubatch = _batch_ubatch_for_mmproj(
        0 if is_diffusion else required_ubatch,
        n_batch,
        n_ubatch,
        llama_extra_args,
    )

    try:
        ctx_override = parse_ctx_override(llama_extra_args) or 0
    except Exception:
        ctx_override = 0
    ctx = max(max_seq_length or 0, ctx_override)
    effective_ubatch = (
        None
        if is_diffusion
        else _extra_args_n_ubatch(
            llama_extra_args,
            n_ctx = ctx if ctx > 0 else None,
            # same floor raise the loader applies at launch
            n_batch = _emitted_n_batch(n_batch, n_parallel),
            n_ubatch = n_ubatch,
        )
    )
    if effective_ubatch is None and not is_diffusion:
        effective_ubatch = LlamaCppBackend._DEFAULT_N_UBATCH
    if effective_ubatch:
        # auto context: assume the native one fits at least a full micro-batch
        budget_ctx = ctx if ctx > 0 else effective_ubatch
        devices = max(1, int(n_devices))
        # Multi-device layer split materialises the KQ mask _CTX_COMPUTE_SPLIT_MULT times; with the header unread, -ot, -ncmoe, --no-kv-offload still register.
        from core.inference.llama_cpp import _pipeline_parallel_disabled_by_args

        split_mult = (
            LlamaCppBackend._CTX_COMPUTE_SPLIT_MULT
            if devices > 1
            and not tensor_parallel
            and not _pipeline_parallel_disabled_by_args(llama_extra_args, n_layers = None)
            else 1
        )
        mask_bytes = budget_ctx * effective_ubatch * 2 * devices * split_mult
        # Unknown dims: activation ceiling, output rows for max draft depth; tensor mode replicates.
        activation_bytes = _ASSUMED_MAX_ACTIVATION_WIDTH * effective_ubatch * 4
        output_rows = min(
            effective_ubatch,
            max(1, n_parallel) * (1 + LlamaCppBackend._UNKNOWN_SPEC_DRAFT_N_MAX),
        )
        try:
            if LlamaCppBackend.reserves_micro_batch_outputs():
                output_rows = effective_ubatch
        except Exception as _rows_exc:
            logger.debug("llama-server build probe failed: %s", _rows_exc)
        flat_bytes = (
            (activation_bytes + _ASSUMED_MAX_VOCAB * output_rows * 4)
            * LlamaCppBackend._COMPUTE_BUFFER_SAFETY
            * (devices if tensor_parallel else 1)
        )
        return (mask_bytes + flat_bytes) / (1024**3)
    return 0.0


def _admission_pool_shares_host_ram(
    *,
    is_vulkan_backend: bool,
    vulkan_gpu_memory: Optional[list] = None,
    requested_gpu_ids: Optional[list[int]] = None,
    gpu_ids_are_vulkan_ordinals: bool = False,
) -> bool:
    """Fails closed: an unreadable inventory, unmappable selection or any integrated GPU answers True."""
    try:
        from core.inference.llama_cpp import LlamaCppBackend

        if is_vulkan_backend:
            # total 0 means integrated. Narrow to the pin only if it is in Vulkan's own index space.
            rows = list(vulkan_gpu_memory or [])
            if gpu_ids_are_vulkan_ordinals and requested_gpu_ids:
                pinned = {int(i) for i in requested_gpu_ids}
                rows = [row for row in rows if int(row[0]) in pinned]
            return not rows or any(int(total) <= 0 for _idx, _free, total in rows)
        import torch

        if LlamaCppBackend._torch_is_rocm(torch):
            # Empty unified set means 'no APU' or 'could not read'; only the first is evidence.
            if not LlamaCppBackend._rocm_classification_answered():
                return True
            unified = LlamaCppBackend._rocm_unified_memory_gpu_ids()
        else:
            # Never probe Jetson/DGX Spark here: _integrated_cuda_gpu_ids pins ~700 MiB per card that training holds. Use cached answers only, else keep the charge.
            if not LlamaCppBackend._integrated_cuda_probe_is_free():
                return True
            unified = LlamaCppBackend._integrated_cuda_gpu_ids()
        if not unified:
            return False
        return not requested_gpu_ids or any(int(i) in unified for i in requested_gpu_ids)
    except Exception as e:  # noqa: BLE001 -- an unreadable device keeps the charge
        logger.debug("Could not classify the admission pool: %s", e)
        return True


def _estimate_gguf_required_gb(
    config: ModelConfig,
    hf_token: Optional[str] = None,
    max_seq_length: int = 0,
    llama_extra_args: Optional[list[str]] = None,
    speculative_type: Optional[str] = None,
    n_parallel: int = 1,
    cache_type_kv: Optional[str] = None,
    tensor_parallel: bool = False,
    n_batch: Optional[int] = None,
    n_ubatch: Optional[int] = None,
    ctx_checkpoints: Optional[int] = None,
    n_devices: int = 1,
    is_diffusion: bool = False,
    disable_vision: bool = False,
    # Skip the network listing of a --spec-draft-hf repo: the panel reprices on every settings change; the caller marks the total a floor.
    local_only: bool = False,
    # Only a caller that confirmed a discrete pool may drop the host-resident checkpoint share.
    shared_memory_pool: bool = True,
) -> Optional[float]:
    """Approximate GGUF VRAM (GB): quantized weights + companions, plus the KV
    cache for local files (unreadable pre-download for remote). None when nothing
    resolves so the caller default-denies."""
    try:
        from core.inference.llama_cpp import (
            _canonicalize_spec_mode,
            _dflash_drafter_breaks_on_images,
            _extra_args_device,
            _extra_args_draft_offloaded_to_cpu,
            _extra_args_mtp_draft_path,
            _extra_args_mtp_draft_source,
            _extra_args_requests_dflash,
            _extra_args_requests_dspark,
            _extra_args_set_spec_type,
            _mmproj_env_is_audio_only,
            _mtp_drafter_loads_standalone,
            extra_args_disable_mmproj,
        )

        _spec_mode = _canonicalize_spec_mode(speculative_type) or "auto"
        _extra_args_own_spec = _extra_args_set_spec_type(llama_extra_args)
        # --spec-type in extras skips mode branches, yet a drafter may still arrive unseen, so charge it.
        _extras_own_draft_path = _extra_args_mtp_draft_path(llama_extra_args, env = {})
        # Extras draft path wins (last-wins); charged as _extras_bytes, so don't charge the sidecar too.
        _extras_own_drafter = bool(_extras_own_draft_path)
        # -ngld 0 / --spec-draft-device cpu: no separate drafter in the VRAM budget.
        _draft_pinned_to_cpu = _extra_args_draft_offloaded_to_cpu(llama_extra_args, env = os.environ)
        _forced_dspark = bool(
            (_spec_mode == "dspark" or _extra_args_requests_dspark(llama_extra_args, env = {}))
            and not _extras_own_drafter
            and not _draft_pinned_to_cpu
        )
        # Auto loads any sidecar present, so size it too, or the guard admits loads 11 GB over estimate.
        _auto_dspark = _spec_mode == "auto" and not _extras_own_drafter and not _draft_pinned_to_cpu
        _dspark_capable = True
        if _forced_dspark or _auto_dspark:
            # Gate on the loader's draft-dspark probe; an unreadable probe keeps the sidecar counted.
            try:
                _dspark_capable = bool(
                    LlamaCppBackend.probe_server_capabilities().get("supports_dspark")
                )
            except Exception:
                pass
        dspark_requested = bool(
            _dspark_capable
            and (_forced_dspark or (_auto_dspark and getattr(config, "gguf_dspark_file", None)))
        )
        # DFlash sidecar (~1.5 GiB) is charged under Auto as well, since a training guard must count it.
        _forced_dflash = bool(
            (
                _extra_args_requests_dflash(llama_extra_args, env = {})
                or (_spec_mode == "dflash" and not _extra_args_own_spec)
            )
            and not _extras_own_drafter
            and not _draft_pinned_to_cpu
        )
        # Auto skips DFlash when extras own --spec-type or name their own drafter; the loader uses that one.
        _auto_dflash = (
            _spec_mode == "auto"
            and not _extra_args_own_spec
            and not _extras_own_drafter
            and not _draft_pinned_to_cpu
        )
        # Mirrors load_model's #11308 rule: Auto on tensor split runs a loadable MTP sidecar, not DFlash.
        if _auto_dflash:
            from core.inference.llama_server_args import _effective_tensor_parallel
            from utils.models.gguf_metadata import read_gguf_nextn_predict_layers

            _tp_mtp = getattr(config, "gguf_mtp_file", None)
            _tp_main = getattr(config, "gguf_file", None)
            if (
                _tp_mtp
                and _effective_tensor_parallel(llama_extra_args, tensor_parallel)
                and Path(_tp_mtp).is_file()
                and not (_tp_main and (read_gguf_nextn_predict_layers(str(_tp_main)) or 0) > 0)
                and _mtp_drafter_loads_standalone(str(_tp_mtp))
            ):
                try:
                    if LlamaCppBackend.probe_server_capabilities().get("mtp_token"):
                        _auto_dflash = False
                except Exception:
                    pass
        # Mirrors load_model's #13511 rule: Auto skips a NeoX DFlash drafter on an M-RoPE vision load.
        if _auto_dflash and not disable_vision and not extra_args_disable_mmproj(llama_extra_args):
            _vd_mmproj = _extra_args_device(llama_extra_args, {"--mmproj", "-mm"}) or getattr(
                config, "gguf_mmproj_file", None
            )
            if _vd_mmproj and Path(_vd_mmproj).is_file():
                _auto_dflash = not _dflash_drafter_breaks_on_images(
                    getattr(config, "gguf_file", None),
                    getattr(config, "gguf_dflash_file", None),
                    str(_vd_mmproj),
                )
        _dflash_capable = True
        if _forced_dflash or _auto_dflash:
            try:
                _dflash_capable = bool(
                    LlamaCppBackend.probe_server_capabilities().get("supports_dflash")
                )
            except Exception:
                pass
        # DSpark keeps first refusal under Auto, mirroring the loader.
        dflash_requested = bool(
            _dflash_capable
            and not dspark_requested
            and (_forced_dflash or (_auto_dflash and getattr(config, "gguf_dflash_file", None)))
        )
        # Forced DSpark on an unsupporting binary loads no drafter; Auto falls through to MTP.
        _charge_no_drafter = (
            _draft_pinned_to_cpu
            or _extras_own_drafter
            or (_forced_dspark and not _dspark_capable)
            or (_forced_dflash and not _dflash_capable)
            # off, ngram and ngram-simple emit no --model-draft unless extras own --spec-type, so no MTP sidecar is charged for them.
            or (_spec_mode in _SPEC_MODES_WITHOUT_A_DRAFTER and not _extra_args_own_spec)
        )

        def _same_file_key(p: str) -> str:
            # Identity by resolved path, so a symlinked or differently spelled copy still counts as one file.
            try:
                return os.path.realpath(p)
            except OSError:
                return str(p)

        total_bytes = 0
        # Only files already charged, so the extras drafter tells another sidecar from the one discovered.
        _sized_keys: set[str] = set()
        main = getattr(config, "gguf_file", None)
        if main and Path(main).is_file():
            total_bytes += LlamaCppBackend._get_gguf_size_bytes(str(main))
            _sized_keys.add(_same_file_key(str(main)))
        # Charge only the drafter the launch loads. Vision off still keeps an audio-only projector.
        _mmproj_override = _extra_args_device(llama_extra_args, {"--mmproj", "-mm"})
        _sized_attrs = ["gguf_mmproj_file"]
        # Whether the configured projector is opened by this launch; bound early for the inherited gate.
        _dv_opens_projector = True
        if extra_args_disable_mmproj(llama_extra_args):
            # llama_cpp.py skips the resolve, so nothing is downloaded; inherited paths are charged below.
            _dv_opens_projector = False
            _sized_attrs = []
        elif disable_vision:
            _dv_mmproj = _mmproj_override or getattr(config, "gguf_mmproj_file", None)
            _dv_opens_projector = bool(_dv_mmproj) and _projector_survives_vision_off(
                str(_dv_mmproj)
            )
            if not _dv_opens_projector:
                _sized_attrs = []
        # An extras --mmproj last-wins at the child, so charge it instead of the configured one.
        _mmproj_override_bytes = 0
        if _sized_attrs == ["gguf_mmproj_file"]:
            if _mmproj_override and Path(_mmproj_override).is_file():
                _sized_attrs = []
                _mmproj_override_bytes = LlamaCppBackend._get_gguf_size_bytes(_mmproj_override)
                _sized_keys.add(_same_file_key(_mmproj_override))
        if not _charge_no_drafter:
            if dspark_requested:
                _sized_attrs.append("gguf_dspark_file")
            elif dflash_requested:
                # Only when extras own --spec-type does llama-server open their drafter alone.
                _manual_draft = (
                    _extra_args_mtp_draft_path(llama_extra_args, env = {})
                    if _extra_args_own_spec
                    else None
                )
                _configured = getattr(config, "gguf_dflash_file", None)
                if not (
                    _manual_draft
                    and _configured
                    and _same_file_key(str(_manual_draft)) != _same_file_key(str(_configured))
                ):
                    _sized_attrs.append("gguf_dflash_file")
            else:
                # The launch drops a drafter it cannot open, so charging one would refuse
                # a load that fits.
                _mtp = getattr(config, "gguf_mtp_file", None)
                if not (
                    _mtp and Path(_mtp).is_file() and not _mtp_drafter_loads_standalone(str(_mtp))
                ):
                    _sized_attrs.append("gguf_mtp_file")

        for attr in _sized_attrs:
            f = getattr(config, attr, None)
            if f and Path(f).is_file():
                # Split-aware: discovery hands back shard 1, so stat() alone would size a split drafter at one shard and admit a load that evicts training.
                total_bytes += LlamaCppBackend._get_gguf_size_bytes(str(f))
                _sized_keys.add(_same_file_key(str(f)))
        # An EAGLE-3 drafter a Studio export paired with this GGUF (drafter.json): the
        # launch attaches it under Auto, so it is charged like the sidecars above.
        if main and not _charge_no_drafter and _spec_mode in ("auto", "eagle3"):
            try:
                from core.export.drafter_export import eagle3_sidecar_path
                _eagle3 = eagle3_sidecar_path(str(main))
            except Exception:
                _eagle3 = None
            # Like DSpark / DFlash: a binary without draft-eagle3 never opens it.
            if _eagle3:
                try:
                    if not LlamaCppBackend.probe_server_capabilities().get("supports_eagle3"):
                        _eagle3 = None
                except Exception:
                    _eagle3 = None
            if _eagle3 and _same_file_key(_eagle3) not in _sized_keys:
                total_bytes += LlamaCppBackend._get_gguf_size_bytes(_eagle3)
                _sized_keys.add(_same_file_key(_eagle3))

        # Extras --model-draft is charged once (may equal a discovered sidecar) and never decides the branch: it is no evidence of a local main weight.
        _extras_bytes = 0
        # Draft flags are last-wins, so track which flag carried the final value.
        _extras_draft, _extras_draft_is_remote = _extra_args_mtp_draft_source(
            llama_extra_args, env = {}
        )
        # A host-memory drafter competes for RAM, not VRAM.
        if _extra_args_draft_offloaded_to_cpu(llama_extra_args, env = os.environ):
            _extras_bytes = 0
        elif _extras_draft and Path(_extras_draft).is_file():
            if _same_file_key(str(_extras_draft)) not in _sized_keys:
                _extras_bytes = LlamaCppBackend._get_gguf_size_bytes(str(_extras_draft))
        elif _extras_draft and _extras_draft_is_remote and not local_only:
            _extras_bytes = _remote_drafter_repo_bytes(str(_extras_draft), hf_token = hf_token)
        # Inherited LLAMA_ARG_MMPROJ loads unless our --mmproj is on argv; --no-mmproj empties argv, not mmproj.path. Added to return, not total_bytes.
        _studio_mmproj_on_argv = bool(
            (_mmproj_override or getattr(config, "gguf_mmproj_file", None)) and _dv_opens_projector
        )
        _env_mmproj_bytes = 0
        _env_mmproj = (os.environ.get("LLAMA_ARG_MMPROJ") or "").strip()
        if (
            _env_mmproj
            and not _studio_mmproj_on_argv
            and (not disable_vision or _mmproj_env_is_audio_only(_env_mmproj))
            and Path(_env_mmproj).is_file()
            and _same_file_key(_env_mmproj) not in _sized_keys
        ):
            _env_mmproj_bytes = LlamaCppBackend._get_gguf_size_bytes(_env_mmproj)

        if total_bytes > 0:
            return (total_bytes + _mmproj_override_bytes + _extras_bytes + _env_mmproj_bytes) / (
                1024**3
            ) + _estimate_gguf_kv_gb(
                main,
                max_seq_length,
                llama_extra_args,
                n_parallel,
                cache_type_kv,
                tensor_parallel,
                n_batch,
                n_ubatch,
                ctx_checkpoints = ctx_checkpoints,
                n_devices = n_devices,
                is_diffusion = is_diffusion,
                model_identifier = getattr(config, "identifier", None),
                launch_required_ubatch = _launch_required_ubatch_for_config(
                    config, llama_extra_args, disable_vision
                ),
                shared_memory_pool = shared_memory_pool,
            )

        repo = getattr(config, "gguf_hf_repo", None)
        variant = getattr(config, "gguf_variant", None)
        if repo and variant:
            from utils.models.model_config import list_gguf_variants

            variants, has_vision = list_gguf_variants(repo, hf_token = hf_token)
            selected = next((v for v in variants if v.quant.lower() == variant.lower()), None)
            main_bytes = selected.size_bytes if selected is not None else None
            if main_bytes is None:
                return None
            _local_mmproj = getattr(config, "gguf_local_mmproj_file", None)
            _local_mmproj_bytes = 0
            # A --mmproj in the extras replaces it and is charged on its own.
            if (
                _local_mmproj
                and _mmproj_override is None
                and not extra_args_disable_mmproj(llama_extra_args)
            ):
                if not disable_vision or _projector_survives_vision_off(str(_local_mmproj)):
                    _local_mmproj_bytes = LlamaCppBackend._get_gguf_size_bytes(str(_local_mmproj))
            companions = _remote_gguf_companion_bytes(
                repo,
                hf_token = hf_token,
                # Charged regardless of the vision switch: only the file's metadata says if audio-only.
                include_mmproj = bool(has_vision) and _mmproj_override is None,
                # Remote: sidecar kind unknown until listing, so Auto sizes both (the absent one is 0).
                include_mtp = (
                    not _charge_no_drafter
                    and (_auto_dspark or not (dspark_requested or dflash_requested))
                ),
                include_dspark = (_dspark_capable and (_auto_dspark or dspark_requested)),
                include_dflash = (_dflash_capable and (_auto_dflash or dflash_requested)),
                # Weight size DFlash candidates are measured against, so refused oversize weights go uncharged.
                weight_bytes = int(main_bytes or 0),
                # Hand-added (#9286): invisible to the listing, still resident.
                local_mmproj_bytes = _local_mmproj_bytes,
                # Auto launches one drafter in a fixed order, so the listing settles which to charge.
                dspark_first = _auto_dspark,
            )
            # Plus caller --model-draft / --spec-draft-hf, which the repo listing cannot see but stays resident.
            total_gb = (main_bytes + companions + _mmproj_override_bytes + _extras_bytes) / (
                1024**3
            )
            total_gb += _remote_gguf_compute_reserve_gb(
                llama_extra_args = llama_extra_args,
                max_seq_length = max_seq_length,
                n_parallel = n_parallel,
                n_batch = n_batch,
                n_ubatch = n_ubatch,
                n_devices = n_devices,
                tensor_parallel = tensor_parallel,
                is_diffusion = is_diffusion,
                required_ubatch = _remote_required_ubatch(config, llama_extra_args, disable_vision),
            )
            return total_gb
        return None
    except Exception as e:
        logger.warning(f"Could not size GGUF model for training guard: {e}")
        return None


class _GgufMemoryBreakdown(NamedTuple):
    """What a prospective GGUF load would occupy, itemized for the Load-Model panel.

    ``weights_bytes`` is the files that become resident (weights plus whichever
    projector and drafter this launch opens) and is the one term that does not move
    with the settings above it.
    """

    weights_bytes: int
    kv_bytes: int
    compute_bytes: int
    # Separate drafter KV and rollback state, kept out of compute_bytes so each field names one thing.
    drafter_runtime_bytes: int
    # GPU share of drafter runtime: under MTP, target-side state follows the target cache.
    drafter_runtime_gpu_bytes: int
    # The vision encoder's buffers, about 0.4x the projector file on top of it.
    projector_runtime_bytes: int
    # Drafter charged but its cache unsized: --spec-draft-hf names a repo whose header is not on disk.
    drafter_kv_unsized: bool
    # A --lora or --control-vector file could not be stat'd, so its bytes are missing from the total.
    adapters_unsized: bool
    # Weights + KV + compute, wherever they sit: GPU, host RAM, or a unified pool.
    total_bytes: int
    # The part that lands on the GPU under the requested offload.
    gpu_bytes: int
    kv_estimable: bool
    kv_on_gpu: bool
    n_ctx: int
    cache_type_kv: Optional[str]
    n_parallel: int
    layer_count: Optional[int]
    gpu_layers: Optional[int]
    # Host-resident checkpoint share of kv_bytes. Keep last for positional callers.
    kv_checkpoint_bytes: int = 0
    lookup_table_bytes: int = 0
    lookup_table_on_disk: bool = False


def _gguf_offloaded_layer_fraction(
    gpu_memory_mode: Optional[str],
    gpu_layers: Optional[int],
    layer_count: Optional[int],
    extras: Optional[list[str]] = None,
    *,
    device_pin_governs: bool = False,
) -> float:
    """Share of weights kept on GPU in [0,1]: Auto 1.0; Manual --gpu-layers over block_count+1; an extras -ngl wins; --n-cpu-moe not modelled, reads high."""
    from core.inference.llama_cpp import _device_selection_is_cpu
    from core.inference.llama_server_args import parse_gpu_layers_override

    # A --device naming no GPU beats every layer count; same predicate as the loader.
    if not device_pin_governs and (
        _device_selection_is_cpu(extras, os.environ) or _estimate_host_has_no_gpu()
    ):
        return 0.0

    try:
        override = parse_gpu_layers_override(extras)
    except ValueError:
        # Malformed value: llama-server names it better than a guess here would.
        override = None
    if override is not None:
        gpu_layers = override
    elif gpu_memory_mode != "manual":
        # Auto emits no -ngl, so an inherited LLAMA_ARG_N_GPU_LAYERS fixes layers and fit.cpp won't override.
        from core.inference.llama_cpp import _env_fixes_gpu_layers
        if not _env_fixes_gpu_layers(os.environ):
            return 1.0
        try:
            gpu_layers = int(str(os.environ.get("LLAMA_ARG_N_GPU_LAYERS", "")).strip())
        except ValueError:
            # llama.cpp's std::stoi would throw and the child never starts.
            return 1.0
    if gpu_layers is None or gpu_layers < 0:
        return 1.0
    if gpu_layers == 0:
        # Before the layer count: zero needs none, and an unreadable header must not mean 1.0 here.
        return 0.0
    if not layer_count or layer_count <= 0:
        # No dims to scale against; 1.0 keeps it consistent with Auto.
        return 1.0
    return max(0.0, min(1.0, gpu_layers / float(layer_count + 1)))


def _probe_backend():
    """Fall back only for an unsupported keyword; the bare constructor reaps llama-server processes."""
    import inspect
    try:
        return LlamaCppBackend(manages_processes = False)
    except TypeError:
        try:
            inspect.signature(LlamaCppBackend).bind(manages_processes = False)
        except (TypeError, ValueError):
            # Keyword truly unsupported, or no introspectable signature: fall back to today's behaviour.
            return LlamaCppBackend()
        # It bound fine, so the fault came from the body. Let it surface.
        raise


def _manual_keeps_tensor_split(
    gpu_memory_mode: Optional[str],
    gpu_layers: Optional[int],
    extras: Optional[list[str]] = None,
) -> bool:
    """Manual keeps tensor split unless gpu_layers is 0 (CPU-only mask aborts the server) or Auto (--fit is incompatible); an extras -ngl overrides."""
    if gpu_memory_mode != "manual":
        return True
    from core.inference.llama_server_args import parse_gpu_layers_override

    try:
        override = parse_gpu_layers_override(extras)
    except ValueError:
        # Malformed override: ignored like _gguf_offloaded_layer_fraction; llama-server names it better.
        override = None
    if override is not None:
        gpu_layers = override
    return gpu_layers is not None and gpu_layers >= 1


# Three answers: ONLINE resolution must tell 'present' from 'could not tell'.
_ESTIMATE_DISK_PRESENT = "present"
_ESTIMATE_DISK_ABSENT = "absent"
_ESTIMATE_DISK_UNKNOWN = "unknown"


def _estimate_disk_residency(model_identifier: str) -> str:
    """Keeps unknown apart from absent; the route must never answer unknown with a Hub round trip."""
    try:
        from utils.paths import is_local_path
    except Exception:
        return _ESTIMATE_DISK_UNKNOWN
    if not model_identifier or not model_identifier.strip():
        return _ESTIMATE_DISK_UNKNOWN
    identifier = model_identifier.strip()
    try:
        if is_local_path(identifier):
            return _ESTIMATE_DISK_PRESENT
    except Exception:
        return _ESTIMATE_DISK_UNKNOWN

    # from_identifier prefixes a bare name, so ask about the id it will actually use.
    candidates = [identifier]
    if "/" not in identifier:
        candidates.append(f"unsloth/{identifier}")
    try:
        from utils.models.model_config import _iter_hf_cache_snapshots
        roots = _estimate_hf_cache_roots()
    except Exception:
        return _ESTIMATE_DISK_UNKNOWN
    if not roots:
        return _ESTIMATE_DISK_UNKNOWN
    try:
        for root in roots:
            for candidate in candidates:
                for _snapshot in _iter_hf_cache_snapshots(candidate, cache_dir = root):
                    return _ESTIMATE_DISK_PRESENT
    except Exception:
        return _ESTIMATE_DISK_UNKNOWN
    return _ESTIMATE_DISK_ABSENT


def _estimate_target_is_on_this_disk(model_identifier: str) -> bool:
    """Remote repos count only if cached in any scanned HF root, legacy included; errors fail open, but never by reaching the network."""
    return _estimate_disk_residency(model_identifier) != _ESTIMATE_DISK_ABSENT


def _estimate_hf_cache_roots() -> list:
    """Falls back to two known roots, not [], since an empty list would silently disable the cache check."""
    try:
        from hub.utils.hf_cache_state import hf_cache_roots
        roots = [Path(r) for r in hf_cache_roots()]
        if roots:
            return roots
    except Exception:
        pass

    roots = []
    seen = set()

    def _add(value) -> None:
        if not value:
            return
        try:
            path = Path(value)
            key = str(path.resolve())
        except OSError:
            return
        if key not in seen and path.is_dir():
            seen.add(key)
            roots.append(path)

    try:
        from utils.hf_cache_settings import known_hf_hub_caches
        for configured in known_hf_hub_caches():
            _add(configured)
    except Exception:
        pass
    try:
        from huggingface_hub import constants as _hf_constants
        _add(getattr(_hf_constants, "HF_HUB_CACHE", None))
    except Exception:
        pass
    return roots


def _estimate_token_fingerprint(hf_token: Optional[str]) -> str:
    """Hashes the token so the credential never sits verbatim in a cache key."""
    if not hf_token:
        return ""
    return _hashlib.sha256(hf_token.encode("utf-8")).hexdigest()[:16]


# Keyed on what decides which files open, not ctx/cache type, so sliders never re-list a repo.
_ESTIMATE_FILES_TTL_SECONDS = 30.0
_ESTIMATE_FILES_CACHE_MAX = 16
_estimate_files_cache: "dict[tuple, tuple[float, Optional[float]]]" = {}
# Held only across evict-and-insert, never across a header walk or resolution.
_ESTIMATE_CACHE_LOCK = threading.Lock()
# Distinct from None: None is 'unsizable', this is 'not_downloaded'.
_ESTIMATE_NOT_ON_DISK = object()


def _localized_estimate_config(config: ModelConfig, gguf_path: str) -> ModelConfig:
    """Config unchanged if gguf_file is on disk; else a copy with cached weights, no network call. Copied, never mutated: the original lives in a TTL cache."""
    main = getattr(config, "gguf_file", None)
    if main and Path(main).is_file():
        return config
    from utils.models.model_config import (
        _local_gguf_companion_search_root,
        detect_dflash_file,
        detect_dspark_file,
        detect_mmproj_file,
        detect_mtp_file,
    )

    local = replace(config, gguf_file = gguf_path)
    # Use the load path helper, not the weight parent: quant-subdir layouts keep projector and drafter at the snapshot root, else silently dropped.
    search_root = _local_gguf_companion_search_root(gguf_path, gguf_path)
    try:
        if getattr(local, "is_vision", False) and not local.gguf_mmproj_file:
            # A hand-added one may sit above the snapshot, past this search root (#9286).
            local.gguf_mmproj_file = detect_mmproj_file(gguf_path, search_root) or getattr(
                local, "gguf_local_mmproj_file", None
            )
        if not local.gguf_mtp_file:
            local.gguf_mtp_file = detect_mtp_file(gguf_path, search_root)
        if not local.gguf_dspark_file:
            local.gguf_dspark_file = detect_dspark_file(gguf_path, search_root)
        if not local.gguf_dflash_file:
            local.gguf_dflash_file = detect_dflash_file(gguf_path, search_root)
    except Exception as exc:
        # An uncounted sidecar is a smaller error than no estimate at all.
        logger.debug("Companion detection failed for the memory estimate: %s", exc)
    return local


def _gguf_resident_file_gb(
    config: ModelConfig,
    *,
    hf_token: Optional[str] = None,
    llama_extra_args: Optional[list[str]] = None,
    speculative_type: Optional[str] = None,
    disable_vision: bool = False,
    local_only: bool = False,
    tensor_parallel: bool = False,
) -> Optional[float]:
    """Files-only part of _estimate_gguf_required_gb, minus its context term, so the two cannot drift."""
    main = getattr(config, "gguf_file", None)
    local_arm = bool(main and Path(main).is_file())
    key = (
        getattr(config, "identifier", None),
        getattr(config, "gguf_variant", None),
        str(main or ""),
        bool(disable_vision),
        speculative_type or "",
        tuple(llama_extra_args or ()),
        # A gated repo resolves per token, so entries must not cross subjects.
        _estimate_token_fingerprint(hf_token),
    )
    # In the key: a local-only answer served to the admission guard would drop a
    # remote drafter it must charge for.
    key = (*key, local_only, bool(tensor_parallel))
    now = time.monotonic()
    hit = _estimate_files_cache.get(key)
    if hit is not None and now - hit[0] < _ESTIMATE_FILES_TTL_SECONDS:
        return hit[1]

    priced = dict(
        llama_extra_args = llama_extra_args,
        speculative_type = speculative_type,
        disable_vision = disable_vision,
        hf_token = hf_token,
        local_only = local_only,
        tensor_parallel = tensor_parallel,
    )
    required_gb = _estimate_gguf_required_gb(config, max_seq_length = 0, **priced)
    if required_gb is None:
        return None  # deliberately not cached: usually a download still in flight
    if local_arm:
        # Same identifier as the required-GB arm, or the subtraction stops pairing.
        context_term_gb = _estimate_gguf_kv_gb(
            str(main),
            0,
            llama_extra_args,
            model_identifier = getattr(config, "identifier", None),
            # Subtract the same runtime term added above.
            launch_required_ubatch = _launch_required_ubatch_for_config(
                config, llama_extra_args, disable_vision
            ),
        )
    else:
        context_term_gb = _remote_gguf_compute_reserve_gb(
            llama_extra_args = llama_extra_args,
            max_seq_length = 0,
            required_ubatch = _remote_required_ubatch(config, llama_extra_args, disable_vision),
        )
    files_gb = max(0.0, required_gb - context_term_gb)
    # Lock: route runs in to_thread workers; concurrent min()/pop would 500 a slider drag.
    with _ESTIMATE_CACHE_LOCK:
        if len(_estimate_files_cache) >= _ESTIMATE_FILES_CACHE_MAX:
            oldest = min(_estimate_files_cache, key = lambda k: _estimate_files_cache[k][0])
            _estimate_files_cache.pop(oldest, None)
        # Stamp now, not at `now`, so a slow header walk is not inserted pre-expired.
        _estimate_files_cache[key] = (time.monotonic(), files_gb)
    return files_gb


# Both flags are last-wins, so appending overrides earlier args and the env fallback.
_DRAFT_FORCE_GPU_ARGS = ("--spec-draft-ngl", "999", "--spec-draft-device", "gpu")
_DRAFT_FORCE_CPU_ARGS = ("--spec-draft-ngl", "0")


def _charged_drafter_path(
    config: ModelConfig,
    drafter_bytes: int,
    *,
    extras: Optional[list[str]] = None,
) -> Optional[tuple[str, str]]:
    """Returns (path, kind) of the drafter charged, matched by byte size so it cannot pick another sidecar; an extras --model-draft is taken first, unmatched."""
    if drafter_bytes <= 0:
        return None
    from core.inference.llama_cpp import _child_spec_env, _extra_args_mtp_draft_path

    named = _extra_args_mtp_draft_path(extras, env = _child_spec_env(extras)) if extras else None
    if named and Path(named).is_file():
        return str(named), "extras"
    for attr, kind in (
        ("gguf_dspark_file", "dspark"),
        ("gguf_dflash_file", "dflash"),
        ("gguf_mtp_file", "mtp"),
    ):
        candidate = getattr(config, attr, None)
        if not candidate or not Path(candidate).is_file():
            continue
        if LlamaCppBackend._get_gguf_size_bytes(str(candidate)) == drafter_bytes:
            return str(candidate), kind
    return None


def _estimate_host_has_no_gpu() -> bool:
    """Only a probe that ran and found no devices counts; a zero CUDA count is not proof on Vulkan hosts."""
    devices = _cached_inference_devices()
    return devices is not None and len(devices) == 0


def _cached_inference_devices() -> Optional[list[tuple[int, int, int]]]:
    """Reads the snapshot /api/system filled, never refreshing it: the Vulkan probe runs a subprocess."""
    try:
        cached = getattr(sys.modules.get("main"), "_system_gpu_cache", None)
        if not cached:
            return None
        _, (_, inference_gpu) = cached
        devices = (inference_gpu or {}).get("devices") or []
        # NOT `or None`: empty list = no GPU found, None = snapshot never filled.
        return [(int(device.get("index", i)), 0, 0) for i, device in enumerate(devices)]
    except Exception:
        return None


def _dedicated_gpu_bytes(selected: Optional[list[int]] = None) -> int:
    """The size of the cards in the snapshot (of ``selected``, when a load names them); 0 when unknown."""
    try:
        cached = getattr(sys.modules.get("main"), "_system_gpu_cache", None)
        _, (_, inference_gpu) = cached
        devices = (inference_gpu or {}).get("devices") or []
        return sum(
            int(float(device.get("vram_total_gb") or device.get("memory_total_gb") or 0) * 1024**3)
            for i, device in enumerate(devices)
            if not selected or int(device.get("index", i)) in selected
        )
    except Exception:
        return 0


def _fitter_moves_experts(
    gguf_path: str,
    gpu_bytes: int,
    llama_extra_args: Optional[list[str]],
    selected_gpu_ids: Optional[list[int]] = None,
) -> bool:
    """Under automatic placement ``--fit`` keeps a mixture-of-experts model's layers on the card and its
    experts in RAM when the whole does not fit. Ganjalf: a 36 GB model that runs at 30 tok/s with 3 GB on
    an 8 GB card was shown as "exceeds GPU memory, loading may still fail"."""
    from core.inference.llama_server_args import fit_is_effectively_on
    from utils.models.gguf_metadata import read_gguf_staged_dims

    room = _dedicated_gpu_bytes(selected_gpu_ids)
    if not room or gpu_bytes <= room:
        return False
    try:
        if not fit_is_effectively_on(["--fit", "on", *(llama_extra_args or [])], os.environ):
            return False
        return bool((read_gguf_staged_dims(gguf_path) or {}).get("moe_layer_count"))
    except Exception:
        return False


def _tensor_split_possible(requested_gpu_ids: Optional[list[int]]) -> bool:
    """Tensor split needs two usable GPUs, since load_model falls back to a layer split below that."""
    if requested_gpu_ids:
        return len(requested_gpu_ids) >= 2
    try:
        if LlamaCppBackend._is_vulkan_backend():
            devices = _cached_inference_devices()
            return len(devices) >= 2 if devices is not None else True
    except Exception:
        pass
    try:
        return LlamaCppBackend._effective_gpu_count(None) >= 2
    except Exception:
        return True


def _charged_projector_bytes(
    config: ModelConfig, extras: Optional[list[str]], disable_vision: bool
) -> int:
    """Projector the launch opens, or 0; an inherited LLAMA_ARG_MMPROJ loads even through --no-mmproj; under the vision switch only audio-only survives."""
    from core.inference.llama_cpp import (
        _extra_args_device,
        _mmproj_env_is_audio_only,
        extra_args_disable_mmproj,
    )

    # An extras --mmproj last-wins, so the child opens the user's projector.
    override = _extra_args_device(extras, {"--mmproj", "-mm"})
    if override and Path(override).is_file() and not extra_args_disable_mmproj(extras):
        if not disable_vision:
            return LlamaCppBackend._get_gguf_size_bytes(override)
        try:
            from utils.models.gguf_metadata import mmproj_accepts_image
            if not mmproj_accepts_image(override):
                return LlamaCppBackend._get_gguf_size_bytes(override)
        except Exception:
            pass
        # Unreadable under the vision switch reads as image-capable, hence dropped, as the loader does.
        return 0

    studio_mmproj = getattr(config, "gguf_mmproj_file", None)
    on_argv = bool(studio_mmproj) and not extra_args_disable_mmproj(extras)
    if on_argv and disable_vision:
        try:
            from utils.models.gguf_metadata import mmproj_accepts_image
            on_argv = not mmproj_accepts_image(str(studio_mmproj))
        except Exception:
            on_argv = False
    if on_argv and Path(str(studio_mmproj)).is_file():
        return LlamaCppBackend._get_gguf_size_bytes(str(studio_mmproj))
    if on_argv:
        return 0
    inherited = (os.environ.get("LLAMA_ARG_MMPROJ") or "").strip()
    if (
        inherited
        and (not disable_vision or _mmproj_env_is_audio_only(inherited))
        and Path(inherited).is_file()
    ):
        return LlamaCppBackend._get_gguf_size_bytes(inherited)
    return 0


def _inherited_drafter_bytes(extras: Optional[list[str]]) -> int:
    """Sizes a drafter inherited only via LLAMA_ARG_SPEC_DRAFT_MODEL; the files term reads an empty env."""
    from core.inference.llama_cpp import _child_spec_env, _extra_args_mtp_draft_path

    if _extra_args_mtp_draft_path(extras, env = {}):
        return 0
    inherited = _extra_args_mtp_draft_path(extras, env = _child_spec_env(extras))
    if not inherited or not Path(str(inherited)).is_file():
        return 0
    try:
        return LlamaCppBackend._get_gguf_size_bytes(str(inherited))
    except Exception:
        return 0


def _inherited_remote_files_unsized(extras: Optional[list[str]], disable_vision: bool) -> bool:
    """True if the inherited env names a remote drafter (LLAMA_ARG_SPEC_DRAFT_HF_REPO or LLAMA_ARG_HFD_REPO) or projector (LLAMA_ARG_MMPROJ_URL); total is a floor."""
    from core.inference.llama_cpp import _child_spec_env

    spec_env = _child_spec_env(extras)
    for key in ("LLAMA_ARG_SPEC_DRAFT_HF_REPO", "LLAMA_ARG_HFD_REPO"):
        if (spec_env.get(key) or "").strip():
            return True
    if not disable_vision and (os.environ.get("LLAMA_ARG_MMPROJ_URL") or "").strip():
        return True
    return False


def _build_default_spec_draft_n_max(extras: Optional[list[str]] = None) -> int:
    """Default draft depth: inherited LLAMA_ARG_SPEC_* depth wins first, then the build default; never probed, so unprobed assumes the deepest llama.cpp shipped."""
    from core.inference.llama_cpp import _child_spec_env, _is_positive_int

    spec_env = _child_spec_env(extras)
    inherited = next(
        (
            value
            for value in (
                spec_env.get("LLAMA_ARG_SPEC_DRAFT_N_MAX"),
                spec_env.get("LLAMA_ARG_DRAFT_MAX"),
            )
            if _is_positive_int(value)
        ),
        None,
    )
    if inherited is not None:
        return int(str(inherited).strip())
    try:
        binary = LlamaCppBackend._exec_path_for_launch(LlamaCppBackend._find_llama_server_binary())
        stat = os.stat(str(binary))
        caps = LlamaCppBackend._capability_cache.get((str(binary), stat.st_mtime_ns, stat.st_size))
        default = (caps or {}).get("spec_draft_n_max_default")
        return int(default) if default else LlamaCppBackend._UNKNOWN_SPEC_DRAFT_N_MAX
    except Exception:
        return LlamaCppBackend._UNKNOWN_SPEC_DRAFT_N_MAX


def _estimate_spec_mode_terms(
    drafter_kind: str,
    extras: list[str],
    studio_emits_mtp: bool = False,
) -> tuple[bool, bool]:
    """Only true MTP duplicates the target context; a bare --model-draft does not own the mode."""
    from core.inference.llama_cpp import (
        _accumulated_spec_types,
        _child_spec_env,
        _extra_args_set_spec_type,
        _TARGET_ROLLBACK_SPEC_TYPES,
    )

    # Child env: scrubbed of LLAMA_ARG_SPEC_* unless extras own the spec block.
    spec_types = _accumulated_spec_types(extras, env = _child_spec_env(extras))
    if spec_types:
        return (
            bool(spec_types & {"mtp", "draft-mtp"}),
            bool(spec_types & _TARGET_ROLLBACK_SPEC_TYPES),
        )
    if drafter_kind == "extras" and _extra_args_set_spec_type(extras):
        # A --spec-type whose value named no flavour we recognise. Theirs either way.
        return False, False
    if drafter_kind == "extras":
        # Studio still emits the mode; only the file came from the extras.
        return (studio_emits_mtp, True) if studio_emits_mtp else (False, False)
    return drafter_kind == "mtp", True


def _estimate_draft_n_max(
    config: ModelConfig, drafter_path: str, *, requested: Optional[int], extras: list[str]
) -> int:
    """A blank draft depth means the launch default, not zero (zero drops the rollback allocation); an explicit 0 is honored as a request to draft nothing."""
    from core.inference.llama_cpp import _extra_args_set_spec_type, _extra_args_spec_draft_n_max

    depth = _extra_args_spec_draft_n_max(extras)
    if depth is None and _extra_args_set_spec_type(extras):
        # No depth emitted here, so the child uses the build default.
        depth = _build_default_spec_draft_n_max(extras)
    if depth is None:
        depth = requested
    if depth is not None:
        return max(0, int(depth))
    dspark = getattr(config, "gguf_dspark_file", None)
    if dspark and str(dspark) == drafter_path:
        return 3
    try:
        gpus = LlamaCppBackend._effective_gpu_count() > 0
    except Exception:
        gpus = False
    return 2 if gpus else 3


def _embedded_mtp_engages(probe, config, speculative_type, extras) -> bool:
    """Mirrors each no-MTP outcome of _build_speculative_flags; an embedded head has no file to weigh."""
    if not getattr(probe, "_nextn_predict_layers", None):
        return False
    from core.inference.llama_cpp import (
        _MTP_MIN_SIZE_B,
        _canonicalize_spec_mode,
        _extra_args_set_spec_type,
        _extract_model_size_b,
        _mla_mtp_auto_enabled,
    )

    if _extra_args_set_spec_type(extras):
        # --spec-type draft-mtp in extras engages an embedded NextN head.
        from core.inference.llama_cpp import _accumulated_spec_types, _child_spec_env
        return bool(
            _accumulated_spec_types(extras, env = _child_spec_env(extras)) & {"mtp", "draft-mtp"}
        )
    mode = _canonicalize_spec_mode(speculative_type) or "auto"
    if mode not in ("auto", "mtp", "mtp+ngram"):
        return False
    # No mtp_token: build cannot run MTP, even when forced. Drop the term only if the probe ran.
    try:
        caps = LlamaCppBackend.probe_server_capabilities()
        if caps.get("found") and not caps.get("mtp_token"):
            return False
    except Exception as exc:
        logger.debug("MTP capability probe failed while pricing the draft head: %s", exc)

    if mode != "auto":
        # Remaining drops are Auto-only; an explicit request is charged as asked.
        return True
    size_b = _extract_model_size_b(getattr(config, "identifier", None))
    if size_b is not None and size_b < _MTP_MIN_SIZE_B:
        return False
    if getattr(probe, "_kv_lora_rank", None) is not None and not _mla_mtp_auto_enabled():
        return False
    return True


def _tensor_latches_allow_a_split(
    gguf_path: str,
    config: ModelConfig,
    cache_type_kv: Optional[str],
    llama_extra_args: Optional[list[str]],
) -> bool:
    """Checks the in-process latches that silently turn a tensor split into a layer split; fails open."""
    from core.inference.llama_cpp import _planned_main_cache_types
    try:
        binary = LlamaCppBackend._find_llama_server_binary()
        if not binary:
            return True
        pair = _planned_main_cache_types(cache_type_kv, llama_extra_args)
        model = getattr(config, "identifier", None) or gguf_path
        if LlamaCppBackend._tensor_quant_kv_unsupported_binary(binary, pair):
            return False
        return not LlamaCppBackend._tensor_split_aborts(binary, model, pair)
    except Exception as exc:
        logger.debug("Tensor-split latch lookup failed while pricing: %s", exc)
        return True


def _gguf_memory_breakdown(
    config: ModelConfig,
    gguf_path: str,
    *,
    hf_token: Optional[str] = None,
    n_ctx: int = 0,
    llama_extra_args: Optional[list[str]] = None,
    speculative_type: Optional[str] = None,
    n_parallel: int = 1,
    cache_type_kv: Optional[str] = None,
    tensor_parallel: bool = False,
    n_batch: Optional[int] = None,
    n_ubatch: Optional[int] = None,
    ctx_checkpoints: Optional[int] = None,
    n_devices: int = 1,
    is_diffusion: bool = False,
    disable_vision: bool = False,
    gpu_memory_mode: Optional[str] = None,
    gpu_layers: Optional[int] = None,
    spec_draft_n_max: Optional[int] = None,
    spec_draft_cache_type: Optional[str] = None,
    tensor_split_possible: bool = True,
    # A GPU pin owns placement: load_model strips device flags and env before launch.
    device_pin_governs: bool = False,
    selected_gpu_ids: Optional[list[int]] = None,
) -> Optional[_GgufMemoryBreakdown]:
    """None if nothing sizes. Files are cached; the KV and compute buffers are re-derived per call."""
    from core.inference.llama_server_args import (
        _effective_tensor_parallel,
        parse_gpu_layers_override,
        strip_shadowing_flags,
    )

    # Manual: /load folds the last -ngl into the field and strips raw flags; price that list.
    if gpu_memory_mode == "manual" and llama_extra_args:
        try:
            _manual_ngl = parse_gpu_layers_override(llama_extra_args)
        except ValueError:
            _manual_ngl = None
        if _manual_ngl is not None:
            gpu_layers = _manual_ngl
        llama_extra_args = strip_shadowing_flags(
            llama_extra_args,
            strip_context = False,
            strip_cache = False,
            strip_spec = False,
            strip_template = False,
            strip_split_mode = False,
            # _should_strip_tensor_split's rule, from the same two values it reads.
            strip_tensor_split = gpu_layers is not None and gpu_layers >= 0,
            strip_offload = True,
        )

    # Extras --split-mode last-wins; inherited LLAMA_ARG_SPLIT_MODE can enable tensor.
    tensor_parallel = (
        _effective_tensor_parallel(llama_extra_args, tensor_parallel)
        and tensor_split_possible
        # Latches that force a layer split: a build refusing quantized KV under tensor, or a session abort.
        and _tensor_latches_allow_a_split(gguf_path, config, cache_type_kv, llama_extra_args)
        # Extras already lack -ngl and the count carries it, so the inner override lookup is a no-op.
        and _manual_keeps_tensor_split(gpu_memory_mode, gpu_layers, llama_extra_args)
    )
    runtime = _gguf_runtime_bytes(
        gguf_path,
        n_ctx,
        llama_extra_args = llama_extra_args,
        n_parallel = n_parallel,
        cache_type_kv = cache_type_kv,
        tensor_parallel = tensor_parallel,
        n_batch = n_batch,
        n_ubatch = n_ubatch,
        ctx_checkpoints = ctx_checkpoints,
        n_devices = n_devices,
        is_diffusion = is_diffusion,
        # Panel prices the launch: a smaller -c in extras is what the user gets.
        ctx_last_wins = True,
        # Embedding models are recognised from the identifier, so pass the same one /load does.
        model_identifier = getattr(config, "identifier", None),
        launch_required_ubatch = _launch_required_ubatch_for_config(
            config, llama_extra_args, disable_vision
        ),
    )
    files_gb = _gguf_resident_file_gb(
        config,
        hf_token = hf_token,
        llama_extra_args = llama_extra_args,
        speculative_type = speculative_type,
        disable_vision = disable_vision,
        # No Hub listing per slider change: --spec-draft-hf left uncharged and marked below.
        local_only = True,
        tensor_parallel = tensor_parallel,
    )
    if files_gb is None:
        return None
    from core.inference.llama_cpp import (
        _canonicalize_spec_mode,
        _device_selection_is_cpu,
        _extra_args_draft_cache_types,
        _extra_args_draft_offloaded_to_cpu,
        _extra_args_mtp_draft_source,
        _kv_offload_from_args,
        _resolved_mmproj_offload,
    )

    gpu_files_bytes = int(round(files_gb * (1024**3)))
    extras = list(llama_extra_args or ())
    # --lora/--control-vector adapters are resident (not mmapped) and scale with layer fraction.
    from core.inference.llama_cpp import _sidecar_adapter_bytes

    adapter_bytes = _sidecar_adapter_bytes(extras)
    # None means engaged but unsized; show a floor with the marker.
    adapters_unsized = adapter_bytes is None
    adapter_bytes = adapter_bytes or 0
    files_probe = dict(
        hf_token = hf_token,
        speculative_type = speculative_type,
        disable_vision = disable_vision,
        local_only = True,
        tensor_parallel = tensor_parallel,
    )

    def _files_bytes_with(extra: tuple[str, ...]) -> Optional[int]:
        gb = _gguf_resident_file_gb(config, llama_extra_args = extras + list(extra), **files_probe)
        return None if gb is None else int(round(gb * (1024**3)))

    # CPU-pinned drafter bytes belong in the host total. Bound before the branch (UnboundLocalError).
    host_drafter_bytes = 0
    gpu_drafter_bytes = 0
    if _extra_args_draft_offloaded_to_cpu(extras):
        unpinned = _files_bytes_with(_DRAFT_FORCE_GPU_ARGS)
        if unpinned is not None and unpinned > gpu_files_bytes:
            host_drafter_bytes = unpinned - gpu_files_bytes
    else:
        no_drafter = _files_bytes_with(_DRAFT_FORCE_CPU_ARGS)
        if no_drafter is not None:
            gpu_drafter_bytes = max(0, gpu_files_bytes - no_drafter)
    if not (host_drafter_bytes or gpu_drafter_bytes):
        # Child inherits LLAMA_ARG_SPEC_DRAFT_MODEL once extras own --spec-type.
        inherited = _inherited_drafter_bytes(extras)
        if inherited:
            if _extra_args_draft_offloaded_to_cpu(extras):
                host_drafter_bytes = inherited
            else:
                gpu_drafter_bytes = inherited
                gpu_files_bytes += inherited
    weights_bytes = gpu_files_bytes + host_drafter_bytes + adapter_bytes

    # Drafter KV and rollback state, priced wherever the drafter lives.
    drafter_runtime_bytes = 0
    # Allocated in the target's context, so it stays with the target when placed apart.
    target_spec_bytes = 0
    # The verification output rows in that reserve: target compute, not target KV.
    target_verify_bytes = 0
    drafter_on_gpu = host_drafter_bytes == 0
    charged_drafter = _charged_drafter_path(
        config, host_drafter_bytes or gpu_drafter_bytes, extras = extras
    )
    # Embedded NextN head has no file but still allocates draft KV; safe to price unconditionally.
    probe = _probe_backend()
    probe._read_gguf_metadata(gguf_path)
    embedded_mtp = bool(
        not charged_drafter and _embedded_mtp_engages(probe, config, speculative_type, extras)
    )
    # Not re-placed by draft-only pins: an embedded head keeps the target's placement.
    if charged_drafter or embedded_mtp:
        drafter_path, drafter_kind = charged_drafter or (None, "mtp")
        # Ask extras alone, then env alone, to get launch precedence: extras > field > env.
        draft_k, draft_v = _extra_args_draft_cache_types(extras, env = {})
        env_draft_k, env_draft_v = _extra_args_draft_cache_types([], env = os.environ)
        # The field reaches argv only on builds with the flag; drop it only if the probe ran.
        _managed_draft_cache = True
        try:
            _dc_caps = LlamaCppBackend.probe_server_capabilities()
            # BOTH: the launcher emits the pair or neither.
            if _dc_caps.get("found") and not (
                _dc_caps.get("spec_draft_cache_k_flag") and _dc_caps.get("spec_draft_cache_v_flag")
            ):
                _managed_draft_cache = False
        except Exception as _dc_exc:
            logger.debug("draft cache-type capability probe failed: %s", _dc_exc)
        _field_draft_cache = spec_draft_cache_type if _managed_draft_cache else None
        draft_n_max = _estimate_draft_n_max(
            config, drafter_path, requested = spec_draft_n_max, extras = extras
        )
        keeps_target_ctx, target_rollback = _estimate_spec_mode_terms(
            drafter_kind,
            extras,
            # Asked of the header: the predicate that engages an embedded head also gates draft-mtp emission.
            studio_emits_mtp = embedded_mtp
            or _embedded_mtp_engages(probe, config, speculative_type, extras),
        )
        # Use the target's layout, not helper defaults, or the drafter cache is under-priced.
        _draft_v_type = draft_v or _field_draft_cache or env_draft_v
        layout = dict(
            swa_full = runtime.swa_full,
            kv_unified = runtime.kv_unified,
            n_ubatch = runtime.n_ubatch,
            flash_attn = bool(_draft_v_type) and _draft_v_type not in {"f16", "bf16", "f32"},
        )
        # The draft decode graph is charged on top; the helper prices only its growth past this floor.
        drafter_runtime_bytes = getattr(probe, "_MTP_DRAFT_COMPUTE_BYTES", 0) + (
            probe._estimate_mtp_overhead_bytes(
                runtime.n_ctx,
                spec_draft_n_max = draft_n_max,
                draft_cache_type_k = draft_k or _field_draft_cache or env_draft_k,
                draft_cache_type_v = draft_v or _field_draft_cache or env_draft_v,
                drafter_path = drafter_path,
                # The file is already in weights_bytes; this term is runtime only.
                draft_weights_bytes = 0,
                n_parallel = runtime.n_parallel,
                mtp_keeps_target_ctx = keeps_target_ctx,
                target_rollback = target_rollback,
                **layout,
            )
            or 0
        )
        # MLA KV copy and hybrid rollback state live in the target's context.
        if keeps_target_ctx and probe._kv_lora_rank is not None:
            # Same layout as the helper, so the subtraction names the same bytes.
            target_spec_bytes += probe._estimate_kv_cache_bytes(
                runtime.n_ctx, "f16", n_parallel = runtime.n_parallel, **layout
            )
        if target_rollback and draft_n_max > 0:
            target_spec_bytes += (
                probe._mamba_recurrent_state_bytes(runtime.n_parallel) * draft_n_max
            )
        target_spec_bytes = min(target_spec_bytes, drafter_runtime_bytes)
        target_verify_bytes = min(
            probe._spec_verify_rows_bytes(runtime.n_parallel, draft_n_max),
            drafter_runtime_bytes - target_spec_bytes,
        )

    layer_count = runtime.layer_count
    gpu_fraction = _gguf_offloaded_layer_fraction(
        gpu_memory_mode, gpu_layers, layer_count, extras, device_pin_governs = device_pin_governs
    )

    # Only the main weight is split by --gpu-layers; companions have their own placement flags.
    main_bytes = min(gpu_files_bytes, LlamaCppBackend._get_gguf_size_bytes(gguf_path))
    companion_bytes = max(0, gpu_files_bytes - main_bytes)
    from core.inference.llama_cpp import (
        _effective_lazy_mode,
        _is_per_layer_embedding,
        _override_places_tensor_on_device,
        _without_torch_gpu_probe,
    )
    from hub.utils.gguf_lookup_tables import local_lookup_info

    _lt_backend = get_llama_cpp_backend()
    try:
        _lt_flag = str(
            _lt_backend.probe_server_capabilities().get("lazy_mode_flag") or "--lazy-mode"
        )
    except Exception:  # noqa: BLE001 -- unknown build: the default spelling
        _lt_flag = "--lazy-mode"
    _lt_arch, _lt_bytes = local_lookup_info(
        gguf_path,
        "on" if _effective_lazy_mode(extras, os.environ, flag = _lt_flag) == "on" else "auto",
    )
    lookup_table_bytes = min(main_bytes, _lt_bytes)
    lookup_table_on_disk = False
    _lt_extras, _lt_env = extras, dict(os.environ)
    if selected_gpu_ids or device_pin_governs:
        _lt_extras = LlamaCppBackend._strip_device_extra_args(extras)
        LlamaCppBackend._clear_device_placement_env(_lt_env)
    if gpu_memory_mode == "manual":
        LlamaCppBackend._clear_manual_placement_env(_lt_env)
    LlamaCppBackend._reconcile_split_mode_env(_lt_env, tensor_parallel = bool(tensor_parallel))
    if lookup_table_bytes:
        lookup_table_on_disk = _lt_backend.lookup_tables_stream_by_default(
            _lt_extras,
            _lt_env,
            gpu_ids = selected_gpu_ids,
            tensor_parallel = tensor_parallel,
        )
    if not lookup_table_on_disk:
        try:
            _lt_scan = _lt_backend._gguf_tensor_scan(gguf_path)
        except Exception:  # noqa: BLE001 -- unread header: keep the lazy answer
            _lt_scan = None
        if _lt_scan:
            _lt_arch = _lt_arch or _lt_scan[0]
            _resident = sum(
                int(v) for k, v in (_lt_scan[1] or {}).items() if _is_per_layer_embedding(k)
            )
            lookup_table_bytes = min(main_bytes, max(lookup_table_bytes, _resident))

    def _lt_override_moves_table() -> bool:
        if _lt_arch in _lt_backend._host_forced_table_archs():
            return False  # this build keeps the table on the host whatever -ot says
        try:
            scan = _lt_backend._gguf_tensor_scan(gguf_path)
        except Exception:  # noqa: BLE001 -- unread header: the canonical name alone
            scan = None
        names = [k for k in ((scan[1] if scan else None) or {}) if _is_per_layer_embedding(k)]
        return any(
            _override_places_tensor_on_device(name, _lt_extras, _lt_env)
            for name in names or ["per_layer_token_embd.weight"]
        )

    _lt_device_bytes = 0
    if lookup_table_bytes:
        if not lookup_table_on_disk and _lt_override_moves_table():
            _lt_device_bytes, lookup_table_bytes = lookup_table_bytes, 0
    if lookup_table_on_disk:
        from core.inference.llama_cpp import (
            _HOST_RAM_HEADROOM_MIB,
            _LAZY_MODE_SPELLINGS,
            _LAZY_RESIDENT_MARGIN_FRAC,
            _extra_args_set_any_flag,
            _kv_offload_from_args,
            _device_selection_is_cpu,
            _pass_through_overrides_placement,
            _pass_through_reprices_cache,
            _prompt_cache_host_bytes,
            _sidecar_adapter_bytes,
            _sidecar_adapter_paths,
        )
        from core.inference.llama_server_args import fit_target_margin_in, resolve_requested_ctx

        _lt_flags, _lt_env_name = _LAZY_MODE_SPELLINGS.get(_lt_flag, (frozenset({_lt_flag}), ""))
        _lt_user = bool(
            (_lt_env_name and str(_lt_env.get(_lt_env_name) or "").strip())
            or _extra_args_set_any_flag(_lt_extras, _lt_flags)
        )
        _lt_avail = LlamaCppBackend._available_system_memory_mib()
        _lt_device_share = max(0, main_bytes - lookup_table_bytes)
        _lt_forced_host = int(_lt_device_share * max(0.0, 1.0 - gpu_fraction))
        _lt_table_host = lookup_table_bytes + int(lookup_table_bytes * _LAZY_RESIDENT_MARGIN_FRAC)

        def _lt_resident_fits() -> bool:
            if not _lt_avail or not runtime.kv_estimable:
                return False  # unsized: the launch keeps llama.cpp's default too
            if _sidecar_adapter_bytes(_lt_extras) is None:
                return False
            # A pass-through -c 0 or larger --parallel sizes a cache runtime did not price.
            if _pass_through_reprices_cache(_lt_extras, n_parallel):
                return False
            # A CPU child keeps llama.cpp's default; Manual Auto layers without a context leave it
            # to --fit.
            if _lt_backend._child_runs_on_cpu(
                _lt_backend._find_llama_server_binary(),
                _lt_extras,
                _lt_env,
                cpu_forced = bool(_gpu_placement_paravirtual()),
                tensor_parallel = bool(tensor_parallel),
            ):
                return False
            _lt_manual = gpu_memory_mode == "manual"
            if (
                _lt_manual
                and (gpu_layers if gpu_layers is not None else -1) < 0
                and resolve_requested_ctx(_lt_extras, n_ctx) <= 0
            ):
                return False
            prompt = _prompt_cache_host_bytes(
                None,
                _lt_extras,
                _lt_env,
                supports_cache_ram = bool(
                    (_lt_backend.probe_server_capabilities() or {}).get("supports_cache_ram")
                ),
            )
            if prompt is None:
                return False
            host_only = _lt_forced_host + _lt_table_host + prompt
            if not _kv_offload_from_args(_lt_extras, env = _lt_env):
                host_only += runtime.kv_bytes
            if not drafter_on_gpu:
                host_only += host_drafter_bytes + drafter_runtime_bytes
            _lt_mm = _charged_projector_bytes(config, extras, disable_vision)
            _lt_mm = _lt_mm if _lt_mm and _lt_mm <= companion_bytes else 0
            _lt_mm_runtime = int(_lt_mm * (LlamaCppBackend._MMPROJ_VRAM_SAFETY - 1.0))
            if _lt_mm and _resolved_mmproj_offload(llama_extra_args) is False:
                host_only += _lt_mm + _lt_mm_runtime
            footprint = (
                _lt_device_share
                + companion_bytes
                + host_drafter_bytes
                + _lt_mm_runtime
                + adapter_bytes
                + runtime.kv_bytes
                + runtime.compute_bytes
                + drafter_runtime_bytes
                + _lt_table_host
                + prompt
            )
            from utils.hardware import is_apple_silicon

            if is_apple_silicon():
                if _sidecar_adapter_paths(_lt_extras):
                    return False
                budget = _lt_backend._apple_metal_memory_budget_bytes()
                if budget <= 0:
                    return False
                # Metal refuses past the wired limit: None is unknown, 0 used up.
                wired = _lt_backend._apple_metal_wired_headroom_bytes()
                if wired is not None:
                    budget = min(budget, wired)
                if budget <= 0:
                    return False
                return footprint <= min(
                    budget, max(0, _lt_avail - _HOST_RAM_HEADROOM_MIB) * 1024 * 1024
                )
            try:
                with _without_torch_gpu_probe():
                    rows = list(
                        _lt_backend._get_gpu_memory(
                            _lt_backend._find_llama_server_binary(), for_llama_server = True
                        )
                        or ()
                    )
            except Exception:  # noqa: BLE001 -- unread cards: the whole load in RAM
                rows = []
            pick = sorted(int(i) for i in selected_gpu_ids) if selected_gpu_ids else None
            _lt_vulkan = LlamaCppBackend._is_vulkan_backend()
            # Manual mode plans no cards at launch (gpus = []): the whole load is RAM.
            if (
                not rows
                or _lt_manual
                or _pass_through_overrides_placement(
                    _lt_extras,
                    _lt_env,
                    len(pick) if pick is not None else len(rows),
                    is_vulkan_backend = _lt_vulkan,
                    gpu_indices = pick,
                )
            ):
                rows, pick = [], None
            _lt_rows = [(idx, free) for idx, free, _total in rows]
            return bool(
                _lt_backend._fits_without_paging(
                    footprint,
                    _lt_rows,
                    gpu_indices = pick,
                    # Vulkan reports total 0 for an iGPU; ROCm APUs and integrated CUDA SoCs pool
                    # host RAM.
                    shared_gpu_ids = _lt_backend._unified_pool_gpu_ids(
                        _lt_rows,
                        gpu_indices = pick,
                        shared_gpu_ids = (
                            {idx for idx, _free, total in rows if total <= 0}
                            if _lt_vulkan
                            else set()
                        ),
                        is_vulkan_backend = _lt_vulkan,
                    ),
                    host_only_bytes = host_only,
                    vram_margin_mib = max(1024.0, fit_target_margin_in(_lt_extras, _lt_env) or 0.0),
                    avail_mib = _lt_avail,
                )
            )

        if not _lt_user and not _lt_override_moves_table() and _lt_resident_fits():
            lookup_table_on_disk = False
    if lookup_table_on_disk:
        weights_bytes = max(0, weights_bytes - lookup_table_bytes)
    # Projector is the only charged companion that can sit off-GPU (--no-mmproj-offload).
    host_companion_bytes = 0
    # The projector costs more than its file: the encoder's buffers run about 1.3x it,
    # which the placement path budgets as _MMPROJ_VRAM_SAFETY - 1. Charged whenever the
    # projector is in the resident set, and it is in the total wherever it sits, so a
    # near-capacity multimodal load is not called a fit on the file size alone.
    projector_runtime_bytes = 0
    mmproj_bytes = _charged_projector_bytes(config, extras, disable_vision)
    if mmproj_bytes and mmproj_bytes <= companion_bytes:
        # <= companion_bytes: the projector must be in the charged set to be this launch's.
        projector_runtime_bytes = int(mmproj_bytes * (LlamaCppBackend._MMPROJ_VRAM_SAFETY - 1.0))
        if _resolved_mmproj_offload(llama_extra_args) is False:
            host_companion_bytes = min(companion_bytes, mmproj_bytes)
    gpu_weights = (
        int((main_bytes - lookup_table_bytes - _lt_device_bytes) * gpu_fraction)
        + _lt_device_bytes
        + int(adapter_bytes * gpu_fraction)
        + companion_bytes
        - host_companion_bytes
    )
    # --spec-draft-hf drafter: cache unsized without a local header, so the total is a floor.
    drafter_kv_unsized = bool(
        ((host_drafter_bytes or gpu_drafter_bytes) and not charged_drafter)
        # Inherited remote drafter or projector URLs cannot be weighed locally, so the total is a floor.
        or _inherited_remote_files_unsized(extras, disable_vision)
        # Extras' --spec-draft-hf repo is uncharged; listing it per settings change would hit the network.
        or bool(_extra_args_mtp_draft_source(extras)[1])
    )
    runtime_bytes = (
        runtime.kv_bytes + runtime.compute_bytes + drafter_runtime_bytes + projector_runtime_bytes
    )

    # -nkvo puts the cache in host RAM.
    kv_on_gpu = _kv_offload_from_args(llama_extra_args) and gpu_fraction > 0.0
    # Context checkpoints are host heap (--cache-ram); excluded from the GPU figure.
    gpu_kv_bytes = max(0, runtime.kv_bytes - runtime.kv_checkpoint_bytes)
    # Cache follows its layer's device; scale linearly by offloaded fraction (exact at 0 and full).
    gpu_bytes = gpu_weights + (int(gpu_kv_bytes * gpu_fraction) if kv_on_gpu else 0)
    if gpu_fraction > 0.0:
        # Compute buffers land on the devices running layers.
        gpu_bytes += runtime.compute_bytes
    # A separate drafter ignores --gpu-layers; an embedded head goes where the target goes.
    _drafter_on_gpu = (gpu_fraction > 0.0) if embedded_mtp else drafter_on_gpu
    drafter_runtime_gpu_bytes = (
        (target_spec_bytes if kv_on_gpu else 0)
        + (target_verify_bytes if gpu_fraction > 0.0 else 0)
        + (
            (drafter_runtime_bytes - target_spec_bytes - target_verify_bytes)
            if _drafter_on_gpu
            else 0
        )
    )
    gpu_bytes += drafter_runtime_gpu_bytes
    # Encoder buffers sit with the projector; --no-mmproj-offload moves them to host RAM too.
    if not host_companion_bytes:
        gpu_bytes += projector_runtime_bytes
    if not device_pin_governs and (
        _device_selection_is_cpu(extras, os.environ) or _estimate_host_has_no_gpu()
    ):
        # No GPU given or present: zero even for companions, which ignore --gpu-layers; a GPU pin overrides both readings.
        gpu_bytes = 0
        drafter_runtime_gpu_bytes = 0
    return _GgufMemoryBreakdown(
        weights_bytes = weights_bytes,
        kv_bytes = runtime.kv_bytes,
        compute_bytes = runtime.compute_bytes,
        drafter_runtime_bytes = drafter_runtime_bytes,
        drafter_runtime_gpu_bytes = drafter_runtime_gpu_bytes,
        projector_runtime_bytes = projector_runtime_bytes,
        drafter_kv_unsized = drafter_kv_unsized,
        adapters_unsized = adapters_unsized,
        total_bytes = weights_bytes + runtime_bytes,
        gpu_bytes = gpu_bytes,
        kv_estimable = runtime.kv_estimable,
        kv_on_gpu = kv_on_gpu,
        n_ctx = runtime.n_ctx,
        cache_type_kv = runtime.cache_type_kv,
        n_parallel = runtime.n_parallel,
        layer_count = layer_count,
        gpu_layers = gpu_layers if gpu_memory_mode == "manual" else None,
        kv_checkpoint_bytes = runtime.kv_checkpoint_bytes,
        lookup_table_bytes = lookup_table_bytes,
        lookup_table_on_disk = lookup_table_on_disk,
    )


def _guard_device_count(
    requested_gpu_ids: Optional[list[int]],
    vulkan_gpu_memory: Optional[list[tuple[int, int, int]]] = None,
    *,
    tensor_parallel: bool = False,
) -> int:
    """Tensor uses the whole pool (pin, else Vulkan, else CUDA); auto layer split is modeled as fewest GPUs, an approximation that under-charges big models."""
    if not tensor_parallel:
        return max(1, len(requested_gpu_ids or ()))
    if not requested_gpu_ids and vulkan_gpu_memory:
        return max(1, len(vulkan_gpu_memory))
    return max(1, LlamaCppBackend._effective_gpu_count(requested_gpu_ids))


def _probe_offload_layers(probe) -> Optional[int]:
    """The -ngl unit of a read GGUF: block_count, or a looped GGUF's physical layers (KV keeps the slots)."""
    return getattr(probe, "_n_weight_layers", None) or getattr(probe, "_n_layers", None)


def _gguf_layer_count(config: ModelConfig) -> Optional[int]:
    """Total block count from a local GGUF header, or None (remote / unreadable)."""
    try:
        main = getattr(config, "gguf_file", None)
        if not (main and Path(main).is_file()):
            repo = getattr(config, "gguf_hf_repo", None)
            variant = getattr(config, "gguf_variant", None)
            if repo and variant:
                from hub.utils.gguf import resolve_local_gguf_path
                main = resolve_local_gguf_path(repo, variant)
        if main and Path(main).is_file():
            probe = _probe_backend()
            probe._read_gguf_metadata(str(main))
            return _probe_offload_layers(probe) or None
    except Exception as e:
        logger.debug("Could not read GGUF layer count for training guard: %s", e)
    return None


def _local_gguf_main_path(config: ModelConfig) -> Optional[str]:
    """Main GGUF path once downloaded, else None; callers fall back rather than reach for the network."""
    main = getattr(config, "gguf_file", None)
    if main and Path(main).is_file():
        return str(main)
    repo = getattr(config, "gguf_hf_repo", None)
    variant = getattr(config, "gguf_variant", None)
    if repo and variant:
        from hub.utils.gguf import resolve_local_gguf_path
        main = resolve_local_gguf_path(repo, variant)
        if main and Path(main).is_file():
            return str(main)
    return None


def _mlx_estimate_ceiling(model_dir: str) -> Optional[int]:
    """The window this checkpoint declares, held to what a load may be asked for."""
    from core.inference.mlx_inference import mlx_checkpoint_window
    return mlx_checkpoint_window(model_dir)


def _mlx_estimate_fitted_context(config, model_dir: str, load_in_4bit: bool, kv_bits, **route):
    """The window a load naming no Context Length would be fitted to."""
    from core.inference.mlx_inference import (
        mlx_fit_to_memory,
        mlx_vlm_snapshot_store_available,
    )

    ceiling = _mlx_estimate_ceiling(model_dir)
    if not ceiling:
        return None
    return mlx_fit_to_memory(
        model_dir,
        ceiling,
        load_in_4bit = load_in_4bit,
        retains_history = (
            not (getattr(config, "is_vision", False) or route.get("vision"))
            or mlx_vlm_snapshot_store_available()
        ),
        kv_bits = kv_bits,
        **route,
    )


def _mlx_estimate_offload(
    request, config, model_identifier, model_dir: str, load_in_4bit: bool, kv_bits: Optional[int]
) -> tuple[dict, tuple, Optional[dict]]:
    """``({"offload": (ple, experts)} or {}, offloadable parts, baseline route)`` for an MLX load of
    *request*, "auto" decided as the load does, on its route, with the target-only route an auto
    drafter's costless check measures against; none of them if the load quantizes, which unsloth_zoo
    refuses."""
    from core.inference import mlx_speculative
    from core.inference.mlx_inference import (
        mlx_offload_route,
        mlx_resolve_drafter_offload,
        mlx_vlm_snapshot_store_available,
        normalize_mlx_offload,
    )
    from core.inference.mlx_memory import _snapshot_config, mlx_offloadable_parts

    checkpoint = _snapshot_config(model_dir) or {}
    if load_in_4bit and not (
        checkpoint.get("quantization") or checkpoint.get("quantization_config")
    ):
        return _with_chosen_prefill_chunk({}, request), (), None
    vision = True if _mlx_estimate_speculates(request, model_dir) else None
    try:
        parts = mlx_offloadable_parts(model_dir, vision)
    except Exception as exc:
        logger.info("MLX offload eligibility unknown for %s: %s", model_dir, exc)
        parts = ()
    drafter = vision and mlx_speculative.offload_drafter(
        request.speculative_type,
        request.spec_draft_model,
        model_dir = model_dir,
        target_name = model_identifier,
        allowed = _discoverable_drafters(model_identifier),
    )
    offload, alone = mlx_resolve_drafter_offload(
        model_dir,
        (
            normalize_mlx_offload(request.mlx_ple_offload),
            normalize_mlx_offload(request.mlx_expert_offload),
        ),
        drafter or None,
        auto = mlx_speculative.mlx_spec_mode(request.speculative_type) == "auto",
        pinned = request.max_seq_length or None,
        load_in_4bit = load_in_4bit,
        # As the load: any mlx-vlm route, a speculative text load included, keeps no history without the store.
        retains_history = (
            not (getattr(config, "is_vision", False) or vision)
            or mlx_vlm_snapshot_store_available()
        ),
        kv_bits = kv_bits,
        vision = vision,
    )
    *offload, step = offload
    route = {"offload": tuple(offload)} if any(offload) else {}
    route = {**route, "prefill_chunk": step} if step else route
    return _with_chosen_prefill_chunk(route, request), parts, alone and mlx_offload_route(alone)


def _with_chosen_prefill_chunk(route: dict, request) -> dict:
    """The micro-batch an MLX load prefills with, as the load picks it: the offload planner's chunk is a ceiling."""
    chosen = getattr(request, "n_ubatch", None)
    if not chosen:
        return route
    return {**route, "prefill_chunk": min(chosen, route.get("prefill_chunk") or chosen)}


def _mlx_offload_warning(info: dict) -> Optional[str]:
    """What an MLX load tells the user when its automatic offload put weights on disk."""
    offload = info.get("mlx_offload") or {}
    parts = [
        f"{round(applied * 100)}% of its {what}"
        for part, what in (("ple", "per-layer embedding tables"), ("experts", "MoE experts"))
        if (applied := (offload.get(part) or {}).get("applied"))
        and offload[part]["requested"] in (None, "auto")
    ]
    if not parts:
        return None
    return (
        f"To fit in memory, this model reads {' and '.join(parts)} from disk (automatic offload), "
        "so it generates more slowly. Set offload to Off to keep them in memory."
    )


def _mlx_estimate_speculates(request, model_dir) -> bool:
    from core.inference import mlx_speculative
    from core.inference.mlx_inference import _text_load_drops_the_tower
    from core.inference.mlx_memory import _DROPS_VISION, _loads_as_vision, _snapshot_config

    mode = mlx_speculative.mlx_spec_mode(request.speculative_type)
    vision = _loads_as_vision(_snapshot_config(model_dir) or {})
    # Vision off loads such a checkpoint as text, which an auto drafter does not serve.
    if vision and _DROPS_VISION.get() and _text_load_drops_the_tower(model_dir):
        vision = False
    if not mlx_speculative.speculates_on_route(mode, vision, request.spec_draft_model):
        return False
    return not mlx_speculative.speculation_refusal(distributed = False, lora = False)


def _mlx_estimate_drafter(
    request,
    model_identifier,
    model_dir,
    ceiling,
    load_in_4bit: bool,
    offload_route: Optional[dict] = None,
    baseline: Optional[dict] = None,
    kv_bits: Optional[int] = None,
):
    """``((path, builtin), fitted context, speculates, stretched)`` of an MLX load of *request*: the drafter it
    would attach, chosen as the load chooses it, whether it speculates at all (so loads through mlx-vlm), and
    whether that drafter fits only by spending the prompt cache's share."""
    from core.inference import mlx_speculative
    from core.inference.mlx_inference import mlx_drafter_fit

    if not _mlx_estimate_speculates(request, model_dir):
        return None, None, False, False
    mode = mlx_speculative.mlx_spec_mode(request.speculative_type)
    resolution = mlx_speculative.resolve_speculation(
        request.speculative_type,
        request.spec_draft_model,
        model_dir = model_dir,
        target_name = model_identifier,
        allowed = _discoverable_drafters(model_identifier),
    )

    def fit(source, **kwargs):
        return mlx_drafter_fit(
            model_dir,
            ceiling,
            request.max_seq_length or None,
            source,
            load_in_4bit = load_in_4bit,
            costless = mode == "auto",
            baseline = baseline,
            kv_bits = kv_bits,
            **kwargs,
            **(offload_route or {}),
        )

    for source in resolution.sources:
        attaches, fitted = fit(source)
        if attaches:
            return (source.path, source.builtin), fitted, True, False
    # Like the load: a chosen mode with none that fits attaches the first MLX's own cap admits.
    for source in resolution.sources if mode != "auto" else ():
        attaches, fitted = fit(source, reserve = False)
        if attaches is not False:
            return (source.path, source.builtin), fitted, True, True
    return None, None, True, False


class _MlxLoadEstimate(NamedTuple):
    breakdown: Any
    fitted_ctx: Optional[int]
    offloadable: tuple
    retains_history: bool
    offloaded: bool = False
    cache_room: Optional[int] = None


def _mlx_load_estimate(
    request, config, model_identifier
) -> tuple[Optional[str], Optional[_MlxLoadEstimate]]:
    """``(refusal reason, None)`` or ``(None, estimate)`` of what an MLX load of *request* occupies."""
    if not _mlx_estimate_available():
        return "not_gguf", None
    from core.inference.native_audio import is_native_audio_model

    if getattr(config, "audio_cpp", None) is not None or is_native_audio_model(model_identifier):
        return "not_gguf", None
    if getattr(config, "is_lora", False):
        return "unsizable", None
    from core.inference.mlx_memory import mlx_dropping_vision, mlx_prompt_cache_chosen

    with (
        mlx_dropping_vision(config, request.disable_vision),
        mlx_prompt_cache_chosen(request.cache_ram),
    ):
        return _priced_mlx_load_estimate(request, config, model_identifier)


def _priced_mlx_load_estimate(
    request, config, model_identifier
) -> tuple[Optional[str], Optional[_MlxLoadEstimate]]:
    model_dir = _local_mlx_model_dir(config)
    if not model_dir:
        return "not_downloaded", None
    from core.inference.mlx_inference import (
        mlx_kv_quant_is_refused,
        mlx_vlm_snapshot_store_available,
    )
    from core.inference.mlx_memory import MlxTurboQuant, mlx_memory_breakdown

    load_in_4bit = _mlx_estimate_load_in_4bit(config, request)
    kv_bits = _mlx_estimate_kv_bits(request.mlx_kv_quant, request.mlx_kv_bits)
    turboquant = isinstance(kv_bits, MlxTurboQuant)
    # A width the cache takes makes the window a budget, pinned or fit.
    if kv_bits is not None and not turboquant and mlx_kv_quant_is_refused(model_dir, kv_bits):
        kv_bits = None
    named_ctx = request.max_seq_length or 0
    # As the load, which plans offload for a TurboQuant cache at full width.
    offload, offloadable, offload_baseline = _mlx_estimate_offload(
        request, config, model_identifier, model_dir, load_in_4bit, None if turboquant else kv_bits
    )
    drafter, fitted_ctx, speculates, stretched = _mlx_estimate_drafter(
        request,
        model_identifier,
        model_dir,
        _mlx_estimate_ceiling(model_dir),
        load_in_4bit,
        offload,
        offload_baseline,
        kv_bits,
    )
    # TurboQuant lives on mlx-vlm, which a text load then takes.
    route = {**({"vision": True} if speculates or turboquant else {}), **offload}
    if not named_ctx and fitted_ctx is None:
        fitted_ctx = _mlx_estimate_fitted_context(config, model_dir, load_in_4bit, kv_bits, **route)
    priced_ctx = named_ctx or fitted_ctx or _mlx_estimate_ceiling(model_dir)
    if not priced_ctx:
        return "unsizable", None
    priced = dict(n_ctx = priced_ctx, kv_bits = kv_bits, load_in_4bit = load_in_4bit, **route)
    breakdown = mlx_memory_breakdown(
        model_dir, **priced, **({} if drafter is None else {"drafter": drafter})
    )
    cache_room = None
    if breakdown is None and drafter is not None:
        # A chosen drafter attaches even where it cannot be sized: price the rest of the load.
        breakdown = mlx_memory_breakdown(model_dir, **priced)
    elif stretched:
        from types import SimpleNamespace

        from core.inference.mlx_inference import mlx_prompt_cache_room

        # The load caps the prompt cache to what MLX's own cap leaves beside this drafter.
        cache_room = mlx_prompt_cache_room(
            model_dir,
            priced_ctx,
            SimpleNamespace(path = drafter[0], builtin = drafter[1]),
            load_in_4bit = load_in_4bit,
            kv_bits = kv_bits,
            **offload,
        )
    if breakdown is None:
        return "unsizable", None
    retains_history = (
        not (getattr(config, "is_vision", False) or speculates or turboquant)
        or mlx_vlm_snapshot_store_available()
    )
    return None, _MlxLoadEstimate(
        breakdown, fitted_ctx, offloadable, retains_history, "offload" in offload, cache_room
    )


def _mlx_chat_need(
    request,
    config,
    model_identifier,
    slots: int = 1,
) -> Optional[tuple[int, dict]]:
    """``(need MiB, growth)`` of an MLX chat load serving ``slots`` rows, or None; rows prefill as one batch."""
    if getattr(config, "is_gguf", False) or not _unified_metal_host():
        return None
    try:
        _, estimate = _mlx_load_estimate(request, config, model_identifier)
        # Offload workspaces allocate at prefill but are priced as weights.
        if estimate is None or estimate.offloaded:
            return None
        from core.inference.mlx_inference import mlx_memory_budget
        from core.inference.mlx_memory import mlx_prompt_cache_chosen

        reserve = 0
        if estimate.retains_history:
            with mlx_prompt_cache_chosen(getattr(request, "cache_ram", None)):
                without, within = (
                    mlx_memory_budget(retains_history = False),
                    mlx_memory_budget(retains_history = True),
                )
            reserve = max(0, (without or 0) - (within or 0))
            if estimate.cache_room is not None:
                reserve = min(reserve, estimate.cache_room)
    except Exception as exc:
        logger.info("MLX load of %s left unpriced: %s", model_identifier, exc)
        return None
    from core.inference.llama_server_args import clamp_parallel_slots

    mib = 1024 * 1024
    one_row = -(-(int(estimate.breakdown.total_bytes) + reserve) // mib)
    row = -(-int(estimate.breakdown.kv_bytes + estimate.breakdown.compute_bytes) // mib)
    slots = clamp_parallel_slots(slots)
    growth = {
        "mib": max(0, one_row - int(estimate.breakdown.weights_bytes) // mib),
        "row_mib": row,
        "slots": slots,
    }
    return one_row + (slots - 1) * row, growth


def _mlx_estimate_available() -> bool:
    """Whether this host would actually run the load through MLX."""
    try:
        from utils.mlx_repair import is_apple_silicon, mlx_stack_blockers
    except Exception:
        return False
    try:
        return bool(is_apple_silicon() and not mlx_stack_blockers())
    except Exception:
        return False


def _the_revision_that_loads(snapshots: list) -> list:
    """Just the revision `main` names, where it names one that is here."""
    from hub.utils.hf_cache_state import ref_snapshot_dir

    paths = [Path(snapshot) for snapshot in snapshots]
    if not paths:
        return paths
    pinned = ref_snapshot_dir(paths[0].parent.parent)
    return [pinned] if pinned is not None else paths


def _local_mlx_model_dir(config: ModelConfig) -> Optional[str]:
    def _complete(directory: Path, shards) -> bool:
        named = [
            (Path(shard).parent, match)
            for shard in shards
            if (match := _re.fullmatch(r"(.+)-(\d+)-of-(\d+)\.safetensors", Path(shard).name))
        ]
        if not named:
            return _index_agrees(directory)
        for parent, match in named:
            stem, total = match.group(1), match.group(3)
            width, count = len(match.group(2)), int(total)
            if any(
                not (parent / f"{stem}-{i:0{width}d}-of-{total}.safetensors").is_file()
                for i in range(1, count + 1)
            ):
                return False
        return _index_agrees(directory)

    def _index_agrees(directory: Path) -> bool:
        """Whether an index that describes THIS directory finds all of it here."""
        index = directory / "model.safetensors.index.json"
        if not index.is_file():
            return True
        try:
            with open(index, encoding = "utf-8") as handle:
                weight_map = json.load(handle).get("weight_map", {})
            named = {shard for shard in weight_map.values() if isinstance(shard, str)}
        except (ValueError, OSError, AttributeError):
            return True
        here = {
            path.relative_to(directory).as_posix() for path in directory.glob("**/*.safetensors")
        }
        return not (named & here) or named <= here

    def _usable(path) -> bool:
        directory = Path(path)
        if not directory.is_dir() or not (directory / "config.json").is_file():
            return False
        from core.inference.mlx_memory import mlx_shard_files

        try:
            snapshot = json.loads((directory / "config.json").read_text(encoding = "utf-8"))
        except Exception:
            snapshot = None
        try:
            shards = mlx_shard_files(
                str(directory), snapshot if isinstance(snapshot, dict) else None
            )
        except Exception:
            return False
        if not shards:
            return False
        return _complete(directory, shards)

    folder = None if getattr(config, "is_gguf", False) else getattr(config, "gguf_variant", None)

    def _pick(path) -> Optional[str]:
        target = Path(path) / folder if folder else Path(path)
        return str(target) if _usable(target) else None

    candidate = getattr(config, "path", None)
    if candidate and (found := _pick(candidate)):
        return found
    identifier = candidate or getattr(config, "identifier", None)
    if not identifier or getattr(config, "is_local", False):
        return None
    names = [_mlx_load_identifier(str(identifier))]
    if "/" not in names[0]:
        names.append(f"unsloth/{names[0]}")
    try:
        from utils.models.model_config import _iter_hf_cache_snapshots
        roots = _estimate_hf_cache_roots()
    except Exception:
        return None
    for root in roots or [None]:
        for name in names:
            try:
                snapshots = _iter_hf_cache_snapshots(name, cache_dir = root)
            except Exception:
                continue
            for snapshot in _the_revision_that_loads(list(snapshots)):
                if found := _pick(snapshot):
                    return found
    return None


def _mlx_load_identifier(identifier: str) -> str:
    """The repository the MLX load would actually open, not the one selected."""
    try:
        from unsloth_zoo.mlx.loader import _remap_unsloth_bnb_hub_id_for_mlx
    except Exception:
        return identifier
    try:
        return _remap_unsloth_bnb_hub_id_for_mlx(identifier, None)[0] or identifier
    except Exception:
        return identifier


def _mlx_estimate_load_in_4bit(config, request) -> bool:
    """The 4-bit setting the load resolves, not the one the panel sent."""
    # Same order as the load route: a full-finetune output loads 16-bit before any tier check.
    if not _effective_load_in_4bit(config, request.load_in_4bit):
        return False
    from utils.transformers_version import latest_tier_active_for

    identifier = getattr(config, "identifier", None)
    return not _offline_guarded(
        (identifier, getattr(config, "base_model", None)),
        latest_tier_active_for,
        identifier,
        request.hf_token,
    )


def _mlx_estimate_kv_bits(mlx_kv_quant, mlx_kv_bits = None):
    """The mx.quantize width or ``MlxTurboQuant`` the load would price, or None for a full-width cache."""
    try:
        from core.inference.mlx_inference import (
            MLX_KV_BITS_CHOICES,
            MLX_TURBOQUANT_BITS_CHOICES,
            parse_mlx_kv_quant,
        )
        from core.inference.mlx_memory import MlxTurboQuant
    except Exception:
        return None
    if mlx_kv_quant is None:
        if isinstance(mlx_kv_bits, bool) or not isinstance(mlx_kv_bits, int):
            return None
        return mlx_kv_bits if mlx_kv_bits in MLX_KV_BITS_CHOICES else None
    bits, turboquant = parse_mlx_kv_quant(mlx_kv_quant)
    if turboquant:
        return MlxTurboQuant(bits) if bits in MLX_TURBOQUANT_BITS_CHOICES else None
    return bits if bits in MLX_KV_BITS_CHOICES else None


def _is_embedding_gguf(config: ModelConfig) -> bool:
    """Uses the loader's basename hints for an uncached remote GGUF; generic names stay unclassified."""
    try:
        main = _local_gguf_main_path(config)
        if not main:
            return False
        probe = _probe_backend()
        probe._model_identifier = config.identifier
        probe._gguf_path = main
        probe._read_gguf_metadata(main)
        return bool(probe.is_embedding_gguf)
    except Exception as exc:
        logger.debug("Could not identify embedding GGUF for the batch floor: %s", exc)
        return False


def _embedding_clamped_slots(
    config: ModelConfig,
    slots: int,
    *,
    extra_args: Optional[list[str]],
    n_batch: Optional[int],
    n_ubatch: Optional[int],
    n_ctx: Optional[int],
) -> int:
    """Applies the micro-batch clamp --embedding forces, so the batch floor sees the slots that launch."""
    if slots <= 1:
        return max(1, slots)
    if not _is_embedding_gguf(config):
        return slots
    from core.inference.llama_cpp import _emitted_n_batch, _extra_args_n_ubatch

    effective_ubatch = _extra_args_n_ubatch(
        extra_args,
        n_ctx = n_ctx if n_ctx and n_ctx > 0 else None,
        n_batch = _emitted_n_batch(n_batch, slots),
        n_ubatch = n_ubatch,
    )
    if effective_ubatch is None or effective_ubatch >= slots:
        return slots
    # Same floor load_model applies: a degenerate -b 0 resolves to 0, and --parallel 0 is rejected at arg parse.
    return max(1, effective_ubatch)  # allow-slot-clamp: mirrors the load_model clamp


async def _batch_floor_survives_embedding_clamp(
    config: ModelConfig,
    extra_args: Optional[list[str]],
    requested_slots: int,
    request,
    *,
    diffusion_kind: Optional[bool] = None,
) -> bool:
    """Re-checks a refused batch floor against embedding-clamped slots, reading the header only then."""
    from core.inference.llama_server_args import check_batch_floor

    # Off loop: reads the GGUF header and callers serve download progress polls.
    slots = await asyncio.to_thread(
        _embedding_clamped_slots,
        config,
        _effective_parallel_slots(requested_slots, diffusion_kind = diffusion_kind),
        extra_args = extra_args,
        n_batch = getattr(request, "n_batch", None),
        n_ubatch = getattr(request, "n_ubatch", None),
        n_ctx = getattr(request, "max_seq_length", None),
    )
    try:
        check_batch_floor(extra_args, slots)
    except ValueError:
        return False
    return True


def _classify_diffusion_gguf(config: ModelConfig) -> Optional[bool]:
    """Classify a GGUF as diffusion, normal, or unknown before loading."""
    identity = " ".join(
        str(getattr(config, attr, "") or "") for attr in ("identifier", "gguf_hf_repo", "gguf_file")
    ).lower()
    # Only use the specific DiffusionGemma family name as a header fallback.
    name_says_diffusion = "diffusiongemma" in _re.sub(r"[^a-z0-9]+", "", identity)

    try:
        main = _local_gguf_main_path(config)
        if main:
            probe = _probe_backend()
            probe._read_gguf_metadata(main)
            if probe.is_diffusion:
                return True
            if getattr(probe, "_architecture", None):
                return False
    except Exception as e:
        logger.debug("Could not identify diffusion GGUF for training guard: %s", e)
    return True if name_says_diffusion else None


async def _validate_reasoning_budget_preflight(
    config: ModelConfig,
    diffusion_kind: Optional[bool],
    extra_args: Optional[list[str]],
    request: LoadRequest | ValidateModelRequest,
) -> None:
    """Only explicit config counts; an inherited LLAMA_ARG_THINK_BUDGET* env must not reject a load."""
    if not config.is_gguf:
        return
    effective_budget = resolve_reasoning_budget(extra_args, request.reasoning_budget)
    effective_message = resolve_reasoning_budget_message(
        extra_args, request.reasoning_budget_message
    )
    requested = any(
        LlamaCppBackend.reasoning_budget_settings_requested(
            extra_args = extra_args,
            reasoning_budget = effective_budget,
            reasoning_budget_message = effective_message,
        )
    )
    if diffusion_kind and requested:
        raise HTTPException(
            status_code = 400,
            detail = "Reasoning Budget settings are not supported for DiffusionGemma models.",
        )
    if diffusion_kind is None and requested:
        raise HTTPException(
            status_code = 400,
            detail = (
                "Reasoning Budget settings cannot be applied until this GGUF is "
                "downloaded and its architecture can be verified. Load it once with "
                "the default reasoning budget, then apply these settings."
            ),
        )
    if not requested:
        return
    backend = get_llama_cpp_backend()
    try:
        await asyncio.to_thread(
            backend.validate_reasoning_budget_capabilities,
            backend._find_llama_server_binary(),
            extra_args = extra_args,
            reasoning_budget = effective_budget,
            reasoning_budget_message = effective_message,
        )
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
