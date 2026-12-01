# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The local snapshot directory of a model: an explicit path, else the newest cached Hub snapshot with weights and metadata. Moved unchanged out of the removed training code."""

from __future__ import annotations

from typing import Optional, Any
from utils.utils import canonical_model_repo_id


_MODEL_SNAPSHOT_METADATA = ("config.json", "adapter_config.json")


# Keep in step with _MODEL_WEIGHT_CANDIDATES in routes/training.py.
_MODEL_SNAPSHOT_WEIGHTS = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
)


def _with_load_subdirs(model_name: str, names: tuple[str, ...]) -> tuple[str, ...]:
    """Spark-TTS keeps its model under <snapshot>/LLM, so the cache check must look there too."""
    from hub.utils.hf_cache_state import with_load_subdirs
    return with_load_subdirs(model_name, names)


def _resolve_model_snapshot(model_name: str, local_path: Optional[str]) -> Optional[str]:
    from hub.utils.hf_cache_state import (
        iter_repo_cache_dirs,
        latest_snapshot_from_cache_path,
    )

    repo_id = canonical_model_repo_id(model_name)
    metadata_names = _with_load_subdirs(model_name, _MODEL_SNAPSHOT_METADATA)
    weight_names = _with_load_subdirs(model_name, _MODEL_SNAPSHOT_WEIGHTS)
    # Pass 1 needs metadata and weights, so a partial snapshot never displaces a complete sibling.
    passes: tuple[dict[str, Any], ...] = (
        {"required_groups": (metadata_names, weight_names)},
        {"metadata_filenames": metadata_names},
    )
    if local_path:
        for kwargs in passes:
            snapshot = latest_snapshot_from_cache_path(local_path, "model", repo_id, **kwargs)
            if snapshot:
                return snapshot
        return None
    for kwargs in passes:
        for repo_dir in iter_repo_cache_dirs("model", repo_id):
            snapshot = latest_snapshot_from_cache_path(
                str(repo_dir),
                "model",
                repo_id,
                **kwargs,
            )
            if snapshot:
                return snapshot
    return None
