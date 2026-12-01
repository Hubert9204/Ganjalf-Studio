# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Freeze every resolved per-family table value, so moving the tables into family data cannot change them.

The int8 exclude / ConvRot / NVFP4 policy sets are baked into published prequant artifacts and checked at load
(``diffusion_prequant._validate_checkpoint`` requires the artifact's exclude tokens to be a superset of
``exclude_tokens_for_scheme``), so a silent change here invalidates hosted checkpoints. The rest (preview factor keys,
untiled VAE coefficients, labels, defaults, trusted repos, ...) is frozen with them so a data move stays a pure move.

A deliberate change regenerates the fixture: ``UNSLOTH_FREEZE_UPDATE=1 pytest tests/test_diffusion_family_data_freeze.py``
and the diff of ``tests/fixtures/diffusion_family_data_freeze.json`` is the review artifact.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "diffusion_family_data_freeze.json"

_EXTRA_NAMES = ("", "unknown-family", "QWEN-IMAGE", " qwen-image ")


def _jsonable(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in sorted(value.items(), key = lambda kv: str(kv[0]))}
    if isinstance(value, (frozenset, set)):
        return sorted(_jsonable(v) for v in value)
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    return value


def _streamed(fn, *args):
    """``fn`` inside a streamed build's scope, where the runtime-quantised tokens apply."""
    from core.inference import diffusion_transformer_quant as tq
    with tq.int8_text_stream_scope(True):
        return list(fn(*args))


@pytest.fixture
def _clean_env(monkeypatch):
    for var in (
        "UNSLOTH_DIFFUSION_INT8_CONVROT",
        "UNSLOTH_DIFFUSION_INT8_TEXT_STREAM",
        "UNSLOTH_DIFFUSION_INT8_MODULATION",
        "UNSLOTH_DIFFUSION_NVFP4",
        "UNSLOTH_DIFFUSION_AUTO_STEP_SKIP",
        "UNSLOTH_VIDEO_VAE_UNTILED",
    ):
        monkeypatch.delenv(var, raising = False)
