# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: training is off. Studio is an agent and inference platform.

The training code stays in the tree (soft removal, docs/GANJALF_CLEANUP_AUDIT.md §9) so upstream
merges stay easy, but its HTTP surface is not mounted: /api/train (LLM and diffusion training,
training history), /api/datasets, /api/data-recipe and /v1/fine_tuning. The UI hides Train, Data
Recipes, the Images "Train" tab and the fine-tuned source of Export (which keeps GGUF conversion).

GANJALF_TRAINING=1 turns all of it back on.
"""

import os

ENV = "GANJALF_TRAINING"


def training_enabled() -> bool:
    return (os.environ.get(ENV) or "").strip().lower() in ("1", "true", "yes", "on")
