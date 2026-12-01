# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Validation for Hugging Face dataset configuration and split selectors."""

from __future__ import annotations

import re
import unicodedata


HF_DATASET_SPLIT_NAME_PATTERN = re.compile(r"\w+(?:\.\w+)*")


def has_unsafe_hf_dataset_option_characters(value: str) -> bool:
    return any(unicodedata.category(character) in {"Cc", "Cf", "Cs"} for character in value)
