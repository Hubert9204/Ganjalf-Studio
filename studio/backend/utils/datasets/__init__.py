# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What inference keeps from the old dataset utilities: chat-template choice per model, and the
guards on remote and network-share media paths (remote_images)."""

# Imported for its side effect too: it guards datasets' image decoding against private URLs and
# network shares as soon as anything loads this package (it only needs the standard library).
from . import remote_images
from .chat_templates import get_tokenizer_chat_template

from .model_mappings import (
    TEMPLATE_TO_MODEL_MAPPER,
    MODEL_TO_TEMPLATE_MAPPER,
    TEMPLATE_TO_RESPONSES_MAPPER,
    is_gpt_oss_model_name,
)

__all__ = [
    "get_tokenizer_chat_template",
    "TEMPLATE_TO_MODEL_MAPPER",
    "MODEL_TO_TEMPLATE_MAPPER",
    "TEMPLATE_TO_RESPONSES_MAPPER",
    "is_gpt_oss_model_name",
]
