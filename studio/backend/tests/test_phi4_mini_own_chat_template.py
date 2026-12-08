# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


"""Phi-4 models keep the Phi-4 chat template Unsloth maps them to."""

from utils.datasets.model_mappings import MODEL_TO_TEMPLATE_MAPPER


def test_phi4_keeps_the_phi4_template():
    assert MODEL_TO_TEMPLATE_MAPPER["unsloth/phi-4"] == "phi-4"
    assert MODEL_TO_TEMPLATE_MAPPER["unsloth/phi-4-reasoning"] == "phi-4"
