# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The LoftQ variant must initialize the adapter with LoftQ wherever the weights allow it.

PEFT drops loftq_config unless init_lora_weights is "loftq", so Studio sent the config alone and
every LoftQ run trained plain LoRA.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Union
from unittest.mock import Mock

import pytest

_BACKEND_ROOT = Path(__file__).resolve().parent.parent
_SENTENCE_TRANSFORMER = _BACKEND_ROOT.parents[1] / "unsloth" / "models" / "sentence_transformer.py"


def _functions(
    path,
    *names,
    namespace = None,
):
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = {} if namespace is None else namespace
    exec(compile(ast.Module(body = body, type_ignores = []), str(path), "exec"), namespace)
    return namespace


def test_the_fast_encoder_lora_config_forwards_the_initialization():
    # Encoder embedding models (MiniLM, BGE, ModernBERT) build their own LoraConfig.
    for node in ast.walk(ast.parse(_SENTENCE_TRANSFORMER.read_text(encoding = "utf-8"))):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "LoraConfig":
            names = {k.arg for k in node.keywords}
            assert {"init_lora_weights", "loftq_config"} <= names, f"line {node.lineno}"


def _checkpoint(folder, init):
    folder.mkdir(parents = True)
    (folder / "adapter_config.json").write_text(
        json.dumps({"init_lora_weights": init}), encoding = "utf-8"
    )
    return str(folder)
