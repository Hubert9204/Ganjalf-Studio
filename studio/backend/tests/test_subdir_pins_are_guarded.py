# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Provenance and revalidation need the load subdirs: unsloth/Spark-TTS-0.5B keeps weights in LLM/."""

import json

import pytest


_BICODEC = "unsloth/Spark-TTS-0.5B"
_PLAIN = "unsloth/Llama-3.2-1B-Instruct"
_REVISION = "d" * 40


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    from hub.utils import hf_cache_state

    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda **kw: [root])
    return root


@pytest.fixture
def bicodec_subdirs(monkeypatch):
    import utils.security as security_pkg
    monkeypatch.setattr(
        security_pkg,
        "security_load_subdirs",
        lambda model_name, hf_token = None, local_files_only = False: (
            ("LLM",) if model_name == _BICODEC else ()
        ),
    )


def _snapshot(
    cache_root,
    repo_id,
    revision = _REVISION,
):
    repo_dir = cache_root / f"models--{repo_id.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / revision
    snapshot.mkdir(parents = True)
    (repo_dir / "refs").mkdir(parents = True, exist_ok = True)
    (repo_dir / "refs" / "main").write_text(revision, encoding = "utf-8")
    return snapshot


def _write_model(directory):
    directory.mkdir(parents = True, exist_ok = True)
    (directory / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    (directory / "model.safetensors").write_bytes(b"\x00" * 512)


def _bicodec_snapshot(cache_root):
    snapshot = _snapshot(cache_root, _BICODEC)
    (snapshot / "config.yaml").write_text("sample_rate: 16000\n")
    _write_model(snapshot / "LLM")
    return snapshot
