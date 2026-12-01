# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
from pathlib import Path
from types import SimpleNamespace

from utils.models.model_identity import restore_hf_cache_repo_identity


_SNAPSHOT = (
    "/home/user/.cache/huggingface/hub/"
    "models--unsloth--Llama-3.2-1B-Instruct/snapshots/0123456789abcdef"
)


def test_pinned_training_load_restores_standard_model_identity():
    config = SimpleNamespace(_name_or_path = _SNAPSHOT, model_type = "llama")
    model = SimpleNamespace(config = config)

    restored = restore_hf_cache_repo_identity(
        model,
        _SNAPSHOT,
        expected_repo_id = "unsloth/Llama-3.2-1B-Instruct",
    )

    assert restored == "unsloth/Llama-3.2-1B-Instruct"
    assert vars(config) == {
        "_name_or_path": "unsloth/Llama-3.2-1B-Instruct",
        "model_type": "llama",
    }


def test_pinned_training_load_restores_attested_redirect_identity():
    snapshot = (
        "/home/user/.cache/huggingface/hub/"
        "models--publisher--actual-4bit/snapshots/abcdef0123456789"
    )
    config = SimpleNamespace(_name_or_path = snapshot)

    restored = restore_hf_cache_repo_identity(
        SimpleNamespace(config = config),
        snapshot,
        expected_repo_id = "publisher/actual-4bit",
    )

    assert restored == "publisher/actual-4bit"
    assert config._name_or_path == "publisher/actual-4bit"


def test_pinned_mlx_load_restores_saved_adapter_identity_only():
    model = SimpleNamespace(
        _hf_repo = _SNAPSHOT,
        _src_path = _SNAPSHOT,
        _unsloth_base_commit_hash = "0123456789abcdef",
    )

    restored = restore_hf_cache_repo_identity(
        model,
        _SNAPSHOT,
        expected_repo_id = "unsloth/Llama-3.2-1B-Instruct",
    )

    assert restored == "unsloth/Llama-3.2-1B-Instruct"
    assert model._hf_repo == "unsloth/Llama-3.2-1B-Instruct"
    assert model._src_path == _SNAPSHOT
    assert model._unsloth_base_commit_hash == "0123456789abcdef"


def _known_hub_cache(monkeypatch, root):
    monkeypatch.setattr("utils.hf_cache_settings.known_hf_hub_caches", lambda: [Path(root)])


def test_legacy_adapter_identity_is_repaired_only_in_memory(monkeypatch):
    _known_hub_cache(monkeypatch, "/home/user/.cache/huggingface/hub")
    model_config = SimpleNamespace(_name_or_path = "/outputs/run/checkpoint-100")
    adapter_config = SimpleNamespace(
        base_model_name_or_path = _SNAPSHOT,
        r = 16,
    )
    model = SimpleNamespace(
        config = model_config,
        peft_config = {"default": adapter_config},
    )

    restored = restore_hf_cache_repo_identity(model, _SNAPSHOT)

    assert restored == "unsloth/Llama-3.2-1B-Instruct"
    assert vars(model_config) == {"_name_or_path": "/outputs/run/checkpoint-100"}
    assert vars(adapter_config) == {
        "base_model_name_or_path": "unsloth/Llama-3.2-1B-Instruct",
        "r": 16,
    }


def test_snapshot_named_folder_outside_the_hub_cache_is_not_given_a_repo_identity(
    monkeypatch, tmp_path
):
    hub = tmp_path / "hub"
    cached = hub / "models--org--private" / "snapshots" / "1"
    lookalike = tmp_path / "workspace" / "models--org--private" / "snapshots" / "1"
    linked = tmp_path / "workspace" / "models--org--other" / "snapshots" / "1"
    for folder in (cached, lookalike, linked.parent):
        folder.mkdir(parents = True)
    linked.symlink_to(cached, target_is_directory = True)
    _known_hub_cache(monkeypatch, hub)

    def restore(path):
        config = SimpleNamespace(_name_or_path = str(path))
        restored = restore_hf_cache_repo_identity(SimpleNamespace(config = config), str(path))
        return restored, config._name_or_path

    assert restore(cached) == ("org/private", "org/private")
    # The export merge reads its base from the restored id, so only a real cache path may name one.
    assert restore(lookalike) == (None, str(lookalike))
    assert restore(linked) == (None, str(linked))


def test_folder_name_that_decodes_to_a_host_path_is_not_a_repo_id(monkeypatch, tmp_path):
    _known_hub_cache(monkeypatch, tmp_path)
    for name in ("models----srv--outputs--run", "models--..", "models--outputs--run--1"):
        snapshot = str(tmp_path / name / "snapshots" / "1")
        config = SimpleNamespace(_name_or_path = snapshot)
        model = SimpleNamespace(config = config)
        decoded = name[len("models--") :].replace("--", "/")

        assert restore_hf_cache_repo_identity(model, snapshot) is None
        assert restore_hf_cache_repo_identity(model, snapshot, expected_repo_id = decoded) is None
        assert config._name_or_path == snapshot


def test_repo_mismatch_leaves_pinned_training_metadata_unchanged():
    config = SimpleNamespace(_name_or_path = _SNAPSHOT)
    model = SimpleNamespace(config = config)

    restored = restore_hf_cache_repo_identity(
        model,
        _SNAPSHOT,
        expected_repo_id = "another/model",
    )

    assert restored is None
    assert config._name_or_path == _SNAPSHOT


def test_ordinary_local_model_and_existing_hub_id_are_unchanged():
    local_config = SimpleNamespace(_name_or_path = "/models/private-model")
    local_model = SimpleNamespace(config = local_config)
    hub_config = SimpleNamespace(_name_or_path = "unsloth/Llama-3.2-1B-Instruct")
    hub_model = SimpleNamespace(config = hub_config)

    assert restore_hf_cache_repo_identity(local_model, "/models/private-model") is None
    assert restore_hf_cache_repo_identity(hub_model, "unsloth/Llama-3.2-1B-Instruct") is None
    assert local_config._name_or_path == "/models/private-model"
    assert hub_config._name_or_path == "unsloth/Llama-3.2-1B-Instruct"


def test_incomplete_cache_layout_is_not_treated_as_a_snapshot():
    incomplete = "/models--unsloth--Llama-3.2-1B-Instruct/snapshots"
    config = SimpleNamespace(_name_or_path = incomplete)

    assert restore_hf_cache_repo_identity(SimpleNamespace(config = config), incomplete) is None
    assert config._name_or_path == incomplete


def test_windows_cache_snapshot_is_supported_but_regular_local_path_is_unchanged():
    snapshot = (
        r"C:\Users\user\.cache\huggingface\hub\models--unsloth--Llama-3.2-1B-Instruct"
        r"\snapshots\0123456789abcdef"
    )
    snapshot_config = SimpleNamespace(_name_or_path = snapshot)
    local_config = SimpleNamespace(_name_or_path = r"C:\models\private-model")

    assert (
        restore_hf_cache_repo_identity(
            SimpleNamespace(config = snapshot_config),
            snapshot,
            expected_repo_id = "unsloth/Llama-3.2-1B-Instruct",
        )
        == "unsloth/Llama-3.2-1B-Instruct"
    )
    assert snapshot_config._name_or_path == "unsloth/Llama-3.2-1B-Instruct"
    assert (
        restore_hf_cache_repo_identity(
            SimpleNamespace(config = local_config),
            r"C:\models\private-model",
        )
        is None
    )
    assert local_config._name_or_path == r"C:\models\private-model"
