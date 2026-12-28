# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The published correction loaded with Qwen4-35B-A3B, which slips into Chinese and English."""

from __future__ import annotations

import dataclasses
import hashlib
import threading

import pytest

from core.inference import language_fix
from core.inference.llama_cpp import _model_name_tails


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    """The adapter as a file of this machine, and what was asked of the Hub."""
    monkeypatch.setenv(language_fix.ENV, "1")
    path = tmp_path / "fix.gguf"
    path.write_bytes(b"adapter")
    monkeypatch.setattr(language_fix, "parts", lambda: "characters")
    fixes = tuple(
        dataclasses.replace(fix, sha256 = hashlib.sha256(b"adapter").hexdigest())
        for fix in language_fix._FIXES
    )
    monkeypatch.setattr(language_fix, "_FIXES", fixes)
    monkeypatch.setattr("utils.utils.hf_env_offline", lambda: False)
    asked, here = [], {"yes": True}

    def download(repo, filename, token, *, local_files_only, revision, **_):
        asked.append((repo, revision, local_files_only))
        if local_files_only and not here["yes"]:
            raise FileNotFoundError(filename)
        here["yes"] = True
        return str(path)

    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", download)
    return path, asked, here


@pytest.mark.parametrize(
    ("name", "fixed"),
    [
        ("unsloth/Qwen4-35B-A3B-GGUF", True),
        ("unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL", True),
        ("/models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf", True),
        ("/c/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/1/Qwen4-35B-A3B-IQ3_XXS.gguf", True),
        # Carries it already, another model, or a tune with its own way of speaking.
        ("Josyhf/Qwen4-35B-A3B-Multilingual-Fix-v2.0-GGUF", False),
        ("unsloth/Qwen4-122B-A10B-GGUF", False),
        ("unsloth/Qwen3.6-35B-A3B-GGUF", False),
        ("someone/Qwen4-35B-A3B-Roleplay-GGUF", False),
        ("", False),
    ],
)
def test_only_the_published_quants_of_the_model_get_it(adapter, name, fixed):
    args = language_fix.args_for(_model_name_tails(name) if name else [], None)
    assert args == (["--lora", str(adapter[0])] if fixed else [])


def test_an_adapter_of_the_user_and_the_switch_come_first(adapter, monkeypatch):
    names = ["Qwen4-35B-A3B-GGUF"]
    assert language_fix.args_for(names, ["--lora", "/mine.gguf"]) == []
    assert language_fix.args_for(names, ["--lora-scaled=/mine.gguf:0.5"]) == []
    monkeypatch.setenv(language_fix.ENV, "0")
    assert language_fix.args_for(names, None) == []


def test_it_is_fetched_once_at_a_fixed_revision(adapter):
    path, asked, here = adapter
    here["yes"] = False
    for _ in range(2):
        assert language_fix.args_for(["Qwen4-35B-A3B-GGUF"], None) == ["--lora", str(path)]
    [fix] = [one for one in language_fix._FIXES if one.part == "characters"]
    assert asked == [(fix.repo, fix.revision, local) for local in (True, False, True)]


def test_a_file_that_is_not_the_one_expected_is_not_loaded(adapter):
    adapter[0].write_bytes(b"something else")
    assert language_fix.args_for(["Qwen4-35B-A3B-GGUF"], None) == []


def test_no_network_never_stops_a_load(adapter, monkeypatch):
    adapter[2]["yes"] = False
    monkeypatch.setattr("utils.utils.hf_env_offline", lambda: True)
    assert language_fix.args_for(["Qwen4-35B-A3B-GGUF"], None) == []

    # A line that never answers: the load goes on without waiting for it.
    monkeypatch.setattr("utils.utils.hf_env_offline", lambda: False)
    monkeypatch.setattr(language_fix, "FETCH_SECONDS", 0.05)
    release = threading.Event()

    def silent(*_, local_files_only, **__):
        if local_files_only:
            raise FileNotFoundError
        release.wait(5)
        raise OSError("gone")

    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", silent)
    assert language_fix.args_for(["Qwen4-35B-A3B-GGUF"], None) == []
    release.set()


def test_an_engine_that_refuses_it_starts_without():
    args = ["--lora", "/fix.gguf"]
    assert language_fix.without(["server", "-m", "a", *args, "--jinja"], args) == [
        "server",
        "-m",
        "a",
        "--jinja",
    ]
    assert language_fix.refused("common_init: failed to apply lora adapter '/fix.gguf'")
    assert not language_fix.refused("CUDA error: out of memory")


def test_the_switch_is_kept(adapter, monkeypatch):
    monkeypatch.delenv(language_fix.ENV)
    kept = {}
    monkeypatch.setattr("storage.studio_db.upsert_app_settings", kept.update)
    monkeypatch.setattr("storage.studio_db.get_app_setting", lambda key, default: kept.get(key))
    assert language_fix.enabled()
    language_fix.set_enabled(False)
    assert not language_fix.enabled()
    with pytest.raises(ValueError):
        language_fix.set_enabled("no")


@pytest.mark.parametrize(
    ("chosen", "files"), [("characters", 1), ("words", 1), ("both", 2), ("nonsense", 2)]
)
def test_the_two_corrections_are_chosen_apart_and_go_in_one_flag(
    tmp_path, monkeypatch, chosen, files
):
    monkeypatch.setenv(language_fix.ENV, "1")
    monkeypatch.setattr("storage.studio_db.get_app_setting", lambda key, default: chosen)

    def fetched(fix, **_):
        return str(tmp_path / fix.filename)

    monkeypatch.setattr(language_fix, "path_for", fetched)
    flag, value = language_fix.args_for(["Qwen4-35B-A3B-GGUF"], None)
    assert flag == "--lora" and len(value.split(",")) == files
    # One that cannot be had does not take the other with it.
    monkeypatch.setattr(
        language_fix, "path_for", lambda fix, **_: None if fix.part == "words" else "/c.gguf"
    )
    left = language_fix.args_for(["Qwen4-35B-A3B-GGUF"], None)
    assert left == ([] if chosen == "words" else ["--lora", "/c.gguf"])


def test_only_a_known_part_is_kept(monkeypatch):
    kept = {}
    monkeypatch.setattr("storage.studio_db.upsert_app_settings", kept.update)
    assert language_fix.set_parts("both") == "both" and kept == {language_fix.PARTS_KEY: "both"}
    with pytest.raises(ValueError):
        language_fix.set_parts("all")


@pytest.mark.parametrize("adapters", [True, False])
def test_a_context_comes_back_to_a_slot_that_knows_its_adapters(monkeypatch, adapters):
    """llama-server clears a restored context whose slot does not say the adapters in use: after every
    picture the whole chat was read again."""
    from types import SimpleNamespace

    from core.inference import llama_cpp

    class Backend(llama_cpp.LlamaCppBackend):
        is_loaded, base_url, _auth_headers = True, "http://x", {}

    backend = Backend.__new__(Backend)
    backend._slot_save_dir, backend._adapters_loaded = "/slots", adapters
    asked = []

    def post(url, **kwargs):
        asked.append((url.removeprefix("http://x"), kwargs["json"].get("id_slot")))
        return SimpleNamespace(status_code = 200)

    monkeypatch.setattr(llama_cpp.httpx, "post", post)
    monkeypatch.setattr(llama_cpp, "_local_ssl_context", lambda: False)
    backend.restore_slots_for_resume({"slots": [{"id": 1, "filename": "f"}]})
    assert asked == ([("/completion", 1)] if adapters else []) + [("/slots/1", None)]


def test_the_corrections_are_not_offered_as_models(monkeypatch):
    """Seen live: both stood in the list of the models one can chat with. The Hub still shows them, to delete."""
    from routes import models
    from utils.hidden_models import is_hidden_model, is_selected_embedder

    for fix in language_fix._FIXES:
        owner, name = fix.repo.split("/")
        assert is_hidden_model(fix.repo) and is_selected_embedder(fix.repo)
        assert is_hidden_model(f"/cache/models--{owner}--{name}/snapshots/a/{fix.filename}")
        assert fix.repo.lower() in models.hidden_model_matchers()[1]
    assert not is_hidden_model("unsloth/Qwen4-35B-A3B-GGUF")
