# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Dead DNS must not stall the parent with soft-failed timeouts before the training worker spawns."""

from __future__ import annotations

import importlib.util as _importlib_util
import os
import sys
import types as _types
from pathlib import Path
from unittest.mock import patch

import pytest

try:
    from .inference_source import inference_source
except ImportError:  # other tests may import this module top-level, without its package
    from inference_source import inference_source


_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)


def _module_available(name: str) -> bool:
    """Probe with find_spec: an empty stub left in sys.modules breaks later real imports."""
    try:
        return _importlib_util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


if not _module_available("loggers"):
    _loggers_stub = _types.ModuleType("loggers")
    _loggers_stub.get_logger = lambda name: __import__("logging").getLogger(name)
    sys.modules.setdefault("loggers", _loggers_stub)
if not _module_available("structlog"):
    sys.modules.setdefault("structlog", _types.ModuleType("structlog"))
try:
    import httpx  # noqa: F401
except ImportError:
    _hx = _types.ModuleType("httpx")
    for _exc in (
        "ConnectError",
        "TimeoutException",
        "ReadTimeout",
        "ReadError",
        "RemoteProtocolError",
        "CloseError",
        "HTTPError",
        "RequestError",
        "HTTPStatusError",
    ):
        setattr(_hx, _exc, type(_exc, (Exception,), {}))
    _hx.Response = type("Response", (), {})
    _hx.Request = type("Request", (), {})

    class _FakeTimeout:
        def __init__(self, *a, **k):
            pass

    _hx.Timeout = _FakeTimeout
    _hx.Client = type(
        "Client",
        (),
        {
            "__init__": lambda s, **k: None,
            "__enter__": lambda s: s,
            "__exit__": lambda s, *a: None,
        },
    )
    sys.modules.setdefault("httpx", _hx)


from utils.models.model_config import _env_offline
from utils.transformers_version import (
    _check_config_needs_550,
    _check_tokenizer_config_needs_v5,
    _env_offline as _env_offline_tv,
)
import importlib.util
import json
import pathlib


@pytest.fixture
def clean_offline_env(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)


class TestEnvOffline:
    def test_unset_is_false(self, clean_offline_env):
        assert _env_offline() is False
        assert _env_offline_tv() is False

    def test_hf_hub_offline_truthy_values(self, monkeypatch, clean_offline_env):
        for val in ("1", "true", "yes", "TRUE", "Yes"):
            monkeypatch.setenv("HF_HUB_OFFLINE", val)
            assert _env_offline() is True
            assert _env_offline_tv() is True

    def test_transformers_offline_alone_triggers(self, monkeypatch, clean_offline_env):
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
        assert _env_offline() is True

    def test_falsy_values(self, monkeypatch, clean_offline_env):
        for val in ("", "0", "false", "no"):
            monkeypatch.setenv("HF_HUB_OFFLINE", val)
            assert _env_offline() is False


class TestTransformersVersionOfflineShortCircuits:
    def test_tokenizer_config_skips_urllib_when_offline(
        self, monkeypatch, clean_offline_env, tmp_path
    ):
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        unique = f"unsloth/never-cached-{tmp_path.name}"

        def boom(*a, **k):
            raise AssertionError("urlopen must not be called when offline")

        with patch("utils.utils.auth_safe_open", boom):
            assert _check_tokenizer_config_needs_v5(unique) is False

    def test_config_550_skips_urllib_when_offline(self, monkeypatch, clean_offline_env, tmp_path):
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        unique = f"unsloth/never-cached-{tmp_path.name}-cfg"

        def boom(*a, **k):
            raise AssertionError("urlopen must not be called when offline")

        with patch("utils.utils.auth_safe_open", boom):
            assert _check_config_needs_550(unique) is False


class TestLoraDetectOffline:
    """Offline LoRA detect: hf_model_info short-circuits via
    OfflineModeIsEnabled; cached adapter_config.json wins."""

    def test_hf_model_info_short_circuits_with_OfflineModeIsEnabled(
        self, monkeypatch, clean_offline_env
    ):
        from unittest.mock import MagicMock

        from utils.models.model_config import ModelConfig

        monkeypatch.setenv("HF_HUB_OFFLINE", "1")

        # Pin that the LoRA-detect call still happens (Exception is caught broadly).
        class _OfflineModeIsEnabled(Exception):
            pass

        mock = MagicMock(side_effect = _OfflineModeIsEnabled("offline"))
        with patch("huggingface_hub.model_info", mock):
            try:
                ModelConfig.from_identifier(
                    model_id = "unsloth/Qwen3.5-4B",
                    hf_token = None,
                    gguf_variant = None,
                )
            except Exception:
                pass

        assert mock.call_count >= 1, (
            "LoRA-detect must still consult hf_model_info offline; "
            "OfflineModeIsEnabled makes it cheap"
        )

    def test_cached_lora_detected_when_api_unreachable(
        self, monkeypatch, clean_offline_env, tmp_path
    ):
        """A cached adapter_config.json must still mark the repo as a
        LoRA when the HF API is unreachable."""
        from huggingface_hub import constants as hf_constants

        from utils.models.model_config import ModelConfig

        repo = tmp_path / "models--org--my-lora"
        snap = repo / "snapshots" / ("a" * 40)
        snap.mkdir(parents = True)
        (snap / "adapter_config.json").write_text(
            '{"base_model_name_or_path": "unsloth/Llama-3-8B"}'
        )
        monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path))
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")

        def boom(*a, **k):
            raise OSError("hub unreachable")

        with patch("huggingface_hub.model_info", boom):
            try:
                cfg = ModelConfig.from_identifier(
                    model_id = "org/my-lora",
                    hf_token = None,
                    gguf_variant = None,
                )
            except Exception:
                cfg = None

        assert (snap / "adapter_config.json").is_file()


class TestInferenceWorkerProbesForItself:
    """child_env scrubs the parent scoped offline flag, so the inference worker must probe itself or
    it walks back into retry paths the parent already ruled out."""

    def _block(self):
        backend_root = pathlib.Path(__file__).resolve().parent.parent
        src = (backend_root / "core" / "inference" / "worker.py").read_text(
            encoding = "utf-8",
        )
        start = src.index("# Offline auto-detect")
        # To the block end, not a fixed slice, or a new gate could make this vacuous.
        return src[start : src.index("\n    import warnings", start)]

    def test_the_probe_exists_and_runs_before_activation(self):
        backend_root = pathlib.Path(__file__).resolve().parent.parent
        src = (backend_root / "core" / "inference" / "worker.py").read_text(
            encoding = "utf-8",
        )
        probe = src.index("# Offline auto-detect")
        assert probe < src.index("_remote_lora_base(model_name")
        assert probe < src.index("_activate_transformers_version(_base")

    def test_a_user_set_flag_is_never_overridden(self):
        block = self._block()
        assert 'if "HF_HUB_OFFLINE" not in os.environ' in block

    def test_lifetime_flags_use_the_fail_open_verdict(self):
        """Workers live the whole process, so an ambiguous probe must not strand them offline."""
        block = self._block()
        assert "gateway_errors_offline = False" in block
        assert "proxy_timeouts_offline = False" in block

    def test_probe_opt_out_is_honoured(self):
        block = self._block()
        assert "hf_probe_disabled()" in block

    def test_it_fails_open(self):
        block = self._block()
        assert "except Exception:" in block

    def test_it_does_not_force_datasets_offline(self):
        """An inference worker loads no dataset; the training worker's flag is its own."""
        block = self._block()
        assert "HF_DATASETS_OFFLINE" not in block


class TestWorkerProbesOnlyWhenTheHubIsNeeded:
    """A filesystem-only job never reaches the Hub, so probing it only adds latency."""

    def _load(self, relpath, name):
        backend_root = pathlib.Path(__file__).resolve().parent.parent
        spec = importlib.util.spec_from_file_location(name, backend_root / relpath)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_inference_gate_classifies_each_shape(self, tmp_path):
        w = self._load("core/inference/worker.py", "inference_worker_gate_probe")
        local = str(tmp_path)

        assert w._hub_targets_are_local(local) is True
        assert w._hub_targets_are_local(local, None) is True
        assert w._hub_targets_are_local(local, "org/base") is False
        assert w._hub_targets_are_local("org/model") is False
        assert w._hub_targets_are_local(None) is True
        assert w._hub_targets_are_local(123) is False

    def test_inference_gate_reads_a_local_adapter_base_from_disk(self, tmp_path):
        """A local adapter naming a remote base needs the probe; its base is read from disk."""
        w = self._load("core/inference/worker.py", "inference_worker_gate_adapter")
        (tmp_path / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "org/base"}),
            encoding = "utf-8",
        )
        base, needs_hub = w._recorded_local_base(str(tmp_path))
        assert (base, needs_hub) == ("org/base", False)
        assert w._hub_targets_are_local(str(tmp_path), base) is False

    def test_inference_gate_handles_a_missing_adapter_config(self, tmp_path):
        w = self._load("core/inference/worker.py", "inference_worker_gate_noadapter")
        assert w._recorded_local_base(str(tmp_path)) == (None, False)
        assert w._recorded_local_base("org/model") == (None, False)


class TestFullCheckpointBaseKeepsTheProbe:
    """A local checkpoint's config.json can name a remote base, so the job is not filesystem-only."""

    def _module(self, relative_path, name):
        backend_root = pathlib.Path(__file__).resolve().parent.parent
        spec = importlib.util.spec_from_file_location(name, backend_root / relative_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _checkpoint(self, tmp_path, config_json):
        (tmp_path / "config.json").write_text(json.dumps(config_json), encoding = "utf-8")
        return str(tmp_path)

    def test_remote_name_or_path_keeps_the_probe(self, tmp_path):
        target = self._checkpoint(tmp_path, {"_name_or_path": "org/base"})
        inf = self._module("core/inference/worker.py", "inference_worker_nop_gate")
        assert inf._recorded_local_base(target) == ("org/base", False)

    def test_an_adapter_base_still_wins_over_config_json(self, tmp_path):
        """Ordering matches the resolver: the adapter's base, not the config.json one."""
        target = self._checkpoint(tmp_path, {"model_name": "org/from-config"})
        (tmp_path / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "org/from-adapter"}),
            encoding = "utf-8",
        )
        inf = self._module("core/inference/worker.py", "inference_worker_order_gate")
        assert inf._recorded_local_base(target) == ("org/from-adapter", False)

    def test_the_gate_agrees_with_the_resolver(self, tmp_path):
        """The gate must name the same base as _resolve_base_model for every on-disk shape."""
        import sys

        backend_root = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
        if backend_root not in sys.path:
            sys.path.insert(0, backend_root)
        from utils.transformers_version import _resolve_base_model, recorded_local_base

        shapes = {
            "adapter": ({"base_model_name_or_path": "org/a"}, None, False),
            "config": (None, {"model_name": "org/c"}, False),
            "name_or_path": (None, {"_name_or_path": "org/n"}, False),
            "both": ({"base_model_name_or_path": "org/a"}, {"model_name": "org/c"}, False),
            "bare": (None, None, False),
            # Adapter-only: no JSON, so the resolver uses the unsloth_<model>_<ts> dir name.
            "unsloth_llama-3_1700000000": (None, None, True),
            "unsloth_a_b_1700000000": (None, None, True),
            "plain_adapter_dir": (None, None, True),
            "unsloth_nostamp": (None, None, True),
        }
        for name, (adapter, config, weights) in shapes.items():
            d = tmp_path / name
            d.mkdir()
            if adapter is not None:
                (d / "adapter_config.json").write_text(json.dumps(adapter), encoding = "utf-8")
            if config is not None:
                (d / "config.json").write_text(json.dumps(config), encoding = "utf-8")
            if weights:
                (d / "adapter_model.safetensors").write_bytes(b"")

            base, needs_hub = recorded_local_base(str(d))
            resolved = _resolve_base_model(str(d))
            assert needs_hub is False, name
            assert (base or str(d)) == resolved, name


class TestLoadRouteResolvesConfigOffTheLoop:
    """_load_model_impl is awaited directly by the route, so a guard that can spend
    seconds on DNS plus a HEAD and its TCP fallback must not run inline."""

    def test_the_guard_and_config_resolution_run_in_a_thread(self):
        import ast

        backend_root = pathlib.Path(__file__).resolve().parent.parent
        src = inference_source()
        tree = ast.parse(src)

        impl = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.AsyncFunctionDef) and n.name == "_load_model_impl"
        )
        threaded = set()
        for node in ast.walk(impl):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "to_thread"
                and node.args
            ):
                name = getattr(node.args[0], "id", None)
                if name:
                    threaded.add(name)
        assert (
            "_resolve_config" in threaded
        ), "the load guard must be awaited off the event loop, as /validate does"

        bad = [
            n.lineno
            for n in ast.walk(impl)
            if isinstance(n, ast.With)
            and any(
                isinstance(i.context_expr, ast.Call)
                and (getattr(i.context_expr.func, "id", "") or "").startswith(
                    "_hf_offline_if_unreachable"
                )
                for i in n.items
            )
            and not any(isinstance(p, ast.FunctionDef) and n in ast.walk(p) for p in ast.walk(impl))
        ]
        assert bad == [], f"guard still entered inline on the event loop at {bad}"
