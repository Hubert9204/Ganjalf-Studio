# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: with GANJALF_TRAINING unset, Studio mounts no training, dataset, recipe or fine-tuning
route, says so in /api/health, and keeps chat, models and export."""

import os
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent

PROBE = r"""
import json, main
# Included routers are not flattened into app.routes: read the paths from the schema.
print(json.dumps(sorted(main.app.openapi()["paths"])))
"""


def _routes(env_value):
    env = {k: v for k, v in os.environ.items() if k != "GANJALF_TRAINING"}
    if env_value is not None:
        env["GANJALF_TRAINING"] = env_value
    env["PYTHONIOENCODING"] = "utf-8"
    done = subprocess.run(
        [sys.executable, "-c", PROBE],
        cwd = BACKEND,
        env = env,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        timeout = 600,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    import json

    return json.loads(done.stdout.strip().splitlines()[-1])


def test_training_switch_reads_the_environment(monkeypatch):
    from utils.ganjalf_training import training_enabled

    monkeypatch.delenv("GANJALF_TRAINING", raising = False)
    assert training_enabled() is False
    for value in ("1", "true", "on"):
        monkeypatch.setenv("GANJALF_TRAINING", value)
        assert training_enabled() is True
    monkeypatch.setenv("GANJALF_TRAINING", "0")
    assert training_enabled() is False


def test_training_routes_are_not_mounted_by_default():
    off = _routes(None)
    on = _routes("1")
    gated = ("/api/train", "/api/datasets", "/api/data-recipe", "/v1/fine_tuning")
    assert not [p for p in off if p.startswith(gated)]
    assert any(p.startswith("/api/train") for p in on)
    assert any(p.startswith("/v1/fine_tuning") for p in on)
    for kept in (
        "/api/inference",
        "/v1/chat/completions",
        "/v1/messages",
        "/api/models",
        "/api/export",
        "/api/rag",
    ):
        assert any(p.startswith(kept) for p in off), kept
