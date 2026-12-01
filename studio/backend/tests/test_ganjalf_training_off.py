# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf has no training: no training, dataset, recipe or fine-tuning route, /api/health says
training_enabled is false, and the GPU utilization snapshot lives under /api/system."""

import json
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


def test_no_training_routes_and_the_gpu_snapshot_moved():
    env = dict(os.environ, PYTHONIOENCODING = "utf-8")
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
    paths = json.loads(done.stdout.strip().splitlines()[-1])
    gone = ("/api/train", "/api/datasets", "/api/data-recipe", "/v1/fine_tuning")
    assert not [p for p in paths if p.startswith(gone)]
    assert "/api/system/gpu-utilization" in paths
    for kept in (
        "/api/inference",
        "/v1/chat/completions",
        "/v1/messages",
        "/api/models",
        "/api/export",
        "/api/rag",
    ):
        assert any(p.startswith(kept) for p in paths), kept


def test_the_training_package_is_gone():
    assert not (BACKEND / "core" / "training").exists()
    # Only the oxc-validator npm package stays: the chat's React preview compiles with it.
    assert [p.name for p in (BACKEND / "core" / "data_recipe").iterdir()] == ["oxc-validator"]
    assert (BACKEND / "core" / "account_jobs.py").is_file()
