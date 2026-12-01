# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every `unsloth` invocation (`--version`, `--help`, the `studio` launcher) imports all command
modules, so their module scope stays lean: YAML, asyncio and rich load where they are used."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFERRED = ("yaml", "asyncio", "rich.console")


def _child_json(code: str):
    # cwd alone does not select this checkout under PYTHONSAFEPATH=1, so put it first on sys.path.
    probe = f"import json, sys\nsys.path.insert(0, {str(_REPO_ROOT)!r})\n{code}\n"
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output = True,
        text = True,
        # The CLI writes UTF-8 on Windows (rich box drawing in help); the locale codec is cp1252 there.
        encoding = "utf-8",
        errors = "replace",
        cwd = str(_REPO_ROOT),
        timeout = 300,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def _deferred_loaded_by(statement: str) -> set[str]:
    return set(
        _child_json(
            f"{statement}\n"
            f"print(json.dumps(sorted(m for m in {DEFERRED!r} if m in sys.modules)))"
        )
    )


def test_importing_the_cli_does_not_load_deferred_modules():
    # Only what the CLI itself adds counts: typer, click or pydantic may load these on some versions.
    preloaded = _deferred_loaded_by("import typer, click, pydantic")
    assert _deferred_loaded_by("import unsloth_cli") - preloaded == set()


_MODELS = "(c.DataConfig, c.TrainingConfig, c.LoraConfig, c.LoggingConfig, c.Config)"
