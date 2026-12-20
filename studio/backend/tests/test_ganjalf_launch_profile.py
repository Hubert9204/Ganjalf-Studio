# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GANJALF_PROFILE in scripts/ganjalf-launch.sh: remote installs without the local runtimes."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
LAUNCHER = REPO / "scripts" / "ganjalf-launch.sh"
SETUP = REPO / "studio" / "setup.sh"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason = "a bash launcher"
)

# A stand-in for install.sh that records how it was called, and an `unsloth` that exits at
# once, so the launcher stops right after installing ("The server stopped before it was ready").
_FAKE_INSTALL = """#!/usr/bin/env bash
{
  echo "args=$*"
  for name in UNSLOTH_NO_TORCH UNSLOTH_SKIP_LLAMA_INSTALL UNSLOTH_SKIP_WHISPER_INSTALL \\
              UNSLOTH_SKIP_AUDIO_CPP_INSTALL UNSLOTH_LLAMA_KEEP_PREBUILT UNSLOTH_LLAMA_RELEASE_TAG; do
    echo "$name=${!name:-}"
  done
} >> "$INSTALL_LOG"
mkdir -p "$UNSLOTH_STUDIO_HOME/unsloth_studio/bin"
printf '#!/usr/bin/env bash\\nexit 0\\n' > "$UNSLOTH_STUDIO_HOME/unsloth_studio/bin/unsloth"
chmod +x "$UNSLOTH_STUDIO_HOME/unsloth_studio/bin/unsloth"
"""


@pytest.fixture
def checkout(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents = True)
    shutil.copy(LAUNCHER, repo / "scripts" / "ganjalf-launch.sh")
    (repo / "install.sh").write_text(_FAKE_INSTALL)
    return repo


def _launch(checkout: Path, tmp_path: Path, **env: str) -> list[dict[str, str]]:
    log = tmp_path / "install.log"
    home = tmp_path / "home"
    home.mkdir(exist_ok = True)
    run_env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("GANJALF_", "UNSLOTH_"))
    }
    run_env.update(
        HOME = str(home),
        GANJALF_HOME = str(tmp_path / "studio-home"),
        GANJALF_NO_BROWSER = "1",
        GANJALF_PAGE_CHECK = "0",
        GANJALF_PORT = "18877",
        INSTALL_LOG = str(log),
        **env,
    )
    subprocess.run(
        ["bash", str(checkout / "scripts" / "ganjalf-launch.sh")],
        env = run_env,
        capture_output = True,
        text = True,
        timeout = 60,
    )
    if not log.exists():
        return []
    runs: list[dict[str, str]] = []
    for line in log.read_text().splitlines():
        key, _, value = line.partition("=")
        if key == "args":
            runs.append({})
        runs[-1][key] = value
    return runs


def test_the_default_profile_installs_everything(checkout, tmp_path):
    runs = _launch(checkout, tmp_path)
    assert len(runs) == 1
    assert runs[0]["args"] == "--local"
    assert runs[0]["UNSLOTH_NO_TORCH"] == "" and runs[0]["UNSLOTH_SKIP_LLAMA_INSTALL"] == ""
    assert (tmp_path / "studio-home" / ".ganjalf-profile").read_text().strip() == "local"
    # A normal local install does not pin the engine, but permits future compatible releases.
    marker = (tmp_path / "studio-home" / ".ganjalf-installed").read_text().strip()
    assert marker == "unknown"
    assert runs[0]["UNSLOTH_LLAMA_KEEP_PREBUILT"] == "0"
    assert runs[0]["UNSLOTH_LLAMA_RELEASE_TAG"] == ""
    # Nothing changed: no second install.
    assert len(_launch(checkout, tmp_path)) == 1


def test_an_explicit_pin_and_rollback_install_only_once(checkout, tmp_path):
    for index, tag in enumerate(("b13171-mix-fb9792b", "b12966-mix-e49c75f"), 1):
        runs = _launch(checkout, tmp_path, GANJALF_LLAMA_RELEASE_TAG = tag)
        assert len(runs) == index
        assert runs[-1]["UNSLOTH_LLAMA_RELEASE_TAG"] == tag
        assert (
            tmp_path / "studio-home" / ".ganjalf-installed"
        ).read_text().strip() == f"unknown llama={tag}"
        assert len(_launch(checkout, tmp_path, GANJALF_LLAMA_RELEASE_TAG = tag)) == index
    runs = _launch(checkout, tmp_path, UNSLOTH_LLAMA_KEEP_PREBUILT = "1")
    assert len(runs) == 3 and runs[-1]["UNSLOTH_LLAMA_KEEP_PREBUILT"] == "1"
    assert runs[-1]["UNSLOTH_LLAMA_RELEASE_TAG"] == ""
    assert len(_launch(checkout, tmp_path)) == 3


def test_an_empty_llama_pin_keeps_the_plain_local_marker(checkout, tmp_path):
    _launch(checkout, tmp_path, GANJALF_LLAMA_RELEASE_TAG = "")
    assert (tmp_path / "studio-home" / ".ganjalf-installed").read_text().strip() == "unknown"


def test_the_remote_profile_skips_the_local_runtimes_and_is_remembered(checkout, tmp_path):
    runs = _launch(checkout, tmp_path, GANJALF_PROFILE = "remote")
    assert len(runs) == 1
    for name in (
        "UNSLOTH_NO_TORCH",
        "UNSLOTH_SKIP_LLAMA_INSTALL",
        "UNSLOTH_SKIP_WHISPER_INSTALL",
        "UNSLOTH_SKIP_AUDIO_CPP_INSTALL",
    ):
        assert runs[0][name] == "1", name
    # A plain launch later keeps the remote install as it is.
    assert len(_launch(checkout, tmp_path)) == 1
    # Asking for local installs the rest over it.
    runs = _launch(checkout, tmp_path, GANJALF_PROFILE = "local")
    assert len(runs) == 2 and runs[1]["UNSLOTH_NO_TORCH"] == ""
    assert (tmp_path / "studio-home" / ".ganjalf-profile").read_text().strip() == "local"


def test_an_unknown_profile_is_refused_before_installing(checkout, tmp_path):
    assert _launch(checkout, tmp_path, GANJALF_PROFILE = "cloud") == []


def test_setup_skips_llama_cpp_without_reporting_it_degraded():
    """The skip takes the linked-tree path, which every later llama.cpp step stands aside for."""
    text = SETUP.read_text(encoding = "utf-8")
    start = text.index('if [ "${UNSLOTH_SKIP_LLAMA_INSTALL:-0}" = "1" ]')
    branch = text[start : text.index("\nfi\n", start)]
    for line in (
        "_LOCAL_LLAMA_CPP_LINKED=true",
        "_NEED_LLAMA_SOURCE_BUILD=false",
        "_SKIP_PREBUILT_INSTALL=true",
    ):
        assert line in branch, line
    assert "_LLAMA_CPP_DEGRADED=true" not in branch
