# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf follows its own path: no automatic llama.cpp release checks, a pinned unsloth-zoo, and a
launcher that keeps the installed llama.cpp on reinstall."""

import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def test_release_checks_are_off_unless_asked(monkeypatch):
    from utils.prebuilt import freshness_flow as flow

    calls = []

    def fetch(repo):
        calls.append(repo)
        return "b1"

    kwargs = dict(
        force_refresh = True,
        memo = {},
        cache_dir = lambda: Path("/nonexistent"),
        fetch = fetch,
        save = lambda r, t: None,
    )
    monkeypatch.delenv("GANJALF_LLAMA_UPDATE_CHECK", raising = False)
    assert flow.latest_published_release("unslothai/llama.cpp", **kwargs) is None
    assert (
        flow.latest_release_assets(
            "unslothai/llama.cpp", force_refresh = True, memo = {}, fetch = lambda r: {"a": 1}
        )
        is None
    )
    assert calls == []
    monkeypatch.setenv("GANJALF_LLAMA_UPDATE_CHECK", "1")
    assert flow.latest_published_release("unslothai/llama.cpp", **kwargs) == "b1"


def test_unsloth_zoo_is_pinned_not_main(monkeypatch):
    sys.path.insert(0, str(REPO / "studio"))
    import install_python_stack as ips

    monkeypatch.delenv("UNSLOTH_ZOO_REF", raising = False)
    assert re.fullmatch(r"[0-9a-f]{40}", ips.GANJALF_UNSLOTH_ZOO_REF)
    assert ips._unsloth_zoo_git_spec().endswith("@" + ips.GANJALF_UNSLOTH_ZOO_REF)
    install_sh = (REPO / "install.sh").read_text(encoding = "utf-8")
    assert f'_ZOO_REF="${{UNSLOTH_ZOO_REF:-{ips.GANJALF_UNSLOTH_ZOO_REF}}}"' in install_sh
    dockerfile = (REPO / "docker" / "Dockerfile.studio").read_text(encoding = "utf-8")
    assert f"ARG UNSLOTH_STUDIO_ZOO_REF={ips.GANJALF_UNSLOTH_ZOO_REF}" in dockerfile


def test_the_launcher_keeps_the_installed_llama_cpp():
    launcher = (REPO / "scripts" / "ganjalf-launch.sh").read_text(encoding = "utf-8")
    assert 'export UNSLOTH_LLAMA_KEEP_PREBUILT="${UNSLOTH_LLAMA_KEEP_PREBUILT:-1}"' in launcher
