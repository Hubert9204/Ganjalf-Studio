# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Each caller profile reads only about the tools it was given, at a bounded cost per message."""

from __future__ import annotations

import asyncio
import json

import pytest

from mcp_server import create_studio_mcp
from studio_mcp import surface as text_surface
from studio_mcp.profile import AGENT

# Chat model's per-message read budget; lower it as the surface shrinks, never raise it.
CHAT_BUDGET_CHARS = 48_000


def _texts(profile):
    tools = asyncio.run(create_studio_mcp(profile).list_tools())
    return {t.name: t.to_mcp_tool() for t in tools}


def test_agent_text_still_points_at_load_model():
    tools = _texts(AGENT)
    assert 'load_model(kind="image")' in tools["generate_image"].description
    for name, t in tools.items():
        assert "<<" not in json.dumps([t.description, t.inputSchema, t.outputSchema]), name


@pytest.mark.parametrize(
    "text, tools, expected",
    [
        ("Load <<load_model: with it | on the Image page>>.", {"load_model"}, "Load with it."),
        ("Load <<load_model: with it | on the Image page>>.", set(), "Load on the Image page."),
        ("Done.<<cancel: Stop it with cancel(kind='video').>>", set(), "Done."),
        (
            "Save a .csv, .json or .parquet file<<datasets: here>>.",
            set(),
            "Save a .csv, .json or .parquet file.",
        ),
        (
            "Not known yet<<load_model: , so pass the kind>>.",
            {"load_model"},
            "Not known yet, so pass the kind.",
        ),
        ("Not known yet<<load_model: , so pass the kind>>.", set(), "Not known yet."),
    ],
)
def test_render(text, tools, expected):
    assert text_surface.render(text, tools) == expected
