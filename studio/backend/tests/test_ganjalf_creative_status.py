# SPDX-License-Identifier: AGPL-3.0-only
"""What Creative Studio is doing, in words: a storyboard takes minutes, and the page only named the tool."""

import re
from pathlib import Path

import pytest

from core.inference.tool_loop_controller import status_for_tool

PAGE = Path(__file__).parents[2] / "frontend/src/features/chat/utils/tool-status.ts"


@pytest.mark.parametrize(
    "tool, arguments, said",
    [
        (
            "creative_pipeline",
            {"action": "storyboard"},
            "Preparing the storyboard, which a reviewer reads first",
        ),
        ("creative_pipeline", {"action": "run"}, "Making the film and checking it"),
        (
            "creative_pipeline",
            {"action": "variant", "format": "1080x1920"},
            "Making the film in another format and checking it",
        ),
        ("creative_pipeline", {}, "Looking at how the film stands"),
        (
            "creative_generate",
            {"kind": "video", "params": {"prompt": "snow \n falls"}},
            "Generating video: snow falls",
        ),
        (
            "creative_generate",
            {"kind": "voice", "params": {"text": "ciao"}},
            "Generating voice: ciao",
        ),
        ("creative_generate", {"kind": "?", "params": "x"}, "Generating media: "),
        ("creative_suite", {"app": "soundcraft", "action": "run"}, "Working in: soundcraft"),
        ("creative_app", {"capability": "audio.mix"}, "Working in: audio.mix"),
        ("creative_cad", {"name": "hook"}, "Drawing the part: hook"),
    ],
)
def test_the_work_is_said_in_words(tool, arguments, said):
    assert status_for_tool(tool, arguments) == said
    # The page translates the sentences it knows: one reworded here must be reworded there.
    known = [re.compile(p) for p in re.findall(r"\[/(\^.+?)/, \"chatUi", PAGE.read_text("utf-8"))]
    assert any(pattern.search(said) for pattern in known), said
