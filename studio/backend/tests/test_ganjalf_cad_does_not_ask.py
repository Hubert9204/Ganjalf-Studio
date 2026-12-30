# SPDX-License-Identifier: AGPL-3.0-only
"""Somebody who asked for a bracket had to allow the reading of a guide. In "Approve for me" the CAD tool asks as
Python would: for what a script does, not because it is a CAD tool."""

import pytest

from core.inference.tools import is_high_risk_tool_call
from state.tool_policy import needs_tool_confirmation


def _asks(
    name,
    arguments,
    mode = "auto",
):
    return needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = mode,
        name = name,
        arguments = arguments,
    )


@pytest.mark.parametrize(
    "arguments",
    [
        {"action": "guide"},
        {"action": "guide", "query": "own drawing"},
        {"action": "reference", "query": "ball bearing"},
        {"action": "build", "name": "hook", "ready": {"shape": "hook", "reach": 50}},
        {"action": "build", "name": "hook"},
        {
            "action": "build",
            "name": "hook",
            "code": "from build123d import *\nresult = Box(10, 20, 5)",
        },
    ],
)
def test_drawing_in_the_chats_folder_does_not_ask(arguments):
    assert not _asks("creative_cad", arguments)
    assert _asks("creative_cad", arguments, mode = "ask")


@pytest.mark.parametrize(
    "code",
    [
        "import shutil\nshutil.rmtree('conti')",
        "print(open('/etc/shadow').read())",
        "import subprocess\nsubprocess.run(['sudo', 'ls'])",
    ],
)
def test_a_script_that_would_ask_in_python_asks_here_too(code):
    assert is_high_risk_tool_call("python", {"code": code})
    assert _asks("creative_cad", {"action": "build", "name": "a", "code": code})


def test_what_is_not_known_still_asks():
    assert _asks("creative_cad", {"action": "erase"}) and _asks("creative_cad", {})
    assert not _asks("game_studio", {"action": "guide"}) and _asks(
        "game_studio", {"action": "create"}
    )
