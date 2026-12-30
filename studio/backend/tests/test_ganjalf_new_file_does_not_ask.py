"""A new file in the chat's folder is written without asking in "Approve for me"; nothing else changes."""

import os

import pytest

from core.inference import permission_rules, tools
from state.tool_policy import needs_tool_confirmation


@pytest.fixture
def folder(tmp_path, monkeypatch):
    here = tmp_path / "chat"
    here.mkdir()
    (here / "notes.txt").write_text("mine\n")
    (here / "empty.txt").write_text("")
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(here))
    monkeypatch.setattr(permission_rules, "workspace_root", lambda: tmp_path / "ws")
    return here


def _asks(
    arguments,
    mode = "auto",
    session = "a",
    confirm = True,
) -> bool:
    return needs_tool_confirmation(
        confirm_tool_calls = confirm,
        bypass_permissions = False,
        permission_mode = mode,
        name = "edit_file",
        arguments = arguments,
        session_id = session,
    )


@pytest.mark.parametrize(
    "arguments",
    [
        {"path": "guide.md", "content": "Ciao\n"},
        {"path": "src/deep/main.py", "content": "print(1)\n"},
        {"path": "a.py", "edits": [{"old_string": "", "new_string": "x = 1\n"}]},
        {"path": "/mnt/data/table.csv", "content": "a,b\n"},  # a habit: it lands in the folder
    ],
)
def test_a_new_file_in_the_folder_does_not_ask(folder, arguments):
    assert _asks(arguments) is False
    assert _asks(arguments, mode = "ask") is True
    assert _asks(arguments, session = None) is True


@pytest.mark.parametrize(
    "arguments",
    [
        {"path": "notes.txt", "content": "other\n"},
        {"path": "NEW/../notes.txt", "content": "other\n"},
        {"path": "empty.txt", "content": "x"},
        {"path": "notes.txt", "edits": [{"old_string": "mine", "new_string": "x"}]},
        {"path": "new.txt", "edits": [{"old_string": "a", "new_string": "b"}]},
        {"path": "new.txt", "old_string": "a", "new_string": "b"},
        {"path": "new.txt"},
        {"path": "", "content": "x"},
        {"path": "../out.txt", "content": "x"},
        {"path": "/etc/cron.d/job", "content": "x"},
        {"path": ".git/hooks/pre-commit", "content": "x"},
        {"path": "web/.env", "content": "x"},
        {"path": ".ganjalf/plugins/a.json", "content": "x"},
        {"path": "AGENTS.md", "content": "x"},
        "not an object",
    ],
)
def test_everything_else_still_asks(folder, arguments):
    assert _asks(arguments) is True


@pytest.mark.skipif(os.name == "nt", reason = "links need a privilege on Windows")
def test_a_link_is_not_a_new_file(folder, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (folder / "out").symlink_to(outside)
    (folder / "dangling.txt").symlink_to(folder / "not-there.txt")
    assert _asks({"path": "out/new.txt", "content": "x"}) is True
    assert _asks({"path": "dangling.txt", "content": "x"}) is True


def test_a_file_that_appears_meanwhile_is_judged_again(folder):
    call = {"path": "later.txt", "content": "x"}
    assert _asks(call) is False
    (folder / "later.txt").write_text("somebody's\n")
    assert _asks(call) is True
