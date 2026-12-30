# SPDX-License-Identifier: AGPL-3.0-only
"""A script of the chat's folder that a command runs is judged by what it holds."""

import pytest

from core.inference import scripts_run, tools
from state.tool_policy import needs_tool_confirmation


@pytest.fixture
def folder(tmp_path, monkeypatch):
    chat = tmp_path / "chat"
    (chat / "sub").mkdir(parents = True)
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(chat))
    for name, text in {
        "bad.sh": "#!/bin/bash\n# tidy\nrm -rf /home/u/things\n",
        "sub/bad.sh": "rm -rf /home/u/things\n",
        "notes.txt": "sudo ls\n",
        "good.sh": "#!/bin/bash\nset -e\necho ciao\nls\n",
        "calls.sh": "echo a\nbash bad.sh\n",
        "round.sh": "bash round.sh\n",
        "bad.py": "import shutil\nshutil.rmtree('/home/u/things')\n",
        "good.py": "print(1 + 1)\n",
        "tool": "#!/usr/bin/env python3\nimport shutil\nshutil.rmtree('/home/u/things')\n",
        "page.js": "// node\nconsole.log(1)\n",
    }.items():
        (chat / name).write_text(text)
    (chat / "a.out").write_bytes(b"\x7fELF\0rm -rf /home/u")
    return chat


def asks(command: str, mode: str = "auto") -> bool:
    return needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = mode,
        name = "terminal",
        arguments = {"command": command},
        session_id = "chat",
    )


@pytest.mark.parametrize(
    "command",
    [
        "bash bad.sh",
        "sh ./bad.sh now",
        "bash -x bad.sh",
        "bash -e -o pipefail bad.sh",
        "source bad.sh",
        ". ./bad.sh",
        "sh < bad.sh",
        "./bad.sh",
        "bash notes.txt",
        "cd sub && bash bad.sh",
        "cd sub\n./bad.sh",
        "echo a; timeout -k 5 20 bash bad.sh",
        "nohup nice -n 5 bash bad.sh > log 2>&1 &",
        "X=1 bash bad.sh",
        "env X=1 bash bad.sh",
        "if true; then bash bad.sh; fi",
        "# tidy\nbash bad.sh",
        "bash calls.sh",
        "python3 bad.py",
        "python3 -u bad.py",
        "python -m bad",
        "./tool",
        # Which one cannot be told.
        "for f in *.sh; do bash $f; done",
        "bash *.sh",
    ],
)
def test_a_script_that_would_ask_if_it_was_typed_asks(folder, command):
    assert not tools.is_high_risk_tool_call("terminal", {"command": command}) or "$" in command
    assert asks(command)


@pytest.mark.parametrize(
    "command",
    [
        "bash good.sh",
        "./good.sh && ls",
        "bash round.sh",
        "python3 good.py",
        "python3 good.py < notes.txt",
        "cat bad.sh",
        "wc -l bad.sh bad.py",
        "bash missing.sh",
        "./a.out",
        "node page.js",
        "python3 -m json.tool notes.txt",
        "echo 'bash bad.sh'",
    ],
)
def test_the_others_do_not(folder, command):
    assert not asks(command)


def test_a_script_too_long_to_read_asks(folder):
    (folder / "long.sh").write_text("echo a\n" * 40_000)
    assert asks("bash long.sh")


def test_a_script_outside_is_left_to_the_check_of_paths(folder):
    (folder.parent / "out.sh").write_text("rm -rf /home/u\n")
    (folder / "link.sh").symlink_to(folder.parent / "out.sh")
    assert asks("bash ../out.sh")  # the path itself
    # A link out of the folder is not opened to be judged.
    assert scripts_run._inside(str(folder), str(folder), "link.sh") is None


def test_the_other_modes_are_as_they_were(folder):
    assert asks("bash good.sh", mode = "ask")
