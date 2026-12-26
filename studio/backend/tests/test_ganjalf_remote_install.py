# SPDX-License-Identifier: AGPL-3.0-only
"""scripts/ganjalf-remote-install.sh: the three commands, and what it changes of TRIGGERcmd's list."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
NAMES = ("ganjalf-start", "ganjalf-stop", "ganjalf-update")
OWN = [
    {
        "trigger": "Calculator",
        "command": "gnome-calculator",
        "ground": "foreground",
        "voice": "calculator",
    },
    {
        "trigger": "Ganjalf Studio",
        "command": "stato",
        "ground": "foreground",
        "allowParams": "true",
    },
    {
        "trigger": "Ganjalf Update",
        "command": "/home/x/.local/bin/ganjalf-update",
        "ground": "foreground",
        "voice": "aggiorna",
        "allowParams": "true",
        "returnOutput": "true",
        "mcpToolDescription": "updates",
    },
]

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("bash"), reason = "Linux only"
)


@pytest.fixture
def home(tmp_path):
    """The scripts as they are, for a user who is not root: `id` is all that is made up."""
    (tmp_path / "scripts").mkdir()
    for name in ("ganjalf-remote.sh", "ganjalf-remote-install.sh"):
        shutil.copy(SCRIPTS / name, tmp_path / "scripts")
    (tmp_path / "fake").mkdir()
    (tmp_path / "fake/id").write_text("#!/bin/sh\necho 1000\n")
    (tmp_path / "fake/id").chmod(0o755)
    return tmp_path


def _install(home, commands = OWN):
    file = home / ".TRIGGERcmdData/commands.json"
    if commands is not None:
        file.parent.mkdir(exist_ok = True)
        file.write_text(commands if isinstance(commands, str) else json.dumps(commands))
        file.chmod(0o600)
    done = subprocess.run(
        ["bash", str(home / "scripts/ganjalf-remote-install.sh")],
        env = {
            "HOME": str(home),
            "PATH": f"{home / 'fake'}:{os.environ['PATH']}",
            "XDG_RUNTIME_DIR": str(home),
            "GANJALF_PORT": "1",
        },
        capture_output = True,
        text = True,
        timeout = 60,
    )
    return done, file


def test_three_commands_and_two_new_triggers(home):
    old = home / ".local/bin/ganjalf-update"
    old.parent.mkdir(parents = True)
    old.write_text("vecchio")
    done, file = _install(home)
    assert "Aggiunti a TRIGGERcmd, senza parametri: Ganjalf Start, Ganjalf Stop." in done.stdout
    source = (SCRIPTS / "ganjalf-remote.sh").read_bytes()
    for name in NAMES:
        installed = home / ".local/bin" / name
        assert installed.read_bytes() == source and os.access(installed, os.X_OK)
    [kept] = old.parent.glob("ganjalf-update.prima-*")
    assert kept.read_text() == "vecchio"

    commands = json.loads(file.read_text())
    assert [one for one in commands if one["trigger"] in {o["trigger"] for o in OWN}] == OWN
    new = {one["trigger"]: one for one in commands if one not in OWN}
    assert set(new) == {"Ganjalf Start", "Ganjalf Stop"}
    for trigger, name in (("Ganjalf Start", "ganjalf-start"), ("Ganjalf Stop", "ganjalf-stop")):
        assert new[trigger]["command"] == str(home / ".local/bin" / name)
        assert new[trigger]["allowParams"] == "false" and new[trigger]["mcpToolDescription"] == ""
        assert new[trigger]["returnOutput"] == "true" and new[trigger]["voice"] == ""
    assert file.stat().st_mode & 0o777 == 0o600
    [before] = file.parent.glob("commands.json.prima-*")
    assert json.loads(before.read_text()) == OWN


def test_a_second_time_changes_nothing(home):
    _, file = _install(home)
    first = file.read_bytes()
    done, _ = _install(home, first.decode())
    assert "gia' tutti e tre" in done.stdout and file.read_bytes() == first
    assert not list((home / ".local/bin").glob("*.prima-*"))


@pytest.mark.parametrize(
    "commands",
    [
        "{non json",
        '{"trigger": "Ganjalf Update"}',
        OWN[:2],
        [*OWN, OWN[2]],
        [{"trigger": "Ganjalf Update", "command": "rm -r x"}],
    ],
)
def test_a_list_it_does_not_understand_is_left_as_it_is(home, commands):
    done, file = _install(home, commands)
    assert done.returncode != 0
    assert file.read_text() == (commands if isinstance(commands, str) else json.dumps(commands))
    assert [one.name for one in file.parent.iterdir()] == ["commands.json"]


def test_without_triggercmd_it_says_what_to_add(home):
    done, file = _install(home, None)
    assert done.returncode == 1 and "Ganjalf Stop " in done.stdout and not file.exists()


def test_root_is_refused(home):
    (home / "fake/id").write_text("#!/bin/sh\necho 0\n")
    done, file = _install(home)
    assert done.returncode == 1 and json.loads(file.read_text()) == OWN
    assert not (home / ".local").exists()
