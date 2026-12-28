# SPDX-License-Identifier: AGPL-3.0-only

"""An update stopped in the middle: with the server off and the code still old, with the code new and nothing installed,
and halfway through the installation. Whatever is started next must be whole.

The real launcher and real commits; the installer and the server are stand-ins that write down what they were asked.
"""

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("git") or not shutil.which("bash"),
    reason = "needs bash and git",
)

INSTALLER = """#!/usr/bin/env bash
# Leaves the program in place before it has finished, as the real one does.
echo "begin $(cat studio/frontend/version)" >> "$UNSLOTH_STUDIO_HOME/log"
mkdir -p "$UNSLOTH_STUDIO_HOME/unsloth_studio/bin"
cp server.sh "$UNSLOTH_STUDIO_HOME/unsloth_studio/bin/unsloth"
chmod +x "$UNSLOTH_STUDIO_HOME/unsloth_studio/bin/unsloth"
[ ! -e "$UNSLOTH_STUDIO_HOME/cut" ] || { touch "$UNSLOTH_STUDIO_HOME/halfway"; sleep 60; }
[ ! -e "$UNSLOTH_STUDIO_HOME/fails" ] || exit 1
cat studio/frontend/version > "$UNSLOTH_STUDIO_HOME/installed"
echo "end" >> "$UNSLOTH_STUDIO_HOME/log"
"""
SERVER = """#!/usr/bin/env bash
echo "server with $(cat "$UNSLOTH_STUDIO_HOME/installed" 2>/dev/null)" >> "$UNSLOTH_STUDIO_HOME/log"
"""


class Computer:
    def __init__(self, root: Path):
        self.root, self.repo, self.data = root, root / "Ganjalf-Studio", root / "data"
        (self.repo / "scripts").mkdir(parents = True)
        (self.repo / "studio/frontend").mkdir(parents = True)
        self.data.mkdir()
        shutil.copy(REPO / "scripts/ganjalf-launch.sh", self.repo / "scripts")
        (self.repo / "install.sh").write_text(INSTALLER)
        (self.repo / "server.sh").write_text(SERVER)
        (self.repo / "pyproject.toml").write_text("")
        self.git("init", "-q", "-b", "main")
        self.old = self.commit("old")
        self.launch()
        assert self.said() == ["begin old", "end", "server with old"]
        self.new = self.commit("new")
        self.git("reset", "-q", "--hard", self.old)

    def git(self, *args):
        who = ("-c", "user.name=t", "-c", "user.email=t@t")
        done = subprocess.run(
            ["git", *who, "-C", str(self.repo), *args], capture_output = True, text = True
        )
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    def commit(self, version):
        (self.repo / "studio/frontend/version").write_text(version)
        self.git("add", "-A")
        self.git("commit", "-qm", version)
        return self.git("rev-parse", "HEAD")

    @property
    def command(self):
        kept = {
            k: v for k, v in os.environ.items() if not k.startswith(("GANJALF", "UNSLOTH", "GIT_"))
        }
        return {
            "args": ["bash", "scripts/ganjalf-launch.sh"],
            "cwd": self.repo,
            "env": {
                **kept,
                "HOME": str(self.root),
                "GANJALF_HOME": str(self.data),
                "GANJALF_PORT": "18999",
                "GANJALF_PAGE_CHECK": "0",
                "GANJALF_NO_BROWSER": "1",
            },
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
        }

    def launch(self):
        # The stand-in server ends at once, which the launcher reports: what counts is what was run.
        return subprocess.run(**self.command, timeout = 60).stdout

    def cut_halfway(self):
        """The power goes while it installs."""
        (self.data / "cut").touch()
        one = subprocess.Popen(**self.command, start_new_session = True)
        try:
            for _ in range(200):
                if (self.data / "halfway").exists():
                    break
                time.sleep(0.05)
            else:
                raise AssertionError("the installer did not start")
        finally:
            os.killpg(one.pid, signal.SIGKILL)
            one.communicate()
        (self.data / "cut").unlink()

    def said(self):
        log = self.data / "log"
        lines = log.read_text().splitlines()
        log.unlink()
        return lines


@pytest.fixture
def computer(tmp_path):
    return Computer(tmp_path)


def test_stopped_before_the_code_changed_the_old_version_starts(computer):
    computer.launch()
    assert computer.said() == ["server with old"]


def test_stopped_after_the_code_changed_the_next_start_installs_it(computer):
    computer.git("merge", "-q", "--ff-only", computer.new)
    computer.launch()
    assert computer.said() == ["begin new", "end", "server with new"]
    computer.launch()
    assert computer.said() == ["server with new"]


def test_cut_halfway_through_the_installation_it_is_done_again(computer):
    computer.git("merge", "-q", "--ff-only", computer.new)
    computer.cut_halfway()
    assert computer.said() == ["begin new"]
    computer.launch()
    assert computer.said() == ["begin new", "end", "server with new"]


def test_cut_halfway_and_taken_back_the_old_version_is_made_whole_too(computer):
    computer.git("merge", "-q", "--ff-only", computer.new)
    computer.cut_halfway()
    computer.said()
    computer.git("reset", "-q", "--hard", computer.old)
    computer.launch()
    assert computer.said() == ["begin old", "end", "server with old"]


def test_an_installation_that_fails_starts_no_server_and_is_tried_again(computer):
    computer.git("merge", "-q", "--ff-only", computer.new)
    (computer.data / "fails").touch()
    computer.launch()
    assert computer.said() == ["begin new"]
    (computer.data / "fails").unlink()
    computer.launch()
    assert computer.said() == ["begin new", "end", "server with new"]
