# SPDX-License-Identifier: AGPL-3.0-only

"""Ganjalf: hitting the sandbox file-size limit is explained, not shown as a bare crash."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from core.inference import tools

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "POSIX file size limits")


def _capped(command, tmp_path):
    import resource
    return subprocess.run(
        command,
        cwd = tmp_path,
        capture_output = True,
        text = True,
        timeout = 60,
        preexec_fn = lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096)),
    )


@pytest.mark.parametrize(
    "command",
    [
        ["bash", "-c", "head -c 100000 /dev/zero > big.bin"],
        [sys.executable, "-c", "open('big.bin', 'wb').write(b'0' * 100000)"],
    ],
    ids = ["shell", "python"],
)
def test_a_write_past_the_limit_is_explained(command, tmp_path):
    proc = _capped(command, tmp_path)
    note = tools._file_limit_note(proc, proc.stdout + proc.stderr)
    assert "100 MB per file" in note and "truncated" in note


def test_other_failures_and_successes_get_no_note():
    failed = SimpleNamespace(returncode = 1)
    assert tools._file_limit_note(failed, "No such file or directory") == ""
    assert tools._file_limit_note(SimpleNamespace(returncode = 0), "File size limit exceeded") == ""
