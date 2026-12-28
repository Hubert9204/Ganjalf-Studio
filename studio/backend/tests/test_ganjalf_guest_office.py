# SPDX-License-Identifier: AGPL-3.0-only

"""LibreOffice for a guest: it waited for ever on a local socket the guest's tools may not open, and every report in Word
that the model wanted to look at cost four minutes."""

import os
import shutil
import subprocess
import sys

import pytest

from core.inference import tools
from core.inference.sandbox_site import __file__ as site
from utils.account_context import run_as

from .test_account_tool_confinement import BOB, LANDLOCK, auth_env, isolated, matrix  # noqa: F401

PROGRAMS = os.path.join(os.path.dirname(site), "bin")
OFFICE = shutil.which("soffice")
needs_office = pytest.mark.skipif(not OFFICE, reason = "needs LibreOffice")
linux = pytest.mark.skipif(sys.platform != "linux", reason = "guests are confined this way on Linux")


def soffice(
    *words,
    cwd,
    path = None,
):
    env = {**os.environ, "PATH": os.pathsep.join((PROGRAMS, path or os.environ["PATH"]))}
    return subprocess.run(
        [os.path.join(PROGRAMS, "soffice"), *words],
        cwd = cwd,
        env = env,
        capture_output = True,
        text = True,
        timeout = 120,
    )


@linux
def test_the_programs_can_be_run():
    for name in ("soffice", "libreoffice"):
        assert os.access(os.path.join(PROGRAMS, name), os.X_OK), name


@linux
def test_without_libreoffice_it_says_so(tmp_path):
    bare = tmp_path / "bin"
    bare.mkdir()
    (bare / "python3").symlink_to(sys.executable)
    done = soffice("--headless", "--convert-to", "pdf", "a.txt", cwd = tmp_path, path = str(bare))
    assert done.returncode == 127 and "not installed" in done.stderr


@linux
@needs_office
def test_it_converts_and_says_what_it_could_not_do(tmp_path):
    (tmp_path / "relazione è.txt").write_text("Portata 4,2 m³/h", encoding = "utf-8")
    done = soffice(
        "--headless",
        "--convert-to",
        "pdf:writer_pdf_Export",
        "--outdir",
        "fuori",
        "relazione è.txt",
        "manca.txt",
        cwd = tmp_path,
    )
    assert (tmp_path / "fuori" / "relazione è.pdf").read_bytes().startswith(b"%PDF"), done
    assert done.returncode == 1 and "manca.txt could not be loaded: no such file" in done.stdout
    # A second format, and the one it made read back.
    assert (
        soffice("--headless", "--convert-to", "docx", "relazione è.txt", cwd = tmp_path).returncode
        == 0
    )
    assert (tmp_path / "relazione è.docx").read_bytes().startswith(b"PK")
    assert soffice("--convert-to=odt", "relazione è.docx", cwd = tmp_path).returncode == 0


@linux
@needs_office
def test_what_is_not_a_conversion_ends_at_once(tmp_path):
    for words in (
        ["--version"],
        [],
        ["--headless", "--convert-to", "pdf"],
        ["--accept=socket", "a.txt"],
    ):
        done = soffice(*words, cwd = tmp_path)
        assert done.returncode == 2 and "only converts" in done.stderr


@pytest.mark.skipif(not LANDLOCK, reason = "Landlock not available on this kernel")
@needs_office
def test_a_guest_converts_a_document_with_its_own_tools(matrix):  # noqa: F811
    workdir = run_as(BOB, tools._get_workdir, "chat")
    with open(os.path.join(workdir, "a.txt"), "w", encoding = "utf-8") as handle:
        handle.write("ciao")
    said = run_as(
        BOB,
        tools._bash_exec,
        "soffice --headless --convert-to pdf a.txt",
        session_id = "chat",
        timeout = 60,
    )
    assert os.path.isfile(os.path.join(workdir, "a.pdf")), said
    assert "timed out" not in said
    # The rule that made it wait is still there.
    said = run_as(
        BOB,
        tools._bash_exec,
        "python -c 'import socket; socket.socket(socket.AF_UNIX)'",
        session_id = "chat",
    )
    assert "Permission denied" in said


@linux
@needs_office
def test_it_leaves_nothing_beside_the_document(tmp_path, monkeypatch):
    # Seen live: its certificates and keys were offered as files of the chat.
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    (tmp_path / "a.txt").write_text("Hello.", encoding = "utf-8")
    assert soffice("--headless", "--convert-to", "pdf", "a.txt", cwd = tmp_path).returncode == 0
    assert (tmp_path / "a.pdf").is_file()
    assert list(scratch.iterdir()) == []
