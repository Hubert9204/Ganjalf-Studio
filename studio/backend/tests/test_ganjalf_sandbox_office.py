# SPDX-License-Identifier: AGPL-3.0-only

"""LibreOffice in the sandbox: it died at the start, because its own configuration is linked into /etc. Only that and
the rules of the fonts are let in, to be read, and only when they are the distribution's and public."""

import os
import shutil
import subprocess
import sys
import types

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason = "the Linux sandbox")

from core.inference import sandbox_linux  # noqa: E402
from core.inference.os_sandbox import ToolLaunchPlan  # noqa: E402


def _plan(workdir, argv = ("/bin/true",)):
    return ToolLaunchPlan(
        argv = argv, workdir = str(workdir), env = {"PATH": "/usr/bin", "HOME": str(workdir)}
    )


def _pairs(argv, flag):
    return [(argv[n + 1], argv[n + 2]) for n, word in enumerate(argv) if word == flag]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A folder that looks like root's, whoever runs the test."""
    top = tmp_path / "libreoffice"
    (top / "registry").mkdir(parents = True)
    (top / "registry" / "main.xcd").write_text("x", encoding = "utf-8")
    real = os.lstat
    owners = {}

    def lstat(path, *args, **kwargs):
        info = real(path, *args, **kwargs)
        if not str(path).startswith(str(top)):
            return info
        return types.SimpleNamespace(
            st_mode = info.st_mode, st_uid = owners.get(str(path).rstrip("/"), 0)
        )

    monkeypatch.setattr(sandbox_linux.os, "lstat", lstat)
    for path in (top, top / "registry"):
        path.chmod(0o755)
    (top / "registry" / "main.xcd").chmod(0o644)
    return types.SimpleNamespace(path = top, owners = owners)


def test_the_folder_of_the_distribution_is_let_in(folder):
    assert sandbox_linux._trusted_system_folder(str(folder.path))
    # A link inside is neither followed nor a reason to refuse: what it leads to has its own rule.
    (folder.path / "elsewhere").symlink_to("/root")
    assert sandbox_linux._trusted_system_folder(str(folder.path))


@pytest.mark.parametrize("mode", [0o600, 0o640, 0o664, 0o646])
def test_one_file_that_is_private_or_can_be_changed_keeps_it_all_out(folder, mode):
    (folder.path / "registry" / "main.xcd").chmod(mode)
    assert not sandbox_linux._trusted_system_folder(str(folder.path))


def test_a_folder_of_somebody_else_a_link_or_nothing_stay_out(folder, tmp_path):
    folder.owners[str(folder.path / "registry" / "main.xcd")] = 1000
    assert not sandbox_linux._trusted_system_folder(str(folder.path))
    link = tmp_path / "link"
    link.symlink_to(folder.path)
    assert not sandbox_linux._trusted_system_folder(str(link))
    assert not sandbox_linux._trusted_system_folder(str(tmp_path / "none"))
    assert not sandbox_linux._trusted_system_folder(str(folder.path / "registry" / "main.xcd"))


def test_only_two_folders_more_of_etc_and_only_to_read(tmp_path):
    if shutil.which("bwrap") is None:
        pytest.skip("needs bubblewrap")
    assert sandbox_linux._ETC_FOLDERS_IF_TRUSTED == ("/etc/libreoffice", "/etc/fonts")
    launch = sandbox_linux.prepare(_plan(tmp_path))
    try:
        for flag in ("--bind", "--bind-try", "--ro-bind"):
            for source, _ in _pairs(launch.argv, flag):
                assert source not in sandbox_linux._ETC_FOLDERS_IF_TRUSTED
        read = [source for source, _ in _pairs(launch.argv, "--ro-bind-try")]
        assert "/etc" not in read
        for path in sandbox_linux._ETC_FOLDERS_IF_TRUSTED:
            assert (path in read) == sandbox_linux._trusted_system_folder(path)
    finally:
        launch.cleanup()


def test_a_document_becomes_a_pdf_inside_the_sandbox(tmp_path):
    office = shutil.which("soffice")
    if office is None or shutil.which("bwrap") is None:
        pytest.skip("needs bubblewrap and LibreOffice")
    (tmp_path / "a.txt").write_text("ciao", encoding = "utf-8")
    command = (office, "--headless", "--convert-to", "pdf", "a.txt")
    if subprocess.run(
        [*command, "--outdir", str(tmp_path / "out")], cwd = tmp_path, capture_output = True
    ).returncode:
        pytest.skip("this LibreOffice does not work outside either")
    launch = sandbox_linux.prepare(_plan(tmp_path, argv = command))
    try:
        done = subprocess.run(
            launch.argv,
            env = launch.env,
            pass_fds = launch.pass_fds,
            preexec_fn = launch.preexec_fn,
            capture_output = True,
            timeout = 120,
        )
    finally:
        launch.cleanup()
    assert (tmp_path / "a.pdf").read_bytes().startswith(b"%PDF"), done.stderr
