# SPDX-License-Identifier: AGPL-3.0-only
"""A folder of the user's computer is copied into a project with its subfolders, file by file."""

import asyncio
import io
import os
from pathlib import Path

import pytest
from fastapi import HTTPException
from starlette.datastructures import UploadFile

SESSION = "project-upload"


@pytest.fixture(params = [True, False], ids = ["descriptors", "paths"])
def tools(tmp_path, monkeypatch, request):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("UNSLOTH_STUDIO_SANDBOX_HOME", str(tmp_path / "sb"))
    from core.inference import tools

    tools._workdirs.clear()
    monkeypatch.setattr(tools, "_DIR_FD_WRITES", tools._DIR_FD_WRITES and request.param)
    return tools


def send(
    path,
    data = b"x",
    overwrite = False,
    name = "sent.bin",
):
    from routes import inference
    return asyncio.run(
        inference.upload_sandbox_file(
            SESSION,
            file = UploadFile(file = io.BytesIO(data), filename = name),
            overwrite = overwrite,
            path = path,
            session = None,
            current_subject = "u",
        )
    )


def refused(path, **more) -> int:
    with pytest.raises(HTTPException) as caught:
        send(path, **more)
    return caught.value.status_code


def test_the_files_are_where_they_were(tools):
    sent = {
        "index.html": b"<a>",
        "src/main.py": b"import lib.uno",
        "src/lib/__init__.py": b"",
        "src/lib/uno è #1 [a].py": b"1",
        ".gitignore": b"node_modules",
    }
    for path, data in sent.items():
        assert send(path, data) == {"name": path.split("/")[-1], "path": path, "replaced": False}
    root = Path(tools.get_sandbox_workdir(SESSION))
    for path, data in sent.items():
        assert (root / path).read_bytes() == data
    assert not [one for one in root.rglob(".tmp-*")]


def test_what_is_there_is_not_replaced_unless_asked(tools):
    send("a/b.txt", b"mine")
    assert refused("a/b.txt", data = b"yours") == 409
    root = Path(tools.get_sandbox_workdir(SESSION))
    assert (root / "a/b.txt").read_bytes() == b"mine"
    assert send("a/b.txt", b"yours", overwrite = True)["replaced"] is True
    assert (root / "a/b.txt").read_bytes() == b"yours"
    # A file where the other has a folder, and the other way round.
    assert refused("a/b.txt/c.txt", overwrite = True) == 409
    assert refused("a", overwrite = True) == 409


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/etc/x",
        "../x",
        "a/../../x",
        "a//b",
        "a/./b",
        "a\\..\\b",
        "a/\x00b",
        "a/b\u202ec",
        ".git/hooks/pre-commit",
        ".git/config",
        "sub/.git/config",
        ".unsloth_sandbox",
        ".unsloth_tool_output/a",
        ".Ganjalf/a",
        "unsloth-tmp/a",
        "a/" + "b" * 300,
    ],
)
def test_what_leaves_the_folder_or_runs_later_is_refused(tools, path):
    assert refused(path, overwrite = True) == 400


def test_a_link_is_not_followed(tools, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = Path(tools.get_sandbox_workdir(SESSION))
    (root / "away").symlink_to(outside, target_is_directory = True)
    (root / "in").mkdir()
    (root / "in/away").symlink_to(outside, target_is_directory = True)
    for path in ("away/x.txt", "in/away/x.txt", "in/away/deep/x.txt"):
        assert refused(path, overwrite = True) == 409
    assert os.listdir(outside) == []


def test_one_file_without_a_path_goes_to_the_root_as_before(tools):
    assert send(None, name = "C:\\me\\a:b.csv")["name"] == "a_b.csv"
    assert (Path(tools.get_sandbox_workdir(SESSION)) / "a_b.csv").exists()
