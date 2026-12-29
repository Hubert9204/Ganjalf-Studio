# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The chat folder's listing says when it is all of it: only then is a file it lacks a deleted one."""

import asyncio

import pytest

from routes import inference


@pytest.fixture
def folder(tmp_path, monkeypatch):
    async def signed_in(_request, _token):
        return None

    monkeypatch.setattr(inference, "_authenticate_header_or_query", signed_in)
    where = tmp_path / "chat"
    monkeypatch.setattr(inference, "_sandbox_dir_for", lambda _session, create = True: str(where))
    return where


def _listed():
    return asyncio.run(inference.list_sandbox_files("t1", request = None, token = None, session = None))


def test_a_folder_listed_to_its_end_is_complete(folder):
    folder.mkdir()
    (folder / "sum.vhd").write_text("entity sum is end;")
    answer = _listed()
    assert [f["name"] for f in answer["files"]] == ["sum.vhd"]
    assert answer["complete"] is True


@pytest.mark.parametrize("cap", ["_MAX_SNAPSHOT_FILES", "_MAX_SNAPSHOT_DIRS"])
def test_a_listing_cut_at_a_cap_is_not(folder, monkeypatch, cap):
    folder.mkdir()
    for name in ("a", "b", "c"):
        (folder / name).mkdir()
        (folder / name / "x.txt").write_text(name)
    monkeypatch.setattr(inference, cap, 2)
    answer = _listed()
    assert answer["files"]
    assert answer["complete"] is False


def test_nor_is_a_folder_that_is_not_there(folder):
    assert _listed()["files"] == []
    assert _listed()["complete"] is False
