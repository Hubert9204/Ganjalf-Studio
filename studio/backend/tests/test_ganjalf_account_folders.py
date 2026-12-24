# SPDX-License-Identifier: AGPL-3.0-only
"""The owner gives an account a folder of the computer to read as a knowledge base: without uploading it, without a
second copy of it, and without the account reaching anything else."""

from __future__ import annotations

import os

import pytest
from fastapi import HTTPException

from auth import policy, storage
from core.rag import config, folder_sync, store
from models.auth import AccountFolderRequest
from routes import accounts, rag
from storage import rag_db
from utils.account_context import AccountContext, run_as

from .test_account_integration_wiring import _isolated_auth_db

pytestmark = pytest.mark.skipif(not rag_db.RAG_AVAILABLE, reason = "sqlite-vec is not installed")


@pytest.fixture
def guest(rag_home, stub_embeddings, tmp_path, monkeypatch):
    _isolated_auth_db(tmp_path, monkeypatch)
    monkeypatch.setattr(policy, "server_folder_pick_permitted", lambda request = None: True)
    monkeypatch.setattr(
        "routes.models._resolve_browse_target", lambda path, allow: os.path.realpath(path)
    )
    account = storage.issue_account_setup_code(username = "guest")["account"]
    yield AccountContext(account["account_id"], account["username"])
    policy.invalidate_account_cache()


@pytest.fixture
def archive(tmp_path_factory):
    folder = tmp_path_factory.mktemp("disk") / "Archive" / "Electronics"
    folder.mkdir(parents = True)
    (folder / "gain.txt").write_text("The gain of the stage is ten.", encoding = "utf-8")
    (folder / "noise.txt").write_text("Noise grows with temperature.", encoding = "utf-8")
    return folder.parent


def _grant(
    guest,
    folder,
    name = None,
):
    return accounts.grant_account_folder(
        guest.account_id, AccountFolderRequest(serverPath = str(folder), name = name)
    )


def _sync(guest, folder_id):
    def run():
        job = folder_sync.request_sync(folder_id)
        folder_sync.reconcile_folder(job)
        return folder_sync.get_job(job)

    return run_as(guest, run)


def _rows(account, sql, *values):
    def read():
        conn = rag_db.get_connection()
        try:
            return [dict(row) for row in conn.execute(sql, values)]
        finally:
            conn.close()

    return run_as(account, read)


def test_the_account_searches_the_folder_and_only_it_does(guest, archive):
    granted = _grant(guest, archive, "Notes")
    assert granted["name"] == "Notes" and granted["path"] == str(archive)
    assert _sync(guest, granted["id"])["status"] == "completed"
    assert accounts.list_account_folders(guest.account_id)["folders"][0]["documentCount"] == 2

    def search():
        conn = rag_db.get_connection()
        try:
            scope = store.kb_scope(granted["knowledgeBaseId"])
            return store.search_lexical(conn, scope, "temperature", 5)
        finally:
            conn.close()

    assert len(run_as(guest, search)) == 1
    assert search() == []  # the owner's own store
    assert (archive / "Electronics" / "gain.txt").read_text(encoding = "utf-8").startswith("The gain")


def test_the_account_cannot_take_a_folder_by_itself(guest, archive, monkeypatch):
    with pytest.raises(HTTPException) as refused:
        run_as(guest, folder_sync.validate_folder_path, str(archive))
    assert refused.value.status_code == 403
    monkeypatch.undo()
    with pytest.raises(HTTPException) as refused:
        run_as(guest, rag.resolve_server_folder, str(archive), None)
    assert refused.value.status_code == 403


def test_the_same_folder_is_given_once_and_ganjalfs_own_never(guest, archive, rag_home):
    _grant(guest, archive)
    with pytest.raises(HTTPException) as again:
        _grant(guest, archive)
    assert again.value.status_code == 409
    assert len(_rows(guest, "SELECT id FROM knowledge_bases")) == 1
    from utils.paths.storage_roots import studio_root

    own = studio_root() / "outputs"
    own.mkdir(parents = True, exist_ok = True)
    with pytest.raises(HTTPException) as refused:
        _grant(guest, own)
    assert refused.value.status_code == 400
    with pytest.raises(HTTPException) as nobody:
        accounts.list_account_folders("owner")
    assert nobody.value.status_code == 404


def test_taking_it_back_removes_the_index_and_not_the_files(guest, archive):
    granted = _grant(guest, archive)
    _sync(guest, granted["id"])
    accounts.take_back_account_folder(guest.account_id, granted["id"])
    assert accounts.list_account_folders(guest.account_id)["folders"] == []
    run_as(guest, folder_sync._initialize_account_sync, None)
    assert _rows(guest, "SELECT id FROM chunks") == []
    assert len(list(archive.rglob("*.txt"))) == 2


def test_a_large_folder_is_not_copied(guest, archive, monkeypatch):
    monkeypatch.setattr(config, "FOLDER_COPIES_MAX_BYTES", 10)
    monkeypatch.setattr(folder_sync, "_clone", lambda source, target: False)
    granted = _grant(guest, archive)
    _sync(guest, granted["id"])
    documents = _rows(guest, "SELECT id, stored_path, filename FROM documents ORDER BY filename")
    assert [row["stored_path"] for row in documents] == [
        str(archive / "Electronics" / name) for name in ("gain.txt", "noise.txt")
    ]
    from utils.paths import rag_uploads_root

    assert list(run_as(guest, rag_uploads_root).glob("linked-*")) == []
    # It opens from the folder, while it is the file that was read.
    gain = documents[0]["id"]
    token = run_as(guest, rag._sign_document, gain)
    assert rag.document_file_signed(gain, token).path == str(archive / "Electronics" / "gain.txt")
    (archive / "Electronics" / "gain.txt").write_text("Changed since.", encoding = "utf-8")
    with pytest.raises(HTTPException) as changed:
        rag.document_file_signed(gain, token)
    assert changed.value.status_code == 404
    # A new sync reads it again and drops nothing of the user's.
    _sync(guest, granted["id"])
    texts = " ".join(row["text"] for row in _rows(guest, "SELECT text FROM chunks"))
    assert "Changed since." in texts and "The gain" not in texts
    assert (archive / "Electronics" / "gain.txt").exists()


def test_a_small_folder_or_a_free_copy_is_kept(guest, archive, monkeypatch):
    def cloned(source, target):
        with open(target, "wb") as out:
            out.write(os.pread(source, 1 << 20, 0))
        return True

    monkeypatch.setattr(config, "FOLDER_COPIES_MAX_BYTES", 10)
    monkeypatch.setattr(folder_sync, "_clone", cloned)
    granted = _grant(guest, archive)
    _sync(guest, granted["id"])
    kept = [row["stored_path"] for row in _rows(guest, "SELECT stored_path FROM documents")]
    assert all(os.path.basename(path).startswith("cloned-") for path in kept)
