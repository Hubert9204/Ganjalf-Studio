# SPDX-License-Identifier: AGPL-3.0-only
"""A power cut between "the document is finished" and "it is a file of this folder" costs no second reading."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from core.rag import config, folder_sync, job_leases
from storage import rag_db

pytestmark = pytest.mark.skipif(not rag_db.RAG_AVAILABLE, reason = "sqlite-vec is not installed")


def _rows(sql: str, *values) -> list[dict]:
    conn = rag_db.get_connection()
    try:
        rows = [dict(row) for row in conn.execute(sql, values).fetchall()]
        conn.commit()
        return rows
    finally:
        conn.close()


def _sync(folder: dict) -> dict:
    job = folder_sync.request_sync(folder["id"])
    folder_sync.reconcile_folder(job)
    return folder_sync.get_job(job)


def _files() -> dict[str, str]:
    rows = _rows("SELECT relative_path, document_id FROM linked_folder_files")
    return {row["relative_path"]: row["document_id"] for row in rows}


@pytest.fixture
def linked(rag_home, stub_embeddings, monkeypatch):
    source = rag_home / "source"
    source.mkdir()
    for name in ("one", "two"):
        (source / f"{name}.txt").write_text(f"what document {name} says", encoding = "utf-8")
    folder = folder_sync.create_folder(
        scope_type = "knowledge_base", scope_id = "scope-1", path = str(source), name = "Docs"
    )
    assert _sync(folder)["status"] == "completed"
    read = []
    real = folder_sync.ingestion.start_ingestion

    def start_ingestion(*args, **kwargs):
        read.append(args[3])
        return real(*args, **kwargs)

    monkeypatch.setattr(folder_sync.ingestion, "start_ingestion", start_ingestion)
    return source, folder, read


def _cut(name: str) -> str:
    """The state a cut leaves in that instant: all of the document, and nothing about the file."""
    document = _files()[name]
    _rows("DELETE FROM linked_folder_files WHERE relative_path=?", name)
    return document


def test_a_document_finished_before_the_cut_is_not_read_again(linked):
    source, folder, read = linked
    before = _files()
    chunks = _rows("SELECT id FROM chunks ORDER BY id")
    _cut("one.txt")
    folder_sync._recover_startup_state()
    assert _files() == before
    assert _sync(folder)["status"] == "completed"
    assert _files() == before and read == []
    assert _rows("SELECT id FROM chunks ORDER BY id") == chunks
    # And the file is known again as any other: nothing to compare at the next sync.
    found = _rows("SELECT * FROM linked_folder_files WHERE relative_path='one.txt'")[0]
    now = (source / "one.txt").stat()
    assert (found["size_bytes"], found["mtime_ns"]) == (now.st_size, now.st_mtime_ns)
    assert _sync(folder)["up_to_date"] == 2


def test_a_file_changed_during_the_cut_is_read_again(linked):
    source, folder, read = linked
    old = _cut("one.txt")
    (source / "one.txt").write_text("something else altogether", encoding = "utf-8")
    folder_sync._recover_startup_state()
    assert _sync(folder)["status"] == "completed"
    assert read == ["one.txt"] and _files()["one.txt"] != old
    texts = [row["text"] for row in _rows("SELECT text FROM chunks")]
    assert any("altogether" in text for text in texts)
    assert not any("document one" in text for text in texts)


def test_a_file_deleted_or_renamed_during_the_cut(linked):
    source, folder, read = linked
    one, two = _cut("one.txt"), _cut("two.txt")
    (source / "one.txt").unlink()
    (source / "two.txt").rename(source / "second.txt")
    folder_sync._recover_startup_state()
    assert _sync(folder)["status"] == "completed"
    assert _files() == {"second.txt": two} and read == []
    assert not _rows("SELECT 1 FROM documents WHERE id=?", one)


def test_the_finished_new_version_takes_the_place_of_the_old_one(linked, rag_home):
    source, folder, read = linked
    old = _rows("SELECT * FROM linked_folder_files WHERE relative_path='one.txt'")[0]
    old_copy = _rows("SELECT stored_path FROM documents WHERE id=?", old["document_id"])
    aside = rag_home / "aside"
    shutil.copy(old_copy[0]["stored_path"], aside)
    row = _rows("SELECT * FROM documents WHERE id=?", old["document_id"])[0]
    (source / "one.txt").write_text("the second version", encoding = "utf-8")
    assert _sync(folder)["status"] == "completed"
    new = _files()["one.txt"]
    # The new one was finished, the file still says the old one, whose copy is there.
    shutil.copy(aside, row["stored_path"])
    names = ",".join(row)
    _rows(f"INSERT INTO documents({names}) VALUES({','.join('?' * len(row))})", *row.values())
    _rows(
        "UPDATE linked_folder_files SET document_id=?, synced_at=?, content_hash=? "
        "WHERE relative_path='one.txt'",
        row["id"],
        old["synced_at"],
        old["content_hash"],
    )
    read.clear()
    folder_sync._recover_startup_state()
    assert _files()["one.txt"] == new
    assert not _rows("SELECT 1 FROM documents WHERE id=?", row["id"])
    assert not os.path.exists(row["stored_path"])
    assert _sync(folder)["status"] == "completed" and read == [] and _files()["one.txt"] == new


def test_an_older_document_does_not_take_the_place_of_the_one_that_is_there(linked):
    source, folder, read = linked
    row = _rows("SELECT * FROM documents WHERE filename='one.txt'")[0]
    before = _files()
    row.update(id = "older", created_at = "2000-01-01T00:00:00+00:00")
    names = ",".join(row)
    _rows(f"INSERT INTO documents({names}) VALUES({','.join('?' * len(row))})", *row.values())
    shutil.copy(row["stored_path"], row["stored_path"] + "x")
    _rows("UPDATE documents SET stored_path=? WHERE id='older'", row["stored_path"] + "x")
    folder_sync._recover_startup_state()
    assert _files() == before and not _rows("SELECT 1 FROM documents WHERE id='older'")


@pytest.mark.parametrize("what", ["unfinished", "no copy", "unlinked", "no fingerprint"])
def test_what_has_no_place_to_take_goes_as_before(linked, what):
    source, folder, read = linked
    old = _cut("one.txt")
    if what == "unfinished":
        _rows("UPDATE documents SET status='running' WHERE id=?", old)
    elif what == "no copy":
        os.remove(_rows("SELECT stored_path FROM documents WHERE id=?", old)[0]["stored_path"])
    elif what == "no fingerprint":
        _rows("UPDATE documents SET sha256='' WHERE id=?", old)
    else:
        _rows("UPDATE linked_folders SET status='retired' WHERE id=?", folder["id"])
    folder_sync._recover_startup_state()
    assert not _rows("SELECT 1 FROM documents WHERE id=?", old)
    assert "one.txt" not in _files()


def test_found_by_the_sync_when_the_start_still_saw_the_dead_process_working(linked):
    source, folder, read = linked
    before = _files()
    _cut("one.txt")
    job = folder_sync.request_sync(folder["id"])
    _rows("UPDATE linked_folder_sync_jobs SET status='running' WHERE id=?", job)
    _rows(
        "INSERT INTO rag_job_leases(kind, job_id, owner_id, expires_at) VALUES(?,?,'dead',?)",
        job_leases.FOLDER_SYNC,
        job,
        "9999-12-31",
    )
    folder_sync._recover_startup_state()
    assert "one.txt" not in _files(), "whoever has the lease may be about to write it"
    _rows("UPDATE rag_job_leases SET expires_at='2000-01-01'")
    folder_sync.reconcile_folder(job)
    assert folder_sync.get_job(job)["status"] == "completed"
    assert _files() == before and read == []


def test_the_copy_of_a_large_folder_goes_back(linked, monkeypatch):
    source, folder, read = linked
    old = _cut("one.txt")
    copy = _rows("SELECT stored_path FROM documents WHERE id=?", old)[0]["stored_path"]
    monkeypatch.setattr(config, "FOLDER_COPIES_MAX_BYTES", 0)
    folder_sync._recover_startup_state()
    assert _sync(folder)["status"] == "completed" and read == []
    now = _rows("SELECT stored_path FROM documents WHERE id=?", old)[0]["stored_path"]
    if os.path.basename(copy).startswith(folder_sync._CLONED):
        assert now == copy and os.path.isfile(copy)
    else:
        assert now == str(source / "one.txt") and not os.path.exists(copy)
    assert (source / "one.txt").read_text(encoding = "utf-8") == "what document one says"


def test_a_disk_with_another_number_after_the_cut(linked, monkeypatch):
    """The file taken in says nothing of its disk, and must not make the folder look like another one."""
    source, folder, read = linked
    before = _files()
    _cut("one.txt")
    _cut("two.txt")
    _rows("UPDATE linked_folders SET root_device=root_device+7 WHERE id=?", folder["id"])
    folder_sync._recover_startup_state()
    assert _sync(folder)["status"] == "completed", folder_sync.get_folder(folder["id"])
    assert _files() == before and read == []


_CHILD = """
import sys, time
sys.path.insert(0, sys.argv[1])
from core.rag import embeddings, folder_sync
embeddings.encode = lambda texts, **_: [[1.0, 0.0, 0.0, 0.0] for _ in texts]
embeddings.encode_with_identity = lambda texts, **_: (embeddings.encode(texts), "made-up")
embeddings.dim = lambda *_: 4
embeddings.max_tokens = lambda *_: None
embeddings.token_counter = lambda *_: lambda text: max(1, len(text) // 4)
embeddings.warm = lambda *_: None
real = folder_sync._install_mapping
def install(folder, rel, *rest):
    if rel == sys.argv[3]:
        print("HERE", flush=True)
        time.sleep(60)
    real(folder, rel, *rest)
folder_sync._install_mapping = install
folder_sync._recover_startup_state()
known = folder_sync.list_folders("kb_scope-1")
if known:
    folder = known[0]
else:
    folder = folder_sync.create_folder(scope_type="knowledge_base", scope_id="scope-1", path=sys.argv[2], name="Docs")
job = folder_sync.request_sync(folder["id"])
folder_sync.reconcile_folder(job)
print(folder_sync.get_job(job)["status"], flush=True)
"""


@pytest.mark.skipif(os.name == "nt", reason = "SIGKILL")
def test_a_process_really_killed_in_that_instant(tmp_path):
    source, home = tmp_path / "source", tmp_path / "home"
    source.mkdir()
    for name in "abc":
        (source / f"{name}.txt").write_text(f"document {name}", encoding = "utf-8")
    env = {
        **os.environ,
        "UNSLOTH_STUDIO_HOME": str(home),
        "RAG_EMBED_BACKEND": "sentence-transformers",
    }
    backend = str(Path(__file__).resolve().parents[1])
    arguments = [sys.executable, "-c", _CHILD, backend, str(source)]
    database = home / "rag" / "rag.db"

    def finished() -> dict[str, str]:
        import sqlite3
        conn = sqlite3.connect(database)
        try:
            return dict(conn.execute("SELECT filename, id FROM documents WHERE status='completed'"))
        finally:
            conn.close()

    child = subprocess.Popen([*arguments, "b.txt"], env = env, stdout = subprocess.PIPE, text = True)
    try:
        assert child.stdout.readline().strip() == "HERE"
        until = time.monotonic() + 20
        while len(finished()) < 1 and time.monotonic() < until:
            time.sleep(0.1)
    finally:
        os.kill(child.pid, signal.SIGKILL)
        child.wait()
    before = finished()
    assert "b.txt" in before
    # The lease of the dead process runs out by itself; here nobody waits for it.
    import sqlite3

    conn = sqlite3.connect(database)
    conn.execute("UPDATE rag_job_leases SET expires_at='2000-01-01'")
    conn.commit()
    conn.close()
    again = subprocess.run([*arguments, ""], env = env, capture_output = True, text = True, timeout = 120)
    assert again.stdout.strip() == "completed", again.stderr[-2000:]
    after = finished()
    assert set(after) == {"a.txt", "b.txt", "c.txt"}
    assert {name: after[name] for name in before} == before, "nothing finished was read again"
