# SPDX-License-Identifier: AGPL-3.0-only
"""A document that cannot be read says why, and never where the server keeps it."""

import pytest

from core.rag import parsers, plain_errors


@pytest.mark.parametrize("name", ["broken.pdf", "broken.docx", "broken.xlsx"])
def test_a_damaged_file_says_so_without_its_path(tmp_path, name):
    path = tmp_path / "accounts" / "ee9c" / name
    path.parent.mkdir(parents = True)
    path.write_bytes(b"\0" * 5000)
    with pytest.raises(Exception) as caught:  # noqa: PT011 - each reader has its own
        parsers.parse(str(path))
    said = plain_errors.reason(caught.value, str(path))
    assert "accounts" not in said and str(tmp_path) not in said and "/" not in said
    assert "damaged" in said or "not a valid" in said


@pytest.mark.parametrize(
    ("raised", "said"),
    [
        ("Cannot read '/home/a b/up/x1.pdf' now", "Cannot read 'notes.pdf' now"),
        ("No such file: /home/ann/.ganjalf/rag/x.bin", "No such file: x.bin"),
        (r"denied: C:\Users\ann\rag\x.bin", "denied: x.bin"),
        ("see https://a.example/b/c for more", "see https://a.example/b/c for more"),
        ("model BAAI/bge-m3 is not here, 3/4 done", "model BAAI/bge-m3 is not here, 3/4 done"),
        ("encrypted PDF requires a password", "encrypted PDF requires a password"),
        ("", "RuntimeError"),
    ],
)
def test_a_path_is_left_out_and_nothing_else(raised, said):
    assert plain_errors.reason(RuntimeError(raised), "/home/a b/up/x1.pdf", "notes.pdf") == said


def test_whoever_added_it_is_told_so(rag_home, tmp_path):
    from core.rag import account_db, ingestion, store

    path = tmp_path / "private" / "up" / "x.pdf"
    path.parent.mkdir(parents = True)
    path.write_bytes(b"\0" * 5000)
    document, job = ingestion.start_ingestion(store.kb_scope("K1"), "K1", None, "x.pdf", str(path))
    errors = [e["error"] for e in ingestion.job_events(job) if e.get("type") == "error"]
    conn = account_db.get_connection()
    try:
        row = store.get_document(conn, document)
    finally:
        conn.close()
    assert errors == [plain_errors.DAMAGED] == [row["error"]]
