# SPDX-License-Identifier: AGPL-3.0-only
"""Changing the model that finds documents: the file it opens, the guests' documents, copies in results."""

import pytest

from core.rag import config, reembed, retrieval
from core.rag.embed_llama_server import LlamaServerBackend

OLD, NEW = "unsloth/bge-small-en-v1.5", "gpustack/bge-m3-GGUF"


@pytest.mark.parametrize(
    "names, picked",
    [
        (["m-Q2_K.gguf", "m-Q8_0.gguf", "m-FP16.gguf", "m-Q4_K_M.gguf"], "m-Q8_0.gguf"),
        (["m-Q2_K.gguf", "m-FP16.gguf"], "m-FP16.gguf"),
        (["m-Q2_K.gguf", "m-Q6_K.gguf"], "m-Q6_K.gguf"),
        (["m-Q2_K.gguf", "m-Q8_0.gguf", "m-F16.gguf"], "m-F16.gguf"),
        (["model.gguf"], "model.gguf"),
    ],
)
def test_without_the_wanted_file_the_next_best_is_opened_not_the_smallest(
    monkeypatch, names, picked
):
    monkeypatch.setattr(config, "EMBED_GGUF_VARIANT", "F16")
    assert LlamaServerBackend._pick_gguf(names) == picked


def _started(monkeypatch, *, guest: bool, written_by: str, now: str) -> bool:
    started = []

    class _Closed:
        def close(self) -> None:
            pass

    monkeypatch.setattr(reembed, "managed_account", lambda: guest)
    monkeypatch.setattr(reembed, "account_key", lambda kind: (kind, "account"))
    monkeypatch.setattr(reembed, "_checked", set())
    monkeypatch.setattr(reembed, "_jobs", {})
    monkeypatch.setattr(reembed.rag_db, "get_connection", _Closed)
    monkeypatch.setattr(
        reembed, "_stale_documents", lambda conn, identity: [{"embedding_model": written_by}]
    )
    monkeypatch.setattr(
        config, "effective_embedding_model", lambda: config.embedding_identity_model(now)
    )
    monkeypatch.setattr(reembed, "start", started.append)
    reembed.start_after_backend_change(now)
    reembed.start_after_backend_change(now)
    assert len(started) <= 1
    return bool(started)


def test_a_guests_documents_follow_the_model_the_owner_chose(monkeypatch):
    old = config.embedding_identity("llama-server", OLD)
    new = config.embedding_identity("llama-server", NEW)
    assert _started(monkeypatch, guest = True, written_by = old, now = new)
    # Rows from before the identity had a backend name the model alone.
    assert _started(monkeypatch, guest = True, written_by = OLD, now = new)
    # The owner is asked in Settings.
    assert not _started(monkeypatch, guest = False, written_by = old, now = new)


def test_a_fallback_to_the_other_backend_rewrites_nothing(monkeypatch):
    written = config.embedding_identity("sentence-transformers", OLD)
    fallen = config.embedding_identity("llama-server", OLD)
    assert not _started(monkeypatch, guest = True, written_by = written, now = fallen)


def test_copies_of_one_slide_are_one_result(monkeypatch):
    texts = {
        "a1": "same  slide",
        "a2": "same slide",
        "b": "the answer",
        "a3": "same slide\n",
        "c": "more",
    }
    monkeypatch.setattr(
        retrieval.store,
        "chunks_by_id",
        lambda conn, ids: {i: {"text": texts[i]} for i in ids if i in texts},
    )
    hits = [retrieval.Hit(cid, 1.0) for cid in ("a1", "a2", "gone", "b", "a3", "c")]
    kept = retrieval._without_copies(None, hits, 3)
    assert [h.chunk_id for h in kept] == ["a1", "gone", "b"]
    assert [h.chunk_id for h in retrieval._without_copies(None, hits, 9)] == [
        "a1",
        "gone",
        "b",
        "c",
    ]
    assert retrieval._without_copies(None, hits, 0) == []
