# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A document replaced during a chat: the passages read before are not the document any more."""

import asyncio
import types

import pytest

from core.rag import changed_since, store
from core.rag.tool import _format

TOOLS = [{"type": "function", "function": {"name": "search_knowledge_base"}}]
OLD = "Article 1. The spare pump is in room Birch.\nArticle 2. 14.5 bar at most."
NEW = "Article 1. The spare pump is in room Larch.\nArticle 2. 9.2 bar at most."


def _add(conn, scope, doc_id, filename, texts):
    store.create_document(
        conn,
        scope = scope,
        filename = filename,
        sha256 = doc_id,
        document_id = doc_id,
        status = "completed",
    )
    for index, text in enumerate(texts):
        conn.execute(
            "INSERT INTO chunks(id, document_id, scope, chunk_index, text, token_count) VALUES(?,?,?,?,?,?)",
            (f"{doc_id}-{index}", doc_id, scope, index, text, 10),
        )
    conn.commit()


def _remove(conn, doc_id):
    conn.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
    conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
    conn.commit()


def _result(filename, *texts):
    """What the search really gives the model."""
    rows = {
        str(i): {"filename": filename, "page_number": 3, "text": text, "document_id": "x"}
        for i, text in enumerate(texts)
    }
    hits = [types.SimpleNamespace(chunk_id = str(i), score = 0.5) for i in range(len(texts))]
    return {"role": "tool", "content": _format(rows, hits)[0]}


def _given(
    messages,
    scope = None,
    tools = TOOLS,
):
    from routes import inference
    return asyncio.run(
        inference._without_changed_documents(messages, tools, scope or {"project_id": "p1"})
    )


def test_nothing_is_said_while_the_document_is_the_same(rag_conn):
    _add(rag_conn, "project_p1", "d1", 'rules "A&B".txt', [OLD, "Another passage."])
    history = [{"role": "user", "content": "Where is it?"}, _result('rules "A&B".txt', OLD)]
    assert changed_since.changed(history, {"project_id": "p1"}) == []
    assert _given(history) == history


@pytest.mark.parametrize("replaced", [True, False])
def test_a_document_replaced_or_removed_is_named(rag_conn, replaced):
    _add(rag_conn, "project_p1", "d1", "rules.txt", [OLD])
    question = {"role": "user", "content": "And now?"}
    history = [
        _result("rules.txt", OLD),
        {"role": "assistant", "content": "In room Birch."},
        question,
    ]
    assert changed_since.changed(history, {"project_id": "p1"}) == []
    _remove(rag_conn, "d1")
    if replaced:
        _add(rag_conn, "project_p1", "d2", "rules.txt", [NEW])
    given = _given(history)
    # Told only in its instructions, the model answered again from the old passage: it is not given any more.
    assert "14.5" not in given[0]["content"] and "not shown any more" in given[0]["content"]
    assert given[0]["content"].startswith('<chunk id="1" source="rules.txt"')
    said = given[2]["content"]
    assert said.startswith("And now?") and "again before answering" in said
    assert '"rules.txt"' in said.split("changed or removed:")[1]
    # The conversation itself is not touched, and a search looks for what the user wrote.
    assert "14.5" in history[0]["content"] and history[2] is question
    from core.inference.tools import _last_user_text

    assert _last_user_text(given) == "And now?"
    assert _given(history, tools = []) == history


def test_only_the_passages_of_that_document_go(rag_conn):
    _add(rag_conn, "project_p1", "d1", "rules.txt", [NEW])
    _add(rag_conn, "project_p1", "d2", "menu.txt", ["Soup on Monday."])
    both = (
        _result("rules.txt", OLD)["content"]
        + "\n\n"
        + _result("menu.txt", "Soup on Monday.")["content"]
    )
    picture = {"type": "image_url", "image_url": {"url": "data:"}}
    history = [
        {"role": "tool", "content": [{"type": "text", "text": both}]},
        {"role": "user", "content": [{"type": "text", "text": "And now?"}, picture]},
    ]
    given = _given(history)
    kept = given[0]["content"][0]["text"]
    assert "Soup on Monday." in kept and "14.5" not in kept
    assert given[1]["content"][:2] == history[1]["content"]
    assert "again before answering" in given[1]["content"][2]["text"]


def test_once_it_was_read_again_nothing_is_said(rag_conn):
    _add(rag_conn, "project_p1", "d2", "rules.txt", [NEW])
    history = [
        _result("rules.txt", OLD),
        {"role": "user", "content": "And now?"},
        _result("rules.txt", NEW),
    ]
    assert changed_since.changed(history, {"project_id": "p1"}) == []


def test_another_choice_of_documents_is_not_a_change(rag_conn):
    _add(rag_conn, "project_p1", "d1", "rules.txt", [OLD])
    assert changed_since.changed([_result("rules.txt", OLD)], {"project_id": "p2"}) == []


def test_only_the_document_that_changed_is_named(rag_conn):
    _add(rag_conn, "project_p1", "d1", "rules.txt", [NEW])
    _add(rag_conn, "project_p1", "d2", "menu.txt", ["Soup on Monday."])
    history = [_result("rules.txt", OLD), _result("menu.txt", "Soup on Monday.")]
    assert changed_since.changed(history, {"project_id": "p1"}) == ["rules.txt"]


def test_earlier_turns_of_the_chat_and_other_tools_are_not_documents(rag_conn):
    turn = {"role": "tool", "content": '<chunk id="1" source="chat" turn="3">\nHello.\n</chunk>'}
    other = {"role": "tool", "content": "No matches."}
    typed = {"role": "user", "content": '<chunk id="1" source="rules.txt">\nHello.\n</chunk>'}
    assert changed_since.read_last([turn, other, typed, None]) == {}


def test_a_chat_is_not_lost_when_the_check_fails(rag_conn, monkeypatch):
    def broken(*_):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(changed_since, "changed", broken)
    history = [_result("rules.txt", OLD), {"role": "user", "content": "And now?"}]
    assert _given(history) == history
