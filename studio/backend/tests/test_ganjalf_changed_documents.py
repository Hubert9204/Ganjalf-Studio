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
            # On page 3, as what _result says was read.
            "INSERT INTO chunks(id, document_id, scope, chunk_index, text, token_count, page_number) "
            "VALUES(?,?,?,?,?,?,3)",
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
    assert changed_since.without(history, {"project_id": "p1"}) is history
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
    assert changed_since.without(history, {"project_id": "p1"}) is history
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
    given = changed_since.without(history, {"project_id": "p1"})
    assert OLD not in given[0]["content"] and given[2] is history[2]


def test_another_choice_of_documents_is_not_a_change(rag_conn):
    _add(rag_conn, "project_p1", "d1", "rules.txt", [OLD])
    history = [_result("rules.txt", OLD)]
    assert changed_since.without(history, {"project_id": "p2"}) is history


def test_only_the_document_that_changed_is_named(rag_conn):
    _add(rag_conn, "project_p1", "d1", "rules.txt", [NEW])
    _add(rag_conn, "project_p1", "d2", "menu.txt", ["Soup on Monday."])
    history = [_result("rules.txt", OLD), _result("menu.txt", "Soup on Monday.")]
    given = changed_since.without(history, {"project_id": "p1"})
    assert OLD not in given[0]["content"] and given[1] is history[1]


def test_earlier_turns_of_the_chat_and_other_tools_are_not_documents(rag_conn):
    turn = {"role": "tool", "content": '<chunk id="1" source="chat" turn="3">\nHello.\n</chunk>'}
    other = {"role": "tool", "content": "No matches."}
    typed = {"role": "user", "content": '<chunk id="1" source="rules.txt">\nHello.\n</chunk>'}
    history = [turn, other, typed, None]
    assert changed_since.without(history, {"project_id": "p1"}) is history


def test_a_chat_is_not_lost_when_the_check_fails(rag_conn, monkeypatch):
    def broken(*_):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(changed_since, "without", broken)
    history = [_result("rules.txt", OLD), {"role": "user", "content": "And now?"}]
    assert _given(history) == history


# ---------------------------------------------------------------- one passage at a time

FIVE = "The rated current is 5 A."
NINE = "The rated current is 9 A."
SAME = "The voltage is 24 V."
ASK = {"role": "user", "content": "And now?"}


def _shown(messages):
    return "\n".join(str(m["content"]) for m in messages if m["role"] == "tool")


def _opened(
    filename,
    page,
    text,
    version = "",
    picture = "",
):
    head = f"{filename}, page {page}. Its text, as far as it could be read (signs, exponents, fractions and roots are lost in it):"
    body = (
        f"{head}\n{text or '(none)'}\n[Copy formulas from the picture of the page: every sign.]\n"
    )
    return {
        "role": "tool",
        "name": "view_document_page",
        "content": body + (f"[Document version {version}.]\n" if version else "") + picture,
    }


def _page(conn, doc_id, page):
    conn.execute("UPDATE chunks SET page_number=? WHERE document_id=?", (page, doc_id))
    conn.commit()


def test_a_later_search_does_not_hide_an_older_passage(rag_conn):
    # Independent review: the second search found the part that had not changed, and 5 A stayed.
    _add(rag_conn, "project_p1", "d2", "Dati.pdf", [NINE, SAME])
    given = _given([_result("Dati.pdf", FIVE, SAME), _result("Dati.pdf", SAME), ASK])
    assert "5 A" not in _shown(given) and _shown(given).count(SAME) == 2
    assert '"Dati.pdf"' in given[-1]["content"]


def test_the_old_passage_goes_after_the_new_one_was_read_too(rag_conn):
    _add(rag_conn, "project_p1", "d2", "Dati.pdf", [NINE, SAME])
    given = _given([_result("Dati.pdf", FIVE), ASK, _result("Dati.pdf", NINE), ASK])
    assert "5 A" not in _shown(given) and NINE in _shown(given)
    assert "from the passages still shown" in given[-1]["content"]


def test_an_opened_page_that_changed_goes_with_its_picture(rag_conn):
    from core.inference.mcp_images import SENTINEL

    _add(rag_conn, "project_p1", "d2", "Dati.pdf", [NINE])
    _page(rag_conn, "d2", 3)
    picture = SENTINEL + '[{"data": "AAAA", "mimeType": "image/png"}]'
    given = _given([_opened("Dati.pdf", 3, FIVE, picture = picture), ASK])
    assert "5 A" not in _shown(given) and "AAAA" not in _shown(given)
    assert _shown(given).startswith("Dati.pdf, page 3. ") and '"Dati.pdf"' in given[-1]["content"]
    # The same page as it is now stays, picture and all.
    now = [_opened("Dati.pdf", 3, NINE, picture = picture), ASK]
    assert _given(now) == now


def test_a_page_without_text_goes_by_its_version(rag_conn):
    _add(rag_conn, "project_p1", "abcdef0123", "Scan.pdf", ["Another page."])
    _page(rag_conn, "abcdef0123", 1)
    same = [_opened("Scan.pdf", 2, "", "abcdef01"), ASK]
    assert _given(same) == same
    assert "not shown any more" in _shown(_given([_opened("Scan.pdf", 2, "", "99999999"), ASK]))
    # Read before versions were written: nothing tells, and it is left as it is.
    old = [_opened("Scan.pdf", 2, ""), ASK]
    assert _given(old) == old


def test_what_the_tool_writes_is_what_is_read_back(rag_conn, monkeypatch):
    from core.rag import page_view

    _add(rag_conn, "project_p1", "0123456789", "Dati.pdf", ["V = √R.", FIVE])
    _page(rag_conn, "0123456789", 3)
    monkeypatch.setattr(page_view, "_file_of", lambda document: "Dati.pdf")
    drawn = {"picture": "AAAA", "roots": (["R"], [""])}
    monkeypatch.setattr(page_view.page_drawing, "draw", lambda *_: drawn)
    for path in ("Dati.pdf", None):
        monkeypatch.setattr(page_view, "_file_of", lambda document, path = path: path)
        said = page_view.view_document_page(
            {"document": "Dati.pdf", "page": 3}, {"project_id": "p1"}
        )
        assert "[Document version 01234567.]" in said and FIVE in said
        read = [{"role": "tool", "content": said}, ASK]
        assert _given(read) == read
        rag_conn.execute("UPDATE chunks SET text=? WHERE text=?", (NINE, FIVE))
        rag_conn.commit()
        assert "5 A" not in _shown(_given(read))
        rag_conn.execute("UPDATE chunks SET text=? WHERE text=?", (FIVE, NINE))
        rag_conn.commit()


def test_other_documents_and_other_projects_keep_their_passages(rag_conn):
    _add(rag_conn, "project_p1", "d1", "Dati.pdf", [NINE])
    _add(rag_conn, "project_p1", "d2", "Menu.pdf", ["Soup on Monday."])
    _add(rag_conn, "project_p2", "d3", "Altro.pdf", ["As it was. And more."])
    history = [_result("Menu.pdf", "Soup on Monday."), _result("Altro.pdf", "As it was."), ASK]
    assert _given(history) == history


def test_the_request_itself_is_cleaned_before_its_pictures_are_taken_out(rag_conn):
    from models.inference import ChatMessage
    from routes import inference

    _add(rag_conn, "project_p1", "d2", "Dati.pdf", [NINE])
    _page(rag_conn, "d2", 3)
    messages = [
        ChatMessage(role = m["role"], content = m["content"], name = m.get("name"))
        for m in (_opened("Dati.pdf", 3, FIVE), ASK)
    ]
    payload = types.SimpleNamespace(messages = messages, rag_scope = {"project_id": "p1"})
    assert asyncio.run(inference._drop_changed_passages(payload))
    assert "5 A" not in payload.messages[0].content and payload.messages[1].content == "And now?"
    assert not asyncio.run(inference._drop_changed_passages(payload))
    # The note comes later, and finds what was taken out.
    given = _given([m.model_dump() for m in payload.messages])
    assert '"Dati.pdf"' in given[-1]["content"]


def test_the_page_asks_which_passages_are_still_true(rag_conn, monkeypatch):
    from routes import rag

    owned = []
    monkeypatch.setattr(rag, "_require_scope_owner", lambda kind, one, conn: owned.append(one))

    _add(rag_conn, "project_p1", "d2", "Dati.pdf", [NINE, SAME])
    _page(rag_conn, "d2", 3)
    ask = lambda **scope: rag.passages_still_there(  # noqa: E731
        rag.PassagesRequest(
            **scope,
            passages = [
                {"filename": "Dati.pdf", "text": FIVE},
                {"filename": "Dati.pdf", "text": NINE},
                {"filename": "Dati.pdf", "text": f"{NINE}\n{SAME}", "page": 3, "opened": True},
                {"filename": "Dati.pdf", "text": f"{FIVE}\n{SAME}", "page": 3, "opened": True},
                {"filename": "Tolto.pdf", "text": SAME},
            ],
        ),
        "me",
    )
    assert ask(project_id = "p1", thread_id = "t") == {"current": [False, True, True, False, False]}
    # Another choice of documents says nothing against them, and does not make an old one true.
    assert ask(thread_id = "t") == {"current": [False, True, True, False, False]}
    assert owned == ["p1"]
    with pytest.raises(rag.HTTPException):
        ask()


def test_a_drawing_that_changed_under_the_same_words_goes(rag_conn):
    _add(rag_conn, "project_p1", "abcdef0123", "Dati.pdf", [NINE])
    _page(rag_conn, "abcdef0123", 3)
    same = [_opened("Dati.pdf", 3, NINE, "abcdef01"), ASK]
    assert _given(same) == same
    assert "not shown any more" in _shown(_given([_opened("Dati.pdf", 3, NINE, "99999999"), ASK]))


def test_a_passage_cut_elsewhere_is_the_same_text(rag_conn):
    # A line added at the top of the page moves every cut after it.
    page = f"A new first line.\n{SAME}\n{NINE}"
    _add(rag_conn, "project_p1", "d2", "Dati.pdf", [page[:30], page[25:]])
    for index, (start, end) in enumerate(((0, 30), (25, len(page)))):
        rag_conn.execute(
            "UPDATE chunks SET source_page_index=0, page_char_start=?, page_char_end=? WHERE id=?",
            (start, end, f"d2-{index}"),
        )
    rag_conn.commit()
    history = [_result("Dati.pdf", SAME, f"{SAME}\n{NINE}"), ASK]
    assert _given(history) == history
    assert "5 A" not in _shown(_given([_result("Dati.pdf", f"{SAME}\n{FIVE}"), ASK]))


# ---------------------------------------------------------------- the page a passage is quoted from


def _paged(
    conn,
    doc_id,
    *texts,
    scope = "project_p1",
    filename = "Dati.pdf",
):
    """A document whose passages say which page they are of."""
    _add(conn, scope, doc_id, filename, [text for _, text in texts])
    for index, (page, _) in enumerate(texts):
        conn.execute(
            "UPDATE chunks SET page_number=?, source_page_index=? WHERE id=?",
            (page, page and page - 1, f"{doc_id}-{index}"),
        )
    conn.commit()


def test_a_sentence_that_moved_is_not_on_its_old_page(rag_conn):
    # Independent review: page 3 says 9 A now, and page 7 still says the old sentence.
    _paged(rag_conn, "d2", (3, NINE), (7, FIVE))
    given = _given([_result("Dati.pdf", FIVE), ASK])
    assert "5 A" not in _shown(given) and '"Dati.pdf"' in given[-1]["content"]
    # Found on the page it is on now, it stays.
    moved = _result("Dati.pdf", FIVE)
    moved["content"] = moved["content"].replace('page="3"', 'page="7"')
    assert _given([moved, ASK]) == [moved, ASK]


def test_the_same_text_on_the_same_page_stays(rag_conn):
    _paged(rag_conn, "d2", (3, SAME), (3, NINE), (7, FIVE))
    assert _given([_result("Dati.pdf", SAME), ASK]) == [_result("Dati.pdf", SAME), ASK]
    # Two passages of one page that are cut elsewhere now, but not two pages in one.
    for index, (start, end) in enumerate(((0, 20), (21, 60))):
        rag_conn.execute(
            "UPDATE chunks SET page_char_start=?, page_char_end=? WHERE id=?",
            (start, end, f"d2-{index}"),
        )
    rag_conn.commit()
    both = [_result("Dati.pdf", f"{SAME} {NINE}"[2:]), ASK]
    assert "not shown any more" in _shown(_given([_result("Dati.pdf", f"{NINE} {FIVE}"), ASK]))
    assert "24 V" in _shown(_given(both))


def test_a_document_without_pages_is_looked_up_whole(rag_conn):
    _paged(rag_conn, "d1", (None, NINE), (None, SAME), filename = "Note.txt")
    plain = _result("Note.txt", SAME)
    plain["content"] = plain["content"].replace(' page="3"', "")
    assert "page" not in plain["content"]
    assert _given([plain, ASK]) == [plain, ASK]
    # Quoted with a page, and the document has none now: that page says nothing any more.
    assert "not shown any more" in _shown(_given([_result("Note.txt", SAME), ASK]))


def test_a_renamed_document_and_one_of_the_same_name_elsewhere(rag_conn):
    _paged(rag_conn, "d1", (3, NINE), (7, FIVE))
    _paged(rag_conn, "d2", (3, FIVE), scope = "project_p2")
    # The one of this project decides, though another project has the old one.
    assert "5 A" not in _shown(_given([_result("Dati.pdf", FIVE), ASK]))
    # A name that no document has any more is not a reference.
    assert "not shown any more" in _shown(_given([_result("Vecchio.pdf", NINE), ASK]))


def test_the_page_asks_with_the_page_of_the_passage(rag_conn, monkeypatch):
    from routes import rag

    monkeypatch.setattr(rag, "_require_scope_owner", lambda *_: None)
    _paged(rag_conn, "d2", (3, NINE), (7, FIVE))
    asked = [(FIVE, 3), (FIVE, 7), (NINE, 3), (NINE, 7), (FIVE, None)]
    said = rag.passages_still_there(
        rag.PassagesRequest(
            project_id = "p1",
            passages = [{"filename": "Dati.pdf", "text": t, "page": p} for t, p in asked],
        ),
        "me",
    )
    assert said == {"current": [False, True, True, False, True]}
