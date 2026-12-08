# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: every open page of an account hears of a change, and no other account does."""

from __future__ import annotations

import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core import live
from routes import agent_work, live as live_route
from state import tool_approvals
from storage import agent_work_db, studio_db
from utils.account_context import AccountContext, run_as

ALICE = AccountContext("a" * 32, "alice")


@pytest.fixture(autouse = True)
def fresh(monkeypatch):
    monkeypatch.setattr(live, "FRESH_SECONDS", 0.02)
    live._latest.clear()
    yield
    tool_approvals._pending.clear()


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(live_route.router, prefix = "/api/live")
    app.include_router(agent_work.router, prefix = "/api/agent-work")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    with TestClient(app) as client:
        yield client


def _since(topics: dict) -> str:
    return ",".join(f"{name}:{value}" for name, value in topics.items())


def _thread(thread_id: str) -> None:
    studio_db.upsert_chat_thread(
        {"id": thread_id, "title": "t", "modelType": "base", "createdAt": 1, "updatedAt": 1}
    )


def _changed(work) -> set[str]:
    before = live._read()
    work()
    return {name for name, value in live._read().items() if value != before[name]}


def test_each_kind_of_change_moves_its_topic():
    scope = agent_work_db.Scope("s1")
    assert _changed(lambda: _thread("live-1")) == {"chats"}
    assert _changed(lambda: agent_work_db.create_run("live-run", scope, "g", {}, [])) == {"work"}
    assert _changed(
        lambda: agent_work_db.save_list(scope, [{"content": "a", "status": "pending"}])
    ) == {"work"}
    assert _changed(lambda: tool_approvals.begin_tool_decision("s1", "live-a")) == {"approvals"}
    assert _changed(lambda: tool_approvals.resolve_tool_decision("live-a", "allow")) == {
        "approvals"
    }
    assert _changed(lambda: live._read()) == set()


def test_a_page_waits_for_a_change_and_gets_one_it_missed_at_once(client, monkeypatch):
    topics = client.get("/api/live").json()["topics"]
    assert set(topics) == set(live.TOPICS)
    threading.Timer(0.4, _thread, ["live-2"]).start()
    started = time.monotonic()
    after = client.get("/api/live", params = {"since": _since(topics)}).json()["topics"]
    assert 0.3 < time.monotonic() - started < 5
    assert {name for name in topics if topics[name] != after[name]} == {"chats"}
    # The connection was away while it happened: the old state is answered at once.
    started = time.monotonic()
    assert client.get("/api/live", params = {"since": _since(topics)}).json()["topics"] == after
    assert time.monotonic() - started < 0.3
    monkeypatch.setattr(live_route, "HOLD_SECONDS", 0.2)
    assert client.get("/api/live", params = {"since": _since(after)}).json()["topics"] == after


def test_another_account_hears_nothing_of_it():
    before = run_as(ALICE, live._read)
    _thread("live-3")
    tool_approvals.begin_tool_decision("s1", "live-b")
    agent_work_db.create_run("live-run-2", agent_work_db.Scope("s1"), "g", {}, [])
    assert run_as(ALICE, live._read) == before
    assert tool_approvals.pending_of(ALICE.account_id) == []


def test_what_waits_for_the_user_is_shown_with_all_it_would_do(client):
    tool_approvals.begin_tool_decision("s1", "live-c")
    tool_approvals.note_host_access("live-c", "terminal", {"command": "make"})
    tool_approvals.begin_tool_decision("s1", "live-d")
    tool_approvals.note_host_access("live-d", "terminal", {"command": "x" * 20_000})
    first, second = client.get("/api/agent-work/approvals").json()["approvals"]
    assert (first["approvalId"], first["tool"], first["complete"]) == ("live-c", "terminal", True)
    assert '"command": "make"' in first["arguments"] and first["sessionId"] == "s1"
    assert second["complete"] is False  # cut: to be answered in the chat
    tool_approvals.resolve_tool_decision("live-c", "deny", session_id = "s1")
    assert len(client.get("/api/agent-work/approvals").json()["approvals"]) == 1


def test_a_reply_under_way_is_listed_whatever_model_writes_it(client):
    _thread("live-4")
    with agent_work_db.connect() as conn:
        for number, (role, run) in enumerate(
            [("user", "ask"), ("assistant", "r1"), ("assistant", "r2")]
        ):
            conn.execute(
                "INSERT INTO chat_messages (id, thread_id, role, content_json, created_at)"
                " VALUES (?, 'live-4', ?, '[]', ?)",
                (f"live-{run}", role, number),
            )
        for run, status in (("live-r1", "running"), ("live-r2", "completed")):
            conn.execute(
                "INSERT INTO chat_generation_runs (id, owner_subject, thread_id, user_message_id,"
                " assistant_message_id, request_hash, request_json, worker_token, status, created_at,"
                " updated_at) VALUES (?, 'unsloth', 'live-4', 'live-ask', ?, 'h', '{}', 'w', ?, 1, 1)",
                (run, run, status),
            )
    (chat,) = client.get("/api/agent-work/running").json()["chats"]
    assert (chat["runId"], chat["threadId"], chat["title"]) == ("live-r1", "live-4", "t")
    assert agent_work_db.thread_of_generation("live-r1") == "live-4"


def test_pages_and_devices_that_wait_do_not_fill_the_log():
    from loggers.handlers import _is_quiet_success as quiet

    assert quiet("GET", "/api/live", 200, False) and not quiet("GET", "/api/live", 500, False)
    assert quiet("POST", "/api/devices/link/poll", 200, False)
    assert quiet("POST", "/api/devices/link/result/abc", 200, False)
    for path, status in (("poll", 401), ("pair", 200), ("pair", 403), ("hello", 200)):
        assert not quiet("POST", f"/api/devices/link/{path}", status, False)
