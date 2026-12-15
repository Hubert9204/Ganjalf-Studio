"""Ganjalf: the trace of what the agents did (core/inference/agent_trace.py) and its routes."""

from __future__ import annotations

import json
import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference import agent_tools, agent_trace, file_history, tools
from core.plugins import agents, supervisor
from routes.agent_work import router
from storage import agent_work_db as db, studio_db

SERVER = ("http://127.0.0.1:1", None)
SECRET = "hf_" + "a1B2" * 9


@pytest.fixture(autouse = True)
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(tmp_path))
    (tmp_path / "app.py").write_text("def answer():\n    return 42\n")
    db.forget_server_for_tests()
    agent_tools.forget_todos()
    agent_trace._opened.clear()
    return tmp_path


@pytest.fixture
def turn():
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO chat_threads (id, title, model_type, model_id, archived, created_at)"
            " VALUES ('t1', 't', 'base', 'm', 0, 1)"
        )
    token = file_history._TURN.set(("t1", "message-1"))
    model = agent_trace._model.set("my-model")
    yield
    agent_trace._model.reset(model)
    file_history._TURN.reset(token)


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router, prefix = "/api/agent-work")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    return TestClient(app)


def stored_text():
    with db.connect() as conn:
        return repr(
            [
                tuple(r)
                for table in ("agent_traces", "agent_trace_events", "agent_tasks", "agent_runs")
                for r in conn.execute(f"SELECT * FROM {table}")
            ]
        )


def test_a_chat_turns_tool_calls_make_one_trace(turn, client):
    tools.execute_tool("read_file", {"path": "app.py"}, session_id = "t1", thread_id = "t1")
    tools.execute_tool("read_file", {"path": "nope.py"}, session_id = "t1", thread_id = "t1")
    (trace,) = client.get("/api/agent-work/traces?thread_id=t1").json()["traces"]
    assert (trace["kind"], trace["requestId"], trace["model"]) == ("chat", "message-1", "my-model")
    events = client.get(f"/api/agent-work/traces/{trace['id']}").json()["events"]
    assert [(e["kind"], e["name"], e["status"]) for e in events] == [
        ("tool", "read_file", "ok"),
        ("tool", "read_file", "error"),
    ]
    assert events[0]["data"]["arguments"] == {"path": "app.py"}
    assert "def answer" in events[0]["data"]["result"] and events[0]["durationMs"] >= 0


def test_credentials_never_reach_the_trace(turn, project):
    # The last line is the QA campaign's SEC-06 fixture (O-017): its trace holds no key either.
    (project / "env.txt").write_text(
        f"HF_TOKEN={SECRET}\npassword: hunter2hunter2\n"
        "API_KEY=sk-qa-FAKE-7f3c9a1e5b2d4c6e8a0b1d3f5e7a9c1b\n"
    )
    tools.execute_tool("read_file", {"path": "env.txt"}, session_id = "t1", thread_id = "t1")
    tools.execute_tool(
        "grep",
        {
            "pattern": f"Authorization: Bearer {SECRET}",
            "api_key": "plainvalue1",
            "nested": [{"password": "pw"}],
        },
        session_id = "t1",
        thread_id = "t1",
    )
    agent_trace.current("t1", "t1").add("tool", "x", error = f"token={SECRET}")
    text = stored_text()
    assert SECRET not in text and "hunter2" not in text and "plainvalue1" not in text
    assert "7f3c9a1e5b2d" not in text
    assert "'pw'" not in text and '"pw"' not in text and "<redacted>" in text


def test_long_arguments_are_cut(turn):
    tools.execute_tool(
        "edit_file",
        {"path": "big.txt", "edits": [{"old_string": "", "new_string": "x" * 50_000}]},
        session_id = "t1",
        thread_id = "t1",
    )
    (trace,) = db.list_traces()
    (event,) = db.get_trace(trace["id"])["events"]
    assert len(json.dumps(event["data"]["arguments"])) <= agent_trace.MAX_ARGUMENT_CHARS
    assert "50000 chars" in json.dumps(event["data"]["arguments"])


def test_nothing_is_recorded_when_off_for_temporary_chats_or_outside_a_turn(turn, monkeypatch):
    monkeypatch.setenv("GANJALF_AGENT_TRACE", "0")
    tools.execute_tool("read_file", {"path": "app.py"}, session_id = "t1", thread_id = "t1")
    monkeypatch.delenv("GANJALF_AGENT_TRACE")
    file_history._TURN.set(("temporary", "message-2"))
    tools.execute_tool(
        "read_file", {"path": "app.py"}, session_id = "temporary", thread_id = "temporary"
    )
    file_history._TURN.set(None)
    tools.execute_tool("read_file", {"path": "app.py"}, session_id = "api")
    assert db.list_traces() == []


def test_a_tool_that_raises_is_recorded_and_still_raises(turn, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("kaput")

    monkeypatch.setattr(tools, "_execute_tool_unhooked", broken)
    with pytest.raises(RuntimeError):
        tools.execute_tool("read_file", {}, session_id = "t1", thread_id = "t1")
    (trace,) = db.list_traces()
    assert "kaput" in db.get_trace(trace["id"])["events"][0]["data"]["result"]


def test_a_busy_database_does_not_hold_the_agent_up(turn):
    tools.execute_tool("read_file", {"path": "app.py"}, session_id = "t1", thread_id = "t1")
    with db.connect("BEGIN IMMEDIATE"):  # somebody else is writing
        started = time.monotonic()
        out = tools.execute_tool("read_file", {"path": "app.py"}, session_id = "t1", thread_id = "t1")
        assert "def answer" in out and time.monotonic() - started < 3


def test_a_broken_database_never_breaks_a_tool(turn, monkeypatch):
    monkeypatch.setattr(db, "add_trace_event", lambda *_a: 1 / 0)
    assert "def answer" in tools.execute_tool(
        "read_file", {"path": "app.py"}, session_id = "t1", thread_id = "t1"
    )


def test_a_plan_can_be_followed_from_the_request_to_the_end(turn, monkeypatch, client):
    """Real run_agent and tools; only the model's turns are scripted."""
    reasoning = "SECRET THOUGHT"

    def fake_post(
        base_url,
        headers,
        payload,
        timeout,
        cancel_event = None,
    ):
        usage = {"prompt_tokens": 100, "completion_tokens": 10}
        if payload["messages"][-1]["role"] == "tool":
            return {
                "content": "it is 42\nRESULT: done",
                "reasoning": reasoning,
                "tool_calls": [],
                "usage": usage,
            }
        function = {"name": "grep", "arguments": '{"pattern": "def answer"}'}
        return {
            "content": reasoning,
            "reasoning": reasoning,
            "usage": usage,
            "tool_calls": [{"id": "1", "function": function}],
        }

    monkeypatch.setattr(agents, "_post", fake_post)
    tasks = [
        {"id": "a", "agent": "explore", "task": "find answer"},
        {"id": "b", "agent": "explore", "task": "explain it", "depends_on": ["a"]},
    ]
    report = supervisor.run_plan({"goal": "g", "tasks": tasks}, session_id = "t1", server = SERVER)
    assert "2/2 tasks completed" in report
    plan = next(
        t for t in client.get("/api/agent-work/traces").json()["traces"] if t["kind"] == "plan"
    )
    assert plan["status"] == "completed" and plan["requestId"] == "message-1" and plan["finishedAt"]
    events = client.get(f"/api/agent-work/traces/{plan['id']}").json()["events"]
    assert [e["kind"] for e in events] == [
        "request",
        "plan",
        *(["assign", "agent_start", "tool", "agent_end", "task_end"] * 2),
        "end",
    ]
    tool = events[4]
    assert (tool["name"], tool["agent"], tool["taskId"], tool["status"]) == (
        "grep",
        "explore",
        "a",
        "ok",
    )
    ended = events[5]["data"]
    assert (ended["prompt_tokens"], ended["completion_tokens"], ended["tool_calls"]) == (200, 20, 1)
    assert reasoning not in stored_text()
    run = client.get(f"/api/agent-work/runs/{plan['runId']}").json()
    assert [task["status"] for task in run["tasks"]] == ["completed", "completed"]
    assert client.get("/api/agent-work/runs").json()["runs"][0]["id"] == plan["runId"]


def test_parallel_events_keep_distinct_places(turn):
    span = agent_trace.current("t1", "t1")
    threads = [
        threading.Thread(target = lambda: [span.add("tool", "x") for _ in range(10)])
        for _ in range(6)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [e["seq"] for e in db.get_trace(span.trace_id)["events"]] == list(range(1, 61))


def test_traces_are_bounded_and_go_with_their_chat(turn, monkeypatch):
    monkeypatch.setattr(db, "MAX_TRACES", 2)
    monkeypatch.setattr(db, "MAX_TRACE_EVENTS", 3)
    spans = [agent_trace.start("t1", kind = "plan", thread_id = "t1") for _ in range(4)]
    for index in range(6):
        spans[-1].add("tool", str(index))
    spans[-1].add("end", status = "completed", closing = True)
    assert [e["name"] for e in db.get_trace(spans[-1].trace_id)["events"]] == ["0", "1", "2", None]
    assert len(db.list_traces()) == 2
    studio_db.delete_chat_threads(["t1"])
    assert db.list_traces() == []
    spans[-1].add("tool", "late")  # its chat is gone: nothing to add to, nothing raised


def test_a_trace_the_server_left_open_is_interrupted(turn):
    span = agent_trace.start("t1", kind = "plan", thread_id = "t1")
    db.forget_server_for_tests()
    assert db.get_trace(span.trace_id)["status"] == "interrupted"


def test_the_lists_say_what_the_work_was_about(turn, client):
    span = agent_trace.current("t1", "t1")
    span.add("tool", "grep", status = "ok")
    span.add("tool", "terminal", status = "error")
    title = studio_db.get_chat_thread("t1")["title"]
    (trace,) = client.get("/api/agent-work/traces").json()["traces"]
    assert (trace["threadTitle"], trace["eventCount"], trace["failedTools"]) == (title, 2, 1)
    db.create_run("r1", db.Scope("t1", "t1"), "the goal", {}, [])
    (run,) = client.get("/api/agent-work/runs").json()["runs"]
    assert run["threadTitle"] == title
    plan = agent_trace.start("t1", kind = "plan", run_id = "r1", thread_id = "t1")
    assert client.get("/api/agent-work/runs/r1").json()["traceIds"] == [plan.trace_id]
    assert client.get(f"/api/agent-work/traces/{plan.trace_id}").json()["goal"] == "the goal"


def test_giving_an_interrupted_plan_up_over_http(client):
    db.create_run("r1", db.Scope("s"), "g", {}, [])
    assert client.get("/api/agent-work/overview").json()["running"] == 1
    assert client.post("/api/agent-work/runs/r1/close").status_code == 409
    db.forget_server_for_tests()
    assert client.get("/api/agent-work/overview").json()["interruptedRuns"] == 1
    assert client.post("/api/agent-work/runs/r1/close").json()["status"] == "cancelled"
    assert client.post("/api/agent-work/runs/nope/close").status_code == 404


def test_a_database_from_before_the_reviews_gains_their_column(client):
    with db.connect() as conn:
        conn.execute("ALTER TABLE agent_runs DROP COLUMN reviews_json")
        db.ensure_tables(conn)
    db.create_run("r1", db.Scope("s"), "g", {}, [])
    assert db.get_run("r1")["reviews"] == []


def test_deciding_about_an_interrupted_task_over_http(client):
    agent_tools.todo_write({"todos": [{"content": "Deploy", "status": "in_progress"}]}, "s")
    db.forget_server_for_tests()
    agent_tools.forget_todos()
    (task,) = client.get("/api/agent-work/tasks?interrupted=true").json()["tasks"]
    agent_tools.current_todos("s")
    url = f"/api/agent-work/tasks/{task['id']}/decide"
    assert client.post(url, json = {"decision": "rerun"}).status_code == 422
    assert client.post(url, json = {"decision": "cancel"}).json()["status"] == "cancelled"
    assert client.post(url, json = {"decision": "cancel"}).status_code == 409
    assert (
        client.post("/api/agent-work/tasks/nope/decide", json = {"decision": "cancel"}).status_code
        == 404
    )
    assert agent_tools.current_todos("s")[0]["status"] == "cancelled"
    assert agent_tools.interrupted_note("s") == ""


def test_a_streamed_turn_ends_its_trace_and_a_continued_one_runs_again(turn, client):
    import asyncio

    from routes.inference import _ending_turn

    tools.execute_tool("read_file", {"path": "app.py"}, session_id = "t1", thread_id = "t1")
    trace_id = agent_trace.turn_trace_id("message-1")
    assert db.get_trace(trace_id)["status"] == "running"

    closed = []

    async def chunks(fail = False):
        try:
            yield b"data: one\n\n"
            if fail:
                raise RuntimeError("broken stream")
            yield b"data: two\n\n"
        finally:
            closed.append(True)

    async def read(stream, stop_after = None):
        got = []
        async for chunk in stream:
            got.append(chunk)
            if stop_after and len(got) == stop_after:
                await stream.aclose()  # the browser went away: Stop
                break
        return got

    assert asyncio.run(read(_ending_turn(chunks(), "message-1"))) == [
        b"data: one\n\n",
        b"data: two\n\n",
    ]
    assert db.get_trace(trace_id)["status"] == "completed"

    agent_trace.resume_turn("message-1")
    assert db.get_trace(trace_id)["status"] == "running"
    asyncio.run(read(_ending_turn(chunks(), "message-1"), stop_after = 1))
    assert db.get_trace(trace_id)["status"] == "cancelled"
    # The relayed stream was closed too, so its own cleanup ran.
    assert closed == [True, True]

    agent_trace.resume_turn("message-1")
    with pytest.raises(RuntimeError):
        asyncio.run(read(_ending_turn(chunks(fail = True), "message-1")))
    assert db.get_trace(trace_id)["status"] == "failed"
    (listed,) = client.get("/api/agent-work/traces?thread_id=t1").json()["traces"]
    assert listed["status"] == "failed" and listed["finishedAt"]


def test_ending_a_turn_leaves_plans_and_unknown_turns_alone(turn):
    span = agent_trace.start("t1", kind = "plan", thread_id = "t1")
    db.end_chat_trace(span.trace_id, "completed")
    assert db.get_trace(span.trace_id)["status"] == "running"
    agent_trace.end_turn("never-traced", "completed")
    agent_trace.end_turn(None, "completed")
    with pytest.raises(ValueError):
        db.end_chat_trace(span.trace_id, "running")


def test_a_stopped_plan_of_this_chat_is_resumed_not_redone(turn):
    plan = [{"type": "function", "function": {"name": supervisor.RUN_PLAN}}]
    nodes = [
        {"key": "core", "agent": "general-purpose", "content": "core", "depends_on": []},
        {"key": "ui", "agent": "general-purpose", "content": "ui", "depends_on": ["core"]},
    ]
    db.create_run("r1", db.Scope("t1", "t1"), "Build the  browser\n in PySide6", {}, nodes)
    # Still running: nothing to say.
    assert supervisor.stopped_plan_note(plan, "t1", "t1") == ""
    db.update_run_task("r1", "core", status = "completed")
    db.finish_run("r1", "cancelled", error = "stopped by the user")
    note = supervisor.stopped_plan_note(plan, "t1", "t1")
    assert 'resume: "r1"' in note and "Build the browser in PySide6" in note
    assert "tasks not done: ui." in note and "core" not in note.split("tasks not done")[1]
    # Not where run_plan is not offered, nor for another chat.
    assert supervisor.stopped_plan_note([], "t1", "t1") == ""
    assert supervisor.stopped_plan_note(plan, "t1", "other") == ""
    # A newer plan, or the plan completed: nothing either.
    db.update_run_task("r1", "ui", status = "completed")
    assert supervisor.stopped_plan_note(plan, "t1", "t1") == ""
    db.update_run_task("r1", "ui", status = "blocked")
    db.create_run("r2", db.Scope("t1", "t1"), "other work", {}, [])
    assert supervisor.stopped_plan_note(plan, "t1", "t1") == ""


def test_a_turn_stopped_with_its_cancel_id_ends_cancelled_though_its_stream_ends_cleanly(turn):
    import asyncio

    from routes import inference

    tools.execute_tool("read_file", {"path": "app.py"}, session_id = "t1", thread_id = "t1")
    trace_id = agent_trace.turn_trace_id("message-1")

    async def chunks():
        yield b"data: one\n\n"
        # Stop: the server sees the cancel and ends the stream as if it had finished.
        inference._cancel_by_cancel_id_or_stash("cancel-1")

    async def read(stream):
        return [chunk async for chunk in stream]

    asyncio.run(read(inference._ending_turn(chunks(), "message-1", "cancel-1")))
    assert db.get_trace(trace_id)["status"] == "cancelled"
    agent_trace.resume_turn("message-1")
    asyncio.run(read(inference._ending_turn(chunks(), "message-1", "another-request")))
    assert db.get_trace(trace_id)["status"] == "completed"
    assert inference._was_cancelled("cancel-1") and not inference._was_cancelled(None)
