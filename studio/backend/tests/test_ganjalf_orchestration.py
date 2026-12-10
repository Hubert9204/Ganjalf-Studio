"""Ganjalf: plans that look at the machine, find another way, ask the user and use a chosen connection
(core/plugins/resources.py, supervisor.py, model_router.py)."""

from __future__ import annotations

import http.server
import json
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference import tools
from core.plugins import agents, model_router, resources, supervisor
from core.plugins.supervisor import Supervisor
from routes import agent_work, inference as routes
from storage import agent_work_db as db, credential_secrets, providers_db
from utils.account_context import current_account_id

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_ganjalf_model_router import llama  # noqa: E402
from test_ganjalf_supervisor import SERVER, FakeAgents, plan, task  # noqa: E402


@pytest.fixture(autouse = True)
def _quick(monkeypatch, tmp_path):
    monkeypatch.setattr(resources, "_latest", (0.0, None))
    monkeypatch.setattr(resources, "_memory", lambda: {"totalGb": 64.0, "freeGb": 48.0})
    monkeypatch.setattr(supervisor, "RETRY_WAIT_S", 0.0)
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(tmp_path))
    monkeypatch.setenv("GANJALF_PLAN_CHECKS", "0")
    db.forget_server_for_tests()
    yield
    db.forget_server_for_tests()


def machine(monkeypatch, free):
    """A machine whose free memory is ``free()``; the decision about it is the real one."""
    monkeypatch.setattr(
        resources,
        "snapshot",
        lambda fresh = False: {
            "memory": {"totalGb": 32.0, "freeGb": free()},
            "models": [],
            "agents": 0,
        },
    )


# --- resources ------------------------------------------------------------------------------------


READ_MEMORY = resources._memory


def test_the_reading_is_of_this_machine(monkeypatch):
    import psutil

    monkeypatch.setattr(resources, "_memory", READ_MEMORY)

    seen = resources.snapshot(fresh = True)
    assert 0 < seen["memory"]["freeGb"] <= seen["memory"]["totalGb"]
    assert seen["memory"]["totalGb"] <= psutil.virtual_memory().total / 2**30 + 0.1
    assert seen["cpuCount"] == psutil.cpu_count()


def test_little_memory_means_fewer_agents(monkeypatch):
    for free, most in ((20.0, 3), (2.9, 2), (0.9, 1)):
        machine(monkeypatch, lambda free = free: free)
        fake = FakeAgents(seconds = 0.15)
        nodes = plan(task("a"), task("b"), task("c"))
        sup = Supervisor("g", nodes, session_id = "s", run_one = fake, parallel = 3)
        real = resources.room
        # Memory an agent takes is gone from what is free.
        monkeypatch.setattr(
            resources,
            "room",
            lambda plan_id, slots, mine, wanted, free = free: (
                machine(monkeypatch, lambda: free - mine * 1.0)
                or real(plan_id, slots, mine, wanted)
            ),
        )
        sup.run_tasks()
        monkeypatch.setattr(resources, "room", real)
        assert sup.finished and fake.most == most, free


def test_a_plan_waits_for_memory_and_goes_on(monkeypatch):
    since = time.monotonic()
    machine(monkeypatch, lambda: 0.2 if time.monotonic() - since < 1.5 else 8.0)
    fake, said = FakeAgents(), []
    sup = Supervisor(
        "g", plan(task("a")), session_id = "s", run_one = fake, parallel = 1, emit = said.append
    )
    sup.run_tasks()
    assert sup.finished and time.monotonic() - since >= 1.5
    assert any("only 0.2 GB of memory are free" in line for line in said)


def test_a_plan_that_never_gets_memory_says_so(monkeypatch):
    monkeypatch.setenv("GANJALF_RESOURCE_WAIT_SECONDS", "1")
    machine(monkeypatch, lambda: 0.1)
    fake = FakeAgents()
    sup = Supervisor("g", plan(task("a")), session_id = "s", run_one = fake, parallel = 1)
    sup.run_tasks()
    assert fake.calls == [] and sup.nodes[0].status == "blocked"
    assert "no room for another agent: only 0.1 GB" in sup.nodes[0].error


def test_agents_of_others_take_slots(monkeypatch):
    machine(monkeypatch, lambda: 30.0)
    with resources.present(resources.AtWork("x", "other")):
        full = resources.room("p", 2, 1, 2)
        assert full.agents == 0 and "1 other agents use the model's 2 slots" in full.reason
        assert resources.room("p", 2, 0, 2).agents == 1
    assert resources.room("p", 2, 1, 2).agents == 1


def test_the_route_shows_only_the_callers_agents(monkeypatch):
    app = FastAPI()
    app.include_router(agent_work.router, prefix = "/api/agent-work")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    mine = resources.AtWork("explore", current_account_id(), plan_id = "p1", task = "t1")
    with resources.present(mine), resources.present(resources.AtWork("secret", "other")):
        mine.did("grep")
        seen = TestClient(app).get("/api/agent-work/resources").json()
    assert seen["agents"] == 2
    assert [(a["agent"], a["step"], a["planId"]) for a in seen["atWork"]] == [
        ("explore", "grep", "p1")
    ]
    assert "secret" not in json.dumps(seen)


# --- another way ----------------------------------------------------------------------------------


def answers(monkeypatch, *given):
    asked = []

    def ask(prompt, schema, **kwargs):
        asked.append(prompt)
        return given[min(len(asked), len(given)) - 1]

    monkeypatch.setattr(supervisor, "ask_json", ask)
    return asked


def run_stored(monkeypatch, fake, arguments):
    monkeypatch.setattr(agents, "run_agent", fake)
    return supervisor.run_plan(arguments, session_id = "thread-1", server = SERVER)


def test_a_stuck_plan_splits_the_rest_anew_and_keeps_what_is_done(monkeypatch):
    asked = answers(
        monkeypatch,
        {
            "tasks": [{**task("b", ["a"]), "task": "do other"}, task("c2", ["b"])],
            "reason": "by hand",
        },
    )
    fake = FakeAgents({"b": "incomplete - the tool is missing"})
    said = run_stored(
        monkeypatch, fake, {"goal": "g", "tasks": [task("a"), task("b", ["a"]), task("c", ["b"])]}
    )
    assert fake.keys().count("a") == 1 and fake.keys()[-2:] == ["other", "c2"]
    assert "3/3 tasks completed" in said and "2 tasks were replaced" in said
    assert "the tool is missing" in asked[0] and "found a" in asked[0]
    run = db.get_run(db.list_runs()[0]["id"])
    assert run["status"] == "completed"
    by_key = {t["key"]: t for t in run["tasks"]}
    assert [k for k, t in by_key.items() if t["replaced"]] == ["b", "c"]
    assert by_key["c2"]["dependsOn"] == [by_key["b-2"]["id"]]
    assert by_key["b-2"]["dependsOn"] == [by_key["a"]["id"]]
    assert db.list_runs()[0]["taskCounts"] == {"completed": 3}


def test_another_way_is_looked_for_only_so_often(monkeypatch):
    asked = answers(monkeypatch, {"tasks": [task("b")], "reason": "again"})
    fake = FakeAgents({"b": "incomplete - no"})
    said = run_stored(monkeypatch, fake, {"goal": "g", "tasks": [task("b")]})
    assert len(asked) == 1 and "0/1 tasks completed" in said
    monkeypatch.setenv("GANJALF_SUPERVISOR_REPLANS", "0")
    run_stored(monkeypatch, fake, {"goal": "g", "tasks": [task("b")]})
    assert len(asked) == 1


def test_a_read_only_plan_gets_no_hands(monkeypatch):
    answers(monkeypatch, {"tasks": [task("w", agent = "general-purpose")], "reason": "write it"})
    fake = FakeAgents({"b": "incomplete - no"})
    said = run_stored(monkeypatch, fake, {"goal": "g", "tasks": [task("b")]})
    assert "w" not in fake.keys() and "only allowed to read" in said


# --- a question -------------------------------------------------------------------------------------


class Asks(FakeAgents):
    def __call__(
        self,
        arguments,
        *,
        record = None,
        **kwargs,
    ):
        if "do b" in arguments["task"] and "The answer: blue" not in arguments["task"]:
            self.calls.append(("b", arguments["agent"], arguments["task"]))
            record.status = "completed"
            record.report = "Two ways.\nRESULT: question - Which colour, red or blue?"
            return record.report
        return super().__call__(arguments, record = record, **kwargs)


def test_a_plan_asks_the_user_and_goes_on_with_the_answer(monkeypatch):
    answers(monkeypatch)
    fake = Asks()
    said = run_stored(monkeypatch, fake, {"goal": "g", "tasks": [task("a"), task("b", ["a"])]})
    run = db.list_runs()[0]
    assert run["status"] == "interrupted" and run["question"] == "Which colour, red or blue?"
    assert fake.keys() == ["a", "b"], "asked once, not tried again"
    assert "Which colour, red or blue?" in said and f'resume="{run["id"]}"' in said
    said = run_stored(monkeypatch, fake, {"resume": run["id"], "answer": "blue"})
    assert "2/2 tasks completed" in said and fake.keys().count("a") == 1
    assert db.list_runs()[0]["question"] is None


# --- a connection for a role ------------------------------------------------------------------------


@pytest.fixture
def connection(monkeypatch):
    """A real HTTP server that answers like an OpenAI-compatible one."""
    seen: list[tuple[str, dict, dict]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, dict(self.headers), body))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {"choices": [{"delta": {"content": "Far away.\nRESULT: done"}, "index": 0}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    providers_db.create_provider(
        "far",
        "custom",
        "My other computer",
        f"http://127.0.0.1:{server.server_port}/v1",
        models = ["org/model-x"],
    )
    credential_secrets.save_provider_api_key("far", "sk-very-secret")
    yield seen
    server.shutdown()


def explore():
    record = agents.AgentRecord()
    agent = {"agent": "explore", "task": "Look"}
    return agents.run_agent(agent, session_id = "s", record = record), record


def test_a_role_uses_a_connection_only_when_it_was_given_to_it(connection, monkeypatch):
    monkeypatch.setattr(routes, "_llama_cpp_backend", llama("big"))
    local = []
    real = agents._post
    monkeypatch.setattr(
        agents,
        "_post",
        lambda base_url, *rest, **options: real(base_url, *rest, **options)
        if isinstance(base_url, model_router.Remote)
        else local.append(base_url) or {"content": "Here.\nRESULT: done", "tool_calls": []},
    )
    assert "Here." in explore()[0] and connection == []
    model_router.set_roles({"researcher": "connection:far/org/model-x"})
    reply, record = explore()
    assert "Far away." in reply and record.model == "My other computer · org/model-x"
    path, headers, body = connection[0]
    assert path == "/v1/chat/completions" and body["model"] == "org/model-x"
    assert headers["Authorization"] == "Bearer sk-very-secret"
    assert not set(model_router._LOCAL_ONLY) & set(body) and body["tools"]
    # The others stay here, and a connection that is gone is not replaced by another one.
    assert model_router.choose("coder").remote is None
    providers_db.update_provider("far", is_enabled = False)
    choice = model_router.choose("researcher")
    assert choice.problem == "no_connection" and choice.model == "big:Q4_K_M"
    assert "Here." in explore()[0] and len(connection) == 1


def test_the_key_of_a_connection_is_not_in_the_answer_about_roles(connection, monkeypatch):
    monkeypatch.setattr(routes, "_llama_cpp_backend", llama("big"))
    app = FastAPI()
    app.include_router(agent_work.router, prefix = "/api/agent-work")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    client = TestClient(app)
    answer = client.put(
        "/api/agent-work/model-roles", json = {"researcher": "connection:far/org/model-x"}
    )
    assert answer.json()["now"]["researcher"]["model"] == "My other computer · org/model-x"
    assert answer.json()["connections"][0]["models"] == ["org/model-x"]
    assert "sk-very-secret" not in answer.text


def test_without_a_local_model_agents_work_only_if_every_role_has_a_connection(connection):
    assert not model_router.ready_without_local()
    model_router.set_roles({"researcher": "connection:far/org/model-x"})
    assert not model_router.ready_without_local()
    model_router.set_roles(dict.fromkeys(model_router.ROLES, "connection:far/org/model-x"))
    assert model_router.ready_without_local()


def test_the_planner_hears_what_the_machine_can_do(monkeypatch):
    machine(monkeypatch, lambda: 12.0)
    asked = answers(monkeypatch, {"tasks": [task("a")]})
    supervisor.make_plan("g", [dict(a) for a in agents.BUILT_IN_AGENTS], SERVER)
    assert "at most 1 agent at once and has 12 GB of memory free" in asked[0]


def test_agents_on_a_model_count_as_busy_slots():
    # Ganjalf QA WF-02-1: two agents worked on two slots and the page said "1 of 2 at work".
    on = resources.AtWork("general-purpose", "u", model = "unsloth/Qwen4-35B-A3B-GGUF")
    other = resources.AtWork("general-purpose", "u", model = "other/model")
    with resources.present(on), resources.present(other):
        assert resources._agents_on("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL") == 1
        assert resources._agents_on("unsloth/Qwen4-35B-A3B-GGUF") == 1
    assert resources._agents_on("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL") == 0
