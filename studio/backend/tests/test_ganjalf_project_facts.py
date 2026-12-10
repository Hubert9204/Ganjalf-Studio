"""Ganjalf: what a project remembers, the report of a plan and its files over HTTP
(storage/project_facts_db.py, core/plugins/project_facts.py, plan_report.py, routes/agent_work.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference import project_memory, tools
from core.plugins import agents, project_facts, resources, supervisor
from routes import agent_work
from storage import agent_work_db as db, project_facts_db as facts, studio_db

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_ganjalf_plan_evidence import SERVER, SHOP, Team, edit, start, write  # noqa: E402

SESSION = tools.project_session_id("p1")


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(root))
    monkeypatch.setattr(resources, "_latest", (0.0, None))
    monkeypatch.setattr(resources, "_memory", lambda: {"totalGb": 64.0, "freeGb": 48.0})
    monkeypatch.setattr(supervisor, "RETRY_WAIT_S", 0.0)
    with studio_db.get_connection() as conn:
        for name in ("p1", "p2"):
            conn.execute(
                "INSERT INTO chat_projects (id, name, created_at, updated_at) VALUES (?, ?, 1, 1)",
                (name, name),
            )
        conn.commit()
    db.forget_server_for_tests()
    return root


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(agent_work.router, prefix = "/api/agent-work")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    return TestClient(app)


# --- entries ----------------------------------------------------------------------------------------


def test_a_claim_grows_only_by_being_found_again_or_confirmed(project):
    one = facts.add_fact("p1", "project", "The API server listens on port 8000", run_id = "r1")
    assert one["state"] == "unverified"
    again = facts.add_fact("p1", "project", "the API server listens on port 8000.", run_id = "r1")
    assert (
        again["id"] == one["id"] and again["state"] == "unverified"
    ), "the same plan twice is once"
    other = facts.add_fact("p1", "project", "The API server listens on port 8000", run_id = "r2")
    assert other["id"] == one["id"] and other["state"] == "deduced"
    different = facts.add_fact("p1", "project", "The API server listens on port 9000", run_id = "r3")
    assert different["id"] != one["id"], "another number is another claim"
    assert facts.change_fact(one["id"], state = "confirmed")["state"] == "confirmed"
    assert len(facts.list_facts("p1")) == 2 and facts.list_facts("p2") == []


def test_secrets_stay_out(project):
    kept = facts.add_fact(
        "p1", "project", "Log in with api_key=sk-abcdefghijklmnopqrstuvwxyz123456"
    )
    assert "abcdefghijklmnop" not in json.dumps(kept)


def test_the_user_s_entries_are_never_pushed_out(project, monkeypatch):
    monkeypatch.setattr(facts, "MAX_PER_PROJECT", 5)
    facts.add_fact("p1", "decision", "We keep SQLite", state = "confirmed", source = "user")
    for word in "alpha beta gamma delta epsilon zeta eta theta".split():
        facts.add_fact("p1", "pitfall", f"{word} {word}x {word}y breaks")
    left = [fact["text"] for fact in facts.list_facts("p1")]
    assert len(left) == 5 and "We keep SQLite" in left and not any("alpha" in text for text in left)


def test_an_agent_is_told_what_its_task_is_about(project):
    facts.add_fact(
        "p1", "pitfall", "The invoice export breaks on names with a comma", files = ["export.py"]
    )
    facts.add_fact("p1", "convention", "Database migrations are numbered by hand")
    facts.add_fact(
        "p1", "preference", "Comments are written in Italian", state = "confirmed", source = "user"
    )
    old = facts.add_fact("p1", "project", "Invoices are rendered with wkhtmltopdf")
    facts.change_fact(old["id"], state = "superseded")
    told = project_facts.note(SESSION, "Repair the export of an invoice", "coder")
    assert "names with a comma" in told and "an agent's claim, not checked" in told
    assert "Italian" in told, "the user's preference is for every task"
    assert "migrations" not in told and "wkhtmltopdf" not in told
    assert "migrations" in project_facts.note(SESSION, "Add a database migration", "coder")
    assert project_facts.note(tools.project_session_id("p2"), "Repair the export", "coder") == ""


def test_the_chat_hears_only_what_the_user_confirmed(project, monkeypatch):
    monkeypatch.setattr(project_memory, "_project_folder", lambda _s: str(project))
    facts.add_fact("p1", "project", "An agent thinks the port is 8000")
    facts.add_fact("p1", "decision", "The port is 9000", state = "confirmed", source = "user")
    said = project_memory.memory_note(SESSION)
    assert "The port is 9000" in said and "8000" not in said


# --- what plans leave behind ----------------------------------------------------------------------------


def test_agents_hear_and_add(project, monkeypatch):
    facts.add_fact("p1", "pitfall", "The shop tax uses floats")
    asked = []

    def post(
        base_url,
        headers,
        payload,
        timeout,
        cancel_event = None,
    ):
        asked.append(payload["messages"][1]["content"])
        return {
            "content": "Done.\nLEARNED project: The tax rates come from rates.json\nRESULT: done",
            "tool_calls": [],
        }

    monkeypatch.setattr(agents, "_post", post)
    agents.run_agent(
        {"agent": "explore", "task": "How is the shop tax computed?"},
        session_id = SESSION,
        server = SERVER,
    )
    assert "The shop tax uses floats" in asked[0] and "LEARNED" in asked[0]
    texts = {fact["text"]: fact["state"] for fact in facts.list_facts("p1")}
    assert texts["The tax rates come from rates.json"] == "unverified"
    agents.run_agent({"agent": "explore", "task": "x"}, session_id = "no-project", server = SERVER)
    assert "LEARNED" not in asked[1]


def plan(monkeypatch, team, tasks, **arguments):
    real = supervisor.run_plan
    monkeypatch.setattr(
        supervisor,
        "run_plan",
        lambda a, *, session_id, server: real(a, session_id = SESSION, server = server),
    )
    try:
        return start(monkeypatch, team, tasks, **arguments)
    finally:
        monkeypatch.setattr(supervisor, "run_plan", real)


def test_a_repaired_test_becomes_a_solution_that_the_tests_confirm(project, monkeypatch):
    write(project, **SHOP)
    team = Team(project, {"dev": lambda: edit("shop.py", "x * 2", "x * 122 / 100")})
    _report, run = plan(monkeypatch, team, [{"id": "dev"}])
    assert run["checks"]["comparison"]["fixed"] == ["test_tax (test_shop.Shop.test_tax)"]
    (known,) = [fact for fact in facts.list_facts("p1") if fact["kind"] == "solution"]
    assert known["state"] == "confirmed" and known["source"] == "tests"
    assert "test_tax" in known["text"] and known["files"] == ["shop.py"]
    assert (
        known["details"]["problem"] == "the shop" and "unittest" in known["details"]["verification"]
    )
    assert "cause" not in known["details"], "nobody said it, so it is not there"
    # The next one for the same test takes its place; the old one is not told any more.
    (project / "shop.py").write_text(SHOP["shop_py"])
    plan(monkeypatch, team, [{"id": "dev"}])
    states = [fact["state"] for fact in facts.list_facts("p1") if fact["kind"] == "solution"]
    assert sorted(states) == ["confirmed", "superseded"]


def test_work_that_proved_nothing_leaves_no_solution(project, monkeypatch):
    plan(
        monkeypatch,
        Team(project, {"dev": lambda: (project / "a.py").write_text("x = 1\n")}),
        [{"id": "dev"}],
    )
    assert facts.list_facts("p1") == []


# --- over HTTP ------------------------------------------------------------------------------------------


def test_the_user_writes_confirms_corrects_and_deletes(project, client):
    url = "/api/agent-work/memory"
    made = client.post(url, json = {"projectId": "p1", "kind": "decision", "text": "We keep SQLite"})
    assert made.status_code == 201 and made.json()["state"] == "confirmed"
    claim = facts.add_fact("p1", "project", "Port 8000")
    changed = client.patch(f"{url}/{claim['id']}", json = {"text": "Port 8001"}).json()
    assert (changed["text"], changed["state"], changed["source"]) == (
        "Port 8001",
        "confirmed",
        "user",
    )
    assert client.patch(f"{url}/{claim['id']}", json = {"state": "sure"}).status_code == 422
    assert (
        client.post(url, json = {"projectId": "no", "kind": "decision", "text": "x"}).status_code
        == 404
    )
    assert client.delete(f"{url}/{claim['id']}").status_code == 200
    assert client.delete(f"{url}/{claim['id']}").status_code == 404
    listed = client.get(url, params = {"project_id": "p1"}).json()["facts"]
    assert [fact["text"] for fact in listed] == ["We keep SQLite"]


def test_the_entries_go_with_their_project(project):
    facts.add_fact("p1", "decision", "We keep SQLite")
    with studio_db.get_connection() as conn:
        conn.execute("DELETE FROM chat_projects WHERE id = 'p1'")
        conn.commit()
    assert facts.list_facts("p1") == [] and facts.add_fact("p1", "decision", "x y z") is None


def test_a_plan_s_files_can_be_seen_and_put_back_over_http(project, client, monkeypatch):
    write(project, a_py = "a = 1\n", b_py = "b = 1\n")
    team = Team(
        project,
        {
            "one": lambda: edit("a.py", "a = 1", "a = 2"),
            "two": lambda: edit("b.py", "b = 1", "b = 2"),
        },
    )
    _report, run = plan(
        monkeypatch, team, [{"id": "one"}, {"id": "two", "depends_on": ["one"], "files": ["c.py"]}]
    )
    url = f"/api/agent-work/runs/{run['id']}"
    shown = client.get(f"{url}/files").json()
    assert [(f["path"], f["change"], f["tasks"]) for f in shown["files"]] == [
        ("a.py", "modified", ["one"]),
        ("b.py", "modified", ["two"]),
    ]
    assert shown["outsideScope"] == [{"path": "b.py", "task": "two", "owner": None}]
    diff = client.get(f"{url}/diff", params = {"path": "a.py"}).json()["diff"]
    assert "-a = 1" in diff and "+a = 2" in diff
    assert client.get(f"{url}/diff", params = {"path": "../../etc/passwd"}).status_code == 404
    assert client.post(f"{url}/restore", json = {"dry_run": True}).json()["restored"] == [
        "a.py",
        "b.py",
    ]
    done = client.post(f"{url}/restore", json = {"tasks": ["one"]}).json()
    assert done["restored"] == ["a.py"] and (project / "a.py").read_text() == "a = 1\n"
    assert (project / "b.py").read_text() == "b = 2\n"
    back = client.post(f"{url}/restore", json = {"undo": done["undo_turn_id"]})
    assert back.status_code == 200 and (project / "a.py").read_text() == "a = 2\n"
    (project / "a.py").write_text("a = 'mine'\n")
    left = client.post(f"{url}/restore", json = {}).json()
    assert left["conflicts"] == ["a.py"] and (project / "a.py").read_text() == "a = 'mine'\n"
    with db.connect() as conn:
        conn.execute("UPDATE agent_runs SET status = 'running'")
    assert client.post(f"{url}/restore", json = {}).status_code == 409


def test_the_report_has_the_whole_plan_and_no_secret(project, client, monkeypatch):
    write(project, **SHOP)
    secret = "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789"

    def work():
        edit("shop.py", "x * 2", "x * 122 / 100")
        tools.execute_tool(
            "terminal", {"command": f"echo OPENAI_API_KEY={secret}"}, session_id = SESSION
        )

    _report, run = plan(monkeypatch, Team(project, {"dev": work}), [{"id": "dev"}], review = True)
    url = f"/api/agent-work/runs/{run['id']}/report"
    text = client.get(url)
    assert "attachment" in text.headers["content-disposition"]
    for part in (
        "# Plan", "Verification: verified", "| dev: dev |", "shop.py | modified | dev",
        "Repaired by the work: test_tax", "## Review 1: APPROVED", "tool terminal",
    ):  # fmt: skip
        assert part in text.text, part
    data = client.get(url, params = {"format": "json"})
    assert data.json()["traces"][0]["events"] and data.json()["files"][0]["path"] == "shop.py"
    assert secret not in text.text and secret not in data.text


def test_the_users_answer_to_a_plan_is_a_confirmed_decision(project):
    # Ganjalf QA WF-03-1: the answer lived only in four unverified notes of the agents.
    kept = project_facts.keep_answer(
        SESSION, "In quale formato va stampata la data?", "gg/mm/aaaa, es. 15/01/2027", "r1"
    )
    assert kept["state"] == "confirmed" and kept["source"] == "user" and kept["kind"] == "decision"
    assert "→ gg/mm/aaaa" in kept["text"]
    assert "gg/mm/aaaa" in project_facts.note(SESSION, "esporta la data", "coder")
    assert project_facts.keep_answer("no-project", "q", "a", "r1") is None
