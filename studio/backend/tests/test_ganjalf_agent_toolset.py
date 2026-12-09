"""Ganjalf: the tools a sub-agent gets for its task, a real MCP server and a real browser among them
(core/plugins/agent_toolset.py, project_outline.py, core/inference/page_check.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from core.inference import page_check, tools
from core.plugins import agent_toolset, agents, project_outline, reviewer, supervisor
from models.mcp_servers import McpStdioCommand
from routes import mcp_servers as routes_mcp
from storage import agent_work_db as db, mcp_servers_db

SERVER = ("http://model", None)
FIXTURE = Path(__file__).parent / "fixtures" / "mcp_shelf_server.py"


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(root))
    db.forget_server_for_tests()
    return root


@pytest.fixture
def shelf(tmp_path, monkeypatch):
    """A connected MCP server, a process of its own, with a book to list and to delete."""
    books = tmp_path / "shelf"
    books.mkdir()
    (books / "dune").write_text("sand")
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    url = routes_mcp.encode_stdio_command(
        McpStdioCommand(command = sys.executable, arguments = [str(FIXTURE)]), current_subject = "u"
    ).url
    mcp_servers_db.create_server(
        id = "shelf",
        display_name = "shelf",
        url = url,
        headers_json = json.dumps({"GANJALF_TEST_SHELF": str(books)}),
        is_enabled = True,
    )
    return books


def script(monkeypatch, *replies):
    """A model that makes these calls in turn, then reports."""
    asked = []

    def post(
        base_url,
        headers,
        payload,
        timeout,
        cancel_event = None,
    ):
        asked.append(payload)
        if len(asked) > len(replies):
            return {"content": "ok\nRESULT: done", "tool_calls": []}
        name, arguments = replies[len(asked) - 1]
        call = {
            "id": f"c{len(asked)}",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }
        return {"content": "", "tool_calls": [call]}

    monkeypatch.setattr(agents, "_post", post)
    return asked


def names(payload):
    return {tool["function"]["name"] for tool in payload.get("tools") or []}


def run_agent(
    agent = "explore",
    task = "Look",
    **arguments,
):
    record = agents.AgentRecord()
    reply = agents.run_agent(
        {"agent": agent, "task": task, **arguments}, session_id = "s", server = SERVER, record = record
    )
    return reply, record


# --- tools of connected servers ---------------------------------------------------------------------------


@pytest.mark.timeout(120)
def test_an_agent_reads_with_a_lent_tool_and_cannot_change_anything(workdir, shelf, monkeypatch):
    offered = agent_toolset.available("s")
    (listing,) = [name for name in offered if name.endswith("list_books")]
    (deletion,) = [name for name in offered if name.endswith("delete_book")]
    asked = script(monkeypatch, (listing, {}), (deletion, {"name": "dune"}))
    _reply, record = run_agent(tools = [listing, deletion])
    assert {listing, deletion} < names(asked[0])
    assert "dune" in record.calls[0]["result"]
    assert "needs the user's approval" in record.calls[1]["result"] and (shelf / "dune").exists()
    # Without being lent it has none of them, whatever the model calls.
    asked = script(monkeypatch, (listing, {}))
    _reply, record = run_agent()
    assert (
        listing not in names(asked[0]) and "is not one of your tools" in record.calls[0]["result"]
    )


@pytest.mark.timeout(120)
def test_a_missing_tool_is_said_before_a_plan_starts(workdir, shelf, monkeypatch):
    ran = []
    monkeypatch.setattr(agents, "run_agent", lambda *a, **k: ran.append(a))
    task = {
        "id": "a",
        "agent": "explore",
        "task": "x",
        "depends_on": [],
        "tools": ["mcp__gone__read"],
    }
    said = supervisor.run_plan({"goal": "g", "tasks": [task]}, session_id = "s", server = SERVER)
    assert "'mcp__gone__read' is not available" in said and "list_books" in said
    assert ran == [] and db.list_runs() == []


@pytest.mark.timeout(120)
def test_the_planner_can_give_a_tool_to_a_task(workdir, shelf, monkeypatch):
    (listing,) = [name for name in agent_toolset.available("s") if name.endswith("list_books")]
    seen = {}

    def ask(prompt, schema, **_kwargs):
        seen.update(prompt = prompt, schema = schema)
        return {
            "tasks": [
                {"id": "a", "agent": "explore", "task": "x", "depends_on": [], "tools": [listing]}
            ]
        }

    monkeypatch.setattr(supervisor, "ask_json", ask)
    asked = script(monkeypatch, (listing, {}))
    said = supervisor.run_plan({"goal": "Which books?"}, session_id = "s", server = SERVER)
    assert listing in seen["prompt"] and "The books on the shelf" in seen["prompt"]
    assert "1/1 tasks completed" in said and listing in names(asked[0])
    run = db.get_run(db.list_runs()[0]["id"])
    assert run["config"]["tools"] == {"a": [listing]}, "a resume lends it again"


# --- the project in a few lines ---------------------------------------------------------------------------


def test_a_large_project_fits_in_the_same_few_lines(tmp_path):
    for folder in range(60):
        base = tmp_path / ("src" if folder < 50 else "docs") / f"part{folder}"
        base.mkdir(parents = True)
        for number in range(40):
            (base / f"m{number}.py").write_text("")
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "node_modules" / "x").mkdir(parents = True)
    (tmp_path / "node_modules" / "x" / "index.js").write_text("")
    text = project_outline.outline(str(tmp_path))
    assert len(text) <= project_outline.MAX_CHARS + 10
    assert "2401 files" in text and "src/ 2000 files" in text and "docs/ 400 files" in text
    assert "Start with: pyproject.toml" in text and "node_modules" not in text


def test_a_small_project_is_listed_and_an_empty_one_is_not(tmp_path):
    assert project_outline.outline(str(tmp_path / "none")) == ""
    (tmp_path / "test_a.py").write_text("def test_a(): pass\n")
    text = project_outline.outline(str(tmp_path))
    assert "Files: test_a.py" in text and "Its tests: " in text


# --- using a page -----------------------------------------------------------------------------------------


def test_only_who_builds_or_judges_a_page_can_open_one(workdir, monkeypatch):
    monkeypatch.setattr(page_check, "check_page_available", lambda refresh = False: True)
    for agent, has in (("explore", False), ("general-purpose", False), ("reviewer", False)):
        asked = script(monkeypatch)
        run_agent(agent)
        assert ("check_page" in names(asked[0])) is has, agent
    (workdir / "index.html").write_text("<p>hi")
    for agent, has in (("explore", False), ("general-purpose", True), ("reviewer", True)):
        asked = script(monkeypatch)
        run_agent(agent)
        assert ("check_page" in names(asked[0])) is has, agent
    assert "Opening one proves nothing" in asked[0]["messages"][1]["content"]


@pytest.mark.parametrize(
    "steps,problem",
    [
        ([{"action": "jump", "target": "a"}], "no known action"),
        ([{"action": "click"}], "no 'target'"),
        ([{"action": "fill", "target": "#a"}], "no 'value'"),
        ("click", "must be a list"),
        ([{"action": "click", "target": "a"}] * 26, "at most 25"),
    ],
)
def test_steps_that_make_no_sense_are_refused(tmp_path, steps, problem):
    assert problem in page_check.check_page({"path": "index.html", "steps": steps}, str(tmp_path))


SHOPPING = """<!doctype html><title>List</title>
<input id=what><button id=add onclick="{handler}">Add</button>
<button id=hidden style="display:none">Secret</button><ul id=list></ul>"""
WORKS = "setTimeout(() => { const li = document.createElement('li'); li.textContent = what.value; list.append(li); }, 200)"


@pytest.mark.skipif(
    not page_check.check_page_available(refresh = True), reason = "needs Playwright and Chromium"
)
def test_a_page_that_opens_is_not_a_page_that_works(tmp_path):
    """A real browser. Both pages open without an error; only one does what it is for."""
    (tmp_path / "good.html").write_text(SHOPPING.format(handler = WORKS))
    (tmp_path / "bad.html").write_text(SHOPPING.format(handler = "void 0"))
    steps = [
        {"action": "fill", "target": "#what", "value": "Bread"},
        {"action": "click", "target": "text=Add"},
        {"action": "expect", "target": "#list", "value": "Bread"},
    ]

    def judged(page, **arguments):
        arguments = {"path": page, "wait_seconds": 0, **arguments}
        result = page_check.check_page(arguments, str(tmp_path))
        record = agents.AgentRecord()
        agents._record_call(record, "check_page", json.dumps(arguments), result, 1.0)
        (found,) = reviewer.verifications(record, [], None)
        return found["kind"], found["passed"], result

    kind, passed, result = judged("good.html", steps = steps)
    assert (kind, passed) == ("browser", True) and "Steps: all 3 worked." in result
    kind, passed, result = judged("bad.html", steps = steps)
    assert (kind, passed) == ("browser", False) and "Steps: FAILED at 3. expect #list" in result
    assert judged("good.html")[:2] == ("browser_opened", None)
    assert judged("good.html", steps = steps[:2])[:2] == ("browser", None), "nothing was expected"
    _, passed, result = judged("good.html", steps = [{"action": "click", "target": "#hidden"}])
    assert passed is False and "FAILED at 1. click #hidden" in result
