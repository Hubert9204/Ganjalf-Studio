# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: what a plan is held to: the project's tests before and after, and its files. The tests,
the files, the terminal and the database are real; only what the agents decide is written here."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from core.inference import file_history, tools
from core.plugins import (
    agents,
    hollow_files,
    plan_files,
    project_checks as checks,
    resources,
    reviewer,
    supervisor,
)
from storage import agent_work_db as db

SERVER = ("http://model", None)


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(root))
    # The plans here are about order and files; how little memory this machine has is another test's.
    monkeypatch.setattr(resources, "_latest", (0.0, None))
    monkeypatch.setattr(resources, "_memory", lambda: {"totalGb": 64.0, "freeGb": 48.0})
    monkeypatch.setattr(supervisor, "RETRY_WAIT_S", 0.0)
    db.forget_server_for_tests()
    return root


def write(root: Path, **files: str) -> None:
    for name, text in files.items():
        path = root / name.replace("__", "/").replace("_py", ".py")
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(textwrap.dedent(text).lstrip())


def run_tool(name, arguments, **options):
    return tools.execute_tool(name, arguments, session_id = "s", **options)


SHOP = {
    "shop_py": "def total(x):\n    return sum(x)\n\n\ndef tax(x):\n    return x * 2\n",
    "test_shop_py": """
        import unittest
        import shop

        class Shop(unittest.TestCase):
            def test_total(self):
                self.assertEqual(shop.total([1, 2]), 3)

            def test_tax(self):
                self.assertEqual(shop.tax(100), 122)
    """,
}


# --- the project's tests ---------------------------------------------------------------------------


def test_the_tests_of_a_project_are_found_where_it_has_them(tmp_path):
    def found(**files):
        root = tmp_path / str(len(list(tmp_path.iterdir())))
        root.mkdir()
        for name, text in files.items():
            path = root / {
                "pkg": "package.json",
                "checks": ".ganjalf/checks.txt",
                "mk": "Makefile",
            }.get(name, name.replace("__", "/").replace("_py", ".py"))
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_text(text)
        return checks.detect(str(root))

    assert found(a_py = "x = 1\n") == []
    assert found(tests__test_a_py = "def test_a(): pass\n") == [checks.PYTEST]
    assert found(test_a_py = "import unittest\n") == ["python3 -m unittest discover -v"]
    assert found(tests__test_a_py = "import unittest\n") == [
        "python3 -m unittest discover -v -s tests -t ."
    ]
    assert found(pkg = '{"scripts": {"test": "node --test"}}') == ["npm test --silent"]
    assert found(pkg = '{"scripts": {"test": "echo \\"Error: no test specified\\" && exit 1"}}') == []
    assert found(mk = "test:\n\ttrue\n") == ["make test"]
    assert found(checks = "# ours\nmake lint\n\npytest -x\n", mk = "test:\n") == [
        "make lint",
        "pytest -x",
    ]


@pytest.mark.parametrize(
    "output,names,total",
    [
        (
            "FAILED tests/t.py::test_a[x-1] - assert 1 == 2\nERROR tests/u.py\n1 failed, 4 passed, 1 error in 0.1s",
            ["tests/t.py::test_a[x-1]", "tests/u.py"],
            6,
        ),
        (
            "FAIL: test_tax (test_shop.Shop.test_tax)\n----\nRan 2 tests in 0.01s\n\nFAILED (failures=1)",
            ["test_tax (test_shop.Shop.test_tax)"],
            2,
        ),
        ("ok 1 - adds\nnot ok 2 - subtracts\n  ---\n# tests 2\n# fail 1", ["subtracts"], 2),
        ("--- FAIL: TestSum (0.00s)\nFAIL\texample.com/x", ["TestSum"], None),
        ("test tests::adds ... FAILED\ntest tests::subs ... ok", ["tests::adds"], None),
        (
            "  ● cart › adds an item\n\nTests:       1 failed, 3 passed, 4 total",
            ["cart › adds an item"],
            4,
        ),
    ],
)
def test_failing_tests_are_named_whatever_ran_them(output, names, total):
    assert checks.failures_in(output) == names and checks.total_in(output) == total


def result(
    command = "t",
    passed = False,
    failures = (),
    total = None,
    why = None,
):
    return {
        "command": command,
        "passed": passed,
        "failures": list(failures),
        "total": total,
        "why": why,
        "exitCode": None if passed is None else int(not passed),
        "seconds": 1,
        "output": "",
    }


@pytest.mark.parametrize(
    "before,after,regressions,preexisting,fixed,unclear",
    [
        ([result(failures = "a")], [result(failures = "a")], [], ["a"], [], []),
        ([result(failures = "a")], [result(failures = "ab")], ["b"], ["a"], [], []),
        ([result(failures = "ab")], [result(failures = "b")], [], ["b"], ["a"], []),
        ([result(passed = True)], [result(failures = "a")], ["a"], [], [], []),
        ([], [result(failures = "a")], ["a"], [], [], []),
        ([result(failures = "a")], [result(passed = True)], [], [], ["a"], []),
        ([result()], [result()], [], [], [], ["t"]),
        ([result(passed = True)], [result()], ["t (exit code 1)"], [], [], []),
        (
            [result(passed = True)],
            [result(passed = None, why = "gone")],
            ["t: gone, and it ran before"],
            [],
            [],
            [],
        ),
        ([result(passed = None, why = "no")], [result(passed = None, why = "no")], [], [], [], []),
    ],
)
def test_only_what_the_work_broke_is_a_regression(
    before, after, regressions, preexisting, fixed, unclear
):
    found = checks.compare(before, after)
    assert [found[k] for k in ("regressions", "preexisting", "fixed", "unclear")] == [
        regressions,
        preexisting,
        fixed,
        unclear,
    ]


def test_tests_that_disappeared_are_mentioned():
    found = checks.compare([result(passed = True, total = 9)], [result(passed = True, total = 4)])
    assert found["notes"] == ["t: 4 tests ran, 9 before the work."]


def test_a_real_suite_runs_before_and_after(project):
    write(project, **SHOP)
    before = checks.run_all(str(project), run_tool)
    assert [(r["passed"], r["total"], r["failures"]) for r in before] == [
        (False, 2, ["test_tax (test_shop.Shop.test_tax)"])
    ]
    (project / "shop.py").write_text(
        "def total(x):\n    return 0\n\n\ndef tax(x):\n    return x * 1.22\n"
    )
    after, comparison = checks.run_after(str(project), run_tool, before)
    assert comparison["fixed"] == ["test_tax (test_shop.Shop.test_tax)"]
    assert comparison["regressions"] == ["test_total (test_shop.Shop.test_total)"]


def test_a_test_that_fails_only_sometimes_does_not_condemn_the_work(project):
    write(
        project,
        test_luck_py = """
            import os, unittest

            class Luck(unittest.TestCase):
                def test_luck(self):
                    first = not os.path.exists("tried")
                    open("tried", "w").close()
                    self.assertFalse(first)
        """,
    )
    _after, comparison = checks.run_after(str(project), run_tool, [])
    assert (
        comparison["regressions"] == [] and "passed when they ran again" in comparison["notes"][0]
    )


@pytest.mark.skipif(not shutil.which("node"), reason = "no node")
def test_node_tests_too(project):
    (project / "package.json").write_text('{"scripts": {"test": "node --test"}}')
    (project / "a.test.js").write_text(
        "const t = require('node:test'); const a = require('node:assert');\n"
        "t('adds', () => a.equal(1 + 1, 2));\nt('is wrong', () => a.equal(1, 2));\n"
    )
    (found,) = checks.run_all(str(project), run_tool)
    if found["passed"] is None:
        pytest.skip(str(found["why"]))
    assert found["passed"] is False and "is wrong" in found["failures"]


# --- a plan and its tests --------------------------------------------------------------------------


class Team:
    """``steps`` are what the developers do, by task; the reviewer answers with ``review``."""

    def __init__(
        self,
        project,
        steps,
        review = None,
    ):
        self.project, self.steps, self.review = project, steps, review or {}
        self.prompts: list[tuple[str, str]] = []

    def __call__(
        self,
        arguments,
        *,
        session_id,
        cancel_event = None,
        record = None,
        **_kwargs,
    ):
        self.prompts.append((arguments["agent"], arguments["task"]))
        record.status, record.rounds = "completed", 2
        if arguments["agent"] == "reviewer":
            record.report = "my review"
            return record.report
        work = file_history.current_work()
        step = self.steps.get(work.task if work else "")
        if step:
            step()
        agents._record_call(record, "terminal", '{"command": "true"}', "(no output)", 0.1)
        record.report = "RESULT: done"
        return record.report

    def to_json(self, _prompt, _schema, **_kwargs):
        return {
            "verdict": "APPROVED",
            "summary": "",
            "findings": [],
            "missing_tests": [],
            "unmet_requirements": [],
            **self.review,
        }


def edit(path, old, new):
    """Through the real tool, as an agent does it."""
    said = tools.execute_tool(
        "edit_file",
        {"path": path, "edits": [{"old_string": old, "new_string": new}]},
        session_id = "s",
    )
    assert not said.startswith("Error"), said


def start(monkeypatch, team, tasks, **arguments):
    monkeypatch.setattr(agents, "run_agent", team)
    monkeypatch.setattr(supervisor, "ask_json", team.to_json)
    tasks = [{"agent": "general-purpose", "depends_on": [], "task": t["id"], **t} for t in tasks]
    report = supervisor.run_plan(
        {"goal": "the shop", "tasks": tasks, **arguments}, session_id = "s", server = SERVER
    )
    return report, db.get_run(db.list_runs()[0]["id"])


def test_a_test_that_failed_before_does_not_refuse_the_work(project, monkeypatch):
    write(project, **SHOP)
    team = Team(
        project, {"dev": lambda: edit("shop.py", "sum(x)", "sum(x) + 0")}, {"verdict": "REJECTED"}
    )
    report, run = start(monkeypatch, team, [{"id": "dev"}], review = True)
    assert (
        run["status"] == "completed" and run["review"]["verdict"] == "APPROVED_WITH_WARNINGS"
    ), report
    assert "already failed before the work" in report
    assert run["checks"]["comparison"]["preexisting"] == ["test_tax (test_shop.Shop.test_tax)"]
    assert run["checks"]["verification"]["state"] == "verified"
    asked = team.prompts[1][1]
    assert "Tests before the work" in asked and "test_tax" in asked


def test_a_test_the_work_broke_is_never_approved(project, monkeypatch):
    write(project, **SHOP)
    monkeypatch.setenv("GANJALF_REVIEW_CYCLES", "0")
    team = Team(project, {"dev": lambda: edit("shop.py", "sum(x)", "0")})
    report, run = start(monkeypatch, team, [{"id": "dev"}], review = True)
    assert run["review"]["claimedVerdict"] == "APPROVED"
    assert run["review"]["verdict"] == "CHANGES_REQUESTED" and run["status"] == "failed"
    assert run["review"]["regressions"] == ["test_total (test_shop.Shop.test_total)"]
    assert run["checks"]["verification"]["state"] == "failed"


def test_without_a_review_broken_tests_are_mended_once(project, monkeypatch):
    write(project, **SHOP)
    team = Team(
        project,
        {
            "dev": lambda: edit("shop.py", "sum(x)", "0"),
            "fix-tests": lambda: edit("shop.py", "return 0", "return sum(x)"),
        },
    )
    report, run = start(monkeypatch, team, [{"id": "dev"}])
    assert [t["key"] for t in run["tasks"]] == ["dev", "fix-tests"] and run["status"] == "completed"
    assert "test_total" in team.prompts[1][1] and "## Verified" in report
    team = Team(project, {"dev": lambda: edit("shop.py", "sum(x)", "0")})
    report, run = start(monkeypatch, team, [{"id": "dev"}])
    assert run["status"] == "failed" and "## NOT finished" in report
    assert run["error"].startswith("fails because of the work")


def test_finished_is_not_the_same_as_verified(project, monkeypatch):
    team = Team(project, {"dev": lambda: (project / "a.py").write_text("x = 1\n")})
    report, run = start(monkeypatch, team, [{"id": "dev"}])
    assert run["status"] == "completed" and run["checks"]["verification"]["state"] == "unverified"
    assert "## NOT verified" in report and "no tests" in report


def test_tests_that_cannot_run_make_the_work_unverifiable(project, monkeypatch):
    (project / ".ganjalf").mkdir()
    (project / ".ganjalf" / "checks.txt").write_text("no-such-program test\n")
    team = Team(project, {"dev": lambda: (project / "a.py").write_text("x = 1\n")})
    report, run = start(monkeypatch, team, [{"id": "dev"}], review = True)
    assert run["review"]["verdict"] == "UNVERIFIABLE", report
    assert run["checks"]["verification"]["state"] == "unverified"


# --- what "done" rests on ----------------------------------------------------------------------------


def record(*calls, rounds = 3):
    made = agents.AgentRecord(status = "completed", report = "RESULT: done", rounds = rounds)
    for name, arguments, said in calls:
        agents._record_call(made, name, json.dumps(arguments), said, 0.1)
    return made


def test_the_word_of_an_agent_is_not_enough():
    node = supervisor.Node("a", "general-purpose", "t", files = ["app.py"], attempts = 1)
    looked = record(("read_file", {"path": "app.py"}, "text"))
    assert "used no tool" in supervisor.unfounded(node, record(), [])
    assert "changed no file" in supervisor.unfounded(node, looked, [])
    assert supervisor.unfounded(node, looked, ["app.py"]) == ""
    assert supervisor.unfounded(node, looked, None) == "", "not known is not the same as nothing"
    node.interrupted = True
    assert supervisor.unfounded(node, record(), []) == "", "it may have been done before the stop"
    passed = record(("terminal", {"command": "pytest -q"}, "3 passed"))
    assert supervisor.evidence(passed, ["a"])["state"] == "checked"
    assert supervisor.evidence(looked, [])["state"] == "done"
    assert supervisor.evidence(record(), [])["state"] == "claimed"


def test_a_review_task_is_not_retried_for_changing_no_file():
    # Ganjalf QA WF-01-1: the planner's review task "changed no file", then went to general-purpose.
    node = supervisor.Node("check", "reviewer", "review it", files = ["app.py"], attempts = 1)
    looked = record(("read_file", {"path": "app.py"}, "text"))
    assert supervisor.unfounded(node, looked, []) == ""
    assert "used no tool" in supervisor.unfounded(node, record(), [])


def test_a_built_in_agent_keeps_its_attempts():
    plan = supervisor.Supervisor.__new__(supervisor.Supervisor)
    plan.stop, plan.attempts, plan.session_id = threading.Event(), 2, "s"
    node = supervisor.Node("check", "reviewer", "review it", attempts = 1)
    node.history = [{"status": "incomplete"}]
    assert plan._next_agent(node, "reviewer", "it says it is done", []) == "reviewer"
    plugin = supervisor.Node("x", "my-plugin-agent", "do it", attempts = 1)
    plugin.history = [{"status": "incomplete"}]
    assert plan._next_agent(plugin, "my-plugin-agent", "no", []) == "general-purpose"


def test_the_planner_is_not_offered_the_reviewer():
    offered = [{"id": "general-purpose"}, {"id": "explore"}, {"id": "reviewer"}]
    assert [a["id"] for a in supervisor._planned_agents(offered)] == ["general-purpose", "explore"]
    assert "No task only reviews" in supervisor._PLAN_PROMPT


# --- files: who changed what ---------------------------------------------------------------------------


def test_every_change_has_its_author(project, monkeypatch):
    write(project, a_py = "a = 1\n", b_py = "b = 1\n", keep_py = "k = 1\n")

    def second():
        (project / "keep.py").write_text("k = 'mine'\n")  # the user, meanwhile
        tools.execute_tool("python", {"code": "open('b.py','a').write('c = 2\\n')"}, session_id = "s")

    team = Team(project, {"one": lambda: edit("a.py", "a = 1", "a = 2"), "two": second}, {})
    _report, run = start(
        monkeypatch, team, [{"id": "one", "files": ["a.py"]}, {"id": "two", "depends_on": ["one"]}]
    )
    found = {c["path"]: (c["change"], c["tasks"]) for c in plan_files.changes(run["id"])}
    assert found == {
        "a.py": ("modified", ["one"]),
        "b.py": ("modified", ["two"]),
        "keep.py": ("modified", [""]),
    }
    assert [t["history"][0]["evidence"]["changed"] for t in run["tasks"]] == [["a.py"], ["b.py"]]
    diff = plan_files.diff(run["id"], plan_files.changes(run["id"]))
    assert "-a = 1\n+a = 2\n" in diff and "+c = 2" in diff


def test_the_chats_own_notes_are_not_a_change_of_the_plan(monkeypatch):
    """O-005: .ganjalf/memory/MEMORY.md is written by the chat, not by a task, so it is not listed."""

    class History:
        def plan_changes(self, plan_id, walk):
            return [
                {"path": ".ganjalf/memory/MEMORY.md", "change": "created", "tasks": []},
                {"path": "a.py", "change": "modified", "tasks": ["one"]},
                {"path": ".ganjalf/checks.txt", "change": "created", "tasks": ["one"]},
            ]

    monkeypatch.setattr(file_history, "store", lambda: History())
    assert [c["path"] for c in plan_files.changes("p")] == ["a.py", ".ganjalf/checks.txt"]


def test_a_file_outside_a_tasks_own_is_a_decision_and_is_reported(project, monkeypatch):
    write(project, a_py = "a = 1\n", b_py = "b = 1\n")
    work = file_history.Work("p", "one", ("a.py",))
    guard = plan_files.Guard()
    call = {"path": "b.py", "edits": []}
    with file_history.working(work):
        assert "not one of your task's files" in guard.refuse("edit_file", call, str(project))
        assert guard.refuse("edit_file", call, str(project)) is None
        assert guard.refuse("edit_file", {"path": "./a.py"}, str(project)) is None
        assert guard.refuse("edit_file", {"path": "test_new.py"}, str(project)) is None
        other = file_history.Work("p", "two", ("b.py",))
        plan_files.set_busy(other, True)
        try:
            for _ in range(2):  # the other agent is at it: no second try helps
                assert "belongs to the task 'two'" in guard.refuse("edit_file", call, str(project))
        finally:
            plan_files.set_busy(other, False)
    changes = [
        {"path": "b.py", "change": "modified", "tasks": ["one"]},
        {"path": "new.py", "change": "created", "tasks": ["one"]},
        {"path": "a.py", "change": "modified", "tasks": ["one", ""]},
    ]
    assert plan_files.outside_scope(changes, {"one": ["a.py"], "two": ["b.py"]}) == [
        {"path": "b.py", "task": "one", "owner": "two"}
    ]


def test_two_agents_at_once_each_have_their_files(project, monkeypatch):
    write(project, a_py = "a = 1\n", b_py = "b = 1\n")
    monkeypatch.setattr(supervisor, "concurrency", lambda *_a, **_k: 2)
    meet = threading.Barrier(2, timeout = 10)

    def change(name):
        def step():
            meet.wait()
            code = f"import time; open('{name}.py','a').write('x = 1\\n'); time.sleep(0.6)"
            tools.execute_tool("python", {"code": code}, session_id = "s")

        return step

    team = Team(project, {"one": change("a"), "two": change("b")})
    _report, run = start(
        monkeypatch, team, [{"id": "one", "files": ["a.py"]}, {"id": "two", "files": ["b.py"]}]
    )
    found = {c["path"]: c["tasks"] for c in plan_files.changes(run["id"])}
    assert found == {"a.py": ["one"], "b.py": ["two"]}


STOPPED = """
import os, sys
from core.inference import tools
from core.plugins import agents, supervisor
from storage import agent_work_db as db
root = sys.argv[1]
tools._get_workdir = lambda *a, **k: root
supervisor.ask_json = lambda *a, **k: None

def run_agent(arguments, *, session_id, cancel_event = None, record = None, **kw):
    tools.execute_tool("python", {"code": "open('a.py','a').write('half = 1\\\\n')"}, session_id = session_id)
    if "first" in arguments["task"].splitlines()[0]:
        agents._record_call(record, "python", "{}", "ok", 0.1)
        record.status, record.report = "completed", "RESULT: done"
        return record.report
    os._exit(9)

agents.run_agent = run_agent
supervisor.run_plan(
    {"goal": "g", "tasks": [
        {"id": "one", "agent": "general-purpose", "task": "first", "depends_on": []},
        {"id": "two", "agent": "general-purpose", "task": "then", "depends_on": ["one"]}]},
    session_id = "s", server = ("http://x", None))
"""


def test_a_resumed_plan_still_knows_where_it_began(project, monkeypatch):
    """The server is killed in the middle of the second task, for real."""
    write(project, **SHOP, a_py = "a = 1\n")
    ended = subprocess.run(
        [sys.executable, "-c", STOPPED, str(project)],
        capture_output = True,
        text = True,
        timeout = 120,
        cwd = Path(__file__).resolve().parents[1],
    )
    assert ended.returncode == 9, ended.stderr[-2000:]
    db.forget_server_for_tests()
    file_history.close_store(file_history.store().root)
    (listed,) = db.list_runs()
    assert listed["status"] == "interrupted"
    (project / "shop.py").write_text((project / "shop.py").read_text() + "\n# mine\n")
    team = Team(project, {"two": lambda: edit("a.py", "a = 1", "a = 5")})
    report, run = start(monkeypatch, team, [], resume = listed["id"], review = True)
    assert run["status"] == "completed", report
    assert [c["passed"] for c in run["checks"]["before"]] == [False], "from before the stop"
    assert run["checks"]["comparison"]["preexisting"]
    reviewed = run["reviews"][-1]["changed"]
    assert reviewed == {"created": [], "modified": ["a.py", "shop.py"], "deleted": []}
    found = {c["path"]: c["tasks"] for c in plan_files.changes(run["id"])}
    # What the stop cut off has no author on record; the rest has.
    assert set(found["a.py"]) >= {"one", "two"} and found["shop.py"] == [""]
    assert "-a = 1" in team.prompts[-1][1] and "+a = 5" in team.prompts[-1][1]


# --- putting it back ---------------------------------------------------------------------------------


def test_a_plan_can_be_undone_without_losing_the_users_own_changes(project, monkeypatch):
    write(project, a_py = "a = 1\n", b_py = "b = 1\n", gone_py = "g = 1\n", c_py = "c = 1\n")

    def work():
        edit("a.py", "a = 1", "a = 2")
        edit("b.py", "b = 1", "b = 2")
        tools.execute_tool(
            "python",
            {"code": "import os; os.remove('gone.py'); open('new.py','w').write('n')"},
            session_id = "s",
        )

    _report, run = start(monkeypatch, Team(project, {"dev": work}), [{"id": "dev"}])
    (project / "b.py").write_text("b = 'mine'\n")  # after the plan
    (project / "c.py").write_text("c = 'mine'\n")
    history, walk = file_history.store(), plan_files._walk
    shown = history.restore_plan(run["id"], walk, dry_run = True).as_dict()
    assert (shown["restored"], shown["deleted"], shown["recreated"], shown["conflicts"]) == (
        ["a.py"],
        ["new.py"],
        ["gone.py"],
        ["b.py"],
    )
    assert (project / "a.py").read_text() == "a = 2\n", "a dry run changes nothing"
    one = history.restore_plan(run["id"], walk, paths = ["a.py"])
    assert one.restored == ["a.py"] and (project / "new.py").exists()
    history.restore_plan(run["id"], walk)
    assert (project / "gone.py").read_text() == "g = 1\n" and not (project / "new.py").exists()
    assert (project / "b.py").read_text() == "b = 'mine'\n"
    assert (project / "c.py").read_text() == "c = 'mine'\n"
    forced = history.restore_plan(run["id"], walk, force = True)
    assert forced.restored == ["b.py"] and (project / "b.py").read_text() == "b = 1\n"


def test_a_plan_the_review_keeps_refusing_says_so_first(project, monkeypatch):
    """On a real run the plan's error read "pytest: passed (219 tests)": the passing tests came
    before the review that refused the work."""
    write(project, **SHOP)
    finding = {
        "severity": "medium",
        "file": "shop.py",
        "line": 1,
        "explanation": "run.bat still disables the sandbox",
        "evidence": "",
        "suggestion": "",
    }
    team = Team(
        project,
        {"dev": lambda: edit("shop.py", "sum(x)", "sum(x) + 0")},
        {"verdict": "CHANGES_REQUESTED", "findings": [finding]},
    )
    report, run = start(monkeypatch, team, [{"id": "dev"}], review = True)
    reasons = run["checks"]["verification"]["reasons"]
    assert run["status"] == "failed" and reasons[0].startswith("review: CHANGES_REQUESTED")
    assert run["error"] == reasons[0] and "1 findings left" in reasons[0]
    # What the tests said still follows.
    assert reasons[1].startswith("failed before the work and still does")


def test_a_test_that_never_ends_costs_only_its_own_file(project, monkeypatch):
    """O-009: a suite cut at the time limit is run file by file, so the rest still compares."""
    monkeypatch.setenv("GANJALF_CHECK_SECONDS", "12")
    monkeypatch.setattr(checks, "SPLIT_FILE_SECONDS", 4)
    write(
        project,
        conftest_py = "",
        test_ok_py = "def test_ok():\n    assert 1 + 1 == 2\n",
        test_bad_py = "def test_bad():\n    assert 1 == 2\n",
        test_hang_py = "import time\n\n\ndef test_hang():\n    time.sleep(120)\n",
    )
    before = checks.run_all(str(project), run_tool)
    (item,) = before
    if item["passed"] is None and "not installed" in str(item["why"]):
        pytest.skip(str(item["why"]))
    assert item["split"] is True and item["hung"] == ["test_hang.py"]
    assert "test_hang.py (did not end within 4 seconds)" in item["failures"]
    assert "test_bad.py::test_bad" in item["failures"] and item["total"] == 2
    started = time.monotonic()
    (project / "test_ok.py").write_text("def test_ok():\n    assert 1 + 1 == 3\n")
    after, comparison = checks.run_after(str(project), run_tool, before)
    # Straight to file by file: the hung suite is not waited for a second time.
    assert time.monotonic() - started < 40
    assert comparison["ran"] is True
    assert comparison["regressions"] == ["test_ok.py::test_ok"]
    assert "test_hang.py (did not end within 4 seconds)" in comparison["preexisting"]
    assert "file by file" in checks.describe(before, after)


# --- a file that holds an excuse -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, text",
    [
        (
            "risultato.txt",
            "Errore: il modulo dati non è disponibile, impossibile calcolare il valore.\n",
        ),
        ("risultato.txt", "Impossibile leggere il file: la cartella condivisa non è montata."),
        ("result.txt", "Could not compute the value because the network share is not mounted.\n"),
        ("out.json", '{"error": "file not found"}'),
        ("report.md", "# Risultato: errore\n\nIl file dati.csv non esiste."),
        ("calc.py", 'def total(x):\n    """Adds up."""\n    raise NotImplementedError\n'),
    ],
)
def test_a_file_that_only_says_why_it_is_not_there_is_not_done(project, name, text):
    (project / name).write_text(text, encoding = "utf-8")
    assert name in hollow_files.excuse(str(project), [name], "Scrivi il valore in " + name)


@pytest.mark.parametrize(
    "name, text, task",
    [
        ("risultato.txt", "42\n", "write the value"),
        ("fiori.csv", "nome,quantita\nrosa,3\n", "import"),
        ("errori.txt", "Errore: riga 3 senza prezzo\n", "elenca gli errori trovati nei dati"),
        (
            "guida.md",
            "Errore 404\n" + "Che cosa fare quando la pagina manca.\n" * 60,
            "scrivi la guida",
        ),
        ("README.md", "Error handling in this project\n", "document the project"),
        (
            "base.py",
            "class Shape(Base):\n    def area(self):\n        raise NotImplementedError\n",
            "shapes",
        ),
        ("api.py", "def later():\n    raise NotImplementedError\n", "write a skeleton of the API"),
        ("page.html", "<p>Errori comuni nel giardinaggio</p>", "a page on gardening"),
    ],
)
def test_ordinary_files_are_not_mistaken_for_excuses(project, name, text, task):
    (project / name).write_text(text, encoding = "utf-8")
    assert hollow_files.excuse(str(project), [name], task) == ""


def test_a_plan_does_not_go_on_from_an_excuse(project, monkeypatch):
    """Ganjalf QA B-019: the task ended with "done", and the next one built on the error message."""
    said = "Errore: impossibile calcolare il valore, manca il modulo."

    def made(name, text):
        edits = [{"old_string": "", "new_string": text}]
        run_tool("edit_file", {"path": name, "edits": edits})

    team = Team(
        project,
        {
            "valore": lambda: made("risultato.txt", said),
            "uso": lambda: made("uso.txt", "fatto"),
        },
    )
    report, run = start(
        monkeypatch,
        team,
        [
            {
                "id": "valore",
                "task": "scrivi il valore in risultato.txt",
                "files": ["risultato.txt"],
            },
            {"id": "uso", "depends_on": ["valore"], "files": ["uso.txt"]},
        ],
    )
    tasks = {t["key"]: t["status"] for t in run["tasks"]}
    assert tasks == {"valore": "blocked", "uso": "blocked"}, report
    assert "holds the reason it could not be made" in report
