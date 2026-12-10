"""Ganjalf: the independent review of a plan (core/plugins/reviewer.py and the supervisor's cycle)."""

from __future__ import annotations

import json
import subprocess

import pytest

from core.inference import tools
from core.plugins import agents, resources, reviewer, supervisor
from core.plugins.agents import AgentRecord
from storage import agent_work_db as db

SERVER = ("http://127.0.0.1:1", None)
NOTHING = {"created": [], "modified": [], "deleted": []}
CODE = {"created": ["app.py"], "modified": [], "deleted": []}


def ran(
    command,
    result,
    name = "terminal",
):
    return {
        "name": name,
        "arguments": json.dumps({"command": command}),
        "result": result,
        "result_tail": result,
        "ok": not result.startswith("Exit code"),
        "seconds": 0.1,
    }


def record(*calls):
    return AgentRecord(status = "completed", report = "r", calls = list(calls))


def raw(verdict = "APPROVED", **fields):
    return {
        "verdict": verdict,
        "summary": "s",
        "findings": [],
        "missing_tests": [],
        "unmet_requirements": [],
        **fields,
    }


def finding(
    severity = "high",
    file = "app.py",
    line = 1,
):
    return {
        "severity": severity,
        "file": file,
        "line": line,
        "explanation": "adds instead of subtracting",
        "evidence": "sub(3, 1) == 4",
        "suggestion": "use -",
    }


# --- tests count only when they ran ----------------------------------------------------------------


@pytest.mark.parametrize(
    "command,result,passed",
    [
        ("pytest -q", "3 passed", True),
        ("cd app && python -m pytest tests 2>&1", "3 passed", True),
        ("npm test && echo ok", "ok", True),
        ("pytest -q", "Exit code 1:\n1 failed", False),
        ("pytest -q", "Exit code 5:\nno tests ran", None),
        ("pytest -q", "Exit code 127:\npytest: not found", None),
        ("pytest -q | tail -5", "1 failed", None),
        ("pytest -q || true", "1 failed", None),
        ("pytest -q; echo finished", "1 failed\nfinished", None),
        ("set -o pipefail; pytest -q | tail -5", "3 passed", True),
        ("pytest -q", "Blocked command(s) for safety: x", None),
        ("pytest -q", "Execution timed out after 9 seconds.", None),
        ("pytest -q", "12 passed\nExecution timed out after 9 seconds.", None),
        ("pytest -q", "Started background job bg1: pytest -q", None),
        ("pytest -k 'a|b'", "3 passed", True),
        # Qwen4 shows itself the exit code, and the suite it had run counted for nothing.
        (
            'cd /p && python3 -m unittest discover -s tests -v 2>&1; echo "EXIT=$?"',
            "Ran 21 tests in 0.4s\n\nOK\nEXIT=0",
            True,
        ),
        ('pytest; echo "EXIT=$?"; ls', "1 failed\nEXIT=1\na.py", False),
        ("pytest -q; echo $?", "3 passed\n0", True),
        ("pytest -q; echo $?", "1 failed\n1\n", False),
        ('pytest; echo "exit: $?"', "bash: pytest: command not found\nexit: 127", None),
        # The tail's exit code, one printed by the tests too, one that did not arrive.
        ('pytest | tail -5; echo "EXIT=$?"', "1 failed\nEXIT=0", None),
        ('pytest; echo "EXIT=$?"', "EXIT=0\n1 failed\nEXIT=1", None),
        ('pytest; echo "EXIT=$?"', "1 failed", None),
        ('pytest; true; echo "EXIT=$?"', "1 failed\nEXIT=0", None),
        ('pytest || true; echo "EXIT=$?"', "1 failed\nEXIT=0", None),
        # Ganjalf QA RV-01-2: grep -c counted 0 and ended 1, and a suite that had passed failed the review.
        (
            "rm -rf __pycache__ && ls -la; python3 -m unittest discover -v 2>&1 | tail -4; "
            "ls -la | grep -c pycache",
            "Exit code 1:\nRan 21 tests in 0.01s\n\nOK\n0",
            None,
        ),
        ("python3 -m unittest -v; grep -c x f", "Exit code 1:\nOK\n0", None),
        ("cd app && python3 -m unittest -v", "Exit code 1:\nFAILED (failures=1)", False),
    ],
)
def test_only_a_test_command_that_ended_with_zero_counts_as_passed(command, result, passed):
    (test,) = reviewer.tests_run(record(ran(command, result)))
    assert test["passed"] is passed


def test_the_last_run_of_a_command_counts_and_other_commands_are_not_tests():
    found = reviewer.tests_run(
        record(
            ran("pytest", "Exit code 1:\nno"),
            ran("ls", "app.py"),
            ran("pytest", "2 passed"),
            ran("cat pytest.ini.bak", "x", name = "python"),
        )
    )
    assert [(t["command"], t["passed"]) for t in found] == [("pytest", True)]


# --- the verdict -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer,calls,changed,verdict",
    [
        (raw(), [ran("pytest", "2 passed")], CODE, "APPROVED"),
        (raw(), [], NOTHING, "APPROVED"),
        (raw(), [], CODE, "APPROVED_WITH_WARNINGS"),
        (raw(), [ran("pytest | tail", "2 passed")], CODE, "APPROVED_WITH_WARNINGS"),
        (raw(), [ran("pytest", "Exit code 1:\nno")], CODE, "CHANGES_REQUESTED"),
        (
            raw("APPROVED_WITH_WARNINGS"),
            [ran("pytest", "Exit code 1:\nno")],
            CODE,
            "CHANGES_REQUESTED",
        ),
        (raw(findings = [finding("high")]), [ran("pytest", "ok")], CODE, "CHANGES_REQUESTED"),
        (raw("CHANGES_REQUESTED"), [ran("pytest", "ok")], CODE, "CHANGES_REQUESTED"),
        (raw("UNVERIFIABLE"), [], CODE, "UNVERIFIABLE"),
        (raw("UNVERIFIABLE"), [ran("pytest", "Exit code 1:\nno")], CODE, "CHANGES_REQUESTED"),
        (
            raw(unverified_requirements = ["speed"]),
            [ran("pytest", "ok")],
            CODE,
            "APPROVED_WITH_WARNINGS",
        ),
        (
            raw(aspects = {"security": "problem"}),
            [ran("pytest", "ok")],
            CODE,
            "APPROVED_WITH_WARNINGS",
        ),
        (raw(findings = [finding("critical")]), [ran("pytest", "ok")], CODE, "REJECTED"),
        (raw(findings = [finding("low")]), [ran("pytest", "ok")], CODE, "APPROVED_WITH_WARNINGS"),
        (raw(missing_tests = ["sub"]), [ran("pytest", "ok")], CODE, "APPROVED_WITH_WARNINGS"),
        (raw(unmet_requirements = ["the CLI"]), [ran("pytest", "ok")], CODE, "CHANGES_REQUESTED"),
        (raw("REJECTED"), [ran("pytest", "ok")], CODE, "REJECTED"),
        (raw("LGTM"), [ran("pytest", "ok")], CODE, None),
        (None, [ran("pytest", "ok")], CODE, None),
    ],
)
def test_the_verdict_is_held_to_the_evidence(answer, calls, changed, verdict, tmp_path):
    result = reviewer.settle(answer, record(*calls), str(tmp_path), changed)
    assert result["verdict"] == verdict
    if verdict is None:
        assert "was not reviewed" in result["notes"][0]
        assert "NOT reviewed" in reviewer.render(result, 1)


def test_a_finding_keeps_its_parts_and_a_made_up_place_is_marked(tmp_path):
    (tmp_path / "app.py").write_text("one\ntwo\n")
    answer = raw(
        "REJECTED",
        findings = [
            finding(line = 2),
            finding(line = 99),
            finding(file = "nope.py"),
            finding(file = "../../etc/passwd"),
            {"severity": "odd", "explanation": "x"},
            {"severity": "high"},
            "text",
        ],
    )
    found = reviewer.settle(answer, record(), str(tmp_path), NOTHING)["findings"]
    assert [f["locationExists"] for f in found] == [True, False, False, False, False]
    assert found[0] == {
        "severity": "high",
        "file": "app.py",
        "line": 2,
        "locationExists": True,
        "explanation": "adds instead of subtracting",
        "evidence": "sub(3, 1) == 4",
        "suggestion": "use -",
    }
    assert found[4]["severity"] == "medium"


# --- what changed, from the disk -------------------------------------------------------------------


def test_changed_files_come_from_the_disk(tmp_path):
    (tmp_path / "keep.py").write_text("a")
    (tmp_path / "edit.py").write_text("a")
    (tmp_path / "gone.py").write_text("a")
    before = reviewer.snapshot(str(tmp_path))
    (tmp_path / "edit.py").write_text("changed")
    (tmp_path / "gone.py").unlink()
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "new.py").write_text("b")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "x.js").write_text("b")
    assert reviewer.changed_files(before, reviewer.snapshot(str(tmp_path))) == {
        "created": ["pkg/new.py"],
        "modified": ["edit.py"],
        "deleted": ["gone.py"],
    }


# --- the whole cycle, with real files, git and pytest ------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    (root / "app.py").write_text("def add(a, b):\n    return a + b\n")
    for command in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"],
    ):
        subprocess.run(["git", *command], cwd = root, check = True, capture_output = True)
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(root))
    monkeypatch.setattr(resources, "_latest", (0.0, None))
    monkeypatch.setattr(resources, "_memory", lambda: {"totalGb": 64.0, "freeGb": 48.0})
    monkeypatch.setattr(supervisor, "RETRY_WAIT_S", 0.0)
    db.forget_server_for_tests()
    return root


BAD = "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a + b\n"
GOOD = BAD[:-6] + "a - b\n"


class Team:
    """The developer writes ``versions`` one after the other; the reviewer reads and checks for real
    and answers with ``verdict(reviews so far)``."""

    def __init__(self, project, versions, verdict):
        self.project, self.versions, self.verdict = project, list(versions), verdict
        self.prompts = []
        self.reviews = 0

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
        record.status = "completed"
        if arguments["agent"] != "reviewer":
            if self.versions:
                (self.project / "app.py").write_text(self.versions.pop(0))
            record.report = "All tests pass, everything is perfect.\nRESULT: done"
            return record.report
        self.reviews += 1
        record.report = "my review"
        return record.report

    def to_json(self, prompt, _schema, **_kwargs):
        return self.verdict(self.reviews)


def start(monkeypatch, team, **arguments):
    monkeypatch.setattr(agents, "run_agent", team)
    monkeypatch.setattr(supervisor, "ask_json", team.to_json)
    tasks = [{"id": "dev", "agent": "general-purpose", "task": "add sub() to app.py"}]
    return supervisor.run_plan(
        {"goal": "a calculator", "tasks": tasks, "review": True, **arguments},
        session_id = "s",
        server = SERVER,
    )


def test_a_rejected_result_is_fixed_and_reviewed_again(project, monkeypatch):
    team = Team(
        project,
        [BAD, GOOD],
        lambda n: raw("REJECTED", findings = [finding(line = 6)]) if n == 1 else raw("APPROVED"),
    )
    report = start(monkeypatch, team)
    assert [agent for agent, _ in team.prompts] == [
        "general-purpose",
        "reviewer",
        "general-purpose",
        "reviewer",
    ]
    asked = team.prompts[1][1]
    assert "modified: app.py" in asked and "+def sub(a, b):" in asked, asked
    assert (
        "everything is perfect" not in asked
    ), "the reviewer must not read the developer's account"
    assert "app.py:6: adds instead of subtracting" in team.prompts[2][1]
    # No test ran, so even the second, kinder verdict is not a plain approval.
    assert (
        "## Review: APPROVED_WITH_WARNINGS after 2 reviews" in report
        and "no test was run" in report
    )
    (run,) = db.list_runs()
    stored = db.get_run(run["id"])
    assert (
        stored["status"] == "completed" and stored["review"]["verdict"] == "APPROVED_WITH_WARNINGS"
    )
    assert [task["key"] for task in stored["tasks"]] == ["dev", "fix-1"]


def test_the_reviews_can_be_followed_while_they_run(project, monkeypatch):
    seen = []

    def verdict(n):
        (listed,) = db.list_runs()
        stored = db.get_run(listed["id"])["reviews"]
        seen.append((listed["reviewing"], [r["status"] for r in stored], stored[-1]["changed"]))
        return raw("REJECTED", findings = [finding(line = 6)]) if n == 1 else raw("APPROVED")

    start(monkeypatch, Team(project, [BAD, GOOD], verdict))
    changed = {"created": [], "modified": ["app.py"], "deleted": []}
    assert seen == [(True, ["running"], changed), (True, ["done", "running"], changed)]
    (listed,) = db.list_runs()
    first, second = db.get_run(listed["id"])["reviews"]
    assert not listed["reviewing"]
    assert (first["key"], first["verdict"], first["fix"]) == ("review-1", "REJECTED", "fix-1")
    assert first["findings"][0]["line"] == 6 and first["finishedAt"] >= first["startedAt"]
    assert second["verdict"] == "APPROVED_WITH_WARNINGS" and "fix" not in second


def test_a_review_the_server_stop_cut_off_is_not_shown_as_running(project):
    db.create_run("r1", db.Scope("s"), "g", {}, [])
    db.save_run_reviews("r1", [{"key": "review-1", "status": "running", "startedAt": 1}])
    assert db.list_runs()[0]["reviewing"]
    db.forget_server_for_tests()
    assert [r["status"] for r in db.get_run("r1")["reviews"]] == ["stopped"]
    assert not db.list_runs()[0]["reviewing"]


def test_the_cycle_is_limited(project, monkeypatch):
    monkeypatch.setenv("GANJALF_REVIEW_CYCLES", "2")
    team = Team(
        project,
        [BAD, BAD + "# second try\n", BAD + "# third try\n"],
        lambda n: raw("REJECTED", findings = [{**finding(), "explanation": f"problem {n}"}]),
    )
    report = start(monkeypatch, team)
    assert team.reviews == 3 and "## Review: REJECTED after 3 reviews" in report
    assert db.list_runs()[0]["status"] == "failed"


def test_finding_the_same_again_ends_the_cycle(project, monkeypatch):
    monkeypatch.setenv("GANJALF_REVIEW_CYCLES", "5")
    team = Team(
        project, [BAD, BAD + "# another try\n"], lambda n: raw("REJECTED", findings = [finding()])
    )
    report = start(monkeypatch, team)
    assert team.reviews == 2 and "was not tried again" in report


def test_a_fix_that_changes_nothing_is_not_reviewed_again(project, monkeypatch):
    # Ganjalf QA WF-06-3: two reviews said a requirement no fix could meet was not met; the fixes
    # changed nothing and the third review approved the same files.
    monkeypatch.setenv("GANJALF_REVIEW_CYCLES", "5")
    team = Team(
        project, [BAD], lambda n: raw("CHANGES_REQUESTED", unmet_requirements = [f"need {n}"])
    )
    report = start(monkeypatch, team)
    assert team.reviews == 1
    assert "(fix-1) changed no file, so the work was not reviewed again" in report
    assert db.list_runs()[0]["status"] == "failed"


def test_without_a_verdict_the_plan_is_not_called_completed(project, monkeypatch):
    report = start(monkeypatch, Team(project, [GOOD], lambda n: None))
    assert "NOT reviewed" in report and db.list_runs()[0]["status"] == "failed"


def test_a_review_there_was_no_time_for_is_not_an_approval(project, monkeypatch):
    team = Team(project, [GOOD], lambda n: raw())
    real = supervisor.Supervisor.run_tasks

    def then_the_time_is_up(self):
        real(self)
        self.deadline = 0

    monkeypatch.setattr(supervisor.Supervisor, "run_tasks", then_the_time_is_up)
    report = start(monkeypatch, team)
    assert team.reviews == 0 and "the work was NOT reviewed" in report
    assert db.list_runs()[0]["status"] == "failed"


def test_nothing_is_reviewed_when_the_work_did_not_finish(project, monkeypatch):
    team = Team(project, [BAD], lambda n: raw())
    real = team.__call__

    def failing(arguments, **kwargs):
        real(arguments, **kwargs)
        kwargs["record"].report = "RESULT: incomplete - stuck"
        return kwargs["record"].report

    monkeypatch.setattr(agents, "run_agent", failing)
    report = supervisor.run_plan(
        {
            "goal": "g",
            "review": True,
            "tasks": [{"id": "dev", "agent": "general-purpose", "task": "t"}],
        },
        session_id = "s",
        server = SERVER,
    )
    assert team.reviews == 0 and "0/1 tasks completed" in report and "## Review" not in report


def test_a_real_reviewer_run_takes_its_test_result_from_the_terminal(project, monkeypatch):
    """The model claims success; the terminal says the test failed. The terminal wins."""
    (project / "test_app.py").write_text(
        "from app import add\n\ndef test_add():\n    assert add(1, 1) == 3\n"
    )
    turns = []

    def fake_post(
        base_url,
        headers,
        payload,
        timeout,
        cancel_event = None,
    ):
        if "response_format" in payload:
            assert "FAILED (exit code 2)" in payload["messages"][0]["content"]
            return {"content": json.dumps(raw("APPROVED")), "tool_calls": []}
        turns.append(payload)
        if len(turns) == 1:
            arguments = json.dumps({"command": "make test"})
            return {
                "content": "",
                "tool_calls": [
                    {"id": "1", "function": {"name": "terminal", "arguments": arguments}}
                ],
            }
        return {"content": "All tests passed. APPROVED.", "tool_calls": []}

    (project / "Makefile").write_text(
        "test:\n\tpython3 -c 'import test_app; test_app.test_add()'\n"
    )
    monkeypatch.setattr(agents, "_post", fake_post)
    before = reviewer.snapshot(str(project))
    (project / "app.py").write_text(GOOD)
    result = reviewer.review(
        "g",
        [],
        workdir = str(project),
        before = before,
        run_one = lambda arguments, record: agents.run_agent(
            arguments, session_id = "s", server = SERVER, record = record
        ),
        run_tool = lambda name, arguments: tools.execute_tool(name, arguments, session_id = "s"),
        to_json = lambda prompt, schema: supervisor.ask_json(prompt, schema, server = SERVER),
    )
    (test,) = result["tests"]
    if test["exitCode"] in (None, 127):
        pytest.skip(f"no make or terminal here: {test['output'][:200]}")
    assert test["passed"] is False and "AssertionError" in test["output"]
    assert result["claimedVerdict"] == "APPROVED" and result["verdict"] == "CHANGES_REQUESTED"


def test_a_finding_about_no_file_has_no_place(tmp_path):
    for nowhere in ("0", "", "none", "General"):
        found = reviewer._finding(
            {"severity": "low", "file": nowhere, "line": 0, "explanation": "x"}, str(tmp_path)
        )
        assert (found["file"], found["line"]) == (None, None)


def test_what_the_review_itself_left_is_said(tmp_path):
    """The reviewer ran the program in the project and left its data file there."""
    (tmp_path / "cli.py").write_text("x = 1\n")

    def run_one(arguments, record):
        (tmp_path / "spese.json").write_text("[]")
        record.status, record.report = "completed", "APPROVED"
        return "ok"

    result = reviewer.review(
        "g",
        [],
        workdir = str(tmp_path),
        before = {},
        run_one = run_one,
        run_tool = lambda name, arguments: "",
        to_json = lambda prompt, schema: raw(),
    )
    assert result["changed"]["created"] == ["cli.py"]
    assert any("itself created" in note and "spese.json" in note for note in result["notes"])


@pytest.mark.parametrize(
    "output,passed",
    [
        ('{"ok": true}', True),
        ("Blocked command(s) for safety: curl", None),
        ("(no output)", None),
        ("Exit code 7\n", False),
        ("HTTP/1.1 500 Internal Server Error\n\noops", False),
        ("HTTP/1.1 200 OK\n\nhi", True),
    ],
)
def test_a_request_that_was_not_answered_shows_nothing(output, passed):
    record = agents.AgentRecord()
    command = json.dumps({"command": "curl -i http://localhost:8000/x"})
    agents._record_call(record, "terminal", command, output, 0.1)
    (found,) = reviewer.verifications(record, [], None)
    assert found["kind"] == "api" and found["passed"] is passed


def test_the_reviewer_at_work_is_shown_under_its_plan_and_review(project, monkeypatch):
    """On a real run the Resources page showed the reviewer with no plan and no task."""
    seen = []

    class Watching(Team):
        def __call__(self, arguments, **kwargs):
            if arguments["agent"] == "reviewer":
                seen.append(resources.plan_task.get())
            return super().__call__(arguments, **kwargs)

    start(monkeypatch, Watching(project, [GOOD], lambda n: raw("APPROVED")))
    (run,) = db.list_runs()
    assert seen == [(run["id"], "review-1")]
    assert resources.plan_task.get() == (None, None)


def test_a_finding_without_a_line_takes_the_one_its_text_names(tmp_path):
    """On a real run every finding came with line 0 while its text said "nebula/main.py:31-33"."""
    (tmp_path / "nebula").mkdir()
    (tmp_path / "nebula" / "main.py").write_text("x\n" * 40)
    raw = {
        "severity": "low",
        "file": "nebula/main.py",
        "line": 0,
        "explanation": "--no-sandbox is injected at nebula/main.py:31-33; see also tabs.py:5",
    }
    found = reviewer._finding(raw, str(tmp_path))
    assert (found["line"], found["locationExists"]) == (31, True)
    # Only the finding's own file counts; with no mention it stays unknown.
    assert reviewer._finding({**raw, "explanation": "see tabs.py:5"}, str(tmp_path))["line"] is None
    assert (
        reviewer._finding({**raw, "explanation": "see xmain.py:7"}, str(tmp_path))["line"] is None
    )


def test_a_requirement_no_fix_can_meet_does_not_send_the_work_back(project):
    # Ganjalf QA WF-06-2/3: data on a share that is not mounted, a package that does not exist.
    result = reviewer.settle(
        raw(
            "CHANGES_REQUESTED",
            blocked_requirements = ["risultato.txt needs calcola() of a package that does not exist"],
        ),
        record(ran("python3 -m unittest -v", "OK")),
        str(project),
        CODE,
        {},
    )
    assert result["verdict"] == "CHANGES_REQUESTED"  # the reviewer's own word stands
    result = reviewer.settle(
        raw("APPROVED", blocked_requirements = ["the real data is on a share that is not mounted"]),
        record(ran("python3 -m unittest -v", "OK")),
        str(project),
        CODE,
        {},
    )
    assert result["verdict"] == "APPROVED_WITH_WARNINGS"
    assert result["blockedRequirements"] == ["the real data is on a share that is not mounted"]
    assert any("no fix can meet it" in note for note in result["notes"])


def test_a_requirement_once_blocked_stays_so_in_the_next_review(project):
    result = reviewer.settle(
        raw("APPROVED"),
        record(ran("python3 -m unittest -v", "OK")),
        str(project),
        CODE,
        {"blockedBefore": ["the package does not exist"]},
    )
    assert result["blockedRequirements"] == ["the package does not exist"]
    assert result["verdict"] == "APPROVED_WITH_WARNINGS"


def test_the_next_review_is_told_what_the_last_one_found_not_met():
    task = reviewer.review_task(
        "goal",
        [],
        {"created": [], "modified": ["a.py"], "deleted": []},
        "",
        {"earlierReview": {"unmet": ["calcola() value"], "blocked": ["share not mounted"]}},
    )
    assert "An earlier review of this work found these requirements not met" in task
    assert "- not met: calcola() value" in task and "- could not be met: share not mounted" in task


def test_the_review_removes_its_own_scratch_copies(tmp_path):
    scratch = tmp_path / "unsloth-tmp" / "tmp.abc"
    scratch.mkdir(parents = True)
    (scratch / "app.py").write_text("old copy")
    (tmp_path / "keep.py").write_text("x")
    removed = reviewer.remove_scratch(
        str(tmp_path), ["unsloth-tmp/tmp.abc/app.py", "keep.py", "unsloth-tmp/../keep.py"]
    )
    assert removed == ["unsloth-tmp/tmp.abc/app.py"]
    assert not scratch.exists() and (tmp_path / "unsloth-tmp").is_dir()
    assert (tmp_path / "keep.py").read_text() == "x"


def test_a_plan_with_a_requirement_that_could_not_be_met_is_not_called_verified(
    project, monkeypatch
):
    # Ganjalf QA WF-06-3: "5/5 tasks completed", verified, and risultato.txt held an error message.
    team = Team(
        project,
        [GOOD],
        lambda n: raw(
            "APPROVED", blocked_requirements = ["calcola() of a package that does not exist"]
        ),
    )
    report = start(monkeypatch, team)
    run = db.get_run(db.list_runs()[0]["id"])
    proof = run["checks"]["verification"]
    assert proof["state"] == "unverified"
    assert proof["reasons"][0].startswith("not met for a reason outside the work: calcola()")
    assert "cannot be met here: calcola()" in report
