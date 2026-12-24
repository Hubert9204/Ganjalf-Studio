"""Ganjalf: run_plan, the supervisor over the sub-agents (core/plugins/supervisor.py)."""

from __future__ import annotations

import json
import threading
import time

import pytest

from core.inference import background_jobs, tools
from core.plugins import agents, resources, supervisor
from core.plugins.supervisor import Node, Supervisor
from storage import agent_work_db as db
from utils.account_context import AccountContext, run_as

SERVER = ("http://127.0.0.1:1", None)


@pytest.fixture(autouse = True)
def _quick(monkeypatch, tmp_path):
    # The plans here are about order and files; how little memory this machine has is another test's.
    monkeypatch.setattr(resources, "_latest", (0.0, None))
    monkeypatch.setattr(resources, "_memory", lambda: {"totalGb": 64.0, "freeGb": 48.0})
    monkeypatch.setattr(supervisor, "RETRY_WAIT_S", 0.0)
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(tmp_path))
    db.forget_server_for_tests()
    yield
    db.forget_server_for_tests()


def task(
    key,
    depends_on = (),
    agent = "explore",
    files = (),
):
    return {
        "id": key,
        "agent": agent,
        "task": f"do {key}",
        "depends_on": list(depends_on),
        "files": list(files),
    }


def plan(*tasks):
    nodes = supervisor.parse_tasks(list(tasks), [dict(a) for a in agents.BUILT_IN_AGENTS])
    assert not isinstance(nodes, str), nodes
    return nodes


class FakeAgents:
    """run_agent with scripted endings; records who ran when and with what prompt."""

    def __init__(
        self,
        endings = None,
        seconds = 0.0,
    ):
        self.endings = endings or {}
        self.seconds = seconds
        self.calls: list[tuple[str, str, str]] = []
        self.live = 0
        self.most = 0
        self.together: list[set] = []
        self._now: set = set()
        self._lock = threading.Lock()

    def __call__(
        self,
        arguments,
        *,
        session_id,
        cancel_event = None,
        record = None,
        **_kwargs,
    ):
        prompt = arguments["task"]
        key = prompt.split("\n", 1)[0].removeprefix("do ").strip()
        with self._lock:
            self.calls.append((key, arguments["agent"], prompt))
            self._now.add(key)
            self.most = max(self.most, len(self._now))
            self.together.append(set(self._now))
            number = sum(call[0] == key for call in self.calls)
        cancel_event.wait(self.seconds)
        with self._lock:
            self._now.discard(key)
        if cancel_event.is_set():
            record.status = "cancelled"
            return agents.CANCELLED
        ending = self.endings.get(key, "done")
        if isinstance(ending, list):
            ending = ending[min(number, len(ending)) - 1]
        if isinstance(ending, Exception):
            raise ending
        if ending == "done":
            record.status, record.report = "completed", f"found {key}\nRESULT: done"
        elif ending.startswith("incomplete"):
            record.status, record.report = "completed", f"half of {key}\nRESULT: {ending}"
        else:
            record.status, record.detail = ending.split(":", 1)
            return f"Agent x {record.detail}"
        return f"Agent x finished.\n\nIts report:\n{record.report}"

    def keys(self):
        return [call[0] for call in self.calls]


def run(nodes, fake, **kwargs):
    sup = Supervisor("the goal", nodes, session_id = "s", run_one = fake, **kwargs)
    sup.run_tasks()
    return sup


def states(sup):
    return {node.key: node.status for node in sup.nodes}


# --- the plan ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tasks,problem",
    [
        ([], "must be a list"),
        ("not json", "must be a list"),
        ([task("a"), task("a")], "two tasks have the id 'a'"),
        ([task("a", ["zz"])], "'zz', which is not in the plan"),
        ([task("a", ["b"]), task("b", ["a"]), task("c")], "in a circle: a, b"),
        ([task("a", ["a"])], "in a circle: a"),
        ([{"id": "a", "agent": "explore"}], "no 'task' text"),
        ([task("a", agent = "nobody")], "no agent 'nobody'"),
        ([task(str(i)) for i in range(13)], "at most 12 tasks"),
    ],
)
def test_a_plan_that_cannot_run_is_refused_with_the_reason(tasks, problem):
    out = supervisor.parse_tasks(tasks, [dict(a) for a in agents.BUILT_IN_AGENTS])
    assert isinstance(out, str) and out.startswith("Error") and problem in out


def test_the_order_respects_dependencies_however_they_are_listed():
    nodes = plan(task("c", ["b"]), task("b", ["a"]), task("a"))
    assert [node.key for node in nodes] == ["a", "b", "c"]


# --- running -------------------------------------------------------------------------------------


def test_reports_reach_the_tasks_that_build_on_them():
    fake = FakeAgents()
    sup = run(plan(task("a"), task("b"), task("c", ["a", "b"])), fake)
    assert sup.finished and fake.keys()[-1] == "c"
    prompt = fake.calls[-1][2]
    assert "found a" in prompt and "found b" in prompt and "the goal" in prompt
    assert "Reports of the tasks" not in fake.calls[0][2]
    assert "3/3 tasks completed" in sup.report()


def test_independent_reads_run_together_up_to_the_slots():
    fake = FakeAgents(seconds = 0.15)
    run(plan(*[task(k) for k in "abcd"]), fake, parallel = 2)
    assert fake.most == 2
    fake = FakeAgents(seconds = 0.02)
    run(plan(*[task(k) for k in "abc"]), fake, parallel = 1)
    assert fake.most == 1


def test_agents_that_write_take_turns_unless_their_files_are_apart():
    writer = "general-purpose"
    fake = FakeAgents(seconds = 0.05)
    run(plan(task("a", agent = writer), task("b", agent = writer), task("r")), fake, parallel = 4)
    assert not any({"a", "b"} <= group for group in fake.together)
    assert any("r" in group and len(group) == 2 for group in fake.together)
    fake = FakeAgents(seconds = 0.15)
    run(
        plan(
            task("a", agent = writer, files = ["src/a.py"]),
            task("b", agent = writer, files = ["./src/b.py"]),
        ),
        fake,
        parallel = 4,
    )
    assert fake.most == 2
    fake = FakeAgents(seconds = 0.05)
    run(
        plan(task("a", agent = writer, files = ["src"]), task("b", agent = writer, files = ["src/b.py"])),
        fake,
        parallel = 4,
    )
    assert fake.most == 1


def test_a_failed_task_is_tried_again_with_what_went_wrong():
    fake = FakeAgents({"a": ["incomplete - the test still fails", "done"]})
    sup = run(plan(task("a"), task("b", ["a"])), fake)
    assert sup.finished and fake.keys() == ["a", "a", "b"]
    assert "the test still fails" in fake.calls[1][2]
    node = sup.by_key["a"]
    assert node.attempts == 2 and [h["status"] for h in node.history] == ["incomplete", "completed"]


def test_attempts_are_limited_and_dependents_are_not_started():
    fake = FakeAgents({"a": ["error:one", "error:two", "error:three", "done"]})
    sup = run(plan(task("a"), task("b", ["a"]), task("c", ["b"]), task("d")), fake, attempts = 3)
    assert states(sup) == {"a": "blocked", "b": "blocked", "c": "blocked", "d": "completed"}
    assert fake.keys().count("a") == 3 and "b" not in fake.keys()
    assert "depends on a" in sup.by_key["b"].error and "depends on b" in sup.by_key["c"].error
    report = sup.report()
    assert "1/4 tasks completed" in report and "do not report it as done" in report


def test_the_same_failure_twice_ends_the_retries():
    fake = FakeAgents({"a": "incomplete - cannot find the file"})
    sup = run(plan(task("a")), fake, attempts = 4)
    assert fake.keys() == ["a", "a"] and sup.by_key["a"].status == "blocked"


def test_an_agent_that_raises_fails_its_task_only():
    fake = FakeAgents({"a": ValueError("boom")})
    sup = run(plan(task("a"), task("b")), fake, attempts = 1)
    assert states(sup) == {"a": "blocked", "b": "completed"}
    assert "ValueError: boom" in sup.by_key["a"].error


def test_a_plugin_agent_hands_over_but_a_reader_never_gains_rights():
    writer = Node("w", "demo:coder", "do w")
    reader = Node("r", "demo:looker", "do r", read_only = True)
    fake = FakeAgents({"w": ["limit:ran out", "done"], "r": ["limit:ran out", "done"]})
    sup = run([writer, reader], fake)
    assert sup.finished
    used = {key: [c[1] for c in fake.calls if c[0] == key] for key in ("w", "r")}
    assert used == {"w": ["demo:coder", "general-purpose"], "r": ["demo:looker", "demo:looker"]}


def test_circling_is_named_as_such():
    record = agents.AgentRecord(status = "limit", detail = "it reached the 25 rounds limit")
    same = {"name": "grep", "arguments": "{}", "result": "x", "ok": True}
    record.calls = [dict(same) for _ in range(8)]
    finished, problem = supervisor.own_result(record, "")
    assert not finished and problem.startswith("no progress: 7 repeated calls")


def test_stop_ends_the_plan_and_says_what_was_not_done():
    stop = threading.Event()
    fake = FakeAgents(seconds = 5)
    threading.Timer(0.2, stop.set).start()
    started = time.monotonic()
    sup = run(plan(task("a"), task("b", ["a"])), fake, cancel_event = stop)
    assert time.monotonic() - started < 3
    assert states(sup)["a"] == "cancelled" and not sup.finished and fake.keys() == ["a"]
    assert states(sup)["b"] in ("blocked", "cancelled")
    assert "stopped by the user" in sup.report()


def test_a_stop_ends_the_plan_even_when_an_agent_never_comes_back(monkeypatch):
    """Ganjalf: an agent hung before its first turn; the plan stayed "in progress" after the stop."""
    monkeypatch.setattr(supervisor, "STOP_SECONDS", 0.3)
    stop, released, left = threading.Event(), threading.Event(), threading.Event()

    def deaf(_arguments, *, record, **_kwargs):
        released.wait(20)
        record.status = "completed"
        left.set()
        return "done"

    threading.Timer(0.2, stop.set).start()
    started = time.monotonic()
    sup = run(plan(task("a"), task("b", ["a"])), deaf, cancel_event = stop)
    assert time.monotonic() - started < 5
    assert states(sup)["a"] == "cancelled" and "did not answer the stop" in sup.by_key["a"].error
    assert "stopped by the user" in sup.report()
    released.set()
    assert left.wait(5)
    time.sleep(0.2)
    # What it says after the end changes nothing.
    assert states(sup)["a"] == "cancelled" and sup.by_key["a"].settled


def test_the_time_limit_ends_the_plan():
    sup = run(plan(task("a"), task("b", ["a"])), FakeAgents(seconds = 5), seconds = 0.2)
    assert sup.by_key["a"].status == "blocked" and "time limit" in sup.report()


@pytest.mark.parametrize(
    "slots,background,expected",
    [(1, False, 1), (1, True, 1), (4, False, 4), (4, True, 3), (16, False, 4)],
)
def test_agents_at_once_follow_the_servers_slots(slots, background, expected, monkeypatch):
    assert supervisor.concurrency(background, slots) == expected
    monkeypatch.setenv("GANJALF_SUPERVISOR_PARALLEL", "2")
    assert supervisor.concurrency(background, slots) == min(expected, 2)


# --- the tool: planning, storage, resume ---------------------------------------------------------


def call(
    arguments,
    session = "s",
    **kwargs,
):
    return supervisor.run_plan(arguments, session_id = session, server = SERVER, **kwargs)


def test_a_goal_is_split_by_the_model_and_a_bad_first_plan_is_corrected(monkeypatch):
    prompts = []
    answers = [
        {"tasks": [task("a", ["b"]), task("b", ["a"])]},
        {"tasks": [task("a"), task("b", ["a"])]},
    ]

    def fake_post(
        base_url,
        headers,
        payload,
        timeout,
        cancel_event = None,
    ):
        prompts.append(payload["messages"][0]["content"])
        assert payload["response_format"]["type"] == "json_schema"
        return {
            "content": "```json\n" + json.dumps(answers[len(prompts) - 1]) + "\n```",
            "tool_calls": [],
        }

    fake = FakeAgents()
    monkeypatch.setattr(agents, "_post", fake_post)
    monkeypatch.setattr(agents, "run_agent", fake)
    report = call({"goal": "map the project"})
    assert "2/2 tasks completed" in report and fake.keys() == ["a", "b"]
    assert "in a circle" in prompts[1] and "map the project" in prompts[1]


def test_no_usable_plan_is_an_error_and_runs_nothing(monkeypatch):
    monkeypatch.setattr(
        agents, "_post", lambda *a, **k: {"content": "I would rather not", "tool_calls": []}
    )
    fake = FakeAgents()
    monkeypatch.setattr(agents, "run_agent", fake)
    assert "pass the tasks yourself" in call({"goal": "x"}) and not fake.calls
    assert call({}).startswith("Error: give the 'goal'")
    assert db.list_runs() == []


def test_the_plan_and_its_history_are_stored(monkeypatch):
    fake = FakeAgents({"a": ["error:server 500", "done"]})
    monkeypatch.setattr(agents, "run_agent", fake)
    call({"goal": "g", "tasks": [task("a"), task("b", ["a"])]})
    (listed,) = db.list_runs()
    stored = db.get_run(listed["id"])
    assert stored["status"] == "completed" and "2/2" in stored["report"]
    first, second = stored["tasks"]
    assert (first["key"], first["agent"], first["attempts"]) == ("a", "explore", 2)
    assert [h["error"] for h in first["history"]] == ["server 500", None]
    assert second["dependsOn"] == [first["id"]] and "found b" in second["result"]


def test_after_a_crash_the_plan_is_interrupted_and_only_resume_continues_it(monkeypatch):
    fake = FakeAgents()
    monkeypatch.setattr(agents, "run_agent", fake)
    scope = db.Scope("s")
    nodes = [
        {"key": k, "agent": "explore", "content": f"do {k}", "depends_on": d}
        for k, d in (("a", []), ("b", ["a"]), ("c", ["b"]))
    ]
    db.create_run("r1", scope, "the goal", {}, nodes)
    db.update_run_task("r1", "a", status = "completed", result = "found a before")
    db.update_run_task("r1", "b", status = "in_progress", attempts = 1)
    with pytest.raises(ValueError, match = "still running"):
        db.claim_run("r1", "s")
    db.forget_server_for_tests()  # the server is gone
    run_row = db.get_run("r1")
    assert run_row["status"] == "interrupted"
    assert [t["status"] for t in run_row["tasks"]] == ["completed", "blocked", "pending"]
    assert run_row["tasks"][1]["interrupted"] and not fake.calls
    assert "no plan 'r1'" in call({"resume": "r1"}, session = "another")
    report = call({"resume": "r1"})
    assert "3/3 tasks completed" in report and fake.keys() == ["b", "c"]
    assert "The server stopped during an earlier attempt" in fake.calls[0][2]
    assert "found a before" in fake.calls[0][2]
    assert "already completed" in call({"resume": "r1"})


def test_a_plan_is_private_to_its_account(monkeypatch):
    monkeypatch.setattr(agents, "run_agent", FakeAgents({"a": "error:x"}))
    call({"goal": "g", "tasks": [task("a")]})
    (listed,) = db.list_runs()
    alice = AccountContext("acc-alice", "alice")
    assert run_as(alice, db.get_run, listed["id"]) is None
    assert run_as(alice, db.list_runs) == []
    assert run_as(alice, db.claim_run, listed["id"], "s") is None


def test_in_the_background_it_is_a_job_with_progress(monkeypatch):
    monkeypatch.setattr(agents, "run_agent", FakeAgents())
    reply = call({"goal": "g", "tasks": [task("a")], "run_in_background": True})
    job = reply.split("job ", 1)[1].split(":", 1)[0].split(" ", 1)[0]
    out = reply + background_jobs.output({"id": job, "wait_seconds": 5}, "s")
    assert "[a] explore started" in out and "1/1 tasks completed" in out


def test_a_plan_the_shutdown_ends_is_interrupted_and_can_be_resumed(monkeypatch):
    fake = FakeAgents(seconds = 5)
    monkeypatch.setattr(agents, "run_agent", fake)
    monkeypatch.setattr(background_jobs, "START_WAIT_S", 0.3)
    call({"goal": "g", "tasks": [task("a")], "run_in_background": True})
    assert background_jobs.stop_all(wait = 5) >= 1
    (stored,) = db.list_runs()
    assert stored["status"] == "interrupted"
    fake.seconds = 0
    assert "1/1 tasks completed" in call({"resume": stored["id"]})


def test_a_bug_in_the_supervisor_does_not_leave_the_plan_running(monkeypatch):
    monkeypatch.setattr(agents, "run_agent", FakeAgents())
    real = Supervisor.run_tasks
    monkeypatch.setattr(Supervisor, "run_tasks", lambda self: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        call({"goal": "g", "tasks": [task("a")]})
    (stored,) = db.list_runs()
    assert stored["status"] == "failed" and db.list_traces()[0]["status"] == "failed"
    monkeypatch.setattr(Supervisor, "run_tasks", real)
    assert "1/1 tasks completed" in call({"resume": stored["id"]})


def test_needs_a_model():
    assert "needs a GGUF model" in supervisor.run_plan(
        {"goal": "g", "tasks": [task("a")]}, session_id = "s"
    )


# --- offered and approved ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments,asks",
    [
        ({"goal": "g", "tasks": [task("a"), task("b", ["a"])]}, False),
        ({"goal": "g", "tasks": [task("a"), task("b", agent = "general-purpose")]}, True),
        ({"goal": "g", "tasks": [task("a", agent = "reviewer")]}, True),
        ({"goal": "g", "tasks": [task("a", agent = "demo:reader")]}, True),
        ({"goal": "g"}, True),
        ({"goal": "g", "tasks": [task("a")], "review": True}, True),
        ({"resume": "r1"}, True),
        ("nonsense", True),
    ],
)
def test_only_a_plan_that_just_reads_runs_without_asking(arguments, asks):
    assert tools.is_high_risk_tool_call("run_plan", arguments) is asks
    assert tools.is_potentially_unsafe_tool_call("run_plan", arguments) is asks


def test_it_can_be_turned_off_and_sub_agents_do_not_get_it(monkeypatch):
    assert supervisor.tool_definition()["function"]["name"] == "run_plan"
    assert "run_plan" not in {tool["function"]["name"] for tool in tools.ALL_TOOLS}
    monkeypatch.setenv("GANJALF_SUPERVISOR", "0")
    assert supervisor.tool_definition() is None


def test_reached_through_execute_tool(monkeypatch):
    seen = {}

    def fake(arguments, **kwargs):
        seen.update(kwargs, arguments = arguments)
        return "plan report"

    monkeypatch.setattr(supervisor, "run_plan", fake)
    assert tools.execute_tool("run_plan", {"goal": "g"}, session_id = "s") == "plan report"
    assert seen["session_id"] == "s" and seen["disable_sandbox"] is False


def test_a_goal_being_split_is_already_a_plan_one_can_follow(monkeypatch):
    seen = []

    def make_plan(*_args, **_kwargs):
        (run,) = db.list_runs()
        seen.append((run["status"], run["taskCounts"], db.get_run(run["id"])["tasks"]))
        return supervisor.parse_tasks([task("a"), task("b", ["a"])], agents.available_agents())

    monkeypatch.setattr(supervisor, "make_plan", make_plan)
    monkeypatch.setattr(agents, "run_agent", FakeAgents())
    assert "2/2 tasks completed" in call({"goal": "g"})
    assert seen == [("running", {}, [])]
    (listed,) = db.list_runs()
    assert listed["status"] == "completed" and listed["taskCounts"] == {"completed": 2}
    first, second = db.get_run(listed["id"])["tasks"]
    assert second["dependsOn"] == [first["id"]]


def test_a_crash_while_the_goal_is_split_leaves_a_plan_that_resume_can_split(monkeypatch):
    db.create_run("r1", db.Scope("s"), "the goal", {}, [])
    db.forget_server_for_tests()
    assert db.overview() == {"running": 0, "interruptedRuns": 1, "interruptedTasks": 0}
    monkeypatch.setattr(
        supervisor,
        "make_plan",
        lambda goal, known, *_a: supervisor.parse_tasks([task("a")], known),
    )
    monkeypatch.setattr(agents, "run_agent", FakeAgents())
    assert "1/1 tasks completed" in call({"resume": "r1"})
    assert [t["status"] for t in db.get_run("r1")["tasks"]] == ["completed"]


def test_a_background_plan_says_its_id(monkeypatch):
    monkeypatch.setattr(agents, "run_agent", FakeAgents())
    reply = call({"goal": "g", "tasks": [task("a")], "run_in_background": True})
    plan = reply.rsplit("Plan id: ", 1)[1]
    assert db.get_run(plan)["goal"] == "g"


def _interrupted_plan():
    nodes = [
        {"key": k, "agent": "explore", "content": f"do {k}", "depends_on": d}
        for k, d in (("a", []), ("b", ["a"]))
    ]
    db.create_run("r1", db.Scope("s"), "the goal", {}, nodes)
    db.update_run_task("r1", "a", status = "in_progress", attempts = 1)
    db.forget_server_for_tests()


def test_an_interrupted_plan_can_be_given_up(monkeypatch):
    _interrupted_plan()
    assert db.overview()["interruptedRuns"] == 1
    closed = db.close_run("r1")
    assert closed["status"] == "cancelled"
    assert [t["status"] for t in closed["tasks"]] == ["cancelled", "cancelled"]
    assert db.overview() == {"running": 0, "interruptedRuns": 0, "interruptedTasks": 0}
    with pytest.raises(ValueError, match = "not interrupted"):
        db.close_run("r1")
    assert db.close_run("nope") is None


def test_a_task_the_user_confirms_is_not_run_again_and_the_next_one_knows(monkeypatch):
    _interrupted_plan()
    fake = FakeAgents()
    monkeypatch.setattr(agents, "run_agent", fake)
    db.resolve_interrupted("r1-a", "complete")
    assert "2/2 tasks completed" in call({"resume": "r1"})
    assert fake.keys() == ["b"] and db.USER_CONFIRMED in fake.calls[0][2]


def test_a_resumed_task_is_still_checked_first(monkeypatch):
    _interrupted_plan()
    fake = FakeAgents()
    monkeypatch.setattr(agents, "run_agent", fake)
    assert db.resolve_interrupted("r1-a", "resume")["status"] == "pending"
    call({"resume": "r1"})
    assert "The server stopped during an earlier attempt" in fake.calls[0][2]


def test_a_resume_can_say_a_task_anew_and_the_others_wait_again(monkeypatch):
    """In the first test with Qwen4 the model resumed with a changed text, which was ignored, and the
    tasks still to come were shown as not started instead of waiting."""
    monkeypatch.setattr(agents, "run_agent", FakeAgents({"a": ["error:x", "error:x"]}))
    call({"goal": "g", "tasks": [task("a"), task("b", ["a"])]})
    (listed,) = db.list_runs()
    assert [t["status"] for t in db.get_run(listed["id"])["tasks"]] == ["blocked", "blocked"]

    fake, seen = FakeAgents(), []

    def watched(arguments, **kwargs):
        seen.append([(t["status"], t["error"]) for t in db.get_run(listed["id"])["tasks"]])
        return fake(arguments, **kwargs)

    monkeypatch.setattr(agents, "run_agent", watched)
    again = [{"id": "a", "agent": "general-purpose", "task": "TASK a\nin small parts"}]
    assert "2/2 tasks completed" in call({"resume": listed["id"], "tasks": json.dumps(again)})
    assert seen[0] == [("in_progress", None), ("pending", None)]
    assert "in small parts" in fake.calls[0][2]
    stored = db.get_run(listed["id"])["tasks"]
    assert "in small parts" in stored[0]["content"]
    # Who does it stays as it was approved, and what was tried before is kept.
    assert stored[0]["agent"] == "explore" and len(stored[0]["history"]) == 3


@pytest.mark.parametrize(
    "given",
    [
        {"depends_on": "a"},
        {"depends_on": '["a"]'},
        {"dependsOn": ["a"]},
        {"dependencies": ["a", "a"]},
    ],
)
def test_a_dependency_is_not_lost_to_the_way_it_is_written(given):
    second = {"id": "b", "agent": "explore", "task": "do b", **given}
    assert plan(task("a"), second)[1].depends_on == ["a"]


def test_the_model_is_asked_for_the_dependencies():
    """Qwen4 was told to use depends_on and still left it out: the schema did not ask for it."""
    parameters = supervisor.tool_definition()["function"]["parameters"]
    item = parameters["properties"]["tasks"]["items"]
    assert "depends_on" in item["required"] and item["properties"]["depends_on"]["description"]


def test_work_that_is_done_at_the_round_limit_is_not_done_again():
    def ended(report):
        record = agents.AgentRecord(status = "limit", detail = "it reached the 50 rounds limit")
        record.report = report
        return supervisor.own_result(record, report)

    assert ended("README.md written and checked.\nRESULT: done") == (True, "")
    assert ended("Half of it.\nRESULT: incomplete - no examples")[0] is False
    assert ended("No last line.") == (False, "it reached the 50 rounds limit")


def test_plan_request_note_only_where_run_plan_is_offered_and_asked_for():
    from core.plugins import supervisor as sv

    plan = [{"type": "function", "function": {"name": sv.RUN_PLAN}}]
    other = [{"type": "function", "function": {"name": "terminal"}}]
    asked = [
        {"role": "system", "content": "sub-agents in the system prompt do not count"},
        {
            "role": "user",
            "content": "Costruisci un browser. Utilizza sotto-agenti, memoria e reviewer per ogni milestone.",
        },
    ]
    plain = [
        {"role": "user", "content": "Crea un gioco del tris in Python con i test, grazie mille."}
    ]
    assert sv.plan_request_note(plan, asked) == sv.PLAN_REQUEST_NOTE
    assert sv.plan_request_note(other, asked) == ""
    assert sv.plan_request_note(plan, plain) == ""
    # A later message does not undo the request: a short one, or the resume of interrupted work.
    resume = 'Riprendi il lavoro interrotto: "M1: nucleo app". Prima controlla cosa è già fatto.'
    for later in ("continua", resume):
        assert (
            sv.plan_request_note(plan, asked + [{"role": "user", "content": later}])
            == sv.PLAN_REQUEST_NOTE
        )
    assert (
        sv.plan_request_note(
            plan,
            [
                {
                    "role": "user",
                    "content": "Write an orchestra score generator for MIDI files please.",
                }
            ],
        )
        == ""
    )
    assert sv.plan_request_note(None, None) == ""


def test_a_resumed_plan_no_longer_carries_the_reason_it_stopped():
    db.create_run("r9", db.Scope("s"), "the goal", {}, [])
    db.finish_run("r9", "cancelled", error = "stopped by the user")
    assert db.get_run("r9")["error"] == "stopped by the user"
    db.claim_run("r9", "s")
    run = db.get_run("r9")
    assert (run["status"], run["error"]) == ("running", None)


def test_with_one_model_slot_a_background_plan_runs_here(monkeypatch):
    """On a real run the chat read the plan's job every 30 s: each turn took the only slot from the
    agents, which timed out waiting, and threw the prompt cache away."""
    monkeypatch.setattr(agents, "run_agent", FakeAgents())
    monkeypatch.setattr(supervisor, "_server", lambda: SERVER)
    arguments = {"goal": "g", "tasks": [task("a")], "run_in_background": True}
    monkeypatch.setattr(supervisor, "model_slots", lambda: 1)
    here = supervisor.run_plan(dict(arguments), session_id = "s")
    assert here.startswith(supervisor.FOREGROUND_NOTE) and "1/1 tasks completed" in here
    assert "Plan id" not in here
    # With room for the chat beside the agents it is a job as asked.
    monkeypatch.setattr(supervisor, "model_slots", lambda: 2)
    job = supervisor.run_plan(dict(arguments), session_id = "s")
    assert "Plan id: " in job and supervisor.FOREGROUND_NOTE not in job


def test_a_plan_whose_model_is_unloaded_stops_as_interrupted_and_is_resumed(monkeypatch):
    """On a real run the model was unloaded at a restart while a plan ran: every task left failed with
    "none is loaded" and the plan read as failed."""
    gone = "invalid:run_agent needs a GGUF model loaded in llama.cpp; none is loaded."
    fake = FakeAgents({"a": "done", "b": gone, "c": "done"})
    monkeypatch.setattr(agents, "run_agent", fake)
    report = call({"goal": "g", "tasks": [task("a"), task("b", ["a"]), task("c", ["b"])]})
    assert "the model was unloaded" in report
    (stored,) = db.list_runs()
    assert stored["status"] == "interrupted" and fake.keys() == ["a", "b"]
    fake.endings["b"] = "done"
    assert "3/3 tasks completed" in call({"resume": stored["id"]})


def test_an_unload_that_cancels_a_foreground_plan_interrupts_it(monkeypatch):
    """On a real run (QA B-008) Eject under a plan run in the foreground cancelled its chat, and the
    plan read as "cancelled, stopped by the user" instead of interrupted and resumable."""
    from core.inference import unload_intent

    unload_intent.clear()
    stop = threading.Event()
    fake = FakeAgents(seconds = 5)
    monkeypatch.setattr(agents, "run_agent", fake)

    def eject():
        unload_intent.mark()  # what the unload route does before it cancels the chats
        stop.set()

    threading.Timer(0.2, eject).start()
    try:
        report = call({"goal": "g", "tasks": [task("a"), task("b", ["a"])]}, cancel_event = stop)
    finally:
        unload_intent.clear()
    (stored,) = db.list_runs()
    assert stored["status"] == "interrupted"
    assert "the model was unloaded" in report and "stopped by the user" not in report
    # The eject may land before "a" starts on a busy runner; "b" never runs either way.
    assert "2/2" not in report and "b" not in fake.keys()


def test_a_stop_with_no_unload_is_still_the_users():
    from core.inference import unload_intent

    unload_intent.clear()
    stop = threading.Event()
    threading.Timer(0.2, stop.set).start()
    sup = run(plan(task("a")), FakeAgents(seconds = 5), cancel_event = stop)
    assert not sup.model_gone and sup.by_user and "stopped by the user" in sup.report()


def test_a_closed_chat_page_interrupts_a_foreground_plan(monkeypatch):
    """On a real run (QA B-025) leaving the page of a chat with browser use on cancelled the plan it
    ran as "stopped by the user"; nobody had pressed Stop."""
    from core.inference import unload_intent

    unload_intent.clear()
    monkeypatch.setattr(supervisor, "CLIENT_LEFT_GRACE_S", 0.2)
    stop = threading.Event()
    fake = FakeAgents(seconds = 5)
    monkeypatch.setattr(agents, "run_agent", fake)

    def page_closed():
        stop.ganjalf_client_gone = True  # what the disconnect watcher does
        stop.set()

    threading.Timer(0.2, page_closed).start()
    report = call({"goal": "g", "tasks": [task("a"), task("b", ["a"])]}, cancel_event = stop)
    (stored,) = db.list_runs()
    assert stored["status"] == "interrupted"
    assert "the chat that ran the plan was closed" in report and "stopped by the user" not in report


def test_a_stop_pressed_as_the_page_closes_is_still_the_users(monkeypatch):
    """The browser aborts the stream and posts the Stop together: the Stop wins."""
    monkeypatch.setattr(supervisor, "CLIENT_LEFT_GRACE_S", 1.0)
    stop = threading.Event()

    def stop_pressed():
        stop.ganjalf_client_gone = True
        stop.set()
        time.sleep(0.1)
        stop.ganjalf_stop_requested = True  # POST /inference/cancel arrives a moment later

    threading.Timer(0.2, stop_pressed).start()
    sup = run(plan(task("a")), FakeAgents(seconds = 5), cancel_event = stop)
    assert sup.by_user and not sup.client_gone and "stopped by the user" in sup.report()


def test_the_cancel_routes_tag_what_ended_the_request():
    import routes.inference as inference

    gone, stopped = threading.Event(), threading.Event()
    inference.mark_client_gone(gone)
    inference.mark_stop_requested(stopped)
    assert gone.ganjalf_client_gone and stopped.ganjalf_stop_requested


def test_the_unload_note_expires():
    from core.inference import unload_intent

    unload_intent.mark()
    assert unload_intent.recent() and not unload_intent.recent(window_s = -1)
    unload_intent.clear()
    assert not unload_intent.recent()


def test_a_free_task_that_waits_for_another_writing_its_files_says_why_once():
    """On a real run nothing said why one of two independent tasks waited with a slot free."""
    writer = "general-purpose"
    said = []
    fake = FakeAgents(seconds = 0.15)
    sup = Supervisor(
        "the goal",
        plan(
            task("presta", agent = writer, files = ["cli.py", "tests/test_cli.py"]),
            task("restituisci", agent = writer, files = ["cli.py"]),
        ),
        session_id = "s",
        run_one = fake,
        parallel = 2,
        emit = said.append,
    )
    sup.run_tasks()
    held = [line for line in said if "waits for" in line]
    assert fake.most == 1
    assert held == ["[plan] restituisci waits for presta: they write the same files (cli.py)\n"]


@pytest.mark.parametrize("seen,completed", [(False, False), (True, True)])
def test_visual_specialist_needs_evidence_and_never_falls_back(seen, completed):
    sheet = "qc/frames/review-1.jpg"
    node = supervisor.Node("review", "creative-qc", f"Inspect {sheet}", read_only = True)
    calls = []

    def fake(arguments, *, record, **kwargs):
        calls.append(arguments["agent"])
        record.status, record.report = "completed", "RESULT: done"
        if seen:
            record.viewed_images.add(sheet)
        return "RESULT: done"

    sup = run([node], fake)
    assert (node.status == "completed") == completed
    assert calls == ["creative-qc"]
    if completed:
        assert node.history[-1]["evidence"]["viewedImages"] == [sheet]
    else:
        assert "contact sheet" in node.error


def test_specialists_that_change_one_scene_at_a_time_work_side_by_side(monkeypatch):
    """Real specialists without a list of files never ran together: each counted as a writer of
    everything. A general agent beside them still waits."""
    from core.creative.pipeline import specialists
    from core.plugins.agents import BUILT_IN_AGENTS

    team = {a["id"]: a for a in (*specialists.SPECIALISTS, *BUILT_IN_AGENTS)}
    assert [supervisor.is_stepwise(team[i]) for i in ("creative-graphics", "creative-voice")] == [
        True,
        True,
    ]
    assert supervisor.is_stepwise(team["creative-editor"])
    assert not supervisor.is_stepwise(team["creative-qc"])
    assert not supervisor.is_stepwise(team["general-purpose"])
    fits = supervisor.Supervisor._fits
    voice = supervisor.Node(key = "v", agent = "creative-voice", task = "t", stepwise = True)
    cut = supervisor.Node(key = "c", agent = "creative-editor", task = "t", stepwise = True)
    anyone = supervisor.Node(key = "g", agent = "general-purpose", task = "t")
    assert (
        fits(None, voice, [cut]) and not fits(None, anyone, [cut]) and not fits(None, cut, [anyone])
    )


def test_the_chat_of_a_creative_project_is_offered_its_specialists(monkeypatch, tmp_path):
    """Asked for "one task per specialist", the model found only the general agents in the list. Naming
    them asks no application what it can do: that could take long."""
    from types import SimpleNamespace
    from core.creative.apps import service
    from core.creative.pipeline import specialists
    from routes import inference

    monkeypatch.setattr(tools, "_get_workdir", lambda _s: str(tmp_path))
    monkeypatch.setattr(service, "offered", lambda workdir: workdir == str(tmp_path))
    monkeypatch.setattr(specialists, "capabilities_text", lambda _w: pytest.fail("asked the apps"))
    monkeypatch.setattr(
        inference,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(is_loaded = True, context_length = 0),
    )
    offered = inference._plugin_agent_tool(SimpleNamespace(session_id = "s"))["function"]
    names = offered["parameters"]["properties"]["agent"]["enum"]
    assert {"creative-graphics", "creative-editor", "creative-voice"} <= set(names)
    assert "creative-voice: " in offered["description"]
    assert inference._supervisor_tool(SimpleNamespace(session_id = "s")) is not None
    monkeypatch.setattr(service, "offered", lambda workdir: False)
    offered = inference._plugin_agent_tool(SimpleNamespace(session_id = "s"))["function"]
    assert not any(
        n.startswith("creative-") for n in offered["parameters"]["properties"]["agent"]["enum"]
    )
