"""Ganjalf: task lists that outlive the server (storage/agent_work_db.py, todo_write)."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from core.inference import agent_tools, file_history, tools
from storage import agent_work_db as db, studio_db
from utils.account_context import AccountContext, run_as

PLAN = [
    {"content": "Read the code", "status": "completed"},
    {"content": "Write the parser", "status": "in_progress", "activeForm": "Writing the parser"},
    {"content": "Run the tests", "status": "pending"},
]
ALICE = AccountContext("acc-alice", "alice")


@pytest.fixture(autouse = True)
def _fresh_server():
    db.forget_server_for_tests()
    agent_tools.forget_todos()
    yield
    agent_tools.forget_todos()
    db.forget_server_for_tests()


def restart():
    """What a new server process starts with: no memory, another identity, the same database."""
    agent_tools.forget_todos()
    db.forget_server_for_tests()


def chat(thread_id, project_id = None):
    with db.connect() as conn:
        if project_id:
            conn.execute(
                "INSERT OR IGNORE INTO chat_projects (id, name, created_at, updated_at)"
                " VALUES (?, 'p', 1, 1)",
                (project_id,),
            )
        conn.execute(
            "INSERT INTO chat_threads (id, title, model_type, model_id, archived, created_at, project_id)"
            " VALUES (?, 't', 'base', 'm', 0, 1, ?)",
            (thread_id, project_id),
        )


def write(
    todos,
    session = "s",
    thread = None,
):
    return tools.execute_tool("todo_write", {"todos": todos}, session_id = session, thread_id = thread)


def test_a_list_survives_a_restart_and_the_step_under_way_is_interrupted_not_done():
    assert write(PLAN).startswith("Task list updated (1/3 done)")
    before = agent_tools.current_todos("s")
    assert len({item["id"] for item in before}) == 3
    restart()
    after = agent_tools.current_todos("s")
    assert [item["id"] for item in after] == [item["id"] for item in before]
    assert [item["status"] for item in after] == ["completed", "blocked", "pending"]
    stored = db.list_tasks(interrupted = True)
    assert [task["content"] for task in stored] == ["Write the parser"]
    assert stored[0]["finishedAt"] is None and "not known how far" in stored[0]["error"]
    assert stored[0]["startedAt"] and stored[0]["updatedAt"] >= stored[0]["createdAt"]


def test_the_model_is_told_once_and_until_it_decides():
    write(PLAN)
    assert agent_tools.interrupted_note("s") == ""
    restart()
    note = agent_tools.interrupted_note("s")
    assert "'Write the parser'" in note and "ask the user" in note
    # Claiming it is done is the model's explicit call, and it is asked whether it checked.
    reply = write([PLAN[0], {**PLAN[1], "status": "completed"}, PLAN[2]])
    assert "The server had stopped while you were working on 'Write the parser'" in reply
    assert agent_tools.interrupted_note("s") == ""
    assert db.list_tasks(interrupted = True) == []


def test_the_note_reaches_the_system_prompt():
    from routes import inference as routes

    write(PLAN)
    restart()
    offered = [tools.TERMINAL_TOOL]
    text = routes._build_tool_action_nudge(tools = offered, model_name = "m", session_id = "s")
    assert "INTERRUPTED WORK" in text
    assert "INTERRUPTED WORK" not in routes._build_tool_action_nudge(
        tools = offered, model_name = "m", session_id = "other"
    )


def test_a_list_left_between_turns_without_a_step_under_way_is_just_there():
    write([PLAN[0], PLAN[2]])
    restart()
    assert [i["status"] for i in agent_tools.current_todos("s")] == ["completed", "pending"]
    assert agent_tools.interrupted_note("s") == ""


def test_sent_blocked_again_it_is_still_the_interruption():
    write(PLAN)
    restart()
    agent_tools.current_todos("s")
    write([PLAN[0], {**PLAN[1], "status": "blocked"}, {**PLAN[2], "status": "in_progress"}])
    assert len(db.list_tasks(interrupted = True)) == 1


@pytest.mark.parametrize(
    "decision,status", [("resume", "pending"), ("cancel", "cancelled"), ("complete", "completed")]
)
def test_the_user_decides_about_an_interrupted_task(decision, status):
    write(PLAN)
    restart()
    (task,) = db.list_tasks(interrupted = True)
    assert db.resolve_interrupted(task["id"], decision)["status"] == status
    with pytest.raises(ValueError, match = "not interrupted"):
        db.resolve_interrupted(task["id"], decision)
    assert db.resolve_interrupted("nope", decision) is None
    with pytest.raises(ValueError, match = "decision"):
        db.resolve_interrupted(task["id"], "run")


def test_a_resumed_step_is_not_taken_up_blindly():
    write(PLAN)
    restart()
    (task,) = db.list_tasks(interrupted = True)
    db.resolve_interrupted(task["id"], "resume")
    agent_tools.forget_todos()
    assert db.list_tasks(interrupted = True) == [] and db.overview()["interruptedTasks"] == 0
    note = agent_tools.interrupted_note("s")
    assert "The user wants it resumed" in note and "look at what is already there" in note
    write([PLAN[0], {**PLAN[1], "status": "in_progress"}, PLAN[2]])
    assert agent_tools.interrupted_note("s") == ""


def test_ids_follow_an_item_through_rewording_reordering_and_removal():
    write(PLAN)
    first = {item["content"]: item["id"] for item in agent_tools.current_todos("s")}
    write([PLAN[0], {**PLAN[1], "content": "Write the new parser", "status": "completed"}, PLAN[2]])
    reworded = agent_tools.current_todos("s")
    assert reworded[1]["id"] == first["Write the parser"]
    write([{**PLAN[2], "status": "in_progress"}, PLAN[0]])
    moved = {item["content"]: item["id"] for item in agent_tools.current_todos("s")}
    assert moved == {k: first[k] for k in ("Run the tests", "Read the code")}
    # What was dropped unfinished is cancelled, never completed.
    write([{"content": "Something else", "status": "pending"}])
    with db.connect() as conn:
        rows = dict(conn.execute("SELECT content, status FROM agent_tasks").fetchall())
    assert rows["Run the tests"] == "cancelled" and rows["Read the code"] == "completed"


def test_blocked_cancelled_dependencies_and_errors_are_kept():
    reply = write(
        [
            {"content": "Get the key", "status": "blocked", "error": "needs the user's account"},
            {"content": "Deploy", "status": "cancelled", "depends_on": [1, 2, "x"]},
        ]
    )
    assert "[!] Get the key" in reply and "[-] Deploy" in reply and "is blocked" in reply
    key, deploy = db.list_tasks()
    assert key["error"] == "needs the user's account"
    assert deploy["dependsOn"] == [key["id"]] and deploy["finishedAt"]


def test_two_chats_of_one_project_have_a_list_each():
    chat("t1", "p1")
    chat("t2", "p1")
    write(PLAN, "project-p1", "t1")
    reply = write(PLAN, "project-p1", "t2")
    assert reply.startswith("Task list updated"), "the other chat's list is not this chat's"
    write([{"content": "Mine", "status": "pending"}], "project-p1", "t2")
    restart()
    assert len(agent_tools.current_todos("project-p1", "t1")) == 3
    assert {task["projectId"] for task in db.list_tasks(project_id = "p1")} == {"p1"}
    assert [task["content"] for task in db.list_tasks(thread_id = "t2")] == ["Mine"]


def test_accounts_never_see_each_others_lists():
    write(PLAN)
    assert run_as(ALICE, agent_tools.current_todos, "s") == []
    run_as(ALICE, agent_tools.todo_write, {"todos": [PLAN[2]]}, "s")
    restart()
    (theirs,) = run_as(ALICE, db.list_tasks)
    mine = db.list_tasks()
    assert len(mine) == 3 and theirs["id"] not in {task["id"] for task in mine}
    assert run_as(ALICE, db.resolve_interrupted, mine[1]["id"], "cancel") is None


def test_a_temporary_chat_leaves_nothing_on_disk():
    write(PLAN, "temp-1", "temp-1")
    assert len(agent_tools.current_todos("temp-1", "temp-1")) == 3
    assert db.list_tasks() == []
    # Named by the request instead of the call, as for a sub-agent.
    token = file_history._TURN.set(("temp-2", "message"))
    try:
        agent_tools.todo_write({"todos": PLAN}, "temp-2")
    finally:
        file_history._TURN.reset(token)
    assert db.list_tasks() == []


def test_deleting_the_chat_or_the_project_deletes_its_tasks():
    chat("t1")
    chat("t2", "p1")
    write(PLAN, "t1", "t1")
    write(PLAN, "project-p1", "t2")
    studio_db.delete_chat_threads(["t1"])
    assert {task["threadId"] for task in db.list_tasks()} == {"t2"}
    studio_db.delete_chat_project("p1")
    assert db.list_tasks() == []


def test_another_live_server_on_the_same_home_is_left_alone():
    write(PLAN)
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        from utils.process_lifetime import _pid_identity

        alive = f"{sleeper.pid}|{_pid_identity(sleeper.pid)}|aaaa"
        with db.connect() as conn:
            conn.execute(
                "UPDATE agent_tasks SET server_id = ? WHERE status = 'in_progress'", (alive,)
            )
        restart()
        assert db.list_tasks(interrupted = True) == []
        # Its pid now belongs to another process: that is not the server that was working.
        recycled = f"{sleeper.pid}|1|aaaa"
        with db.connect() as conn:
            conn.execute(
                "UPDATE agent_tasks SET server_id = ? WHERE status = 'in_progress'", (recycled,)
            )
        restart()
        assert len(db.list_tasks(interrupted = True)) == 1
    finally:
        sleeper.kill()
        sleeper.wait()


def test_a_real_kill_of_the_server_process(tmp_path):
    """No simulation: a process writes the list and is killed with no chance to clean up."""
    code = (
        "import os, signal\n"
        "from core.inference import agent_tools\n"
        f"agent_tools.todo_write({{'todos': {PLAN!r}}}, 's')\n"
        "print('stored', flush = True)\n"
        "os.kill(os.getpid(), getattr(signal, 'SIGKILL', signal.SIGTERM))\n"
    )
    backend = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd = backend,
        env = {**os.environ, "PYTHONPATH": backend},
        capture_output = True,
        text = True,
        timeout = 120,
    )
    assert "stored" in done.stdout, done.stderr
    assert [i["status"] for i in agent_tools.current_todos("s")] == [
        "completed",
        "blocked",
        "pending",
    ]


def test_a_broken_database_never_stops_the_agent(monkeypatch):
    def broken(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(db, "connect", broken)
    assert write(PLAN).startswith("Task list updated")
    assert len(agent_tools.current_todos("s")) == 3
    assert agent_tools.interrupted_note("s") == ""


def test_persistence_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("GANJALF_AGENT_PERSISTENCE", "0")
    assert write(PLAN).startswith("Task list updated")
    assert len(agent_tools.current_todos("s")) == 3
    monkeypatch.delenv("GANJALF_AGENT_PERSISTENCE")
    assert db.list_tasks() == []


def test_credentials_are_masked_on_disk():
    secret = "sk-ant-REDACTED"
    write([{"content": f"Use password={secret} for the API", "status": "pending"}])
    (task,) = db.list_tasks()
    assert secret not in task["content"]


def test_concurrent_writers_keep_one_consistent_list():
    errors = []

    def worker(index):
        try:
            for step in range(5):
                write([{"content": f"{index}-{step}", "status": "in_progress"}], f"s{index % 2}")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target = worker, args = (i,)) for i in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert len(db.list_tasks()) == 2


def test_an_older_database_gains_the_tables():
    with db.connect() as conn:
        for name in ("agent_work_thread_deleted", "agent_work_project_deleted"):
            conn.execute(f"DROP TRIGGER {name}")
        conn.execute("DROP TABLE agent_tasks")
    studio_db.reset_schema_state_for_tests()
    restart()
    assert write(PLAN).startswith("Task list updated")
    assert len(db.list_tasks()) == 3


# The fake llama-server of the other tests is a file beside this one.
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))


def _turn(
    monkeypatch,
    streams,
    thread = "t1",
):
    from test_llama_cpp_tool_loop import _backend_and_payloads

    backend, payloads = _backend_and_payloads(monkeypatch, streams)
    offered = [
        {"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
        for n in ("read_file", "todo_write")
    ]
    real = tools.execute_tool

    def execute(name, arguments, *args, **kwargs):
        if name == "todo_write":
            return real(name, arguments, session_id = "s", thread_id = thread)
        return "the parser is there"

    monkeypatch.setattr("core.inference.llama_cpp.execute_tool", execute, raising = False)
    monkeypatch.setattr("core.inference.tools.execute_tool", execute)
    events = list(
        backend.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": "Go on."}],
            tools = offered,
            max_tool_iterations = 10,
            permission_mode = "off",
            session_id = "s",
            thread_id = thread,
        )
    )
    asked = [
        message
        for message in payloads[-1]["messages"]
        if message["role"] == "user" and "still marks as interrupted" in str(message["content"])
    ]
    return events, payloads, asked


def test_work_finished_later_is_not_left_interrupted_on_the_page(monkeypatch):
    from test_llama_cpp_tool_loop import _done, _finish, _sse, _structured_tool_call

    chat("t1")
    write(PLAN, thread = "t1")
    restart()
    finished = [{**item, "status": "completed"} for item in PLAN]
    look = _structured_tool_call("read_file", {"path": "parser.py"}, "c1")
    said = [_sse({"content": "The parser is finished."}), _finish("stop"), _done()]
    lists = _structured_tool_call("todo_write", {"todos": finished}, "c2")
    _events, payloads, asked = _turn(
        monkeypatch, [look, said, lists, [_sse({"content": "."}), _done()]]
    )
    assert len(asked) == 1 and "'Write the parser'" in asked[0]["content"] and len(payloads) == 4
    assert db.list_tasks(interrupted = True) == []


def test_the_list_is_asked_for_once_and_never_changed_for_the_model(monkeypatch):
    from test_llama_cpp_tool_loop import _done, _finish, _sse, _structured_tool_call

    chat("t1")
    write(PLAN, thread = "t1")
    restart()
    look = _structured_tool_call("read_file", {"path": "parser.py"}, "c1")
    said = [_sse({"content": "I only looked."}), _finish("stop"), _done()]
    _events, payloads, asked = _turn(monkeypatch, [look, said, said])
    assert len(asked) == 1 and len(payloads) == 3
    assert [task["content"] for task in db.list_tasks(interrupted = True)] == ["Write the parser"]


def test_a_question_that_needed_no_tool_is_not_followed_by_the_list(monkeypatch):
    from test_llama_cpp_tool_loop import _done, _finish, _sse

    chat("t1")
    write(PLAN, thread = "t1")
    restart()
    _events, payloads, asked = _turn(
        monkeypatch, [[_sse({"content": "Four."}), _finish("stop"), _done()]]
    )
    assert asked == [] and len(payloads) == 1
