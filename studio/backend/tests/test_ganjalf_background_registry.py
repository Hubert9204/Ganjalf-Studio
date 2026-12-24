"""Ganjalf: the stored record of background jobs, through restarts (background_jobs, agent_work_db)."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from core.inference import background_jobs as jobs, file_history, tools
from storage import agent_work_db as db, studio_db
from utils.account_context import AccountContext, run_as
from utils.process_lifetime import _pid_identity

ALICE = AccountContext("acc-alice", "alice")


@pytest.fixture(autouse = True)
def _fresh_server(monkeypatch):
    monkeypatch.setattr(jobs, "START_WAIT_S", 0.3)
    restart()
    yield
    jobs.stop_all(wait = 5)
    restart()


def restart():
    jobs.forget_all_for_tests()
    db.forget_server_for_tests()


def crash():
    """The server dies: its jobs' threads never get to write how they ended."""
    with jobs._lock:
        live = list(jobs._jobs.values())
    for job in live:
        job.stored = False
        job.cancel.set()
    restart()


def job_id(reply):
    return reply.split("job ", 1)[1].split(":", 1)[0].split(" ", 1)[0]


def server(cancel, append, _timeout):
    append("ready on http://localhost:5173/\n")
    cancel.wait()
    return "Execution cancelled."


def ends_with(result, printed = ""):
    # A job that ends at once is answered as soon as it has. On a loaded machine that can take longer
    # than the short wait the other tests need; the fixture puts it back.
    jobs.START_WAIT_S = 30

    def run(_cancel, append, _timeout):
        if printed:
            append(printed)
        return result

    return run


@pytest.mark.parametrize(
    "result,status,code",
    [
        ("fine", "completed", 0),
        ("Exit code 2:\nboom", "failed", 2),
        ("Exit code -9:\n", "failed", -9),
        ("Execution cancelled.", "cancelled", None),
        ("Execution timed out after 60 seconds.", "timed_out", None),
        ("lots of output\nExecution timed out after 60 seconds.", "timed_out", None),
        ("the request timed out, retrying\nok", "completed", 0),
        ("Blocked command(s) for safety: dd", "failed", None),
    ],
)
def test_how_a_job_ended_is_recorded(result, status, code):
    wanted = job_id(jobs.start("build", "s", ends_with(result, "out\n")))
    row = db.get_job(int(wanted[2:]))
    assert (row["status"], row["exitCode"], row["output"]) == (status, code, "out\n")
    assert row["createdAt"] <= row["startedAt"] <= row["finishedAt"]
    assert row["sessionId"] == "s"


def test_a_timeout_after_output_is_not_reported_as_success():
    """It read only the first 300 characters of a reply that names the timeout at its end."""
    reply = jobs.start(
        "watch", "s", ends_with("x" * 900 + "\nExecution timed out after 9 seconds.")
    )
    assert "ended (timed out)" in reply


def test_after_a_crash_the_job_is_interrupted_readable_and_not_rerun():
    runs = []

    def counted(cancel, append, timeout):
        runs.append(1)
        return server(cancel, append, timeout)

    wanted = job_id(jobs.start("npm run dev", "s", counted))
    assert db.get_job(int(wanted[2:]))["status"] == "running"
    crash()
    out = jobs.output({"id": wanted}, "s")
    assert "Status: interrupted" in out and "ready on http://localhost:5173/" in out
    assert "not restarted" in out and len(runs) == 1
    assert "is not running" in jobs.kill({"id": wanted}, "s")
    assert [job["status"] for job in jobs.interrupted_jobs()] == ["interrupted"]
    assert db.get_job(int(wanted[2:]))["exitCode"] is None


def test_a_clean_shutdown_records_interrupted_and_a_stop_records_cancelled():
    stopped = job_id(jobs.start("a", "s", server))
    jobs.kill({"id": stopped}, "s")
    left = job_id(jobs.start("b", "s", server))
    assert jobs.stop_all(wait = 5) == 1
    assert db.get_job(int(stopped[2:]))["status"] == "cancelled"
    assert db.get_job(int(left[2:]))["status"] == "interrupted"
    restart()
    assert "interrupted. The server was stopped while it ran. It was not" in jobs.output(
        {"id": left}, "s"
    )


def test_ids_are_never_reused():
    """An old message says bg1; after a restart bg1 must not be another command."""
    first = job_id(jobs.start("old", "s", ends_with("fine")))
    restart()
    second = job_id(jobs.start("new", "s", ends_with("fine")))
    assert int(second[2:]) > int(first[2:])
    assert "old" in jobs.output({"id": first}, "s")
    with db.connect() as conn:
        conn.execute("DELETE FROM agent_jobs")
    restart()
    assert int(job_id(jobs.start("third", "s", ends_with("fine")))[2:]) > int(second[2:])


def test_other_chats_and_accounts_cannot_reach_a_stored_job():
    wanted = job_id(jobs.start("secret build", "s", ends_with("fine", "private\n")))
    restart()
    assert jobs.output({"id": wanted}, "other").startswith("Error: no background job")
    assert run_as(ALICE, jobs.output, {"id": wanted}, "s").startswith("Error: no background job")
    assert run_as(ALICE, jobs.kill, {"id": wanted}, "s").startswith("Error: no background job")
    assert run_as(ALICE, db.list_jobs) == []
    # Alice's job has a number of its own in her own database.
    theirs = job_id(run_as(ALICE, jobs.start, "hers", "s", ends_with("fine")))
    assert run_as(ALICE, db.get_job, int(theirs[2:]))["command"] == "hers"
    assert "private" in jobs.output({"id": wanted}, "s")


def test_output_is_bounded_masked_and_written_while_it_runs(monkeypatch):
    monkeypatch.setattr(jobs, "FLUSH_INTERVAL_S", 0.05)
    more = threading.Event()
    secret = "hf_" + "a1B2" * 9

    def noisy(cancel, append, _timeout):
        more.wait(10)
        append(f"HF_TOKEN={secret}\n")
        for index in range(3000):
            append(f"line {index} {'x' * 40}\n")
        cancel.wait()
        return "Execution cancelled."

    number = int(job_id(jobs.start(f"HF_TOKEN={secret} train", "s", noisy))[2:])
    assert secret not in db.get_job(number)["command"]
    more.set()
    deadline = time.monotonic() + 10
    while "line 2999" not in db.get_job(number)["output"] and time.monotonic() < deadline:
        time.sleep(0.05)
    row = db.get_job(number)
    assert row["status"] == "running" and "line 2999" in row["output"]
    assert len(row["output"]) <= db.MAX_JOB_OUTPUT_CHARS < row["outputChars"]
    jobs.kill({"id": f"bg{number}"}, "s")
    with db.connect() as conn:
        assert secret not in repr([tuple(r) for r in conn.execute("SELECT * FROM agent_jobs")])


def test_a_process_that_outlived_the_server_is_named_but_not_adopted_or_killed():
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        wanted = job_id(jobs.start("serve", "s", server))
        with db.connect() as conn:
            conn.execute(
                "UPDATE agent_jobs SET pid = ?, pid_identity = ?",
                (sleeper.pid, _pid_identity(sleeper.pid)),
            )
        crash()
        assert f"pid {sleeper.pid}) is still alive" in jobs.output({"id": wanted}, "s")
        assert "is not running" in jobs.kill({"id": wanted}, "s")
        assert sleeper.poll() is None
    finally:
        sleeper.kill()
        sleeper.wait()


def test_the_terminal_records_the_process_it_started(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(tmp_path))
    reply = tools.execute_tool(
        "terminal", {"command": "echo ready; sleep 30", "run_in_background": True}, session_id = "s"
    )
    if "Execution error" in reply or "Blocked" in reply:
        pytest.skip(f"terminal unavailable here: {reply[:120]}")
    wanted = job_id(reply)
    deadline = time.monotonic() + 10
    while db.get_job(int(wanted[2:]))["pid"] is None and time.monotonic() < deadline:
        time.sleep(0.05)
    row = db.get_job(int(wanted[2:]))
    assert db.process_alive(row["pid"], row["pidIdentity"])
    jobs.kill({"id": wanted}, "s")
    deadline = time.monotonic() + 10
    while db.process_alive(row["pid"], row["pidIdentity"]) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not db.process_alive(row["pid"], row["pidIdentity"])


def test_a_temporary_chats_job_leaves_nothing_on_disk():
    token = file_history._TURN.set(("temp", "message"))
    try:
        wanted = job_id(jobs.start("build", "temp", ends_with("fine", "out\n")))
    finally:
        file_history._TURN.reset(token)
    assert db.list_jobs() == [] and "out" in jobs.output({"id": wanted}, "temp")


def test_jobs_run_without_a_database(monkeypatch):
    def broken(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(db, "connect", broken)
    reply = jobs.start("build", "s", ends_with("Exit code 1:\nno", "no\n"))
    assert "already ended" in reply and "Exit code 1" in reply
    assert jobs.output({"id": "bg999"}, "s").startswith("Error: no background job")


def test_deleting_a_project_keeps_the_record_of_a_running_job():
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO chat_projects (id, name, created_at, updated_at) VALUES ('p1', 'p', 1, 1)"
        )
    ended = job_id(jobs.start("a", "project-p1", ends_with("fine")))
    jobs.START_WAIT_S = 0.3
    live = job_id(jobs.start("b", "project-p1", server))
    studio_db.delete_chat_project("p1")
    assert [job["id"] for job in db.list_jobs()] == [live] != [ended]


def test_old_records_are_pruned(monkeypatch):
    monkeypatch.setattr(db, "MAX_ENDED_JOBS", 3)
    ids = [job_id(jobs.start(f"job {i}", "s", ends_with("fine"))) for i in range(6)]
    jobs.start("last", "s", ends_with("fine"))
    kept = {job["id"] for job in db.list_jobs()}
    assert ids[0] not in kept and ids[-1] in kept and len(kept) <= 4


def test_parallel_starts_get_distinct_ids():
    replies = []

    def begin(index):
        replies.append(jobs.start(f"job {index}", f"s{index}", ends_with("fine")))

    threads = [threading.Thread(target = begin, args = (i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len({job_id(reply) for reply in replies}) == 8
    assert len(db.list_jobs()) == 8


def test_a_stopped_server_whose_process_lingers_no_longer_holds_its_work():
    """Seen live: the old server had stopped, one of its threads had not, and the plan it was running
    stayed "in progress" in the new server."""
    import os
    from utils.process_lifetime import _pid_identity

    parent = os.getppid()  # another process that is alive
    old = f"{parent}|{_pid_identity(parent)}|aaaaaaaa"
    assert db.server_alive(old)
    db._server = (os.getpid(), old)
    db.note_server_stopped()
    db.forget_server_for_tests()
    assert not db.server_alive(old)
    # Another server that runs beside this one keeps its own.
    assert db.server_alive(f"{parent}|{_pid_identity(parent)}|bbbbbbbb")
    assert db.server_alive(db.server_id())
