# SPDX-License-Identifier: AGPL-3.0-only

"""The last part of the disk is the owner's: a guest cannot fill it, and the owner is never limited."""

import io
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core import guest_space
from core.inference import background_jobs, tools
from state import active_generations
from utils.account_context import OWNER, AccountContext, bind_account, reset_account

ALICE = AccountContext("a" * 32, "alice", "user")
GB = 1024**3


@pytest.fixture(autouse = True)
def disk(monkeypatch):
    """A 1 TB disk whose free space the test sets."""
    state = SimpleNamespace(free = 500 * GB)
    monkeypatch.delenv("GANJALF_GUEST_RESERVE_GB", raising = False)
    monkeypatch.setattr(
        guest_space.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(total = 1000 * GB, used = 0, free = state.free),
    )
    monkeypatch.setattr(guest_space, "_EVERY_S", 0.05)
    yield state
    guest_space._watched.clear()


def as_account(account, call):
    token = bind_account(account)
    try:
        return call()
    finally:
        reset_account(token)


def test_the_reserve_is_ten_gigabytes_or_a_tenth_of_a_small_disk(monkeypatch):
    assert guest_space.reserve(1000 * GB) == 10 * GB
    assert guest_space.reserve(40 * GB) == 4 * GB
    for given, expected in (("25", 25 * GB), ("0", 0), ("-3", 0), ("molto", 10 * GB)):
        monkeypatch.setenv("GANJALF_GUEST_RESERVE_GB", given)
        assert guest_space.reserve(1000 * GB) == expected


def test_a_guest_cannot_add_files_while_space_is_short(disk, tmp_path, monkeypatch):
    from routes import rag

    monkeypatch.setattr(rag, "rag_uploads_root", lambda: tmp_path)

    def upload():
        return rag._persist_upload_stream(io.BytesIO(b"testo"), "a.txt", empty_detail = "vuoto")

    as_account(ALICE, upload)
    before = sorted(tmp_path.iterdir())
    disk.free = 9 * GB
    with pytest.raises(HTTPException) as refused:
        as_account(ALICE, upload)
    assert refused.value.status_code == 507
    assert sorted(tmp_path.iterdir()) == before
    as_account(OWNER, upload)


def test_a_guest_cannot_run_programs_while_space_is_short_but_can_still_read(disk, monkeypatch):
    ran = []
    monkeypatch.setattr(
        tools, "_execute_tool_in_creative", lambda name, *a, **k: ran.append(name) or "fatto"
    )
    disk.free = 9 * GB
    for name in sorted(guest_space.WRITING):
        assert "low on disk space" in as_account(ALICE, lambda: tools.execute_tool(name, {}))
    assert ran == []
    assert as_account(ALICE, lambda: tools.execute_tool("read_file", {})) == "fatto"
    assert as_account(OWNER, lambda: tools.execute_tool("terminal", {})) == "fatto"
    assert guest_space._watched == {}


def test_the_names_of_the_tools_that_write_exist():
    source = " ".join(
        path.read_text(encoding = "utf-8")
        for path in (tools.Path(tools.__file__).parent.parent).rglob("*.py")
        if path.name != "guest_space.py"
    )
    for name in guest_space.WRITING:
        assert f'"{name}"' in source, name


def test_what_a_guest_runs_is_stopped_when_space_runs_out_and_the_owners_goes_on(disk):
    def program(cancel, append, timeout):
        append("scrivo\n")
        cancel.wait(20)
        return "Execution cancelled."

    def start():
        return background_jobs.start("dd", "spazio", program)

    hers, his = threading.Event(), threading.Event()
    with (
        active_generations.ActiveGeneration(hers, account_id = ALICE.account_id),
        active_generations.ActiveGeneration(his, account_id = OWNER.account_id),
    ):
        as_account(ALICE, start)
        as_account(OWNER, start)
        assert as_account(ALICE, lambda: guest_space.before_tool("terminal")) is None
        assert as_account(OWNER, lambda: guest_space.before_tool("terminal")) is None
        time.sleep(0.3)
        assert not hers.is_set(), "stopped with plenty of space"
        disk.free = 9 * GB
        assert hers.wait(5)
        deadline = time.monotonic() + 5
        while running(ALICE) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not running(ALICE)
        assert running(OWNER) and not his.is_set()
    background_jobs.stop_account(OWNER.account_id)


def running(account):
    return [
        job
        for job in background_jobs._jobs.values()
        if job.account == account.account_id and job.running
    ]
