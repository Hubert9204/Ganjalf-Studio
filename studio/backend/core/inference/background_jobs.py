"""Ganjalf: background terminal jobs owned by the backend, like Claude Code's background shells.

A sandboxed terminal call cannot leave a process behind: bubblewrap runs it in its own PID
namespace with --die-with-parent, so `cmd &` or `nohup cmd &` dies when the call returns. A
background job instead runs the ordinary terminal path (same sandbox, blocklist, approval and
limits) on a worker thread with its own cancel event and a long timeout, and keeps its output in
memory. The model starts it with ``terminal`` + ``run_in_background``, reads new output with
``terminal_output`` and stops it with ``terminal_kill``. A chat's Stop does not end it (as in
Claude Code); ``terminal_kill``, the timeout or the server's exit do.

Each job also has a row in the account's database (storage/agent_work_db.py) with its state, exit
code and the end of its output, so after a restart the model and the user can still read how it
went. A job of a stopped server is reported as interrupted: its command is never run again by itself.
"""

from __future__ import annotations

import contextvars
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 4 * 3600
MAX_JOBS_PER_SESSION = 6
MAX_BUFFER_CHARS = 2_000_000
READ_CHARS = 12_000
START_WAIT_S = 3.0
MAX_WAIT_S = 30.0
# How often a running job's new output is written to the database.
FLUSH_INTERVAL_S = 5.0
SHUTDOWN_WAIT_S = 5.0
INTERRUPTED_SHOWN_MS = 24 * 3600 * 1000

_lock = threading.Lock()
_last_number = 0
_jobs: dict[str, "Job"] = {}
_flusher: Optional[threading.Thread] = None
# The job whose thread is running, so the terminal can tell it which process it started.
_running_job: contextvars.ContextVar[Optional["Job"]] = contextvars.ContextVar(
    "ganjalf_background_job", default = None
)


def background_timeout() -> int:
    """GANJALF_BACKGROUND_TIMEOUT seconds (default 4 h)."""
    try:
        return max(60, int(os.environ.get("GANJALF_BACKGROUND_TIMEOUT", DEFAULT_TIMEOUT_S)))
    except ValueError:
        return DEFAULT_TIMEOUT_S


def _account() -> str:
    try:
        from utils.account_context import current_account_id
        return current_account_id() or ""
    except Exception:
        return ""


_URL_RE = re.compile(r"https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1?\])(?::\d+)?[^\s'\"]*")


@dataclass
class Job:
    id: str
    session: str
    command: str
    account: str = ""
    started: float = field(default_factory = time.monotonic)
    cancel: threading.Event = field(default_factory = threading.Event)
    buffer: list = field(default_factory = list)
    size: int = 0
    dropped: int = 0
    read_at: int = 0  # absolute char offset already returned to the model
    result: Optional[str] = None
    thread: Optional[threading.Thread] = None
    changed: threading.Condition = field(default_factory = threading.Condition)
    owner: Any = None  # the AccountContext its database rows belong to
    stored: bool = False
    flushed: int = 0  # output size at the last write to the database
    server_stopping: bool = False

    @property
    def running(self) -> bool:
        return self.result is None

    @property
    def number(self) -> int:
        return int(self.id[2:])

    def store(self, **changes) -> None:
        """Write to the job's database row, as its account; a storage problem never reaches the job."""
        if not self.stored:
            return
        from storage import agent_work_db as db
        from utils.account_context import run_as

        try:
            run_as(self.owner, db.update_job, self.number, **changes)
        except Exception:  # noqa: BLE001 -- the job goes on from memory
            logger.warning("could not store background job %s", self.id, exc_info = True)

    def flush(self) -> None:
        """Store output that arrived since the last write."""
        if not self.stored:
            return
        from storage.agent_work_db import MAX_JOB_OUTPUT_CHARS

        with self.changed:
            size = self.size
            if size == self.flushed:
                return
            self.flushed = size
            tail = _last_chars(self.buffer, MAX_JOB_OUTPUT_CHARS)
        self.store(output = tail, output_chars = size)

    def append(self, line: str) -> None:
        with self.changed:
            self.buffer.append(line)
            self.size += len(line)
            while self.size - self.dropped > MAX_BUFFER_CHARS and self.buffer:
                gone = self.buffer.pop(0)
                self.dropped += len(gone)
            self.changed.notify_all()

    def text_since(self, offset: int) -> tuple[str, int, int]:
        """(text, new offset, chars lost before it) from an absolute offset."""
        with self.changed:
            whole = "".join(self.buffer)
            start = max(offset, self.dropped)
            return whole[start - self.dropped :], self.size, start - offset


def _last_chars(lines: list, limit: int) -> str:
    """The end of the buffer without joining all of it."""
    kept: list[str] = []
    size = 0
    for line in reversed(lines):
        kept.append(line)
        size += len(line)
        if size >= limit:
            break
    return "".join(reversed(kept))[-limit:]


def note_pid(pid: Optional[int]) -> None:
    """The terminal started this process; recorded for the job running on this thread, if any."""
    job = _running_job.get()
    if job is not None and pid:
        job.store(pid = pid)


# After the output, where the terminal writes it; a job that printed something had it past the start.
_TIMED_OUT_RE = re.compile(r"(?:^|\n)Execution timed out after \d+ seconds\.")


def _timed_out(text: str) -> bool:
    return _TIMED_OUT_RE.search(text[-20_000:]) is not None


def outcome_of(result: str) -> tuple[str, Optional[int]]:
    """(state, exit code) from the terminal's reply."""
    text = (result or "").lstrip()
    match = re.match(r"Exit code (-?\d+)", text)
    if match:
        return "failed", int(match.group(1))
    if text.startswith("Execution cancelled"):
        return "cancelled", None
    if _timed_out(text):
        return "timed_out", None
    if text.startswith(("Execution error", "Blocked", "Error", "No command")):
        return "failed", None
    return "completed", 0


def _next_number(scope) -> tuple[int, bool]:
    """A job number no earlier job of this account had, and whether the job is to be stored."""
    from storage import agent_work_db as db

    stored, used = False, 0
    try:
        stored = db.storable(scope)
        # Also for a job that is not stored: its id must not be one an old message names.
        used = db.last_job_seq() if db.enabled() else 0
    except Exception:  # noqa: BLE001 -- a job runs without its record
        logger.warning("background job storage is unavailable", exc_info = True)
        stored = False
    return max(_last_number, used) + 1, stored


def _start_flusher() -> None:
    """One thread writes every running job's new output; it ends with the last job."""
    global _flusher

    def loop() -> None:
        global _flusher
        while True:
            time.sleep(FLUSH_INTERVAL_S)
            with _lock:
                live = [job for job in _jobs.values() if job.running and job.stored]
                if not live:
                    _flusher = None
                    return
            for job in live:
                job.flush()

    with _lock:
        if _flusher is not None and _flusher.is_alive():
            return
        _flusher = threading.Thread(target = loop, name = "ganjalf-job-output", daemon = True)
        _flusher.start()


def _key(session_id: Optional[str]) -> str:
    # The account is part of the key: one account never sees or stops another's jobs.
    return f"{_account()}\x00{session_id or '_'}"


def is_running(job_id: str) -> bool:
    with _lock:
        job = _jobs.get(job_id)
    return bool(job and job.running)


def start(
    command: str,
    session_id: Optional[str],
    run: Callable[[threading.Event, Callable[[str], None], int], str],
) -> str:
    """Start ``run(cancel_event, output_callback, timeout)`` in the background; returns the reply."""
    global _last_number
    from storage import agent_work_db as db
    from utils.account_context import current_account

    session = _key(session_id)
    scope = db.scope_for(session_id)
    with _lock:
        live = [job for job in _jobs.values() if job.session == session and job.running]
        if len(live) >= MAX_JOBS_PER_SESSION:
            return (
                f"Error: {len(live)} background jobs are already running "
                f"({', '.join(job.id for job in live)}). Stop one with terminal_kill first."
            )
        _last_number, stored = _next_number(scope)
        job = Job(
            id = f"bg{_last_number}",
            session = session,
            command = command,
            account = _account(),
            owner = current_account(),
        )
        if stored:
            try:
                db.add_job(job.number, scope, command)
                job.stored = True
            except Exception:  # noqa: BLE001 -- a job runs without its record
                logger.warning("could not store background job %s", job.id, exc_info = True)
        _jobs[job.id] = job
    timeout = background_timeout()
    context = contextvars.copy_context()

    def work() -> None:
        job.store(status = "running")
        try:
            context.run(_running_job.set, job)
            outcome = context.run(run, job.cancel, job.append, timeout)
        except BaseException as exc:  # reported through terminal_output
            outcome = f"Execution error: {exc}"
        _store_end(job, outcome if isinstance(outcome, str) else str(outcome))
        with job.changed:
            job.result = outcome if isinstance(outcome, str) else str(outcome)
            job.changed.notify_all()

    job.thread = threading.Thread(target = work, name = f"ganjalf-{job.id}", daemon = True)
    job.thread.start()
    if job.stored:
        _start_flusher()
    # Long enough to catch a dev server's address or an immediate failure.
    with job.changed:
        job.changed.wait_for(lambda: not job.running, timeout = START_WAIT_S)
    job.flush()
    text, job.read_at, _ = job.text_since(0)
    head = (
        f"Started background job {job.id}: {command}\n"
        "It keeps running after this call (a chat Stop does not end it). Read its new output with "
        f'terminal_output id="{job.id}", stop it with terminal_kill id="{job.id}".'
    )
    if not job.running:
        head = f"Background job {job.id} already ended: {command}\n{_ended(job)}"
        # A job can finish during the start wait. The tool card and duplicate ledger must see a
        # failed end as an error, not mistake the successful launch for successful work.
        if outcome_of(job.result or "")[0] != "completed":
            head = "Error: " + head
    return head + (f"\n\nOutput so far:\n{_tail(text)}" if text.strip() else "\n\n(no output yet)")


def _store_end(job: Job, result: str) -> None:
    if not job.stored:
        return
    status, code = outcome_of(result)
    detail = _ended_status(result)
    if job.server_stopping and status == "cancelled":
        status, detail = "interrupted", "The server was stopped while it ran."
    job.flush()
    # An agent job's report is its output; a terminal's reply repeats it, so only the head is kept.
    job.store(status = status, exit_code = code, detail = detail)


def _tail(text: str, limit: int = READ_CHARS) -> str:
    if len(text) <= limit:
        return text
    return f"... ({len(text) - limit} earlier chars not shown)\n" + text[-limit:]


def _ended(job: Job) -> str:
    return f"Status: ended ({_ended_status(job.result)})."


def _ended_status(result: Optional[str]) -> str:
    result = (result or "").lstrip()
    first = result.splitlines()[0][:300] if result else ""
    if result.startswith("Exit code"):
        status = result.split(":", 1)[0]
    elif result.startswith("Execution cancelled"):
        status = "stopped"
    elif _timed_out(result):
        status = "timed out"
    elif result.startswith(("Execution error", "Blocked", "Error", "No command")):
        status = first
    else:
        status = "exit code 0"
    return status


def _stored_job(wanted: str, session_id: Optional[str]) -> Optional[dict]:
    """A job this server does not have in memory: one from before a restart, or long ended."""
    from storage import agent_work_db as db

    match = re.fullmatch(r"bg(\d{1,15})", wanted)
    if not match or not db.enabled():
        return None
    try:
        return db.get_job(int(match.group(1)), db.scope_for(session_id).session_id)
    except Exception:  # noqa: BLE001 -- then it is simply not known
        logger.warning("could not read background job %s", wanted, exc_info = True)
        return None


def _stored_status(job: dict) -> str:
    if job["status"] == "interrupted":
        return (
            f"Status: interrupted. {job['detail'] or 'The server stopped while it ran.'} It was not "
            "restarted: start it again only if it is still needed."
        )
    return f"Status: ended ({job['detail'] or job['status']})."


def _stored_output(job: dict) -> str:
    """Everything that is left of it: the reading position was in the memory of the server."""
    parts = [f"Background job {job['id']}: {job['command']}", _stored_status(job)]
    text = job["output"] or ""
    earlier = job["outputChars"] - len(text)
    if earlier > 0:
        parts.append(f"({earlier} chars of older output were not kept.)")
    parts.append(f"Last output:\n{_tail(text)}" if text.strip() else "No output was kept.")
    return "\n".join(parts)


def _find(arguments: dict, session_id: Optional[str]) -> "Job | dict | str":
    wanted = str((arguments or {}).get("id") or "").strip()
    session = _key(session_id)
    with _lock:
        mine = [job for job in _jobs.values() if job.session == session]
    if not wanted:
        live = [job for job in mine if job.running]
        if len(live) == 1:
            return live[0]
        listing = ", ".join(
            f"{job.id} ({'running' if job.running else 'ended'}: {job.command[:60]})"
            for job in mine
        )
        return f"Error: pass id. Background jobs in this chat: {listing or 'none'}."
    for job in mine:
        if job.id == wanted:
            return job
    stored = _stored_job(wanted, session_id)
    if stored is not None:
        return stored
    listing = ", ".join(job.id for job in mine)
    return f"Error: no background job {wanted!r} in this chat (jobs: {listing or 'none'})."


def output(arguments: dict, session_id: Optional[str]) -> str:
    job = _find(arguments, session_id)
    if isinstance(job, str):
        return job
    if isinstance(job, dict):
        return _stored_output(job)
    try:
        wait = min(MAX_WAIT_S, max(0.0, float((arguments or {}).get("wait_seconds") or 0)))
    except (TypeError, ValueError):
        wait = 0.0
    if wait:
        deadline = time.monotonic() + wait
        with job.changed:
            job.changed.wait_for(
                lambda: not job.running or job.size > job.read_at,
                timeout = max(0.0, deadline - time.monotonic()),
            )
    text, job.read_at, lost = job.text_since(job.read_at)
    elapsed = int(time.monotonic() - job.started)
    status = f"Status: running for {elapsed} s." if job.running else _ended(job)
    parts = [f"Background job {job.id}: {job.command}", status]
    if lost:
        parts.append(f"({lost} chars of older output were dropped from the buffer.)")
    parts.append(f"New output:\n{_tail(text)}" if text.strip() else "No new output.")
    return "\n".join(parts)


def kill(arguments: dict, session_id: Optional[str]) -> str:
    job = _find(arguments, session_id)
    if isinstance(job, str):
        return job
    if isinstance(job, dict):
        return f"Background job {job['id']} is not running. {_stored_status(job)}"
    if not job.running:
        return f"Background job {job.id} had already ended. {_ended(job)}"
    job.cancel.set()
    if job.thread is not None:
        job.thread.join(timeout = 10)
    return (
        f"Stopped background job {job.id}: {job.command}"
        if not job.running
        else f"Asked background job {job.id} to stop; it is still shutting down."
    )


def list_jobs(session_id: Optional[str]) -> list[dict]:
    session = _key(session_id)
    with _lock:
        return [
            {"id": job.id, "command": job.command, "running": job.running}
            for job in _jobs.values()
            if job.session == session
        ]


def addresses(job: Job) -> list[str]:
    """Local addresses a dev server printed (0.0.0.0 shown as localhost), first seen first."""
    with job.changed:
        text = "".join(job.buffer)[-200_000:]
    found: list[str] = []
    for match in _URL_RE.findall(text):
        url = match.rstrip(".,;)").replace("0.0.0.0", "localhost").replace("127.0.0.1", "localhost")
        if url not in found:
            found.append(url)
    return found[:4]


def account_jobs() -> list[dict]:
    """The current account's jobs, newest first, for the chat's job panel."""
    account = _account()
    with _lock:
        mine = [job for job in _jobs.values() if job.account == account]
    now = time.monotonic()
    return [
        {
            "id": job.id,
            "command": job.command,
            "running": job.running,
            "seconds": int(now - job.started),
            "addresses": addresses(job),
            "status": "running"
            if job.running
            else _ended(job).removeprefix("Status: ").rstrip("."),
        }
        for job in sorted(mine, key = lambda item: -item.started)
    ] + interrupted_jobs(known = {job.id for job in mine})


def stop_for_account(job_id: str) -> Optional[str]:
    """Stop one of the current account's jobs from the panel; None when it is not theirs."""
    account = _account()
    with _lock:
        job = _jobs.get(job_id)
    if job is None or job.account != account:
        return None
    return _stop(job)


def stop_account(account_id: str) -> int:
    """Stop every running job of one account, for the owner; how many there were."""
    with _lock:
        mine = [job for job in _jobs.values() if job.account == account_id and job.running]
    for job in mine:
        job.cancel.set()
    deadline = time.monotonic() + 10
    for job in mine:
        if job.thread is not None:
            job.thread.join(timeout = max(0.0, deadline - time.monotonic()))
    return len(mine)


def _stop(job: Job) -> str:
    if not job.running:
        return f"Background job {job.id} had already ended."
    job.cancel.set()
    if job.thread is not None:
        job.thread.join(timeout = 10)
    return f"Stopped background job {job.id}."


def forget_ended(max_age_s: float = 3600) -> None:
    """Drop jobs that ended long ago so the registry does not grow forever."""
    with _lock:
        for key in [
            k
            for k, job in _jobs.items()
            if not job.running and time.monotonic() - job.started > max_age_s
        ]:
            _jobs.pop(key, None)


def stop_all(wait: float = 0.0) -> int:
    """Server shutdown: end every job, recorded as interrupted; returns how many were running."""
    with _lock:
        jobs = [job for job in _jobs.values() if job.running]
    for job in jobs:
        job.server_stopping = True
        job.cancel.set()
    deadline = time.monotonic() + wait
    for job in jobs:
        if job.thread is not None:
            job.thread.join(timeout = max(0.0, deadline - time.monotonic()))
    return len(jobs)


def server_stopping() -> bool:
    """The job on this thread is being ended by the server's shutdown, not by the user."""
    job = _running_job.get()
    return job is not None and job.server_stopping


def forget_all_for_tests() -> None:
    """The memory a restarted server starts with."""
    global _last_number
    with _lock:
        _jobs.clear()
        _last_number = 0


def interrupted_jobs(known: "set[str] | frozenset[str]" = frozenset()) -> list[dict]:
    """The account's jobs a stopped server left behind in the last day, for the job panel."""
    from storage import agent_work_db as db

    if not db.enabled():
        return []
    try:
        stored = db.list_jobs()
    except Exception:  # noqa: BLE001 -- the panel still shows what runs
        logger.warning("could not read stored background jobs", exc_info = True)
        return []
    now = db.now_ms()
    return [
        {
            "id": job["id"],
            "command": job["command"],
            "running": False,
            "seconds": max(0, (now - (job["startedAt"] or job["createdAt"])) // 1000),
            "addresses": [],
            "status": "interrupted",
            "detail": job["detail"],
        }
        for job in stored
        if job["status"] == "interrupted"
        and job["id"] not in known
        and now - (job["finishedAt"] or 0) < INTERRUPTED_SHOWN_MS
    ]


TERMINAL_OUTPUT_TOOL = {
    "type": "function",
    "function": {
        "name": "terminal_output",
        "description": (
            "Read the new output of a background job started with terminal run_in_background "
            "(a dev server, a watcher, a long build) and whether it is still running. Each call "
            "returns only what arrived since the last one."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Job id, e.g. bg1."},
                "wait_seconds": {
                    "type": "number",
                    "description": f"Wait up to this long (max {MAX_WAIT_S:g}) for new output or the end.",
                },
            },
            "required": ["id"],
        },
    },
}

TERMINAL_KILL_TOOL = {
    "type": "function",
    "function": {
        "name": "terminal_kill",
        "description": "Stop a background job started with terminal run_in_background, and everything it started.",
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "string", "description": "Job id, e.g. bg1."}},
            "required": ["id"],
        },
    },
}
