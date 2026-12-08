# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the agent's durable work over HTTP. Every read is of the caller's own account database."""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict

from auth.authentication import get_current_subject
from core.inference import agent_tools
from storage import agent_work_db as db

router = APIRouter()

Id = Annotated[Optional[str], Query(max_length = 256)]


class TaskDecision(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    decision: Literal["resume", "cancel", "complete"]


@router.get("/tasks")
def list_tasks(
    thread_id: Id = None,
    project_id: Id = None,
    unfinished: bool = False,
    interrupted: bool = False,
    limit: Annotated[int, Query(ge = 1, le = 1000)] = 200,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """The task lists of the account's chats, the most recently worked on first."""
    return {
        "tasks": db.list_tasks(
            thread_id = thread_id,
            project_id = project_id,
            unfinished = unfinished,
            interrupted = interrupted,
            limit = limit,
        )
    }


@router.post("/tasks/{task_id}/decide")
def decide_task(
    task_id: str,
    body: TaskDecision,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """What to do with a task a server stop interrupted. ``resume`` makes it pending again: the agent
    takes it up in the chat, nothing runs from here."""
    try:
        task = db.resolve_interrupted(task_id, body.decision)
    except ValueError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    if task is None:
        raise HTTPException(status_code = 404, detail = "Task not found")
    agent_tools.forget_todos(task["threadId"] or task["sessionId"])
    return task


@router.get("/runs")
def list_runs(
    thread_id: Id = None,
    limit: Annotated[int, Query(ge = 1, le = 100)] = 50,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """Supervisor plans, newest first."""
    return {"runs": db.list_runs(thread_id = thread_id, limit = limit)}


@router.get("/runs/{run_id}")
def get_run(run_id: str, current_subject: str = Depends(get_current_subject)) -> dict:
    """One plan with its tasks, their attempts, the review and the report."""
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code = 404, detail = "Run not found")
    return run


@router.get("/traces")
def list_traces(
    thread_id: Id = None,
    limit: Annotated[int, Query(ge = 1, le = 200)] = 50,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """What can be looked at step by step: chat turns that used tools, and plans. Newest first."""
    return {"traces": db.list_traces(thread_id = thread_id, limit = limit)}


@router.get("/traces/{trace_id}")
def get_trace(trace_id: str, current_subject: str = Depends(get_current_subject)) -> dict:
    """One trace with all its events in order."""
    trace = db.get_trace(trace_id)
    if trace is None:
        raise HTTPException(status_code = 404, detail = "Trace not found")
    return trace


@router.get("/jobs")
def list_jobs(
    limit: Annotated[int, Query(ge = 1, le = 200)] = 50,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """The stored record of background jobs, ended and interrupted ones included (without output)."""
    return {
        "jobs": [
            {key: value for key, value in job.items() if key not in ("output", "pidIdentity")}
            for job in db.list_jobs(limit = limit)
        ]
    }


@router.get("/jobs/{job_id}")
def get_job(job_id: str, current_subject: str = Depends(get_current_subject)) -> dict:
    """One background job with the end of its output."""
    number = job_id.removeprefix("bg")
    job = (
        db.get_job(int(number))
        if number.isascii() and number.isdigit() and len(number) < 16
        else None
    )
    if job is None:
        raise HTTPException(status_code = 404, detail = "Job not found")
    return {key: value for key, value in job.items() if key != "pidIdentity"}
