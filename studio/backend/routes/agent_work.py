# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the agent's durable work over HTTP. Every read is of the caller's own account database."""

from __future__ import annotations

import json
import os
from typing import Annotated, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.devices import sync as device_sync
from core.inference import agent_tools
from core.plugins import model_router, resources
from state import tool_approvals
from state.tool_policy import get_tool_policy
from storage import agent_work_db as db, project_facts_db as facts_db
from utils.account_context import current_account, current_account_id, is_owner_context

router = APIRouter()

Id = Annotated[Optional[str], Query(max_length = 256)]


class EvalRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    tasks: list[str] = Field(default_factory = list, max_length = 100)
    categories: list[str] = Field(default_factory = list, max_length = 100)
    repeats: int = Field(default = 1, ge = 1, le = 10)


class TaskDecision(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    decision: Literal["resume", "cancel", "complete"]


@router.get("/overview")
def get_overview(current_subject: str = Depends(get_current_subject)) -> dict:
    """How many plans run, and how much waits for the user: approvals and interrupted work."""
    return {**db.overview(), "approvals": len(tool_approvals.pending_of(current_account_id()))}


@router.get("/running")
def list_running(current_subject: str = Depends(get_current_subject)) -> dict:
    """The chats in which a reply is being written now."""
    return {"chats": db.running_chats()}


@router.get("/approvals")
def list_approvals(current_subject: str = Depends(get_current_subject)) -> dict:
    """The tool calls that wait for the user, in whichever chat. They are answered like the card in
    the chat: POST /api/inference/tool-confirm."""
    waiting = []
    for item in tool_approvals.pending_of(current_account_id()):
        arguments = json.dumps(item["arguments"], ensure_ascii = False, indent = 2, default = str)
        waiting.append(
            {
                **item,
                "arguments": db.clip(arguments),
                # Cut or not: nobody should allow what they were not shown.
                "complete": bool(item["tool"]) and len(arguments) <= db.MAX_TEXT,
                "threadId": db.thread_of_generation(item["runId"]),
            }
        )
    return {"approvals": waiting}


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


@router.post("/runs/{run_id}/close")
def close_run(run_id: str, current_subject: str = Depends(get_current_subject)) -> dict:
    """Give an interrupted plan up: it and its unfinished tasks become cancelled."""
    try:
        run = db.close_run(run_id)
    except ValueError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    if run is None:
        raise HTTPException(status_code = 404, detail = "Run not found")
    return run


def _plan(run_id: str) -> dict:
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code = 404, detail = "Run not found")
    return run


@router.get("/runs/{run_id}/report")
def get_run_report(
    run_id: str,
    format: Literal["markdown", "json"] = "markdown",
    current_subject: str = Depends(get_current_subject),
) -> Response:
    """Everything recorded about a plan as one file."""
    from core.plugins import plan_report

    data = plan_report.collect(_plan(run_id)["id"])
    if format == "json":
        body, kind, suffix = (
            json.dumps(data, ensure_ascii = False, indent = 2),
            "application/json",
            "json",
        )
    else:
        body, kind, suffix = plan_report.markdown(data), "text/markdown; charset=utf-8", "md"
    name = f"ganjalf-plan-{data['id']}.{suffix}"
    return Response(
        body, media_type = kind, headers = {"Content-Disposition": f'attachment; filename="{name}"'}
    )


@router.get("/runs/{run_id}/files")
def get_run_files(run_id: str, current_subject: str = Depends(get_current_subject)) -> dict:
    """What is different in the project since the plan began, and which task did it. ``files`` is null
    when the state before the plan is not kept."""
    from core.plugins import plan_files

    run = _plan(run_id)
    if run["status"] != "running":
        device_sync.refresh(run["sessionId"])
    found = plan_files.changes(run_id)
    own = run["config"].get("files") or {}
    return {"files": found, "outsideScope": plan_files.outside_scope(found, own)}


@router.get("/runs/{run_id}/diff")
def get_run_diff(
    run_id: str,
    path: Annotated[str, Query(min_length = 1, max_length = 4096)],
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """One file from the plan's start to now."""
    from core.plugins import plan_files

    _plan(run_id)
    if path not in {item["path"] for item in plan_files.changes(run_id) or []}:
        raise HTTPException(status_code = 404, detail = "The plan did not change this file")
    return {"path": path, "diff": plan_files.file_diff(run_id, path, 200_000)}


class Restore(BaseModel):
    """``paths`` or ``tasks`` narrow it down; with neither it is the whole plan. ``undo`` takes an
    earlier restore back."""

    model_config = ConfigDict(extra = "forbid")

    paths: Optional[list[Annotated[str, Field(max_length = 4096)]]] = Field(
        default = None, max_length = 5000
    )
    tasks: Optional[list[Annotated[str, Field(max_length = 256)]]] = Field(
        default = None, max_length = 100
    )
    undo: Optional[str] = Field(default = None, max_length = 128)
    dry_run: bool = False
    force: bool = False


@router.post("/runs/{run_id}/restore")
def restore_run_files(
    run_id: str,
    body: Restore,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """Put back what the plan changed. A file that somebody else changed since is a conflict and stays,
    unless ``force``; what a restore replaced can be had back with ``undo``."""
    from core.inference import file_history, tools
    from core.plugins import plan_files

    run = _plan(run_id)
    if run["status"] == "running":
        raise HTTPException(status_code = 409, detail = "The plan is still running. Stop it first.")

    def busy(workdir: str) -> bool:
        with tools._calls_lock:
            return any(os.path.realpath(w) == workdir for w in tools._workdir_calls)

    device_sync.refresh(run["sessionId"])
    store = file_history.store()
    try:
        if body.undo:
            report = store.undo_restore(run_id, body.undo, plan_files._walk, busy = busy)
        else:
            report = store.restore_plan(
                run_id,
                plan_files._walk,
                paths = None if body.paths is None else set(body.paths),
                tasks = body.tasks,
                dry_run = body.dry_run,
                force = body.force,
                busy = busy,
            )
    except LookupError as exc:
        raise HTTPException(
            status_code = 409, detail = "The state before the plan is not kept any more."
        ) from exc
    except file_history.RewindBusy as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    if report.undo_turn_id:
        device_sync.refresh(run["sessionId"])
        from core import library
        library.invalidate_listing()
    return report.as_dict()


# --- what is known about a project -----------------------------------------------------------------


class NewFact(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    projectId: str = Field(min_length = 1, max_length = 256)
    kind: Literal[facts_db.KINDS]
    text: str = Field(min_length = 1, max_length = facts_db.MAX_TEXT)


class FactChange(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    kind: Optional[Literal[facts_db.KINDS]] = None
    text: Optional[str] = Field(default = None, min_length = 1, max_length = facts_db.MAX_TEXT)
    state: Optional[Literal[facts_db.STATES]] = None


@router.get("/memory")
def list_facts(
    project_id: Annotated[str, Query(min_length = 1, max_length = 256)],
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """What agents and the user have put down about a project, with how sure each entry is."""
    return {"facts": facts_db.with_conflicts(facts_db.list_facts(project_id))}


@router.post("/memory", status_code = 201)
def add_fact(body: NewFact, current_subject: str = Depends(get_current_subject)) -> dict:
    """An entry by the user: confirmed, for they said so."""
    fact = facts_db.add_fact(body.projectId, body.kind, body.text, state = "confirmed", source = "user")
    if fact is None:
        raise HTTPException(status_code = 404, detail = "Project not found")
    known = facts_db.list_facts(body.projectId)
    return next(f for f in facts_db.with_conflicts(known) if f["id"] == fact["id"])


@router.patch("/memory/{fact_id}")
def change_fact(
    fact_id: str,
    body: FactChange,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """Confirm, correct or retire an entry."""
    fact = facts_db.change_fact(fact_id, **body.model_dump(exclude_unset = True))
    if fact is None:
        raise HTTPException(status_code = 404, detail = "Entry not found")
    return fact


@router.delete("/memory/{fact_id}")
def delete_fact(fact_id: str, current_subject: str = Depends(get_current_subject)) -> dict:
    if not facts_db.delete_fact(fact_id):
        raise HTTPException(status_code = 404, detail = "Entry not found")
    return {"deleted": fact_id}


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


@router.get("/evals")
def get_evals(current_subject: str = Depends(get_current_subject)) -> dict:
    """The benchmark: its tasks, every stored result and the models side by side."""
    from core.agent_eval import runner
    from core.agent_eval.tasks import TASKS

    results = db.eval_results()
    return {
        "tasks": [
            {
                "id": task.id,
                "category": task.category,
                "level": task.level,
                "plan": task.plan,
                "prompt": task.prompt,
                "notExecutable": runner.not_executable(task) or None,
            }
            for task in TASKS
        ],
        "suites": db.eval_suites(),
        "results": results,
        "comparison": runner.compare(results),
    }


@router.post("/evals", status_code = 202)
def start_evals(
    body: EvalRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """Run benchmark tasks on the model loaded in Studio, as a background job. It uses the model for
    minutes to hours; stop it from the job panel. Owner only, in the app: its agents run commands in
    the sandbox without asking."""
    if via_api_key or not is_owner_context():
        raise HTTPException(status_code = 403, detail = "Only the owner can start the benchmark")
    if get_tool_policy() is False:
        raise HTTPException(status_code = 409, detail = "Tools are turned off on this server")
    from core.agent_eval import cases, runner
    from core.inference import background_jobs
    from core.plugins import supervisor
    from storage import answer_reports

    reported = {name for name in body.tasks if name.startswith(cases.CATEGORY + "-")}
    try:
        tasks = [
            cases.to_task(cases.exported(report))
            for report in (answer_reports.listed(current_account()) if reported else [])
            if report.get("case") and cases.case_id(report["id"]) in reported
        ]
        if len(tasks) != len(reported):
            raise ValueError("no such case")
        others = [name for name in body.tasks if name not in reported]
        if others or body.categories or not tasks:
            tasks += runner.select(others, body.categories)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    server = supervisor._server()
    if isinstance(server, str):
        raise HTTPException(
            status_code = 409, detail = "No local chat model is loaded: load one, then try again."
        )
    model = supervisor._model_name() or "unknown"
    quantization = runner.configuration()["quantization"]
    if quantization and not model.endswith(quantization):
        model = f"{model}:{quantization}"  # two quantizations are two models here

    def job(cancel, append, _timeout) -> str:
        try:
            results = runner.run_suite(
                tasks,
                model = model,
                repeats = body.repeats,
                cancel_event = cancel,
                emit = lambda line: append(line + "\n"),
            )
        except runner.CannotRun as exc:
            return "Execution cancelled." if cancel.is_set() else f"Error: {exc}"
        if compared := runner.compare(results):
            append("\n" + runner.render(compared) + "\n")
        return ""

    reply = background_jobs.start(f"agent benchmark: {model}", "agent-eval", job)
    if reply.startswith("Error"):
        raise HTTPException(status_code = 409, detail = reply)
    return {"model": model, "tasks": [task.id for task in tasks], "message": reply}


class ModelRoles(BaseModel):
    """A role with null goes back to the chat's own model; one left out stays as it is."""

    model_config = ConfigDict(extra = "forbid")

    planner: Optional[str] = Field(default = None, max_length = 512)
    coder: Optional[str] = Field(default = None, max_length = 512)
    researcher: Optional[str] = Field(default = None, max_length = 512)
    reviewer: Optional[str] = Field(default = None, max_length = 512)


def _model_roles() -> dict:
    choices = {role: model_router.choose(role) for role in model_router.ROLES}
    return {
        "roles": model_router.get_roles(),
        "loaded": [
            {
                **{key: value for key, value in model.items() if key != "slot"},
                "unfit": {
                    role: model_router.unfit_code(model, role) for role in model_router.ROLES
                },
            }
            for model in model_router.loaded_models()
        ],
        "now": {
            role: {"model": choice.model, "reason": choice.reason}
            for role, choice in choices.items()
        },
        "problems": {role: choice.problem for role, choice in choices.items()},
        "minContext": model_router.MIN_CONTEXT,
        # Models elsewhere that a role can be given to. Only by choice: nothing falls back to them.
        "connections": model_router.connections(),
        "observed": db.observed_models(),
    }


@router.get("/resources")
def get_resources(current_subject: str = Depends(get_current_subject)) -> dict:
    """The machine as the supervisor sees it, and the caller's agents at work. Of other accounts only
    how many agents they have running."""
    mine = resources.agents_at_work(current_account_id())
    return {
        **resources.snapshot(),
        "agents": len(resources.agents_at_work()),
        "atWork": [
            {
                "agent": me.agent,
                "planId": me.plan_id,
                "task": me.task,
                "model": me.model,
                "step": me.step,
                "startedAt": int(me.started * 1000),
                "activeAt": int(me.active * 1000),
            }
            for me in mine
        ],
        "gpuQueue": _gpu_queue(),
        "pagesToRead": _pages_to_read(),
    }


def _pages_to_read() -> int:
    """Pages of the caller's documents the loaded model is reading while nobody works."""
    import sys

    module = sys.modules.get("core.rag.page_reading")
    if module is None:
        return 0
    try:
        return module.progress()["pages"]
    except Exception:  # noqa: BLE001 - the strip says the rest
        return 0


def _gpu_queue() -> dict:
    """Who has the GPU and who waits for it (core/inference/gpu_coordinator). Its jobs name the owner's
    projects and files: other accounts see only how many there are."""
    from core.inference import gpu_coordinator
    from utils.account_context import is_owner_context

    status = gpu_coordinator.get().status()
    if is_owner_context():
        return status

    def hidden(items: list) -> list:
        return [
            {"id": x["id"], "kind": x["kind"], "state": x["state"], "label": None} for x in items
        ]

    return {
        **status,
        "running": hidden(status["running"]),
        "waiting": hidden(status["waiting"]),
        "recent": [],
        "chatUnloaded": None,
    }


@router.get("/model-roles")
def get_model_roles(current_subject: str = Depends(get_current_subject)) -> dict:
    """Which loaded model the sub-agents use in each role, the choice and what it comes to now."""
    return _model_roles()


@router.put("/model-roles")
def put_model_roles(body: ModelRoles, current_subject: str = Depends(get_current_subject)) -> dict:
    """Give roles to loaded models. Nothing is loaded for it: a model that is not there when its
    role is needed is replaced by the chat's own."""
    model_router.set_roles(body.model_dump(exclude_unset = True))
    return _model_roles()
