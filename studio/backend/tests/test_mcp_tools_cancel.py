# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import types

import pytest
from fastapi.responses import JSONResponse

from studio_mcp import export_jobs, job_store

from .mcp_harness import bodies, register_export_job, run_tool, sequence

DOWNLOAD = "/api/hub/datasets/download/cancel"
MODEL_DOWNLOAD = "/api/hub/download/cancel"
VIDEO = "/api/inference/video/generate/cancel"
PAYLOADS = {
    ("GET", "/api/export/status"): {"is_export_active": True, "active_op_kind": "export_gguf"},
    ("POST", "/api/export/cancel"): {"success": True, "message": "Export cancelled"},
    ("POST", "/api/inference/images/generate/cancel"): {"cancelled": True},
    ("POST", "/api/inference/video/generate/cancel"): {"cancelled": True},
    ("POST", "/api/inference/cancel"): {"cancelled": 1},
    ("POST", DOWNLOAD): {"repo_id": "a/b", "state": "cancelling"},
    ("POST", MODEL_DOWNLOAD): {"job_key": "a/b::q4_k_m", "state": "cancelling"},
}


@pytest.fixture(autouse = True)
def fresh_registry():
    export_jobs._reset()
    yield
    export_jobs._reset()


def _call(
    monkeypatch,
    args,
    overrides = None,
):
    return run_tool(monkeypatch, {**PAYLOADS, **(overrides or {})}, "cancel", args)


def test_a_video_id_that_is_not_rendering_is_reported(monkeypatch):
    refused = JSONResponse({"detail": "That video is not rendering."}, status_code = 409)
    result, _studio = _call(
        monkeypatch, {"kind": "video", "id": "vid-2"}, {("POST", VIDEO): refused}
    )
    assert result["isError"] is True
    assert "That video is not rendering." in result["content"][0]["text"]


def test_an_export_job_cancel_stops_only_its_own_op(monkeypatch):
    job = register_export_job(job_id = "exp-1", phase = "exporting", op_id = "op-x")
    result, studio = _call(monkeypatch, {"kind": "export", "id": "exp-1"})
    assert result["structuredContent"]["cancelled"] is True
    assert (
        result["structuredContent"]["message"]
        == "The export was stopped and its checkpoint unloaded."
    )
    assert job.status == "cancelled"
    assert [c[1] for c in studio.state.calls] == ["/api/export/cancel"]
    assert bodies(studio, "/api/export/cancel") == [{"expected_op_id": "op-x"}]


def test_a_job_before_its_first_step_never_touches_the_worker(monkeypatch):
    job = register_export_job(job_id = "exp-1", phase = "starting")
    result, studio = _call(monkeypatch, {"kind": "export", "id": "exp-1"})
    assert (result["structuredContent"]["cancelled"], result["structuredContent"]["message"]) == (
        True,
        "The export job was stopped before its next step.",
    )
    assert job.status == "cancelled"
    assert studio.state.calls == []


def test_without_an_id_an_idle_worker_is_never_touched(monkeypatch):
    idle = {"is_export_active": False, "current_checkpoint": "ref:abc", "last_op_seq": 5}
    result, studio = _call(monkeypatch, {"kind": "export"}, {("GET", "/api/export/status"): idle})
    assert result["structuredContent"]["message"] == "No export is running."
    assert [c[1] for c in studio.state.calls] == ["/api/export/status"]


NOT_RUNNING = {"success": True, "message": "No active export to cancel"}


def _cancel_directly(monkeypatch, job_run, answers):
    """Run cancel on the loop the job's task lives on, which a served tool call cannot share."""
    from studio_mcp import job_kinds
    from studio_mcp.tools import cancel as cancel_module

    answer = sequence(*answers)
    calls = []

    async def route_json(
        method,
        path,
        json_body = None,
        **_kwargs,
    ):
        calls.append((method, path, json_body))
        return answer(None, None)

    monkeypatch.setattr(job_kinds, "route_json", route_json)
    monkeypatch.setattr(
        cancel_module, "current_caller", lambda: types.SimpleNamespace(account_id = "owner")
    )
    monkeypatch.setattr(job_kinds, "SETTLE_S", 0.2)

    async def run():
        job = export_jobs.start("owner", "gguf", job_run)
        await asyncio.sleep(0)
        result = await cancel_module.cancel("export", job.job_id)
        status = job.status
        job_store.mark_cancelled(job)
        await asyncio.gather(job.task, return_exceptions = True)
        job.status = status
        return job, result, calls

    return asyncio.run(run())


def test_an_export_whose_answer_is_on_its_way_is_reported_done(monkeypatch):
    # The worker already finished the export; the route is still writing its answer.
    async def answered_soon(job):
        job.phase, job.op_id = "exporting", "op-e"
        await asyncio.sleep(0.05)

    job, result, _calls = _cancel_directly(monkeypatch, answered_soon, [NOT_RUNNING])
    assert (result.cancelled, result.message) == (False, "The export already completed.")
    assert job.status == "completed"


def test_a_job_queued_behind_someone_elses_export_is_withdrawn_and_theirs_left_alone(monkeypatch):
    # Its op has not started: the route remembers the id and refuses the op when it would start.
    async def queued(job):
        job.phase, job.op_id = "exporting", "op-e"
        await asyncio.Event().wait()

    job, result, calls = _cancel_directly(monkeypatch, queued, [NOT_RUNNING])
    assert (result.cancelled, result.message) == (
        True,
        "The export job was stopped before its next step.",
    )
    assert job.status == "cancelled"
    assert calls == [("POST", "/api/export/cancel", {"expected_op_id": "op-e"})]


def test_a_job_that_moved_to_its_next_step_is_stopped_there(monkeypatch):
    async def next_step(job):
        job.phase, job.op_id = "loading", "op-l"
        await asyncio.sleep(0.05)
        job.phase, job.op_id = "exporting", "op-e"
        await asyncio.Event().wait()

    answers = [NOT_RUNNING, {"success": True, "message": "Export cancelled"}]
    job, result, calls = _cancel_directly(monkeypatch, next_step, answers)
    assert result.cancelled is True
    assert result.message == "The export was stopped and its checkpoint unloaded."
    assert [c[2] for c in calls] == [{"expected_op_id": "op-l"}, {"expected_op_id": "op-e"}]
    assert job.status == "cancelled"


IDLE_EXPORT = (
    "export",
    "/api/export/cancel",
    {"success": True, "message": "No active export to cancel"},
)
# What each route answers when there was nothing of the caller's to stop.
IDLE_ANSWERS = [
    IDLE_EXPORT,
    ("image", "/api/inference/images/generate/cancel", {"cancelled": False}),
    ("video", "/api/inference/video/generate/cancel", {"cancelled": False}),
    ("chat", "/api/inference/cancel", {"cancelled": 0}),
    ("dataset_download", DOWNLOAD, {"repo_id": "a/b", "state": "completed"}),
    ("dataset_download", DOWNLOAD, {"repo_id": "a/b", "state": "cancelled"}),
    ("model_download", MODEL_DOWNLOAD, {"job_key": "a/b::", "state": "idle"}),
]
IDS = {
    "chat": "mcp-abc",
    "dataset_download": "a/b",
    "model_download": "a/b",
}


@pytest.mark.parametrize("kind,route,answer", IDLE_ANSWERS)
def test_a_cancel_that_stopped_nothing_says_so(monkeypatch, kind, route, answer):
    args = {"kind": kind, **({"id": IDS[kind]} if kind in IDS else {})}
    result, _studio = _call(monkeypatch, args, {("POST", route): answer})
    assert result["structuredContent"]["cancelled"] is False


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
def test_a_finished_export_job_never_stops_the_export_running_now(monkeypatch, status):
    register_export_job(job_id = "exp-1", status = status)
    result, studio = _call(monkeypatch, {"kind": "export", "id": "exp-1"})
    assert result["structuredContent"]["cancelled"] is False
    assert result["structuredContent"]["message"] == f"The export already {status}."
    assert studio.state.calls == []


def test_another_accounts_export_is_not_cancelled(monkeypatch):
    register_export_job(account_id = "alice", job_id = "exp-1")
    result, studio = _call(monkeypatch, {"kind": "export", "id": "exp-1"})
    assert result["content"][0]["text"] == "No such export job"
    assert studio.state.calls == []
