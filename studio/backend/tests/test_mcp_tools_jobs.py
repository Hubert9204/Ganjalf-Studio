# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""get_job(wait_s): one call follows a job until it finishes or moves on; and the load kind."""

import asyncio
import threading
import time

import pytest
from fastapi.responses import Response

from studio_mcp import export_jobs, loading

from .mcp_harness import (
    call_with_progress,
    fake_studio,
    fast_polls,  # noqa: F401  (fixture)
    register_export_job,
    run_tool,
    sequence,
    session,
    slow,
)

VIDEO = ("GET", "/v1/videos/vid-1")


@pytest.fixture(autouse = True)
def _clean_stores():
    loading.LOADS.reset()
    export_jobs._reset()
    yield
    loading.LOADS.reset()
    export_jobs._reset()


def _video(status, progress):
    return {"id": "vid-1", "status": status, "progress": progress}


def _counted(*answers):
    answer, reads = sequence(*answers), []

    def handler(request, body):
        reads.append(1)
        return answer(request, body)

    return handler, reads


def test_a_wait_returns_once_the_job_finishes_and_reports_progress(monkeypatch, fast_polls):
    handler, reads = _counted(
        _video("in_progress", 10), _video("in_progress", 40), _video("completed", 100)
    )
    studio = fake_studio(
        {VIDEO: handler, ("GET", "/v1/videos/vid-1/content"): Response(status_code = 404)}
    )
    progress, result = call_with_progress(
        monkeypatch, studio, "get_job", {"kind": "video", "id": "vid-1", "wait_s": 30}
    )
    assert result["structuredContent"]["status"] == "completed"
    assert result["structuredContent"]["poll_after_s"] is None
    assert len(reads) == 3
    assert [p["progress"] for p in progress] == [0.4]


@pytest.mark.parametrize("wait_s,reads_at_least", [(0, 1), (1, 3)])
def test_a_running_job_says_when_to_look_again(monkeypatch, fast_polls, wait_s, reads_at_least):
    monkeypatch.setattr(loading, "MAX_WAIT_S", 0.1)
    handler, reads = _counted(_video("in_progress", 10))
    result, _studio = run_tool(
        monkeypatch, {VIDEO: handler}, "get_job", {"kind": "video", "id": "vid-1", "wait_s": wait_s}
    )
    assert result["structuredContent"]["status"] == "in_progress"
    assert result["structuredContent"]["poll_after_s"] == 15
    assert len(reads) >= reads_at_least
    assert wait_s or len(reads) == 1


def test_a_wait_returns_on_a_status_change(monkeypatch, fast_polls):
    handler, reads = _counted(_video("queued", 0), _video("in_progress", 0))
    result, _studio = run_tool(
        monkeypatch, {VIDEO: handler}, "get_job", {"kind": "video", "id": "vid-1", "wait_s": 30}
    )
    assert result["structuredContent"]["status"] == "in_progress"
    # It moved on, so the next wait can start at once.
    assert result["structuredContent"]["poll_after_s"] == 0
    assert len(reads) == 2


def test_an_export_wait_returns_on_a_phase_change(monkeypatch, fast_polls):
    # Export has no percent: a wait ends when the job moves to its next step.
    job = register_export_job(phase = "loading")
    threading.Timer(0.1, lambda: setattr(job, "phase", "exporting")).start()
    with session(monkeypatch, fake_studio({})) as call:
        result = call("get_job", {"kind": "export", "id": job.job_id, "wait_s": 30})
    assert result["structuredContent"]["export"]["phase"] == "exporting"
    assert result["structuredContent"]["status"] == "running"


def test_an_unknown_load_job_and_the_listing(monkeypatch):
    with session(monkeypatch, fake_studio({})) as call:
        missing = call("get_job", {"kind": "load", "id": "nope"})
        listing = call("get_job", {"kind": "load"})
    assert missing["isError"] is True
    assert "No such load job" in missing["content"][0]["text"]
    assert listing["structuredContent"]["jobs"] == []


SCHEMA = [
    ("parameters/properties/wait_s/default", 0),
    ("parameters/properties/wait_s/maximum", 240),
    (
        "parameters/properties/kind/enum",
        ["video", "export", "load", "download"],
    ),
    ("output_schema/type", "object"),
]


@pytest.mark.parametrize("path,expected", SCHEMA)
def test_get_job_schema(path, expected):
    from mcp_server import create_studio_mcp

    tool = asyncio.run(create_studio_mcp().get_tool("get_job"))
    node = {"parameters": tool.parameters, "output_schema": tool.output_schema}
    for part in path.split("/"):
        node = node[part]
    assert node == expected


def test_a_status_read_that_stalls_never_holds_a_wait_past_wait_s(monkeypatch, fast_polls):
    reads = []

    async def handler(request, body):
        reads.append(1)
        if len(reads) > 1:
            await asyncio.sleep(10)
        return _video("in_progress", 10)

    studio = fake_studio(
        {VIDEO: handler, ("GET", "/v1/videos/vid-1/content"): Response(status_code = 404)}
    )
    started = time.monotonic()
    result, _studio = run_tool(
        monkeypatch, studio, "get_job", {"kind": "video", "id": "vid-1", "wait_s": 1}
    )
    assert time.monotonic() - started < 5
    assert result["structuredContent"]["status"] == "in_progress"


def test_a_first_read_that_stalls_ends_with_a_retry_hint(monkeypatch):
    from studio_mcp import jobs as job_reads

    monkeypatch.setattr(job_reads, "FIRST_READ_S", 0.2)
    studio = fake_studio({VIDEO: slow(_video("in_progress", 10), 10)})
    started = time.monotonic()
    result, _studio = run_tool(monkeypatch, studio, "get_job", {"kind": "video", "id": "vid-1"})
    assert time.monotonic() - started < 5
    assert result["isError"] is True
    assert "call get_job again" in result["content"][0]["text"]


def test_the_wait_bound_holds_while_max_wait_is_shortened(monkeypatch):
    # get_job's annotations are lazy: the schema is built on first use, which can be inside a test that has
    # shortened MAX_WAIT_S to 0.1. An int field bounded by that float cannot be built at all.
    import typing

    from pydantic import TypeAdapter, ValidationError

    from studio_mcp.tools import jobs

    monkeypatch.setattr(loading, "MAX_WAIT_S", 0.1)
    wait_s = TypeAdapter(typing.get_type_hints(jobs.get_job, include_extras = True)["wait_s"])
    assert wait_s.validate_python(240) == 240
    with pytest.raises(ValidationError):
        wait_s.validate_python(241)
