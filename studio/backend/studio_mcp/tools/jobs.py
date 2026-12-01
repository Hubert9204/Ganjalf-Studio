# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Long-running Unsloth Studio jobs: ``get_job`` reports on any job, waiting for it to move when asked."""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from fastmcp import Context
from fastmcp.tools import ToolResult
from pydantic import Field

from studio_mcp import jobs, loading
from studio_mcp.caller import current_caller
from studio_mcp.media import ReturnMedia
from studio_mcp.outputs import JobStatus
from studio_mcp.tools import READ_ONLY


async def get_job(
    kind: Literal["video", "export", "load", "download"],
    id: Optional[str] = None,
    wait_s: Annotated[
        int,
        Field(
            ge = 0,
            le = loading.WAIT_S_LIMIT,
            description = (
                "Seconds to wait for the job to finish or move on, 0 to 240. "
                "50 stays under Codex's 60 s default tool timeout; above that, raise the client's timeout."
            ),
        ),
    ] = 0,
    ctx: Optional[Context] = None,
    rows: Annotated[Optional[int], Field(ge = 1, le = 500)] = None,
    offset: Annotated[int, Field(ge = 0)] = 0,
    return_media: Annotated[
        ReturnMedia,
        Field(
            description = 'For a completed video: "inline" (default) its thumbnail; "preview" its first frame '
            'at preview_px; "link" no picture. The MP4 itself is always a link.'
        ),
    ] = "inline",
    preview_px: Annotated[
        Optional[int],
        Field(ge = 32, le = 1024, description = "Long side of a video preview in pixels; default 1024."),
    ] = None,
) -> ToolResult:
    """The state of a long-running job.
    Follow every long job with ``wait_s`` instead of polling: the call checks every 2 s, reports progress, and returns once the job finishes, its status changes (for an export, also its phase), or ``wait_s`` runs out; a running job then gives ``poll_after_s``.
    kind "video": with ``id``, its status and progress, and once completed a thumbnail plus the video's URL; without ``id``, recent video jobs.
    kind "export": an <<export_model: export_model | export>> job by its id (without ``id``, this key's export jobs), with its output named relative to Unsloth Studio's exports folder.
    kind "load": a <<load_model: load_model call | load>> that returned ``status`` "loading", by its ``job_id``; once completed, ``load`` is the load's result with what it unloaded.
    kind "download": a download_model download by the id it returned."""
    return await jobs.follow(
        current_caller(),
        kind,
        id,
        wait_s = wait_s,
        ctx = ctx,
        rows = rows,
        offset = offset,
        return_media = return_media,
        preview_px = preview_px,
    )


TOOLS = ((get_job, READ_ONLY, JobStatus.model_json_schema()),)
