# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: tells every open page of an account that something changed (core/live.py)."""

from __future__ import annotations

import asyncio
import time
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from starlette.concurrency import run_in_threadpool

from auth.authentication import get_current_subject
from core import live

router = APIRouter()

# Under the minute after which routers and proxies drop a quiet connection.
HOLD_SECONDS = 25.0


def _known(since: str) -> dict[str, str]:
    """``chats:12,work:7``: what the page has."""
    return dict(part.split(":", 1) for part in since.split(",") if ":" in part)


@router.get("")
async def wait_for_changes(
    request: Request,
    since: Annotated[str, Query(max_length = 500)] = "",
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """The account's topics: at once when one is not what ``since`` says, else when one changes or
    after HOLD_SECONDS. Without ``since``, at once."""
    known = _known(since)
    ends = time.monotonic() + HOLD_SECONDS
    while True:
        topics = await run_in_threadpool(live.topics)
        if topics != known or time.monotonic() >= ends or await request.is_disconnected():
            return {"topics": topics}
        await asyncio.sleep(live.FRESH_SECONDS)
