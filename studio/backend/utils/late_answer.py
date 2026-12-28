# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a long request that comes through Cloudflare gets its answer.

Cloudflare gives up on a request that has said nothing for about 100 seconds. From outside, a picture asked for
while someone else was using the graphics card ended with "the request did not reach the server"; on the computer
itself it only waited its turn. After a while without an answer this one begins, says now and then that it is
still there, and ends with the real answer: its status, its headers, its body. Only for the page that says it can
read it, only through Cloudflare, and only for the requests that load a model or make something."""

from __future__ import annotations

import asyncio
import base64
import json
import logging

logger = logging.getLogger(__name__)

ASKS = b"x-ganjalf-waits"
LATE = b"x-ganjalf-late"
_THROUGH_CLOUDFLARE = b"cf-ray"
_PATHS = (
    "/api/inference/load",
    "/api/inference/images/",
    "/api/inference/video/",
    "/api/inference/audio/",
)
_FIRST_SECONDS = 20.0
_EVERY_SECONDS = 15.0
_STILL_HERE = b": still here\n\n"
_NOT_COPIED = {
    b"content-length",
    b"content-encoding",
    b"transfer-encoding",
    b"set-cookie",
    b"connection",
}


def _wanted(scope) -> bool:
    if scope["type"] != "http" or scope.get("method") != "POST":
        return False
    if not scope["path"].startswith(_PATHS):
        return False
    names = {name.lower() for name, _ in scope.get("headers") or ()}
    return ASKS in names and _THROUGH_CLOUDFLARE in names


class LateAnswerMiddleware:
    def __init__(
        self,
        app,
        first: float = _FIRST_SECONDS,
        every: float = _EVERY_SECONDS,
    ):
        self.app = app
        self.first = first
        self.every = every

    async def __call__(self, scope, receive, send) -> None:
        if not _wanted(scope):
            await self.app(scope, receive, send)
            return
        gate = asyncio.Lock()
        late = False
        begun = False
        head: dict = {}
        body = bytearray()

        async def answer(message) -> None:
            nonlocal begun
            async with gate:
                if not late:
                    begun = True
                    await send(message)
                    return
            if message["type"] == "http.response.start":
                head.update(message)
            elif message["type"] == "http.response.body":
                body.extend(message.get("body") or b"")

        async def say(data: bytes, more: bool = True) -> None:
            try:
                await send({"type": "http.response.body", "body": data, "more_body": more})
            except Exception:  # noqa: BLE001 - the page is gone; the work goes on as it would have
                logger.debug("nobody is reading the late answer", exc_info = True)

        work = asyncio.create_task(self.app(scope, receive, answer))
        try:
            await asyncio.wait({work}, timeout = self.first)
            async with gate:
                late = not begun and not work.done()
            if not late:
                await work
                return
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    # The tunnel holds back what is not a stream of events.
                    "headers": [
                        (b"content-type", b"text/event-stream"),
                        (b"cache-control", b"no-store, no-transform"),
                        (b"x-content-type-options", b"nosniff"),
                        (LATE, b"1"),
                    ],
                }
            )
            while not work.done():
                await say(_STILL_HERE)
                await asyncio.wait({work}, timeout = self.every)
            if work.exception() is not None or not head:
                logger.error("a long request failed: %s", scope["path"], exc_info = work.exception())
                head = {"status": 500, "headers": [(b"content-type", b"application/json")]}
                body = bytearray(b'{"detail":"Internal Server Error"}')
            whole = {
                "status": head["status"],
                "headers": [
                    (name.decode("latin-1"), value.decode("latin-1"))
                    for name, value in head.get("headers") or ()
                    if name.lower() not in _NOT_COPIED
                ],
                # A sound or a picture travels too.
                "body": base64.b64encode(bytes(body)).decode(),
            }
            await say(b"data: " + json.dumps(whole).encode() + b"\n\n", more = False)
        finally:
            if not work.done():
                work.cancel()
