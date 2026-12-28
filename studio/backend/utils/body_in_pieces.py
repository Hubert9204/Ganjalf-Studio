# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a large upload that arrives in pieces, for a page behind a tunnel.

Through a tunnel a large body can be refused for its size, and when the line drops everything is lost. The page
sends it in pieces of a few megabytes, again from the last one that arrived, and then makes the request it wanted
to make, with the name of the pieces in place of the body. Here that request is given its body back before anyone
sees it: its length, its type, its bytes. So every route that takes files works as before, with its own checks,
its own limits and its own login, and none knows about pieces.

The name of the pieces opens nothing by itself: they are given back only to a request of the account that sent them,
for the path they were sent for. Any other is answered as if they were not there, and they stay as they are.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import secrets
import shutil
import threading
import time
from pathlib import Path
from typing import Callable, Mapping, Optional
from urllib.parse import unquote

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.requests import ClientDisconnect

from auth.authentication import get_current_subject

logger = logging.getLogger(__name__)

HEADER = b"x-ganjalf-pieces"
PIECE_MOST = 16 * 1024 * 1024
KEPT_SECONDS = 24 * 3600
MOST_AT_ONCE = 6
# What an upload may not take from the disk everybody works on.
LEFT_FREE = 5 * 1024**3
_READ = 1024 * 1024

router = APIRouter()
_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}
# One at a time counts what is on its way and adds to it: two together would each see the other's place free.
_door = threading.Lock()
# Being read by the request they were sent for: neither thrown away for their age, nor given twice.
_in_use: set[str] = set()
# The most a request to a path may carry: set by main.py, which knows the routes.
limit_for: Callable[[str], int] = lambda path: 512 * 1024 * 1024


def _home() -> Path:
    from utils.paths.storage_roots import studio_root
    return studio_root() / "cache" / "uploads-in-pieces"


def _place(name: str) -> Path:
    """Only the hash of the name is on the disk: who reads the folder cannot use an upload."""
    return _home() / hashlib.sha256(name.encode("utf-8", "replace")).hexdigest()


def _lock(place: Path) -> threading.Lock:
    with _guard:
        return _locks.setdefault(place.name, threading.Lock())


def _meta(place: Path) -> Optional[dict]:
    try:
        return json.loads((place / "about.json").read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None


def _have(place: Path) -> int:
    try:
        return (place / "body").stat().st_size
    except OSError:
        return 0


def forget(place: Path) -> None:
    shutil.rmtree(place, ignore_errors = True)
    with _guard:
        _locks.pop(place.name, None)


def _take(place: Path) -> bool:
    """For one request at a time, and only while they are all there."""
    with _guard:
        if place.name in _in_use:
            return False
        _in_use.add(place.name)
        return True


def _leave(place: Path) -> None:
    with _guard:
        _in_use.discard(place.name)


def _sweep() -> list[dict]:
    """What is still on its way; what nobody has gone on with for a day is thrown away. With the door held."""
    alive = []
    try:
        places = list(_home().iterdir())
    except OSError:
        return []
    for place in places:
        with _guard:
            used = place.name in _in_use
        try:
            old = time.time() - (place / "body").stat().st_mtime > KEPT_SECONDS
        except OSError:
            old = True
        about = None if old and not used else _meta(place)
        if about is not None:
            alive.append({**about, "have": _have(place)})
        elif not used:
            forget(place)
    return alive


def begin(size: int, kind: str, path: str) -> str:
    from utils.account_context import current_account_id

    me = current_account_id()
    if size > limit_for(path):
        raise HTTPException(status_code = 413, detail = "This file is larger than this page accepts.")
    with _door:
        alive = _sweep()
        if sum(one.get("account") == me for one in alive) >= MOST_AT_ONCE:
            raise HTTPException(
                status_code = 429, detail = "Too many uploads at once: wait for one to finish."
            )
        home = _home()
        home.mkdir(parents = True, exist_ok = True, mode = 0o700)
        # What has arrived is no longer free on the disk: only the rest is still to come.
        coming = sum(max(0, int(one.get("size", 0)) - one["have"]) for one in alive)
        if shutil.disk_usage(home).free - coming - size < LEFT_FREE:
            raise HTTPException(
                status_code = 507, detail = "The computer has too little free space for this file."
            )
        name = secrets.token_urlsafe(32)
        place = _place(name)
        about = {"account": me, "size": size, "type": kind, "path": path}
        try:
            place.mkdir(mode = 0o700)
            (place / "body").touch(mode = 0o600)
            (place / "about.json").write_text(json.dumps(about), encoding = "utf-8")
        except OSError as exc:
            # Half a place would hold a turn, and its share of the disk, until the next sweep.
            forget(place)
            raise HTTPException(
                status_code = 507, detail = "The computer cannot keep this file."
            ) from exc
    return name


def _mine(name: str) -> tuple[Path, dict]:
    from utils.account_context import current_account_id

    place = _place(name)
    about = _meta(place)
    if about is None or about.get("account") != current_account_id():
        raise HTTPException(status_code = 404, detail = "This upload is not here any more.")
    return place, about


def add(name: str, at: int, piece: bytes) -> int:
    """How much has arrived. A piece that came twice is not written twice; one that is ahead is not written."""
    place, about = _mine(name)
    with _lock(place):
        have = _have(place)
        if at > have or at + len(piece) > about["size"]:
            raise HTTPException(status_code = 409, detail = {"have": have})
        fresh = piece[have - at :]
        if fresh:
            with open(place / "body", "ab") as body:
                body.write(fresh)
        return have + len(fresh)


class Beginning(BaseModel):
    size: int = Field(gt = 0)
    type: str = Field(min_length = 1, max_length = 300, pattern = r"^[\x20-\x7e]+$")
    path: str = Field(min_length = 1, max_length = 2000)


@router.post("")
def begin_pieces(asked: Beginning, current_subject: str = Depends(get_current_subject)) -> dict:
    return {"id": begin(asked.size, asked.type, asked.path), "piece": PIECE_MOST // 2}


@router.get("/{name}")
def pieces_so_far(name: str, current_subject: str = Depends(get_current_subject)) -> dict:
    place, about = _mine(name)
    return {"have": _have(place), "size": about["size"]}


@router.put("/{name}")
async def add_piece(
    name: str,
    at: int,
    request: Request,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    if int(request.headers.get("content-length") or 0) > PIECE_MOST:
        raise HTTPException(status_code = 413, detail = "A piece is at most 16 MB.")
    piece = bytearray()
    try:
        async for part in request.stream():
            piece += part
            if len(piece) > PIECE_MOST:
                raise HTTPException(status_code = 413, detail = "A piece is at most 16 MB.")
    except ClientDisconnect:  # the line dropped: half a piece is not kept, and nobody reads this
        raise HTTPException(status_code = 400, detail = "The piece did not arrive whole.") from None
    if at < 0:
        raise HTTPException(status_code = 422, detail = "at is where the piece begins")
    from starlette.concurrency import run_in_threadpool

    return {"have": await run_in_threadpool(add, name, at, bytes(piece))}


@router.delete("/{name}")
def drop_pieces(name: str, current_subject: str = Depends(get_current_subject)) -> dict:
    place, _ = _mine(name)
    if not _take(place):
        raise HTTPException(status_code = 409, detail = "This upload is already being taken in.")
    try:
        forget(place)
    finally:
        _leave(place)
    return {"ok": True}


async def _asked_by(scope) -> str:
    """The account the login of this request belongs to, by the very rules of the routes. In a task of its own:
    the binding they make must not outlive the question."""
    from auth import authentication
    from utils.account_context import current_account_id

    async def ask() -> str:
        # Its own state: what is noted there about the login is for the route to note.
        alone = {**scope, "state": dict(scope.get("state") or {})}
        await get_current_subject(await authentication.security(Request(alone)))
        return current_account_id()

    return await asyncio.create_task(ask())


def _for_this(about: Optional[dict], account: str, scope) -> bool:
    if about is None or about.get("account") != account or not isinstance(about.get("path"), str):
        return False
    meant, path = unquote(about["path"]), scope.get("path") or ""
    return meant in (path, f"{scope.get('root_path') or ''}{path}")


class BodyInPiecesMiddleware:
    """Gives a request its body back, when it comes from the account that sent the pieces and goes where they were
    meant to. Whether that account may make it, and how large it may be, is asked further in."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        name = None
        if scope["type"] == "http" and scope.get("method") in ("POST", "PUT"):
            name = next((v for k, v in scope.get("headers") or () if k.lower() == HEADER), None)
        if name is None:
            await self.app(scope, receive, send)
            return
        try:
            account = await _asked_by(scope)
        except HTTPException as refused:
            # Nothing is taken: with a new login the same pieces are asked for again.
            await _refuse(send, refused.status_code, refused.detail, refused.headers)
            return
        place = _place(name.decode("latin-1"))
        about = await asyncio.to_thread(_meta, place)
        if not _for_this(about, account, scope):
            await _refuse(send)
            return
        if not _take(place):
            await _refuse(send, 409, "This upload is already being taken in.")
            return
        try:
            if await asyncio.to_thread(_have, place) != about["size"]:
                await _refuse(send)
                return
            await self._with_body(scope, receive, send, place, about)
        finally:
            _leave(place)

    async def _with_body(self, scope, receive, send, place: Path, about: dict) -> None:
        replaced = {HEADER, b"content-length", b"content-type", b"transfer-encoding"}
        scope = dict(scope)
        scope["headers"] = [
            *((k, v) for k, v in scope["headers"] if k.lower() not in replaced),
            (b"content-type", about["type"].encode("latin-1")),
            (b"content-length", str(about["size"]).encode()),
        ]
        body = await asyncio.to_thread(open, place / "body", "rb")
        left = about["size"]
        status = 0

        async def give() -> dict:
            nonlocal left
            if left <= 0:
                # The empty body of the request itself, then the page going away.
                while (message := await receive())["type"] == "http.request":
                    if not message.get("more_body"):
                        continue
                return message
            chunk = await asyncio.to_thread(body.read, min(_READ, left))
            left = left - len(chunk) if chunk else 0
            return {"type": "http.request", "body": chunk, "more_body": left > 0}

        async def answer(message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, give, answer)
        finally:
            body.close()
            # Taken, or refused for good. A login that has run out, a busy server or a lost line can ask again.
            if status and status not in (401, 408, 425, 429) and status < 500:
                await asyncio.to_thread(forget, place)


async def _refuse(
    send,
    status: int = 410,
    detail: object = "This upload is not here any more. Send the file again.",
    headers: Optional[Mapping[str, str]] = None,
) -> None:
    said = json.dumps({"detail": detail}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(said)).encode()),
                *(
                    (k.lower().encode("latin-1"), v.encode("latin-1"))
                    for k, v in (headers or {}).items()
                ),
            ],
        }
    )
    await send({"type": "http.response.body", "body": said})
