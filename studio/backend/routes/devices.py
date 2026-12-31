# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the user's devices and the projects whose files are on one (core/devices)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.devices import ganjalf_device, links, sync
from core.devices.links import DeviceError, NotAccepted
from storage import devices_db as db
from utils.account_context import run_as

router = APIRouter()
link_router = APIRouter()
PROGRAM = Path(ganjalf_device.__file__)


async def _ui_only(via_api_key: bool = Depends(authenticated_via_api_key)) -> None:
    """Which devices there are, and what is on them, is decided in the interface."""
    if via_api_key:
        raise HTTPException(status_code = 403, detail = "Devices are managed in the Ganjalf interface.")


def _said(exc: DeviceError) -> HTTPException:
    text = str(exc)
    return HTTPException(status_code = 409, detail = text[:1].upper() + text[1:] + ".")


# --- what the interface shows --------------------------------------------------------------------


def _device(device: dict) -> dict:
    link = links.live(device["id"])
    return {
        **device,
        "online": link is not None,
        "roots": link.roots if link is not None else [],
        "version": link.version if link is not None else None,
        # A page is always of this Ganjalf; a program stays as it was when it was fetched.
        "outdated": link is not None
        and not link.version.startswith("browser")
        and link.version != ganjalf_device.VERSION,
    }


def _project(place: dict, names: dict[str, str]) -> dict:
    link = links.live(place["deviceId"])
    allowed = link is not None and any(root["id"] == place["rootId"] for root in link.roots)
    problem = json.loads(place["problem"]) if place["problem"] else None
    state = (
        "removed"
        if place["deviceId"] not in names
        else "offline"
        if link is None
        else "notAllowed"
        if not allowed
        else problem["kind"]
        if problem and problem.get("kind") in ("held", "noRoom")
        else "ready"
    )
    return {
        "projectId": place["projectId"],
        "deviceId": place["deviceId"],
        "deviceName": names.get(place["deviceId"]),
        "rootId": place["rootId"],
        "path": place["path"],
        "state": state,
        "heldDeletions": problem.get("count") if problem else None,
        "syncedAt": place["syncedAt"],
    }


def _overview() -> dict:
    devices = db.list_devices()
    names = {device["id"]: device["name"] for device in devices}
    return {
        "devices": [_device(device) for device in devices],
        "projects": [_project(place, names) for place in db.list_projects()],
    }


@router.get("")
def list_devices(current_subject: str = Depends(get_current_subject)) -> dict:
    return _overview()


@router.post("/pairing", dependencies = [Depends(_ui_only)])
def start_pairing(current_subject: str = Depends(get_current_subject)) -> dict:
    """A code for ten minutes and one device."""
    return {**links.new_code(), "sha256": hashlib.sha256(PROGRAM.read_bytes()).hexdigest()}


class DeviceName(BaseModel):
    name: str = Field(min_length = 1, max_length = 60)


def _known(device_id: str) -> dict:
    device = db.get_device(device_id)
    if device is None:
        raise HTTPException(status_code = 404, detail = "Device not found")
    return device


@router.patch("/{device_id}", dependencies = [Depends(_ui_only)])
def rename_device(
    device_id: str,
    body: DeviceName,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    _known(device_id)
    name = " ".join(body.name.split())
    if not name:
        raise HTTPException(status_code = 400, detail = "The name is empty")
    return _device(db.rename_device(device_id, name))


@router.delete("/{device_id}", dependencies = [Depends(_ui_only)])
def remove_device(device_id: str, current_subject: str = Depends(get_current_subject)) -> dict:
    """Its key is gone at once; the files on it stay, and so do the copies of its projects here."""
    _known(device_id)
    db.remove_device(device_id)
    links.drop(device_id)
    return {"removed": True}


class FolderChoice(BaseModel):
    root_id: str = Field(alias = "rootId", max_length = 40)
    folder: str = Field(default = "", max_length = ganjalf_device.MAX_PATH_CHARS)


def _ask(device_id: str, order: dict) -> dict:
    device = _known(device_id)
    try:
        return links.need(device_id, device["name"]).ask(order, seconds = 15)[0][0]
    except DeviceError as exc:
        raise _said(exc) from exc


@router.post("/{device_id}/folders", dependencies = [Depends(_ui_only)])
def list_folders(
    device_id: str,
    body: FolderChoice,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """The folders in one the user allowed on the device."""
    answer = _ask(device_id, {"do": "folders", "root": body.root_id, "folder": body.folder})
    return {"folders": [str(name) for name in answer.get("folders") or []]}


# --- projects ------------------------------------------------------------------------------------


class ProjectPlace(FolderChoice):
    device_id: str = Field(alias = "deviceId", max_length = 80)
    # A folder to make in the chosen one, for a project that starts empty.
    create: Optional[str] = Field(default = None, min_length = 1, max_length = 120)


def _placed(project_id: str) -> dict:
    place = db.get_project(project_id)
    if place is None:
        raise HTTPException(status_code = 404, detail = "Project not found on a device")
    return place


def _shown(project_id: str) -> dict:
    names = {device["id"]: device["name"] for device in db.list_devices()}
    return _project(_placed(project_id), names)


@router.put("/projects/{project_id}", dependencies = [Depends(_ui_only)])
def place_project(
    project_id: str,
    body: ProjectPlace,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """Put a project's files on a device. One side has to be empty, or have nothing the other does not:
    which of two contents is the right one is not for a program to decide."""
    from storage.studio_db import get_chat_project

    project = get_chat_project(project_id)
    if project is None:
        raise HTTPException(status_code = 404, detail = "Project not found")
    if project.get("workingFolder"):
        raise HTTPException(
            status_code = 409,
            detail = "The project uses a folder of the Ganjalf computer. Go back to the managed folder first.",
        )
    if db.get_project(project_id) is not None:
        raise HTTPException(status_code = 409, detail = "The project is already on a device.")
    device = _known(body.device_id)
    try:
        link = links.need(device["id"], device["name"])
        root = next((root for root in link.roots if root["id"] == body.root_id), None)
        if root is None:
            raise DeviceError("that folder is not allowed on the device")
        folder = body.folder
        if folder:
            ganjalf_device.check_path(folder)
        if body.create:
            name = ganjalf_device.check_path(body.create.strip())
            if "/" in name:
                raise DeviceError("a folder name cannot contain a slash")
            link.ask({"do": "create", "root": body.root_id, "folder": folder, "name": name})
            folder = f"{folder}/{name}" if folder else name
        for other in db.list_projects(device["id"]):
            mine, theirs = f"{folder}/".lstrip("/"), f"{other['folder']}/".lstrip("/")
            if other["rootId"] == body.root_id and (
                mine.startswith(theirs) or theirs.startswith(mine)
            ):
                raise DeviceError("another project already uses this folder")
        separator = "\\" if "\\" in root["path"] else "/"
        path = separator.join([root["path"].rstrip("/\\"), *filter(None, folder.split("/"))])
        db.place_project(project_id, device["id"], body.root_id, folder, path)
        try:
            item = sync.mirror(project_id)
            if odd := item.at_odds():
                raise DeviceError(
                    "both the project and the folder on the device already have files, and they are "
                    f"not the same ({', '.join(odd[:3])}): choose an empty folder"
                )
            item.pull()
            item.push()
        except BaseException:
            db.release_project(project_id)
            sync.forget(project_id)
            raise
    except ganjalf_device.Refused as exc:
        raise HTTPException(status_code = 400, detail = f"{exc}") from exc
    except DeviceError as exc:
        raise _said(exc) from exc
    return _shown(project_id)


@router.delete("/projects/{project_id}", dependencies = [Depends(_ui_only)])
def release_project(
    project_id: str,
    force: bool = Query(False),
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """The project goes on with the copy on the Ganjalf computer. The files on the device stay."""
    _placed(project_id)
    item = sync.mirror(project_id)
    if item is not None and not force:
        try:
            item.pull()
            item.push()
        except DeviceError as exc:
            raise HTTPException(
                status_code = 409,
                detail = {
                    "message": f"The two sides could not be brought together: {exc}.",
                    "kind": "apart",
                },
            ) from exc
    db.release_project(project_id)
    sync.forget(project_id)
    return {"released": True}


class Deletions(BaseModel):
    # How many deletions the user was shown and agreed to; null brings the files back.
    confirm: Optional[int] = Field(default = None, ge = 1)


@router.post("/projects/{project_id}/deletions", dependencies = [Depends(_ui_only)])
def decide_deletions(
    project_id: str,
    body: Deletions,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """Carry out a large deletion on the device, or bring the files back here."""
    _placed(project_id)
    item = sync.mirror(project_id)
    try:
        if body.confirm is not None:
            item.push(confirmed = body.confirm)
        else:
            item.restore()
    except DeviceError as exc:
        raise _said(exc) from exc
    return _shown(project_id)


@router.post("/projects/{project_id}/sync", dependencies = [Depends(_ui_only)])
def sync_project(project_id: str, current_subject: str = Depends(get_current_subject)) -> dict:
    """Bring both sides together now, and what is left out of it."""
    _placed(project_id)
    item = sync.mirror(project_id)
    try:
        item.pull()
        item.push()
    except DeviceError as exc:
        raise _said(exc) from exc
    return {**_shown(project_id), "leftOut": item.left_out + item.left_here}


# --- the program, and what it calls --------------------------------------------------------------


@link_router.get("/ganjalf-device.py")
def program() -> Response:
    """Public like the rest of the source: it holds nothing of this installation."""
    return Response(
        PROGRAM.read_bytes(),
        media_type = "text/x-python",
        headers = {"Content-Disposition": 'attachment; filename="ganjalf-device.py"'},
    )


async def _message(request: Request) -> dict:
    raw = await request.body()
    try:
        message = json.loads(raw) if len(raw) < 100_000 else None
    except ValueError:
        message = None
    if not isinstance(message, dict):
        raise HTTPException(status_code = 400, detail = "not a message")
    return message


async def _proved(work, message: dict) -> Any:
    try:
        return await run_in_threadpool(work, message)
    except NotAccepted as exc:
        raise HTTPException(status_code = 403, detail = str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code = 400, detail = "not a message") from exc


@link_router.post("/link/pair")
async def link_pair(request: Request) -> dict:
    return await _proved(links.pair, await _message(request))


@link_router.post("/link/challenge")
async def link_challenge(request: Request) -> dict:
    message = await _message(request)
    return {"challenge": links.challenge(str(message.get("device"))[:200])}


@link_router.post("/link/hello")
async def link_hello(request: Request) -> dict:
    return await _proved(links.hello, await _message(request))


class _Signed:
    """One request of a connected device: checked on the way in, signed on the way out."""

    def __init__(self, request: Request, body: bytes):
        self.path, self.body = request.scope["path"], body
        link = links.link_of(request.headers.get("x-ganjalf-session") or "")
        if link is None:
            raise HTTPException(status_code = 401, detail = "unknown session")
        try:
            self.number = link.check(
                self.path,
                request.headers.get("x-ganjalf-counter") or "",
                request.headers.get("x-ganjalf-sign") or "",
                body,
            )
        except NotAccepted as exc:
            raise HTTPException(status_code = 401, detail = str(exc)) from exc
        self.link = link

    def answer(
        self,
        body: bytes,
        status: int = 200,
    ) -> Response:
        return Response(
            body,
            status_code = status,
            media_type = "application/octet-stream",
            headers = {
                "X-Ganjalf-Sign": self.link.answer_sign(self.path, self.number, status, body),
                "Cache-Control": "no-store",
            },
        )


@link_router.post("/link/poll")
async def link_poll(request: Request) -> Response:
    signed = _Signed(request, await request.body())
    try:
        orders = await signed.link.poll(json.loads(signed.body or b"{}"), request.is_disconnected)
    except NotAccepted as exc:
        return JSONResponse({"detail": str(exc)}, status_code = 401)
    return signed.answer(json.dumps({"orders": orders}).encode("utf-8"))


@link_router.post("/link/result/{order_id}")
async def link_result(order_id: str, request: Request) -> Response:
    signed = _Signed(request, await request.body())
    signed.link.result(order_id, signed.body)
    return signed.answer(b"{}")


@link_router.post("/link/content/{order_id}")
async def link_content(order_id: str, request: Request) -> Response:
    signed = _Signed(request, await request.body())
    try:
        data = await run_in_threadpool(
            run_as, signed.link.account, signed.link.content, order_id, json.loads(signed.body)
        )
    except (OSError, ValueError, TypeError, IndexError, ganjalf_device.Refused):
        data = None
    if data is None:
        return signed.answer(b"gone", 409)
    return signed.answer(data)
