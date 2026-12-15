# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio over HTTP: make a project creative, read and change creative.json, bring in
originals, check them, and turn a media.json into the OTIO timeline.

Owner only: a creative project is a folder on this machine. Changes come from the app, not an API key,
because importing originals reads paths on this machine.
"""

from __future__ import annotations

import os
from typing import Annotated, Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.creative import assets, changes, layout, otio, protect, schema
from utils.account_context import is_owner_context

router = APIRouter()

EDITABLE = ("title", "brief", "style", "scenes", "phases", "timeline", "extra")


class CreateRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    title: str = Field(default = "", max_length = 200)


class UpdateRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    expect: str = Field(min_length = 64, max_length = 64)
    changes: dict[str, Any]


class ImportRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    expect: str = Field(min_length = 64, max_length = 64)
    paths: list[str] = Field(default_factory = list, max_length = 500)
    adopt: Optional[list[str]] = Field(default = None, max_length = 5000)


class VerifyRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    full: bool = True


class FromMediaRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    media: str = Field(default = "media.json", max_length = 500)
    otio: str = Field(default = "timeline/main.otio", max_length = 500)
    durations: dict[str, float] = Field(default_factory = dict)
    replace: bool = False


def _owner(via_api_key: bool = False, change: bool = False) -> None:
    if not is_owner_context():
        raise HTTPException(
            status_code = 403, detail = "Creative Studio projects belong to the owner account"
        )
    if change and via_api_key:
        raise HTTPException(
            status_code = 403, detail = "Change a creative project from the app, not an API key"
        )


def _workdir(project_id: str) -> str:
    from storage.studio_db import available_project_working_folder, ensure_chat_project_workspace

    project = ensure_chat_project_workspace(project_id)
    if project is None:
        raise HTTPException(status_code = 404, detail = "No such project")
    try:
        from storage import devices_db
        if devices_db.get_project(project_id) is not None:
            raise HTTPException(
                status_code = 409,
                detail = "This project's files are on a linked device; a creative project must be on this machine",
            )
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001 - devices not set up: the project is local
        pass
    workdir = available_project_working_folder(project) or project.get("sandboxPath")
    if not workdir:
        raise HTTPException(status_code = 409, detail = "The project has no folder")
    os.makedirs(workdir, exist_ok = True)
    return os.path.realpath(workdir)


def _registered(project_id: str) -> str:
    from storage import creative_db
    if creative_db.get(project_id) is None:
        raise HTTPException(status_code = 404, detail = "This project is not a Creative Studio project")
    return _workdir(project_id)


def _inside(workdir: str, rel: str) -> str:
    problems: list[str] = []
    schema._relative(rel, "path", problems)  # noqa: SLF001 - one rule for paths in the project
    if problems:
        raise HTTPException(status_code = 422, detail = problems[0])
    full = os.path.realpath(os.path.join(workdir, *rel.replace("\\", "/").split("/")))
    if not (full == workdir or full.startswith(workdir + os.sep)):
        raise HTTPException(status_code = 422, detail = f"{rel} leads out of the project")
    return full


def _state(project_id: str, workdir: str) -> dict:
    try:
        doc, sha, migrated = layout.read(workdir)
    except FileNotFoundError:
        return {
            "projectId": project_id,
            "folder": workdir,
            "document": None,
            "sha256": None,
            "problems": [
                "creative.json is missing; make the project creative again to recreate it"
            ],
            "originals": assets.verify(workdir, {"assets": []}, full = False),
            "changes": changes.since(project_id, workdir),
        }
    except schema.SchemaError as exc:
        return {
            "projectId": project_id,
            "folder": workdir,
            "document": None,
            "sha256": None,
            "problems": [str(exc)],
            "originals": None,
            "changes": changes.since(project_id, workdir),
        }
    return {
        "projectId": project_id,
        "folder": workdir,
        "document": doc,
        "sha256": sha,
        "migrated": migrated,
        "problems": schema.validate(doc),
        "originals": assets.verify(workdir, doc, full = False),
        "changes": changes.since(project_id, workdir),
    }


def _save(project_id: str, workdir: str, doc: dict, expect: str) -> str:
    doc["updated"] = schema.now()
    try:
        sha = layout.write(workdir, doc, expect = expect)
    except layout.ConflictError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    except schema.SchemaError as exc:
        raise HTTPException(status_code = 422, detail = str(exc)) from None
    # Ganjalf's own write: not the user's edit to report later.
    changes.record(project_id, workdir)
    return sha


@router.post("/projects/{project_id}")
def make_creative(
    project_id: str,
    body: CreateRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """Make the project a Creative Studio project: folders, creative.json, protected originals.
    Nothing that exists is overwritten."""
    _owner(via_api_key, change = True)
    from storage import creative_db, studio_db

    workdir = _workdir(project_id)
    problems = protect.audit(workdir)
    if problems:
        raise HTTPException(status_code = 409, detail = "; ".join(problems))
    title = body.title or (studio_db.get_chat_project(project_id) or {}).get("name") or "Untitled"
    try:
        doc, sha, made = layout.init(workdir, title)
    except schema.SchemaError as exc:
        raise HTTPException(status_code = 422, detail = str(exc)) from None
    creative_db.register(project_id, workdir)
    protect.forget_cache()
    changes.record(project_id, workdir)
    return {**_state(project_id, workdir), "made": made}


@router.get("/projects/{project_id}")
def read_creative(project_id: str, current_subject: str = Depends(get_current_subject)) -> dict:
    _owner()
    return _state(project_id, _registered(project_id))


@router.patch("/projects/{project_id}")
def update_creative(
    project_id: str,
    body: UpdateRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """Change creative.json's own fields. ``expect`` is the sha256 read: a file edited since is not
    overwritten (409). Originals are added with /originals, never here."""
    _owner(via_api_key, change = True)
    workdir = _registered(project_id)
    unknown = sorted(set(body.changes) - set(EDITABLE))
    if unknown:
        raise HTTPException(status_code = 422, detail = f"not changed here: {', '.join(unknown)}")
    try:
        doc, sha, _ = layout.read(workdir)
    except (FileNotFoundError, schema.SchemaError) as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    if sha != body.expect:
        raise HTTPException(status_code = 409, detail = "creative.json changed since it was read")
    doc.update(body.changes)
    _save(project_id, workdir, doc, sha)
    return _state(project_id, workdir)


@router.post("/projects/{project_id}/originals")
def add_originals(
    project_id: str,
    body: ImportRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """Copy files on this machine into assets/source, or ``adopt`` files the user put there by hand."""
    _owner(via_api_key, change = True)
    workdir = _registered(project_id)
    try:
        doc, sha, _ = layout.read(workdir)
    except (FileNotFoundError, schema.SchemaError) as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    if sha != body.expect:
        raise HTTPException(status_code = 409, detail = "creative.json changed since it was read")
    try:
        added = assets.import_files(workdir, doc, body.paths)
        if body.adopt is not None:
            added += assets.adopt_unknown(workdir, doc, body.adopt)
    except (assets.AssetError, OSError) as exc:
        raise HTTPException(status_code = 422, detail = str(exc)) from None
    _save(project_id, workdir, doc, sha)
    return {"added": added, **_state(project_id, workdir)}


@router.post("/projects/{project_id}/originals/verify")
def verify_originals(
    project_id: str,
    body: VerifyRequest,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """Read the originals again and compare them with their recorded SHA-256."""
    _owner()
    workdir = _registered(project_id)
    try:
        doc, _, _ = layout.read(workdir)
    except (FileNotFoundError, schema.SchemaError) as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    return assets.verify(workdir, doc, full = body.full)


@router.get("/projects/{project_id}/changes")
def manual_changes(project_id: str, current_subject: str = Depends(get_current_subject)) -> dict:
    """What changed in the project's files since Ganjalf last wrote there."""
    _owner()
    workdir = _registered(project_id)
    return changes.since(project_id, workdir)


@router.post("/projects/{project_id}/timeline/from-media")
def timeline_from_media(
    project_id: str,
    body: FromMediaRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """Write the OTIO timeline that a media.json stands for. Clips without an end need ``durations``."""
    _owner(via_api_key, change = True)
    workdir = _registered(project_id)
    source = _inside(workdir, body.media)
    target = _inside(workdir, body.otio)
    if protect.refusal(target):
        raise HTTPException(status_code = 422, detail = protect.refusal(target))
    if os.path.exists(target) and not body.replace:
        raise HTTPException(
            status_code = 409, detail = f"{body.otio} exists; send replace to write over it"
        )
    import json

    from core.media import project as media

    try:
        with open(source, encoding = "utf-8") as handle:
            raw = json.load(handle)
        otio_dir = os.path.relpath(os.path.dirname(target), workdir).replace(os.sep, "/")
        built = otio.from_media(
            raw,
            dict(body.durations),
            name = os.path.splitext(os.path.basename(target))[0],
            otio_dir = otio_dir,
        )
        otio.write(target, built)
    except FileNotFoundError:
        raise HTTPException(status_code = 404, detail = f"{body.media} is not in the project") from None
    except (ValueError, media.ProjectError, otio.OtioError) as exc:
        raise HTTPException(status_code = 422, detail = str(exc)) from None
    changes.record(project_id, workdir)
    return {"written": body.otio, "tracks": [t["name"] for t in built["tracks"]["children"]]}
