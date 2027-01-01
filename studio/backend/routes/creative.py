# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio over HTTP: make a project creative, read and change creative.json, bring in
originals, check them, and turn a media.json into the OTIO timeline.

Owner only: a creative project is a folder on this machine. Changes come from the app, not an API key,
because importing originals reads paths on this machine.
"""

from __future__ import annotations

import json
import os
from typing import Annotated, Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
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


class InstallAppsRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    apps: list[str] = Field(min_length = 1, max_length = 50)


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
    from core.creative.pipeline import variants
    return {
        "projectId": project_id,
        "folder": workdir,
        "document": doc,
        "sha256": sha,
        "migrated": migrated,
        "problems": schema.validate(doc),
        "originals": assets.verify(workdir, doc, full = False),
        "variants": variants.catalog(workdir, doc),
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


# --- creative apps (core/creative/apps) ------------------------------------------------------------


class GrantRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    gpu: Optional[bool] = None
    outsideProject: Optional[list[str]] = Field(default = None, max_length = 50)


class RunRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    capability: str = Field(max_length = 64)
    app: Optional[str] = Field(default = None, max_length = 32)
    params: dict[str, Any] = Field(default_factory = dict)


_APPS = ("filmcraft", "ffmpeg")
_SPECIALTY_APPS = (
    "soundcraft",
    "photocraft",
    "effectcraft",
    "vectorcraft",
    "designcraft",
    "lightcraft",
)


def _app(app: str) -> str:
    if app not in _APPS:
        raise HTTPException(status_code = 404, detail = f"No creative app {app!r}")
    return app


@router.get("/apps")
def list_apps(fresh: bool = False, current_subject: str = Depends(get_current_subject)) -> dict:
    """Each app: installed or not, version, where from, its capabilities now and why one is off, grants."""
    _owner()
    from core.creative.apps import batch, contract, registry

    # Read before the apps: an install that ends between the two is still followed, never missed.
    installs = batch.status()
    return {
        "contract": contract.VERSION,
        "apps": registry.apps_now(fresh = fresh),
        "installs": installs,
    }


@router.post("/apps/install")
def install_apps(
    payload: InstallAppsRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """Install several apps, one after the other, here on the server. The list tells how far it is."""
    _owner(via_api_key, change = True)
    from core.creative.apps import batch

    try:
        return batch.start(payload.apps)
    except ValueError as exc:
        raise HTTPException(status_code = 422, detail = f"Ganjalf does not install: {exc}") from None


@router.delete("/apps/install")
def stop_installing_apps(
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """Take back the ones that have not begun; the one being installed is finished."""
    _owner(via_api_key, change = True)
    from core.creative.apps import batch

    return batch.stop()


@router.post("/apps/{app}/install")
def install_app(
    app: str,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """Download the pinned version, check its SHA-256, unpack it outside every project."""
    _owner(via_api_key, change = True)
    from core.creative.apps import install, registry

    if app in ("build123d", "platformio"):
        from core.creative.cad import install as cad_install
        from core.engineering import firmware_install

        try:
            manifest = (cad_install if app == "build123d" else firmware_install).install()
        except install.InstallError as exc:
            raise HTTPException(status_code = 422, detail = str(exc)) from None
        except OSError as exc:
            raise HTTPException(status_code = 502, detail = f"the install failed: {exc}") from None
        registry.forget()
        return {"installed": manifest}
    if app in ("gamekit", "gamekit-real"):
        from core.games import install as game_install
        from core.games import real as game_pack

        # Hundreds of megabytes: it goes on after this answer, and the list shows how far it is.
        problem = (game_install if app == "gamekit" else game_pack).start()
        registry.forget()
        if problem:
            raise HTTPException(status_code = 422, detail = problem)
        return {"installed": None, "started": True}
    if app not in (*_APPS, *_SPECIALTY_APPS):
        raise HTTPException(status_code = 404, detail = f"No creative app {app!r}")
    if app not in install.PINNED:
        raise HTTPException(
            status_code = 409, detail = f"{app} comes with the system; Ganjalf does not install it"
        )
    try:
        manifest = install.install(app)
    except install.InstallError as exc:
        raise HTTPException(status_code = 422, detail = str(exc)) from None
    except OSError as exc:
        raise HTTPException(status_code = 502, detail = f"the download failed: {exc}") from None
    registry.forget()
    return {"installed": manifest, "verify": install.verify(app)}


@router.get("/apps/{app}/grants")
def read_grants(app: str, current_subject: str = Depends(get_current_subject)) -> dict:
    """What the user granted the app, and every change of it, newest first."""
    _owner()
    from storage import creative_db

    return {**creative_db.grants(_app(app)), "log": creative_db.grant_log(app)}


@router.put("/apps/{app}/grants")
def change_grants(
    app: str,
    body: GrantRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """Grant or revoke the GPU, and the folders outside projects the app may read (never write)."""
    _owner(via_api_key, change = True)
    from core.creative.apps import registry
    from core.inference.os_sandbox import overlaps_studio_state
    from storage import creative_db

    folders = None
    if body.outsideProject is not None:
        folders = []
        home = os.path.realpath(os.path.expanduser("~"))
        for given in body.outsideProject:
            real = os.path.realpath(os.path.expanduser(given))
            if not os.path.isabs(given) or not os.path.isdir(real):
                raise HTTPException(
                    status_code = 422, detail = f"{given} is not a folder on this machine"
                )
            if real in (os.path.dirname(real), home) or overlaps_studio_state(real):
                raise HTTPException(
                    status_code = 422, detail = f"{given} is too broad, or holds Ganjalf's own state"
                )
            folders.append(real)
    changed = creative_db.set_grants(_app(app), gpu = body.gpu, outside_project = folders)
    registry.forget()
    return {**changed, "log": creative_db.grant_log(app)}


@router.post("/projects/{project_id}/apps/run")
def run_capability(
    project_id: str,
    body: RunRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """Run one capability on the project with the app Ganjalf picks, or the one named."""
    _owner(via_api_key, change = True)
    from core.creative.apps import service

    workdir = _registered(project_id)
    result = service.run(body.capability, body.params, workdir, app = body.app)
    changes.record(project_id, workdir)
    return result.as_dict()


# --- the desktop bridge (core/creative/apps/desktop.py) ---------------------------------------------


class DesktopRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    device: Optional[str] = Field(default = None, max_length = 200)
    root: str = Field(default = "", max_length = 64)
    folder: str = Field(default = "", max_length = 1024)


class DesktopStart(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    project: Optional[str] = Field(default = None, max_length = 500)


@router.get("/projects/{project_id}/desktop")
def read_desktop(project_id: str, current_subject: str = Depends(get_current_subject)) -> dict:
    """Where the project is on a desktop, whether that device is connected and opened its bridge."""
    _owner()
    _registered(project_id)
    from core.creative.apps import desktop

    return desktop.describe(project_id)


@router.put("/projects/{project_id}/desktop")
def link_desktop(
    project_id: str,
    body: DesktopRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """Link the project to a folder of a connected device (``device`` null unlinks it). The folder must
    be one the user allowed there, and must hold this very project."""
    _owner(via_api_key, change = True)
    _registered(project_id)
    from core.creative.apps import desktop
    from core.devices import links
    from core.devices.ganjalf_device import Refused, check_path
    from storage import creative_db
    from utils.account_context import current_account_id

    if body.device is None:
        creative_db.set_desktop(project_id, None)
        return desktop.describe(project_id)
    link = links.live(body.device)
    if link is None or link.account.account_id != current_account_id():
        raise HTTPException(status_code = 409, detail = "That device is not connected now")
    if not any(root["id"] == body.root and root["there"] for root in link.roots):
        raise HTTPException(status_code = 422, detail = "That folder is not one the device allows")
    if body.folder:
        try:
            check_path(body.folder)
        except Refused as exc:
            raise HTTPException(status_code = 422, detail = str(exc)) from None
    creative_db.set_desktop(project_id, body.device, body.root, body.folder)
    return desktop.describe(project_id)


@router.post("/projects/{project_id}/desktop/start")
def start_desktop(
    project_id: str,
    body: DesktopStart,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """Have the desktop open FilmCraft on this project, through its bridge."""
    _owner(via_api_key, change = True)
    workdir = _registered(project_id)
    from core.creative.apps.contract import CapabilityError
    from core.creative.apps.desktop import FilmCraftDesktop

    try:
        return FilmCraftDesktop(workdir, project_id).start(body.project)
    except CapabilityError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None


@router.post("/projects/{project_id}/desktop/stop")
def stop_desktop(
    project_id: str,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    _owner(via_api_key, change = True)
    workdir = _registered(project_id)
    from core.creative.apps.contract import CapabilityError
    from core.creative.apps.desktop import FilmCraftDesktop

    try:
        return FilmCraftDesktop(workdir, project_id).stop()
    except CapabilityError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None


# --- generation (M5, core/creative/generation/) ------------------------------------------------------


class GenerationSettingsRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    kinds: Optional[dict[str, Any]] = None
    limits: Optional[dict[str, Any]] = None


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    kind: str = Field(max_length = 16)
    params: dict[str, Any]
    local: bool = False
    confirmation: Optional[str] = Field(default = None, max_length = 64)


class EstimateRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    kind: str = Field(max_length = 16)
    params: dict[str, Any]
    local: bool = False


class ConfirmationAnswer(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    approve: bool


def _check_providers(body: GenerationSettingsRequest) -> None:
    """A remote setting names a connection the user already configured in Ganjalf."""
    from storage import providers_db
    for kind, values in (body.kinds or {}).items():
        remote = values.get("remote") if isinstance(values, dict) else None
        if isinstance(remote, dict) and remote.get("provider_id"):
            if providers_db.get_provider(str(remote["provider_id"])) is None:
                raise HTTPException(
                    status_code = 422,
                    detail = f"kinds.{kind}.remote: no connection {remote['provider_id']!r} is configured",
                )


def _save_generation_settings(scope: str, body: GenerationSettingsRequest) -> dict:
    from core.creative.generation import settings as gen_settings
    _check_providers(body)
    try:
        return gen_settings.save(scope, body.model_dump(exclude_none = True))
    except gen_settings.SettingsError as exc:
        raise HTTPException(status_code = 422, detail = str(exc)) from None


@router.get("/generation/settings")
def read_generation_settings(current_subject: str = Depends(get_current_subject)) -> dict:
    _owner()
    from core.creative.generation import settings as gen_settings
    return {
        "settings": gen_settings.account_settings(),
        "stored": gen_settings.stored(gen_settings.GLOBAL),
    }


@router.put("/generation/settings")
def change_generation_settings(
    body: GenerationSettingsRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """The account's generation settings: mode and model per kind, the provider, the limits."""
    _owner(via_api_key, change = True)
    from core.creative.generation import settings as gen_settings

    return {"settings": _save_generation_settings(gen_settings.GLOBAL, body)}


@router.get("/projects/{project_id}/generation/settings")
def read_project_generation_settings(
    project_id: str, current_subject: str = Depends(get_current_subject)
) -> dict:
    _owner()
    _registered(project_id)
    from core.creative.generation import settings as gen_settings

    return {
        "settings": gen_settings.project_settings(project_id),
        "stored": gen_settings.stored(project_id),
    }


@router.put("/projects/{project_id}/generation/settings")
def change_project_generation_settings(
    project_id: str,
    body: GenerationSettingsRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """This project's own settings, over the account's; the month limit stays the account's."""
    _owner(via_api_key, change = True)
    _registered(project_id)
    return {"settings": _save_generation_settings(project_id, body)}


@router.post("/projects/{project_id}/generation/estimate")
def estimate_generation(
    project_id: str,
    body: EstimateRequest,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    _owner()
    _registered(project_id)
    from core.creative.generation import service

    try:
        return service.estimate(project_id, body.kind, body.params, force_local = body.local)
    except service.GenerationError as exc:
        raise HTTPException(status_code = 422, detail = str(exc)) from None


@router.post("/projects/{project_id}/generation/run")
def run_generation(
    project_id: str,
    body: GenerateRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """Generate one image or voice line into the project, by the same rules as the agent's tool."""
    _owner(via_api_key, change = True)
    workdir = _registered(project_id)
    from core.creative.generation import service

    try:
        return service.generate(
            project_id,
            workdir,
            body.kind,
            body.params,
            confirmation = body.confirmation,
            force_local = body.local,
            by = "user",
        )
    except service.GenerationError as exc:
        raise HTTPException(status_code = 422, detail = str(exc)) from None


@router.get("/projects/{project_id}/generation/confirmations")
def list_confirmations(
    project_id: str,
    state: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    _owner()
    _registered(project_id)
    from storage import creative_db

    return {"confirmations": creative_db.confirmations(project_id = project_id, state = state)}


@router.post("/projects/{project_id}/generation/confirmations/{confirmation_id}")
def answer_confirmation(
    project_id: str,
    confirmation_id: str,
    body: ConfirmationAnswer,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """The user approves or declines a cost over the limits. From the app only: never an API key."""
    _owner(via_api_key, change = True)
    _registered(project_id)
    from core.creative.generation import service

    try:
        return {
            "confirmation": service.decide_confirmation(project_id, confirmation_id, body.approve)
        }
    except service.GenerationError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None


@router.get("/generation/spending")
def read_spending(current_subject: str = Depends(get_current_subject)) -> dict:
    _owner()
    from core.creative.generation import service, settings as gen_settings
    from storage import creative_db

    month = service.month_now()
    return {
        "month": month,
        "spent_month_usd": creative_db.spent_usd(month = month),
        "limits": gen_settings.account_settings()["limits"],
        "recent": creative_db.generations(limit = 50),
    }


# --- pipeline (M6, core/creative/pipeline/) --------------------------------------------------------


class StoryboardApproval(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    code: str = Field(default = "", max_length = 16)
    request_token: Optional[str] = Field(default = None, min_length = 64, max_length = 64)
    expect: Optional[str] = Field(default = None, min_length = 64, max_length = 64)


@router.get("/projects/{project_id}/pipeline")
def read_pipeline(project_id: str, current_subject: str = Depends(get_current_subject)) -> dict:
    _owner()
    workdir = _registered(project_id)
    from core.creative.pipeline import director

    return director.status(workdir)


@router.post("/projects/{project_id}/pipeline/approve")
def approve_storyboard(
    project_id: str,
    body: StoryboardApproval,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    """The user approves the storyboard from the app (the interface of M7). Never with an API key."""
    _owner(via_api_key, change = True)
    workdir = _registered(project_id)
    from core.creative.pipeline import director

    if body.request_token is not None and body.expect is None:
        raise HTTPException(status_code = 422, detail = "Review the storyboard before approving")
    try:
        return {
            "approved": director.approve(
                workdir,
                body.code,
                by = "user (app)",
                via_app = True,
                request_token = body.request_token,
                expected_sha = body.expect,
            )
        }
    except (director.PipelineError, layout.ConflictError) as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None


# --- project media and quality report (M7) ---------------------------------------------------------


_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
}


@router.get("/projects/{project_id}/assets/{asset_id}/file")
def creative_asset_file(
    project_id: str,
    asset_id: str,
    current_subject: str = Depends(get_current_subject),
) -> FileResponse:
    """Serve only registered media, never arbitrary workspace paths or linked files."""
    _owner()
    workdir = _registered(project_id)
    try:
        doc, _, _ = layout.read(workdir)
    except (FileNotFoundError, schema.SchemaError) as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    if schema.validate(doc):
        raise HTTPException(status_code = 409, detail = "The creative project is not valid")
    asset = next((item for item in doc.get("assets", []) if item.get("id") == asset_id), None)
    if asset is None:
        raise HTTPException(status_code = 404, detail = "No such asset")
    rel = asset["path"].replace("\\", "/")
    if not rel.startswith(("assets/source/", "assets/generated/", "renders/", "deliver/")):
        raise HTTPException(status_code = 422, detail = "Not a creative media path")
    path = _inside(workdir, rel)
    if path != os.path.abspath(os.path.join(workdir, *rel.split("/"))):
        raise HTTPException(status_code = 422, detail = "Linked media is not served")
    kind = _MEDIA_TYPES.get(os.path.splitext(path)[1].lower())
    if not kind:
        raise HTTPException(status_code = 415, detail = "This media format cannot be previewed")
    if not os.path.isfile(path):
        raise HTTPException(status_code = 404, detail = "The asset is missing")
    return FileResponse(
        path,
        media_type = kind,
        filename = os.path.basename(path),
        headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


@router.get("/projects/{project_id}/variants/{sequence}/file")
def creative_variant_file(
    project_id: str,
    sequence: str,
    current_subject: str = Depends(get_current_subject),
) -> FileResponse:
    """Owner-only preview of an exact independent draft, never arbitrary project files."""
    _owner()
    workdir = _registered(project_id)
    from core.creative.pipeline import variants

    try:
        file = variants.preview_file(workdir, sequence)
    except variants.VariantError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    return FileResponse(
        str(file),
        media_type = "video/mp4",
        filename = f"{sequence}.mp4",
        headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


@router.get("/projects/{project_id}/qc")
def creative_quality_report(
    project_id: str, current_subject: str = Depends(get_current_subject)
) -> dict:
    _owner()
    workdir = _registered(project_id)
    from core.creative.pipeline import human_review

    try:
        consent = human_review.voice_consent_request(workdir)
    except human_review.ReviewError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    response = {"voice_consent": consent} if consent else {}
    path = _inside(workdir, "qc/report.json")
    if path != os.path.join(workdir, "qc", "report.json"):
        raise HTTPException(status_code = 422, detail = "Linked quality reports are not served")
    try:
        with open(path, "rb") as handle:
            raw = handle.read(1024 * 1024 + 1)
    except FileNotFoundError:
        return {**response, "report": None}
    if len(raw) > 1024 * 1024:
        raise HTTPException(status_code = 422, detail = "The quality report is too large")
    try:
        report = json.loads(raw)
        if not isinstance(report, dict):
            raise ValueError("not an object")
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(status_code = 409, detail = "The quality report is not valid yet") from exc
    found = human_review.current(workdir, verify_draft = False)
    if found and found[1] == report:
        candidate, _ = found
        return {
            **response,
            "report": report,
            "review_request": {
                "token": candidate["token"],
                "draft_sha": candidate["draft_sha"],
                "pending": candidate["pending"],
                "answered": bool(candidate.get("evidence")),
            },
        }
    return {**response, "report": report}


class VoiceConsent(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    scope: str = Field(min_length = 64, max_length = 64)
    authorize: Literal[True]


@router.post("/projects/{project_id}/qc/voice-consent")
def submit_voice_consent(
    project_id: str,
    body: VoiceConsent,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    _owner(via_api_key, change = True)
    from core.creative.pipeline import human_review
    try:
        return {
            "voice_consent": human_review.attest_voice_consent(_registered(project_id), body.scope)
        }
    except (human_review.ReviewError, OSError) as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None


class HumanEvidence(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    token: str = Field(min_length = 64, max_length = 64)
    evidence: dict[int, str] = Field(min_length = 1, max_length = 40)


@router.post("/projects/{project_id}/qc/evidence")
def submit_human_evidence(
    project_id: str,
    body: HumanEvidence,
    current_subject: str = Depends(get_current_subject),
    via_api_key: Annotated[bool, Depends(authenticated_via_api_key)] = False,
) -> dict:
    _owner(via_api_key, change = True)
    from core.creative.pipeline import human_review
    try:
        return {"review": human_review.attest(_registered(project_id), body.token, body.evidence)}
    except human_review.ReviewError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None


@router.get("/projects/{project_id}/qc/draft")
def preview_reviewed_draft(
    project_id: str,
    token: str,
    current_subject: str = Depends(get_current_subject),
) -> FileResponse:
    _owner()
    from core.creative.pipeline import human_review

    try:
        path = human_review.preview(_registered(project_id), token)
    except human_review.ReviewError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    return FileResponse(
        path,
        media_type = "video/mp4",
        filename = "draft.mp4",
        headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )
