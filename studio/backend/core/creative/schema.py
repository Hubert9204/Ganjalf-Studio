# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: ``creative.json``, the description of a creative project, and its versions.

A person edits it by hand as much as an agent does, so validation says what is wrong in words, keeps
whatever it does not know under ``extra`` instead of failing, and never rewrites a file just to tidy it.
A newer file than this code knows is read but not written: an older Ganjalf must not drop its fields.
"""

from __future__ import annotations

import copy
import datetime as _dt
import re
from typing import Any, Callable

from core.media.project import TITLE_STYLES

SCHEMA = "ganjalf.creative"
VERSION = 1
FILE = "creative.json"

PHASES = ("brief", "storyboard", "build", "sound", "qc", "delivery")
PHASE_STATES = ("pending", "in_progress", "waiting_approval", "done", "failed", "skipped")
SCENE_STATES = ("idea", "planned", "built", "approved")
ASSET_ORIGINS = ("source", "generated", "render")
ASSET_KINDS = ("video", "image", "audio", "font", "document", "other")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
MAX_SCENES = 500
MAX_ASSETS = 20000
MAX_TEXT = 20000
TOP_LEVEL = (
    "schema",
    "version",
    "title",
    "created",
    "updated",
    "brief",
    "style",
    "scenes",
    "assets",
    "timeline",
    "phases",
    "versions",
    "extra",
)


class SchemaError(ValueError):
    """What is wrong with creative.json, in words for whoever wrote it."""


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond = 0).isoformat()


def new_document(title: str) -> dict:
    stamp = now()
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "title": str(title or "Untitled").strip()[:200] or "Untitled",
        "created": stamp,
        "updated": stamp,
        "brief": {"goal": "", "audience": "", "duration_seconds": None, "formats": [], "notes": ""},
        "style": {"tone": "", "palette": [], "fonts": [], "references": [], "rules": []},
        "scenes": [],
        "assets": [],
        "timeline": {"otio": "timeline/main.otio", "media": None},
        "phases": [{"id": phase, "status": "pending", "updated": stamp} for phase in PHASES],
        "versions": [],
        "extra": {},
    }


# Migrations: VERSION n-1 -> n. A file without "version" is treated as version 0 (a hand-made start).
def _from_0(doc: dict) -> dict:
    base = new_document(doc.get("title") or "Untitled")
    for key in TOP_LEVEL:
        if key in doc and key not in ("schema", "version"):
            base[key] = doc[key]
    base["extra"] = {
        **{k: v for k, v in doc.items() if k not in TOP_LEVEL},
        **(doc.get("extra") or {}),
    }
    return base


MIGRATIONS: dict[int, Callable[[dict], dict]] = {0: _from_0}


def migrate(doc: Any) -> tuple[dict, bool]:
    """The document at VERSION, and whether anything changed. Raises SchemaError for what cannot be read."""
    if not isinstance(doc, dict):
        raise SchemaError("creative.json must be a JSON object")
    if doc.get("schema") not in (None, SCHEMA):
        raise SchemaError(
            f"creative.json is not a Ganjalf creative project (schema {doc.get('schema')!r})"
        )
    version = doc.get("version", 0)
    if not isinstance(version, int) or version < 0:
        raise SchemaError(f"version must be a whole number, not {version!r}")
    if version > VERSION:
        raise SchemaError(
            f"creative.json is version {version}, newer than this Ganjalf knows ({VERSION}); "
            "update Ganjalf to change it"
        )
    out, changed = copy.deepcopy(doc), False
    while out.get("version", 0) < VERSION:
        step = out.get("version", 0)
        out = MIGRATIONS[step](out)
        out["version"] = step + 1
        changed = True
    return out, changed


def _text(
    value: Any,
    where: str,
    problems: list[str],
    limit: int = MAX_TEXT,
) -> None:
    if value is not None and not isinstance(value, str):
        problems.append(f"{where} must be text")
    elif isinstance(value, str) and len(value) > limit:
        problems.append(f"{where} is longer than {limit} characters")


def _texts(value: Any, where: str, problems: list[str]) -> None:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        problems.append(f"{where} must be a list of texts")


def _relative(value: Any, where: str, problems: list[str]) -> None:
    """A path inside the project, written with forward slashes: never absolute, never through '..'."""
    if not isinstance(value, str) or not value.strip():
        problems.append(f"{where} must be a path inside the project")
        return
    path = value.replace("\\", "/")
    if (
        path.startswith("/")
        or re.match(r"^[A-Za-z]:", path)
        or ".." in path.split("/")
        or "\x00" in path
    ):
        problems.append(f"{where} must stay inside the project: {value!r}")


def soundtrack(raw: Any, assets: list, seconds: float) -> dict:
    """Canonical soundtrack for the approved storyboard, not a path or a generation request."""
    if not isinstance(raw, dict):
        raise SchemaError("music must be an object with an audio asset")
    aid = raw.get("asset")
    if not isinstance(aid, str) or not any(
        isinstance(a, dict) and a.get("id") == aid and a.get("kind") == "audio" for a in assets
    ):
        raise SchemaError("music.asset must name a registered audio asset")
    out = {"asset": aid}
    for key, low, high, default in (
        ("start", 0, 14400, 0),
        ("at", 0, seconds, 0),
        ("duration_seconds", 0.1, seconds, None),
        ("volume", 0.001, 8, 0.2),
    ):
        value = raw.get(key, default)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not low <= value <= high
        ):
            raise SchemaError(f"music.{key} must be a number from {low:g} to {high:g}")
        out[key] = round(float(value), 3)
    if out["at"] + out["duration_seconds"] > seconds + 0.001:
        raise SchemaError("music extends past the storyboard")
    if out["start"] + out["duration_seconds"] > 14400:
        raise SchemaError("music source range exceeds four hours")
    return out


def validate(doc: Any) -> list[str]:
    """Everything wrong with a VERSION document, as sentences. Empty when it is right."""
    problems: list[str] = []
    if not isinstance(doc, dict):
        return ["creative.json must be a JSON object"]
    if doc.get("schema") != SCHEMA:
        problems.append(f"schema must be {SCHEMA!r}")
    if doc.get("version") != VERSION:
        problems.append(f"version must be {VERSION}")
    unknown = sorted(set(doc) - set(TOP_LEVEL))
    if unknown:
        problems.append(f"unknown fields (put them under 'extra'): {', '.join(unknown)}")
    _text(doc.get("title"), "title", problems, 200)
    for key in ("created", "updated"):
        _text(doc.get(key), key, problems, 64)

    brief = doc.get("brief")
    if not isinstance(brief, dict):
        problems.append("brief must be an object")
    else:
        for key in ("goal", "audience", "notes"):
            _text(brief.get(key), f"brief.{key}", problems)
        seconds = brief.get("duration_seconds")
        if seconds is not None and (
            not isinstance(seconds, (int, float))
            or isinstance(seconds, bool)
            or not 0 < seconds <= 4 * 3600
        ):
            problems.append("brief.duration_seconds must be a number of seconds up to four hours")
        _texts(brief.get("formats", []), "brief.formats", problems)

    style = doc.get("style")
    if not isinstance(style, dict):
        problems.append("style must be an object")
    else:
        _text(style.get("tone"), "style.tone", problems)
        for key in ("palette", "fonts", "references", "rules"):
            _texts(style.get(key, []), f"style.{key}", problems)

    asset_ids: set[str] = set()
    assets = doc.get("assets")
    if not isinstance(assets, list) or len(assets) > MAX_ASSETS:
        problems.append(f"assets must be a list of at most {MAX_ASSETS}")
        assets = []
    for index, asset in enumerate(assets):
        where = f"assets[{index}]"
        if not isinstance(asset, dict):
            problems.append(f"{where} must be an object")
            continue
        aid = asset.get("id")
        if not isinstance(aid, str) or not _ID.match(aid):
            problems.append(f"{where}.id must be letters, digits, '.', '_' or '-'")
        elif aid in asset_ids:
            problems.append(f"{where}.id {aid!r} is used twice")
        else:
            asset_ids.add(aid)
        _relative(asset.get("path"), f"{where}.path", problems)
        if asset.get("origin") not in ASSET_ORIGINS:
            problems.append(f"{where}.origin must be one of {', '.join(ASSET_ORIGINS)}")
        if asset.get("kind") not in ASSET_KINDS:
            problems.append(f"{where}.kind must be one of {', '.join(ASSET_KINDS)}")
        sha = asset.get("sha256")
        if sha is not None and (not isinstance(sha, str) or not _SHA256.match(sha)):
            problems.append(f"{where}.sha256 must be 64 lowercase hex characters")
        if asset.get("origin") == "source":
            path = str(asset.get("path") or "").replace("\\", "/")
            if not path.startswith("assets/source/"):
                problems.append(f"{where}: an original must be under assets/source/")
            if sha is None:
                problems.append(f"{where}: an original needs its sha256")

    scenes = doc.get("scenes")
    if not isinstance(scenes, list) or len(scenes) > MAX_SCENES:
        problems.append(f"scenes must be a list of at most {MAX_SCENES}")
        scenes = []
    scene_ids: set[str] = set()
    for index, scene in enumerate(scenes):
        where = f"scenes[{index}]"
        if not isinstance(scene, dict):
            problems.append(f"{where} must be an object")
            continue
        sid = scene.get("id")
        if not isinstance(sid, str) or not _ID.match(sid):
            problems.append(f"{where}.id must be letters, digits, '.', '_' or '-'")
        elif sid in scene_ids:
            problems.append(f"{where}.id {sid!r} is used twice")
        else:
            scene_ids.add(sid)
        _text(scene.get("title"), f"{where}.title", problems, 300)
        _text(scene.get("description"), f"{where}.description", problems)
        if scene.get("title_style", "outline") not in TITLE_STYLES:
            problems.append(f"{where}.title_style must be outline or contrast")
        seconds = scene.get("duration_seconds")
        if seconds is not None and (
            not isinstance(seconds, (int, float))
            or isinstance(seconds, bool)
            or not 0 < seconds <= 4 * 3600
        ):
            problems.append(f"{where}.duration_seconds must be a positive number of seconds")
        if scene.get("status", "idea") not in SCENE_STATES:
            problems.append(f"{where}.status must be one of {', '.join(SCENE_STATES)}")
        used = scene.get("assets", [])
        if not isinstance(used, list):
            problems.append(f"{where}.assets must be a list of asset ids")
        else:
            for aid in used:
                if aid not in asset_ids:
                    problems.append(f"{where}.assets names {aid!r}, which is not in assets")

    timeline = doc.get("timeline")
    if not isinstance(timeline, dict):
        problems.append("timeline must be an object")
    else:
        if timeline.get("otio") is not None:
            _relative(timeline.get("otio"), "timeline.otio", problems)
        if timeline.get("media") is not None:
            _relative(timeline.get("media"), "timeline.media", problems)
        if timeline.get("music") is not None:
            seconds = sum(
                float(scene["duration_seconds"])
                for scene in scenes
                if isinstance(scene, dict)
                and isinstance(scene.get("duration_seconds"), (int, float))
                and not isinstance(scene["duration_seconds"], bool)
                and 0 < scene["duration_seconds"] <= 4 * 3600
            )
            try:
                if timeline["music"] != soundtrack(timeline["music"], assets, seconds):
                    problems.append(
                        "timeline.music must contain its canonical asset, start, at, duration_seconds and volume"
                    )
            except SchemaError as exc:
                problems.append(str(exc))

    phases = doc.get("phases")
    if not isinstance(phases, list):
        problems.append("phases must be a list")
    else:
        seen = set()
        for index, phase in enumerate(phases):
            where = f"phases[{index}]"
            if not isinstance(phase, dict) or phase.get("id") not in PHASES:
                problems.append(f"{where}.id must be one of {', '.join(PHASES)}")
                continue
            if phase["id"] in seen:
                problems.append(f"{where}: phase {phase['id']!r} is listed twice")
            seen.add(phase["id"])
            if phase.get("status") not in PHASE_STATES:
                problems.append(f"{where}.status must be one of {', '.join(PHASE_STATES)}")

    versions = doc.get("versions")
    if not isinstance(versions, list):
        problems.append("versions must be a list")
    else:
        for index, version in enumerate(versions):
            where = f"versions[{index}]"
            if not isinstance(version, dict) or not isinstance(version.get("files", {}), dict):
                problems.append(f"{where} must be an object with files")
                continue
            for path, sha in version.get("files", {}).items():
                _relative(path, f"{where}.files key", problems)
                if not isinstance(sha, str) or not _SHA256.match(sha):
                    problems.append(f"{where}.files[{path!r}] must be a sha256")

    if not isinstance(doc.get("extra", {}), dict):
        problems.append("extra must be an object")
    else:
        apps = (doc.get("extra") or {}).get("apps")
        if isinstance(apps, dict) and "engine" in apps:
            if apps["engine"] not in ("auto", "filmcraft", "ffmpeg"):
                problems.append("extra.apps.engine must be auto, filmcraft or ffmpeg")
    return problems


def check(doc: Any) -> dict:
    """The migrated, valid document, or SchemaError listing everything wrong."""
    migrated, _ = migrate(doc)
    problems = validate(migrated)
    if problems:
        raise SchemaError("; ".join(problems))
    return migrated
