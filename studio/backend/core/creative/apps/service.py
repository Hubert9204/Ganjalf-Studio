# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: one call for a capability, whatever app serves it. What the ``creative_app`` tool runs.

An explicitly requested app serves the capability if it can. Otherwise the project's strict
engine preference or the first complete pipeline engine is selected (legacy extra.apps.prefer,
then FilmCraft and FFmpeg). An unavailable capability never silently switches editors.
Only in a Creative Studio project: elsewhere there are no originals to protect and no app project.
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from .. import layout, protect
from . import contract, registry, specialty, install
from .contract import CapabilityError, Result

DEFAULT_ORDER = ("filmcraft", "ffmpeg")
# A pipeline may not import into one editor and inspect or export another editor's project.
PIPELINE_CAPABILITIES = ("timeline.import_otio", "media.export", "timeline.inspect")
# Asked for by name only: it acts in a window the user may be looking at.
DESKTOP = "filmcraft-desktop"

TOOL = {
    "type": "function",
    "function": {
        "name": "creative_app",
        "description": (
            "Use a creative app on this Creative Studio project, through one contract that every app "
            "follows: the same call works with FilmCraft or FFmpeg. Capabilities: timeline.import_otio "
            "(load timeline/main.otio into the app's project file), timeline.export_otio, timeline.edit "
            "(titles over clips; op title, clip index, text, optional title_style outline or contrast; "
            "for persistent storyboard edits use creative_scene), frame.render (one frame to a PNG, to look at it), media.export (the film, "
            "into renders/), timeline.inspect (read timeline, frame, clips and title bounds). With app 'filmcraft-desktop', in the FilmCraft window the user opened "
            "through the desktop bridge, also app.screenshot and app.state. Headless apps run in the "
            "sandbox. Specialty capabilities use the matching app, independent of the timeline preference: "
            "audio.mix (SoundCraft; name, seconds, tracks [{file, gain_db, at}]), "
            "photo.sharpen (PhotoCraft; name, file, amount), graphics.title_card (EffectCraft; name, text, width, height, font_size). "
            "Each creates a new editable project and media under assets/generated, not an approved delivery. "
            "Pass register_asset: true to append the verified result as a new project asset with input "
            "provenance and return asset_id. Requires registered inputs; audio registration "
            "accepts imported audio originals and music or sounds made here with creative_generate (not generated voices). Registration never assigns "
            "an asset to a scene and may invalidate previous QC evidence. "
            "Headless apps write only inside the project, never in "
            "assets/source (the user's originals). Leave 'app' out to use the project's engine preference, or automatic selection."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "capability": {"type": "string", "enum": list(contract.CAPABILITIES)},
                "app": {
                    "type": "string",
                    "enum": [*DEFAULT_ORDER, *specialty.APP_CAPABILITIES, DESKTOP],
                },
                "params": {
                    "type": "object",
                    "description": (
                        "project (the app's project file; default apps/<app>/main.*), otio, replace, "
                        "ops [{op: 'title', clip: index, text}], seconds, out, format ('h264'), hardware_encoding; "
                        "specialty operations: name, tracks, file, amount, text, width, height, font_size, register_asset (boolean)"
                    ),
                },
            },
            "required": ["capability"],
        },
    },
}


def _settings(workdir: str) -> dict:
    try:
        doc, _, _ = layout.read(workdir)
        settings = (doc.get("extra") or {}).get("apps")
        return settings if isinstance(settings, dict) else {}
    except Exception:  # noqa: BLE001 - no readable project: use automatic selection
        return {}


def _preference(workdir: str) -> tuple[str, ...]:
    try:
        prefer = _settings(workdir).get("prefer")
        if isinstance(prefer, list) and all(isinstance(p, str) for p in prefer):
            return tuple(
                dict.fromkeys([*[p for p in prefer if p in DEFAULT_ORDER], *DEFAULT_ORDER])
            )
    except Exception:  # noqa: BLE001 - no readable preference: the default order
        pass
    return DEFAULT_ORDER


def choose(
    capability: str,
    workdir: str,
    wanted: Optional[str] = None,
    found: Optional[dict] = None,
) -> str:
    named = wanted or specialty.CAPABILITY_APPS.get(capability) or _selected(workdir)
    if found is None:
        found = registry.of(*((named,) if named else DEFAULT_ORDER))
    wanted = named or choose_timeline(workdir, found = found)
    entry = (found.get(wanted) or {}).get("capabilities", {}).get(capability)
    if entry is None:
        raise CapabilityError(f"{wanted} does not serve {capability}")
    if not entry["ok"]:
        raise CapabilityError(f"{wanted} cannot do {capability} now: {entry['reason']}")
    return wanted


def _selected(workdir: str) -> Optional[str]:
    engine = _settings(workdir).get("engine")
    return engine if engine in DEFAULT_ORDER else None


def choose_timeline(workdir: str, *, found: Optional[dict] = None) -> str:
    """Resolve the complete pipeline once; an explicit preference never silently falls back."""
    found = found if found is not None else registry.of(*DEFAULT_ORDER)
    selected = _selected(workdir)
    order = (selected,) if selected else _preference(workdir)
    reasons = []
    for name in order:
        capabilities = (found.get(name) or {}).get("capabilities", {})
        missing = []
        for cap in PIPELINE_CAPABILITIES:
            entry = capabilities.get(cap) or {}
            if not entry.get("ok"):
                missing.append(f"{cap}: {entry.get('reason') or 'not available'}")
        if not missing:
            return name
        reasons.append(f"{name}: {', '.join(missing)}")
    raise CapabilityError(f"no complete timeline engine is available ({'; '.join(reasons)})")


def adapter(name: str, workdir: str):
    if name == "filmcraft":
        from .filmcraft import FilmCraft

        cli, _ = registry.filmcraft_cli()
        if cli is None:
            raise CapabilityError("FilmCraft is not installed")
        return FilmCraft(workdir, cli)
    if name == "ffmpeg":
        from .ffmpeg import Ffmpeg
        return Ffmpeg(workdir)
    raise CapabilityError(f"there is no app {name!r}")


METHODS = {
    "timeline.import_otio": "import_otio",
    "timeline.export_otio": "export_otio",
    "timeline.edit": "edit",
    "frame.render": "render_frame",
    "media.export": "export",
    "timeline.inspect": "inspect",
    "app.screenshot": "screenshot",
    "app.state": "state",
}


def run(
    capability: str,
    params: Any,
    workdir: str,
    *,
    app: Optional[str] = None,
    found: Optional[dict] = None,
) -> Result:
    """The capability's result; a Result with ok False, never an exception, for what could not run."""
    name = app or "?"
    try:
        if not protect.is_creative(workdir):
            raise CapabilityError("this is not a Creative Studio project")
        checked = contract.check(capability, params if params is not None else {})
        wanted = app or (params or {}).get("app")
        if wanted == DESKTOP:
            if capability in specialty.CAPABILITY_APPS:
                raise CapabilityError(f"{DESKTOP} does not serve {capability}")
            from storage import creative_db

            from .desktop import FilmCraftDesktop

            name = DESKTOP
            project_id = creative_db.project_for_workdir(os.path.realpath(workdir))
            if project_id is None:
                raise CapabilityError("this project is not registered as a Creative Studio project")
            served = getattr(FilmCraftDesktop(workdir, project_id), METHODS[capability], None)
            if served is None:
                raise CapabilityError(f"{DESKTOP} does not serve {capability}")
            return served(checked)
        if capability in contract.DESKTOP_ONLY:
            raise CapabilityError(
                f"{capability} needs an app with a window: ask for app {DESKTOP!r}"
            )
        name = choose(capability, workdir, wanted, found)
        if capability in specialty.CAPABILITY_APPS:
            if name != specialty.CAPABILITY_APPS[capability]:
                raise CapabilityError(f"{name} does not serve {capability}")
            checked_install = install.verify(name)
            if not checked_install.get("intact"):
                raise CapabilityError(f"{name} pinned installation is unavailable or changed")
            return specialty.execute(name, checked_install["cli"], workdir, checked)
        served = getattr(adapter(name, workdir), METHODS[capability], None)
        if served is None:
            raise CapabilityError(f"{name} does not serve {capability}")
        return served(checked)
    except CapabilityError as exc:
        return Result(False, capability, name, error = str(exc))
    except Exception as exc:  # noqa: BLE001 - an app's fault is the caller's answer, not a crash
        from core.inference.os_sandbox import SandboxUnavailableError
        if isinstance(exc, SandboxUnavailableError):
            return Result(
                False, capability, name, error = f"the app cannot start in the sandbox here: {exc}"
            )
        return Result(False, capability, name, error = f"{type(exc).__name__}: {exc}")


def tool(arguments: Any, workdir: str) -> str:
    """The creative_app tool."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return "Error: creative_app arguments are not valid JSON"
    if not isinstance(arguments, dict):
        return "Error: creative_app needs an object with a capability"
    params = arguments.get("params") or {}
    result = run(str(arguments.get("capability") or ""), params, workdir, app = arguments.get("app"))
    return result.text()


def offered(workdir: Optional[str]) -> bool:
    try:
        return bool(workdir) and os.path.isdir(workdir) and protect.is_creative(workdir)
    except Exception:  # noqa: BLE001 - no tool rather than a broken chat
        return False
