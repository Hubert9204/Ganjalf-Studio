# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: which creative apps are on this machine and what each one can do right now.

Nothing is assumed from a version number: the app is asked, in the sandbox, for its version, its command
list and its MCP tools, and a capability is on only if every command and tool it uses is there and the
version is in the range Ganjalf was tested with. Each capability that is off says why.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

from . import install
from .contract import CAPABILITIES, DESKTOP_ONLY

HEADLESS = tuple(
    cap
    for cap in CAPABILITIES
    if cap not in DESKTOP_ONLY and cap.split(".")[0] in ("timeline", "frame", "media")
)

# What each FilmCraft capability uses: commands, and MCP tools.
FILMCRAFT_NEEDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "timeline.import_otio": (
        (
            "file.import",
            "file.saveAs",
            "graphics.newText",
            "graphics.set",
            "sequence.settings",
            "clip.fitToFrame",
            "clip.audioGain",
        ),
        ("command_run", "sequence_inspect"),
    ),
    "timeline.export_otio": (("file.exportOtio",), ("command_run",)),
    "timeline.edit": (
        ("graphics.newText", "graphics.set", "file.save"),
        ("command_run", "sequence_inspect"),
    ),
    "frame.render": ((), ("render_frame",)),
    "media.export": (("file.exportMedia",), ("command_run",)),
    "timeline.inspect": (("graphics.list",), ("command_run", "sequence_inspect")),
}
_CACHE_SECONDS = 60.0
_lock = threading.Lock()
_cache: dict[str, tuple[float, dict]] = {}
_specialty_cache: dict[str, tuple[str, dict]] = {}
_sweep = threading.Lock()  # one round of questions at a time
_latest: dict[str, dict] = {}  # each app's last answer
_pending: set[str] = set()  # the apps being asked now
logger = logging.getLogger(__name__)


def _version_tuple(text: str) -> tuple[int, ...]:
    found = re.search(r"(\d+)\.(\d+)\.(\d+)", text or "")
    return tuple(int(x) for x in found.groups()) if found else ()


def in_range(version: str, spec: str) -> bool:
    """'>=0.21.0,<0.22.0' style ranges."""
    have = _version_tuple(version)
    if not have:
        return False
    for part in spec.split(","):
        part = part.strip()
        op = re.match(r"(>=|<=|<|>|==)", part)
        if not op:
            continue
        want = _version_tuple(part)
        sign = op.group(1)
        if not {
            ">=": have >= want,
            "<=": have <= want,
            "<": have < want,
            ">": have > want,
            "==": have == want,
        }[sign]:
            return False
    return True


def _scratch() -> str:
    os.makedirs(install.apps_root(), exist_ok = True)
    return tempfile.mkdtemp(prefix = ".probe-", dir = install.apps_root())


def filmcraft_cli() -> tuple[Optional[str], str]:
    """(path, where it comes from): Ganjalf's own pinned install first, else one on the system PATH."""
    manifest = install.installed("filmcraft")
    if manifest is not None:
        return os.path.join(install.folder("filmcraft"), manifest["cli"]), "ganjalf"
    found = shutil.which("filmcraft-cli")
    return (os.path.realpath(found), "system") if found else (None, "")


def app_read_only(cli: str) -> tuple[str, ...]:
    """The folder the sandbox mounts read-only so the app can run: where the program is."""
    return (os.path.dirname(os.path.realpath(cli)),)


def _probe_filmcraft(cli: str) -> dict:
    """Version, commands and MCP tools, asked of the app itself in the sandbox."""
    from . import launch, mcp

    work = _scratch()
    try:
        ro = app_read_only(cli)
        code, out, err = launch.run(
            [cli, "--version"], work, app = "filmcraft", read_only = ro, timeout = 60
        )
        if code != 0:
            raise RuntimeError(f"--version failed: {(err or out).strip()[-300:]}")
        version = out.strip().split()[-1] if out.strip() else ""
        code, out, err = launch.run(
            [cli, "commands", "--json"], work, app = "filmcraft", read_only = ro, timeout = 120
        )
        if code != 0:
            raise RuntimeError(f"commands failed: {(err or out).strip()[-300:]}")
        commands = sorted(
            {item["id"] for item in json.loads(out) if isinstance(item, dict) and item.get("id")}
        )
        session = mcp.Session(launch.start([cli, "mcp"], work, app = "filmcraft", read_only = ro))
        try:
            tools = session.tools()
        finally:
            session.close()
        return {"version": version, "commands": commands, "tools": tools}
    finally:
        shutil.rmtree(work, ignore_errors = True)


Prober = Callable[[str], dict]


def filmcraft(prober: Optional[Prober] = None) -> dict:
    from storage import creative_db

    cli, source = filmcraft_cli()
    entry: dict = {
        "app": "filmcraft",
        "available": False,
        "source": source,
        "path": cli,
        "tested": install.PINNED["filmcraft"]["tested"],
        "capabilities": {},
        "grants": creative_db.grants("filmcraft"),
        "problems": [],
    }
    if cli is None:
        entry["problems"].append(
            "FilmCraft is not installed; Ganjalf can install the pinned version"
        )
        entry["capabilities"] = {
            cap: {"ok": False, "reason": "FilmCraft is not installed"} for cap in FILMCRAFT_NEEDS
        }
        return entry
    if source == "ganjalf":
        check = install.verify("filmcraft")
        if not check.get("intact"):
            entry["problems"].append(
                "the installed FilmCraft changed since Ganjalf installed it; reinstall it"
            )
            entry["capabilities"] = {
                cap: {"ok": False, "reason": "the program changed after install"}
                for cap in FILMCRAFT_NEEDS
            }
            return entry
    try:
        found = (prober or _probe_filmcraft)(cli)
    except Exception as exc:  # noqa: BLE001 - the reason is the answer
        entry["problems"].append(f"FilmCraft could not be asked what it can do: {exc}")
        entry["capabilities"] = {
            cap: {"ok": False, "reason": "FilmCraft did not answer in the sandbox"}
            for cap in FILMCRAFT_NEEDS
        }
        return entry
    entry.update(
        version = found["version"], commandCount = len(found["commands"]), tools = found["tools"]
    )
    tested = in_range(found["version"], entry["tested"])
    commands, tools = set(found["commands"]), set(found["tools"])
    for cap, (need_commands, need_tools) in FILMCRAFT_NEEDS.items():
        missing = [c for c in need_commands if c not in commands] + [
            t for t in need_tools if t not in tools
        ]
        if missing:
            entry["capabilities"][cap] = {
                "ok": False,
                "reason": f"FilmCraft {found['version']} lacks {', '.join(missing)}",
            }
        elif not tested:
            entry["capabilities"][cap] = {
                "ok": False,
                "reason": (
                    f"FilmCraft {found['version']} is outside the versions Ganjalf was tested with ({entry['tested']})"
                ),
            }
        else:
            entry["capabilities"][cap] = {"ok": True, "reason": ""}
    entry["available"] = any(c["ok"] for c in entry["capabilities"].values())
    return entry


def ffmpeg() -> dict:
    from core.media import tools as media_tools
    from storage import creative_db

    entry: dict = {
        "app": "ffmpeg",
        "available": False,
        "source": "system",
        "path": shutil.which("ffmpeg"),
        "capabilities": {},
        "grants": creative_db.grants("ffmpeg"),
        "problems": [],
    }
    if not media_tools.available():
        entry["problems"].append("FFmpeg and ffprobe are not installed on the server")
        entry["capabilities"] = {
            cap: {"ok": False, "reason": "FFmpeg is not installed"} for cap in HEADLESS
        }
        return entry
    entry["capabilities"] = {cap: {"ok": True, "reason": ""} for cap in HEADLESS}
    entry["available"] = True
    return entry


def specialty_app(app: str, *, fresh: bool = False) -> dict:
    from . import specialty

    capability = specialty.APP_CAPABILITIES[app]
    pin = install.PINNED[app]
    entry = {
        "app": app,
        "available": False,
        "installed": False,
        "installable": install.host() in pin["assets"],
        "source": "",
        "path": None,
        "tested": pin["tested"],
        "capabilities": {capability: {"ok": False, "reason": "Not installed"}},
        "problems": [],
        "restricted": True,
    }
    try:
        manifest = install.installed(app)
        if manifest is None:
            entry["problems"].append("Install the pinned build before testing the capability.")
            return entry
        entry.update(installed = True, source = "ganjalf")
        checked = install.verify(app)
        if not checked.get("intact"):
            raise RuntimeError("The installed CLI changed after installation.")
        cli = checked["cli"]
        entry["path"] = cli
        with _lock:
            cached = _specialty_cache.get(app)
            if not fresh and cached and cached[0] == checked["sha256"]:
                evidence = cached[1]
            else:
                evidence = None
        if evidence is None:
            evidence = specialty.probe(app, cli)
            with _lock:
                _specialty_cache[app] = (checked["sha256"], evidence)
        entry.update(version = evidence["version"], available = True, evidence = evidence["evidence"])
        entry["capabilities"][capability] = {"ok": True, "reason": ""}
    except Exception as exc:
        reason = f"Sandboxed capability probe did not pass: {exc}"
        entry["capabilities"][capability] = {"ok": False, "reason": reason}
        entry["problems"].append(reason)
    return entry


def suite_app(app: str, *, fresh: bool = False) -> dict:
    """An app only ``creative_suite`` uses: installed, unchanged, and answering offline."""
    from . import suite

    pin = install.PINNED[app]
    entry = {
        "app": app,
        "available": False,
        "installed": False,
        "installable": install.host() in pin["assets"],
        "source": "",
        "path": None,
        "tested": pin["tested"],
        "capabilities": {"creative_suite": {"ok": False, "reason": "Not installed"}},
        "problems": [],
        "restricted": True,
    }
    try:
        if install.installed(app) is None:
            entry["problems"].append("Install the pinned build to let the agent use this app.")
            return entry
        entry.update(installed = True, source = "ganjalf", version = pin["version"])
        checked = install.verify(app)
        if not checked.get("intact"):
            raise RuntimeError("The installed CLI changed after installation.")
        entry["path"] = checked["cli"]
        with _lock:
            cached = _specialty_cache.get(app)
        if fresh or not cached or cached[0] != checked["sha256"]:
            found = suite.probe(app, checked["cli"])
            with _lock:
                _specialty_cache[app] = (checked["sha256"], found)
        entry["available"] = True
        entry["capabilities"]["creative_suite"] = {"ok": True, "reason": ""}
    except Exception as exc:  # noqa: BLE001 - the reason is the answer
        reason = f"Sandboxed check did not pass: {exc}"
        entry["capabilities"]["creative_suite"] = {"ok": False, "reason": reason}
        entry["problems"].append(reason)
    return entry


def cad_app(*, fresh: bool = False) -> dict:
    """build123d, which only ``creative_cad`` uses."""
    from ..cad import install as cad_install
    from ..cad import service as cad_service

    reason = cad_install.supported()
    entry = {
        "app": cad_install.APP,
        "available": False,
        "installed": False,
        "installable": reason is None,
        "source": "",
        "path": None,
        "tested": f"=={cad_install.VERSION}",
        "capabilities": {"creative_cad": {"ok": False, "reason": reason or "Not installed"}},
        "problems": [reason] if reason else [],
        "restricted": True,
    }
    try:
        done = cad_install.installed()
        if done is None:
            if not reason:
                entry["problems"].append("Install it to let the agent design solid objects.")
            return entry
        entry.update(installed = True, source = "ganjalf", version = cad_install.VERSION)
        entry["path"] = cad_install.folder()
        with _lock:
            cached = _specialty_cache.get(cad_install.APP)
        if fresh or not cached or cached[0] != done["lockSha256"]:
            with tempfile.TemporaryDirectory(
                prefix = ".cad-probe-", dir = install.apps_root()
            ) as workdir:
                found = cad_service.probe(os.path.realpath(workdir))
            with _lock:
                _specialty_cache[cad_install.APP] = (done["lockSha256"], found)
        entry["available"] = True
        entry["capabilities"]["creative_cad"] = {"ok": True, "reason": ""}
    except Exception as exc:  # noqa: BLE001 - the reason is the answer
        reason = f"Sandboxed check did not pass: {exc}"
        entry["capabilities"]["creative_cad"] = {"ok": False, "reason": reason}
        entry["problems"].append(reason)
    return entry


def firmware_kit() -> dict:
    """PlatformIO and the Arduino compiler, which only ``build_firmware`` uses (core/engineering/)."""
    from core.engineering import firmware_install

    reason = firmware_install.supported()
    entry = {
        "app": firmware_install.APP,
        "available": False,
        "installed": False,
        "installable": reason is None,
        "source": "",
        "path": None,
        "tested": f"=={firmware_install.VERSION}",
        "capabilities": {"build_firmware": {"ok": False, "reason": reason or "Not installed"}},
        "problems": [reason] if reason else [],
        "restricted": True,
    }
    if firmware_install.installed() is None:
        if not reason:
            entry["problems"].append(
                "Install it to let the agent compile programs for Arduino boards, about 60 MB to download. "
                "It never loads them on a board."
            )
        return entry
    entry.update(
        available = True,
        installed = True,
        source = "ganjalf",
        version = firmware_install.VERSION,
        path = firmware_install.folder(),
    )
    entry["capabilities"]["build_firmware"] = {"ok": True, "reason": ""}
    return entry


def game_kit() -> dict:
    """Godot, Blender and the model library, which only ``game_studio`` uses (core/games/)."""
    from core.games import install as game_install
    from core.games import service as game_service

    reason = game_install.supported()
    doing = game_install.progress()
    entry = {
        "app": game_install.APP,
        "available": False,
        "installed": False,
        "installable": reason is None and not doing,
        "source": "",
        "path": None,
        "tested": f"Godot {game_install.GODOT}",
        "capabilities": {"game_studio": {"ok": False, "reason": reason or "Not installed"}},
        "problems": [reason] if reason else [],
        "restricted": True,
    }
    if doing:
        entry["installing"] = doing
        return entry
    done = game_install.installed()
    if done is None and game_install.refreshable():
        game_install.start()
        entry["installing"] = game_install.progress()
        return entry
    if done is None:
        if not reason:
            entry["problems"].append(
                "Install it to let the agent make 3D games: Godot, Blender and 950 free models, "
                "about 900 MB to download."
            )
        if game_install.failure():
            entry["problems"].append(f"The last try stopped: {game_install.failure()}")
        return entry
    entry.update(installed = True, source = "ganjalf", version = f"Godot {game_install.GODOT}")
    entry["path"] = game_install.folder()
    try:
        with _lock:
            cached = _specialty_cache.get(game_install.APP)
        if not cached or cached[0] != done["made"]:
            with tempfile.TemporaryDirectory(
                prefix = ".game-probe-", dir = install.apps_root()
            ) as workdir:
                found = game_service.probe(os.path.realpath(workdir))
            with _lock:
                _specialty_cache[game_install.APP] = (done["made"], found)
        entry["available"] = True
        entry["capabilities"]["game_studio"] = {"ok": True, "reason": ""}
    except Exception as exc:  # noqa: BLE001 - the reason is the answer
        reason = f"Sandboxed check did not pass: {exc}"
        entry["capabilities"]["game_studio"] = {"ok": False, "reason": reason}
        entry["problems"].append(reason)
    return entry


def game_pack() -> dict:
    """Realistic models and surfaces on top of the game kit (core/games/real.py)."""
    from core.games import install as game_install
    from core.games import real

    base, doing, done = game_install.installed() is not None, real.progress(), real.installed()
    entry = {
        "app": real.APP,
        "available": done is not None,
        "installed": done is not None and not real.outdated(),
        "installable": base and not doing,
        "source": "ganjalf" if done else "",
        "path": real.folder() if done else None,
        "tested": real.COMMIT[:7],
        "capabilities": {
            "game_studio": {"ok": done is not None, "reason": "" if done else "Not installed"}
        },
        "problems": [],
        "restricted": True,
    }
    if doing:
        entry["installing"] = doing
    elif not base:
        entry["problems"].append("It needs the game tools: install them first.")
    elif done is None:
        entry["problems"].append(
            "Optional: people with real proportions (knights, villagers, soldiers, armoured operatives), "
            "robots, vehicles and metal surfaces for realistic games. From MakeHuman (CC0) and the Godot "
            "demo (CC BY 3.0). About 280 MB to download, 120 MB on disk."
        )
    if real.failure() and not doing:
        entry["problems"].append(f"The last try stopped: {real.failure()}")
    return entry


def _checks(fresh: bool, prober: Optional[Prober] = None) -> dict[str, Callable[[], dict]]:
    """Every app, in the order it is shown, and what finds out how it is."""
    from .specialty import APP_CAPABILITIES

    checks: dict[str, Callable[[], dict]] = {
        "filmcraft": lambda: filmcraft(prober),
        "ffmpeg": ffmpeg,
    }
    for app in APP_CAPABILITIES:
        checks[app] = lambda app = app: specialty_app(app, fresh = fresh)
    for app in ("vectorcraft", "designcraft", "lightcraft"):
        checks[app] = lambda app = app: suite_app(app, fresh = fresh)
    checks["build123d"] = lambda: cad_app(fresh = fresh)
    checks["platformio"] = firmware_kit
    checks["gamekit"] = game_kit
    checks["gamekit-real"] = game_pack
    return checks


def _fresh_enough() -> Optional[dict]:
    with _lock:
        cached = _cache.get("apps")
        if not cached or time.monotonic() - cached[0] >= _CACHE_SECONDS:
            return None
    # An install that goes on by itself is never old news.
    return {**cached[1], "gamekit": game_kit(), "gamekit-real": game_pack()}


def apps(*, fresh: bool = False, prober: Optional[Prober] = None) -> dict[str, dict]:
    """Every app with its answer, however long that takes. Who asks while another is asking shares it."""
    if prober is not None:
        return {app: check() for app, check in _checks(fresh, prober).items()}
    found = None if fresh else _fresh_enough()
    if found is not None:
        return found
    with _sweep:
        found = None if fresh else _fresh_enough()
        if found is not None:
            return found
        checks = _checks(fresh)
        with _lock:
            _pending.update(checks)
        try:
            # A few at a time: each starts its app in the sandbox, and one alone may take ten seconds.
            with ThreadPoolExecutor(max_workers = 4, thread_name_prefix = "app-check") as pool:
                asked = {app: pool.submit(_check, app, check) for app, check in checks.items()}
            found = {app: answer.result() for app, answer in asked.items()}
        finally:
            with _lock:
                _pending.clear()
        with _lock:
            _cache["apps"] = (time.monotonic(), found)
    return found


def _check(app: str, check: Callable[[], dict]) -> dict:
    found = check()
    with _lock:
        _latest[app] = found
        _pending.discard(app)
    return found


def apps_now(*, fresh: bool = False) -> dict[str, dict]:
    """What is known this moment, for a page that must not wait: an app still being asked carries
    ``checking``, with its last answer if there is one. Ask again until none does."""
    found = None if fresh else _fresh_enough()
    if found is not None:
        return found
    checks = _checks(fresh)
    with _lock:
        if not _pending:
            _pending.update(checks)
            threading.Thread(target = _ask_all, args = (fresh,), daemon = True, name = "app-checks").start()
        latest, waiting = dict(_latest), set(_pending)
    blank = {"available": False, "problems": [], "capabilities": {}}
    return {
        app: {"app": app, **latest.get(app, blank), "checking": app in waiting} for app in checks
    }


def known(wait: float = 20.0) -> dict[str, dict]:
    """What the apps can do, for an agent that is about to start: the last answers at once, and only
    for an app that never gave one a wait, never past ``wait`` seconds. Ganjalf: every agent of a
    creative project asked all the apps again before its first word, and one app that hung held a whole
    plan for good, past the user's stop."""
    deadline = time.monotonic() + wait
    while True:
        with _lock:
            answered = set(_latest)  # before the answers, as in ``of``
        found = apps_now()
        silent = [
            app for app, entry in found.items() if entry.get("checking") and app not in answered
        ]
        if not silent or time.monotonic() >= deadline:
            return found
        time.sleep(0.1)


def of(*names: str, wait: float = 60.0) -> dict[str, dict]:
    """The answers an operation of these apps rests on. Another app that is slow or never answers is not
    waited for: before, an export with FFmpeg stood still for as long as a drawing program was silent."""
    deadline = time.monotonic() + wait
    while True:
        # Who had answered is read before the answers: an app that answers between the two is asked about again.
        # Read after, it was no longer missing and its answer was still blank: "no engine is available".
        with _lock:
            answered = set(_latest)
        found = apps_now()
        silent = [a for a in names if (found.get(a) or {}).get("checking") and a not in answered]
        if not silent or time.monotonic() >= deadline:
            return found
        time.sleep(0.05)


def _ask_all(fresh: bool) -> None:
    try:
        apps(fresh = fresh)
    except Exception:  # noqa: BLE001 - the next request asks again
        logger.exception("The creative apps could not be checked")
        with _lock:
            _pending.clear()


def forget() -> None:
    with _lock:
        _cache.clear()
        for app in ("filmcraft", "ffmpeg"):  # their answers carry the permissions just changed
            _latest.pop(app, None)
        _specialty_cache.clear()
