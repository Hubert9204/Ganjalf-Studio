# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: what the user changed by hand in a creative project, so that no agent writes over it.

After every tool that writes in a creative project, Ganjalf records what its project files are (size,
time, and the SHA-256 of the small ones) in the database. Before the next such tool, any difference
is someone else's: the user in an editor or in a creative app. The tool's result then says which files
changed, and a tool that would replace a whole changed file with its own copy (``edit_media`` given a
whole project) is refused once, so the agent reads the file again instead of undoing the user's edit.

Only the files that describe the project are followed: creative.json, the media project, the timeline
and the creative apps' project files. Media is too large to read on every step; the originals are
checked by their hashes (assets.py) instead.
"""

from __future__ import annotations

import contextvars
import hashlib
import os
from typing import Callable, Optional

from . import schema, unchecked

FOLLOWED_DIRS = ("timeline", "apps")
FOLLOWED_FILES = (schema.FILE, "media.json")
SMALL = 32 << 20
MAX_FILES = 5000
# A tool that runs another (edit_media runs the terminal) is one step: only the outer one is wrapped.
_inside: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "creative_tool_inside", default = False
)
WRITING_TOOLS = frozenset(
    {
        "terminal",
        "python",
        "edit_file",
        "generate_image",
        "generate_video",
        "edit_media",
        "creative_app",
        "creative_suite",
        "creative_cad",
        "creative_generate",
        "creative_check",
        "creative_scene",
        "creative_pipeline",
        "game_studio",
        "engineering",
        "simulate_circuit",
        "simulate_digital",
        "build_firmware",
        "check_wiring",
        "check_kicad",
    }
)


def _sha(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def scan(workdir: str) -> dict[str, tuple[int, int, Optional[str]]]:
    """The followed files as they are now: path -> (size, mtime_ns, sha256 or None for large ones)."""
    found: dict[str, tuple[int, int, Optional[str]]] = {}

    def add(full: str) -> None:
        try:
            st = os.lstat(full)
        except OSError:
            return
        if not os.path.isfile(full) or os.path.islink(full):
            return
        rel = os.path.relpath(full, workdir).replace(os.sep, "/")
        sha = None
        if st.st_size <= SMALL:
            try:
                sha = _sha(full)
            except OSError:
                return
        found[rel] = (st.st_size, st.st_mtime_ns, sha)

    for name in FOLLOWED_FILES:
        add(os.path.join(workdir, name))
    for folder in FOLLOWED_DIRS:
        top = os.path.join(workdir, folder)
        if not os.path.isdir(top) or os.path.islink(top):
            continue
        for base, dirs, files in os.walk(top, followlinks = False):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in files:
                if name.startswith(".") or len(found) >= MAX_FILES:
                    continue
                add(os.path.join(base, name))
    return found


def compare(before: dict, now: dict) -> dict[str, list[str]]:
    changed, added, removed = [], [], []
    for path, (size, mtime, sha) in now.items():
        old = before.get(path)
        if old is None:
            added.append(path)
        elif old[0] != size:
            changed.append(path)
        elif sha is not None and old[2] is not None:
            if sha != old[2]:
                changed.append(path)
        elif old[1] != mtime:
            changed.append(path)
    removed = [path for path in before if path not in now]
    return {"changed": sorted(changed), "added": sorted(added), "removed": sorted(removed)}


def record(project_id: str, workdir: str) -> None:
    from storage import creative_db
    creative_db.save_snapshot(project_id, [(p, *v) for p, v in scan(workdir).items()])


def since(project_id: str, workdir: str) -> dict[str, list[str]]:
    """What differs from what Ganjalf last recorded. Nothing recorded yet: nothing to report."""
    from storage import creative_db

    before = creative_db.snapshot(project_id)
    if not before:
        return {"changed": [], "added": [], "removed": []}
    return compare(before, scan(workdir))


def project_of(workdir: str) -> Optional[str]:
    from storage import creative_db
    return creative_db.project_for_workdir(os.path.realpath(workdir))


def notice(found: dict[str, list[str]]) -> str:
    parts = []
    if found["changed"]:
        parts.append("changed " + ", ".join(found["changed"][:20]))
    if found["added"]:
        parts.append("added " + ", ".join(found["added"][:20]))
    if found["removed"]:
        parts.append("removed " + ", ".join(found["removed"][:20]))
    return (
        "Note: since Ganjalf's last step, someone else (the user, by hand or in a creative app) "
        + "; ".join(parts)
        + ". Those edits are theirs: read the files again before changing them, and keep their changes."
    )


def _whole_replacement(name: str, arguments: dict) -> Optional[str]:
    """The followed file a call would replace as a whole, from its arguments."""
    if (
        name == "edit_media"
        and isinstance(arguments, dict)
        and arguments.get("project") is not None
    ):
        if str(arguments.get("action") or "render") == "render":
            return str(arguments.get("path") or "media.json").replace("\\", "/").lstrip("./")
    return None


KEPT = ".ganjalf/creative.last-good.json"


def _readable(workdir: str) -> tuple[Optional[bytes], str]:
    """creative.json as it is when it can be read, or why it cannot."""
    from . import layout
    try:
        layout.read(workdir)
        with open(os.path.join(workdir, schema.FILE), "rb") as handle:
            return handle.read(), ""
    except Exception as exc:  # noqa: BLE001 - whatever is wrong with it is the answer
        return None, str(exc) or type(exc).__name__


def _broken(workdir: str, before: Optional[bytes]) -> str:
    """What to say when a step left creative.json unreadable: the terminal and scripts write past the
    check edit_file has, and every tool after them failed far from the cause. The user may want it so
    (it is their file): nothing is put back by itself, the last readable copy is kept."""
    if before is None:
        return ""
    now, why = _readable(workdir)
    if now is not None:
        return ""
    kept = os.path.join(workdir, KEPT)
    try:
        os.makedirs(os.path.dirname(kept), exist_ok = True)
        with open(kept, "wb") as handle:
            handle.write(before)
    except OSError:
        return f"Warning: this step left {schema.FILE} unreadable ({why}). Repair it now."
    return (
        f"Warning: this step left {schema.FILE} unreadable ({why}): the timeline, the render and the "
        f"director stop working. As it was before the step it is in {KEPT}: copy it back over "
        f"{schema.FILE}, then make the change with the creative tools or with edit_file. Leave it broken "
        "only if the user asked for exactly this, and then say so."
    )


def around_tool(name: str, arguments: dict, workdir: Optional[str], run: Callable[[], str]) -> str:
    """Run a tool; in a creative project, tell about the user's edits first and record the files after."""
    if name not in WRITING_TOOLS or not workdir or _inside.get():
        return run()
    try:
        project_id = project_of(workdir)
    except Exception:  # noqa: BLE001 - never break a tool over this bookkeeping
        project_id = None
    if project_id is None:
        return run()
    found = since(project_id, workdir)
    note = notice(found) if any(found.values()) else ""
    replaced = _whole_replacement(name, arguments)
    if replaced is not None and replaced in found["changed"]:
        record(project_id, workdir)  # told now: the next call is the agent's informed choice
        return (
            f"Error: not changed. {replaced} was edited by someone else since your last step, and this "
            f"call would replace it whole. Read it again, then send your change on top of theirs.\n\n{note}"
        )
    # The pipeline delivers with a certificate; a command or an app's export does not.
    by_hand = unchecked.films(workdir) if name != "creative_pipeline" else None
    whole, _ = _readable(workdir)
    token = _inside.set(True)
    try:
        result = run()
    finally:
        _inside.reset(token)
        record(project_id, workdir)
    if name == "edit_file" and isinstance(arguments, dict) and not str(result).startswith("Error"):
        from .apps import suite
        exported = suite.export_note(workdir, arguments.get("path"))
        if exported:
            result = f"{result}\n\n{exported}"
    broken = _broken(workdir, whole)
    if broken:
        result = f"{result}\n\n{broken}"
    if by_hand is not None:
        loose = unchecked.note(workdir, by_hand)
        if loose:
            result = f"{result}\n\n{loose}"
    return f"{note}\n\n{result}" if note else result
