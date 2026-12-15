# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the files of a plan (core/plugins/supervisor.py): how they were when it began, what changed
since, by which of its tasks, and whether a task stayed within the files it was given.

The contents are kept by the chat's file history (core/inference/file_history.py), so nothing depends
on git, and a plan resumed after a restart still has its first state. Without that history a plan has
only a list of sizes and times in memory, and says so.
"""

from __future__ import annotations

import difflib
import logging
import os
from typing import Optional

from core.inference import file_history
from core.inference.file_history import Work

logger = logging.getLogger(__name__)

MAX_DIFF_CHARS = 12_000
MAX_FILE_DIFF_CHARS = 4_000
OUTSIDE = ""  # the name the history has for somebody who is not a task of the plan


def _walk(workdir: str):
    from core.inference.tools import _history_walk
    return _history_walk(workdir)


class PlanFiles:
    """``changes`` and ``diff`` are None and "" when the plan's start is not known."""

    def __init__(self, plan_id: str, workdir: str):
        self.plan_id, self.workdir = plan_id, workdir
        self.kept = False
        turn = file_history.current_turn()
        try:
            file_history.store().begin_plan(
                plan_id, turn[0] if turn else file_history.plan_chat(plan_id), workdir, _walk
            )
            self.kept = True
        except Exception:  # noqa: BLE001 -- the plan runs without it, and its review says so
            logger.warning("could not keep the files of plan %s", plan_id, exc_info = True)

    def close(self) -> None:
        if self.kept:
            file_history.store().end_plan(self.plan_id)

    def work(self, task: str, files: list[str]):
        """What the tools called inside do belongs to ``task``."""
        return file_history.working(Work(self.plan_id, task, tuple(files)) if self.kept else None)

    def changes(self) -> Optional[list[dict]]:
        return changes(self.plan_id) if self.kept else None

    def touched_by(self, task: str) -> Optional[list[str]]:
        found = self.changes()
        return None if found is None else [c["path"] for c in found if task in c["tasks"]]


# Ganjalf (QA O-005): the chat's own notes, written by the chat and not by a task of the plan.
_NOT_THE_PLANS = (".ganjalf/memory/",)


def _the_plans(path: str) -> bool:
    return (
        not str(path)
        .replace("\\", "/")
        .lstrip("./")
        .startswith(tuple(prefix.lstrip("./") for prefix in _NOT_THE_PLANS))
    )


def changes(plan_id: str) -> Optional[list[dict]]:
    """[{path, change, tasks}] since the plan began; None when that is not known."""
    try:
        found = file_history.store().plan_changes(plan_id, _walk)
        return [item for item in found if _the_plans(item["path"])]
    except LookupError:
        return None
    except Exception:  # noqa: BLE001
        logger.warning("could not read the files of plan %s", plan_id, exc_info = True)
        return None


def grouped(found: "list[dict] | None") -> dict[str, list[str]]:
    result: dict[str, list[str]] = {"created": [], "modified": [], "deleted": []}
    for item in found or []:
        result[item["change"]].append(item["path"])
    return result


def outside_scope(found: "list[dict] | None", files: dict[str, list[str]]) -> list[dict]:
    """Files that a task with files of its own changed beyond them, unless they are new: a task may
    add a test or a helper. [{path, task, owner}], ``owner`` the task the file was given to."""
    result = []
    for item in found or []:
        for task in item["tasks"]:
            mine = files.get(task)
            if not task or not mine or Work("", task, tuple(mine)).owns(item["path"]):
                continue
            owner = next(
                (
                    other
                    for other, paths in files.items()
                    if other != task and Work("", other, tuple(paths)).owns(item["path"])
                ),
                None,
            )
            if owner is not None or item["change"] != "created":
                result.append({"path": item["path"], "task": task, "owner": owner})
    return result


def _text(data: Optional[bytes]) -> Optional[list[str]]:
    if data is None:
        return []
    if b"\0" in data[:8000]:
        return None
    return data.decode("utf-8", errors = "replace").splitlines(keepends = True)


def file_diff(
    plan_id: str,
    path: str,
    limit: int = MAX_FILE_DIFF_CHARS,
) -> str:
    """The unified diff of one file from the plan's start to now."""
    try:
        old, new = file_history.store().plan_file(plan_id, path)
    except LookupError:
        return f"--- {path}\n(its content was not kept)\n"
    except OSError:
        return f"--- {path}\n(its content could not be read)\n"
    before, after = _text(old), _text(new)
    if before is None or after is None:
        return f"--- {path}\n(not a text file)\n"
    lines = difflib.unified_diff(
        before,
        after,
        "/dev/null" if old is None else f"a/{path}",
        "/dev/null" if new is None else f"b/{path}",
    )
    text = "".join(line if line.endswith("\n") else line + "\n" for line in lines)
    return text if len(text) <= limit else text[:limit] + "\n... (cut: read the file)\n"


def diff(
    plan_id: str,
    found: "list[dict] | None",
    limit: int = MAX_DIFF_CHARS,
) -> str:
    """The diffs of the changed files, code before the rest, as far as they fit."""
    parts, size, left = [], 0, 0
    order = sorted(
        found or [],
        key = lambda item: (
            item["change"] == "deleted",
            os.path.splitext(item["path"])[1] in (".lock", ".json", ".svg"),
        ),
    )
    for item in order:
        if size >= limit:
            left += 1
            continue
        text = file_diff(plan_id, item["path"], min(MAX_FILE_DIFF_CHARS, limit - size))
        parts.append(text)
        size += len(text)
    if left:
        parts.append(f"... and {left} more files\n")
    return "".join(parts)


# --- an agent's edits ------------------------------------------------------------------------------


class Guard:
    """Holds an agent of a plan to its files. An edit of a file that a task at work owns is refused;
    any other file outside its own is refused once, so that going there is a decision and not a slip."""

    def __init__(self) -> None:
        self.warned: set[str] = set()

    def refuse(self, name: str, arguments: dict, workdir: str) -> Optional[str]:
        work = file_history.current_work()
        if name != "edit_file" or work is None:
            return None
        try:
            path = os.path.relpath(
                os.path.realpath(os.path.join(workdir, str(arguments.get("path") or ""))),
                os.path.realpath(workdir),
            ).replace(os.sep, "/")
        except ValueError:
            return None  # another drive: edit_file itself refuses it
        owner = busy_owner(work, path)
        if owner is not None:
            return (
                f"Error: not changed. {path} belongs to the task {owner!r}, which is working on it now. "
                "Do your part without it, and say in your report what you would need there."
            )
        if (
            not work.files
            or work.owns(path)
            or path in self.warned
            or not os.path.lexists(os.path.join(workdir, path))
        ):
            return None
        self.warned.add(path)
        return (
            f"Error: not changed. {path} is not one of your task's files ({', '.join(work.files)}). If "
            "the task cannot be done without it, call again: it is recorded, and you must say why in "
            "your report."
        )


# The tasks at work now, so that an agent can tell whose file it is about to change.
_busy: dict[tuple[str, str], Work] = {}


def busy_owner(work: Work, path: str) -> Optional[str]:
    for (plan_id, task), other in list(_busy.items()):
        if plan_id == work.plan_id and task != work.task and other.owns(path):
            return task
    return None


def set_busy(work: Optional[Work], busy: bool) -> None:
    if work is None:
        return
    if busy:
        _busy[(work.plan_id, work.task)] = work
    else:
        _busy.pop((work.plan_id, work.task), None)
