# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: projects whose files are on a device of the user.

The files stay on the device. Here is a working copy of them, in the folder the project's tools use
anyway, so that agents, commands, tests, the review and the history work as on any other project. A
tool starts from what is on the device now (``pull``) and what it changed is on the device when its
result is given (``push``). When that is not possible, the tool says so: nothing counts as done that
did not reach the device.

The list of what both sides last had in common decides who changed a file. When both did, the device
keeps its own, for the user may be working there, and the agent is told to read it again. A change is
only carried out on the device over the content it was made from.

An empty or exchanged copy here is never a reason to delete anything there: the copy has a mark in it,
and without it the copy starts anew from the device. A large deletion waits for the user.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator, Optional

from storage import devices_db as db
from utils.account_context import AccountContext, current_account, run_as

from . import links
from .ganjalf_device import (
    BUNDLE_BYTES,
    Changed,
    DIRECTORY,
    Folder,
    NO_ROOM,
    NoRoom,
    OWN_MARKS,
    Refused,
    alike,
    check_path,
    pack,
    too_many_deletes,
)
from .links import DeviceError, Offline

logger = logging.getLogger(__name__)

MAX_STEPS = 400
PROGRAMS_LEAVE = frozenset({".config", ".local", ".dbus", ".pki", ".java", ".gnupg", ".fontconfig"})
LISTED = 12
WAIT_FOR_DEVICE = 20.0
KEEP_SECONDS = 3.0
ACTIVE_SECONDS = 180.0
# Tools that look at the project, and the ones that can also change it.
READING = frozenset({"read_file", "grep", "glob", "view_image", "check_page"})
WRITING = frozenset(
    {"terminal", "python", "edit_file", "generate_image", "generate_video", "generate_music"}
)


def max_bytes() -> int:
    """GANJALF_DEVICE_MAX_GB: the largest project folder on a device that is worked on (default 4)."""
    try:
        return int(float(os.environ.get("GANJALF_DEVICE_MAX_GB") or 4) * 2**30)
    except ValueError:
        return 4 * 2**30


class Held(DeviceError):
    """Deletions that wait for the user's word."""

    def __init__(self, count: int):
        super().__init__(
            f"{count} files were deleted here, which is most of the project: they are still on the "
            "device until the user confirms it in Ganjalf (the project's page)"
        )
        self.count = count


@dataclass
class Outcome:
    """What one exchange did."""

    pulled: list[str] = field(default_factory = list)
    pushed: list[str] = field(default_factory = list)
    # Changed on both sides: the device's version is the one that stayed.
    lost: list[str] = field(default_factory = list)
    refused: dict[str, str] = field(default_factory = dict)


class Mirror:
    """The copy of one project."""

    def __init__(self, account: AccountContext, project_id: str):
        self.account, self.project_id = account, project_id
        self.lock = threading.RLock()
        self.used = time.monotonic()
        # Not worked on: links, files that are too large. On the device, and made here by a tool.
        self.left_out: list[str] = []
        self.left_here: list[str] = []
        self._folder: Optional[Folder] = None
        self._there: dict[str, tuple] = {}
        self._mark: tuple[str, str] = ("", "")
        self._refused: dict[str, tuple[Optional[tuple], str]] = {}
        # Written here and saved by the user at the same time, and not told to the agent yet.
        self._replaced: set[str] = set()

    # -- the two sides ----------------------------------------------------------------------------

    def place(self) -> dict:
        place = db.get_project(self.project_id)
        if place is None:
            raise DeviceError("the project is no longer on a device")
        return place

    def _link(self, place: dict) -> links.Link:
        device = db.get_device(place["deviceId"])
        if device is None:
            raise Offline("the device of this project was removed from Ganjalf")
        link = links.need(device["id"], device["name"])
        if not any(root["id"] == place["rootId"] for root in link.roots):
            raise Offline(f'the folder is no longer allowed on the device "{device["name"]}"')
        return link

    def _copy(self, place: dict) -> Folder:
        """The folder here. One that is not the one of last time starts anew from the device."""
        from core.inference.tools import _get_workdir, project_session_id

        path = _get_workdir(project_session_id(self.project_id))
        if not place["copyIdentity"] or _mark_in(path) != place["copyIdentity"]:
            db.forget_agreement(self.project_id)
            place["copyIdentity"] = _mark(path)
            db.note_project(self.project_id, copy_identity = place["copyIdentity"])
            self._folder = None
        if self._folder is None or self._folder.root != os.path.realpath(path):
            self._folder = Folder(path, guarded = False)
        return self._folder

    def _look(self, link: links.Link, place: dict, cancel) -> dict[str, tuple]:
        """What is on the device; only the news since the last look travel."""
        session, mark = self._mark
        order = {"do": "look", "root": place["rootId"], "folder": place["folder"]}
        if session == link.session and mark:
            order["since"] = mark
        ((about, raw),) = link.ask(order, cancel = cancel, seconds = 120)
        try:
            news = {
                check_path(path): (str(entry[0]), int(entry[1]), int(entry[2]))
                for path, entry in json.loads(raw).items()
            }
        except (Refused, ValueError, TypeError, IndexError, AttributeError) as exc:
            raise DeviceError(f"the device listed something unusable: {exc}") from exc
        there = {} if about.get("whole") else dict(self._there)
        for path in about.get("gone") or []:
            there.pop(path, None)
        there.update(news)
        # A program fetched before this one lists them: one from there must not take the place of the one here.
        there = {
            path: entry
            for path, entry in there.items()
            if path.rsplit("/", 1)[-1].lower() not in OWN_MARKS
        }
        if sum(entry[1] for entry in there.values()) > max_bytes():
            raise DeviceError(
                f"the folder on the device has more than {max_bytes() / 2**30:g} GB: choose a smaller "
                "one, or leave parts out with a .ganjalfignore file in it"
            )
        self._there, self._mark = there, (link.session, str(about.get("mark")))
        self.left_out = [str(item)[:300] for item in about.get("leftOut") or []]
        return there

    # -- from the device --------------------------------------------------------------------------

    def pull(self, cancel = None) -> Outcome:
        """Bring the copy up to date with the device."""
        with self.lock:
            place = self.place()
            link = self._link(place)
            copy = self._copy(place)
            there = self._look(link, place, cancel)
            here, _ = copy.scan()
            base = db.files_of(self.project_id)
            outcome = Outcome()
            agreed: list[tuple[str, Optional[tuple]]] = []
            get: dict[str, tuple] = {}
            drop: list[str] = []
            for path in there.keys() | base.keys():
                theirs, known, ours = there.get(path), base.get(path), here.get(path)
                if alike(theirs, known):
                    continue
                if alike(ours, theirs):
                    agreed.append((path, theirs))
                elif alike(ours, known):
                    if theirs is None:
                        drop.append(path)
                    else:
                        get[path] = theirs
                elif theirs is None:
                    agreed.append((path, None))  # deleted there, changed here: the change is kept
                else:
                    outcome.lost.append(path)
                    get[path] = theirs
            self._replaced.update(outcome.lost)
            self._drop(copy, drop, here, agreed, outcome)
            self._get(link, place, copy, get, here, agreed, outcome, cancel)
            if agreed:
                db.agree_on(self.project_id, agreed)
            self._settled(place)
            return outcome

    def _drop(self, copy: Folder, drop, here, agreed, outcome) -> None:
        for path in sorted(drop, key = lambda p: (here.get(p) == DIRECTORY, -p.count("/"))):
            try:
                copy.delete(path, here.get(path))
            except (Changed, Refused, NoRoom, OSError):
                continue  # a tool is at work on it: the next round looks again
            agreed.append((path, None))
            outcome.pulled.append(path)

    def _get(self, link, place, copy: Folder, get, here, agreed, outcome, cancel) -> None:
        def arrived(path: str, entry: tuple, pieces: Iterator[bytes]) -> None:
            try:
                if here.get(path) == DIRECTORY:
                    copy.delete(path, DIRECTORY)
                    here.pop(path)
                copy.write(path, pieces, entry, here.get(path))
            except (Changed, Refused, NoRoom, OSError) as exc:
                outcome.refused[path] = str(exc) or "it changed meanwhile"
                return
            agreed.append((path, entry))
            outcome.pulled.append(path)

        small: list[tuple[str, tuple]] = []
        for path, entry in sorted(get.items()):
            if entry == DIRECTORY:
                try:
                    if here.get(path) not in (None, DIRECTORY):
                        copy.delete(path, here[path])
                        here.pop(path)
                    copy.make_folder(path)
                    agreed.append((path, entry))
                except (Changed, Refused, NoRoom, OSError) as exc:
                    outcome.refused[path] = str(exc)
            elif entry[1] > BUNDLE_BYTES:
                arrived(path, entry, self._large(link, place, path, entry[1], cancel))
            else:
                small.append((path, entry))
        while small:
            group, room = [], BUNDLE_BYTES
            while small and len(group) < MAX_STEPS and small[0][1][1] <= room:
                group.append(small.pop(0))
                room -= group[-1][1][1]
            files = {
                about["path"]: data
                for about, data in self._send(
                    link, place, [[path, 0, entry[1] + 1] for path, entry in group], cancel
                )
            }
            for path, entry in group:
                if path in files:
                    arrived(path, entry, iter([files[path]]))

    def _send(self, link, place, files: list, cancel) -> list[tuple[dict, bytes]]:
        order = {"do": "send", "root": place["rootId"], "folder": place["folder"], "files": files}
        try:
            return link.ask(order, cancel = cancel)[1:]
        except Offline:
            raise
        except DeviceError:
            if len(files) == 1:
                return []  # gone or changed since the look
            # One file that cannot be read does not hold back the others.
            half = len(files) // 2
            return self._send(link, place, files[:half], cancel) + self._send(
                link, place, files[half:], cancel
            )

    def _large(self, link, place, path: str, size: int, cancel) -> Iterator[bytes]:
        for offset in range(0, size, BUNDLE_BYTES):
            for _, data in self._send(link, place, [[path, offset, BUNDLE_BYTES]], cancel):
                yield data

    # -- to the device ----------------------------------------------------------------------------

    def changes(self) -> dict[str, Optional[tuple]]:
        """What is different here from what both sides last had; None is a deletion."""
        with self.lock:
            here, self.left_here = self._copy(self.place()).scan()
            base = db.files_of(self.project_id)
            # The folder is the home of the commands that run in it, and programs leave their settings there. In a folder
            # of the user they have no place, unless one of that name was already there.
            for name in PROGRAMS_LEAVE - base.keys():
                made = [path for path in here if path == name or path.startswith(f"{name}/")]
                for path in made:
                    del here[path]
                if made:
                    self.left_here.append(
                        f"{name} (settings of programs that ran on the Ganjalf computer)"
                    )
        return {
            path: here.get(path)
            for path in here.keys() | base.keys()
            if not alike(here.get(path), base.get(path))
            and not self._is_refused(path, here.get(path))
        }

    def at_odds(self) -> list[str]:
        """Files here that a folder on the device with files of its own does not have the same."""
        with self.lock:
            place = self.place()
            there = self._look(self._link(place), place, None)
            if all(entry == DIRECTORY for entry in there.values()):
                return []
            return sorted(
                path
                for path, entry in self.changes().items()
                if entry and entry != DIRECTORY and not alike(entry, there.get(path))
            )

    def why_left_out(self, path: str) -> str:
        """What the device said of a file it does not list, "(...)"; "" when it said nothing."""
        return next(
            (item[len(path) + 1 :] for item in self.left_out if item.startswith(f"{path} (")), ""
        )

    def _is_refused(self, path: str, entry: Optional[tuple]) -> bool:
        return path in self._refused and self._refused[path][0] == entry

    def push(
        self,
        cancel = None,
        confirmed: int = 0,
    ) -> Outcome:
        """Carry out on the device what was changed here. ``confirmed`` is how many deletions the user
        saw and agreed to: more than that wait again."""
        with self.lock:
            place = self.place()
            changes = self.changes()
            outcome = Outcome()
            if not changes:
                self._settled(place)
                return outcome
            link = self._link(place)
            copy = self._folder
            base = db.files_of(self.project_id)
            deletes = [p for p, new in changes.items() if new is None and base[p] != DIRECTORY]
            if too_many_deletes(len(deletes), len(base)) and len(deletes) > confirmed:
                for path in [p for p, new in changes.items() if new is None]:
                    changes.pop(path)
                self._carry_out(link, place, copy, changes, base, outcome, False, cancel)
                held = Held(len(deletes))
                db.note_project(
                    self.project_id, problem = json.dumps({"kind": "held", "count": held.count})
                )
                raise held
            self._carry_out(link, place, copy, changes, base, outcome, confirmed > 0, cancel)
            if outcome.lost:
                turned_away = outcome.lost
                outcome.lost = self.pull(cancel).lost
                # Neither saved nor replaced by a version of the user: this went by with nothing said.
                waiting = self.changes()
                for path in turned_away:
                    if path not in outcome.lost and path in waiting:
                        outcome.refused[path] = self.why_left_out(path).strip("()") or (
                            "it was changing there; it is sent at the next exchange"
                        )
            self._settled(place)
            if NO_ROOM in outcome.refused.values():
                # Said by the tool to the agent; the user has to hear it from the page, and can make room.
                db.note_project(self.project_id, problem = json.dumps({"kind": "noRoom"}))
            return outcome

    def _carry_out(self, link, place, copy, changes, base, outcome, confirmed, cancel) -> None:
        steps = steps_for(changes, base)
        for start in range(0, len(steps), MAX_STEPS):
            part = steps[start : start + MAX_STEPS]

            def content(wanted: list, part: list = part) -> bytes:
                items = []
                for number, offset, length in wanted[:MAX_STEPS]:
                    step = part[int(number)]
                    data = copy.read(step["path"], int(offset), min(int(length), BUNDLE_BYTES))
                    items.append(({"step": int(number)}, data))
                return pack(items)

            ((about, _),) = link.ask(
                {
                    "do": "change",
                    "root": place["rootId"],
                    "folder": place["folder"],
                    "steps": part,
                    "known": len(base),
                    "confirmed": confirmed,
                },
                content = content,
                cancel = cancel,
                seconds = 120,
            )
            ends = about.get("ends")
            if not isinstance(ends, list) or len(ends) != len(part):
                raise DeviceError("the device did not say how it ended")
            agreed: list[tuple[str, Optional[tuple]]] = []
            for step, end in zip(part, ends):
                path = step["path"]
                if end == "ok":
                    new = {"delete": None, "folder": DIRECTORY, "move": step.get("was")}.get(
                        step["do"], step.get("new")
                    )
                    agreed.append((path, tuple(new) if new else None))
                    if step["do"] == "move":
                        agreed.append((step["from"], None))
                    outcome.pushed.append(path)
                    self._refused.pop(path, None)
                elif end == "changed":
                    outcome.lost.append(path)
                else:
                    why = str(end).partition(": ")[2] or "the device could not do it"
                    outcome.refused[path] = why
                    if str(end).startswith("refused"):
                        # It will say the same every time; the copy here keeps its version.
                        self._refused[path] = (changes.get(path), why)
            db.agree_on(self.project_id, agreed)

    def restore(self, cancel = None) -> Outcome:
        """Take deletions that were held back: the files come again from the device."""
        with self.lock:
            gone = [(path, None) for path, new in self.changes().items() if new is None]
            db.agree_on(self.project_id, gone)
            return self.pull(cancel)

    def _settled(self, place: dict) -> None:
        db.note_project(self.project_id, problem = None, synced_at = db.now_ms())


COPY_MARK = ".ganjalf-copy"


def _mark(path: str) -> str:
    """Names this copy. In a folder that Git does not see, and that the exchange leaves out."""
    folder, name = os.path.join(path, COPY_MARK), secrets.token_hex(8)
    if os.path.islink(folder) or os.path.isfile(folder):
        os.unlink(folder)
    os.makedirs(folder, exist_ok = True)
    for file, text in ((".gitignore", "*\n"), ("id", name)):
        with open(os.path.join(folder, file), "w", encoding = "utf-8") as handle:
            handle.write(text)
    return name


def _mark_in(path: str) -> Optional[str]:
    try:
        with open(os.path.join(path, COPY_MARK, "id"), encoding = "utf-8") as handle:
            return handle.read(64)
    except (OSError, ValueError):
        return None


def steps_for(changes: dict[str, Optional[tuple]], base: dict[str, tuple]) -> list[dict]:
    """The changes in an order that leaves the folder whole at every point where it might stop:
    what is in the way of a new name, folders, files (Git's contents before what points to them), and
    the other deletions last."""

    def git_rank(path: str) -> int:
        if not f"/{path}".count("/.git/"):
            return 0
        inside = path.rsplit(".git/", 1)[1]
        return 1 if inside.startswith("objects/") else 3 if inside in ("HEAD", "index") else 2

    def delete(path: str) -> dict:
        return {"do": "delete", "path": path, "was": list(base[path])}

    gone = [path for path, new in changes.items() if new is None]
    written = {path: new for path, new in changes.items() if new is not None}
    # What was in a folder whose name is a file's now.
    replaced = [
        f"{p}/" for p, new in written.items() if new != DIRECTORY and base.get(p) == DIRECTORY
    ]
    in_the_way = {path for path in gone if path.startswith(tuple(replaced))} if replaced else set()
    # A file where a folder was, or the other way round: the old one goes first.
    turned = [
        path
        for path, new in written.items()
        if path in base and (base[path] == DIRECTORY) != (new == DIRECTORY)
    ]
    by_depth = lambda path: (base[path] == DIRECTORY, -path.count("/"), path)  # noqa: E731
    steps = [delete(path) for path in sorted(in_the_way, key = by_depth)]
    steps += [delete(path) for path in sorted(turned, key = by_depth)]
    steps += [
        {"do": "folder", "path": path} for path in sorted(written) if written[path] == DIRECTORY
    ]
    moved: set[str] = set()
    by_content: dict[str, str] = {
        base[path][0]: path
        for path in gone
        if path not in in_the_way and base[path] != DIRECTORY and base[path][1] > 0
    }
    files = sorted(
        (path for path, new in written.items() if new != DIRECTORY), key = lambda p: (git_rank(p), p)
    )
    for path in files:
        new = written[path]
        source = by_content.pop(new[0], None) if path not in base else None
        if source is not None and git_rank(path) == 0:
            steps.append({"do": "move", "path": path, "from": source, "was": list(base[source])})
            moved.add(source)
            continue
        was = None if path not in base or path in turned else list(base[path])
        steps.append({"do": "write", "path": path, "new": list(new), "was": was})
    rest = [path for path in gone if path not in in_the_way and path not in moved]
    return steps + [delete(path) for path in sorted(rest, key = by_depth)]


# --- the copies in use ---------------------------------------------------------------------------

_mirrors: dict[tuple[str, str], Mirror] = {}
_mirrors_lock = threading.Lock()
_keeper: Optional[threading.Thread] = None


def mirror(project_id: str) -> Optional[Mirror]:
    """The copy of a project that is on a device; None for every other project."""
    if db.get_project(project_id) is None:
        return None
    account = current_account()
    with _mirrors_lock:
        found = _mirrors.setdefault((account.account_id, project_id), Mirror(account, project_id))
    _start_keeper()
    return found


def forget(project_id: str) -> None:
    with _mirrors_lock:
        _mirrors.pop((current_account().account_id, project_id), None)


def for_session(session_id: Optional[str]) -> Optional[Mirror]:
    from storage.agent_work_db import PROJECT_SESSION_PREFIX
    if not session_id or not str(session_id).startswith(PROJECT_SESSION_PREFIX):
        return None
    try:
        return mirror(str(session_id)[len(PROJECT_SESSION_PREFIX) :])
    except Exception:  # noqa: BLE001 -- without its database a tool runs as before
        logger.warning("could not look up the project's device", exc_info = True)
        return None


def _start_keeper() -> None:
    global _keeper
    with _mirrors_lock:
        if _keeper is None or not _keeper.is_alive():
            _keeper = threading.Thread(target = _keep, name = "device-sync", daemon = True)
            _keeper.start()


def _keep() -> None:
    """What changes outside a tool call: a server left running that writes files, the user's edits
    while a page shows the project, and what waited for the device to come back."""
    while True:
        time.sleep(KEEP_SECONDS)
        with _mirrors_lock:
            mirrors = list(_mirrors.values())
        for item in mirrors:
            try:
                if time.monotonic() - item.used < ACTIVE_SECONDS or _has_job(item):
                    run_as(item.account, _exchange, item)
            except DeviceError:
                if run_as(item.account, db.get_project, item.project_id) is None:
                    run_as(item.account, forget, item.project_id)
            except Exception:  # noqa: BLE001 -- the next round tries again
                logger.warning("device exchange failed", exc_info = True)


def _has_job(item: Mirror) -> bool:
    from core.inference import background_jobs
    from core.inference.tools import project_session_id

    jobs = run_as(item.account, background_jobs.list_jobs, project_session_id(item.project_id))
    return any(job["running"] for job in jobs)


def _exchange(item: Mirror) -> None:
    if not item.lock.acquire(blocking = False):
        return  # a tool is at it
    try:
        item.pull()
        item.push()
    finally:
        item.lock.release()


def _came_back(account: AccountContext, device_id: str) -> None:
    def catch_up() -> None:
        for place in db.list_projects(device_id):
            item = mirror(place["projectId"])
            if item is None:
                continue
            try:
                _exchange(item)
            except DeviceError as exc:
                logger.info("device project %s: %s", place["projectId"], exc)
            except Exception:  # noqa: BLE001
                logger.warning("could not catch up with the device", exc_info = True)

    threading.Thread(target = run_as, args = (account, catch_up), daemon = True).start()


links.on_connect(_came_back)


# --- around a tool -------------------------------------------------------------------------------


def _wait_for(item: Mirror, cancel) -> None:
    """A moment for a device that is just reconnecting."""
    ends = time.monotonic() + WAIT_FOR_DEVICE
    while True:
        try:
            item._link(item.place())
            return
        except Offline:
            if time.monotonic() > ends or (cancel is not None and cancel.is_set()):
                raise
        time.sleep(0.5)


def _names(paths) -> str:
    paths = sorted(paths)
    more = f" and {len(paths) - LISTED} more" if len(paths) > LISTED else ""
    return ", ".join(paths[:LISTED]) + more


def before_tool(item: Mirror, cancel = None) -> Optional[str]:
    """Why the tool cannot start, None when the copy is what is on the device."""
    item.used = time.monotonic()
    try:
        _wait_for(item, cancel)
        item.pull(cancel)
        return None
    except DeviceError as exc:
        return (
            f"Error: not run. The files of this project are on a device of the user, and {exc}. "
            "Nothing was changed. Do not work around it: tell the user what is missing."
        )


def after_tool(item: Mirror, cancel = None) -> str:
    """What the caller has to know about the way of the changes to the device; "" when they arrived."""
    item.used = time.monotonic()
    known = set(item.left_here)
    try:
        # A stop by the user ends the tool; what it wrote still belongs on the device.
        outcome = item.push()
    except DeviceError as exc:
        try:
            waiting = _names(item.changes())
        except (DeviceError, OSError):
            waiting = ""
        return (
            f"Error: what this changed is NOT on the user's device: {exc}."
            + (f" Not there yet: {waiting}." if waiting else "")
            + " It is kept and sent when the device is back. Do not call this work done."
        )
    notes = []
    # Seen live: a command went on in the background, the user saved the same file, and the model, told nothing, made up
    # a reason for the lines that were missing.
    replaced, item._replaced = item._replaced - set(outcome.lost), set()
    if replaced:
        notes.append(
            f"Note: the user saved {_names(replaced)} on their device while it was being written here. Their version "
            "took the place of the one here, and what had been written since is not in it. That was the user, not an "
            "error of the command: say so if it matters, and do not undo what they saved."
        )
    if outcome.lost:
        notes.append(
            f"Error: {_names(outcome.lost)} changed on the user's device at the same time. The "
            "device's version was kept and yours was not saved: read it again before you go on."
        )
    if outcome.refused:
        notes.append(
            "Error: not saved on the user's device: "
            + "; ".join(f"{path} ({why})" for path, why in sorted(outcome.refused.items())[:LISTED])
        )
    if fresh := set(item.left_here) - known:
        notes.append(f"Note: only here, not on the user's device: {_names(fresh)}")
    return "\n".join(notes)


def unsaved(session_id: Optional[str]) -> Optional[str]:
    """What keeps the work of this session from being on the user's device; None when it is there, or
    when the project is not on a device. For whoever is about to call the work done."""
    item = for_session(session_id)
    if item is None:
        return None
    try:
        _wait_for(item, None)
        item.pull()
        outcome = item.push()
    except DeviceError as exc:
        return f"the changes are not on the user's device: {exc}"
    if outcome.refused:
        return f"not saved on the user's device: {_names(outcome.refused)}"
    return None


def place_of(session_id: Optional[str]) -> Optional[dict]:
    """The device and folder a session's project is on, for its record."""
    item = for_session(session_id)
    if item is None:
        return None
    place = item.place()
    device = db.get_device(place["deviceId"])
    return {
        "deviceId": place["deviceId"],
        "name": device["name"] if device else None,
        "path": place["path"],
    }


def unreachable(session_id: Optional[str]) -> bool:
    """Whether the project is on a device that is not there now."""
    item = for_session(session_id)
    if item is None:
        return False
    try:
        item._link(item.place())
        return False
    except DeviceError:
        return True


def refresh(session_id: Optional[str]) -> None:
    """Show the files as they are on the device, when it is there. For pages that list them."""
    item = for_session(session_id)
    if item is None:
        return
    item.used = time.monotonic()
    if item._mark[1] and not item.lock.acquire(blocking = False):
        return
    elif not item._mark[1]:
        item.lock.acquire()
    try:
        item.pull()
        item.push()
    except DeviceError:
        pass
    finally:
        item.lock.release()
