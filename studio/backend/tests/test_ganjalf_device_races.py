# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the user saves a file while Ganjalf changes it. The save is put before every single step the system is asked
for, one run for each, in the two ways programs save: over the file, and with a new file in its place. Whatever the
moment, what the user saved is there when it is over. The same for a crash at each of those steps."""

from __future__ import annotations

import hashlib
import os

import pytest

from core.devices import ganjalf_device as program

MINE, NEW, OLD = "saved by the user", "by Ganjalf", "as it was"


def entry(text: str) -> tuple:
    return (hashlib.sha256(text.encode()).hexdigest(), len(text.encode()), 0)


def over(path):
    with open(path, "w") as handle:
        handle.write(MINE)


def with_a_new_file(path):
    beside = f"{path}.user-tmp"
    handle = REAL["open"](beside, os.O_WRONLY | os.O_CREAT, 0o644)
    REAL["write"](handle, MINE.encode())
    REAL["close"](handle)
    REAL["replace"](beside, path)


STEPS = ("open", "rename", "link", "unlink", "chmod", "stat", "replace")
REAL = {name: getattr(os, name) for name in (*STEPS, "write", "close")}


class Steps:
    """Counts what is asked of the system, and does something before the step that is asked for."""

    def __init__(self, monkeypatch, at: int, act):
        self.count, self.at, self.act, self.busy = 0, at, act, False
        for name in STEPS:
            monkeypatch.setattr(program.os, name, self._around(REAL[name]))
        # What the program asks before it uses them.
        monkeypatch.setattr(
            program.os, "supports_follow_symlinks", {program.os.link, program.os.stat}
        )

    def _around(self, real):
        def step(*args, **kwargs):
            if not self.busy:
                self.count += 1
                if self.count == self.at:
                    self.busy = True
                    try:
                        self.act()
                    finally:
                        self.busy = False
            return real(*args, **kwargs)

        return step


def operations(folder):
    return {
        "write": lambda: folder.write("a.txt", iter([NEW.encode()]), entry(NEW), entry(OLD)),
        "delete": lambda: folder.delete("a.txt", entry(OLD)),
        "move": lambda: folder.move("a.txt", "sub/b.txt", entry(OLD)),
        "new": lambda: folder.write("sub/new.txt", iter([NEW.encode()]), entry(NEW), None),
        "move onto": lambda: folder.move("a.txt", "sub/new.txt", entry(OLD)),
    }


def attempt(what, tmp_path, monkeypatch, at, act):
    root = tmp_path / f"{at}"
    (root / "sub").mkdir(parents = True)
    (root / "a.txt").write_text(OLD)
    kept: list[tuple[str, bytes]] = []
    folder = program.Folder(root, lambda path, content: kept.append((path, content)))
    end = "ok"
    with monkeypatch.context() as patch:
        steps = Steps(patch, at, lambda: act(root))
        try:
            operations(folder)[what]()
        except program.Changed:
            end = "changed"
    return root, kept, end, steps.count >= at


@pytest.mark.parametrize("save", [over, with_a_new_file])
@pytest.mark.parametrize("what", ["write", "delete", "move", "new", "move onto"])
def test_what_the_user_saves_meanwhile_is_there_at_the_end(what, save, tmp_path, monkeypatch):
    where = "sub/new.txt" if what in ("new", "move onto") else "a.txt"
    at, ends = 1, set()
    while True:
        root, kept, end, reached = attempt(
            what, tmp_path, monkeypatch, at, lambda r: save(r / where)
        )
        if not reached:
            break
        ends.add(end)
        everything = {
            str(p.relative_to(root)): p.read_text() for p in root.rglob("*") if p.is_file()
        }
        assert everything.get(where) == MINE, (at, end, everything, kept)
        # Nothing of ours is left lying about, and what was replaced is somewhere.
        assert not [name for name in everything if ".ganjalf-" in name], (at, everything)
        if what != "new":
            texts = [*everything.values(), *(content.decode() for _, content in kept)]
            # Or it was the user who saved over it: in the old place, or in the new one once it was there.
            assert (
                OLD in texts
                or everything.get("a.txt") == MINE
                or (what, end) == ("move onto", "ok")
            ), at
        at += 1
    assert at > 5 and "changed" in ends  # it was tried in the middle, not only at the ends


class Crash(BaseException):
    pass


@pytest.mark.parametrize("what", ["write", "delete", "move", "new"])
def test_a_crash_at_any_step_loses_nothing_and_the_next_look_finds_it_whole(
    what, tmp_path, monkeypatch
):
    def stop():
        raise Crash

    at = 1
    while True:
        root = tmp_path / f"{at}"
        (root / "sub").mkdir(parents = True)
        (root / "a.txt").write_text(OLD)
        kept: list[bytes] = []
        folder = program.Folder(root, lambda path, content, kept = kept: kept.append(content))
        with monkeypatch.context() as patch:
            # Nothing runs after a crash: the ways back are cut too.
            patch.setattr(program.Folder, "_back", lambda *a: None)
            steps = Steps(patch, at, stop)
            dead = []
            for name in ("unlink", "rename", "link"):
                step = getattr(program.os, name)

                def once_alive(
                    *args,
                    step = step,
                    **kwargs,
                ):
                    if dead:
                        raise Crash
                    try:
                        return step(*args, **kwargs)
                    except Crash:
                        dead.append(True)
                        raise

                patch.setattr(program.os, name, once_alive)
            patch.setattr(
                program.os, "supports_follow_symlinks", {program.os.link, program.os.stat}
            )
            try:
                operations(folder)[what]()
            except Crash:
                pass
        if steps.count < at:
            break
        found, _ = program.Folder(
            root, lambda path, content, kept = kept: kept.append(content)
        ).scan()
        texts = {(root / name).read_text() for name, (kind, _, _) in found.items() if kind != "d"}
        assert OLD in texts | {content.decode() for content in kept}, (at, found, kept)
        assert not texts - {OLD, NEW}, (at, texts)  # never half a file, nor an empty one
        assert all(".ganjalf-" not in name for name in found), (at, found)
        if what == "write":
            assert "a.txt" in found, at  # it would look deleted
        at += 1
    assert at > 5


def test_a_program_that_goes_on_writing_in_the_file_it_had_open(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_text(OLD)
    kept = []
    folder = program.Folder(tmp_path, lambda path, content: kept.append(content.decode()))
    with open(tmp_path / "a.txt", "a") as log:

        def pieces():
            yield NEW.encode()

        real = program._Parent.place

        def place(self, source, part):
            log.write(" and more")
            log.flush()
            real(self, source, part)

        monkeypatch.setattr(program._Parent, "place", place)
        folder.write("a.txt", pieces(), entry(NEW), entry(OLD))
    assert (tmp_path / "a.txt").read_text() == NEW and kept == [OLD, f"{OLD} and more"]


def test_the_same_size_and_the_same_date_are_not_the_same_file(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("one")
    os.utime(path, ns = (10**18, 10**18))
    folder = program.Folder(tmp_path)
    (seen, _, _) = folder.entry("a.txt")
    path.write_text("two")
    os.utime(path, ns = (10**18, 10**18))
    assert folder.scan()[0]["a.txt"][0] != seen
    with pytest.raises(program.Changed):
        folder.write("a.txt", iter([b"new"]), entry("new"), (seen, 3, 0))
    assert path.read_text() == "two"


def test_without_hard_links_nothing_is_put_over_a_file_either(tmp_path, monkeypatch):
    def none(*_a, **_k):
        raise PermissionError("not on this disk")

    monkeypatch.setattr(program.os, "link", none)
    (tmp_path / "a.txt").write_text(OLD)
    folder = program.Folder(tmp_path)
    folder.write("a.txt", iter([NEW.encode()]), entry(NEW), entry(OLD))
    assert (tmp_path / "a.txt").read_text() == NEW and os.listdir(tmp_path) == ["a.txt"]
    with pytest.raises(program.Changed):
        folder.write("a.txt", iter([b"x"]), entry("x"), None)


def test_copies_stay_a_week_and_when_they_fill_their_space_nothing_more_is_replaced(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("GANJALF_DEVICE_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(program, "TRASH_BYTES", 25)
    root = tmp_path / "root"
    root.mkdir()
    trash = program.Trash()
    folder = program.Folder(root, trash.keeper({"id": "r"}))
    for name in ("a", "b", "c"):
        (root / name).write_text("0123456789")
    folder.delete("a", entry("0123456789"))
    folder.delete("b", entry("0123456789"))
    for change in (
        lambda: folder.delete("c", entry("0123456789")),
        lambda: folder.write("c", iter([b"x"]), entry("x"), entry("0123456789")),
    ):
        with pytest.raises(program.NoRoom, match = "no room to keep"):
            change()
        assert (root / "c").read_text() == "0123456789" and os.listdir(root) == ["c"]
    # Both copies are still there: none made room for another before its week was over.
    copies = [path for path in trash.path.rglob("*") if path.is_file()]
    assert sorted(path.name for path in copies) == ["a", "b"]
    (day,) = trash.path.iterdir()
    day.rename(day.with_name("2020-01-01"))
    folder.delete("c", entry("0123456789"))
    assert [path.name for path in trash.path.rglob("*") if path.is_file()] == ["c"]


def test_two_copies_of_one_file_in_the_same_second_are_two(tmp_path, monkeypatch):
    monkeypatch.setenv("GANJALF_DEVICE_HOME", str(tmp_path / "data"))
    trash = program.Trash()
    keep = trash.keeper({"id": "r"})
    keep("a.txt", b"1")
    keep("a.txt", b"2")
    assert sorted(p.read_bytes() for p in trash.path.rglob("a.txt")) == [b"1", b"2"]
