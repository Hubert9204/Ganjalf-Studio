# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a folder the user opened to the page, with no program installed. The device is the page's own code
(frontend/src/features/devices/in-browser), run by node on a folder of this disk, against the real server. What the
program promises the page has to keep too, so its tests are run again here."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from core.devices import ganjalf_device as program, links, sync
from core.inference import tools
from storage import devices_db as db

# The fixtures, and the promises that do not depend on how the program is started.
from .test_ganjalf_devices import (  # noqa: F401
    Laptop,
    _until,
    files,
    project,
    quick,
    server,
    test_a_copy_that_was_lost_here_deletes_nothing_there,
    test_a_deleted_project_leaves_the_files_on_the_device,
    test_a_device_that_dies_in_the_middle_leaves_whole_files_and_goes_on,
    test_a_large_deletion_waits_for_the_user,
    test_a_new_project_goes_on_a_folder_that_has_files,
    test_a_removed_device_is_out_at_once_and_stays_out,
    test_a_renamed_folder_an_empty_one_and_a_file_that_becomes_a_folder,
    test_a_request_that_is_forged_or_played_again_is_refused,
    test_a_restarted_server_goes_on_from_where_it_was,
    test_changed_on_both_sides_the_device_keeps_its_own_and_the_agent_hears_it,
    test_changes_that_could_not_be_sent_arrive_when_the_device_is_back,
    test_devices_belong_to_one_account,
    test_git_works_on_the_copy_and_its_commits_reach_the_device,
    test_settings_of_the_user_are_a_part_of_the_project,
    test_the_agent_hears_that_the_user_saved_what_a_background_command_was_writing,
    test_the_device_itself_refuses_a_large_deletion_without_the_word,
    test_when_the_versions_before_fill_their_space_nothing_is_replaced_and_the_user_is_told,
    test_without_the_device_nothing_runs_and_nothing_is_called_done,
    who,
)

DRIVER = Path(__file__).resolve().parents[2] / "frontend/tests/helpers/own-folder-device.ts"


def _node() -> str | None:
    node = shutil.which("node")
    if node is None or not DRIVER.exists():
        return None
    said = subprocess.run([node, "--version"], capture_output = True, text = True).stdout
    major, minor = (int(part) for part in said.strip().lstrip("v").split(".")[:2])
    return node if (major, minor) >= (22, 18) else None  # it reads TypeScript by itself since then


NODE = _node()
pytestmark = pytest.mark.skipif(NODE is None, reason = "needs node 22.18 or later")


class Page:
    """A browser tab with a folder open to it."""

    def __init__(self, server: str, home: Path):
        self.server, self.kept, self.root = server, home / "kept.json", home / "Projects"
        self.root.mkdir(parents = True)
        self.process, self.id = None, None

    def _run(self, code: str) -> None:
        self.process = subprocess.Popen(
            [NODE, "--no-warnings", str(DRIVER), self.server, code, str(self.root), str(self.kept)],
            stdout = subprocess.DEVNULL,
        )

    def connect(self) -> None:
        self._run(links.new_code()["code"])
        (device,) = _until(db.list_devices)
        self.id = device["id"]
        self.online()

    def online(self):
        return _until(lambda: links.live(self.id))

    def stop(self) -> None:
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            self.process = None
            if self.id:
                _until(lambda: links.live(self.id) is None)

    def start(self) -> None:
        self._run("-")
        self.online()


@pytest.fixture
def laptop(server, tmp_path):  # noqa: F811
    page = Page(server, tmp_path / "page")
    page.connect()
    yield page
    page.stop()


def test_a_tool_works_in_the_folder_and_what_it_replaced_is_kept(project):  # noqa: F811
    assert files(project.here) == {"README.md": "# Shop\n", "src/cart.py": "total = 1\n"}
    # The user, with the file manager: Ganjalf is not told, and works on it all the same.
    (project.there / "README.md").write_text("# The shop\n")
    (project.there / "da casa.txt").write_text("messo a mano\n")
    code = (
        "import os\nprint(open('README.md').read(), open('da casa.txt').read())\n"
        "open('src/cart.py', 'w').write('total = 2\\n')\nos.makedirs('a/b')\n"
        "open('a/b/c.txt', 'w').write('new\\n')\nos.remove('README.md')"
    )
    result = tools.execute_tool("python", {"code": code}, session_id = "project-p1")
    assert "# The shop" in result and "messo a mano" in result and "Error" not in result
    assert files(project.there) == {
        "src/cart.py": "total = 2\n",
        "a/b/c.txt": "new\n",
        "da casa.txt": "messo a mano\n",
    }
    trash = project.laptop.root / ".ganjalf-trash"
    kept = {path.name: path.read_text() for path in trash.rglob("*") if path.is_file()}
    assert kept == {".gitignore": "*\n", "README.md": "# The shop\n", "cart.py": "total = 1\n"}
    assert db.get_project("p1")["problem"] is None


def test_large_and_many_files(project):  # noqa: F811
    big = os.urandom(program.BUNDLE_BYTES * 2 + 12345)
    (project.here / "big.bin").write_bytes(big)
    for number in range(900):
        (project.here / f"f{number}.txt").write_text(str(number))
    project.push()
    assert (project.there / "big.bin").read_bytes() == big
    assert {path.read_text() for path in project.there.glob("f*.txt")} == {
        str(n) for n in range(900)
    }
    (project.there / "big2.bin").write_bytes(big[::-1])
    project.pull()
    assert (project.here / "big2.bin").read_bytes() == big[::-1]
    assert project.push().pushed == []


def test_what_is_not_worked_on_stays_where_it_is(project, tmp_path):  # noqa: F811
    outside = tmp_path / "secret.txt"
    outside.write_text("mine")
    there = project.there
    (there / "link.txt").symlink_to(outside)
    (there / "node_modules" / "x").mkdir(parents = True)
    (there / "node_modules" / "x" / "index.js").write_text("x")
    (there / ".ganjalfignore").write_text("*.key\nprivate/notes*\n")
    (there / "a.key").write_text("k")
    (there / "private").mkdir()
    (there / "private" / "notes.txt").write_text("n")
    (there / "private" / "other.txt").write_text("o")
    project.pull()
    assert set(files(project.here)) == {
        ".ganjalfignore",
        "README.md",
        "src/cart.py",
        "private/other.txt",
    }
    project.push()
    assert (there / "a.key").read_text() == "k" and (there / "node_modules/x/index.js").exists()


def test_the_page_writes_nothing_outside_the_folder_or_into_gits_settings(project):  # noqa: F811
    link = links.live(project.laptop.id)
    (project.laptop.root / "kept.txt").write_text("not of the project")
    names = [
        "../kept.txt",
        "/etc/x",
        "a/../../kept.txt",
        "a\\..\\b",
        ".git/config",
        ".git/hooks/pre-commit",
        ".GIT/config",
        "git~1/config",
        "x\u202ey",
        ".ganjalfignore",
        ".ganjalf-trash/x",
    ]
    steps = [{"do": "write", "path": name, "new": ["0" * 64, 1, 0], "was": None} for name in names]
    order = {"do": "change", "root": "r1", "folder": "shop", "steps": steps, "known": 3}
    ((about, _),) = link.ask(order, content = lambda wanted: program.pack([({"step": 0}, b"x")]))
    assert all(end.startswith("refused") for end in about["ends"]), about["ends"]
    assert (project.laptop.root / "kept.txt").read_text() == "not of the project"
    assert files(project.there) == {"README.md": "# Shop\n", "src/cart.py": "total = 1\n"}


def test_a_folder_whose_permission_is_taken_back_is_closed(project):  # noqa: F811
    shut = Path(f"{project.laptop.kept}.shut")
    shut.touch()
    _until(lambda: links.live(project.laptop.id) and links.live(project.laptop.id).roots == [])
    (project.here / "README.md").write_text("# Mine\n")
    with pytest.raises(links.DeviceError, match = "no longer allowed"):
        project.push()
    assert (project.there / "README.md").read_text() == "# Shop\n"
    shut.unlink()
    _until(lambda: links.live(project.laptop.id) and links.live(project.laptop.id).roots)
    project.push()
    assert (project.there / "README.md").read_text() == "# Mine\n"


def test_a_folder_that_is_gone_is_not_an_empty_project(project):  # noqa: F811
    project.there.rename(project.there.with_name("moved"))
    with pytest.raises(links.DeviceError):
        project.pull()
    assert files(project.here) == {"README.md": "# Shop\n", "src/cart.py": "total = 1\n"}


def test_one_folder_open_from_a_browser_and_from_the_program(
    project, server, tmp_path, monkeypatch
):  # noqa: F811
    """The same folder reached in two ways, by two projects that change the same file: the second finds that it is no
    longer what it knew, and says so. Neither writes over the other."""
    other = Laptop(server, tmp_path / "program")
    other.root.rmdir()
    other.root = project.laptop.root
    before = {device["id"] for device in db.list_devices()}
    other.run(
        "connect",
        server,
        links.new_code()["code"],
        "--folder",
        str(other.root),
        "--name",
        "PC",
        wait = False,
    )
    (device,) = _until(lambda: [d for d in db.list_devices() if d["id"] not in before])
    other.id = device["id"]
    other.online()
    copy = tmp_path / "copy2"
    copy.mkdir()
    try:
        monkeypatch.setattr(tools, "_get_workdir", lambda *a, **k: str(copy))
        db.release_project("p2")
        (root,) = links.live(other.id).roots
        db.place_project("p2", other.id, root["id"], "shop", str(project.there))
        second = sync.mirror("p2")
        second.pull()
        assert files(copy) == files(project.here)
        (project.here / "README.md").write_text("# From the browser\n")
        (copy / "README.md").write_text("# From the program\n")
        monkeypatch.setattr(tools, "_get_workdir", lambda *a, **k: str(project.here))
        assert project.push().lost == []
        monkeypatch.setattr(tools, "_get_workdir", lambda *a, **k: str(copy))
        assert second.push().lost == ["README.md"]
        assert (project.there / "README.md").read_text() == "# From the browser\n"
        assert (copy / "README.md").read_text() == "# From the browser\n"
    finally:
        db.release_project("p2")
        other.stop()


def test_a_file_the_page_may_not_write_in_is_said_until_the_user_decides(project):  # noqa: F811
    """The page was closed between making a new file and seeing its date. In CI this came once in many runs, and the
    agent had heard nothing of it: here it is made to happen."""
    import json
    import time

    project.laptop.stop()
    (project.there / "new.txt").write_text("")
    note = Path(f"{project.laptop.kept}.unfinished")
    note.write_text(json.dumps([{"path": "new.txt", "at": int(time.time() * 1000), "made": None}]))
    project.laptop.start()
    code = "open('new.txt', 'w').write('by Ganjalf')"
    for command in (code, "print(1)"):  # not only the first time
        said = tools.execute_tool("python", {"code": command}, session_id = "project-p1")
        assert "not saved on the user's device: new.txt" in said and "cannot be told" in said
    assert "new.txt" in sync.unsaved("project-p1")
    assert (project.there / "new.txt").read_text() == ""
    assert (project.here / "new.txt").read_text() == "by Ganjalf"
    (project.there / "new.txt").unlink()  # the user did not make it
    assert "not saved" not in tools.execute_tool(
        "python", {"code": "print(1)"}, session_id = "project-p1"
    )
    assert (project.there / "new.txt").read_text() == "by Ganjalf"
