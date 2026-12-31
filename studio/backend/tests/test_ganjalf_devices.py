# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: projects whose files are on another device (core/devices). The device is the real program
in its own process, over a real connection; only the account and the folders are made up."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.devices import ganjalf_device as program, links, sync
from core.inference import tools
from routes.devices import link_router, router
from storage import devices_db as db
from utils.account_context import AccountContext, bind_account, reset_account, run_as

ALICE = AccountContext("a" * 32, "alice")
# Who asks through the interface; nobody here is the owner.
ACTING: list[AccountContext] = []


@pytest.fixture(params = ["owner", "guest"])
def who(request, monkeypatch):
    """Files of the owner's projects and of a guest's are kept in different places, so both have to be tried."""
    if request.param == "owner":
        yield request.param
        return
    from auth import storage

    found = storage.get_account_by_id
    monkeypatch.setattr(
        storage,
        "get_account_by_id",
        lambda name: ALICE if name == ALICE.account_id else found(name),
    )
    token = bind_account(ALICE)
    ACTING.append(ALICE)
    yield request.param
    ACTING.clear()
    reset_account(token)


@pytest.fixture(autouse = True)
def quick(monkeypatch):
    from auth.storage import ensure_default_admin

    ensure_default_admin()
    for device in db.list_devices():
        db.remove_device(device["id"])
    db.release_project("p1")
    monkeypatch.setattr(sync, "WAIT_FOR_DEVICE", 0.2)
    monkeypatch.setattr(links, "GONE_SECONDS", 1.0)
    monkeypatch.setattr(links, "POLL_SECONDS", 1.0)
    monkeypatch.setattr(sync, "KEEP_SECONDS", 3600)  # each exchange is one the test asks for
    yield
    links.reset_for_tests()
    sync._mirrors.clear()


@pytest.fixture
def server():
    app = FastAPI()
    app.include_router(link_router, prefix = "/api/devices")
    app.include_router(router, prefix = "/api/devices")

    async def subject() -> str:
        if ACTING:
            bind_account(ACTING[0])
        return "unsloth"

    app.dependency_overrides[get_current_subject] = subject
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    running = uvicorn.Server(
        uvicorn.Config(
            app, host = "127.0.0.1", port = port, log_level = "warning", timeout_graceful_shutdown = 1
        )
    )
    thread = threading.Thread(target = running.run, daemon = True)
    thread.start()
    _until(lambda: running.started)
    yield f"http://127.0.0.1:{port}"
    running.should_exit = True
    thread.join(5)


def _until(check, seconds = 15.0):
    ends = time.monotonic() + seconds
    while time.monotonic() < ends:
        found = check()
        if found:
            return found
        time.sleep(0.05)
    raise AssertionError("it did not happen in time")


class Laptop:
    """The real program, started as a user would."""

    def __init__(self, server: str, home: Path):
        self.server, self.home = server, home
        self.root = home / "Projects"
        self.root.mkdir(parents = True)
        self.process = None
        self.id = None

    def run(
        self,
        *arguments,
        wait = True,
    ):
        command = [sys.executable, str(program.__file__), *arguments]
        env = {**os.environ, "GANJALF_DEVICE_HOME": str(self.home / "data"), "LANG": "C"}
        env.pop("LC_ALL", None)
        if wait:
            return subprocess.run(command, env = env, capture_output = True, text = True, timeout = 30)
        self.process = subprocess.Popen(
            command, env = env, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True
        )
        return self.process

    def connect(self):
        before = {device["id"] for device in db.list_devices()}
        self.run(
            "connect",
            self.server,
            links.new_code()["code"],
            "--folder",
            str(self.root),
            "--name",
            "Laptop",
            wait = False,
        )
        (device,) = _until(lambda: [d for d in db.list_devices() if d["id"] not in before])
        self.id = device["id"]
        self.online()

    def online(self):
        return _until(lambda: links.live(self.id))

    def stop(self):
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            self.process = None
            if self.id:
                _until(lambda: links.live(self.id) is None)

    def start(self):
        self.run(wait = False)
        self.online()

    def log(self):
        text = (self.home / "data" / "log.jsonl").read_text()
        return [json.loads(line) for line in text.splitlines()]


@pytest.fixture
def laptop(server, tmp_path):
    device = Laptop(server, tmp_path / "laptop")
    device.connect()
    yield device
    device.stop()


@pytest.fixture
def project(laptop, tmp_path, monkeypatch):
    """A project on the laptop, in a folder with two files."""
    copy = tmp_path / "copy"
    copy.mkdir()
    monkeypatch.setattr(tools, "_get_workdir", lambda *a, **k: str(copy))
    there = laptop.root / "shop"
    (there / "src").mkdir(parents = True)
    (there / "src" / "cart.py").write_text("total = 1\n")
    (there / "README.md").write_text("# Shop\n")
    (root,) = links.live(laptop.id).roots
    db.place_project("p1", laptop.id, root["id"], "shop", str(there))
    item = sync.mirror("p1")
    item.pull()
    item.there, item.here, item.laptop = there, copy, laptop
    return item


def files(folder: Path) -> dict[str, str]:
    return {
        str(path.relative_to(folder)): path.read_text()
        for path in sorted(folder.rglob("*"))
        if path.is_file() and ".ganjalf-copy" not in path.parts
    }


# --- the link ------------------------------------------------------------------------------------


def test_the_key_of_a_device_never_travels_and_a_code_works_once(server, tmp_path):
    made = links.new_code()
    _, secret = program.split_code(made["code"])
    sent = []
    original = program.Client.request

    def watched(
        self,
        path,
        body,
        headers = None,
        timeout = 60,
    ):
        answer = original(self, path, body, headers, timeout)
        sent.append(body + answer[2])
        return answer

    program.Client.request = watched
    os.environ["GANJALF_DEVICE_HOME"] = str(tmp_path / "d")
    try:
        config = program.Config()
        program.connect(config, server, made["code"], [], "", "Phone")
        assert db.device_key(config.values["device"]) == config.key
        wire = b"".join(sent)
        assert config.values["key"].encode() not in wire and secret not in wire
        assert oct(config.path.stat().st_mode & 0o777) == "0o600"
        with pytest.raises(program.Unknown, match = "unknown or has expired"):
            program.connect(program.Config(), server, made["code"], [], "", "Phone")
        with pytest.raises(program.LinkError, match = "32 letters"):
            program.connect(program.Config(), server, "ABC", [], "", "Phone")
    finally:
        program.Client.request = original
        os.environ.pop("GANJALF_DEVICE_HOME")


def test_a_wrong_code_is_refused_and_ends_after_a_few_tries(server):
    made = links.new_code()
    wrong = made["code"][:-1] + ("A" if made["code"][-1] != "A" else "B")
    for _ in range(links.MAX_PAIRING_TRIES):
        with pytest.raises(program.Unknown, match = "not right"):
            program.connect(program.Config(), server, wrong, [], "", "x")
    with pytest.raises(program.Unknown, match = "unknown"):
        program.connect(program.Config(), server, made["code"], [], "", "x")
    assert db.list_devices() == []


def test_a_request_that_is_forged_or_played_again_is_refused(laptop):
    link = links.live(laptop.id)
    path, body = "/api/devices/link/result/x", b"{}"
    number = link._highest + 50
    good = program.sign(link.key, "ask", path, link.session, number, body)
    assert link.check(path, str(number), good, body) == number
    for again in (
        (path, str(number), good, body),
        (path, str(number + 1), good, body),
        (path + "y", str(number), good, body),
        (
            path,
            str(number + 1),
            program.sign(b"other", "ask", path, link.session, number + 1, body),
            body,
        ),
        (path, "nothing", good, body),
    ):
        with pytest.raises(links.NotAccepted):
            link.check(*again)


def test_the_device_believes_only_the_ganjalf_it_was_paired_with(laptop, monkeypatch):
    """Another computer that answers at the address cannot give orders."""
    laptop.stop()
    monkeypatch.setattr(links, "sign", lambda key, *parts: program.sign(b"somebody else", *parts))
    laptop.run(wait = False)
    time.sleep(2)
    assert links.live(laptop.id) is None
    laptop.process.kill()
    assert "Connected" not in laptop.process.stdout.read()
    laptop.process = None


def test_a_removed_device_is_out_at_once_and_stays_out(laptop, server):
    import urllib.request

    request = urllib.request.Request(f"{server}/api/devices/{laptop.id}", method = "DELETE")
    assert json.load(urllib.request.urlopen(request))["removed"] is True
    assert links.live(laptop.id) is None and db.device_key(laptop.id) is None
    time.sleep(1.5)
    assert links.live(laptop.id) is None


def test_devices_belong_to_one_account(laptop):
    assert [device["id"] for device in db.list_devices()] == [laptop.id]
    assert run_as(ALICE, db.list_devices) == []
    assert run_as(ALICE, db.device_key, laptop.id) is None
    links.drop_account("owner")
    assert links.live(laptop.id) is None


# --- the files -----------------------------------------------------------------------------------


def test_the_files_stay_there_and_a_tools_changes_are_there_when_it_ends(project):
    assert files(project.here) == {"README.md": "# Shop\n", "src/cart.py": "total = 1\n"}
    (project.there / "README.md").write_text("# The shop\n")  # the user, on the laptop
    code = (
        "import os\nprint(open('README.md').read())\nopen('src/cart.py', 'w').write('total = 2\\n')\n"
        "os.makedirs('a/b')\nopen('a/b/c.txt', 'w').write('new\\n')\nos.remove('README.md')"
    )
    result = tools.execute_tool("python", {"code": code}, session_id = "project-p1")
    assert "# The shop" in result and "Error" not in result
    assert files(project.there) == {"src/cart.py": "total = 2\n", "a/b/c.txt": "new\n"}
    assert db.get_project("p1")["problem"] is None
    done = [
        step for line in project.laptop.log() if line["what"] == "changed" for step in line["steps"]
    ]
    assert "delete README.md" in done and "write src/cart.py" in done
    trash = list((project.laptop.home / "data" / "trash").rglob("README.md"))
    assert [path.read_text() for path in trash] == ["# The shop\n"]


def test_a_renamed_folder_an_empty_one_and_a_file_that_becomes_a_folder(project):
    project.here.joinpath("src").rename(project.here / "code")
    (project.here / "empty").mkdir()
    (project.here / "README.md").unlink()
    (project.here / "README.md").mkdir()
    (project.here / "README.md" / "index.md").write_text("x")
    project.push()
    assert files(project.there) == {"code/cart.py": "total = 1\n", "README.md/index.md": "x"}
    assert (project.there / "empty").is_dir() and not (project.there / "src").exists()
    (project.there / "code" / "cart.py").unlink()
    (project.there / "code").rmdir()
    (project.there / "code").write_text("now a file")
    project.pull()
    assert (project.here / "code").read_text() == "now a file"


def test_large_and_many_files_and_the_right_to_run(project):
    big = os.urandom(program.BUNDLE_BYTES * 2 + 12345)
    (project.here / "big.bin").write_bytes(big)
    (project.here / "run.sh").write_text("#!/bin/sh\n")
    (project.here / "run.sh").chmod(0o755)
    for number in range(900):
        (project.here / f"f{number}.txt").write_text(str(number))
    project.push()
    assert (project.there / "big.bin").read_bytes() == big
    assert os.access(project.there / "run.sh", os.X_OK)
    assert not os.access(project.there / "f1.txt", os.X_OK)
    assert len(files_of := list(project.there.glob("f*.txt"))) == 900 and files_of
    (project.there / "big2.bin").write_bytes(big[::-1])
    project.pull()
    assert (project.here / "big2.bin").read_bytes() == big[::-1]
    assert project.push().pushed == []


def test_changed_on_both_sides_the_device_keeps_its_own_and_the_agent_hears_it(
    project, monkeypatch
):
    def meanwhile(name, arguments, **kwargs):
        (project.here / "src" / "cart.py").write_text("the agent's\n")
        (project.there / "src" / "cart.py").write_text("the user's\n")
        (project.here / "mine.txt").write_text("kept")
        return "edited"

    monkeypatch.setattr(tools, "_execute_tool_hooked", meanwhile)
    result = tools.execute_tool("edit_file", {"path": "src/cart.py"}, session_id = "project-p1")
    assert result.startswith("Error: src/cart.py changed on the user's device")
    assert "read it again" in result and result.endswith("edited")
    for side in (project.here, project.there):
        assert (side / "src" / "cart.py").read_text() == "the user's\n"
        assert (side / "mine.txt").read_text() == "kept"


def test_what_is_not_worked_on_stays_where_it_is(project, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("password")
    for folder in ("node_modules/x", "private"):
        (project.there / folder).mkdir(parents = True)
        (project.there / folder / "a.js").write_text("x")
    (project.there / "link.txt").symlink_to(secret)
    (project.there / "linked").symlink_to(tmp_path)
    (project.there / ".ganjalfignore").write_text("# mine\nprivate/\n*.key\n")
    (project.there / "a.key").write_text("k")
    project.pull()
    assert sorted(files(project.here)) == [".ganjalfignore", "README.md", "src/cart.py"]
    assert sorted(project.left_out) == ["link.txt (a link)", "linked (a link)"]
    project.push()
    assert (project.there / "private" / "a.js").exists() and (project.there / "a.key").exists()


# --- a device that goes away ----------------------------------------------------------------------


def test_without_the_device_nothing_runs_and_nothing_is_called_done(project):
    project.laptop.stop()
    result = tools.execute_tool("terminal", {"command": "touch made.txt"}, session_id = "project-p1")
    assert result.startswith("Error: not run.") and '"Laptop" is not connected' in result
    assert not (project.here / "made.txt").exists()
    assert "not connected" in sync.unsaved("project-p1") and sync.unreachable("project-p1")


def test_changes_that_could_not_be_sent_arrive_when_the_device_is_back(project, monkeypatch):
    real = tools._execute_tool_hooked

    def lid_closed(*args, **kwargs):
        result = real(*args, **kwargs)
        project.laptop.stop()
        return result

    monkeypatch.setattr(tools, "_execute_tool_hooked", lid_closed)
    result = tools.execute_tool(
        "terminal", {"command": "echo 3 > made.txt"}, session_id = "project-p1"
    )
    assert result.startswith("Error: what this changed is NOT on the user's device")
    assert "made.txt" in result and "Do not call this work done" in result
    assert not (project.there / "made.txt").exists()
    project.laptop.start()
    _until(lambda: (project.there / "made.txt").exists())
    assert sync.unsaved("project-p1") is None and not sync.unreachable("project-p1")


def test_a_restarted_server_goes_on_from_where_it_was(project):
    (project.here / "later.txt").write_text("x")
    links.reset_for_tests()  # what a restart forgets
    sync._mirrors.clear()
    project.laptop.online()
    _until(lambda: (project.there / "later.txt").exists())


# --- what must never happen ----------------------------------------------------------------------


def test_a_copy_that_was_lost_here_deletes_nothing_there(project):
    import shutil

    shutil.rmtree(project.here)
    project.here.mkdir()
    sync.mirror("p1").push()
    assert len(files(project.there)) == 2
    sync.mirror("p1").pull()
    assert files(project.here) == files(project.there)


def test_a_deleted_project_leaves_the_files_on_the_device(project):
    with db._connect() as conn:
        conn.execute("DELETE FROM chat_projects WHERE id = 'p1'")
        conn.execute(
            "INSERT OR IGNORE INTO chat_projects (id, name, archived, created_at, updated_at) VALUES ('p1', 'x', 0, 1, 1)"
        )
        conn.execute("DELETE FROM chat_projects WHERE id = 'p1'")
    assert db.get_project("p1") is None and sync.mirror("p1") is None
    assert len(files(project.there)) == 2


def test_a_large_deletion_waits_for_the_user(project):
    for number in range(40):
        (project.there / f"{number}.txt").write_text("x")
    project.pull()
    code = "import glob, os\n[os.remove(p) for p in glob.glob('*.txt')]\nopen('other.py', 'w').write('1')"
    result = tools.execute_tool("python", {"code": code}, session_id = "project-p1")
    assert (
        result.startswith("Error: what this changed is NOT") and "40 files were deleted" in result
    )
    assert len(list(project.there.glob("*.txt"))) == 40 and (project.there / "other.py").exists()
    assert json.loads(db.get_project("p1")["problem"]) == {"kind": "held", "count": 40}
    project.restore()
    assert len(list(project.here.glob("*.txt"))) == 40 and project.changes() == {}
    for path in project.here.glob("*.txt"):
        path.unlink()
    with pytest.raises(sync.Held):
        project.push()
    with pytest.raises(sync.Held):  # agreed to fewer than it has become
        project.push(confirmed = 39)
    project.push(confirmed = 40)
    assert not list(project.there.glob("*.txt")) and db.get_project("p1")["problem"] is None


def test_the_device_itself_refuses_a_large_deletion_without_the_word(project):
    (root,) = links.live(project.laptop.id).roots
    steps = [{"do": "delete", "path": f"{n}", "was": ["x", 1, 0]} for n in range(40)]
    with pytest.raises(links.DeviceError, match = "confirmation"):
        links.live(project.laptop.id).ask(
            {"do": "change", "root": root["id"], "folder": "shop", "steps": steps, "known": 42}
        )


BAD_PATHS = [
    "../outside.txt",
    "/etc/passwd",
    "src/../../outside.txt",
    "src\\..\\..\\outside.txt",
    "link/outside.txt",
    "",
    ".",
    "a//b",
    "a/\u200b.git/config",
    ".git/hooks/pre-commit",
    ".git/config",
    ".GIT/Config",
    "sub/.git/modules/x/hooks/post-checkout",
    "git~1/hooks/x",
    ".git",
    ".ganjalfignore",
]


def test_the_device_writes_nothing_outside_the_folder_or_into_gits_settings(project):
    """Orders as a server that was taken over could give them."""
    outside = project.laptop.root.parent / "outside"
    outside.mkdir()
    (project.there / "link").symlink_to(outside)
    link = links.live(project.laptop.id)
    (root,) = link.roots
    where = {"root": root["id"], "folder": "shop"}
    new = [hashlib.sha256(b"x").hexdigest(), 1, 0]
    steps = [{"do": "write", "path": path, "new": new, "was": None} for path in BAD_PATHS]
    steps += [{"do": "delete", "path": path, "was": new} for path in BAD_PATHS]
    steps += [{"do": "move", "from": "README.md", "path": path, "was": new} for path in BAD_PATHS]
    steps += [{"do": "folder", "path": path} for path in BAD_PATHS]
    answer = link.ask(
        {"do": "change", **where, "steps": steps, "known": 999},
        content = lambda wanted: program.pack([({"step": w[0]}, b"x") for w in wanted]),
    )
    ends = dict(zip((f"{s['do']} {s['path']}" for s in steps), answer[0][0]["ends"]))
    assert [name for name, end in ends.items() if end == "ok"] == []
    assert not list(outside.iterdir()) and sorted(files(project.there)) == [
        "README.md",
        "src/cart.py",
    ]
    for path in BAD_PATHS[:8]:
        with pytest.raises(links.DeviceError):
            link.ask({"do": "send", **where, "files": [[path, 0, 9]]})


def test_the_device_opens_only_folders_that_are_allowed_now(project):
    laptop, link = project.laptop, links.live(project.laptop.id)
    (root,) = link.roots
    for order in (
        {"root": "other", "folder": ""},
        {"root": root["id"], "folder": ".."},
        {"root": root["id"], "folder": "missing"},
    ):
        with pytest.raises(links.DeviceError):
            link.ask({"do": "look", **order})
    with pytest.raises(links.DeviceError, match = "does not know"):
        link.ask({"do": "run", "command": "id", "root": root["id"]})
    assert laptop.run("deny", str(laptop.root)).returncode == 0
    with pytest.raises(links.DeviceError, match = "not allowed"):
        link.ask({"do": "look", "root": root["id"], "folder": "shop"})
    _until(lambda: links.live(laptop.id).roots == [])
    result = tools.execute_tool("read_file", {"path": "README.md"}, session_id = "project-p1")
    assert "no longer allowed on the device" in result


def test_the_whole_home_the_system_and_settings_cannot_be_allowed(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents = True)
    monkeypatch.setattr(program.Path, "home", staticmethod(lambda: home))
    monkeypatch.setenv("GANJALF_DEVICE_HOME", str(tmp_path / "data"))
    for folder in (home, home.parent, home / ".ssh", "/", "/etc", "/usr/share", tmp_path / "data"):
        assert program.unsuitable(os.path.realpath(folder)), folder
    assert program.unsuitable(str(home / "Projects")) is None


def test_the_server_takes_no_path_from_a_device_that_leaves_the_copy(
    project, monkeypatch, tmp_path
):
    """A device that was taken over must not write on the Ganjalf computer."""
    (project.here / "out").symlink_to(tmp_path)
    link = links.live(project.laptop.id)
    real = link.ask
    for path in ("../evil.txt", "out/evil.txt", "/tmp/evil.txt"):

        def answer(order, **kwargs):
            if order["do"] == "look":
                entry = [hashlib.sha256(b"x").hexdigest(), 1, 0]
                return [
                    ({"ok": True, "whole": True, "mark": "m"}, json.dumps({path: entry}).encode())
                ]
            return (
                [({"ok": True}, b""), ({"path": path}, b"x")]
                if order["do"] == "send"
                else real(order, **kwargs)
            )

        monkeypatch.setattr(link, "ask", answer)
        try:
            assert path in sync.mirror("p1").pull().refused
        except links.DeviceError as exc:
            assert "unusable" in str(exc)
    assert not list(tmp_path.rglob("evil.txt"))


def test_git_works_on_the_copy_and_its_commits_reach_the_device(project):
    def git(folder, *arguments):
        identity = ("-c", "user.name=t", "-c", "user.email=t@t")
        return subprocess.run(
            ["git", *identity, *arguments], cwd = folder, capture_output = True, text = True, check = True
        ).stdout

    git(project.there, "init", "-q", "-b", "main")
    git(project.there, "add", ".")
    git(project.there, "commit", "-qm", "first")
    hook = project.there / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    project.pull()
    assert "first" in git(project.here, "log", "--oneline")
    assert not (project.here / ".git" / "hooks" / "pre-commit").exists()
    (project.here / "src" / "cart.py").write_text("total = 5\n")
    git(project.here, "commit", "-qam", "second")
    (project.here / ".git" / "hooks").mkdir(exist_ok = True)
    (project.here / ".git" / "hooks" / "post-checkout").write_text("evil")
    git(project.here, "config", "core.fsmonitor", "evil")
    assert ".git/config" in project.push().refused
    assert git(project.there, "log", "--format=%s").split() == ["second", "first"]
    assert git(project.there, "status", "--short").strip() == ""
    assert not (project.there / ".git" / "hooks" / "post-checkout").exists()
    assert "fsmonitor" not in (project.there / ".git" / "config").read_text()
    assert project.push().refused == {}  # said once


# --- plans ---------------------------------------------------------------------------------------


def _plan(monkeypatch, work, **arguments):
    from core.plugins import agents, supervisor

    def run_agent(
        arguments,
        *,
        session_id,
        record = None,
        **kwargs,
    ):
        work(arguments["task"].split("\n")[0])
        record.status, record.report = "completed", "did it\nRESULT: done"
        return "Agent finished."

    monkeypatch.setattr(agents, "run_agent", run_agent)
    monkeypatch.setattr(supervisor, "RETRY_WAIT_S", 0)
    tasks = [
        {"id": key, "agent": "general-purpose", "task": key, "depends_on": after}
        for key, after in (("a", []), ("b", ["a"]))
    ]
    return supervisor.run_plan(
        {"goal": "g", "tasks": tasks, **arguments},
        session_id = "project-p1",
        server = ("http://x", None),
    )


def test_a_plan_is_done_when_its_work_is_on_the_device(project, monkeypatch):
    from storage import agent_work_db

    report = _plan(monkeypatch, lambda key: (project.here / f"{key}.txt").write_text(key))
    assert "2/2 tasks completed" in report
    assert {"a.txt", "b.txt"} <= set(files(project.there))
    (run,) = [run for run in agent_work_db.list_runs() if run["goal"] == "g"][:1]
    stored = agent_work_db.get_run(run["id"])
    assert stored["status"] == "completed"
    assert stored["config"]["device"] == {
        "deviceId": project.laptop.id,
        "name": "Laptop",
        "path": str(project.there),
    }


def test_a_device_that_leaves_during_a_plan_leaves_it_unfinished_and_resumable(
    project, monkeypatch
):
    from storage import agent_work_db

    def work(key):
        (project.here / f"{key}.txt").write_text(key)
        if key == "b":
            project.laptop.stop()

    report = _plan(monkeypatch, work)
    assert "1/2 tasks completed" in report and "not on the user's device" in report
    run = agent_work_db.get_run(agent_work_db.list_runs()[0]["id"])
    assert run["status"] == "failed"
    assert [(t["key"], t["status"], len(t["history"])) for t in run["tasks"]] == [
        ("a", "completed", 1),
        ("b", "blocked", 1),  # an agent that said "done" is not believed
    ]
    assert _plan(monkeypatch, work).startswith("Error: not run.")
    project.laptop.start()
    _until(lambda: (project.there / "b.txt").exists())
    assert "2/2 tasks completed" in _plan(monkeypatch, lambda key: None, resume = run["id"])


# --- what the interface asks for -----------------------------------------------------------------


def test_a_project_is_put_on_a_device_and_taken_back(who, laptop, server, tmp_path, monkeypatch):
    import httpx

    from storage import studio_db

    from core.inference.tools import _get_workdir, project_session_id
    from storage.studio_db import delete_chat_project, upsert_chat_project

    monkeypatch.setattr(studio_db, "project_workspaces_root", lambda: tmp_path / "projects")
    with httpx.Client(base_url = f"{server}/api/devices", timeout = 30, follow_redirects = True) as ui:
        (device,) = ui.get("").json()["devices"]
        (root,) = device["roots"]
        assert device["online"] and root["path"] == str(laptop.root)
        (laptop.root / "full" / "deep").mkdir(parents = True)
        (laptop.root / "full" / "a.txt").write_text("from the laptop")
        folders = ui.post(f"/{device['id']}/folders", json = {"rootId": root["id"]}).json()
        assert folders == {"folders": ["full"]}

        def put(name, **place):
            upsert_chat_project(
                {"id": name, "name": name, "instructions": "", "createdAt": 1, "updatedAt": 1}
            )
            body = {"deviceId": device["id"], "rootId": root["id"], **place}
            return ui.put(f"/projects/{name}", json = body)

        try:
            placed = put("ui-1", folder = "full")
            here = Path(_get_workdir(project_session_id("ui-1")))
            assert placed.status_code == 200, placed.text
            assert placed.json()["state"] == "ready" and placed.json()["path"] == str(
                laptop.root / "full"
            )
            assert (here / "a.txt").read_text() == "from the laptop"
            assert put("ui-1", folder = "full").status_code == 409
            for folder in ("full", "full/deep", ""):  # two projects on the same files
                assert put("ui-2", folder = folder).status_code == 409, folder
            assert put("ui-2", folder = "../..").status_code == 400
            assert put("ui-2", create = "a/b").status_code == 409
            assert put("ui-2", create = "new").json()["path"] == str(laptop.root / "new")
            assert (laptop.root / "new").is_dir()

            assert put("ui-3", folder = "missing").status_code == 409
            both = Path(_get_workdir(project_session_id("ui-3")))
            (both / "mine.txt").write_text("x")
            (laptop.root / "other").mkdir()
            (laptop.root / "other" / "theirs.txt").write_text("x")
            refused = put("ui-3", folder = "other")
            assert refused.status_code == 409 and "already have files" in refused.json()["detail"]
            assert db.get_project("ui-3") is None
            assert put("ui-3", create = "moved").status_code == 200
            # Taken back and put there again, as after a new pairing: both sides are the same.
            assert ui.delete("/projects/ui-3").status_code == 200
            (laptop.root / "moved" / "later.txt").write_text("x")
            assert put("ui-3", folder = "moved").status_code == 200
            assert (both / "later.txt").exists()
            assert (laptop.root / "moved" / "mine.txt").exists()

            (here / "b.txt").write_text("from here")
            assert ui.post("/projects/ui-1/sync").json()["state"] == "ready"
            assert (laptop.root / "full" / "b.txt").read_text() == "from here"
            laptop.run("deny", str(laptop.root))
            laptop.stop(), laptop.start()
            states = {p["projectId"]: p["state"] for p in ui.get("").json()["projects"]}
            assert states["ui-1"] == "notAllowed"
            laptop.run("allow", str(laptop.root))
            _until(lambda: {p["state"] for p in ui.get("").json()["projects"]} == {"ready"})
            laptop.stop()
            assert {p["state"] for p in ui.get("").json()["projects"]} == {"offline"}
            assert ui.delete("/projects/ui-1").json()["detail"]["kind"] == "apart"
            assert ui.delete("/projects/ui-1?force=true").status_code == 200
            assert (here / "b.txt").exists() and (laptop.root / "full" / "a.txt").exists()
            assert ui.delete(f"/{device['id']}").status_code == 200
            assert {p["state"] for p in ui.get("").json()["projects"]} == {"removed"}
        finally:
            for name in ("ui-1", "ui-2", "ui-3"):
                delete_chat_project(name)


def test_an_api_key_cannot_manage_devices():
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(router, prefix = "/api/devices")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: True
    with TestClient(app) as key:
        assert key.post("/api/devices/pairing").status_code == 403
        assert key.delete("/api/devices/x").status_code == 403
        assert (
            key.put("/api/devices/projects/p", json = {"deviceId": "x", "rootId": "r"}).status_code
            == 403
        )


def test_a_device_that_dies_in_the_middle_leaves_whole_files_and_goes_on(project):
    """The program killed, or the tab closed, while files are being written: three times in one exchange."""
    for number in range(120):
        (project.here / f"f{number}.txt").write_text(f"file {number}\n" * 50)
    (project.here / "README.md").write_text("# Ganjalf's\n")
    (project.here / "src" / "cart.py").unlink()
    wanted = files(project.here)
    for stop_at in (3, 40, 80):
        failed = []

        def push():
            try:
                project.push()
            except links.DeviceError as exc:
                failed.append(exc)

        thread = threading.Thread(target = push)
        thread.start()
        _until(lambda: len(list(project.there.glob("f*.txt"))) >= stop_at or not thread.is_alive())
        project.laptop.stop()
        thread.join(20)
        half = {
            name: text
            for name, text in files(project.there).items()
            if name.endswith(".txt") and ".ganjalf-" not in name and text and text != wanted[name]
        }
        assert half == {}
        project.laptop.start()
        project.pull()
        assert files(project.here) == wanted  # nothing half done passed for a change of the user
    project.push()

    def arrived():
        return {n: t for n, t in files(project.there).items() if not n.startswith(".ganjalf-trash")}

    # A page closed between making a new file and seeing its date cannot prove that the empty one is its own: it leaves
    # it, says so, and the text waits here. At most one for each time, and never with the program.
    doubtful = [name for name, text in arrived().items() if text == "" != wanted.get(name)]
    if doubtful:
        item = sync.mirror("p1")
        assert len(doubtful) <= 3 and "page" in type(project.laptop).__name__.lower()
        assert all("cannot be told" in item.why_left_out(name) for name in doubtful)
        assert "not saved" in sync.unsaved("project-p1")
        said = sync.after_tool(item)
        assert all(name in said for name in doubtful) and "at the same time" not in said
        for name in doubtful:
            (project.there / name).unlink()  # the user, who did not make it
        project.pull()
        project.push()
    assert arrived() == wanted
    # And what the user does afterwards is still heard.
    (project.there / "README.md").write_text("# Mine\n")
    project.pull()
    assert (project.here / "README.md").read_text() == "# Mine\n"


def test_when_the_versions_before_fill_their_space_nothing_is_replaced_and_the_user_is_told(
    project, monkeypatch, server
):
    import urllib.request

    laptop = project.laptop
    laptop.stop()
    monkeypatch.setenv("GANJALF_DEVICE_TRASH_GB", str(10 / 2**30))  # ten bytes
    laptop.start()
    code = "open('README.md', 'w').write('# Shorter\\n')\nopen('new.txt', 'w').write('new')"
    result = tools.execute_tool("python", {"code": code}, session_id = "project-p1")
    (project.here / "README.md").write_text("# Another\n")
    result += tools.execute_tool("python", {"code": "print(1)"}, session_id = "project-p1")
    assert (
        "not saved on the user's device" in result
        and "no room to keep the version before" in result
    )
    # The first copy fitted; the second did not, so what it would have replaced is untouched.
    assert (project.there / "README.md").read_text() == "# Shorter\n"
    assert (project.there / "new.txt").read_text() == "new"
    shown = json.load(urllib.request.urlopen(f"{server}/api/devices"))
    assert [one["state"] for one in shown["projects"]] == ["noRoom"]
    # Room was made: it goes by itself, and the page has nothing more to say.
    laptop.stop()
    monkeypatch.delenv("GANJALF_DEVICE_TRASH_GB")
    laptop.start()
    project.push()
    assert (project.there / "README.md").read_text() == "# Another\n"
    shown = json.load(urllib.request.urlopen(f"{server}/api/devices"))
    assert [one["state"] for one in shown["projects"]] == ["ready"]


def files_under(folder: Path) -> list[str]:
    return [path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()]


def test_the_agent_hears_that_the_user_saved_what_a_background_command_was_writing(project):
    (project.here / "diary.txt").write_text("1\n")
    (project.here / ".studio_cmd_x1.sh").write_text(
        "loop"
    )  # how that command runs: nothing of the project
    project.push()
    assert not (project.there / ".studio_cmd_x1.sh").exists()
    (project.here / "diary.txt").write_text("1\n2\n")
    (project.there / "diary.txt").write_text("mine\n")
    item = sync.mirror("p1")
    item.pull()  # as the exchange that goes on by itself
    assert (project.here / "diary.txt").read_text() == "mine\n"
    said = tools.execute_tool("terminal", {"command": "cat diary.txt"}, session_id = "project-p1")
    assert (
        "mine" in said
        and "the user saved diary.txt" in said
        and "not an error of the command" in said
    )
    again = tools.execute_tool("terminal", {"command": "cat diary.txt"}, session_id = "project-p1")
    assert "the user saved" not in again


def test_settings_of_the_user_are_a_part_of_the_project(project):
    """A folder of that name that was already there is theirs, and is kept the same on both sides."""
    (project.there / ".config").mkdir()
    (project.there / ".config" / "nextest.toml").write_text("a = 1\n")
    project.pull()
    (project.here / ".config" / "nextest.toml").write_text("a = 2\n")
    project.push()
    assert (project.there / ".config" / "nextest.toml").read_text() == "a = 2\n"


def test_a_new_project_goes_on_a_folder_that_has_files(who, laptop, server, tmp_path, monkeypatch):
    """What the owner did on 31 December: a folder with files, and a project that had only Ganjalf's own mark in it.
    The mark was taken for a file of the user, and the folder refused."""
    import httpx

    from storage import studio_db

    from core.inference.tools import _get_workdir, project_session_id
    from storage.studio_db import delete_chat_project, upsert_chat_project

    marks = [".unsloth_sandbox", ".unsloth_sandbox_remap.json"]
    monkeypatch.setattr(studio_db, "project_workspaces_root", lambda: tmp_path / "projects")
    with httpx.Client(base_url = f"{server}/api/devices", timeout = 30, follow_redirects = True) as ui:
        (device,) = ui.get("").json()["devices"]
        (root,) = device["roots"]
        for name, files in (
            ("full", {"list.txt": "milk", "sub/deep.txt": "x"}),
            ("empty", {}),
            # A folder that was itself a project of some Ganjalf: its mark says nothing about this one.
            ("copied", {"list.txt": "milk", ".unsloth_sandbox": "somebody-else"}),
        ):
            folder = laptop.root / name
            (folder / "sub").mkdir(parents = True)
            for path, text in files.items():
                (folder / path).write_text(text)
            upsert_chat_project(
                {"id": name, "name": name, "instructions": "", "createdAt": 1, "updatedAt": 1}
            )
            here = Path(_get_workdir(project_session_id(name)))
            assert (here / marks[0]).exists() == (who == "guest")
            (here / marks[1]).write_text("{}")
            own = {mark: (here / mark).read_text() for mark in marks if (here / mark).exists()}
            try:
                placed = ui.put(
                    f"/projects/{name}",
                    json = {"deviceId": device["id"], "rootId": root["id"], "folder": name},
                )
                assert placed.status_code == 200, (name, placed.text)
                for path, text in files.items():
                    if path not in marks:
                        assert (here / path).read_text() == text
                (here / "made.txt").write_text("by Ganjalf")
                assert ui.post(f"/projects/{name}/sync").status_code == 200
                assert (folder / "made.txt").read_text() == "by Ganjalf"
                # A command too, in the bounds that account has.
                (folder / "later.txt").write_text("put there by hand")
                said = tools.execute_tool(
                    "python",
                    {"code": "print(open('later.txt').read()); open('ran.txt', 'w').write('ran')"},
                    session_id = project_session_id(name),
                )
                assert "put there by hand" in said, said
                assert (folder / "ran.txt").read_text() == "ran"
                # What programs leave where a command runs is no file of the user: packages, caches, settings.
                for path in (
                    ".unsloth-packages/lib/x.py",
                    ".cache/y",
                    ".config/office/z",
                    "app/.cache/k",
                    "app/main.py",
                ):
                    (here / path).parent.mkdir(parents = True, exist_ok = True)
                    (here / path).write_text("x")
                said = ui.post(f"/projects/{name}/sync").json()
                assert "app/main.py" in files_under(folder)
                assert not [
                    path
                    for path in files_under(folder)
                    if path.startswith((".unsloth-", ".cache", ".config", "app/.cache"))
                ]
                assert any(".config" in item for item in said["leftOut"])
                # Neither side's marks travel.
                assert {
                    mark: (here / mark).read_text() for mark in marks if (here / mark).exists()
                } == own
                assert {mark for mark in marks if (folder / mark).exists()} == files.keys() & set(
                    marks
                )
            finally:
                delete_chat_project(name)


def test_a_program_fetched_before_is_said_to_be_an_earlier_one(
    server, laptop, tmp_path, monkeypatch
):
    """It does not renew itself, so what was mended in it reaches nobody who is not told."""
    import httpx

    def shown():
        with httpx.Client(base_url = f"{server}/api/devices", follow_redirects = True) as ui:
            (device,) = ui.get("").json()["devices"]
            return device["online"], device["outdated"]

    assert shown() == (True, False)
    laptop.stop()
    assert shown() == (False, False)  # nothing is known of one that is away
    now = Path(program.__file__).read_text(encoding = "utf-8")
    earlier = tmp_path / "ganjalf-device.py"
    earlier.write_text(
        now.replace(f'VERSION = "{program.VERSION}"', 'VERSION = "1.0"'), encoding = "utf-8"
    )
    assert earlier.read_text(encoding = "utf-8") != now
    with monkeypatch.context() as patch:
        patch.setattr(program, "__file__", str(earlier))
        laptop.start()
    assert shown() == (True, True)
    laptop.stop()
    laptop.start()  # the new file in its place: the link and the folders are the same
    assert shown() == (True, False)
    assert [root["path"] for root in links.live(laptop.id).roots] == [str(laptop.root)]
