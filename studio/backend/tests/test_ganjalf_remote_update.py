# SPDX-License-Identifier: AGPL-3.0-only
"""scripts/ganjalf-remote-update.sh, with a real ``systemd --user``, the real launcher and a stand-in server.

The stand-in does what Ganjalf does as seen from outside: the record of its port, /api/health, the protection
that hides it from ``ss -p`` once Python was used, and a hard quit at the second SIGTERM.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "ganjalf-remote-update.sh"
NEEDED = ("bash", "git", "ss", "systemctl", "systemd-run", "flock", "python3", "curl")


def _systemd_answers() -> bool:
    if sys.platform != "linux" or os.getuid() == 0 or any(not shutil.which(n) for n in NEEDED):
        return False
    done = subprocess.run(["systemctl", "--user", "show-environment"], capture_output = True)
    return done.returncode == 0 and Path("/sys/fs/cgroup/cgroup.controllers").exists()


pytestmark = pytest.mark.skipif(not _systemd_answers(), reason = "no systemd --user here")

SERVER = '''#!/usr/bin/env python3
"""Come Ganjalf per chi lo guarda da fuori: record, /api/health, protezione, chiusura forzata al secondo SIGTERM."""
import ctypes, http.server, os, pathlib, signal, sys, threading, time
a = sys.argv; host = a[a.index("-H") + 1]; port = int(a[a.index("-p") + 1])
home = pathlib.Path(os.environ["UNSLOTH_STUDIO_HOME"]); log = home / "eventi"
def note(t): log.open("a").write(f"{t}\\n")
if (home / "non_parte").exists(): sys.exit(4)
time.sleep(float((home / "lento").read_text()) if (home / "lento").exists() else 0)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/usa-python": ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
        b = b'{"status":"healthy"}'; self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *x): pass
s = http.server.ThreadingHTTPServer((host, port), H)
me = os.getpid(); st = open(f"/proc/{me}/stat").read(); t = st[st.rindex(")") + 1:].split()[19]
rec = home / f"studio-{port}-{me}.pid"
rec.write_text(f"{me}\\n0\\n{host}\\nlinux:{open('/proc/sys/kernel/random/boot_id').read().strip()}:{t}\\n")
note(f"su {me} host={host} extra={os.environ.get('GANJALF_PROVA','')}")
stop = threading.Event()
def term(n, f):
    signal.signal(signal.SIGTERM, signal.SIG_DFL); note(f"term {me}"); stop.set()
signal.signal(signal.SIGTERM, term)
threading.Thread(target=s.serve_forever, daemon=True).start()
while not stop.wait(.2): pass
if (home / "non_si_ferma").exists(): time.sleep(600)
s.shutdown(); s.server_close(); time.sleep(2); rec.unlink(); note(f"chiuso bene {me}")
'''


def _git(where, *args):
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(where), *args],
        capture_output = True,
        text = True,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _free_port() -> int:
    with socket.socket() as one:
        one.bind(("127.0.0.1", 0))
        return one.getsockname()[1]


class Computer:
    """A checkout one commit behind its remote, an installation, and a server to start."""

    def __init__(self, root: Path):
        self.root = root
        self.port = _free_port()
        self.prefix = f"ganjalf-prova-{uuid.uuid4().hex[:8]}-"
        self.data = root / "data"
        self.repo = root / "Ganjalf-Studio"
        self.other = root / "altrove"
        self.others: list[subprocess.Popen] = []
        remote = root / "remote.git"
        subprocess.run(["git", "init", "-q", "--bare", str(remote)], check = True)
        subprocess.run(
            ["git", "clone", "-q", str(remote), str(self.other)], check = True, capture_output = True
        )
        _git(self.other, "checkout", "-q", "-b", "engineering-studio")
        for name in ("scripts", "studio/frontend"):
            (self.other / name).mkdir(parents = True)
        shutil.copy(REPO / "scripts" / "ganjalf-launch.sh", self.other / "scripts")
        (self.other / "studio/frontend/a").write_text("a")
        (self.other / "pyproject.toml").write_text("")
        self.publish("uno")
        subprocess.run(
            ["git", "clone", "-q", "-b", "engineering-studio", str(remote), str(self.repo)],
            check = True,
            capture_output = True,
        )
        program = self.data / "unsloth_studio/bin/unsloth"
        program.parent.mkdir(parents = True)
        program.write_text(SERVER)
        program.chmod(0o755)
        built = _git(self.repo, "rev-parse", "HEAD:studio/frontend", "HEAD:pyproject.toml")
        (self.data / ".ganjalf-installed").write_text(" ".join(built.split()) + " \n")
        self.env = {
            **{k: v for k, v in os.environ.items() if not k.startswith(("GANJALF", "UNSLOTH"))},
            "HOME": str(root),
            "GANJALF_HOME": str(self.data),
            "GANJALF_PORT": str(self.port),
            "GANJALF_PAGE_CHECK": "0",
            "GANJALF_NO_BROWSER": "1",
            "GANJALF_UPDATE_REPO": str(self.repo),
            "GANJALF_UPDATE_PREFIX": self.prefix,
            "GANJALF_UPDATE_STOP_SECONDS": "15",
            "GANJALF_UPDATE_START_SECONDS": "30",
        }

    def publish(self, text: str) -> str:
        (self.other / "testo").write_text(text)
        _git(self.other, "add", "-A")
        _git(self.other, "commit", "-qm", text)
        _git(self.other, "push", "-q", "origin", "engineering-studio")
        return _git(self.other, "rev-parse", "HEAD")

    @property
    def commit(self) -> str:
        return _git(self.repo, "rev-parse", "HEAD")

    def update(self, *args, **env):
        done = subprocess.run(
            ["bash", str(SCRIPT), *args],
            env = {**self.env, **env},
            capture_output = True,
            text = True,
            timeout = 120,
        )
        print(done.stdout, done.stderr)
        return done.returncode, done.stdout

    def start(
        self,
        unit: str = "",
        **env,
    ) -> int:
        """As its owner does, from a terminal, or in a unit as an earlier update did."""
        given = {
            k: v for k, v in {**self.env, **env}.items() if k.startswith("GANJALF") or k == "HOME"
        }
        command = ["bash", "scripts/ganjalf-launch.sh"]
        if unit:
            sets = [f"--setenv={k}={v}" for k, v in given.items()]
            subprocess.run(
                [
                    "systemd-run",
                    "--user",
                    "--quiet",
                    f"--unit={self.prefix}{unit}",
                    f"--working-directory={self.repo}",
                    *sets,
                    *command,
                ],
                check = True,
            )
        else:
            self.others.append(
                subprocess.Popen(
                    command,
                    cwd = self.repo,
                    env = {**self.env, **env},
                    stdout = subprocess.DEVNULL,
                    start_new_session = True,
                )
            )
        return self.wait()

    def wait(self) -> int:
        for _ in range(150):
            found = self.servers()
            if found:
                return found[-1]
            time.sleep(0.1)
        raise AssertionError("the stand-in server did not start")

    def servers(self) -> list[int]:
        pids = [int(p.stem.rsplit("-", 1)[1]) for p in self.data.glob(f"studio-{self.port}-*.pid")]
        return [pid for pid in pids if Path(f"/proc/{pid}").exists()]

    def uses_python(self) -> None:
        """What hides the server: a model that uses Python or the terminal."""
        urllib.request.urlopen(f"http://127.0.0.1:{self.port}/usa-python", timeout = 5).read()

    def seen_by_ss(self) -> str:
        return subprocess.run(
            ["ss", "-Hltnp", f"sport = :{self.port}"], capture_output = True, text = True
        ).stdout

    def events(self) -> list[str]:
        file = self.data / "eventi"
        return file.read_text().splitlines() if file.exists() else []

    def close(self) -> None:
        for name in ("non_si_ferma", "non_parte", "lento"):
            (self.data / name).unlink(missing_ok = True)
        subprocess.run(
            ["systemctl", "--user", "kill", "--signal=KILL", f"{self.prefix}*"], capture_output = True
        )
        subprocess.run(
            ["systemctl", "--user", "reset-failed", f"{self.prefix}*"], capture_output = True
        )
        for one in self.others:
            try:
                os.killpg(one.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            one.wait()


@pytest.fixture
def computer(tmp_path):
    # One update at a time for each user is what the script promises: parallel test workers take turns.
    with Path(tempfile.gettempdir(), f"ganjalf-update-tests-{os.getuid()}").open("w") as turn:
        fcntl.flock(turn, fcntl.LOCK_EX)
        one = Computer(tmp_path)
        try:
            yield one
        finally:
            one.close()


def _nothing_happened(computer, pid, before) -> None:
    assert computer.commit == before
    assert computer.servers() == [pid]
    assert not any(e.startswith("term") for e in computer.events())


def test_two_updates_in_a_row_the_second_after_python_was_used(computer):
    first = computer.start()
    target = computer.publish("due")
    code, said = computer.update()
    assert code == 0 and computer.commit == target
    second = computer.wait()
    assert second != first and f"PID {second}" in said and "avviato a mano" in said

    assert f"pid={second}," in computer.seen_by_ss()
    computer.uses_python()
    assert "pid=" not in computer.seen_by_ss(), "the protection hides it: the old way finds nothing"

    target = computer.publish("tre")
    code, said = computer.update()
    assert code == 0 and computer.commit == target
    third = computer.wait()
    assert third not in (first, second) and f"Arresto controllato del backend {second}" in said
    assert "ExecStart=" in said and f"WorkingDirectory={computer.repo}" in said
    # Each one was asked once, and had the time to close its work.
    for pid in (first, second):
        assert (
            computer.events().count(f"term {pid}") == 1
            and f"chiuso bene {pid}" in computer.events()
        )


def test_looking_changes_nothing(computer):
    pid, before = computer.start("0"), computer.commit
    computer.uses_python()
    computer.publish("due")
    code, said = computer.update("--prova")
    assert code == 0 and f"PID {pid}" in said and "Solo prova" in said
    _nothing_happened(computer, pid, before)


def test_no_new_commit_does_not_restart(computer):
    pid, before = computer.start("0"), computer.commit
    code, said = computer.update()
    assert code == 0 and "Nessun commit nuovo" in said
    _nothing_happened(computer, pid, before)


@pytest.mark.parametrize(
    "case", ["dirty", "branch", "diverged", "stale", "two", "unit", "lock", "root folder"]
)
def test_what_is_not_certain_is_refused_and_nothing_changes(computer, case):
    pid = computer.start("0")
    computer.uses_python()
    record = computer.data / f"studio-{computer.port}-{pid}.pid"
    held = None
    computer.publish("due")
    env = {}
    if case == "dirty":
        (computer.repo / "testo").write_text("mio")
        said_why = "modifiche locali"
    elif case == "branch":
        _git(computer.repo, "checkout", "-q", "-b", "altro")
        said_why = "non su engineering-studio"
    elif case == "diverged":
        _git(computer.repo, "commit", "-q", "--allow-empty", "-m", "mio")
        said_why = "avanzamento diretto"
    elif case == "stale":
        lines = record.read_text().splitlines()
        record.write_text(
            "\n".join([*lines[:3], lines[3][:-1] + str((int(lines[3][-1]) + 1) % 10)]) + "\n"
        )
        said_why = "altro processo"
    elif case == "two":
        lines = record.read_text()
        (computer.data / f"studio-{computer.port}-1{pid}.pid").write_text(lines)
        said_why = "piu' di un Ganjalf"
    elif case == "unit":
        subprocess.run(
            ["systemd-run", "--user", "--quiet", f"--unit={computer.prefix}9", "sleep", "60"],
            check = True,
        )
        said_why = "attiva anche l'unita'"
    elif case == "lock":
        lock = (
            Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
            / "ganjalf-update.lock"
        )
        held = lock.open("w")
        fcntl.flock(held, fcntl.LOCK_EX)
        said_why = "gia' in corso"
    else:
        env["GANJALF_HOME"] = str(computer.root / "vuota")
        said_why = "non so con certezza"
    before = computer.commit
    try:
        code, said = computer.update(**env)
    finally:
        if held:
            held.close()
    assert code == 1 and said_why in said and "Nessun processo fermato" in said
    assert computer.commit == before and Path(f"/proc/{pid}").exists()
    assert not any(e.startswith("term") for e in computer.events())


def test_the_service_it_was_started_from_is_left_alone(computer):
    """A desktop may run the terminal itself as a service of the user, with other work in it."""
    terminal = f"terminale-{computer.port}"
    sets = [
        f"--setenv={k}={v}"
        for k, v in computer.env.items()
        if k.startswith("GANJALF") or k == "HOME"
    ]
    subprocess.run(
        ["systemd-run", "--user", "--quiet", f"--unit={terminal}"]
        + [f"--working-directory={computer.repo}", *sets]
        + ["bash", "-c", "bash scripts/ganjalf-launch.sh; sleep 300"],
        check = True,
    )
    try:
        first = computer.wait()
        computer.uses_python()
        computer.publish("due")
        code, said = computer.update()
        assert code == 0 and "avviato a mano" in said and "la chiudo" not in said
        assert f"chiuso bene {first}" in computer.events() and computer.servers() != [first]
        active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", terminal])
        assert active.returncode == 0
    finally:
        subprocess.run(["systemctl", "--user", "kill", "--signal=KILL", terminal], check = False)
        subprocess.run(["systemctl", "--user", "reset-failed", terminal], capture_output = True)


def test_the_port_of_somebody_else_is_not_ours(computer):
    """A record of Ganjalf alone is not enough: the socket has to be of the same unit."""
    pid = computer.start("0")
    computer.publish("due")
    with socket.create_server(("127.0.0.2", computer.port)):
        code, said = computer.update()
    assert code == 1 and "non risulta del processo" in said
    _nothing_happened(computer, pid, computer.commit)


def test_a_server_that_does_not_close_is_not_forced(computer):
    pid, before = computer.start("0"), computer.commit
    computer.uses_python()
    (computer.data / "non_si_ferma").touch()
    computer.publish("due")
    code, said = computer.update(GANJALF_UPDATE_STOP_SECONDS = "3")
    assert code == 1 and "Non lo forzo" in said
    assert computer.commit == before and computer.servers() == [pid]
    assert computer.events().count(f"term {pid}") == 1


def test_a_port_taken_in_the_meantime_starts_no_second_server(computer):
    computer.start("0")
    before = computer.commit
    computer.publish("due")
    thief = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"""
import socket, time
while True:
    try:
        s = socket.create_server(("127.0.0.1", {computer.port})); break
    except OSError:
        time.sleep(0.01)
time.sleep(60)""",
        ]
    )
    try:
        code, said = computer.update()
    finally:
        thief.kill()
        thief.wait()
    assert code == 1 and "occupata" in said and "SPENTO" in said
    assert computer.commit == before and computer.servers() == []


def test_a_start_that_fails_is_said_and_not_undone(computer):
    computer.start("0")
    target = computer.publish("due")
    (computer.data / "non_parte").touch()
    code, said = computer.update()
    assert code == 1 and "si e' chiusa durante l'avvio" in said and "SPENTO" in said
    assert computer.commit == target


def test_a_slow_start_is_not_called_a_success(computer):
    computer.start("0")
    computer.publish("due")
    (computer.data / "lento").write_text("20")
    code, said = computer.update(GANJALF_UPDATE_START_SECONDS = "3")
    assert code == 3 and "NON CONFERMATO" in said


def test_the_settings_of_the_last_start_are_kept(computer):
    """Open to the home network before, open after."""
    computer.start("0", GANJALF_HOST = "0.0.0.0", GANJALF_PROVA = "due parole 'e' \"virgolette\"")
    computer.publish("due")
    code, _ = computer.update()
    assert code == 0
    started = [e for e in computer.events() if e.startswith("su ")]
    assert len(started) == 2
    assert [e.split(" ", 2)[2] for e in started][0] == [e.split(" ", 2)[2] for e in started][1]
    assert "host=0.0.0.0" in started[1] and "virgolette" in started[1]


def test_it_never_uses_what_it_must_not():
    code = "\n".join(
        l for l in SCRIPT.read_text(encoding = "utf-8").splitlines() if not l.lstrip().startswith("#")
    )
    for word in (
        "sudo",
        "pkill",
        "killall",
        "SIGKILL",
        "kill -9",
        "kill -KILL",
        "PR_SET",
        "eval",
        "reset --hard",
    ):
        assert word not in code, word


@pytest.mark.parametrize("how", ["unit stopped", "launcher asked", "Ctrl+C"])
def test_the_launcher_lets_the_server_close_its_work(computer, how):
    """Turning the computer off stops the unit: launcher and server are both told, and a second SIGTERM from the
    launcher would make the server quit in the middle."""
    pid = computer.start()
    if how == "unit stopped":
        # The unit as the update makes it.
        computer.publish("due")
        assert computer.update()[0] == 0
        pid = computer.wait()
        subprocess.run(
            ["systemctl", "--user", "stop", f"{computer.prefix}*"], check = True, timeout = 60
        )
    elif how == "launcher asked":
        computer.others[-1].terminate()
    else:
        os.killpg(computer.others[-1].pid, signal.SIGINT)
    for _ in range(100):
        if not Path(f"/proc/{pid}").exists():
            break
        time.sleep(0.1)
    assert not Path(f"/proc/{pid}").exists()
    assert f"chiuso bene {pid}" in computer.events()
    assert computer.events().count(f"term {pid}") == 1


@pytest.mark.parametrize("when", ["starting", "running"])
def test_a_second_ctrl_c_still_makes_it_quit(computer, when):
    (computer.data / "non_si_ferma").touch()
    pid = computer.start()
    launcher = computer.others[-1]
    if when == "running":
        time.sleep(1.5)
    os.killpg(launcher.pid, signal.SIGINT)
    time.sleep(1.5)
    assert Path(f"/proc/{pid}").exists() and launcher.poll() is None
    os.killpg(launcher.pid, signal.SIGINT)
    launcher.wait(timeout = 10)
    assert not Path(f"/proc/{pid}").exists()
