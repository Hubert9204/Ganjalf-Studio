# SPDX-License-Identifier: AGPL-3.0-only
"""scripts/ganjalf-archive-benchmark.py, whole, on an archive of a few megabytes and with made-up vectors."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "ganjalf-archive-benchmark.py"


@pytest.fixture
def benchmark(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("ganjalf_archive_benchmark", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def run(*arguments: str) -> int:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                str(SCRIPT),
                "--made-up-vectors",
                "--report",
                str(tmp_path / "report.json"),
                *arguments,
            ],
        )
        return module.main()

    module.run = run
    return module


@pytest.mark.skipif(sys.platform != "linux", reason = "the measure is made on Linux")
def test_kill_resume_change_and_clean_up(benchmark, monkeypatch, tmp_path):
    monkeypatch.setattr(
        benchmark.shutil, "disk_usage", lambda _: type("Room", (), {"free": 10**12})
    )
    work = tmp_path / "work"

    assert benchmark.run("--sizes", "0.06", "--work", str(work)) == 0

    report = json.loads((tmp_path / "report.json").read_text())
    first, second = report["sizes"]
    assert 0 < first["killed_at"] < first["documents"]
    assert first["read_again"] == second["read_again"] == 0
    assert second["indexed"] == second["documents"] > first["documents"]
    assert second["search"]["found"] >= 38
    assert report["changed"] == {"read_again": 1, "gone": 1, "originals_identical": True}
    assert not work.exists()


def test_it_does_not_start_without_room_or_over_a_folder(benchmark, monkeypatch, tmp_path):
    monkeypatch.setattr(
        benchmark.shutil, "disk_usage", lambda _: type("Room", (), {"free": 30 * 10**9})
    )
    assert benchmark.run("--sizes", "20", "--work", str(tmp_path / "work")) == 1
    assert not (tmp_path / "work").exists()

    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "note.txt").write_text("keep")
    assert benchmark.run("--sizes", "1", "--work", str(mine)) == 1
    assert (mine / "note.txt").read_text() == "keep"


def test_a_full_disk_ends_it_and_keeps_what_was_measured(benchmark, monkeypatch, tmp_path):
    rooms = iter([10**12] * 9)
    monkeypatch.setattr(
        benchmark.shutil, "disk_usage", lambda _: type("Room", (), {"free": next(rooms, 10**9)})
    )
    report = tmp_path / "report.json"
    report.write_text('{"mine": 1}')
    work = tmp_path / "work"

    assert benchmark.run("--sizes", "0.06", "--work", str(work)) == 1

    assert "GB liberi" in json.loads(report.read_text())["interrupted"]
    assert json.loads((tmp_path / "report.precedente.json").read_text()) == {"mine": 1}
    assert not work.exists()


@pytest.mark.skipif(sys.platform != "linux", reason = "the measure is made on Linux")
def test_terminated_while_indexing_leaves_nothing_behind(tmp_path):
    work = tmp_path / "work"
    code = (
        "import runpy, shutil, sys; shutil.disk_usage = lambda _: type('Room', (), {'free': 10**12});"
        f"sys.argv = ['x', '--made-up-vectors', '--sizes', '0.06', '--work', {str(work)!r}, "
        f"'--report', {str(tmp_path / 'report.json')!r}]; sys.exit(runpy.run_path({str(SCRIPT)!r})['main']())"
    )
    # __main__ is this line, so the indexing process is started from the script's own path.
    child = subprocess.Popen([sys.executable, "-c", code], stdout = subprocess.PIPE, text = True)
    for line in child.stdout:
        if "documenti," in line:
            break
    child.send_signal(signal.SIGTERM)
    assert child.wait(30) == 130
    assert not work.exists()
    assert json.loads((tmp_path / "report.json").read_text())["interrupted"] == "fermata a mano"
    left = subprocess.run(["pgrep", "-f", str(work)], capture_output = True, text = True).stdout
    assert left == "", "no indexing process goes on alone"


# ---- the shell script around it: a checkout of its own, with stand-ins that write down what they were asked -------


@pytest.fixture
def around(tmp_path, monkeypatch):
    repo, data = tmp_path / "repo" / "scripts", tmp_path / "data"
    (data / "unsloth_studio" / "bin").mkdir(parents = True)
    repo.mkdir(parents = True)
    shutil.copy(SCRIPT.with_suffix(".sh"), repo)
    told = tmp_path / "told.txt"
    told.touch()
    (repo / "ganjalf-remote.sh").write_text(
        f'echo "$1" >> {told}\ncase "$1" in stop) exit "${{STOP_CODE:-0}}" ;; start) exit "${{START_CODE:-0}}" ;; esac\n'
    )
    python = data / "unsloth_studio" / "bin" / "python"
    python.write_text(
        "#!/usr/bin/env bash\n"
        f'[ "$2" != --only-check ] || {{ echo check >> {told}; exit "${{CHECK_CODE:-0}}"; }}\n'
        f'trap "echo cleaned >> {told}; exit 130" TERM\n'
        f"echo measure >> {told}\n"
        'for _ in $(seq "${MEASURE_STEPS:-1}"); do sleep 0.1; done\nexit "${MEASURE_CODE:-0}"\n'
    )
    python.chmod(0o755)

    class Health(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Health)
    port = server.server_address[1]
    threading.Thread(target = server.serve_forever, daemon = True).start()

    def launch(on = True, **settings):
        if not on:
            server.shutdown()
            server.server_close()
        return subprocess.Popen(
            # Under nohup, or in the background of a script, they come in ignored and bash cannot trap them.
            [
                *("env", "--default-signal=HUP,INT,TERM", "bash"),
                str(repo / "ganjalf-archive-benchmark.sh"),
            ],
            env = {
                "PATH": "/usr/bin:/bin",
                "HOME": str(tmp_path),
                "GANJALF_HOME": str(data),
                "GANJALF_PORT": str(port),
                **{name: str(value) for name, value in settings.items()},
            },
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            start_new_session = True,
        )

    yield type(
        "Around", (), {"launch": staticmethod(launch), "told": lambda: told.read_text().split()}
    )
    if server.fileno() != -1:
        server.shutdown()
        server.server_close()


linux = pytest.mark.skipif(sys.platform != "linux", reason = "a script for Linux")


@linux
@pytest.mark.parametrize(
    "settings, code, said",
    [
        ({}, 0, "di nuovo acceso"),
        ({"MEASURE_CODE": 1}, 1, "di nuovo acceso"),
        ({"START_CODE": 1}, 1, "NON e' ripartito (codice 1)"),
        ({"START_CODE": 3}, 3, "non ha ancora confermato"),
        ({"MEASURE_CODE": 7, "START_CODE": 1}, 7, "NON e' ripartito (codice 1)"),
    ],
)
def test_ganjalf_comes_back_and_what_went_wrong_is_the_code(around, settings, code, said):
    child = around.launch(**settings)
    out, _ = child.communicate(timeout = 30)
    assert child.returncode == code and said in out
    assert around.told() == ["check", "stop", "measure", "start"]


@linux
@pytest.mark.parametrize("sent", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_interrupted_it_cleans_and_starts_ganjalf_again(around, sent, tmp_path):
    child = around.launch(MEASURE_STEPS = 300)
    until = time.monotonic() + 10
    while "measure" not in around.told() and time.monotonic() < until:
        time.sleep(0.05)
    time.sleep(0.3)
    child.send_signal(sent)
    assert child.wait(15) == 130
    assert around.told() == ["check", "stop", "measure", "cleaned", "start"]
    if sent == signal.SIGHUP:
        assert "di nuovo acceso" in (tmp_path / "ganjalf-misura-archivio.log").read_text()


@linux
def test_one_that_was_off_stays_off(around):
    child = around.launch(on = False)
    out, _ = child.communicate(timeout = 30)
    assert child.returncode == 0 and around.told() == ["check", "measure"], out


@linux
def test_without_room_nothing_is_stopped(around):
    child = around.launch(CHECK_CODE = 1)
    child.communicate(timeout = 30)
    assert child.returncode == 1 and around.told() == ["check"]


@linux
def test_a_stop_refused_measures_nothing(around):
    child = around.launch(STOP_CODE = 1)
    child.communicate(timeout = 30)
    assert child.returncode == 1 and around.told() == ["check", "stop", "start"]
