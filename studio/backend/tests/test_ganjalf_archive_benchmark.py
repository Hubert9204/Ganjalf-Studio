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

    assert benchmark.run("--sizes", "0.1", "--work", str(work)) == 0

    report = json.loads((tmp_path / "report.json").read_text())
    first, second = report["sizes"]
    assert 0 < first["killed_at"] < first["documents"] and second["exit"] == 0
    assert second["already"] == first["documents"] < second["killed_at"] < second["documents"]
    assert first["read_again"] == second["read_again"] == 0
    assert second["indexed"] == second["documents"] > first["documents"]
    assert second["search"]["found"] >= 38
    changed = report["changed"]
    assert (changed["read_again"], changed["gone"], changed["originals_identical"]) == (1, 1, True)
    assert (
        changed["exit"] == 0
        and changed["indexed"] == changed["documents"] == second["documents"] - 1
    )
    assert report["passed"] is True and report["problems"] == []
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


# ---- the judgement ---------------------------------------------------------------------------------------------------


def _good() -> dict:
    """As the version that ran on the owner's computer wrote it: without exit codes nor final counts."""
    search = {"median": 0.02, "slowest": 0.1, "found": 40, "of": 40}
    sizes = [
        {
            "gb": gb,
            "documents": n,
            "indexed": n,
            "read_again": 0,
            "status": "completed",
            "error": None,
            "search": search,
        }
        for gb, n in ((0.05, 6), (1.0, 120), (5.0, 600), (20.0, 2400))
    ]
    sizes[0]["killed_at"] = 2
    return {
        "model": "x",
        "sizes": sizes,
        "changed": {"read_again": 1, "gone": 1, "originals_identical": True},
    }


def _spoiled(where: str, **what) -> dict:
    report = _good()
    (report["changed"] if where == "changed" else report["sizes"][int(where)]).update(what)
    return report


@pytest.mark.parametrize(
    "report, said",
    [
        (_spoiled("changed", read_again = 0), "riletti 0, atteso 1"),
        (_spoiled("changed", read_again = 2400), "riletti 2400, atteso 1"),
        (_spoiled("changed", gone = 0), "spariti 0, atteso 1"),
        (_spoiled("changed", originals_identical = False), "NON sono identici"),
        (_spoiled("changed", exit = 1), "codice 1"),
        (_spoiled("changed", status = "failed"), "'failed'"),
        (_spoiled("changed", indexed = 2400, documents = 2399), "2400 documenti nell'indice e 2399"),
        (_spoiled("2", indexed = 599), "indicizzati 599 documenti su 600"),
        (_spoiled("3", read_again = 3), "riletti 3"),
        (_spoiled("3", exit = -11), "codice -11"),
        (_spoiled("0", killed_at = 6), "non prova la ripresa"),
        (_spoiled("0", killed_at = 0), "non prova la ripresa"),
        (_spoiled("1", already = 6, killed_at = 6), "non prova la ripresa"),
        (_spoiled("1", search = {"failed": "Traceback"}), "Traceback"),
        ({**_good(), "sizes": _good()["sizes"][:3]}, "20 GB: non misurati"),
        ({**_good(), "sizes": _good()["sizes"][:2] + _good()["sizes"][3:]}, "5 GB: non misurati"),
        ({**_good(), "sizes": _good()["sizes"][:1] + _good()["sizes"][2:]}, "1 GB: non misurati"),
        ({**_good(), "changed": None}, "non provati"),
        ({**_good(), "interrupted": "fermata a mano"}, "fermata a mano"),
    ],
)
def test_what_is_not_met_is_said_and_is_the_code(benchmark, capsys, report, said):
    measures = json.loads(json.dumps(report["sizes"]))
    assert benchmark.judge(report, [1, 5, 20]) == 2
    assert said in capsys.readouterr().out and report["passed"] is False
    assert report["sizes"] == measures


def test_one_large_measure_is_not_three(benchmark):
    """Twenty gigabytes indexed say nothing of how one and five went; and each size may be a document over."""
    report = _good()
    report["sizes"] = [{**report["sizes"][3], "killed_at": 100}]
    assert benchmark.verdict(report, [20]) == []
    assert benchmark.verdict(report, [1, 5, 20]) == ["1 GB: non misurati", "5 GB: non misurati"]
    for gb, met in ((0.98, False), (1.0, True), (1.009, True), (1.5, False)):
        report = _good()
        report["sizes"][1]["gb"] = gb
        assert (benchmark.verdict(report, [1, 5, 20]) == []) is met


def test_a_report_of_before_is_judged_and_not_written(benchmark, capsys, tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps(_good()))
    before = path.read_bytes()
    assert benchmark.run("--judge", str(path)) == 0
    assert "CRITERI SUPERATI" in capsys.readouterr().out
    assert path.read_bytes() == before
    path.write_text(json.dumps(_spoiled("changed", gone = 2)))
    assert benchmark.run("--judge", str(path)) == 2


@pytest.mark.skipif(sys.platform != "linux", reason = "the measure is made on Linux")
def test_a_last_update_that_does_nothing_fails_the_measure(benchmark, monkeypatch, tmp_path):
    """A whole run whose last indexing dies at once: no file read again, none gone."""
    monkeypatch.setattr(
        benchmark.shutil, "disk_usage", lambda _: type("Room", (), {"free": 10**12})
    )
    real, calls = benchmark.run_index, []

    def run_index(*arguments, **options):
        calls.append(options)
        # The rehearsal, cut and resumed; one size, cut and resumed; then the change.
        if len(calls) == 5:
            return {"exit": 1, "seconds": 0, "memory": 0, "graphics": 0, "status": "failed"}
        return real(*arguments, **options)

    monkeypatch.setattr(benchmark, "run_index", run_index)
    assert benchmark.run("--sizes", "0.1", "--work", str(tmp_path / "work")) == 2
    report = json.loads((tmp_path / "report.json").read_text())
    assert len(calls) == 5 and len(report["sizes"]) == 2, "the measures are kept"
    assert report["changed"]["read_again"] == report["changed"]["gone"] == 0
    assert report["passed"] is False and len(report["problems"]) == 4
    assert not (tmp_path / "work").exists()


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
        ({"MEASURE_CODE": 2}, 2, "di nuovo acceso"),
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
