# SPDX-License-Identifier: AGPL-3.0-only
"""scripts/ganjalf-archive-benchmark.py, whole, on an archive of a few megabytes and with made-up vectors."""

import importlib.util
import json
from pathlib import Path
import sys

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
