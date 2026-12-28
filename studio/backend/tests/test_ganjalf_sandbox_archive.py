# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a whole project downloaded as one ZIP and opened again."""

from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
import sys
import zipfile

import pytest

from core import sandbox_archive


def _open(root, *skip):
    made = b"".join(sandbox_archive.stream(str(root), frozenset(skip)))
    archive = zipfile.ZipFile(io.BytesIO(made))
    assert archive.testzip() is None
    return archive


def _write(path, data):
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(data)


def test_every_file_comes_back_as_it_was(tmp_path):
    big = os.urandom(700_000) + b"x" * 700_000
    files = {
        "relazione.docx": b"PK\x03\x04 a document",
        "circuits/ampli/circuit.cir": "R1 in out 1k ; caffè\n".encode(),
        "Dati è prova/misure.csv": big,
        ".env.example": b"A=1\n",
        "vuoto.txt": b"",
    }
    for name, data in files.items():
        _write(tmp_path / name, data)
    archive = _open(tmp_path)
    assert {i.filename: archive.read(i) for i in archive.infolist()} == files
    # And with another program, from the disk.
    out = tmp_path / "again"
    archive.extractall(out)
    assert (out / "Dati è prova" / "misure.csv").read_bytes() == big


def test_what_is_not_the_users_work_is_left_out_and_said(tmp_path):
    _write(tmp_path / "main.py", b"print(1)\n")
    _write(tmp_path / ".git" / "config", b"x")
    _write(tmp_path / ".marker", b"x")
    _write(tmp_path / "web" / "node_modules" / "a.js", b"x")
    _write(tmp_path / "env" / "pyvenv.cfg", b"x")
    archive = _open(tmp_path, ".marker")
    assert sorted(archive.namelist()) == ["LEFT-OUT.txt", "main.py"]
    said = archive.read("LEFT-OUT.txt").decode()
    assert "web/node_modules/" in said and "env/" in said and ".git" not in said


@pytest.mark.skipif(sys.platform == "win32", reason = "links need a privilege on Windows")
def test_a_link_never_carries_a_file_of_the_computer_out(tmp_path):
    secret = tmp_path / "home"
    _write(secret / "secret.txt", b"private")
    project = tmp_path / "project"
    _write(project / "a.txt", b"a")
    (project / "file-link.txt").symlink_to(secret / "secret.txt")
    (project / "folder-link").symlink_to(secret)
    os.mkfifo(project / "pipe")
    archive = _open(project)
    assert sorted(archive.namelist()) == ["LEFT-OUT.txt", "a.txt"]
    assert b"private" not in b"".join(archive.read(n) for n in archive.namelist())
    assert archive.read("LEFT-OUT.txt").decode().count("a link") == 3


@pytest.mark.skipif(sys.platform == "win32", reason = "links need a privilege on Windows")
def test_a_folder_swapped_for_a_link_while_it_is_sent(tmp_path):
    secret = tmp_path / "home"
    _write(secret / "b.txt", b"private")
    project = tmp_path / "project"
    _write(project / "a.txt", os.urandom(600_000))
    _write(project / "z" / "b.txt", b"mine")
    made = sandbox_archive.stream(str(project))
    got = [next(made)]  # a.txt has begun to leave
    os.rename(project / "z", project / "y")
    (project / "z").symlink_to(secret)
    got += list(made)
    archive = zipfile.ZipFile(io.BytesIO(b"".join(got)))
    assert b"private" not in b"".join(archive.read(n) for n in archive.namelist())


def test_the_first_bytes_leave_before_the_last_file_is_read(tmp_path):
    for name in ("a.bin", "b.bin"):
        _write(tmp_path / name, os.urandom(900_000))
    made = sandbox_archive.stream(str(tmp_path))
    first = next(made)
    (tmp_path / "b.bin").unlink()
    archive = zipfile.ZipFile(io.BytesIO(first + b"".join(made)))
    assert (
        "a.bin" in archive.namelist()
        and "b.bin: a link, or not readable" in archive.read("LEFT-OUT.txt").decode()
    )


def test_the_route_sends_the_folder_of_the_asked_project(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from fastapi import HTTPException

    from routes import inference

    async def signed_in(*_):
        return "me"

    monkeypatch.setattr(inference, "_authenticate_header_or_query", signed_in)
    folder = tmp_path / "project-1"
    _write(folder / "a.txt", b"a")
    monkeypatch.setattr(
        inference, "_sandbox_dir_for", lambda session, create = True: str(tmp_path / session)
    )

    async def ask(
        method,
        session,
        name = "",
    ):
        request = SimpleNamespace(method = method)
        answer = await inference.download_sandbox_archive("_", request, session = session, name = name)
        body = b""
        if method == "GET":
            body = b"".join([part async for part in answer.body_iterator])
        return answer, body

    answer, body = asyncio.run(ask("GET", "project-1", 'Ampli/"è\n'))
    assert zipfile.ZipFile(io.BytesIO(body)).namelist() == ["a.txt"]
    assert answer.headers["content-disposition"].endswith("''Ampli-%C3%A8.zip")
    assert asyncio.run(ask("HEAD", "project-1"))[0].status_code == 200
    with pytest.raises(HTTPException) as refused:
        asyncio.run(ask("GET", "project-2"))
    assert refused.value.status_code == 404

    async def refuse(*_):
        raise HTTPException(status_code = 401)

    monkeypatch.setattr(inference, "_authenticate_header_or_query", refuse)
    with pytest.raises(HTTPException) as refused:
        asyncio.run(ask("GET", "project-1"))
    assert refused.value.status_code == 401


@pytest.mark.skipif(shutil.which("ngspice") is None, reason = "ngspice is not installed")
def test_a_project_opened_elsewhere_gives_the_same_numbers(tmp_path):
    """The circuit of a report, run again from the archive: by Ganjalf, and by hand without it."""
    from core.engineering import circuit

    here = tmp_path / "here"
    _write(here / "diodo.lib", b".model D1N D(Is=2.52n N=1.752 Rs=0.568)\n")
    asked = {
        "name": "raddrizzatore",
        "analyses": ["tran 10u 20m", "op"],
        "signals": ["v(out)"],
        "measures": ["tran top max v(out)"],
    }
    netlist = ".include diodo.lib\nV1 in 0 sin(0 5 50)\nD1 in out D1N\nR1 out 0 1k\nC1 out 0 10u"
    first = circuit.simulate({**asked, "netlist": netlist}, str(here))
    assert first["ok"], first

    there = tmp_path / "another computer" / "project"
    _open(here).extractall(there)
    again = circuit.simulate(asked, str(there))
    assert again["results"] == first["results"]

    folder = there / "circuits" / "raddrizzatore"
    subprocess.run(["ngspice", "-b", "run.cir"], cwd = folder, capture_output = True, timeout = 60)
    by_hand = [line.split() for line in (folder / "a0_0.txt").read_text().splitlines()[1:]]
    saved = list(csv.DictReader((here / "circuits" / "raddrizzatore" / "data.csv").open()))
    saved = [row for row in saved if row["analysis"].startswith("tran")]
    assert len(saved) > 100
    # The report keeps every point or an even part of them: each one it keeps is there.
    points = {f"{float(x):.6e}": float(y) for x, y in by_hand}
    for row in saved:
        assert points[f"{float(row['x']):.6e}"] == pytest.approx(float(row["value"]), rel = 1e-6)
