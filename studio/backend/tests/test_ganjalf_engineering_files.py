# SPDX-License-Identifier: AGPL-3.0-only
"""The server writes the files of a simulation in a folder the chat's own programs can change meanwhile.

A guest's program is confined, the server is not: a link made after the folder was checked must not take
the server's writes, or its deletions, to a place the program itself cannot reach. The files outside are
sentinels in the test's own temporary folder."""

import os
import threading

import pytest

from core.engineering import circuit, digital, programs, service

pytestmark = pytest.mark.skipif(os.name == "nt", reason = "the simulators do not run on Windows")

RC = "* rc\nV1 in 0 AC 1\nR1 in out 1k\nC1 out 0 100n"
CIRCUIT = {"name": "rc", "netlist": RC, "analyses": ["ac dec 10 10 10k"], "signals": ["v(out)"]}
COUNTER = {"name": "top", "top": "tb", "files": {"tb.v": "module tb; endmodule\n"}}
KEPT = "the owner's"


@pytest.fixture
def place(tmp_path, monkeypatch):
    monkeypatch.setattr(programs, "need", lambda name, label: ("/bin/true", ()))
    monkeypatch.setattr(programs, "run", lambda argv, workdir, **kwargs: (0, "said\n"))
    work, outside = tmp_path / "work", tmp_path / "outside"
    work.mkdir()
    outside.mkdir()
    return work, outside


def _sentinels(outside, names):
    for name in names:
        (outside / name).parent.mkdir(parents = True, exist_ok = True)
        (outside / name).write_text(KEPT, encoding = "utf-8")
    return lambda: {
        str(p.relative_to(outside)): p.read_text(encoding = "utf-8")
        for p in outside.rglob("*")
        if p.is_file()
    }


CIRCUIT_FILES = ("circuit.cir", "run.cir", "ngspice.log", "plot.png", "data.csv", "a1_0.txt")
DESIGN_FILES = ("tb.v", "order.txt", "waves.png", "waves.vcd", "build/ganjalf_waves.v")


def _simulate(which, work):
    tool, arguments = {
        "circuit": ("simulate_circuit", CIRCUIT),
        "design": ("simulate_digital", COUNTER),
    }[which]
    return service.tool(tool, arguments, str(work))


@pytest.mark.parametrize(
    "which, area, names",
    [("circuit", "circuits/rc", CIRCUIT_FILES), ("design", "hdl/top", DESIGN_FILES)],
)
def test_a_hard_link_is_replaced_not_written_through(place, which, area, names):
    work, outside = place
    now = _sentinels(outside, names)
    before = now()
    for name in names:
        (work / area / name).parent.mkdir(parents = True, exist_ok = True)
        os.link(outside / name, work / area / name)
    _simulate(which, work)
    assert now() == before


@pytest.mark.parametrize("depth", [0, 1])
@pytest.mark.parametrize(
    "which, area, names",
    [("circuit", "circuits/rc", CIRCUIT_FILES), ("design", "hdl/top", DESIGN_FILES)],
)
def test_a_folder_swapped_after_the_check_leads_nowhere(
    place, monkeypatch, which, area, names, depth
):
    """Between folder() and the first write, as a program left running could time it."""
    work, outside = place
    swapped = (work / area).parents[depth - 1] if depth else work / area
    target = outside if not depth else outside / "above"
    inner = target if not depth else target / area.split("/")[1]
    now = _sentinels(outside, [str((inner / n).relative_to(outside)) for n in names])
    before = now()
    check = programs.folder

    def folder(*args):
        made = check(*args)
        swapped.rename(work / "aside")
        swapped.symlink_to(target, target_is_directory = True)
        return made

    monkeypatch.setattr(programs, "folder", folder)
    said = _simulate(which, work)
    assert now() == before
    assert "Error" in said or '"ok": false' in said


@pytest.mark.parametrize("which, area, names", [("circuit", "circuits/rc", CIRCUIT_FILES)])
def test_a_folder_swapped_while_the_program_runs_leads_nowhere(
    place, monkeypatch, which, area, names
):
    work, outside = place
    now = _sentinels(outside, names)
    before = now()

    def run(argv, workdir, **kwargs):
        (work / area).rename(work / "aside")
        (work / area).symlink_to(outside, target_is_directory = True)
        return 0, "said\n"

    monkeypatch.setattr(programs, "run", run)
    _simulate(which, work)
    assert now() == before


def test_the_outside_stays_as_it_was_while_a_program_keeps_swapping(place):
    work, outside = place
    now = _sentinels(outside, CIRCUIT_FILES)
    before = now()
    folder, aside = work / "circuits" / "rc", work / "aside"
    folder.mkdir(parents = True)
    stop = threading.Event()

    def swap():
        while not stop.is_set():
            try:
                folder.rename(aside)
                folder.symlink_to(outside, target_is_directory = True)
                folder.unlink()
                aside.rename(folder)
            except OSError:
                pass

    program = threading.Thread(target = swap, daemon = True)
    program.start()
    try:
        for _ in range(150):
            _simulate("circuit", work)
    finally:
        stop.set()
        program.join(10)
    assert now() == before


def test_a_file_is_the_old_one_or_the_new_one_never_half(tmp_path):
    path = tmp_path / "run.cir"
    programs.write(path, "old")
    with pytest.raises(RuntimeError), programs.create(path) as handle:
        handle.write("half of the n")
        handle.flush()
        assert path.read_text(encoding = "utf-8") == "old"
        raise RuntimeError("interrupted")
    assert path.read_text(encoding = "utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["run.cir"]
    programs.write(path, "new")
    assert path.read_text(encoding = "utf-8") == "new"


def test_the_end_of_a_long_library_is_checked_too(place):
    work, _ = place
    long = "* part\n" * 1_500_000 + ".control\nshell id\n.endc\n"
    assert 5_000_000 < len(long) < circuit._MOST_LIBRARY < programs._MOST_TEXT
    (work / "parts.lib").write_text(long, encoding = "utf-8")
    arguments = {**CIRCUIT, "netlist": RC + "\n.include parts.lib"}
    assert "holds commands" in service.tool("simulate_circuit", arguments, str(work))


def test_a_linked_source_is_not_read(place):
    work, outside = place
    (outside / "tb.v").write_text(KEPT, encoding = "utf-8")
    _simulate("design", work)
    (work / "hdl" / "top" / "tb.v").unlink()
    (work / "hdl" / "top" / "tb.v").symlink_to(outside / "tb.v")
    assert programs.read_text(work / "hdl" / "top" / "tb.v") is None
    said = service.tool("simulate_digital", {"name": "top", "top": "tb"}, str(work))
    assert "no saved files" in said and KEPT not in said
