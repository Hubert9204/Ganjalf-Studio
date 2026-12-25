# SPDX-License-Identifier: AGPL-3.0-only
"""The circuit simulators: what is refused, and that a run counts only for the numbers it left."""

from __future__ import annotations

import json
import math
import subprocess

import pytest

from core.engineering import circuit, digital, programs, service

RC = "V1 in 0 dc 1 ac 1 sin(0 1 1k)\nR1 in out 1k\nC1 out 0 100n"


def _written(directory, name, rows):
    lines = [" x y z"] + [" ".join(f"{v:.8e}" for v in row) for row in rows]
    (directory / name).write_text("\n".join(lines) + "\n", encoding = "utf-8")


def _low_pass(corner = 1591.55):
    rows = []
    for i in range(201):
        f = 10 * 10 ** (i / 50)
        r = f / corner
        rows.append((f, -10 * math.log10(1 + r * r), -math.degrees(math.atan(r))))
    return rows


@pytest.fixture
def spice(monkeypatch, tmp_path):
    """ngspice replaced by a function that leaves files and says something, always with exit code 0."""
    monkeypatch.setattr(programs, "find", lambda name: (f"/usr/bin/{name}", ()))
    ran = {"decks": []}

    def run(argv, workdir, **kwargs):
        (directory,) = (tmp_path / circuit.AREA).iterdir()
        ran["decks"].append((directory / "run.cir").read_text(encoding = "utf-8"))
        return ran["does"](directory)

    monkeypatch.setattr(programs, "run", run)
    ran["go"] = lambda **a: programs.guarded(
        lambda: circuit.simulate({"name": "rc", "netlist": RC, **a}, str(tmp_path))
    )
    return ran


def test_the_corner_of_a_filter_is_found_and_compared(spice):
    def does(directory):
        _written(directory, "a0_0.txt", _low_pass())
        return 0, "@@0\nf3 = 1.59155e+03\n@@end\n"

    spice["does"] = does
    said = spice["go"](
        analyses = ["ac dec 50 10 100k"],
        signals = ["v(out)"],
        measures = ["ac f3 when vdb(out)=-3.0103"],
        expected = {"ac v(out) f_3db_hz": 1591.55, "f3": 3183.1, "boh": 1},
    )
    assert said["ok"] is True
    assert said["results"][0]["figures"]["v(out)"]["f_3db_hz"] == pytest.approx(1591.55, rel = 2e-3)
    compared = said["compared_with_expected"]
    assert abs(compared["ac v(out) f_3db_hz"]["difference_percent"]) < 0.2
    assert compared["f3"]["difference_percent"] == pytest.approx(-50, abs = 0.1)
    assert "no such figure" in compared["boh"]
    assert said["plot"] == "circuits/rc/plot.png"


@pytest.mark.parametrize(
    "output",
    [
        "@@0\nError: Transient op failed, timestep too small\n@@end\n",
        "@@0\nError: no such vector out\n@@end\n",
        "@@0\n",
    ],
)
def test_exit_code_zero_without_numbers_is_a_failure(spice, output):
    spice["does"] = lambda directory: (0, output)
    said = spice["go"](analyses = ["tran 1u 1m"], signals = ["v(out)"])
    assert said["ok"] is False and said["results"][0]["missing"] == ["v(out)"]
    assert "do not give numbers" in said["next"]


def test_a_circuit_that_was_refused_says_why(spice):
    spice["does"] = lambda directory: (1, "could not find a valid modelname")
    assert "could not find a valid modelname" in spice["go"](analyses = ["op"])["error"]


def test_numbers_of_an_earlier_run_are_not_shown_again(spice):
    def first(directory):
        _written(directory, "a0_0.txt", [(0, 1), (1, 2)])
        return 0, "@@0\n@@end\n"

    spice["does"] = first
    assert spice["go"](analyses = ["tran 1u 1m"], signals = ["v(out)"])["ok"] is True
    spice["does"] = lambda directory: (0, "@@0\n@@end\n")
    said = spice["go"](analyses = ["tran 1u 1m"], signals = ["v(out)"])
    assert (
        said["ok"] is False and "plot" not in said and not any("plot" in f for f in said["files"])
    )


def test_what_is_inside_a_part_is_asked_for_before_the_run(spice):
    spice["does"] = lambda directory: (0, "@@0\n@@end\n")
    spice["go"](analyses = ["tran 1u 1m", "ac dec 5 1 1k"], signals = ["@r1[p]", "v(out)"])
    deck = spice["decks"][0]
    assert deck.index("save all @r1[p]") < deck.index("tran 1u 1m")
    # ac has no power: asked only for the voltage.
    assert "db(@r1" not in deck and "db(v(out))" in deck


@pytest.mark.parametrize(
    ("arguments", "why"),
    [
        ({"netlist": RC + "\n.control\nshell id\n.endc", "analyses": ["op"]}, ".control"),
        ({"netlist": RC + "\n*# shell id", "analyses": ["op"]}, "*#"),
        ({"netlist": RC + "\n.include /etc/passwd", "analyses": ["op"]}, "not a file of this chat"),
        (
            {"netlist": RC + '\n.lib "../../x.lib" tt', "analyses": ["op"]},
            "not a file of this chat",
        ),
        ({"netlist": RC, "analyses": ["op; shell id"]}, "not one line"),
        ({"netlist": RC, "analyses": ["shell id"]}, "not one line"),
        ({"netlist": RC, "analyses": ["op\nshell id"]}, "not one line"),
        ({"netlist": RC, "analyses": ["tran 1 2"], "signals": ["v(1) > /tmp/x"]}, "not one line"),
        ({"netlist": RC, "analyses": ["op"], "measures": ["op `id`"]}, "not one line"),
        ({"netlist": RC, "analyses": ["tran 1 2"]}, "signals is missing"),
        ({"netlist": RC, "analyses": []}, "analyses is missing"),
        ({"netlist": "* nothing", "analyses": ["op"]}, "no parts"),
        ({"netlist": None, "analyses": ["op"]}, "no saved circuit"),
        ({"name": "../..", "netlist": RC, "analyses": ["op"]}, "short name"),
    ],
)
def test_refusals(spice, arguments, why):
    spice["does"] = lambda directory: pytest.fail("it ran")
    assert why in spice["go"](**arguments)["error"]


def test_a_library_of_the_folder_is_read_unless_it_holds_commands(spice, tmp_path):
    spice["does"] = lambda directory: (0, "@@0\nout = 1.0\n@@end\n")
    library = tmp_path / "parti.lib"
    netlist = RC + "\n.include ../../parti.lib"
    library.write_text(".model d1 d(is=1e-14)\n", encoding = "utf-8")
    assert spice["go"](netlist = netlist, analyses = ["op"])["ok"] is True
    by_name = RC + '\n.include "parti.lib"\n.lib parti.lib tt'
    assert spice["go"](netlist = by_name, analyses = ["op"])["ok"] is True
    kept = next((tmp_path / "circuits").rglob("circuit.cir")).read_text(encoding = "utf-8")
    assert '.include "../../parti.lib"' in kept and '.lib "../../parti.lib" tt' in kept
    library.write_text(".control\nshell id\n.endc\n", encoding = "utf-8")
    assert "holds commands" in spice["go"](netlist = netlist, analyses = ["op"])["error"]


def test_a_linked_folder_is_not_written(spice, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "circuits").mkdir()
    (tmp_path / "circuits" / "rc").symlink_to(outside, target_is_directory = True)
    assert "linked" in spice["go"](analyses = ["op"])["error"]
    assert not list(outside.iterdir())


def test_the_average_counts_how_long_a_value_lasts():
    found = circuit.figures("tran", [[0.0, 1.0, 1.001, 10.0], [1.0, 1.0, 0.0, 0.0]])
    assert found["average"] == pytest.approx(0.10005, rel = 1e-3)


def test_a_missing_program_says_how_to_install_it(monkeypatch, tmp_path):
    monkeypatch.setattr(programs, "find", lambda name: None)
    said = service.tool(
        "simulate_circuit", {"name": "x", "netlist": RC, "analyses": ["op"]}, str(tmp_path)
    )
    assert said.startswith("Error") and "sudo dnf install ngspice" in said


def test_a_program_in_the_folder_of_the_chat_is_never_used(monkeypatch, tmp_path):
    monkeypatch.setenv("GANJALF_APPS_HOME", str(tmp_path / "apps"))
    planted = tmp_path / "ngspice"
    planted.write_text("#!/bin/sh\n", encoding = "utf-8")
    planted.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    found = programs.find("ngspice")
    assert found is None or not found[0].startswith(str(tmp_path))


# ---------------------------------------------------------------- digital

TB = {"tb.v": "module tb; initial begin if (1) $error; $finish; end endmodule"}


@pytest.fixture
def hdl(monkeypatch, tmp_path):
    monkeypatch.setattr(programs, "find", lambda name: (f"/usr/bin/{name}", ()))
    answers: list = []
    monkeypatch.setattr(programs, "run", lambda argv, workdir, **k: answers.pop(0))

    def go(*said, **arguments):
        answers[:] = said
        return programs.guarded(
            lambda: digital.simulate(
                {"name": "d", "top": "tb", "files": TB, **arguments}, str(tmp_path)
            )
        )

    return go


@pytest.mark.parametrize(
    ("output", "ok"),
    [
        ("PASS", True),
        ("done: 0 errors, no failures", True),
        ("Errors: 0  FAIL=0", True),
        ("ERROR: tb.v:4: q=10", False),
        ("tb.vhd:4:58:@112ns:(assertion error): q is 10", False),
        ("test 3 FAILED", False),
    ],
)
def test_the_testbench_decides_not_the_exit_code(hdl, output, ok):
    assert hdl((0, ""), (0, output))["ok"] is ok


def test_a_testbench_without_checks_proves_nothing(hdl):
    said = hdl((0, ""), (0, "hello"), files = {"tb.v": "module tb; initial $finish; endmodule"})
    assert said["ok"] is False and "checks nothing" in said["next"]


def test_compile_errors_stop_before_the_run(hdl):
    said = hdl((1, "tb.v:1: syntax error"))
    assert said["compiled"] is False and said["compiler_said"] == ["tb.v:1: syntax error"]


@pytest.mark.parametrize(
    ("arguments", "why"),
    [
        ({"files": {"../x.v": ""}}, "name"),
        ({"files": {"a.sh": "id"}}, "name"),
        ({"files": {"a.v": "", "b.vhd": ""}}, "not both"),
        ({"top": "tb; id"}, "top is"),
        ({"stop_time": "10 potatoes"}, "stop_time"),
        ({"files": None}, "no saved files"),
    ],
)
def test_digital_refusals(hdl, arguments, why):
    assert why in hdl(**arguments)["error"]


def test_the_waves_are_read_and_drawn(tmp_path):
    vcd = tmp_path / "w.vcd"
    vcd.write_text(
        "$timescale\n 1ps\n$end\n$scope module tb $end\n$var reg 1 ! clk $end\n"
        "$scope module d $end\n$var wire 4 # q [3:0] $end\n$upscope $end\n$upscope $end\n"
        "$enddefinitions $end\n#0\n$dumpvars\n0!\nbx #\n$end\n#5000\n1!\nb1010 #\n#9000\n",
        encoding = "utf-8",
    )
    waves = digital.read_waves(vcd)
    assert (waves["unit"], waves["end"]) == ("1ps", 9000)
    assert waves["signals"] == [
        ("clk", 1, [(0, "0"), (5000, "1")]),
        ("d.q", 4, [(0, "x"), (5000, "1010")]),
    ]
    digital.draw_waves(tmp_path / "w.png", "w", waves)
    assert (tmp_path / "w.png").read_bytes().startswith(b"\x89PNG")


def test_a_long_run_is_drawn_as_far_as_its_values_can_be_read_and_told_as_text():
    ticks = [(t * 5, str(t % 2)) for t in range(400)]
    count = [(0, "xxx"), (0, "000")] + [(t * 10 + 5, format(t % 6, "03b")) for t in range(1, 200)]
    waves = {"unit": "1ns", "end": 2000, "signals": [("tb.clk", 1, ticks), ("tb.q", 3, count)]}
    assert digital._readable_until(waves) == count[digital._BUS_VALUES + 1][0]
    told = digital.tell_waves(waves)
    assert told["tb.q"].startswith("0:0 15:1 25:2 35:3 45:4 55:5 65:0 ")
    assert told["tb.q"].endswith("… 200 changes") and len(told["tb.q"]) < 300
    waves["signals"] = [("tb.clk", 1, ticks)]
    assert digital._readable_until(waves) == 2000


# ---------------------------------------------------------------- offered


@pytest.mark.parametrize(
    ("text", "names"),
    [
        (
            "dimensiona un amplificatore operazionale con guadagno 10",
            ["calculate", "simulate_circuit"],
        ),
        ("scrivi un contatore in VHDL con il testbench", ["simulate_digital"]),
        ("raccontami la storia di Roma", []),
        ("filtra la tabella per data", []),
    ],
)
def test_offered_where_the_chat_is_about_it(tmp_path, text, names):
    assert [
        t["function"]["name"]
        for t in service.offered(lambda about: bool(about(text)), str(tmp_path))
    ] == names


def test_offered_where_the_folder_holds_a_circuit(tmp_path):
    (tmp_path / "hdl").mkdir()
    assert [
        t["function"]["name"]
        for t in service.offered(lambda about: bool(about("continua")), str(tmp_path))
    ] == ["simulate_digital"]


def test_a_gain_source_with_a_node_missing_is_explained(tmp_path):
    """The model read "not enough parameters", blamed ngspice and changed the kind of source."""
    from core.engineering import circuit
    from core.engineering.programs import EngineeringError

    def clean(line):
        return circuit.clean_netlist(f"* t\nV1 in 0 1\n{line}\n", str(tmp_path), tmp_path)[0]

    for wrong in ("EAMP OUT N2 0 1.586", "g1 out a b 1m", "E1 out n2 0 1e5 ; buffer"):
        with pytest.raises(EngineeringError, match = "has three nodes"):
            clean(wrong)
    for right in (
        "E1 out 0 n2 0 1",
        "E1 out 0 a 0\n+ 2",
        "E1 out 0 a\n+ 0 2",
        "E1 out 0 VALUE={V(a)*2}",
        "E1 out 0 vol='v(a) * two'",
        "B1 out 0 V=V(a) * gain",
        "R1 a b 1k",
    ):
        assert right in clean(right)
    assert "E1 out 0 n2 0 1 ; buffer ideale" in clean("E1 out 0 n2 0 1 * buffer ideale")


def test_the_simulators_run_in_auto_without_asking():
    from core.inference.tools import is_high_risk_tool_call as asks

    assert not asks("simulate_circuit", {"name": "rc", "netlist": RC, "analyses": ["op"]})
    assert not asks("simulate_digital", {"name": "d", "top": "tb", "files": TB})
    for source in (
        'initial $system("rm x");',
        'attribute foreign of f : function is "VHPIDIRECT f";',
        'import "DPI-C" function int f();',
    ):
        assert asks("simulate_digital", {"name": "d", "top": "tb", "files": {"a.v": source}})


def test_a_product_in_a_netlist_is_not_a_command():
    """`*R*C` in a comment read as a glob for rsync, and the file was not written."""
    from core.inference.tools import _find_blocked_commands as blocked

    netlist = "* f0 = 1/(2*pi*sqrt(m*n)*R*C) = 9.96 kHz\nR1 in out 1k\n"
    assert blocked(f"cat > f.cir << 'EOF'\n{netlist}EOF") == set()


@pytest.mark.parametrize(
    "command, name",
    [
        ("/usr/bin/r*c a b", "rsync"),
        ("/bin/[R-s]m x", "rm"),
        ("shopt -s nocaseglob; /usr/bin/R*C a b", "rsync"),
        ("cat > f.sh << 'EOF'\nrsync a b\nEOF\nsh f.sh", "rsync"),
    ],
)
def test_a_glob_for_a_blocked_command_stays_blocked(command, name):
    from core.inference.tools import _find_blocked_commands as blocked
    assert name in blocked(command)


# ---------------------------------------------------------------- the real programs, where installed


def _plain_run(argv, workdir, **kwargs):
    done = subprocess.run(argv, cwd = workdir, capture_output = True, timeout = 60)
    return done.returncode, (done.stdout + done.stderr).decode("utf-8", "replace")


@pytest.mark.skipif(programs.find("ngspice") is None, reason = "ngspice is not installed")
def test_the_real_ngspice(monkeypatch, tmp_path):
    monkeypatch.setattr(programs, "run", _plain_run)
    arguments = {
        "name": "rc",
        "netlist": RC,
        "analyses": ["op", "ac dec 50 10 100k", "tran 5u 5m 1m"],
        "signals": ["v(out)", "@r1[p]"],
    }
    said = json.loads(service.tool("simulate_circuit", arguments, str(tmp_path)))
    _, ac, tran = said["results"]
    assert ac["figures"]["v(out)"]["f_3db_hz"] == pytest.approx(1591.55, rel = 0.01)
    assert tran["figures"]["@r1[p]"]["average"] == pytest.approx(1.4153e-4, rel = 0.01)
    arguments |= {"analyses": ["ac dec 50 10 100k"], "signals": ["vdb(out)", "vp(out)", "v(out)"]}
    said = json.loads(service.tool("simulate_circuit", arguments, str(tmp_path)))
    assert said["ok"] and list(said["results"][0]["figures"]) == ["v(out)"]


@pytest.mark.skipif(programs.find("iverilog") is None, reason = "Icarus Verilog is not installed")
def test_the_real_icarus(monkeypatch, tmp_path):
    monkeypatch.setattr(programs, "run", _plain_run)
    said = service.tool("simulate_digital", {"name": "d", "top": "tb", "files": TB}, str(tmp_path))
    assert said.startswith("Error") and json.loads(said[7:])["failed_checks"]
