# SPDX-License-Identifier: AGPL-3.0-only
"""The circuit simulators: what is refused, and that a run counts only for the numbers it left."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess

import pytest

from core.engineering import calculate, circuit, digital, programs, service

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

    go.workdir = str(tmp_path)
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


def test_a_run_that_never_ends_keeps_what_it_said(hdl, monkeypatch):
    """It answered "stopped after 90 seconds" and nothing else: the messages and the waves up to there were lost."""

    def late(argv, workdir, **options):
        if argv[5].endswith("iverilog"):
            return 0, ""
        raise programs.OutOfTime(90, "first: right")

    hdl((0, ""), (0, ""))
    monkeypatch.setattr(programs, "run", late)
    said = digital.simulate({"name": "d", "top": "tb", "files": TB}, hdl.workdir)
    assert said["ok"] is False and said["output"] == ["first: right"]
    assert "90 seconds" in said["never_ended"] and said["next"].startswith("It never ended")


@pytest.mark.skipif(os.name == "nt", reason = "no simulators on Windows yet")
def test_a_program_out_of_time_is_ended_and_its_words_are_kept(monkeypatch, tmp_path):
    class Launched:
        def __init__(self, argv):
            pipe = subprocess.PIPE
            self.proc = subprocess.Popen(argv, stdin = pipe, stdout = pipe, stderr = pipe)

        def close(self):
            self.proc.kill()
            self.proc.wait()

    seen = []

    def start(argv, *_, **__):
        seen.append(Launched(argv))
        return seen[-1]

    monkeypatch.setattr(programs.launch, "start", start)
    with pytest.raises(programs.OutOfTime) as late:
        programs.run(
            ["/bin/sh", "-c", "echo here; exec sleep 30"], str(tmp_path), app = "x", seconds = 1
        )
    assert late.value.said == "here\n" and "1 seconds" in str(late.value)
    assert seen[0].proc.poll() is not None


@pytest.mark.parametrize("euro", ["\u20ac", "EUR", "euro"])
def test_money_is_a_quantity_too(euro):
    """Three calls lost for "\u20ac/kWh": a bill is what people ask to have worked out."""
    said = calculate.simulate(
        {
            "steps": [
                "E = 150 W * 8 h * 365 in kWh",
                f"price = 0.28 {euro}/kWh",
                f"bill = E * price in {euro}",
                f"saved = 620 {euro} / 365 day",
                "back = bill / saved in day",
                "plant = 4500 EUR",
            ]
        }
    )["results"]
    assert said["price"] == "0.28 EUR/kWh" and said["bill"] == f"122.64 {euro}"
    assert said["saved"] == "1.69863 EUR/day" and said["back"] == "72.1994 day"
    assert said["plant"] == "4500 EUR"
    with pytest.raises(programs.EngineeringError, match = "cannot add EUR and W"):
        calculate.simulate({"steps": ["x = 12 EUR + 3 W"]})


def test_compile_errors_stop_before_the_run(hdl):
    said = hdl((1, "tb.v:1: syntax error"))
    assert said["compiled"] is False and said["compiler_said"] == ["tb.v:1: syntax error"]


MULT = """library ieee; use ieee.std_logic_1164.all; use ieee.numeric_std.all;
entity mult is port (clk, rst, start : in std_logic; a, b : in signed(7 downto 0);
  done : out std_logic; r : out signed(15 downto 0)); end;
architecture rtl of mult is signal left : integer range 0 to 3 := 0; begin
  process (clk) begin if rising_edge(clk) then
    done <= '0';
    if rst = '1' then left <= 0;
    elsif start = '1' and left = 0 then left <= 3; r <= PRODUCT;
    elsif left > 0 then left <= left - 1; if left = 1 then done <= '1'; end if; end if;
  end if; end process;
end;"""


def test_vhdl_that_does_not_compile_is_given_a_testbench_that_does(hdl):
    """Seen live: forty minutes of "out" parameters and edges, on a design that was right at the third run."""
    said = hdl((1, "tb.vhd:9: no declaration"), files = {"tb.vhd": "entity tb is end;"})
    assert digital.VHDL_SKELETON in said["next"]
    assert "library ieee" not in hdl((1, "tb.v:1: syntax error"), name = "v")["next"]


@pytest.mark.skipif(shutil.which("ghdl") is None, reason = "GHDL is not installed")
def test_a_width_that_does_not_fit_is_shown_and_explained(tmp_path):
    """GHDL gives only the line, and the model did not know that `a * 2` is twice as wide as `a`."""
    text = """library ieee; use ieee.std_logic_1164.all; use ieee.numeric_std.all;
entity tb is end;
architecture sim of tb is
  signal a : unsigned(7 downto 0) := (others => '1'); signal b : unsigned(17 downto 0) := (others => '0');
begin
  b <= WIDE;
  process begin wait for 10 ns; assert b = 511 report "wrong" severity error; wait; end process;
end;"""

    def run(wide):
        files = {"tb.vhd": text.replace("WIDE", wide)}
        return digital.simulate(
            {"files": files, "top": "tb", "name": "w", "replace": True}, str(tmp_path)
        )

    broken = run("resize(a, 18) * 2 + 1")
    assert not broken["ok"] and broken["stopped_at"] == "tb.vhd:6: b <= resize(a, 18) * 2 + 1;"
    assert "shift_left(a, 1)" in broken["next"]
    assert run("shift_left(resize(a, 18), 1) + 1")["ok"]


@pytest.mark.skipif(shutil.which("ghdl") is None, reason = "GHDL is not installed")
@pytest.mark.parametrize(("product", "ok"), [("a * b", True), ("a * b + 1", False)])
def test_that_testbench_runs_starts_twice_and_sees_a_wrong_design(tmp_path, product, ok):
    (tmp_path / "d.vhd").write_text(MULT.replace("PRODUCT", product))
    (tmp_path / "tb.vhd").write_text(digital.VHDL_SKELETON)
    for step in (["-a", "--std=08", "d.vhd", "tb.vhd"], ["-e", "--std=08", "tb"]):
        done = subprocess.run(["ghdl", *step], cwd = tmp_path, capture_output = True, text = True)
        assert done.returncode == 0, done.stdout + done.stderr
    ran = subprocess.run(
        ["ghdl", "-r", "--std=08", "tb", "--stop-time=5us"],
        cwd = tmp_path,
        capture_output = True,
        text = True,
    )
    said = ran.stdout + ran.stderr
    assert said.count("assertion error") == (0 if ok else 2), said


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


def test_a_design_already_in_the_folder_is_not_typed_again(hdl, tmp_path):
    rtl = tmp_path / "progetto" / "rtl"
    rtl.mkdir(parents = True)
    (rtl / "types_pkg.sv").write_text("package types_pkg; endpackage")
    (rtl / "d.sv").write_text("module d; endmodule")
    paths = ["progetto/rtl/types_pkg.sv", "progetto/rtl/d.sv"]
    said = hdl((0, ""), (0, "PASS"), copy_from = paths)
    assert said["ok"] is True
    assert said["files"][:3] == ["hdl/d/types_pkg.sv", "hdl/d/d.sv", "hdl/d/tb.v"]
    # The correction to try is a file of its own: the original is only read.
    hdl((0, ""), (0, "PASS"), copy_from = paths, files = {**TB, "d.sv": "module d; wire a; endmodule"})
    assert "wire a" in (tmp_path / "hdl/d/d.sv").read_text()
    assert (rtl / "d.sv").read_text() == "module d; endmodule"


def test_only_the_sources_of_the_folder_are_copied(hdl, tmp_path):
    outside = tmp_path.parent / "secret.v"
    outside.write_text("module secret; endmodule")
    (tmp_path / "link.v").symlink_to(outside)
    (tmp_path / "linked").symlink_to(tmp_path.parent)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "d.v").write_text("")
    (tmp_path / "d.v").write_text("")
    (tmp_path / "notes.txt").write_text("")
    for paths, why in (
        (["../secret.v"], "not in the chat's folder"),
        ([str(outside)], "not in the chat's folder"),
        (["link.v"], "there is no file"),
        (["linked/secret.v"], "there is no file"),
        (["notes.txt"], "is not a .v"),
        (["d.v", "a/d.v"], "two files are called d.v"),
        ("d.v", "is a list of paths"),
    ):
        assert why in hdl(copy_from = paths)["error"], paths


def test_a_file_written_again_with_another_ending_takes_the_place_of_the_first(hdl, tmp_path):
    """Seen live: tb.v became tb.sv, and the compiler found the module twice."""
    hdl((0, ""), (0, "PASS"), files = {"d.v": "module d; endmodule", "defs.vh": "", **TB})
    said = hdl((0, ""), (0, "PASS"), files = {"tb.sv": TB["tb.v"]})
    assert said["files"][:3] == ["hdl/d/d.v", "hdl/d/defs.vh", "hdl/d/tb.sv"]
    said = hdl((0, ""), (0, "PASS"), files = None)
    assert "hdl/d/tb.v" not in said["files"]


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
        ("che resistenza metto per un led?", ["simulate_circuit"]),
        ("due resistenze in serie e un resistore bruciato", ["simulate_circuit"]),
        ("modulo di resistenza elastico della trave", ["calculate"]),
        ("la resistenza a trazione del PLA", []),
        ("un tavolo resistente", []),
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


def _names(text, folder):
    return [
        t["function"]["name"] for t in service.offered(lambda about: bool(about(text)), str(folder))
    ]


@pytest.mark.parametrize(
    "text",
    [
        "mi serve un acceleratore hardware per sommare due immagini",
        "design a hardware accelerator for a FIR filter on a RISC-V SoC",
        "il clock gating del mio blocco non funziona",
        "mi serve un addizionatore a 8 bit descritto in HDL",
        "sintesi logica di un moltiplicatore per ASIC",
        "un circuito digitale che conta gli impulsi",
        "un registro a scorrimento con reset asincrono",
    ],
)
def test_a_request_about_digital_hardware_gets_the_simulator(tmp_path, text):
    """None of these was a word for it: a module was written, and never run."""
    assert "simulate_digital" in _names(text, tmp_path)


@pytest.mark.parametrize(
    "text",
    [
        "attiva l'accelerazione hardware del browser",
        "che scheda hardware mi consigli per giocare?",
        "un registro delle presenze",
        "il mio orologio digitale va avanti",
    ],
)
def test_other_hardware_does_not(tmp_path, text):
    assert "simulate_digital" not in _names(text, tmp_path)


@pytest.mark.parametrize(
    "text",
    [
        "vorrei fargli un aggeggio che apra da solo la finestrella quando fa troppo caldo",
        "mi aiuti a costruire qualcosa che dia da mangiare ai pesci da solo mentre sono via?",
        "ho già i pezzi, mi serve il programma da metterci dentro",
        "I want to build a small box that waters my plants automatically",
        "give me the code to load on it",
    ],
)
def test_a_thing_that_works_by_itself_gets_the_compiler_and_the_circuit(tmp_path, text):
    """Seen live: a greenhouse window that opens by itself. No word for a board, so the program was never
    compiled, and the wiring given for the motor could not make it move."""
    assert {"simulate_circuit", "build_firmware"} <= set(_names(text, tmp_path))


@pytest.mark.parametrize(
    "text",
    [
        "il telefono è un dispositivo che si spegne da solo, perché?",
        "che programma devo mettere sul computer per le foto?",
        "fammi qualcosa di buono per cena",
        "a device that my phone finds automatically",
        "il gadget che regalano con la rivista",
    ],
)
def test_other_things_do_not(tmp_path, text):
    assert _names(text, tmp_path) == []


def test_the_sources_of_a_project_are_found_under_its_folders_and_in_its_zip(tmp_path):
    """A project in a zip, and a request that does not say what it is: nothing said it was digital."""
    import zipfile

    saved = tmp_path / ".unsloth_attachments" / "0123456789ab"
    saved.mkdir(parents = True)
    assert _names("che cosa ne pensi del mio progetto?", tmp_path) == []
    with zipfile.ZipFile(saved / "progetto.zip", "w") as z:
        z.writestr("progetto/hw/rtl/blocco.sv", "module blocco; endmodule")
    assert _names("che cosa ne pensi del mio progetto?", tmp_path) == ["simulate_digital"]
    (saved / "progetto.zip").write_bytes(b"PK not a zip")
    assert _names("che cosa ne pensi del mio progetto?", tmp_path) == []
    deep = tmp_path / "blocco" / "rtl"
    deep.mkdir(parents = True)
    (deep / "blocco.vhd").write_text("")
    assert _names("che cosa ne pensi del mio progetto?", tmp_path) == ["simulate_digital"]


def test_a_folder_with_very_many_files_is_not_read_to_its_end(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "_MOST_NAMES", 50)
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "a.v").write_text("")
    for n in range(80):
        (tmp_path / f"d{n}").mkdir()
    assert len(service._names_under(str(tmp_path))) <= 50
    assert not any(n.endswith("a.v") for n in service._names_under(str(tmp_path)))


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


@pytest.mark.parametrize(
    "written, run",
    [
        ("tran 5m", "tran 0.005m 5m"),
        ("tran 0 5m", "tran 0.005m 5m"),
        ("TRAN 0 2 1 1m", "tran 0.002 2 1 1m"),
        ("tran 10u 5m", "tran 10u 5m"),
        ("tran 0.5u 5m", "tran 0.5u 5m"),
        ("tran 0 0", "tran 0 0"),
        ("ac dec 50 10 1meg", "ac dec 50 10 1meg"),
    ],
)
def test_a_transient_without_a_step_is_given_one(written, run):
    assert circuit._with_a_step(written) == run


@pytest.mark.skipif(programs.find("ngspice") is None, reason = "ngspice is not installed")
def test_what_an_amplifier_was_refused_for(monkeypatch, tmp_path):
    """Seen live: 'TSTEP is invalid', and a measure of vdb(v(out))."""
    said = circuit.simulate(
        {
            "name": "amp",
            "netlist": "V1 in 0 dc 0 ac 1 sin(0 0.1 1k)\nE1 out 0 in fb 1e5\nR2 out fb 42.3k\nR1 fb 0 4.7k",
            "analyses": ["ac dec 10 10 10k", "tran 0 5m"],
            "signals": ["v(out)"],
            "measures": ["ac gain max vdb(v(out))", "tran top max v(out)"],
        },
        str(tmp_path),
    )
    assert said["ok"], said
    text = json.dumps(said)
    assert "TSTEP" not in text and "measures_without_a_result" not in said
    assert '"gain": 19.999' in text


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


SALLEN_KEY = """* 10 kHz Butterworth
V1 in 0 dc 0 ac 1
R1 in a 18k
R2 a p 30k
C1 a out 1n
C2 p 0 470p
E1 out 0 p 0 1
"""


def _sallen_key(
    r1 = 18e3,
    r2 = 30e3,
    c1 = 1e-9,
    c2 = 470e-12,
):
    """The -3 dB frequency from the transfer function."""
    f0 = 1 / (2 * math.pi * math.sqrt(r1 * r2 * c1 * c2))
    q = math.sqrt(r1 * r2 * c1 * c2) / (c2 * (r1 + r2))
    b = 1 / q**2 - 2
    return f0 * math.sqrt((-b + math.sqrt(b * b + 4)) / 2)


@pytest.mark.skipif(programs.find("ngspice") is None, reason = "ngspice is not installed")
def test_tolerances_against_the_transfer_function(monkeypatch, tmp_path):
    """Asked for 1000 circuits, the model had no way to run them: ngspice does not start in its terminal."""
    import csv
    import itertools

    monkeypatch.setattr(programs, "run", _plain_run)
    arguments = {
        "name": "sk",
        "netlist": SALLEN_KEY,
        "analyses": ["ac dec 50 10 10meg"],
        "signals": ["v(out)"],
        "at": [100000],
        "tolerances": {"R1": 1, "R2": 1, "C1": 5, "C2": 5},
        "limits": {"ac v(out) f_3db_hz": [9500, 10500], "ac v(out) db_at_100000_hz": [None, -38]},
    }
    said = json.loads(service.tool("simulate_circuit", arguments, str(tmp_path)))
    assert said["ok"], said
    found, key = said["tolerances"], "ac v(out) f_3db_hz"
    assert found["figures"][key]["nominal"] == pytest.approx(_sallen_key(), rel = 1e-3)
    assert said["results"][0]["figures"]["v(out)"]["db_at_100000_hz"] == pytest.approx(-40, abs = 0.1)

    with open(tmp_path / "circuits/sk/montecarlo.csv", encoding = "utf-8") as handle:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
    assert len(rows) == found["runs"] == 1000
    for row in rows:
        assert abs(row["R1"] / 18e3 - 1) <= 0.01 and abs(row["C2"] / 470e-12 - 1) <= 0.05
        assert row[key] == pytest.approx(
            _sallen_key(row["R1"], row["R2"], row["C1"], row["C2"]), rel = 1e-3
        )
    inside = sum(9500 <= row[key] <= 10500 for row in rows) / 10
    assert found["percent_inside_limits"][key] == pytest.approx(inside) and 0 < inside < 100

    corners = [
        _sallen_key(
            18e3 * (1 + a / 100), 30e3 * (1 + b / 100), 1e-9 * (1 + c / 20), 470e-12 * (1 + d / 20)
        )
        for a, b, c, d in itertools.product((-1, 1), repeat = 4)
    ]
    assert found["worst_case"][key]["min"]["value"] == pytest.approx(min(corners), rel = 1e-3)
    assert found["worst_case"][key]["max"]["value"] == pytest.approx(max(corners), rel = 1e-3)
    moved = 100 * (_sallen_key(c2 = 470e-12 * 1.01) / _sallen_key() - 1)
    assert found["sensitivity_to_1_percent_more"][key]["C2"] == pytest.approx(moved, abs = 0.05)
    assert (tmp_path / "circuits/sk/montecarlo.png").stat().st_size > 5000
    assert not (tmp_path / "circuits/sk/spread.txt").exists()

    # The same seed gives the same circuits; a refusal leaves the nominal result standing.
    again = json.loads(service.tool("simulate_circuit", arguments, str(tmp_path)))
    assert again["tolerances"] == found
    for wrong, why in (
        ({"tolerances": {"R9": 1}}, "not an R, C or L"),
        ({"limits": {"ac v(out) gain": [0, 1]}}, "no figure"),
        ({"analyses": ["ac dec 5000 10 10meg"]}, "too many"),
    ):
        said = service.tool("simulate_circuit", arguments | wrong, str(tmp_path))
        assert said.startswith("Error") and why in said and '"f_3db_hz"' in said
    step = SALLEN_KEY.replace("dc 0 ac 1", "pulse(0 1 0 10n 10n 1 2)")
    transient = {
        "analyses": ["tran 1u 300u"],
        "netlist": step,
        "at": [],
        "limits": None,
        "runs": 50,
    }
    said = json.loads(service.tool("simulate_circuit", arguments | transient, str(tmp_path)))
    assert 1.03 < said["tolerances"]["figures"]["tran v(out) max"]["nominal"] < 1.06


def test_the_3_db_are_counted_from_the_passband():
    """A resonance above the passband moved the corner frequency."""
    x = [10 ** (1 + i / 100) for i in range(601)]
    second = lambda f, q: -10 * math.log10((1 - (f / 1e4) ** 2) ** 2 + (f / 1e4 / q) ** 2)  # noqa: E731
    low = [second(f, 2) for f in x]
    high = [second(1e8 / f, 2) for f in x]
    b = 1 / 4 - 2
    corner = math.sqrt((-b + math.sqrt(b * b + 4)) / 2)
    found = circuit.figures("ac", [x, low, x])
    assert found["f_3db_hz"] == pytest.approx(1e4 * corner, rel = 1e-3) and found["peak_db"] > 6
    assert circuit.figures("ac", [x, high, x])["f_3db_low_hz"] == pytest.approx(
        1e4 / corner, rel = 1e-3
    )
    band = [-20 * abs(math.log10(f / 1e4)) for f in x]
    assert circuit.figures("ac", [x, band, x])["f_3db_hz"] == pytest.approx(
        1e4 * 10**0.150515, rel = 1e-3
    )


@pytest.mark.skipif(programs.find("ngspice") is None, reason = "ngspice is not installed")
def test_a_link_in_the_folder_is_never_followed(monkeypatch, tmp_path):
    """The server may write where the program of a guest may not."""
    work, outside = tmp_path / "work", tmp_path / "outside"
    folder = work / "circuits" / "sk"
    folder.mkdir(parents = True)
    outside.write_text("the owner's", encoding = "utf-8")
    names = ("data.csv", "plot.png", "montecarlo.csv", "montecarlo.png", "spread.txt")

    def run(argv, workdir, **kwargs):
        done = _plain_run(argv, workdir, **kwargs)
        for name in names[:4]:
            (folder / name).unlink(missing_ok = True)
            (folder / name).symlink_to(outside)
        return done

    monkeypatch.setattr(programs, "run", run)
    (folder / "spread.txt").symlink_to(outside)
    arguments = {
        "name": "sk",
        "netlist": SALLEN_KEY,
        "analyses": ["ac dec 20 10 1meg"],
        "signals": ["v(out)"],
        "tolerances": {"R1": 1},
        "runs": 20,
    }
    said = service.tool("simulate_circuit", arguments, str(work))
    assert not said.startswith("Error"), said
    assert outside.read_text(encoding = "utf-8") == "the owner's"
    assert all(not (folder / name).is_symlink() for name in names[2:])
    (folder / "link.vcd").symlink_to(outside)
    assert digital.read_waves(folder / "link.vcd") is None
    with pytest.raises(OSError):
        programs.read(folder / "link.vcd")


@pytest.mark.parametrize(
    "text, value",
    [
        ("4.7k", 4700),
        ("470p", 470e-12),
        ("1meg", 1e6),
        ("1MEG", 1e6),
        ("10uF", 1e-5),
        ("2.2nF", 2.2e-9),
        ("1e3", 1000),
    ]
    + [("33", 33), ("{r}", None), ("rmod", None)],
)
def test_values_of_parts(text, value):
    from core.engineering import spread
    assert spread.number(text) == (value if value is None else pytest.approx(value))


@pytest.mark.skipif(programs.find("iverilog") is None, reason = "Icarus Verilog is not installed")
def test_the_real_icarus(monkeypatch, tmp_path):
    monkeypatch.setattr(programs, "run", _plain_run)
    said = service.tool("simulate_digital", {"name": "d", "top": "tb", "files": TB}, str(tmp_path))
    assert said.startswith("Error") and json.loads(said[7:])["failed_checks"]


@pytest.mark.skipif(programs.find("iverilog") is None, reason = "Icarus Verilog is not installed")
def test_the_testbench_the_tool_shows_works_and_sees_a_broken_design(monkeypatch, tmp_path):
    monkeypatch.setattr(programs, "run", _plain_run)
    assert digital.SKELETON in digital.TOOL["function"]["description"]
    design = (
        "module counter(input clk, input rst, output reg [3:0] q);\n"
        "always @(posedge clk) if (rst) q <= 0; else q <= q + 1;\nendmodule\n"
    )

    def run(source):
        files = {"counter.v": source, "tb.v": digital.SKELETON}
        return digital.simulate({"name": "c", "top": "tb", "files": files}, str(tmp_path))

    assert run(design)["ok"] is True
    broken = run(design.replace("q + 1", "q + 2"))
    assert broken["ok"] is False and "first: q=2, want 1" in broken["failed_checks"][0]
    bits = digital.SKELETON.replace("input string what", "input [63:0] what").replace(
        'step(1, "first")', 'step(1, $sformatf("%0d", 1))'
    )
    said = digital.simulate({"name": "c", "top": "tb", "files": {"tb.v": bits}}, str(tmp_path))
    assert said["compiled"] is False and "input string" in said["next"]


def test_a_netlist_with_its_line_ends_escaped_twice_is_read(tmp_path):
    """Seen live: ngspice was given one line, "V1 in 0 ac 1\\nR1 in out 1.5k\\nC1 out 0 100n"."""
    wanted = "V1 in 0 ac 1\nR1 in out 1.5k\nC1 out 0 100n"
    given = wanted.replace("\n", "\\n")
    clean = lambda text: circuit.clean_netlist(text, str(tmp_path), tmp_path)  # noqa: E731
    assert clean(given) == clean(wanted)
