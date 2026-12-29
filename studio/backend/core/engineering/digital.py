# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the ``simulate_digital`` tool. Compiles and runs a Verilog (Icarus) or VHDL (GHDL) testbench in
the sandbox, reads what it reported, and draws its waves.

A run that ends is not a design that works: the answer says apart whether it compiled, whether it ended,
and whether the testbench checked anything.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Optional

from . import programs
from .programs import EngineeringError

AREA = "hdl"
SECONDS = 90
_WAVES = "waves.vcd"
_VCD_BYTES = 40_000_000
_NAME = re.compile(r"^[A-Za-z]\w*$")
_FILE = re.compile(r"^[A-Za-z0-9_][\w.-]*\.(v|sv|vh|svh|vhd|vhdl)$", re.IGNORECASE)
_FAILED = re.compile(
    r"^\s*(error|fatal)\b|\(assertion (error|failure)\)|\bFAIL(ED|URE)?\b|:error:|\bmismatch\b",
    re.IGNORECASE,
)
_NO_FAILURE = re.compile(
    r"\b(0|no|zero)\s+(tests?\s+)?(fail|error|mismatch)|"
    r"\b(fail\w*|errors?|mismatch\w*)(\s+count)?\s*[:=]\s*0\b",
    re.IGNORECASE,
)
_CHECKS = re.compile(r"\$error|\$fatal|\bassert\b|\bFAIL|!==|\bmismatch\b", re.IGNORECASE)

# Three testbenches in a row changed the inputs on the edge the design uses, or gave a text to a task that takes
# bits: the design was right and five runs went by before it could be seen.
SKELETON = """module tb; reg clk = 0, rst = 1; wire [3:0] q; counter dut(clk, rst, q); always #5 clk = ~clk;
task step(input integer want, input string what); begin @(negedge clk);
if (q !== want) $error("%s: q=%0d, want %0d", what, q, want); end endtask
initial begin step(0, "reset"); rst = 0; step(1, "first"); step(2, "second"); $finish; end endmodule"""

_OUT_OF_BOUNDS = re.compile(r"bound check failure at ([\w.-]+):(\d+)")
# Seen live: ten minutes of thought on how wide `a * 2` is, of which GHDL gives only the line.
_BOUNDS = (
    " In a bound check failure a value did not fit where it goes, or an index was out of its range. Nothing is cut or "
    "widened by itself: `a + b` is as wide as the wider one, `a + 1` as `a`, `a * b` as both together, `a * 2` twice as wide as `a` "
    "(use shift_left(a, 1)), and resize(..., n) makes it n wide. A line outside a process is worked out all the time, "
    "also while its index is not a good one yet."
)
# The same for VHDL, given when some does not compile. Seen live: eight runs and forty minutes on a design that was
# right at the third, spent on "out" parameters, on waits in the wrong place and on edges.
VHDL_SKELETON = """library ieee; use ieee.std_logic_1164.all; use ieee.numeric_std.all;
entity tb is end;
architecture sim of tb is
  signal clk, rst, start, done : std_logic := '0'; signal over : boolean := false;
  signal a, b : signed(7 downto 0) := (others => '0'); signal r : signed(15 downto 0);
begin
  dut : entity work.mult port map (clk, rst, start, a, b, done, r);
  clk <= not clk after 5 ns when not over;
  process
    procedure try(x, y, want : integer; what : string) is begin
      a <= to_signed(x, 8); b <= to_signed(y, 8); start <= '1'; wait until falling_edge(clk); start <= '0';
      for n in 1 to 100 loop exit when done = '1'; wait until falling_edge(clk); end loop;
      assert done = '1' report what & ": never done" severity error;
      assert to_integer(r) = want report what & ": " & integer'image(to_integer(r)) severity error;
    end;
  begin
    rst <= '1'; wait until falling_edge(clk); rst <= '0';
    try(3, -2, -6, "first"); try(-128, -128, 16384, "second, at once");
    over <= true; wait;
  end process;
end;"""

TOOL = {
    "type": "function",
    "function": {
        "name": "simulate_digital",
        "description": (
            "Compile and simulate a digital circuit with its testbench: Verilog or SystemVerilog "
            "(Icarus Verilog) or VHDL-2008 (GHDL). The answer says whether it compiled, what the "
            "testbench printed, which checks failed, and gives a picture of the waves. Write a "
            "testbench that checks itself: $error or $fatal (Verilog), assert ... severity error "
            "(VHDL), and ends with $finish (or std.env.finish). One step of the clock for each check, away "
            "from the edge that counts, like this:\n"
            f"{SKELETON}\n"
            "Never say that a design works because "
            "it compiled. Files stay in hdl/<name>/; to change one, call again with only that file: tb.sv "
            "takes the place of tb.v. Write a long module a part at a time, and run it at the first part. "
            "Asked about a design that is already in the folder, take it with copy_from and run it before saying "
            "what is wrong or faster in it: count the cycles, start it twice in a row, and run the correction you "
            "suggest too. Say which findings were simulated and which were only read."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "a short name; files go to hdl/<name>/"},
                "files": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": (
                        "file name (.v, .sv, .vhd) and its text; VHDL in the order of compilation. "
                        "Leave out to run the saved ones"
                    ),
                },
                "copy_from": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "paths of .v, .sv, .vhd files already in the chat's folder, copied beside the "
                        "others; packages first"
                    ),
                },
                "top": {"type": "string", "description": "the testbench module or entity"},
                "stop_time": {
                    "type": "string",
                    "description": "VHDL without finish: when to stop, e.g. 10us",
                },
            },
            "required": ["name", "top"],
        },
    },
}


def available() -> bool:
    return programs.find("iverilog") is not None or programs.find("ghdl") is not None


# ---------------------------------------------------------------- the waves


# How many values of the busiest bus one picture shows, and how many of each signal are told as text.
_BUS_VALUES = 32
_TOLD = 24


def read_waves(path: Path, most: int = 24) -> Optional[dict]:
    """The first ``most`` signals of a VCD file: the testbench's own, then the ones inside."""
    names: dict[str, tuple[str, int]] = {}
    changes: dict[str, list[tuple[int, str]]] = {}
    scope: list[str] = []
    now, unit, header = 0, "", True
    try:
        with programs.read(path) as handle:
            text = handle.read(_VCD_BYTES)
    except OSError:
        return None
    lines = iter(text.splitlines())
    for line in lines:
        line = line.strip()
        if header:
            words = line.split()
            if line.startswith("$timescale"):
                while "$end" not in line:
                    line += " " + next(lines, "$end").strip()
                unit = "".join(line.split()[1:-1])
            elif line.startswith("$scope") and len(words) > 2:
                scope.append(words[2])
            elif line.startswith("$upscope"):
                scope = scope[:-1]
            elif line.startswith("$var") and len(words) > 4:
                full = ".".join([*scope[1:], words[4]])
                if words[1] != "parameter" and words[3] not in names:
                    names[words[3]] = (full, int(words[2]) if words[2].isdigit() else 1)
            elif line.startswith("$enddefinitions"):
                header = False
                order = sorted(names, key = lambda k: names[k][0].count("."))[:most]
                changes = {key: [] for key in order}
            continue
        if not line or line[0] == "$":
            continue
        if line[0] == "#":
            now = int(line[1:]) if line[1:].isdigit() else now
        elif line[0] in "bBrR":
            value, _, key = line[1:].partition(" ")
            if key in changes:
                changes[key].append((now, value))
        elif line[1:] in changes:
            changes[line[1:]].append((now, line[0]))
    if not changes:
        return None
    return {
        "unit": unit,
        "end": now,
        "signals": [(*names[key], seen) for key, seen in changes.items() if seen],
    }


def _said(value: str, width: int) -> str:
    if width == 1 or not value or set(value) - {"0", "1"}:
        return value[:12]
    return format(int(value, 2), "x")


def _settled(seen: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """One value for each instant, the last: what comes before it in the same instant was never held."""
    return list(dict(seen).items())


def _readable_until(waves: dict) -> int:
    """How far a picture can go with the values of every bus still written in it."""
    ends = [waves["end"]]
    for _, width, seen in waves["signals"]:
        seen = _settled(seen)
        if width > 1 and len(seen) > _BUS_VALUES:
            ends.append(seen[_BUS_VALUES][0])
    return min(ends) or waves["end"]


def tell_waves(waves: dict) -> dict:
    """The first values of each signal, for a model that reads text better than pictures. A signal that
    only ticks says less than what it takes."""
    told = {}
    for name, width, seen in waves["signals"][:12]:
        seen = _settled(seen)
        shown = [f"{at}:{_said(value, width)}" for at, value in seen[:_TOLD]]
        told[name] = " ".join(shown) + (f" … {len(seen)} changes" if len(seen) > _TOLD else "")
    return told


def draw_waves(path: Path, title: str, waves: dict) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    match = re.match(r"^(\d+)([fpnum]?)s$", waves["unit"])
    step, prefix = (int(match[1]), "fpnum".find(match[2] or " ")) if match else (1, None)
    while prefix is not None and 0 <= prefix < 4 and waves["end"] * step >= 2000:
        step, prefix = step / 1000, prefix + 1
    unit = "steps" if prefix is None else f"{'fpnum'[prefix] if prefix >= 0 else ''}s"
    until = _readable_until(waves)
    signals = [
        (n, w, [(t * step, v) for t, v in _settled(seen) if t < until or t == 0])
        for n, w, seen in waves["signals"]
    ]
    end = until * step or 1
    whole = "" if until == waves["end"] else f" of {waves['end'] * step:g}"
    figure = Figure(figsize = (11, 0.42 * len(signals) + 1.1), dpi = 110, layout = "constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for row, (name, width, changes) in enumerate(signals):
        base = -row
        spans = [
            (start, changes[i + 1][0] if i + 1 < len(changes) else end, value)
            for i, (start, value) in enumerate(changes)
        ]
        # More changes than the picture has dots: drawn as far as they can be told apart.
        spans = [s for s in spans if s[1] > s[0]][:4000]
        if width == 1:
            xs, ys = [], []
            for start, stop, value in spans:
                level = {"0": 0.0, "1": 0.7}.get(value, 0.35)
                if value not in "01":
                    axis.fill_between([start, stop], base, base + 0.7, color = "#d33", alpha = 0.35)
                xs += [start, stop]
                ys += [base + level] * 2
            axis.plot(xs, ys, color = "#1769aa", linewidth = 1.1)
        else:
            for start, stop, value in spans:
                unknown = bool(set(value) - {"0", "1"})
                axis.fill_between(
                    [start, stop],
                    base,
                    base + 0.7,
                    facecolor = "#f6d5d5" if unknown else "#e3eef8",
                    edgecolor = "#1769aa",
                    linewidth = 0.7,
                )
                text = _said(value, width)
                if (stop - start) / end > 0.011 * len(text) + 0.006:
                    axis.text(
                        (start + stop) / 2, base + 0.35, text, ha = "center", va = "center", fontsize = 7
                    )
    axis.set_yticks([0.35 - row for row in range(len(signals))])
    axis.set_yticklabels([name for name, _, _ in signals], fontsize = 8)
    axis.set_xlim(0, end)
    axis.set_ylim(-len(signals) + 0.7, 1)
    axis.set_xlabel(f"time ({unit}), the first {end:g}{whole}; buses in hexadecimal", fontsize = 8)
    axis.grid(True, axis = "x", alpha = 0.3)
    axis.set_title(title, fontsize = 10, loc = "left")
    with programs.create(path, "wb") as handle:
        figure.savefig(handle, format = "png")


# ---------------------------------------------------------------- the run


_MOST_COPIED = 100


def _copied(workdir: str, paths: Any) -> dict[str, str]:
    """Files of the chat's folder by their bare names. The originals are only read, and never through a link."""
    if not isinstance(paths, list) or len(paths) > _MOST_COPIED:
        raise EngineeringError(f"copy_from is a list of paths, at most {_MOST_COPIED}")
    found: dict[str, str] = {}
    for path in map(str, paths):
        inside = os.path.normpath(os.path.join(workdir, path))
        name = os.path.basename(inside)
        if os.path.commonpath([workdir, inside]) != workdir:
            raise EngineeringError(f"{path[:120]!r} is not in the chat's folder")
        if not _FILE.match(name):
            raise EngineeringError(f"{path[:120]!r} is not a .v, .sv or .vhd file")
        if name in found:
            raise EngineeringError(f"two files are called {name}: they would be the same one here")
        text = programs.read_text(Path(inside))
        if text is None:
            raise EngineeringError(f"there is no file {path[:120]!r}")
        found[name] = text
    return found


def _sources(directory: Path, given: Any) -> list[str]:
    if given is not None:
        if not isinstance(given, dict) or len(given) > 40 + _MOST_COPIED:
            raise EngineeringError("files is an object: a file name and its text, at most 40")
        for name, text in given.items():
            if not _FILE.match(str(name)) or not isinstance(text, str) or len(text) > 1_000_000:
                raise EngineeringError(f"{str(name)[:60]!r}: a .v, .sv or .vhd name, and its text")
            programs.write(directory / name, text)
    order = directory / "order.txt"
    known = (programs.read_text(order) or "").splitlines()
    # tb.sv written after tb.v is the same file with a new name: both would say the module twice.
    kinds = {".v": "v", ".sv": "v", ".vhd": "vhd", ".vhdl": "vhd"}

    def whole(name: str) -> tuple[str, str]:
        stem, dot = os.path.splitext(name)
        return stem, kinds.get(dot.lower(), dot.lower())

    new = {whole(n) for n in (given or {})}
    known = [n for n in known if n in (given or {}) or whole(n) not in new]
    names = [n for n in dict.fromkeys([*known, *(given or {})]) if _FILE.match(n)]
    names = [n for n in names if programs.read_text(directory / n) is not None]
    if not names:
        raise EngineeringError("there are no saved files of this name: give files")
    programs.write(order, "\n".join(names) + "\n")
    return names


def _lines(
    text: str,
    directory: Path,
    most: int = 40,
) -> list[str]:
    kept = [l.rstrip().replace(str(directory) + os.sep, "") for l in text.splitlines() if l.strip()]
    return kept if len(kept) <= most else [*kept[: most // 2], "...", *kept[-most // 2 :]]


def simulate(
    arguments: dict,
    workdir: str,
    cancel_event = None,
) -> dict:
    workdir = os.path.realpath(workdir)
    top = str(arguments.get("top") or "").strip()
    if not _NAME.match(top):
        raise EngineeringError("top is the name of the testbench module or entity")
    stop = str(arguments.get("stop_time") or "").replace(" ", "")
    if stop and not re.match(r"^\d+(fs|ps|ns|us|ms|sec)$", stop):
        raise EngineeringError("stop_time is like 10us")
    directory = programs.folder(workdir, AREA, arguments.get("name"), "the design")
    given = arguments.get("files")
    if arguments.get("copy_from"):
        copied = _copied(workdir, arguments["copy_from"])
        given = {**copied, **given} if isinstance(given, dict) else given or copied
    names = _sources(directory, given)
    vhdl = [n for n in names if n.lower().endswith((".vhd", ".vhdl"))]
    if vhdl and len(vhdl) != len(names):
        raise EngineeringError("one simulation holds either Verilog or VHDL files, not both")
    build = programs.subfolder(directory, "build")
    programs.remove(directory, _WAVES, "waves.png")

    def step(argv: list[str], reads: tuple[str, ...]) -> tuple[int, str]:
        return programs.run(
            ["/bin/sh", "-c", 'cd "$1" && shift && exec "$@"', "sh", str(directory), *argv],
            workdir,
            app = "engineering",
            read_only = reads,
            seconds = SECONDS,
            cancel_event = cancel_event,
        )

    if vhdl:
        ghdl, reads = programs.need("ghdl", "GHDL")
        common = ["--std=08", "--workdir=build"]
        code, said = step([ghdl, "-a", *common, *names], reads)
        if code == 0:
            code, more = step([ghdl, "-e", *common, top], reads)
            said += more
        runs = [ghdl, "-r", *common, top, f"--vcd={_WAVES}"]
        runs += [f"--stop-time={stop}"] if stop else []
    else:
        iverilog, reads = programs.need("iverilog", "Icarus Verilog")
        vvp, _ = programs.need("vvp", "Icarus Verilog")
        programs.write(
            build / "ganjalf_waves.v",
            f'module ganjalf_waves; initial begin $dumpfile("{_WAVES}"); $dumplimit({_VCD_BYTES}); '
            f"$dumpvars(0, {top}); end endmodule\n",
        )
        sources = [n for n in names if not n.lower().endswith((".vh", ".svh"))]
        code, said = step(
            [iverilog, "-g2012", "-Wall", "-Wno-timescale", "-I", ".", "-s", top]
            + ["-s", "ganjalf_waves", "-o", "build/sim.vvp", *sources, "build/ganjalf_waves.v"],
            reads,
        )
        runs = [vvp, "-n", "build/sim.vvp"]

    place = f"{AREA}/{directory.name}/"
    answer: dict = {"ok": False, "compiled": code == 0}
    files = [place + n for n in names]
    if said.strip():
        answer["compiler_said"] = _lines(said, directory)
    if code != 0:
        answer["files"] = files
        answer["next"] = "It does not compile: correct the first message, then run it again."
        if "implicitly cast" in said:
            answer["next"] += " A text goes into `input string name`, not into bits."
        if vhdl:
            answer["next"] += (
                " A testbench in the shape of this one compiles: the procedure is inside the process and drives its "
                f"signals without parameters for them, and all changes on the falling edge.\n{VHDL_SKELETON}"
            )
        return answer

    never_ended = False
    try:
        code, said = step(runs, reads)
    except programs.OutOfTime as late:
        never_ended, code, said = True, None, late.said
    lines = [l for l in _lines(said, directory, 10_000) if not l.startswith("VCD info:")]
    failed = [l for l in lines if _FAILED.search(l) and not _NO_FAILURE.search(l)]
    checks = any(_CHECKS.search(programs.read_text(directory / n) or "") for n in names)
    answer["output"] = _lines("\n".join(lines), directory)
    answer["exit_code"] = code
    if failed:
        answer["failed_checks"] = failed[:20]
    answer["checks_itself"] = checks
    answer["ok"] = code == 0 and not failed and checks
    waves = read_waves(directory / _WAVES)
    if waves and waves["signals"]:
        draw_waves(directory / "waves.png", f"{directory.name}: {top}", waves)
        answer["waves"] = place + "waves.png"
        answer["values"] = {
            "read_as": f"time:value, time in steps of {waves['unit']}, buses in hexadecimal",
            **tell_waves(waves),
        }
        files += [place + "waves.png", place + _WAVES]
        unknown = [
            name for name, _, seen in waves["signals"] if set(seen[-1][1].lower()) & {"x", "u"}
        ]
        if unknown:
            answer["still_unknown_at_the_end"] = unknown
    answer["files"] = files
    if never_ended:
        answer["never_ended"] = f"stopped after {SECONDS} seconds"
        answer["next"] = (
            "It never ended: the clock went on while the testbench waited for something that did not come, or never "
            "reached its end. What comes after its last message was not run. Give every wait an end (in VHDL "
            "`wait until ... for 1 us;` and an assert after it), and look in the waves at what it was waiting for."
        )
    elif answer["ok"]:
        answer["next"] = (
            "The testbench's own checks passed. Say what it covers and what it does not. The waves "
            "can be shown with view_image, or opened in GTKWave from the .vcd file."
        )
    elif not checks:
        answer["next"] = (
            "It ran, but the testbench checks nothing: this does not show that the design works. Add "
            "checks with $error, or assert ... severity error."
        )
    else:
        answer["next"] = (
            "It does not work yet: find the cause from the messages and the waves. Where the results are right and "
            "only a number of cycles is not the one expected, look first at how the testbench counts it, and take "
            "away a count that nobody asked for."
        )
        broke = _OUT_OF_BOUNDS.search(said)
        if broke:
            source = (programs.read_text(directory / broke[1]) or "").splitlines()
            if 0 < int(broke[2]) <= len(source):
                answer["stopped_at"] = f"{broke[1]}:{broke[2]}: {source[int(broke[2]) - 1].strip()}"
            answer["next"] += _BOUNDS
    return answer
