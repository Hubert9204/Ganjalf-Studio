# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the ``simulate_circuit`` tool. The model writes the parts of a circuit; Ganjalf writes the
commands, runs ngspice in the sandbox, and reads the outcome from the results.

ngspice ends with code 0 also when an analysis fails, so nothing counts as done unless its numbers are
there. The figures a person would read off the plot (peak, -3 dB, average) are worked out here.
"""

from __future__ import annotations

import csv
import math
import os
import re
from pathlib import Path
from typing import Any, Optional

from . import programs, spread
from .programs import EngineeringError

AREA = "circuits"
SECONDS = 120
_MOST_LIBRARY = 20_000_000
_KINDS = ("op", "ac", "dc", "tran", "tf", "noise")
_ANALYSIS = re.compile(r"^(op|ac|dc|tran|tf|noise)\b[\w .+\-(),]*$", re.IGNORECASE)
_EXPRESSION = re.compile(r"^[\w ()@\[\]+\-*/.,^#:]{1,200}$")
_MEASURE = re.compile(r"^[\w ()@\[\]+\-*/.,^#:=']{1,300}$")
_IN_DB = re.compile(r"\b([vi])(?:db|mag|m|ph|p)\(", re.IGNORECASE)
# ngspice's own command language can start programs and read files: only Ganjalf writes it.
_COMMANDS = re.compile(
    r"^\s*(\.(control|endc|exec|csparam\s+shell)\b|\*#)", re.IGNORECASE | re.MULTILINE
)
_READS = re.compile(
    r"^\s*\.(include|inc|lib)\s+(\"[^\"]+\"|'[^']+'|\S+)", re.IGNORECASE | re.MULTILINE
)
_OWN = re.compile(
    r"^\s*\.(op|ac|dc|tran|tf|noise|print|plot|probe|meas|measure|four|save|end)\b", re.I
)
_BAD = re.compile(
    r"error|singular|timestep too small|failed|aborted|no such|unknown|can't|cannot|not available|"
    r"unrecognized|no dc path|too few|non-?converg|doanalyses",
    re.IGNORECASE,
)
_VALUE = re.compile(r"^\s*(\S+)\s*=\s*([-+]?\d[\d.]*(?:e[-+]?\d+)?)\b", re.IGNORECASE)

TOOL = {
    "type": "function",
    "function": {
        "name": "simulate_circuit",
        "description": (
            "Simulate an analog circuit with ngspice and get numbers, a plot and the data. It saves the "
            "netlist, the plot (PNG) and the points (CSV): use it, not ngspice from python or terminal, "
            "also when those files are what is asked for. Use it to "
            "check a design or a hand calculation: never state a simulated value that did not come "
            "from here. Give the netlist without analysis or .control lines, the analyses, and the "
            "signals to look at. The answer lists every analysis with its outcome, the figures of "
            "each signal (range, average, rms, -3 dB frequency, peak), your measures, and the files. With "
            "tolerances also Monte Carlo, worst case and sensitivity. "
            "To change a circuit, call again with the same name. Models of real parts are not "
            "included: .include a file of the chat's folder by its name (find it with glob), or write a "
            ".model or .subckt in the netlist and say that it is simplified. In the answer show the netlist "
            "that ran: one written again has not been simulated, and a comment after a part starts with ; "
            "(* only opens a line)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "a short name; files go to circuits/<name>/",
                },
                "netlist": {
                    "type": "string",
                    "description": (
                        "SPICE parts, one per line, node 0 is ground. E.g. V1 in 0 dc 0 ac 1 sin(0 1 1k)\\n"
                        "R1 in out 1k\\nC1 out 0 100n. An ideal op-amp: E1 out 0 plus minus 1e6; as a follower "
                        "E1 out 0 plus out 1e6. Leave out to run the saved one again"
                    ),
                },
                "analyses": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "op | ac dec 50 10 1meg | tran 10u 5m | dc V1 0 5 0.1 (ngspice syntax; "
                        "1meg is a million, 1m a thousandth)"
                    ),
                },
                "signals": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "v(out), v(out)/v(in), i(v1), @r1[p] (power of R1). In ac each becomes dB and "
                        "degrees by itself"
                    ),
                },
                "measures": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "optional ngspice measures, e.g. 'tran rise trig v(out) val=0.1 rise=1 targ "
                        "v(out) val=0.9 rise=1', 'ac f3 when vdb(out)=-3'"
                    ),
                },
                "at": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": (
                        "optional, frequencies in Hz: the level there comes back as db_at_<Hz>_hz"
                    ),
                },
                **spread.ARGUMENTS,
                "expected": {
                    "type": "object",
                    "additionalProperties": {"type": "number"},
                    "description": (
                        "optional, your hand calculation: a figure of the answer and its value, e.g. "
                        '{"ac v(out) f_3db_hz": 1591.5}; the difference in percent comes back'
                    ),
                },
            },
            "required": ["name", "analyses"],
        },
    },
}


def available() -> bool:
    return programs.find("ngspice") is not None


def _strings(value: Any, what: str, pattern: re.Pattern, limit: int) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > limit:
        raise EngineeringError(f"{what} is a list of at most {limit}")
    out = []
    for item in value:
        text = str(item).strip().lstrip(".")
        if not pattern.match(text):
            raise EngineeringError(f"{what}: {str(item)[:80]!r} is not one line of ngspice syntax")
        out.append(text)
    return out


# "E1 out 0 a 0 1 * buffer": ngspice reads the star as a value, not as the comment it is meant to be.
_LATE_COMMENT = re.compile(r"^(\s*[A-Za-z]\w*\s[^'\"{}=*;(]*?)\s\*\s+(?=[^\W\d])")
_GAIN_SOURCE = re.compile(
    r"^\s*([EG])\w*((?:\s+[\w#+-]+){3})\s+[-+]?[\d.]+\w*\s*(?:;.*)?$", re.IGNORECASE
)


def _check_part(line: str, following: str) -> str:
    """The line, or an error that names the missing node: ngspice says only "not enough parameters"."""
    line = _LATE_COMMENT.sub(r"\1 ; ", line)
    found = _GAIN_SOURCE.match(line)
    if found and not following.lstrip().startswith("+"):
        letter = found.group(1).upper()
        raise EngineeringError(
            f"{line.strip()[:80]!r} has three nodes: a {letter} source takes four, then the gain "
            f"({letter}1 out+ out- in+ in- gain). Its output is between two nodes, often one and 0."
        )
    return line


def clean_netlist(text: str, workdir: str, directory: Path) -> tuple[str, list[str]]:
    """The netlist without the lines Ganjalf writes itself, and a note for each kind left out."""
    if "\\n" in text and "\n" not in text.strip():
        text = text.replace("\\n", "\n")  # escaped twice by the model: it all stood on one line
    if _COMMANDS.search(text):
        raise EngineeringError(
            "the netlist holds commands (.control or *#): leave them out, and use analyses, signals and measures"
        )
    root = os.path.realpath(workdir)

    def read(match: re.Match) -> str:
        given = match.group(2).strip("\"'")
        # ".lib name" alone opens a section inside a library: no file is read.
        if match.group(1).lower() == "lib" and not re.search(r"[./\\]", given):
            return match.group(0)
        # From the chat's folder, where the user puts a part's file, or from the circuit's own.
        tried = [os.path.realpath(os.path.join(base, given)) for base in (workdir, directory)]
        full = next((f for f in tried if f.startswith(root + os.sep) and os.path.isfile(f)), None)
        if full is None:
            raise EngineeringError(f"{given} is not a file of this chat's folder")
        if os.path.getsize(full) > _MOST_LIBRARY:
            raise EngineeringError(f"{given} is too large")
        library = programs.read_text(Path(full))
        if library is None:
            raise EngineeringError(f"{given}: this library cannot be read")
        if _COMMANDS.search(library):
            raise EngineeringError(f"{given} holds commands (.control or *#), not only parts")
        here = os.path.relpath(full, os.path.realpath(directory)).replace(os.sep, "/")
        return match.group(0)[: match.start(2) - match.start(0)] + f'"{here}"'

    text = _READS.sub(read, text)
    kept, dropped = [], []
    lines = text.replace("\r", "").split("\n")
    skipping = False
    for number, line in enumerate(lines):
        if line.lstrip().startswith("+") and skipping:
            continue
        skipping = bool(_OWN.match(line))
        if skipping:
            dropped.append(line.strip()[:60])
        else:
            following = lines[number + 1] if number + 1 < len(lines) else ""
            kept.append(_check_part(line, following))
    if not any(re.match(r"^\s*[A-Za-z]\w*\s+\S+\s+\S+", line) for line in kept):
        raise EngineeringError("the netlist has no parts")
    notes = [l for l in dropped if l.lower() != ".end"]
    return "\n".join(kept).strip("\n") + "\n", notes


def _part_of(kind: str, signals: list[str]) -> list[tuple[int, str]]:
    """The signals an analysis has: ngspice works out no power and no inner quantity in ac."""
    numbered = list(enumerate(signals))
    if kind != "ac":
        return numbered
    return [(i, s) for i, s in numbered if "@" not in s] or numbered


def deck(netlist: str, analyses: list[str], signals: list[str], measures: list[str]) -> str:
    out = ["* Written by Ganjalf", netlist.rstrip("\n"), ".control"]
    out += ["set wr_vecnames", "set wr_singlescale", "set units=degrees", "set numdgt=9"]
    # A quantity inside a part is stored only if asked for: read without this it stays at one value.
    inside = sorted(set(re.findall(r"@[\w.:#]+\[\w+\]", " ".join([*signals, *measures]))))
    if inside:
        out.append(f"save all {' '.join(inside)}")
    waiting = list(measures)
    for number, analysis in enumerate(analyses):
        kind = analysis.split()[0].lower()
        out += [f"echo @@{number}", analysis]
        if kind in ("op", "tf"):
            out.append("print all")
            out += [f"print {s}" for s in signals if kind == "op"]
        elif kind == "noise":
            out += ["print inoise_total onoise_total", "setplot previous"]
            out.append(f"wrdata a{number}_0.txt onoise_spectrum inoise_spectrum")
        else:
            # One file each: a signal that is missing would otherwise take the others with it.
            for index, signal in _part_of(kind, signals):
                what = f"db({signal}) cph({signal})" if kind == "ac" else signal.replace(" ", "")
                out.append(f"wrdata a{number}_{index}.txt {what}")
        for measure in [m for m in waiting if m.split()[0].lower() == kind]:
            out.append(f"meas {measure}")
            waiting.remove(measure)
    if waiting:
        raise EngineeringError(
            f"measures: {waiting[0][:60]!r} must start with one of the analyses (ac, tran, dc)"
        )
    return "\n".join([*out, "echo @@end", ".endc", ".end", ""])


def _columns(path: Path) -> Optional[list[list[float]]]:
    try:
        with programs.read(path) as handle:
            lines = handle.read().splitlines()[1:]
    except OSError:
        return None
    rows = []
    for line in lines:
        try:
            rows.append([float(cell) for cell in line.split()])
        except ValueError:
            return None
    rows = [
        row for row in rows if row and len(row) == len(rows[0]) and all(map(math.isfinite, row))
    ]
    return [list(column) for column in zip(*rows)] if rows else None


def _crossing(
    x: list[float], y: list[float], level: float, start: int, step: int
) -> Optional[float]:
    """Where y leaves ``level`` downwards going from ``start``; between two points on a log scale."""
    i = start
    while 0 <= i + step < len(y):
        a, b = y[i], y[i + step]
        if a >= level > b:
            part = (a - level) / (a - b)
            if x[i] > 0 and x[i + step] > 0:
                return math.exp(math.log(x[i]) + part * (math.log(x[i + step]) - math.log(x[i])))
            return x[i] + part * (x[i + step] - x[i])
        i += step
    return None


def _passband(x: list[float], y: list[float]) -> float:
    """The level the -3 dB are counted from: of a low-pass the flat start, of a high-pass the flat end,
    where a resonance may rise above it; of anything else the peak."""
    octave = next((i for i, f in enumerate(x) if f >= 2 * x[0]), len(x) - 1)
    before = next((i for i in range(len(x) - 1, -1, -1) if x[i] <= x[-1] / 2), 0)
    starts_flat = abs(y[octave] - y[0]) < 0.05
    ends_flat = abs(y[before] - y[-1]) < 0.05
    if starts_flat and not ends_flat and y[-1] < y[0] - 3.0103:
        return y[0]
    if ends_flat and not starts_flat and y[0] < y[-1] - 3.0103:
        return y[-1]
    return max(y)


def _level(x: list[float], y: list[float], at: float) -> Optional[float]:
    """The level at a frequency, between the two points around it on the logarithmic axis."""
    for i in range(len(x) - 1):
        if 0 < x[i] <= at <= x[i + 1] and x[i + 1] > x[i]:
            return y[i] + (y[i + 1] - y[i]) * math.log(at / x[i]) / math.log(x[i + 1] / x[i])
    return None


def figures(
    kind: str,
    columns: list[list[float]],
    at: tuple[float, ...] = (),
) -> dict[str, float]:
    x, y = columns[0], columns[1]
    if kind == "ac":
        top = max(range(len(y)), key = y.__getitem__)
        found = {
            "first_db": y[0],
            "last_db": y[-1],
            "peak_db": y[top],
            "peak_at_hz": x[top],
        }
        passband = _passband(x, y)
        for name, step in (("f_3db_hz", 1), ("f_3db_low_hz", -1)):
            crossing = _crossing(x, y, passband - 3.0103, top, step)
            if crossing is not None:
                found[name] = crossing
        unity = _crossing(x, y, 0.0, top, 1)
        if unity is not None and y[top] > 0.1:
            found["unity_gain_hz"] = unity
            phase = columns[2]
            near = min(range(len(x)), key = lambda i: abs(x[i] - unity))
            found["phase_at_unity_deg"] = phase[near]
        for frequency in at:
            level = _level(x, y, frequency)
            if level is not None:
                found[f"db_at_{frequency:.12g}_hz"] = level
        return found
    found = {"min": min(y), "max": max(y), "first": y[0], "last": y[-1]}
    if kind == "tran" and len(x) > 1 and x[-1] > x[0]:
        # The time steps are not equal: a plain mean would be wrong.
        spans = [(x[i + 1] - x[i], y[i], y[i + 1]) for i in range(len(x) - 1)]
        length = x[-1] - x[0]
        found["average"] = sum(d * (a + b) / 2 for d, a, b in spans) / length
        square = sum(d * (a * a + a * b + b * b) / 3 for d, a, b in spans) / length
        found["rms"] = math.sqrt(max(0.0, square))
    return found


def _by_size(plot: dict) -> list[dict]:
    """Volts and milliamperes on one axis would show the second as a flat line."""
    if plot["kind"] == "ac":
        return [plot]
    groups: list[tuple[float, list]] = []
    for signal, columns in plot["signals"]:
        size = max(map(abs, columns[1])) or 0.0
        for index, (other, members) in enumerate(groups):
            if not size or not other or 1 / 30 < size / other < 30:
                members.append((signal, columns))
                groups[index] = (max(size, other), members)
                break
        else:
            groups.append((size, [(signal, columns)]))
    return [{**plot, "signals": members} for _, members in groups]


def draw(path: Path, title: str, plots: list[dict]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    plots = [part for plot in plots for part in _by_size(plot)]
    rows = sum(2 if p["kind"] == "ac" else 1 for p in plots)
    figure = Figure(figsize = (9, 2.9 * rows + 0.6), dpi = 110, layout = "constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, 1, squeeze = False)[:, 0]
    at = 0
    for plot in plots:
        units = {"ac": "Hz", "tran": "s"}.get(plot["kind"], plot["analysis"].split()[1:2] or [""])
        units = units if isinstance(units, str) else units[0]
        for column, label in ((1, "dB"), (2, "degrees")) if plot["kind"] == "ac" else ((1, ""),):
            axis = axes[at]
            at += 1
            for signal, columns in plot["signals"]:
                axis.plot(columns[0], columns[column], label = signal, linewidth = 1.5)
            if plot["kind"] == "ac" and min(plot["signals"][0][1][0]) > 0:
                axis.set_xscale("log")
            axis.set_ylabel(label)
            axis.set_xlabel(units)
            axis.set_title(plot["analysis"] if column == 1 else "", fontsize = 9, loc = "left")
            axis.grid(True, which = "both", alpha = 0.3)
            axis.legend(fontsize = 8, loc = "best")
    figure.suptitle(title, fontsize = 11)
    with programs.create(path, "wb") as handle:
        figure.savefig(handle, format = "png")


def _rounded(value: float) -> float:
    return float(f"{value:.6g}")


def _said(output: str) -> list[str]:
    """The complaints of ngspice, each once."""
    seen: dict[str, None] = {}
    for line in output.splitlines():
        line = line.strip()
        if line.startswith(("Trying gmin", "Trying true gmin", "Note:")):
            continue
        if line and _BAD.search(line):
            seen.setdefault(line[:240], None)
    return list(seen)[:12]


_TRAN = re.compile(r"^tran\s+(?:([\d.]+\w*)|0\w*\s+([\d.]+\w*)((?:\s+\S+){0,2}))$", re.IGNORECASE)
_SIZE = re.compile(r"^(\d*\.?\d+(?:e[+-]?\d+)?)(\w*)$", re.IGNORECASE)


def _with_a_step(analysis: str) -> str:
    """'tran 5m' and 'tran 0 5m' are how another simulator writes it: ngspice wants the step first."""
    match = _TRAN.match(analysis.strip())
    stop = (match.group(1) or match.group(2)) if match else ""
    size = _SIZE.match(stop)
    if size is None or float(size.group(1)) == 0:
        return analysis
    return f"tran {float(size.group(1)) / 1000:.6g}{size.group(2)} {stop}{match.group(3) or ''}"


def simulate(
    arguments: dict,
    workdir: str,
    cancel_event = None,
) -> dict:
    workdir = os.path.realpath(workdir)
    program, reads = programs.need("ngspice", "ngspice")
    analyses = _strings(arguments.get("analyses"), "analyses", _ANALYSIS, 8)
    analyses = [_with_a_step(a) for a in analyses]
    if not analyses:
        raise EngineeringError(f"analyses is missing: one or more of {', '.join(_KINDS)}")
    signals = _strings(arguments.get("signals"), "signals", _EXPRESSION, 12)
    # In ac each signal comes in dB and degrees by itself: vdb(out) and vp(out) are v(out).
    signals = list(dict.fromkeys(_IN_DB.sub(r"\1(", s) for s in signals))
    if not signals and any(a.split()[0].lower() in ("ac", "dc", "tran") for a in analyses):
        raise EngineeringError("signals is missing: what to look at, e.g. ['v(out)']")
    measures = _strings(arguments.get("measures"), "measures", _MEASURE, 20)
    # vdb(v(out)) is vdb(out).
    measures = [
        re.sub(r"\bv(db|m|p|r|i)\(v\(([^()]+)\)\)", r"v\1(\2)", m, flags = re.I) for m in measures
    ]
    at = arguments.get("at") or []
    plain = all(
        isinstance(f, (int, float)) and not isinstance(f, bool) and f > 0 for f in at or [1]
    )
    if not isinstance(at, list) or len(at) > 12 or not plain:
        raise EngineeringError("at is a list of at most 12 frequencies in Hz")
    expected = arguments.get("expected") or {}
    if not isinstance(expected, dict):
        raise EngineeringError("expected is an object: figure name and number")

    directory = programs.folder(workdir, AREA, arguments.get("name"), "the circuit")
    saved = directory / "circuit.cir"
    given = arguments.get("netlist")
    notes: list[str] = []
    if isinstance(given, str) and given.strip():
        if len(given) > 500_000:
            raise EngineeringError("the netlist is too long")
        netlist, left_out = clean_netlist(given, workdir, directory)
        if left_out:
            notes.append(f"Left out of the netlist, Ganjalf writes them: {'; '.join(left_out[:6])}")
        programs.write(saved, netlist)
    elif (kept := programs.read_text(saved)) is not None:
        netlist, _ = clean_netlist(kept, workdir, directory)
    else:
        raise EngineeringError("there is no saved circuit of this name: give the netlist")

    programs.remove(directory, "a*_*.txt", "plot.png", "data.csv")
    programs.write(directory / "run.cir", deck(netlist, analyses, signals, measures))

    def run(file: str) -> tuple[int, str]:
        # -n: no start-up file of the folder. Started in the circuit's folder, where .include looks.
        shell = 'cd "$1" && exec "$2" -n -b "$3"'
        return programs.run(
            ["/bin/sh", "-c", shell, "sh", str(directory), program, file],
            workdir,
            app = "engineering",
            read_only = reads,
            seconds = SECONDS,
            cancel_event = cancel_event,
        )

    code, output = run("run.cir")
    programs.write(directory / "ngspice.log", output)
    answer = _outcome(
        workdir, directory, analyses, signals, measures, expected, code, output, notes, tuple(at)
    )
    if arguments.get("tolerances"):
        _spread(answer, arguments, netlist, signals, directory, run, tuple(at))
    return answer


def _spread(answer: dict, arguments: dict, netlist, signals, directory, run, at) -> None:
    """Adds what the tolerances do. A refusal leaves the nominal result standing, and says so."""
    found = next(
        (r for r in answer["results"] if r["analysis"].split()[0].lower() in ("ac", "tran", "dc")),
        None,
    )
    try:
        if found is None or not found["ok"]:
            raise EngineeringError("tolerances: they need an ac, tran or dc analysis that works")
        answer["tolerances"], files = spread.work(
            arguments,
            netlist,
            found["analysis"],
            signals,
            found["points"],
            directory,
            lambda file: run(file)[1],
            lambda kind, columns: figures(kind, columns, at),
        )
        answer["files"] += [f"{AREA}/{directory.name}/{name}" for name in files]
    except EngineeringError as exc:
        answer["ok"] = False
        answer["tolerances"] = {"error": str(exc)}


def _outcome(
    workdir: str,
    directory: Path,
    analyses: list[str],
    signals: list[str],
    measures: list[str],
    expected: dict,
    code: int,
    output: str,
    notes: list[str],
    at: tuple[float, ...] = (),
) -> dict:
    if "@@0" not in output:
        raise EngineeringError(
            f"ngspice refused the circuit (exit {code}): {output.strip()[-600:]}"
        )
    parts = re.split(r"^@@(\d+|end)\s*$", output, flags = re.MULTILINE)
    said = {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}
    results, plots, numbers, table = [], [], {}, []
    for number, analysis in enumerate(analyses):
        kind = analysis.split()[0].lower()
        text = said.get(str(number), "")
        entry: dict = {"analysis": analysis, "ok": False}
        if kind in ("op", "tf"):
            values = {}
            for line in text.splitlines():
                match = _VALUE.match(line)
                if match:
                    values[match.group(1)] = float(match.group(2))
            values = {k: v for k, v in values.items() if math.isfinite(v)}
            entry["values"] = {k: _rounded(v) for k, v in list(values.items())[:80]}
            entry["ok"] = bool(values)
            numbers.update({f"{kind} {k}": v for k, v in values.items()})
        else:
            shown, missing = [], []
            wanted = [(0, "onoise_spectrum")] if kind == "noise" else _part_of(kind, signals)
            for index, signal in wanted:
                columns = _columns(directory / f"a{number}_{index}.txt")
                if columns is None or len(columns) < 2:
                    missing.append(signal)
                    continue
                shown.append((signal, columns))
                found = figures(kind, columns, at)
                entry.setdefault("figures", {})[signal] = {k: _rounded(v) for k, v in found.items()}
                numbers.update({f"{kind} {signal} {k}": v for k, v in found.items()})
                table.append((analysis, signal, columns))
            if missing:
                entry["missing"] = missing
            entry["ok"] = bool(shown) and not missing
            if shown:
                entry["points"] = len(shown[0][1][0])
                plots.append({"kind": kind, "analysis": analysis, "signals": shown})
        found = {}
        for measure in (m for m in measures if m.split()[0].lower() == kind):
            name = measure.split()[1].lower() if len(measure.split()) > 1 else ""
            for line in text.splitlines():
                match = _VALUE.match(line)
                if match and match.group(1).lower() == name:
                    found[name] = float(match.group(2))
        if found:
            entry["measures"] = {k: _rounded(v) for k, v in found.items()}
            numbers.update(found)
        results.append(entry)

    unmet = [m for m in measures if len(m.split()) < 2 or m.split()[1].lower() not in numbers]
    complaints = _said(output)
    ok = code == 0 and "end" in said and all(r["ok"] for r in results) and not unmet
    place = f"{AREA}/{directory.name}/"
    answer: dict = {"ok": ok, "results": results}
    if unmet:
        answer["measures_without_a_result"] = unmet
    if complaints:
        answer["ngspice_said"] = complaints
    if expected:
        answer["compared_with_expected"] = _compare(expected, numbers)
    if notes:
        answer["notes"] = notes
    files = [place + "circuit.cir", place + "ngspice.log"]
    if table:
        with programs.create(directory / "data.csv") as handle:
            writer = csv.writer(handle)
            writer.writerow(["analysis", "signal", "x", "value", "phase_degrees"])
            for analysis, signal, columns in table:
                for row in zip(*columns[:3]):
                    writer.writerow([analysis, signal, *row])
        files.append(place + "data.csv")
    if plots:
        draw(directory / "plot.png", directory.name, plots)
        files.append(place + "plot.png")
        answer["plot"] = place + "plot.png"
    answer["files"] = files
    programs.remove(directory, "a*_*.txt")
    if any("out of range for db" in line for line in complaints):
        answer.setdefault("notes", []).append(
            "A signal is zero in the ac analysis: the source needs 'ac 1' in its line."
        )
    if ok:
        answer["next"] = (
            "Compare these numbers with the hand calculation and say where they differ and why. The "
            "simulation uses ideal parts unless the netlist models them: say so."
        )
    else:
        answer["next"] = (
            "Not everything was simulated. Correct the netlist or the request and run it again; do "
            "not give numbers for what is missing."
        )
    return answer


def _compare(expected: dict, numbers: dict[str, float]) -> dict:
    out: dict = {}
    names = {" ".join(k.lower().split()): v for k, v in numbers.items()}
    for key, value in list(expected.items())[:40]:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            out[key] = "not a number"
            continue
        found = names.get(" ".join(str(key).lower().split()))
        if found is None:
            out[key] = f"no such figure; there are: {', '.join(list(numbers)[:30])}"
        else:
            entry = {"expected": value, "simulated": _rounded(found)}
            if value:
                entry["difference_percent"] = round(100 * (found - value) / abs(value), 3)
            out[key] = entry
    return out
