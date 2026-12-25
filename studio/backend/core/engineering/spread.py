# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: what the tolerances of the parts do to a circuit: Monte Carlo, worst case, sensitivity.

Every case is a run of ngspice of its own, all in one process (``alter``, then the analysis again), and
each is read with the same figures as the nominal circuit.
"""

from __future__ import annotations

import csv
import itertools
import math
import random
import re
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from .programs import EngineeringError

SEED = 1
_MOST_ROWS = 2_000_000
_MOST_CORNERS = 10
_STEP = 0.01
_SCALE = {"t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "n": 1e-9}
_SCALE |= {"p": 1e-12, "f": 1e-15}
_NUMBER = re.compile(
    r"^([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)(meg|[tgkmuµnpf])?[a-zµω]*$", re.IGNORECASE
)

ARGUMENTS = {
    "tolerances": {
        "type": "object",
        "additionalProperties": {"type": "number"},
        "description": (
            'optional, percent for each R, C or L, e.g. {"R1": 1, "C1": 5}: the first ac, tran or dc analysis '
            "is also run with the parts spread (Monte Carlo), at every worst case, and moving one part at a "
            "time (sensitivity). Do not write a loop of your own for this"
        ),
    },
    "runs": {"type": "integer", "description": "Monte Carlo runs, 1000 if left out, at most 5000"},
    "distribution": {
        "type": "string",
        "enum": ["uniform", "normal"],
        "description": "uniform in the tolerance (default), or normal with the tolerance at 3 sigma",
    },
    "limits": {
        "type": "object",
        "additionalProperties": {"type": "array", "items": {"type": ["number", "null"]}},
        "description": (
            "with tolerances: a figure and its least and greatest accepted value, null for none, e.g. "
            '{"ac v(out) f_3db_hz": [9500, 10500], "ac v(out) db_at_100000_hz": [null, -38]}; the percent '
            "of circuits inside comes back"
        ),
    },
}


def number(text: str) -> Optional[float]:
    match = _NUMBER.match(text)
    return float(match.group(1)) * _SCALE.get((match.group(2) or "").lower(), 1) if match else None


def parts(netlist: str, tolerances: Any) -> dict[str, tuple[float, float]]:
    """{name: (nominal value, tolerance as a fraction)}"""
    if not isinstance(tolerances, dict) or not tolerances or len(tolerances) > 40:
        raise EngineeringError('tolerances is an object, a part and its percent: {"R1": 1}')
    lines = {w[0].lower(): w for w in (l.split() for l in netlist.splitlines()) if len(w) > 3}
    found = {}
    for name, percent in tolerances.items():
        name = str(name).strip().lower()
        words = lines.get(name)
        if not re.fullmatch(r"[rcl]\w*", name) or words is None:
            raise EngineeringError(f"tolerances: {name[:40]} is not an R, C or L of the netlist")
        value = number(words[3])
        if not value:
            raise EngineeringError(
                f"tolerances: {name} needs a plain value in the netlist, like 4.7k"
            )
        if (
            isinstance(percent, bool)
            or not isinstance(percent, (int, float))
            or not 0 < percent < 100
        ):
            raise EngineeringError(f"tolerances: {name} needs a percent between 0 and 100")
        found[name] = (value, percent / 100)
    return found


def cases(
    given: dict[str, tuple[float, float]], runs: int, distribution: str
) -> list[tuple[str, dict]]:
    """The nominal circuit first, then the kinds in this order: random, corner, one."""
    chance = random.Random(SEED)

    def draw() -> float:
        if distribution == "normal":
            while abs(value := chance.gauss(0, 1 / 3)) > 1:
                pass
            return value
        return chance.uniform(-1, 1)

    names = list(given)
    out: list[tuple[str, dict]] = [("nominal", dict.fromkeys(names, 0.0))]
    out += [("random", {n: draw() * given[n][1] for n in names}) for _ in range(runs)]
    if len(names) <= _MOST_CORNERS:
        for signs in itertools.product((-1, 1), repeat = len(names)):
            out.append(("corner", {n: s * given[n][1] for n, s in zip(names, signs)}))
    out += [("one", {n: _STEP if n == moved else 0.0 for n in names}) for moved in names]
    return out


def deck(netlist: str, analysis: str, signals: list[str], given: dict, todo: list) -> str:
    kind = analysis.split()[0].lower()
    what = " ".join(f"db({s}) cph({s})" if kind == "ac" else s.replace(" ", "") for s in signals)
    out = ["* Written by Ganjalf", netlist.rstrip("\n"), ".control"]
    out += ["set wr_singlescale", "set units=degrees", "set numdgt=9", "set appendwrite"]
    for _, moved in todo:
        out += [f"alter {n} = {given[n][0] * (1 + share):.9g}" for n, share in moved.items()]
        out += [analysis, f"wrdata spread.txt {what}", "destroy all"]
    return "\n".join([*out, "echo @@end", ".endc", ".end", ""])


def _runs(path: Path) -> Iterator[list[list[float]]]:
    """The rows of each case: the sweep starts again where the next one begins."""
    rows: list[list[float]] = []
    with open(path, encoding = "utf-8", errors = "replace") as handle:
        for line in handle:
            row = [float(cell) for cell in line.split()]
            if rows and row[0] <= rows[-1][0]:
                yield rows
                rows = []
            rows.append(row)
    if rows:
        yield rows


def _rounded(value: float) -> float:
    return float(f"{value:.6g}")


def _statistics(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    mean = math.fsum(values) / len(values)
    spread = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / max(1, len(values) - 1))
    at = lambda share: ordered[round(share * (len(ordered) - 1))]  # noqa: E731
    found = {"mean": mean, "std": spread, "min": ordered[0], "p5": at(0.05), "p95": at(0.95)}
    return {k: _rounded(v) for k, v in (found | {"max": ordered[-1]}).items()}


def _limits(limits: Any, names: list[str]) -> dict[str, tuple[float, float]]:
    if limits is None:
        return {}
    known = {" ".join(n.lower().split()): n for n in names}
    out = {}
    for key, pair in limits.items() if isinstance(limits, dict) else [("limits", None)]:
        name = known.get(" ".join(str(key).lower().split()))
        if name is None:
            raise EngineeringError(
                f"limits: no figure {str(key)[:80]!r}; there are: {', '.join(names)}"
            )
        plain = lambda v: v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))  # noqa: E731
        if not isinstance(pair, list) or len(pair) != 2 or not all(map(plain, pair)):
            raise EngineeringError("limits: give [least, greatest], null for none")
        least, most = pair
        out[name] = (-math.inf if least is None else least, math.inf if most is None else most)
    return out


def work(
    arguments: dict,
    netlist: str,
    analysis: str,
    signals: list[str],
    points: int,
    directory: Path,
    run: Callable[[str], str],
    figures: Callable[[str, list[list[float]]], dict[str, float]],
) -> tuple[dict, list[str]]:
    """The answer, and the files written. ``run`` starts ngspice on a file of the folder."""
    given = parts(netlist, arguments.get("tolerances"))
    runs = arguments.get("runs") or 1000
    if isinstance(runs, bool) or not isinstance(runs, int) or not 10 <= runs <= 5000:
        raise EngineeringError("runs is a whole number from 10 to 5000")
    distribution = arguments.get("distribution") or "uniform"
    if distribution not in ("uniform", "normal"):
        raise EngineeringError("distribution is uniform or normal")
    kind = analysis.split()[0].lower()
    signals = [s for s in signals if kind != "ac" or "@" not in s][:4]
    todo = cases(given, runs, distribution)
    if points * len(todo) * len(signals) > _MOST_ROWS:
        raise EngineeringError(
            f"tolerances: {points} points for {len(todo)} circuits are too many. Use fewer points in "
            f"{analysis!r} (ac dec 50, a longer tran step), or fewer runs"
        )
    data = directory / "spread.txt"
    data.unlink(missing_ok = True)
    (directory / "spread.cir").write_text(
        deck(netlist, analysis, signals, given, todo), encoding = "utf-8"
    )
    try:
        said = run("spread.cir")
        read = []
        if data.is_file() and not data.is_symlink():
            for rows in _runs(data):
                columns = [list(c) for c in zip(*rows)]
                wide = 2 if kind == "ac" else 1
                read.append(
                    {
                        f"{kind} {signal} {name}": value
                        for i, signal in enumerate(signals)
                        for name, value in figures(
                            kind, [columns[0], *columns[1 + i * wide : 1 + (i + 1) * wide]]
                        ).items()
                    }
                )
    finally:
        data.unlink(missing_ok = True)
    if len(read) != len(todo):
        raise EngineeringError(
            f"tolerances: {len(read)} circuits of {len(todo)} were simulated, so none is counted: {said.strip()[-400:]}"
        )

    names = [n for n in read[0] if all(n in r and math.isfinite(r[n]) for r in read)]
    limits = _limits(arguments.get("limits"), names)
    of = {
        k: [r for (what, _), r in zip(todo, read) if what == k] for k in ("random", "corner", "one")
    }
    moved = {k: [m for what, m in todo if what == k] for k in ("random", "corner")}
    answer: dict = {
        "runs": runs,
        "distribution": "uniform in the tolerance"
        if distribution == "uniform"
        else "normal, tolerance at 3 sigma",
        "seed": SEED,
        "figures": {
            n: {"nominal": _rounded(read[0][n]), **_statistics([r[n] for r in of["random"]])}
            for n in names
        },
        "sensitivity_to_1_percent_more": {
            n: {
                part.upper(): _rounded(
                    r[n] - read[0][n]
                    if "db" in n.rsplit(" ", 1)[-1].split("_") and "3db" not in n or not read[0][n]
                    else 100 * (r[n] / read[0][n] - 1)
                )
                for part, r in zip(given, of["one"])
            }
            for n in names
        },
        "sensitivity_unit": "dB for figures in dB, percent for the others",
    }
    if of["corner"]:
        answer["worst_case"] = {}
        for n in names:
            order = sorted(range(len(of["corner"])), key = lambda i: of["corner"][i][n])
            answer["worst_case"][n] = {
                side: {
                    "value": _rounded(of["corner"][i][n]),
                    "parts": " ".join(
                        f"{p.upper()}{'+' if s > 0 else '-'}" for p, s in moved["corner"][i].items()
                    ),
                }
                for side, i in (("min", order[0]), ("max", order[-1]))
            }
    else:
        answer["worst_case"] = f"left out: more than {_MOST_CORNERS} parts"
    if limits:
        inside = {n: [a <= r[n] <= b for r in of["random"]] for n, (a, b) in limits.items()}
        answer["percent_inside_limits"] = {
            n: round(100 * sum(v) / runs, 2) for n, v in inside.items()
        }
        answer["percent_inside_limits"]["all together"] = round(
            100 * sum(all(v) for v in zip(*inside.values())) / runs, 2
        )
    with open(directory / "montecarlo.csv", "w", encoding = "utf-8", newline = "") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", *(p.upper() for p in given), *names])
        for i, (shares, r) in enumerate(zip(moved["random"], of["random"]), 1):
            values = [f"{given[p][0] * (1 + share):.9g}" for p, share in shares.items()]
            writer.writerow([i, *values, *(f"{r[n]:.9g}" for n in names)])
    shown = list(limits) or [n for n in names if n.endswith("f_3db_hz")] or names[:1]
    _draw(directory / "montecarlo.png", shown[:4], [read[0], *of["random"]], limits)
    return answer, ["montecarlo.csv", "montecarlo.png", "spread.cir"]


def _draw(path: Path, names: list[str], read: list[dict], limits: dict) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize = (9, 3.2 * len(names) + 0.4), dpi = 110, layout = "constrained")
    FigureCanvasAgg(figure)
    for axis, name in zip(figure.subplots(len(names), 1, squeeze = False)[:, 0], names):
        axis.hist([r[name] for r in read[1:]], bins = 40, alpha = 0.8)
        axis.axvline(read[0][name], color = "black", linewidth = 1.2, label = "nominal")
        for bound in limits.get(name, ()):
            if math.isfinite(bound):
                axis.axvline(bound, color = "tab:red", linestyle = "--", linewidth = 1.2, label = "limit")
        axis.set_xlabel(name)
        axis.set_ylabel("circuits")
        axis.grid(True, alpha = 0.3)
        handles = dict(zip(*reversed(axis.get_legend_handles_labels())))
        axis.legend(handles.values(), handles.keys(), fontsize = 8)
    figure.savefig(path)
