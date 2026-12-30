# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the ``check_kicad`` tool. A KiCad schematic or board of the user, checked by KiCad itself.

KiCad's own rules (ERC on a schematic, DRC on a board, and the board against its schematic), and the files that come out of
it: the sheet as a PDF, the parts, the wires, the Gerbers and the drilling. It works on a copy: the user's files are only
read.
"""

from __future__ import annotations

import csv
import io
import os
import re
import shutil
import zipfile
from pathlib import Path

from . import programs, schematic
from .programs import EngineeringError

AREA = "kicad"
_MOST_FILES, _MOST_BYTES = 200, 100_000_000
_OF_KICAD = (
    ".kicad_sch",
    ".kicad_pcb",
    ".kicad_pro",
    ".kicad_sym",
    ".kicad_mod",
    ".kicad_dru",
    ".kicad_wks",
)
# What a maker of boards needs; the other layers are notes.
_MADE = re.compile(r"(\w+\.Cu|[FB]\.(Mask|Paste|SilkS|Silkscreen)|Edge\.Cuts)")
_TABLES = ("sym-lib-table", "fp-lib-table")

TOOL = {
    "type": "function",
    "function": {
        "name": "check_kicad",
        "description": (
            "Check a KiCad file of the chat with KiCad itself: the electrical rules (ERC) of a .kicad_sch, with its wires, "
            "its parts and a PDF; the design rules (DRC) of a .kicad_pcb, also against its schematic when that is beside "
            "it, and the files to have it made (Gerbers and drilling). The user's files are only read. It says what the "
            "rules say, not that the circuit works: for that, simulate it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file": {"type": "string", "description": "the .kicad_sch or .kicad_pcb, in the chat's folder"},
                "manufacture": {
                    "type": "boolean",
                    "description": "for a .kicad_pcb: also write the Gerbers and the drilling (only if the DRC has no errors)",
                },
            },
            "required": ["file"],
        },
    },
}  # fmt: skip


def available() -> bool:
    return programs.find(schematic.CLI) is not None


def _source(workdir: str, given: object) -> Path:
    root = os.path.realpath(workdir)
    said = str(given or "").strip()
    path = os.path.realpath(os.path.join(root, said))
    if not said or os.path.commonpath([root, path]) != root or not os.path.isfile(path):
        raise EngineeringError(f"there is no file {said!r} in the chat's folder")
    if not path.endswith((".kicad_sch", ".kicad_pcb")):
        raise EngineeringError("file is a .kicad_sch or a .kicad_pcb")
    return Path(path)


def _copy(source: Path, into: Path) -> Path:
    """The project's own files in a folder of ours, sheets and libraries included: never through a link."""
    count = size = 0
    for where, folders, names in os.walk(source.parent):
        folders[:] = [
            f
            for f in folders
            if not f.startswith(".") and f != AREA and not os.path.islink(os.path.join(where, f))
        ]
        for name in names:
            if not name.endswith(_OF_KICAD) and name not in _TABLES:
                continue
            path = Path(where, name)
            text = programs.read_text(path)
            if text is None:
                continue
            count, size = count + 1, size + len(text)
            if count > _MOST_FILES or size > _MOST_BYTES:
                raise EngineeringError(
                    "the project has too many files: put it in a folder of its own"
                )
            folder = into
            for step in path.parent.relative_to(source.parent).parts:
                folder = programs.subfolder(folder, step)
            programs.write(folder / name, text)
    copied = into / source.name
    if not copied.is_file():
        raise EngineeringError(f"{source.name} cannot be read")
    return copied


def _kicad(arguments: list[str], output: Path, source: Path, workdir: str, cancel_event) -> str:
    code, said = schematic._call(
        [*arguments, "-o", str(output), str(source)], workdir, cancel_event
    )
    if code or not output.exists():
        raise EngineeringError(
            f"KiCad could not do it ({' '.join(arguments[:3])}): {said.strip()[-400:]}"
        )
    return said


def simulate(
    arguments: dict,
    workdir: str,
    cancel_event = None,
) -> dict:
    workdir = os.path.realpath(workdir)
    source = _source(workdir, arguments.get("file"))
    programs.need(schematic.CLI, "KiCad")
    there = schematic.version(workdir, cancel_event)
    if there is None:
        raise EngineeringError(
            f"the KiCad on this computer is too old: version {schematic._OLDEST} or newer is needed to check a file"
        )
    kept = programs.folder(workdir, AREA, source.stem, "the check")
    work = programs.subfolder(kept, ".work")
    try:
        copied = _copy(source, work)
        about = _sheet if source.suffix == ".kicad_sch" else _board
        answer = about(copied, kept, workdir, arguments, cancel_event)
    finally:
        shutil.rmtree(work, ignore_errors = True)
    answer["ok"] = not answer["errors"]
    answer["checked_with"] = f"KiCad {there}"
    answer["files"] = [f"{AREA}/{kept.name}/{name}" for name in answer["files"]]
    return answer


def _report(
    answer_of: str, copied: Path, work: Path, workdir: str, more: list[str], cancel_event
) -> tuple[list, list]:
    report = work / "report.json"
    kind = "sch" if answer_of == "erc" else "pcb"
    _kicad(
        [kind, answer_of, "--format", "json", "--severity-all", *more],
        report,
        copied,
        workdir,
        cancel_event,
    )
    return schematic.violations(programs.read_text(report) or "")


def _sheet(copied: Path, kept: Path, workdir: str, arguments: dict, cancel_event) -> dict:
    work = copied.parent
    errors, warnings = _report("erc", copied, work, workdir, [], cancel_event)
    _kicad(["sch", "export", "netlist"], work / "out.net", copied, workdir, cancel_event)
    nets = schematic.netlist(programs.read_text(work / "out.net") or "")
    _kicad(["sch", "export", "pdf"], kept / f"{kept.name}.pdf", copied, workdir, cancel_event)
    _kicad(["sch", "export", "bom"], kept / "parts.csv", copied, workdir, cancel_event)
    parts = list(csv.reader(io.StringIO(programs.read_text(kept / "parts.csv") or "")))
    wires = {
        name: " — ".join(f"{ref}.{pin}" for ref, pin in sorted(pins)) for name, pins in nets.items()
    }
    return {
        "check": "ERC",
        "errors": errors[:20],
        "warnings": warnings[:12],
        "wires": dict(list(wires.items())[:80]),
        "parts": [" | ".join(row[:4]) for row in parts[1:81]],
        "files": [f"{kept.name}.pdf", "parts.csv"],
    }


def _board(copied: Path, kept: Path, workdir: str, arguments: dict, cancel_event) -> dict:
    beside = copied.with_suffix(".kicad_sch").is_file()
    more = ["--schematic-parity"] if beside else []
    errors, warnings = _report("drc", copied, copied.parent, workdir, more, cancel_event)
    answer: dict = {
        "check": "DRC",
        "against_its_schematic": beside,
        "errors": errors[:20],
        "warnings": warnings[:12],
        "files": [],
    }
    if arguments.get("manufacture") and errors:
        answer["not_made"] = "the Gerbers: correct the errors first"
    elif arguments.get("manufacture"):
        answer["files"].append(_gerbers(copied, kept, workdir, cancel_event))
    return answer


def _gerbers(copied: Path, kept: Path, workdir: str, cancel_event) -> str:
    """One archive to send to who makes boards: copper, masks, paste, silkscreen, outline and holes."""
    out = programs.subfolder(copied.parent, "gerbers")
    named = re.findall(r'^\s*\(\d+\s+"([^"]+)"', programs.read_text(copied) or "", re.MULTILINE)
    layers = [name for name in dict.fromkeys(named) if _MADE.fullmatch(name)]
    if "Edge.Cuts" not in layers:
        raise EngineeringError("the board has no outline (Edge.Cuts)")
    # A folder is named with its slash, or KiCad 8 and 9 take it for the beginning of a file's name.
    for what in (["gerbers", "--layers", ",".join(layers)], ["drill"]):
        code, said = schematic._call(
            ["pcb", "export", *what, "-o", f"{out}/", str(copied)], workdir, cancel_event
        )
        if code:
            raise EngineeringError(f"KiCad could not write the {what[0]}: {said.strip()[-400:]}")
    made = {p.name: programs.read_text(p) for p in sorted(out.iterdir())}
    made = {name: text for name, text in made.items() if text}
    if not any(name.endswith(".drl") for name in made) or len(made) <= len(layers):
        raise EngineeringError(f"KiCad left only {', '.join(made) or 'nothing'}")
    name = f"{kept.name}-gerbers.zip"
    with programs.create(kept / name, "wb") as handle:
        with zipfile.ZipFile(handle, "w", zipfile.ZIP_DEFLATED) as archive:
            for one, text in made.items():
                archive.writestr(one, text)
    return name
