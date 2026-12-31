# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a file a studio's tool made can be opened from its card, like python's and terminal's.

A film took forty minutes and the page ended with its path as text: only ``python`` and ``terminal`` offered their
files. A studio's tool names in its answer what it made; what is really there, new since the call began, and of a kind
a person opens is offered. The model never reads the row (``strip_result_for_model``).
"""

from __future__ import annotations

import json
import os
import re
from typing import Callable

# Keep in step with STUDIO_FILE_TOOLS in frontend/src/components/assistant-ui/sandbox-files.ts.
STUDIO_FILE_TOOLS = frozenset(
    {
        "creative_app",
        "creative_suite",
        "creative_cad",
        "creative_generate",
        "generate_music",
        "creative_pipeline",
        "game_studio",
        "engineering",
        "calculate",
        "simulate_circuit",
        "simulate_digital",
        "build_firmware",
        "check_wiring",
        "check_kicad",
    }
)
MOST = 8
_KINDS = (
    "mp4|mov|webm|mkv|gif|wav|mp3|flac|ogg|m4a|png|jpg|jpeg|webp|svg|pdf|docx|pptx|xlsx|csv|zip|html|"
    "step|stp|stl|3mf|dxf|glb|gltf|obj|hex|bin|elf|uf2|vcd|"
    "cpp|ino|kicad_sch|kicad_pcb"
)
_QUOTED = re.compile(rf'"([^"\n]{{1,400}}\.(?:{_KINDS}))"', re.IGNORECASE)
_BARE = re.compile(rf"[^\s\"'`<>|*?()\[\]]{{1,400}}\.(?:{_KINDS})(?![\w/])", re.IGNORECASE)
# What the pipeline makes to look at, not to hand over.
_WORK = ("qc/", "renders/", ".ganjalf/")
# What an ArtCraft app shows of its page after each call (suite._preview). A leaflet of four pages ended with
# fifteen of them on the page, and the PDF somewhere among them.
_PREVIEW = re.compile(r"assets/generated/suite/preview-\d+-\d+\.png")


def _named(text: str) -> list[str]:
    return list(dict.fromkeys([*_QUOTED.findall(text), *_BARE.findall(text)]))


def offered(result: str, workdir: str, since: float) -> list[str]:
    """The files of ``result`` that are in the chat's folder and changed after ``since``, by their name in it."""
    root = os.path.realpath(workdir)
    found: list[str] = []
    for name in _named(result):
        full = os.path.realpath(os.path.join(root, name))
        if os.path.commonpath([root, full]) != root:
            continue
        try:
            stat = os.stat(full)
        except (OSError, ValueError):
            continue
        relative = os.path.relpath(full, root).replace(os.sep, "/")
        # A second of slack: a file system can keep whole seconds.
        new = max(stat.st_mtime, stat.st_ctime) >= since - 1
        if new and os.path.isfile(full) and relative not in found:
            if not relative.startswith(_WORK) and not _PREVIEW.fullmatch(relative):
                found.append(relative)
    delivered = [name for name in found if name.startswith("deliver/")]
    return (delivered or found)[:MOST]


def with_files(result: str, workdir: str, since: float, row: Callable[[str, str], str]) -> str:
    """``result`` with the page's row of files; ``row`` writes one file's, "" when it cannot be downloaded."""
    if not isinstance(result, str) or "\n__" in result:  # another envelope closes it
        return result
    entries: list = []
    for name in offered(result, workdir, since):
        text = row(os.path.join(workdir, name), workdir)
        if text:
            entries += json.loads(text.partition("\n__FILES__:")[2])
    return f"{result}\n__FILES__:{json.dumps(entries)}" if entries else result
