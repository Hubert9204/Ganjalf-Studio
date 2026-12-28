# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the whole folder of a chat or project as one ZIP, made while it is sent.

Nothing is written on the server's disk and the first bytes leave at once, so a large folder does not run into the
time a tunnel waits for an answer. What an agent runs works in the same folder: every file is opened without
following links and checked by its descriptor, so a link planted there cannot carry a file of the computer out.
What was left out is listed inside the archive, never dropped in silence.
"""

from __future__ import annotations

import os
import time
import zipfile
from typing import Iterator

from core.project_files import _SKIP_DIRS, TOOL_TEMP_DIRNAME, _hidden_name

MOST_FILES = 50_000
_CHUNK = 256 * 1024
LEFT_OUT = "LEFT-OUT.txt"
# Already compressed: again only costs time.
_STORED = (
    ".zip .gz .7z .xz .zst .png .jpg .jpeg .webp .gif .mp3 .ogg .m4a .mp4 .mkv .webm .mov .docx .xlsx .pptx .3mf "
    ".gguf .safetensors"
).split()


class _Sink:
    """What zipfile writes to, emptied after every step."""

    def __init__(self) -> None:
        self.parts: list[bytes] = []

    def write(self, data) -> int:
        self.parts.append(bytes(data))
        return len(data)

    def flush(self) -> None:
        pass

    def take(self) -> bytes:
        taken, self.parts = b"".join(self.parts), []
        return taken


def _files(root: str, skip_names: frozenset, left: list[str]) -> Iterator[str]:
    """Paths relative to ``root``, with "/". Folders of the tools themselves are not the user's work."""
    for base, dirs, names in os.walk(root, followlinks = False):
        inside = os.path.relpath(base, root)
        at = "" if inside == "." else inside.replace(os.sep, "/") + "/"
        kept = []
        for name in sorted(dirs):
            if name == ".git" or (not at and name == TOOL_TEMP_DIRNAME):
                continue
            if os.path.islink(os.path.join(base, name)):
                left.append(f"{at}{name}: a link")
            elif name in _SKIP_DIRS or os.path.isfile(os.path.join(base, name, "pyvenv.cfg")):
                left.append(
                    f"{at}{name}/: installed packages or caches, made again by the programs that use them"
                )
            elif not _hidden_name(name):
                kept.append(name)
        dirs[:] = kept
        for name in sorted(names):
            if (not at and name in skip_names) or _hidden_name(name):
                continue
            yield at + name


def stream(root: str, skip_names: frozenset = frozenset()) -> Iterator[bytes]:
    from core.library import _open_regular

    root = os.path.realpath(root)
    left: list[str] = []
    sink = _Sink()
    done = 0
    # Without a seek the sizes follow each file's bytes, which every unzipper reads.
    with zipfile.ZipFile(sink, "w", zipfile.ZIP_DEFLATED, allowZip64 = True) as out:  # type: ignore[arg-type]
        for name in _files(root, skip_names, left):
            if done >= MOST_FILES:
                left.append(f"everything after the first {MOST_FILES} files")
                break
            try:
                opened = _open_regular(os.path.join(root, *name.split("/")))
            except LookupError:
                left.append(f"{name}: a link, or not readable")
                continue
            with opened:
                when = time.localtime(max(os.fstat(opened.fileno()).st_mtime, 315_619_200))
                info = zipfile.ZipInfo(name, when[:6])
                stored = os.path.splitext(name)[1].lower() in _STORED
                info.compress_type = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                with out.open(info, "w", force_zip64 = True) as entry:
                    while chunk := opened.read(_CHUNK):
                        entry.write(chunk)
                        if ready := sink.take():
                            yield ready
            done += 1
            if ready := sink.take():
                yield ready
        if left:
            out.writestr(LEFT_OUT, "Not in this archive:\n\n" + "\n".join(left) + "\n")
    yield sink.take()
