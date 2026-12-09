# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a project in a few lines, for who has to plan or search in it before reading it. The same
size for ten files and for ten thousand: the more there is, the more each line stands for.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import Counter

logger = logging.getLogger(__name__)

MAX_CHARS = 2600
MAX_FOLDERS = 24
MAX_NAMES = 40
FRESH_SECONDS = 20.0
MAX_SECONDS = 4.0
# What says how a project is built and where it starts.
_TELLING = re.compile(
    r"^(readme(\..*)?|agents\.md|claude\.md|package\.json|pyproject\.toml|setup\.py|requirements.*\.txt|"
    r"cargo\.toml|go\.mod|pom\.xml|build\.gradle(\.kts)?|cmakelists\.txt|makefile|dockerfile|"
    r"docker-compose\.ya?ml|composer\.json|gemfile|main\.\w+|index\.(html|[jt]sx?)|app\.\w+|"
    r"manage\.py|server\.\w+|cli\.py|__main__\.py|lib\.rs|program\.cs)$",
    re.I,
)
_cache: dict[str, tuple[float, str]] = {}
_lock = threading.Lock()


def outline(workdir: str) -> str:
    """The project's languages, its folders with how much is in them and the files to start with; "" for
    an empty folder."""
    root = os.path.realpath(workdir)
    with _lock:
        at, text = _cache.get(root, (0.0, ""))
        if at and time.monotonic() - at < FRESH_SECONDS:
            return text
    text = _build(root)
    with _lock:
        if len(_cache) > 64:
            _cache.clear()
        _cache[root] = (time.monotonic(), text)
    return text


def _build(root: str) -> str:
    from core.inference.agent_tools import SCAN_MAX_FILES, _walk

    files: list[str] = []
    started, whole = time.monotonic(), True
    for path in _walk(root, include_skipped = False):
        files.append(os.path.relpath(path, root).replace(os.sep, "/"))
        if len(files) % 500 == 0 and time.monotonic() - started > MAX_SECONDS:
            whole = False
            break
    if not files:
        return ""
    whole = whole and len(files) < SCAN_MAX_FILES
    kinds = Counter(os.path.splitext(name)[1].lower() or "(none)" for name in files)
    head = (
        f"The project has {len(files)}{'' if whole else ' or more'} files: "
        + ", ".join(f"{count} {kind}" for kind, count in kinds.most_common(6))
        + "."
    )
    lines = [head]
    if len(files) <= MAX_NAMES:
        lines.append("Files: " + ", ".join(files))
    else:
        for folder, count in _folders(files):
            lines.append(f"- {folder}/ {count} files")
        telling = sorted(
            (name for name in files if _TELLING.match(name.rpartition("/")[2])),
            key = lambda name: (name.count("/"), name),
        )
        if telling:
            lines.append("Start with: " + ", ".join(telling[:20]))
    try:
        from . import project_checks

        if commands := project_checks.detect(root):
            lines.append("Its tests: " + "; ".join(commands))
    except Exception:  # noqa: BLE001 -- the rest of the outline is still right
        logger.debug("no test command found for the outline", exc_info = True)
    text = ""
    for line in lines:
        if len(text) + len(line) > MAX_CHARS:
            text += line[: max(0, MAX_CHARS - len(text))] + " ..."
            break
        text += line + "\n"
    return text.strip()


def _folders(files: list[str]) -> list[tuple[str, int]]:
    """The folders that share the files out best: a big one is opened up as long as there is room."""
    below: Counter = Counter()
    children: dict[str, set[str]] = {}
    for name in files:
        parts = name.split("/")[:-1]
        for depth in range(1, len(parts) + 1):
            folder = "/".join(parts[:depth])
            below[folder] += 1
            children.setdefault("/".join(parts[: depth - 1]), set()).add(folder)
    shown = set(children.get("", ()))
    while len(shown) < MAX_FOLDERS:
        biggest = max(
            (f for f in shown if children.get(f) and not children[f] <= shown),
            key = lambda folder: below[folder],
            default = None,
        )
        if biggest is None or below[biggest] < max(12, len(files) // 20):
            break
        shown |= children[biggest]
    if len(shown) > MAX_FOLDERS:
        shown = set(sorted(shown, key = lambda folder: -below[folder])[:MAX_FOLDERS])
    return [(folder, below[folder]) for folder in sorted(shown)]
