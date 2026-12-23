# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: the sample files a new game starts from, which edit_file may replace whole.

``runner.new`` writes down what each one was; the first change of any kind makes it the author's own.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Optional

NOTE = os.path.join(".ganjalf", "kit.json")
_LARGEST = 1 << 20


def untouched(target: str, workdir: Optional[str]) -> Optional[bytes]:
    """The bytes of ``target`` when it is a game's sample still as it was copied, else None."""
    if workdir is None or os.path.islink(target):
        return None
    root = os.path.realpath(workdir)
    full = os.path.realpath(target)
    folder = os.path.dirname(full)
    while folder == root or folder.startswith(root + os.sep):
        note = os.path.join(folder, NOTE)
        if os.path.isfile(note) and not os.path.islink(note):
            break
        parent = os.path.dirname(folder)
        if parent == folder:
            return None
        folder = parent
    else:
        return None
    try:
        if os.path.getsize(full) > _LARGEST or os.path.getsize(note) > _LARGEST:
            return None
        with open(note, encoding = "utf-8") as handle:
            samples = json.load(handle).get("samples")
        with open(full, "rb") as handle:
            data = handle.read()
    except (OSError, ValueError, AttributeError):
        return None
    name = os.path.relpath(full, folder).replace(os.sep, "/")
    if not isinstance(samples, dict) or samples.get(name) != hashlib.sha256(data).hexdigest():
        return None
    return data
