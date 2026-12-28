# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: why a document could not be read, as told to whoever added it.

A damaged PDF used to answer "Failed to open file '/home/<owner>/.ganjalf-studio/accounts/<id>/rag/uploads/…'": it
said nothing useful, and told a guest the owner's folders. The log keeps the whole of it."""

from __future__ import annotations

import re

DAMAGED = "The file is damaged, or is not what its name says."
_DAMAGED_TYPES = {"FileDataError", "EmptyFileError", "BadZipFile", "PackageNotFoundError"}
# An absolute path, in Unix or Windows form; not the end of a web address.
_PATH = re.compile(r"(?<![\w:/.\\-])(?:[A-Za-z]:)?(?:[/\\][^\s/\\'\"<>|:]+){2,}")


def reason(
    exc: BaseException,
    stored_path: str | None = None,
    filename: str | None = None,
) -> str:
    if type(exc).__name__ in _DAMAGED_TYPES:
        return DAMAGED
    text = str(exc).strip() or type(exc).__name__
    # The whole path first: a folder of the owner's can hold spaces.
    if stored_path:
        text = text.replace(str(stored_path), filename or re.split(r"[/\\]", str(stored_path))[-1])
    return _PATH.sub(lambda found: re.split(r"[/\\]", found.group())[-1], text)
