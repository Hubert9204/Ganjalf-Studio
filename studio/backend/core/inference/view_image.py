# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
import json
import os
import stat
import tempfile

from .mcp_images import SENTINEL, _png_data_url

MAX_FILE_BYTES = 12 * 1024 * 1024

VIEW_IMAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "view_image",
        "description": (
            "Open an existing image in this conversation's working directory and see its pixels. "
            "Use this to inspect screenshots, plots, or other images, including files you created "
            "with Python or terminal, and the pages of a PDF there, one at a time: it says how many they are. "
            "Accepts a relative path or an absolute path inside the "
            "working directory. Files outside it are not accessible, even with Full access."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the image or PDF file"},
                "page": {"type": "integer", "description": "PDF only: which page, from 1"},
            },
            "required": ["path"],
        },
    },
}


def _strip_habit_prefix(path: str, root: str) -> str:
    # python's shim saves /mnt/data/x.png as ./x.png (edit_file resolves it the same way).
    from .tools import _MISSING_PATH_PREFIXES

    # Not gated on isabs: Windows treats drive-less /mnt/data as relative; commonpath can raise.
    try:
        if os.path.isabs(path) and os.path.commonpath([root, os.path.realpath(path)]) == root:
            return path
    except ValueError:
        pass
    for prefix in _MISSING_PATH_PREFIXES:
        if path == prefix or path.startswith(prefix + "/"):
            return path[len(prefix) :].lstrip("/") or "."
    return path


def _pdf_page(raw: bytes, page) -> str:
    """Ganjalf: a report could be made here but not looked at without leave for two programs that draw and count it.
    Drawn where an attached document's pages are, by a process of its own with little memory and time."""
    from core.rag import page_drawing

    try:
        number = 1 if page is None else int(page)
    except (TypeError, ValueError):
        return "Error: 'page' must be a number, from 1."
    with tempfile.TemporaryDirectory(prefix = "ganjalf-page-") as folder:
        # The bytes already checked, not the path again: a program of the chat could have changed what is there.
        copy = os.path.join(folder, "page.pdf")
        with open(copy, "wb") as handle:
            handle.write(raw)
        count = page_drawing.draw(copy, 0).get("pages")
        if not count:
            return "Error: this PDF could not be opened: it is damaged, or needs a password."
        pages = f"{count} page{'' if count == 1 else 's'}"
        if not 1 <= number <= count:
            return f"Error: this PDF has {pages}: there is no page {number}."
        picture = page_drawing.draw(copy, number).get("picture")
    if not picture:
        return f"Error: page {number} of {count} is too heavy to be drawn."
    return (
        f"Opened page {number} of a PDF of {pages}.\n"
        + SENTINEL
        + json.dumps([{"data": picture, "mimeType": "image/png"}])
    )


def view_image(
    path,
    workdir: str,
    cancel_event = None,
    page = None,
) -> str:
    if not isinstance(path, str) or not path.strip():
        return "Error: 'path' must be a non-empty string."
    if cancel_event is not None and cancel_event.is_set():
        return "Error: image viewing was cancelled."
    root = os.path.realpath(workdir)
    try:
        path = _strip_habit_prefix(path, root)
        target = os.path.realpath(os.path.join(root, path))
        if os.path.commonpath([root, target]) != root:
            return "Error: image is outside this conversation's working directory."
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        flags |= getattr(os, "O_BINARY", 0)
        if os.open in os.supports_dir_fd:
            # Walk the resolved path from an open root: swapping a parent for a symlink must not escape it.
            directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                parts = os.path.relpath(target, root).split(os.sep)
                for part in parts[:-1]:
                    child = os.open(
                        part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd = directory
                    )
                    os.close(directory)
                    directory = child
                handle = os.open(parts[-1], flags, dir_fd = directory)
            finally:
                os.close(directory)
        else:
            handle = os.open(target, flags)
        try:
            source = os.fdopen(handle, "rb")
        except BaseException:
            os.close(handle)
            raise
        with source:
            info = os.fstat(source.fileno())
            checked_path = os.path.realpath(target)
            checked = os.stat(checked_path)
            if (
                os.path.commonpath([root, checked_path]) != root
                or not stat.S_ISREG(info.st_mode)
                or (info.st_dev, info.st_ino) != (checked.st_dev, checked.st_ino)
            ):
                return "Error: image must be a regular file inside this conversation's working directory."
            if info.st_size > MAX_FILE_BYTES:
                return "Error: image exceeds the 12 MiB file limit."
            raw = source.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            return "Error: image exceeds the 12 MiB file limit."
    except (OSError, ValueError):
        return "Error: could not read the image file inside this conversation's working directory."
    if cancel_event is not None and cancel_event.is_set():
        return "Error: image viewing was cancelled."
    if raw.startswith(b"%PDF"):
        return _pdf_page(raw, page)
    url = _png_data_url(base64.b64encode(raw).decode("ascii"))
    if url is None:
        return "Error: file is not a supported image or exceeds the 40 megapixel limit."
    return (
        "Opened image."
        + "\n"
        + SENTINEL
        + json.dumps([{"data": url.split(",", 1)[1], "mimeType": "image/png"}])
    )
