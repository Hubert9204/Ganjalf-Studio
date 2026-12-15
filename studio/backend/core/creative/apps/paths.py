# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: every path a creative app is asked to touch, checked before the app sees it.

* Writes go inside the project, never in its originals (core/creative/protect.py).
* Reads may also come from a folder outside the project that the user granted to this app
  (storage/creative_db.py ``outsideProject``); that folder is then mounted read-only for the launch.
* Nothing else outside the project: an app is never asked to write there. A grant only ever lets it
  read, so no destructive operation outside the project can happen through an app.
"""

from __future__ import annotations

import os
from typing import Iterable, Optional

from .. import protect
from .contract import CapabilityError


class PathError(CapabilityError):
    """A path an app may not be given."""


def _within(path: str, root: str) -> bool:
    root = root.rstrip("\\/") or root
    return path == root or path.startswith(root + os.sep)


def granted_folders(app: str) -> tuple[str, ...]:
    from storage import creative_db
    return tuple(
        os.path.realpath(path)
        for path in creative_db.grants(app).get("outsideProject", [])
        if isinstance(path, str) and os.path.isabs(path) and os.path.isdir(path)
    )


def resolve(
    workdir: str,
    given: str,
    *,
    write: bool,
    app: str,
    suffixes: Optional[Iterable[str]] = None,
    must_exist: bool = False,
) -> str:
    """The absolute path ``given`` stands for, or PathError. Relative paths are the project's."""
    if not isinstance(given, str) or not given.strip() or "\x00" in given:
        raise PathError("a path is missing")
    root = os.path.realpath(workdir)
    raw = given.strip().replace("\\", "/") if os.sep == "/" else given.strip()
    full = os.path.realpath(raw if os.path.isabs(raw) else os.path.join(root, raw))
    if suffixes is not None and not full.lower().endswith(tuple(s.lower() for s in suffixes)):
        raise PathError(f"{given} is not a {' or '.join(suffixes)} file")
    if _within(full, root):
        if write:
            refused = protect.refusal(full)
            if refused:
                raise PathError(refused.removeprefix("Error: not written. "))
    else:
        if write:
            raise PathError(f"{given} is outside the project; an app only ever writes inside it")
        if not any(_within(full, folder) for folder in granted_folders(app)):
            raise PathError(
                f"{given} is outside the project, in a folder not granted to {app}; the user can grant "
                "a folder for reading in Creative Studio's app settings"
            )
    if must_exist and not os.path.exists(full):
        raise PathError(f"{given} does not exist")
    return full


def project_relative(workdir: str, full: str) -> str:
    root = os.path.realpath(workdir)
    return os.path.relpath(full, root).replace(os.sep, "/") if _within(full, root) else full
