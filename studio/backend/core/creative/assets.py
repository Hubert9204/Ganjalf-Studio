# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the user's originals, copied into ``assets/source`` and known by their SHA-256.

Importing copies the bytes (never a link, which would leave the original writable under its other name),
marks the copy read-only and records its hash; ``verify`` says which originals are missing, changed or
unknown. A full verify reads every byte again; a quick one trusts files whose size and time are as recorded.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from typing import Iterable, Optional

from . import protect, schema

KINDS = {
    "video": {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpg", ".mpeg", ".mxf", ".gif"},
    "image": {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".psd", ".svg", ".exr"},
    "audio": {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".aif", ".aiff"},
    "font": {".ttf", ".otf", ".woff", ".woff2"},
    "document": {".pdf", ".txt", ".md", ".docx", ".srt", ".vtt"},
}
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]+")
_CHUNK = 1 << 20


class AssetError(ValueError):
    """A file that cannot become an original, in words for the user."""


def kind_of(path: str) -> str:
    suffix = os.path.splitext(path)[1].lower()
    return next((kind for kind, ends in KINDS.items() if suffix in ends), "other")


def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _unique(folder: str, name: str) -> str:
    stem, ext = os.path.splitext(name)
    candidate, n = name, 2
    while os.path.lexists(os.path.join(folder, candidate)):
        candidate, n = f"{stem}-{n}{ext}", n + 1
    return candidate


def _asset_id(doc: dict, name: str) -> str:
    base = re.sub(r"[^A-Za-z0-9_.-]+", "-", os.path.splitext(name)[0]).strip("-.")[:48] or "asset"
    taken = {a.get("id") for a in doc.get("assets", [])}
    candidate, n = base, 2
    while candidate in taken:
        candidate, n = f"{base}-{n}", n + 1
    return candidate


def import_files(
    workdir: str,
    doc: dict,
    paths: Iterable[str],
    *,
    by: str = "user",
) -> list[dict]:
    """Copy each file into assets/source and add it to ``doc['assets']``. Returns the new entries.
    The caller writes creative.json. Refuses a path inside the project's own originals."""
    folder = protect.source_root(workdir)
    os.makedirs(folder, exist_ok = True)
    added = []
    for given in paths:
        path = os.path.abspath(str(given))
        if not os.path.isfile(path):
            raise AssetError(f"{given} is not a file")
        if protect.protected_root_of(path) is not None:
            raise AssetError(f"{given} is already an original of a creative project")
        name = _SAFE_NAME.sub("_", os.path.basename(path)).strip() or "original"
        name = _unique(folder, name)
        target = os.path.join(folder, name)
        # copyfile reads through a link: the copy is a regular file with its own data.
        shutil.copyfile(path, target, follow_symlinks = True)
        st = os.stat(target)
        entry = {
            "id": _asset_id(doc, name),
            "path": f"{protect.SOURCE}/{name}",
            "origin": "source",
            "kind": kind_of(name),
            "sha256": sha256_of(target),
            "bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "added": schema.now(),
            "by": by,
            "imported_from": os.path.basename(path),
        }
        protect.lock_files([target])
        doc.setdefault("assets", []).append(entry)
        added.append(entry)
    return added


def verify(
    workdir: str,
    doc: dict,
    *,
    full: bool = True,
) -> dict:
    """{'ok': [...], 'missing': [...], 'changed': [...], 'unknown': [...], 'problems': [...]} for the originals."""
    report: dict[str, list] = {
        "ok": [],
        "missing": [],
        "changed": [],
        "unknown": [],
        "problems": [],
    }
    known = {}
    for asset in doc.get("assets", []):
        if asset.get("origin") == "source":
            known[str(asset.get("path", "")).replace("\\", "/")] = asset
    for rel, asset in known.items():
        full_path = os.path.join(workdir, *rel.split("/"))
        if not os.path.isfile(full_path):
            report["missing"].append(rel)
            continue
        st = os.stat(full_path)
        same_stat = st.st_size == asset.get("bytes") and st.st_mtime_ns == asset.get("mtime_ns")
        if not full and same_stat:
            report["ok"].append(rel)
            continue
        if sha256_of(full_path) == asset.get("sha256"):
            report["ok"].append(rel)
        else:
            report["changed"].append(rel)
    folder = protect.source_root(workdir)
    if os.path.isdir(folder):
        for base, _dirs, files in os.walk(folder):
            for name in files:
                rel = os.path.relpath(os.path.join(base, name), workdir).replace(os.sep, "/")
                if rel not in known:
                    report["unknown"].append(rel)
    report["problems"] = protect.audit(workdir)
    return report


def adopt_unknown(
    workdir: str,
    doc: dict,
    paths: Optional[Iterable[str]] = None,
) -> list[dict]:
    """Record files the user put in assets/source by hand as originals (their hash as they are now)."""
    report = verify(workdir, doc, full = False)
    chosen = set(paths) if paths is not None else set(report["unknown"])
    added = []
    for rel in report["unknown"]:
        if rel not in chosen:
            continue
        full_path = os.path.join(workdir, *rel.split("/"))
        st = os.stat(full_path)
        entry = {
            "id": _asset_id(doc, os.path.basename(rel)),
            "path": rel,
            "origin": "source",
            "kind": kind_of(rel),
            "sha256": sha256_of(full_path),
            "bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "added": schema.now(),
            "by": "user",
        }
        protect.lock_files([full_path])
        doc.setdefault("assets", []).append(entry)
        added.append(entry)
    return added
