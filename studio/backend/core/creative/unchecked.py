# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio: a film put in deliver/ by hand has passed no check, and says so.

The pipeline copies a film there only with its certificate. When a review could not be finished, an agent
copied the draft there itself and told the user that both films were "ready and checked". The copy is not
forbidden (the user may want the draft); what it is, is told to whoever made it, at once.
"""

from __future__ import annotations

import os

FOLDER = "deliver"
FILMS = (".mp4", ".mov", ".webm", ".mkv")


def films(workdir: str) -> dict[str, tuple[int, int, int]]:
    """The films in deliver/, with what changes when one is written or copied over."""
    found = {}
    for folder, _dirs, names in os.walk(os.path.join(workdir, FOLDER)):
        for name in names:
            if name.lower().endswith(FILMS) and not name.startswith("."):
                full = os.path.join(folder, name)
                try:
                    st = os.stat(full, follow_symlinks = False)
                except OSError:
                    continue
                rel = os.path.relpath(full, workdir).replace(os.sep, "/")
                found[rel] = (st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return found


def note(workdir: str, before: dict) -> str:
    """What to say of the films that appeared in deliver/ during a tool the pipeline did not run."""
    now = films(workdir)
    new = [rel for rel, mark in now.items() if before.get(rel) != mark]
    if not new:
        return ""
    from . import assets, layout

    try:
        doc, _, _ = layout.read(workdir)
    except Exception:  # noqa: BLE001 - a broken creative.json has its own message
        return ""
    checked = {
        a.get("sha256")
        for a in doc.get("assets") or []
        if str(a.get("by") or "").startswith("director")
    }
    loose = []
    for rel in sorted(new)[:8]:
        try:
            if assets.sha256_of(os.path.join(workdir, *rel.split("/"))) not in checked:
                loose.append(rel)
        except OSError:
            continue
    if not loose:
        return ""
    return (
        f"[{', '.join(loose)}: put in {FOLDER}/ by hand, it has NOT passed quality control. Do not tell the "
        "user it is checked, approved or final: say that it is a draft and what is missing. To have it "
        "checked and delivered, call creative_pipeline (run, or variant for another format).]"
    )
