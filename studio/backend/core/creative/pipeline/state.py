# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M6: the pipeline's state, kept in creative.json where a person can read it.

Each phase (schema.PHASES) has its entry in ``phases``: status, when it changed, the steps it has done,
the plan it ran (run_plan's id, to resume it), and its history. Nothing about the pipeline lives only in
Ganjalf's database, so the project says where it stands after a restart or on another machine.

The storyboard is the ``scenes`` of creative.json. Its fingerprint is what the user approved: a person
who changes a scene's description, length or order by hand after the approval is asked again. What the
specialists may change after the approval (the picture a scene uses, a title's wording, the voice line)
is listed in the phase's history, so the user sees it in the delivery report.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from typing import Optional

from core.creative import layout, schema

PHASES = schema.PHASES
# What the user approves: the brief and, per scene, what it is.
STRUCTURE_FIELDS = ("id", "title", "description", "duration_seconds", "prompt")
# What the specialists may set after the approval.
PRODUCTION_FIELDS = (
    "asset",
    "start",
    "title_text",
    "title_style",
    "voice_text",
    "voice_asset",
    "volume",
    "voice_volume",
    "card",
    "look",
    "motion",
    "transition",
)
SCENE_FIELDS = STRUCTURE_FIELDS + PRODUCTION_FIELDS + ("status",)
MAX_HISTORY = 60
MUSIC_VOLUME = "approved_music_volume"
MUSIC_FIRST = "first_music"


def now() -> str:
    return schema.now()


def phase(doc: dict, name: str) -> dict:
    """The phase's entry, made when it is missing (a hand-made creative.json)."""
    phases = doc.setdefault("phases", [])
    for entry in phases:
        if entry.get("id") == name:
            return entry
    entry = {"id": name, "status": "pending", "updated": now()}
    phases.append(entry)
    phases.sort(key = lambda e: PHASES.index(e["id"]) if e.get("id") in PHASES else 99)
    return entry


def note(entry: dict, event: str, **detail) -> None:
    history = entry.setdefault("history", [])
    history.append(
        {"at": now(), "event": event, **{k: v for k, v in detail.items() if v is not None}}
    )
    del history[:-MAX_HISTORY]
    entry["updated"] = now()


def set_status(
    entry: dict,
    status: str,
    event: Optional[str] = None,
    **detail,
) -> None:
    if status not in schema.PHASE_STATES:
        raise ValueError(status)
    entry["status"] = status
    note(entry, event or status, **detail)


def fingerprint(doc: dict) -> str:
    """What the user approves: the brief and the structure of each scene, in order."""
    brief = doc.get("brief") or {}
    scenes = [
        {key: scene.get(key) for key in STRUCTURE_FIELDS} for scene in doc.get("scenes") or []
    ]
    data = {
        "brief": {k: brief.get(k) for k in ("goal", "audience", "duration_seconds", "formats")},
        "scenes": scenes,
    }
    music = (doc.get("timeline") or {}).get("music")
    if music is not None:
        # How loud it is belongs to the mix, as a scene's volume does: changed afterwards with creative_scene,
        # the volume that was approved stands in the storyboard's phase.
        approved = next(
            (p.get(MUSIC_VOLUME) for p in doc.get("phases") or [] if p.get("id") == "storyboard"),
            None,
        )
        data["music"] = music if approved is None else {**music, "volume": approved}
    payload = json.dumps(
        data,
        sort_keys = True,
        ensure_ascii = False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def update(
    workdir: str,
    change,
    attempts: int = 5,
    *,
    expected_sha: Optional[str] = None,
):
    """Apply ``change(doc)`` to creative.json and write it, reading again if someone wrote it meanwhile.
    Returns what ``change`` returned."""
    # Read, change and write as one step among Ganjalf's own writers.
    with layout.lock(workdir):
        for attempt in range(attempts):
            doc, sha, _ = layout.read(workdir)
            if expected_sha is not None and sha != expected_sha:
                raise layout.ConflictError(
                    "creative.json changed since it was read; review it again"
                )
            before = copy.deepcopy(doc)
            out = change(doc)
            if doc == before:
                return out
            doc["updated"] = now()
            try:
                layout.write(workdir, doc, expect = sha)
                return out
            except layout.ConflictError:
                if attempt == attempts - 1:
                    raise
                time.sleep(0.05)
        return None


def scene_by_id(doc: dict, scene_id: str) -> Optional[dict]:
    return next((s for s in doc.get("scenes") or [] if s.get("id") == scene_id), None)


def asset_by_id(doc: dict, asset_id: str) -> Optional[dict]:
    return next((a for a in doc.get("assets") or [] if a.get("id") == asset_id), None)
