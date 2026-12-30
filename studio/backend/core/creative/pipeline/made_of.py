# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio: what a delivered film is made of, from the records and not from memory.

SoundCraft had refused a track, the model joined the two sounds with FFmpeg, and an hour later told the user they were
"mixed with SoundCraft". What each picture, voice and piece of music comes from is written when it is made: it is
given back with the film, for the words that go with it.
"""

from __future__ import annotations

import os
from typing import Optional

from .. import assets, layout
from . import state

_NAMES = {"soundcraft": "SoundCraft", "photocraft": "PhotoCraft", "effectcraft": "EffectCraft", "vectorcraft": "VectorCraft"}  # fmt: skip
_SUITE = "assets/generated/suite/"


def _origin(
    doc: dict,
    asset: dict,
    deep: bool = True,
) -> str:
    if asset.get("origin") == "source":
        return "the user's own file"
    generation, processing = asset.get("generation") or {}, asset.get("processing") or {}
    if processing.get("app"):
        said = f"made with {_NAMES.get(processing['app'], processing['app'])}"
        known = {a.get("path"): a for a in doc.get("assets") or []}
        parts = []
        for one in processing.get("inputs") or []:
            path = one.get("path") if isinstance(one, dict) else one
            part = known.get(path)
            parts.append(f"{path} ({_origin(doc, part, False)})" if part and deep else str(path))
        return f"{said} from {', '.join(parts)}" if parts else said
    if generation.get("model"):
        where = "on this computer" if generation.get("route") == "local" else f"by {generation.get('provider') or 'a provider'}"  # fmt: skip
        return f"generated {where} with {generation['model']}"
    if str(asset.get("path") or "").startswith(_SUITE):
        return "saved in the folder of the ArtCraft apps; which one, is not recorded"
    return "no record of how it was made: a program or a command of this chat, and none of the ArtCraft apps"


def _changed(workdir: str, asset: dict) -> bool:
    path = os.path.join(workdir, *str(asset.get("path") or "").split("/"))
    try:
        return bool(asset.get("sha256")) and assets.sha256_of(path) != asset["sha256"]
    except OSError:
        return True


def _still(doc: dict, scene: dict, key: str) -> str:
    """ "The lantern rises in the sky", said of a photo the camera moves over."""
    asset = state.asset_by_id(doc, scene[key]) or {}
    if key != "asset" or asset.get("kind") != "image":
        return ""
    motion = str(scene.get("motion") or "still").replace("_", " ")
    return " (a still picture)" if motion == "still" else f" (a still picture, camera: {motion})"


def materials(workdir: str, doc: Optional[dict] = None) -> list[dict]:
    """[{"used_in", "file", "from"}], every material once."""
    if doc is None:
        doc, _, _ = layout.read(workdir)
    used: dict[str, list[str]] = {}
    for scene in doc.get("scenes") or []:
        for key, what in (("asset", ""), ("voice_asset", " voice")):
            if scene.get(key):
                used.setdefault(scene[key], []).append(
                    f"{scene.get('id')}{what}{_still(doc, scene, key)}"
                )
    music = (doc.get("timeline") or {}).get("music")
    if isinstance(music, dict) and music.get("asset"):
        used.setdefault(music["asset"], []).append("music")
    out = []
    for asset_id, where in used.items():
        asset = state.asset_by_id(doc, asset_id)
        if asset is None:
            continue
        said = _origin(doc, asset)
        if _changed(workdir, asset):
            said += "; the file has changed since"
        out.append({"used_in": ", ".join(where), "file": asset.get("path"), "from": said})
    return out


def text(workdir: str) -> str:
    try:
        found = materials(workdir)
    except Exception:  # noqa: BLE001 - a film that passed its checks is delivered with or without this
        return ""
    if not found:
        return ""
    rows = "\n".join(f"- {one['used_in']}: {one['file']}, {one['from']}" for one in found[:40])
    return (
        f"What it is made of, as it was recorded:\n{rows}\nIf you tell the user how something was made, say this and "
        "nothing else: no app or model that is not here. In a still picture nothing moves but the camera: do not say that "
        "something in it flies, walks or burns.\n"
    )
