# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the timeline of a creative project as OpenTimelineIO JSON (``.otio``), with no dependency.

OTIO is the common format of complex projects: FilmCraft and most editors read and write it. Only the
part a cut needs is written here (Timeline, Stack, Track, Clip, Gap, ExternalReference, times), and
reading keeps everything else as it was. Media paths are relative to the .otio file (as editors resolve
them; FilmCraft does), so the project can move; Ganjalf's own facts (title text, volume, the media.json settings) ride under
``metadata.ganjalf``.

``from_media`` turns a ``media.json`` (core/media/project.py) into a timeline; ``to_media`` turns such a
timeline back. The pair is how "the same cut" is checked: both ways give the same clips, at the same
places, for the same time.
"""

from __future__ import annotations

import json
import os
import posixpath
import tempfile
from typing import Any, Optional

SCHEMAS = {
    "Timeline.1",
    "Stack.1",
    "Track.1",
    "Clip.1",
    "Clip.2",
    "Gap.1",
    "Transition.1",
    "ExternalReference.1",
    "MissingReference.1",
    "RationalTime.1",
    "TimeRange.1",
}
KEY = "ganjalf"


class OtioError(ValueError):
    """What is wrong with a timeline, in words."""


def rt(seconds: float, rate: float) -> dict:
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": float(rate), "value": round(seconds * rate, 6)}


def seconds_of(time: dict) -> float:
    rate = float(time.get("rate") or 0)
    if rate <= 0:
        raise OtioError("a time has no rate")
    return float(time.get("value") or 0) / rate


def time_range(start: float, duration: float, rate: float) -> dict:
    return {
        "OTIO_SCHEMA": "TimeRange.1",
        "start_time": rt(start, rate),
        "duration": rt(duration, rate),
    }


def _item(
    schema: str,
    name: str,
    source_range: dict,
    metadata: Optional[dict] = None,
) -> dict:
    return {
        "OTIO_SCHEMA": schema,
        "name": name,
        "source_range": source_range,
        "effects": [],
        "markers": [],
        "enabled": True,
        "metadata": metadata or {},
    }


def clip(
    path: str,
    start: float,
    duration: float,
    rate: float,
    metadata: Optional[dict] = None,
) -> dict:
    item = _item("Clip.2", os.path.basename(path), time_range(start, duration, rate), metadata)
    item["media_references"] = {
        "DEFAULT_MEDIA": {
            "OTIO_SCHEMA": "ExternalReference.1",
            "name": "",
            "target_url": path.replace("\\", "/"),
            "available_range": None,
            "available_image_bounds": None,
            "metadata": {},
        }
    }
    item["active_media_reference_key"] = "DEFAULT_MEDIA"
    return item


def gap(duration: float, rate: float) -> dict:
    return _item("Gap.1", "", time_range(0, duration, rate))


def track(name: str, kind: str, children: list) -> dict:
    return {
        "OTIO_SCHEMA": "Track.1",
        "name": name,
        "kind": kind,
        "children": children,
        "source_range": None,
        "effects": [],
        "markers": [],
        "enabled": True,
        "metadata": {},
    }


def timeline(
    name: str,
    tracks: list,
    rate: float,
    metadata: Optional[dict] = None,
) -> dict:
    return {
        "OTIO_SCHEMA": "Timeline.1",
        "name": name,
        "global_start_time": rt(0, rate),
        "metadata": metadata or {},
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": tracks,
            "source_range": None,
            "effects": [],
            "markers": [],
            "enabled": True,
            "metadata": {},
        },
    }


def check(doc: Any) -> dict:
    """The timeline, if it is an OTIO timeline this module can read; OtioError otherwise."""
    if not isinstance(doc, dict) or doc.get("OTIO_SCHEMA") != "Timeline.1":
        raise OtioError("not an OTIO timeline (OTIO_SCHEMA must be Timeline.1)")
    stack = doc.get("tracks")
    if not isinstance(stack, dict) or stack.get("OTIO_SCHEMA") != "Stack.1":
        raise OtioError("the timeline has no tracks stack")
    for t_index, item in enumerate(stack.get("children") or []):
        if not isinstance(item, dict) or item.get("OTIO_SCHEMA") != "Track.1":
            raise OtioError(f"tracks[{t_index}] is not a track")
        for c_index, child in enumerate(item.get("children") or []):
            kind = child.get("OTIO_SCHEMA") if isinstance(child, dict) else None
            if kind not in SCHEMAS:
                raise OtioError(
                    f"tracks[{t_index}][{c_index}] is {kind!r}, which is not known here"
                )
            if kind in ("Clip.1", "Clip.2", "Gap.1"):
                rng = child.get("source_range")
                if not isinstance(rng, dict):
                    raise OtioError(f"tracks[{t_index}][{c_index}] has no source_range")
                if seconds_of(rng.get("duration") or {}) < 0:
                    raise OtioError(f"tracks[{t_index}][{c_index}] lasts less than nothing")
    return doc


def media_path(item: dict) -> Optional[str]:
    refs = item.get("media_references")
    if isinstance(refs, dict):
        ref = refs.get(item.get("active_media_reference_key") or "DEFAULT_MEDIA") or {}
    else:
        ref = item.get("media_reference") or {}
    url = ref.get("target_url") if isinstance(ref, dict) else None
    if not isinstance(url, str):
        return None
    return url[len("file://") :] if url.startswith("file://") else url


def read(path: str) -> dict:
    with open(path, encoding = "utf-8") as handle:
        try:
            return check(json.load(handle))
        except ValueError as exc:
            if isinstance(exc, OtioError):
                raise
            raise OtioError(f"{os.path.basename(path)} is not valid JSON: {exc}") from None


def write(path: str, doc: dict) -> None:
    check(doc)
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok = True)
    fd, tmp = tempfile.mkstemp(dir = folder, prefix = ".otio.", suffix = ".tmp")
    try:
        with os.fdopen(fd, "w", encoding = "utf-8") as handle:
            json.dump(doc, handle, ensure_ascii = False, indent = 2)
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _url(path: str, otio_dir: str) -> str:
    """A project path as the .otio in ``otio_dir`` (project-relative) refers to it."""
    return posixpath.relpath(path.replace("\\", "/"), otio_dir or ".")


def _project_path(url: str, otio_dir: str) -> str:
    if posixpath.isabs(url) or "://" in url:
        return url
    return posixpath.normpath(posixpath.join(otio_dir or ".", url))


def from_media(
    raw: dict,
    durations: dict[str, Optional[float]],
    name: str = "main",
    otio_dir: str = "timeline",
) -> dict:
    """A timeline from a media.json. ``durations``: seconds of each media file (render.probe), needed for
    clips that do not give their end. V1 is the picture, A1 the clips' own sound, then one track per
    entry of ``audio``, placed at its ``at``."""
    from core.media import project as media

    project = media.parse(raw)
    rate = project.fps

    def known(path: str) -> Optional[float]:
        # A clip that gives its end needs no probe: its file lasts at least that long.
        if durations.get(path) is not None:
            return durations[path]
        ends = [
            c.end for c in (*project.clips, *project.audio) if c.file == path and c.end is not None
        ]
        return max(ends) if ends else None

    facts = {f: {"seconds": known(f), "audio": True, "video": True} for f in media.sources(project)}
    lengths = media.lengths(project, facts)
    picture, sound = [], []
    for c, length in zip(project.clips, lengths):
        meta = {KEY: {"volume": c.volume, "text": c.text, "kind": c.kind}}
        if c.title_style != "outline":
            meta[KEY]["title_style"] = c.title_style
        picture.append(clip(_url(c.file, otio_dir), c.start, length, rate, meta))
        if c.kind == "image" or project.sound_only:
            sound.append(gap(length, rate))
        else:
            sound.append(
                clip(
                    _url(c.file, otio_dir),
                    c.start,
                    length,
                    rate,
                    {KEY: {"linked": True, "volume": c.volume}},
                )
            )
    tracks = []
    if project.sound_only:
        tracks.append(
            track(
                "A1",
                "Audio",
                [
                    clip(_url(c.file, otio_dir), c.start, n, rate, {KEY: {"volume": c.volume}})
                    for c, n in zip(project.clips, lengths)
                ],
            )
        )
    else:
        tracks += [track("V1", "Video", picture), track("A1", "Audio", sound)]
    for index, a in enumerate(project.audio):
        if a.end is not None:
            length = a.end - a.start
        else:
            whole = durations.get(a.file)
            if whole is None:
                raise media.ProjectError(
                    f"audio[{index}]: {a.file} has no known length; give its end"
                )
            length = whole - a.start
        children = ([gap(a.at, rate)] if a.at > 0 else []) + [
            clip(
                _url(a.file, otio_dir),
                a.start,
                length,
                rate,
                {KEY: {"volume": a.volume, "at": a.at}},
            )
        ]
        audio_tracks = sum(1 for t in tracks if t["kind"] == "Audio")
        tracks.append(track(f"A{audio_tracks + 1}", "Audio", children))
    meta = {
        KEY: {
            "media": {
                "output": project.output,
                "size": f"{project.width}x{project.height}",
                "fps": project.fps,
                "fade": project.fade,
                "sound_only": project.sound_only,
            }
        }
    }
    if project.fade_out:
        meta[KEY]["media"]["fade_out"] = project.fade_out
    if project.framing != "contain":
        meta[KEY]["media"]["framing"] = project.framing
    return timeline(name, tracks, rate, meta)


def framing(doc: dict) -> str:
    from core.media.project import ProjectError, parse_framing
    settings = ((doc.get("metadata") or {}).get(KEY) or {}).get("media") or {}
    try:
        return parse_framing(settings.get("framing", "contain"))
    except ProjectError as exc:
        raise OtioError(str(exc)) from exc


def to_media(doc: dict, otio_dir: str = "timeline") -> dict:
    """The media.json a timeline made by ``from_media`` (or edited in its spirit) stands for;
    ``otio_dir`` is where the .otio is in the project, for its relative paths."""
    check(doc)
    settings = ((doc.get("metadata") or {}).get(KEY) or {}).get("media") or {}
    tracks = doc["tracks"].get("children") or []
    out: dict = {
        "output": settings.get("output") or "renders/main.mp4",
        "size": settings.get("size") or "1280x720",
        "fps": settings.get("fps") or 30,
        "fade": settings.get("fade") or 0,
        "fade_out": settings.get("fade_out") or 0,
        "clips": [],
        "audio": [],
    }

    mode = framing(doc)
    if mode != "contain":
        out["framing"] = mode

    def entry(item: dict, at: Optional[float] = None) -> dict:
        rng = item["source_range"]
        start = seconds_of(rng["start_time"])
        length = seconds_of(rng["duration"])
        meta = (item.get("metadata") or {}).get(KEY) or {}
        found = {
            "file": _project_path(media_path(item) or "", otio_dir),
            "start": round(start, 6),
            "end": round(start + length, 6),
        }
        if meta.get("volume", 1.0) != 1.0:
            found["volume"] = meta["volume"]
        if meta.get("text"):
            found["text"] = meta["text"]
        if "title_style" in meta:
            found["title_style"] = meta["title_style"]
        if at:
            found["at"] = round(at, 6)
        return found

    video = [t for t in tracks if t.get("kind") == "Video"]
    audio = [t for t in tracks if t.get("kind") == "Audio"]
    if settings.get("sound_only"):
        main, extra = (audio[0] if audio else {"children": []}), audio[1:]
    else:
        main = video[0] if video else {"children": []}
        extra = [t for t in audio if t.get("name") != "A1"]
    out["clips"] = [
        entry(c) for c in main.get("children") or [] if c.get("OTIO_SCHEMA") in ("Clip.1", "Clip.2")
    ]
    for t in extra:
        at = 0.0
        for item in t.get("children") or []:
            if item.get("OTIO_SCHEMA") == "Gap.1":
                at += seconds_of(item["source_range"]["duration"])
            elif item.get("OTIO_SCHEMA") in ("Clip.1", "Clip.2"):
                out["audio"].append(entry(item, at))
                at += seconds_of(item["source_range"]["duration"])
    if not out["audio"]:
        del out["audio"]
    return out
