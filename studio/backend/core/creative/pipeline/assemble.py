# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio M6: the timeline made from the storyboard, the same way every time.

Each scene is one clip, in order, as long as the scene: its picture (an image held for the scene, or a
video from the scene's ``start``), its title, and its voice line placed where the scene begins. The
result is timeline/main.media.json (to read and edit by hand) and timeline/main.otio, which the app
loads in place of its project (``timeline.import_otio``). Nothing here is judged: the specialists choose
the pictures, the words and the voice; this only lays them out.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import wave
from typing import Callable, Optional

from core.creative import otio, schema
from core.creative.apps import cards
from core.creative.apps.contract import CapabilityError
from core.media import project as media

from . import look, state

MEDIA = "timeline/main.media.json"
OTIO = "timeline/main.otio"
DEFAULT_SIZE = (1280, 720)
FPS = 30
# A film that stops dead on its last frame reads as cut off: picture and sound fade out together.
CLOSING_FADE = 1.5
SDR_DIR = "renders/sdr"
# HLG (iPhone, Dolby Vision 8.4) and PQ. Laid out as they are, they come out pale and burnt.
HDR_TRANSFERS = ("arib-std-b67", "smpte2084")
# Picked by eye on real iPhone footage (forest, sky, lake): a filmic curve keeps the highlights that
# a knee-only curve (mobius) bleached. 203 nits is reference white (BT.2408) and comes out light grey.
_TONEMAP = (
    "scale=w='if(gt(iw,ih),min(1920,iw),-2)':h='if(gt(iw,ih),-2,min(1920,ih))',"
    "zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,"
    "tonemap=tonemap=hable:desat=0:peak=2.5,"
    "zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
)
_SIZE = re.compile(r"^\s*(\d{3,4})\s*[x×]\s*(\d{3,4})\s*$")


class AssemblyError(ValueError):
    """The storyboard cannot be laid out yet, in words for whoever fixes it (and who that is)."""

    def __init__(
        self,
        message: str,
        owner: str = "creative-editor",
    ) -> None:
        super().__init__(message)
        self.owner = owner


def frame_sizes(doc: dict) -> list[tuple[int, int]]:
    """Recognized brief formats, in their declared order, without duplicates."""
    sizes = []
    for value in (doc.get("brief") or {}).get("formats") or []:
        text = str(value)
        found = _SIZE.match(text)
        if found:
            size = int(found.group(1)), int(found.group(2))
        elif "16:9" in text:
            size = DEFAULT_SIZE
        elif "9:16" in text:
            size = (720, 1280)
        elif "1:1" in text:
            size = (1080, 1080)
        else:
            continue
        if size not in sizes:
            sizes.append(size)
    return sizes or [DEFAULT_SIZE]


def frame_size(doc: dict) -> tuple[int, int]:
    return frame_sizes(doc)[0]


def _audio_seconds(workdir: str, asset: dict) -> Optional[float]:
    known = ((asset.get("generation") or {}).get("output") or {}).get("seconds")
    if isinstance(known, (int, float)) and known > 0:
        return float(known)
    path = os.path.join(workdir, *str(asset["path"]).split("/"))
    try:
        with wave.open(path, "rb") as handle:
            return handle.getnframes() / float(handle.getframerate())
    except (wave.Error, OSError, EOFError, ZeroDivisionError):
        return None


def sdr_source(workdir: str, asset: dict, run: Callable[[str, int], str]) -> str:
    """The file a video scene is cut from: the original, or for an HDR one a copy in normal range,
    made once per content. The original is not touched."""
    from core.media.project import quoted

    path = str(asset["path"])
    said = run(
        quoted(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=color_transfer",
                "-of",
                "default=nw=1:nk=1",
                path,
            ]
        ),
        60,
    )
    if said.strip().rstrip(",") not in HDR_TRANSFERS:
        return path
    # The recipe is part of the name: a copy made with an earlier one is not reused.
    recipe = hashlib.sha256(_TONEMAP.encode()).hexdigest()[:8]
    out = f"{SDR_DIR}/{str(asset['sha256'])[:24]}-{recipe}.mp4"
    final = os.path.join(workdir, *out.split("/"))
    if os.path.isfile(final):
        return out
    os.makedirs(os.path.dirname(final), exist_ok = True)
    partial = out[:-4] + ".part.mp4"
    said = run(
        quoted(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                path,
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-vf",
                _TONEMAP,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-colorspace",
                "bt709",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                partial,
            ]
        ),
        3600,
    )
    temporary = os.path.join(workdir, *partial.split("/"))
    if (
        said.startswith("Exit code")
        or not os.path.isfile(temporary)
        or not os.path.getsize(temporary)
    ):
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise AssemblyError(
            f"{path} is an HDR video and FFmpeg here could not convert it: {said.strip()[-300:]}"
        )
    os.replace(temporary, final)
    return out


def media_project(
    workdir: str,
    doc: dict,
    *,
    size: Optional[tuple[int, int]] = None,
    output: str = "renders/draft.mp4",
    run: Optional[Callable[[str, int], str]] = None,
    framing: str = "contain",
    focus: Optional[dict] = None,
) -> dict:
    """The media.json of the storyboard. AssemblyError names what is missing. ``focus``: by scene, where
    its subject is (look.following), to cut its picture to this shape around it."""
    scenes = doc.get("scenes") or []
    if not scenes:
        raise AssemblyError("the storyboard has no scenes", owner = "director")
    width, height = size or frame_size(doc)
    clips, audio, at = [], [], 0.0
    opens = look.OPENING_FADE if (doc.get("timeline") or {}).get("opening") == "fade" else 0.0
    for scene in scenes:
        sid = scene.get("id")
        seconds = scene.get("duration_seconds")
        if not seconds:
            raise AssemblyError(f"scene {sid} has no length", owner = "director")
        backed = bool(scene.get("card") and (scene.get("asset") or scene.get("prompt")))
        if scene.get("card") and not backed:
            # The card is drawn at the size of this film, so each format has one that fits it.
            try:
                made = cards.film(workdir, scene["card"], (width, height), float(seconds), FPS)
            except CapabilityError as exc:
                raise AssemblyError(f"scene {sid}: {exc}", owner = "director") from None
            asset = {"id": f"{sid}-card", "kind": "video", "path": made, "card": True}
        else:
            asset = state.asset_by_id(doc, scene.get("asset") or "")
        if asset is None:
            raise AssemblyError(
                f"scene {sid} has no picture yet: generate one from its prompt or choose an asset",
                owner = "creative-graphics",
            )
        if asset.get("kind") not in ("image", "video"):
            raise AssemblyError(
                f"scene {sid}: asset {asset['id']} is {asset.get('kind')}, not a picture"
            )
        clip: dict = {"file": asset["path"]}
        start = 0.0 if asset.get("card") else float(scene.get("start") or 0.0)
        if asset["kind"] == "video" and run is not None and not asset.get("card"):
            clip["file"] = sdr_source(workdir, asset, run)
        kind, move = asset["kind"], ""
        opening = opens if not clips else 0.0
        if backed and run is not None:
            # Words over a picture: under them goes a copy of the film's size and length.
            motion = scene.get("motion", "still")
            move = look.camera(motion, (width, height), float(seconds), FPS)
        elif kind == "image" and run is not None and scene.get("motion", "still") != "still":
            if look.fills(os.path.join(workdir, *asset["path"].split("/")), (width, height)):
                move = look.camera(scene["motion"], (width, height), float(seconds), FPS)
        elif kind == "video" and run is not None and asset.get("origin") == "generated":
            move = look.filling(clip["file"], (width, height), run)
        own = str(asset["path"]) if not asset.get("card") else ""
        other_shape = False
        if own and run is not None and framing == "contain":
            if kind == "image":
                picture = os.path.join(workdir, *own.split("/"))
                other_shape = os.path.isfile(picture) and not look.fills(picture, (width, height))
            else:
                other_shape = not look.same_shape(look.shape_of(clip["file"], run), (width, height))
        if other_shape:
            # Shown whole; what is left free is itself, blurred, and never a black bar.
            motion = scene.get("motion", "still") if kind == "image" or backed else "still"
            move = look.backdrop((width, height))
            if motion != "still":
                move += "," + look.camera(motion, (width, height), float(seconds), FPS)
        around = (focus or {}).get(sid)
        if around and run is not None and not asset.get("card"):
            # Cut here, so every app shows the same part of the picture; then it fills the film, and
            # a still one can have its camera move.
            motion = scene.get("motion", "still") if kind == "image" or backed else "still"
            move = (
                look.following(around, (width, height))
                + ","
                + look.camera(motion, (width, height), float(seconds), FPS)
            )
        # A still picture stays a picture: only a moving one can come in from black.
        opening = opening if kind == "video" or move else 0.0
        changed = scene.get("look") or move or opening
        if changed and run is not None and not asset.get("card"):
            try:
                clip["file"] = look.graded(
                    workdir,
                    clip["file"],
                    str(asset["sha256"]),
                    kind,
                    scene.get("look"),
                    start,
                    float(seconds),
                    run,
                    move = move,
                    opening = opening,
                    fps = FPS,
                )
            except look.LookError as exc:
                raise AssemblyError(f"scene {sid}: {exc}") from None
            start = 0.0  # the copy is that part of the video, from its beginning
        if backed and run is not None:
            under, long = clip["file"], float(seconds)
            try:
                clip["file"] = cards.film(
                    workdir, scene["card"], (width, height), long, FPS, under = under
                )
            except CapabilityError as exc:
                raise AssemblyError(f"scene {sid}: {exc}", owner = "director") from None
        if kind == "video" or move:
            clip.update(start = start, end = round(start + float(seconds), 3))
        else:
            clip["end"] = float(seconds)
        if scene.get("volume") is not None:
            clip["volume"] = float(scene["volume"])
        if scene.get("title_text"):
            clip["text"] = "\n".join(media.title_lines(scene["title_text"], width, height))
            if scene.get("title_style"):
                clip["title_style"] = scene["title_style"]
        clips.append(clip)
        voice = state.asset_by_id(doc, scene.get("voice_asset") or "")
        if voice is not None:
            length = _audio_seconds(workdir, voice)
            if length is None:
                raise AssemblyError(
                    f"scene {sid}: the length of voice {voice['id']} cannot be read",
                    owner = "creative-voice",
                )
            line = {"file": voice["path"], "at": round(at, 3), "end": round(length, 3)}
            if scene.get("voice_volume") is not None:
                line["volume"] = float(scene["voice_volume"])
            audio.append(line)
        at += float(seconds)
    if run is not None:
        plain = list(clips)
        for index in range(1, len(scenes)):
            if scenes[index].get("transition") != "dissolve":
                continue
            try:
                clips[index] = look.dissolved(
                    workdir,
                    plain[index - 1],
                    plain[index],
                    (width, height),
                    run,
                    framing = framing,
                    fps = FPS,
                )
            except look.LookError as exc:
                raise AssemblyError(f"scene {scenes[index].get('id')}: {exc}") from None
    music = (doc.get("timeline") or {}).get("music")
    if music is not None:
        try:
            music = schema.soundtrack(music, doc["assets"], at)
        except schema.SchemaError as exc:
            raise AssemblyError(str(exc), owner = "director") from None
        asset = state.asset_by_id(doc, music["asset"])
        audio.append(
            {
                "file": asset["path"],
                "start": music["start"],
                "end": round(music["start"] + music["duration_seconds"], 3),
                "at": music["at"],
                "volume": music["volume"],
            }
        )
    return {
        "output": output,
        "size": f"{width}x{height}",
        "fps": FPS,
        "fade_out": CLOSING_FADE,
        "clips": clips,
        "audio": audio,
    }


def closing_fade(workdir: str, media: str = MEDIA) -> float:
    """Seconds the storyboard's film fades out over, never more than CLOSING_FADE; 0 if unknown."""
    try:
        with open(os.path.join(workdir, *media.split("/")), encoding = "utf-8") as handle:
            seconds = float(json.load(handle).get("fade_out") or 0.0)
    except (OSError, ValueError, TypeError, AttributeError):
        return 0.0
    return min(max(seconds, 0.0), CLOSING_FADE)


def write_timeline(workdir: str, doc: dict) -> dict:
    """timeline/main.media.json and timeline/main.otio from the storyboard; the media project."""
    from core.creative.apps.ffmpeg import Ffmpeg

    raw = media_project(workdir, doc, run = Ffmpeg(workdir)._run)
    try:
        media.parse(raw)
    except media.ProjectError as exc:
        raise AssemblyError(f"the timeline is not valid: {exc}") from None
    os.makedirs(os.path.join(workdir, "timeline"), exist_ok = True)
    with open(os.path.join(workdir, *MEDIA.split("/")), "w", encoding = "utf-8") as handle:
        json.dump(raw, handle, ensure_ascii = False, indent = 2)
        handle.write("\n")
    try:
        built = otio.from_media(raw, {}, otio_dir = "timeline")
    except (otio.OtioError, media.ProjectError, ValueError) as exc:
        raise AssemblyError(f"the timeline cannot become OTIO: {exc}") from None
    otio.write(os.path.join(workdir, *OTIO.split("/")), built)
    return raw


def load_into_app(workdir: str, app: Optional[str] = None) -> dict:
    """The app's project replaced by timeline/main.otio; the capability's result."""
    from core.creative.apps import service

    try:
        selected = app or service.choose_timeline(workdir)
    except service.CapabilityError as exc:
        raise AssemblyError(str(exc)) from exc
    result = service.run(
        "timeline.import_otio", {"otio": OTIO, "replace": True}, workdir, app = selected
    )
    if not result.ok:
        raise AssemblyError(f"the app could not load the timeline: {result.error}")
    return result.as_dict()
