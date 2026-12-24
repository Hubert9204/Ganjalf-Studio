# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a media project and the FFmpeg command that makes it. Nothing runs here."""

from __future__ import annotations

import os
import re
import textwrap
from dataclasses import dataclass, field
from typing import Any, Optional

VIDEO = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpg", ".mpeg", ".gif"})
IMAGE = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
AUDIO = frozenset({".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac"})
# What comes out, and how it is made. yuv420p and faststart: what every player and browser takes.
_H264 = ("-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p")
OUTPUTS: dict[str, tuple[str, ...]] = {
    ".mp4": (*_H264, "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"),
    ".mov": (*_H264, "-c:a", "aac", "-b:a", "192k"),
    ".mkv": (*_H264, "-c:a", "aac", "-b:a", "192k"),
    ".webm": ("-c:v", "libvpx-vp9", "-crf", "32", "-b:v", "0", "-c:a", "libopus"),
    ".wav": ("-c:a", "pcm_s16le"),
    ".flac": ("-c:a", "flac"),
    ".mp3": ("-c:a", "libmp3lame", "-q:a", "2"),
    ".ogg": ("-c:a", "libvorbis", "-q:a", "5"),
}
MAX_CLIPS = 60
MAX_SECONDS = 4 * 3600
MAX_SIDE = 4096
IMAGE_SECONDS = 4.0
RATE = 48000
TITLE_STYLES = ("outline", "contrast")
FRAMINGS = ("contain", "cover")
# A name goes into a command line that bash or cmd reads.
_UNSAFE = re.compile(r"[\"`$%!\\\x00-\x1f]|^-")


class ProjectError(ValueError):
    """What is wrong with the project, in words for who wrote it."""


@dataclass
class Clip:
    file: str
    start: float = 0.0
    end: Optional[float] = None
    volume: float = 1.0
    text: str = ""
    at: float = 0.0
    title_style: str = "outline"

    @property
    def kind(self) -> str:
        suffix = os.path.splitext(self.file)[1].lower()
        return "image" if suffix in IMAGE else "audio" if suffix in AUDIO else "video"


@dataclass
class Project:
    output: str
    clips: list[Clip] = field(default_factory = list)
    audio: list[Clip] = field(default_factory = list)
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    fade: float = 0.0
    fade_out: float = 0.0
    framing: str = "contain"

    @property
    def sound_only(self) -> bool:
        return os.path.splitext(self.output)[1].lower() in AUDIO


def _number(value: Any, name: str, low: float, high: float, default: float) -> float:
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ProjectError(f"{name} is not a number: {value!r}") from None
    if not low <= number <= high:
        raise ProjectError(f"{name} must be between {low:g} and {high:g}, not {number:g}")
    return number


def title_measure(width: int, height: int) -> float:
    """What a caption's size is a share of: the height, or in an upright film a little over the
    width, or its words would not fit."""
    return min(float(height), width * 1.15)


TITLE_LINE = 1.22  # from one line of a caption to the next, in its size
_BREAKS = re.compile(r"\s*(?:[·•|–—]|\s-)\s+")


def title_lines(
    text: str,
    width: int,
    height: int,
    most: int = 3,
) -> list[str]:
    """A caption broken to fit the frame: at its own separators first, else between words. Left whole
    when it fits already, or when even ``most`` lines are too few (a check says so)."""
    text = " ".join(str(text).split())
    # A letter is a little less than half as wide as the caption is high; 6% stays free on each side.
    room = max(8, int(width * 0.88 / (title_measure(width, height) / 14 * 0.47)))
    if len(text) <= room:
        return [text]
    lines: list[str] = []
    for part in _BREAKS.split(text):
        wrapped = textwrap.wrap(part, room, break_long_words = False) or [""]
        for narrow in range(len(part) // len(wrapped), room):
            # The same number of lines, as even as they can be: no single word alone on the last.
            even = textwrap.wrap(part, narrow, break_long_words = False)
            if len(even) == len(wrapped) and max(map(len, even)) <= room:
                wrapped = even
                break
        lines.extend(wrapped)
    return lines if len(lines) <= most and max(map(len, lines)) <= room else [text]


def title_foot(width: int, height: int) -> float:
    """How far down a caption ends, as a share of the height: higher in an upright film, whose foot
    is under the buttons of the phone apps that show it."""
    return 0.78 if height > width * 1.3 else 0.9


def path_in(value: Any, name: str, kinds: "frozenset[str] | set[str]") -> str:
    """A path inside the project folder, with forward slashes."""
    path = str(value or "").strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    if not path:
        raise ProjectError(f"{name} is missing")
    if _UNSAFE.search(path):
        raise ProjectError(f"{name} has a character that cannot be in a file name here: {path!r}")
    if os.path.isabs(path) or re.match(r"^[A-Za-z]:|^\w+://", path) or ".." in path.split("/"):
        raise ProjectError(f"{name} must be a file in the project folder: {path!r}")
    suffix = os.path.splitext(path)[1].lower()
    if suffix not in kinds:
        raise ProjectError(
            f"{name} is not a kind of file that works here ({suffix or 'no ending'})"
        )
    return path


def _clip(raw: Any, name: str, kinds: frozenset) -> Clip:
    if isinstance(raw, str):
        raw = {"file": raw}
    if not isinstance(raw, dict):
        raise ProjectError(f"{name} must be an object with a file")
    title_style = raw.get("title_style", "outline")
    if title_style not in TITLE_STYLES:
        raise ProjectError(f"{name}: title_style must be outline or contrast")
    clip = Clip(
        file = path_in(raw.get("file"), f"{name}: file", kinds),
        start = _number(raw.get("start"), f"{name}: start", 0, MAX_SECONDS, 0.0),
        volume = _number(raw.get("volume"), f"{name}: volume", 0, 8, 1.0),
        text = str(raw.get("text") or "").strip()[:300],
        at = _number(raw.get("at"), f"{name}: at", 0, MAX_SECONDS, 0.0),
        title_style = title_style,
    )
    seconds = raw.get("seconds")
    if seconds is not None:
        clip.end = clip.start + _number(seconds, f"{name}: seconds", 0.04, MAX_SECONDS, 0.0)
    elif raw.get("end") is not None:
        clip.end = _number(raw.get("end"), f"{name}: end", 0, MAX_SECONDS, 0.0)
    elif clip.kind == "image":
        clip.end = clip.start + IMAGE_SECONDS
    if clip.end is not None and clip.end <= clip.start:
        raise ProjectError(f"{name} ends ({clip.end:g}) before it starts ({clip.start:g})")
    return clip


def parse_framing(value: Any) -> str:
    if value not in FRAMINGS:
        raise ProjectError("framing must be contain or cover")
    return value


def parse(raw: Any) -> Project:
    """The project from its JSON. ProjectError says what is wrong with it."""
    if not isinstance(raw, dict):
        raise ProjectError("the project must be an object with clips and output")
    unknown = set(raw) - {"output", "clips", "audio", "size", "fps", "fade", "fade_out", "framing"}
    if unknown:
        raise ProjectError(f"unknown field: {', '.join(sorted(unknown))}")
    project = Project(output = path_in(raw.get("output"), "output", set(OUTPUTS)))
    for name in ("clips", "audio"):
        items = raw.get(name) or []
        if not isinstance(items, list) or len(items) > MAX_CLIPS:
            raise ProjectError(f"{name} must be a list of at most {MAX_CLIPS}")
        kinds = AUDIO if name == "audio" or project.sound_only else VIDEO | IMAGE
        if name == "audio" or project.sound_only:
            kinds = kinds | (VIDEO - {".gif"})  # the sound of a film
        getattr(project, name).extend(
            _clip(item, f"{name}[{index}]", frozenset(kinds)) for index, item in enumerate(items)
        )
    if not project.clips:
        raise ProjectError("clips is empty: there is nothing to show or hear")
    if any(clip.file == project.output for clip in (*project.clips, *project.audio)):
        raise ProjectError("output is one of the files it is made from")
    if size := re.fullmatch(
        r"\s*(\d{2,4})\s*[x×]\s*(\d{2,4})\s*", str(raw.get("size") or "1280x720")
    ):
        # H.264 in yuv420p has no odd sizes.
        project.width, project.height = (int(side) // 2 * 2 for side in size.groups())
    else:
        raise ProjectError("size must be like 1280x720")
    if project.width > MAX_SIDE or project.height > MAX_SIDE:
        raise ProjectError(f"size is larger than {MAX_SIDE}")
    project.fps = _number(raw.get("fps"), "fps", 1, 120, 30.0)
    project.fade = _number(raw.get("fade"), "fade", 0, 10, 0.0)
    project.fade_out = _number(raw.get("fade_out"), "fade_out", 0, 10, 0.0)
    project.framing = parse_framing(raw.get("framing", "contain"))
    return project


def sources(project: Project) -> list[str]:
    return list(dict.fromkeys(clip.file for clip in (*project.clips, *project.audio)))


def lengths(project: Project, facts: dict[str, dict]) -> list[float]:
    """How long each clip is, and that its file has what is asked of it. ``facts`` by file (render.probe)."""
    found = []
    for index, clip in enumerate(project.clips):
        known = facts[clip.file]
        if clip.kind != "image":
            have = known["seconds"]
            if have is None:
                raise ProjectError(f"clips[{index}]: {clip.file} has no known length; give its end")
            if clip.start >= have:
                raise ProjectError(
                    f"clips[{index}] starts at {clip.start:g} s, but {clip.file} is {have:.2f} s long"
                )
            if clip.end is not None and clip.end > have + 0.1:
                raise ProjectError(
                    f"clips[{index}] ends at {clip.end:g} s, but {clip.file} is {have:.2f} s long"
                )
            needs = "audio" if project.sound_only else "video"
            if not known[needs]:
                raise ProjectError(f"clips[{index}]: {clip.file} has no {needs}")
            found.append(min(clip.end or have, have) - clip.start)
        else:
            found.append((clip.end or 0) - clip.start)
    for index, clip in enumerate(project.audio):
        known = facts[clip.file]
        if not known["audio"]:
            raise ProjectError(f"audio[{index}]: {clip.file} has no sound")
        if known["seconds"] is not None and clip.start >= known["seconds"]:
            raise ProjectError(f"audio[{index}] starts after the end of {clip.file}")
    if sum(found) > MAX_SECONDS:
        raise ProjectError("the result would be longer than four hours")
    return found


def command(
    project: Project, facts: dict[str, dict], texts: dict[int, str | list[str]], partial: str
) -> list[str]:
    """The FFmpeg call that writes ``partial``. ``texts`` are files with the lines of the titles,
    by clip."""
    seconds = lengths(project, facts)
    total = sum(seconds)
    args = ["ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-v", "error", "-y"]
    graph: list[str] = []
    inputs = 0

    def take(clip: Clip, length: Optional[float]) -> int:
        nonlocal inputs
        if clip.kind == "image":
            args.extend(["-loop", "1", "-framerate", f"{project.fps:g}"])
        if clip.start and clip.kind != "image":
            args.extend(["-ss", f"{clip.start:.3f}"])
        if length is not None:
            args.extend(["-t", f"{length:.3f}"])
        args.extend(["-i", clip.file])
        inputs += 1
        return inputs - 1

    sound = f"aresample={RATE},aformat=sample_fmts=fltp:channel_layouts=stereo"
    for index, (clip, length) in enumerate(zip(project.clips, seconds)):
        source = take(clip, length)
        if not project.sound_only:
            title = ""
            if index in texts:
                contrast = clip.title_style == "contrast"
                across = title_measure(project.width, project.height)
                foot = title_foot(project.width, project.height)
                border = max(3, round(across / 120)) if contrast else 3
                size = across / 14
                lines = [texts[index]] if isinstance(texts[index], str) else texts[index]
                for line, path in enumerate(lines):
                    above = (len(lines) - 1 - line) * size * TITLE_LINE
                    title += (
                        f",drawtext=textfile='{path}':expansion=none:fontcolor=white:fontsize={size:.2f}:borderw={border}"
                        f":bordercolor=black@0.7:x=(w-text_w)/2:y=h*{foot:g}-text_h"
                        + (f"-{above:.1f}" if above else "")
                    )
                    if contrast:
                        title += (
                            f":box=1:boxcolor=black@0.65:boxborderw={max(6, round(across / 52))}"
                        )
            width, height = project.width, project.height
            if project.framing == "cover":
                # Crop at the source's display aspect ratio (including SAR), before scaling.
                # This avoids huge intermediate frames when the input is very wide or tall.
                framing = (
                    f"crop=w='max(1,trunc(min(iw,iw*{width}/({height}*dar))))':"
                    f"h='max(1,trunc(min(ih,ih*{height}*dar/{width})))':exact=1,"
                    f"scale={width}:{height},setsar=1"
                )
            else:
                framing = (
                    f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1"
                )
            graph.append(
                f"[{source}:v:0]{framing},fps={project.fps:g}"
                f",format=yuv420p{title},trim=duration={length:.3f},setpts=PTS-STARTPTS[v{index}]"
            )
        if facts[clip.file]["audio"] and clip.kind != "image":
            graph.append(
                f"[{source}:a:0]{sound},volume={clip.volume:g},apad,atrim=duration={length:.3f},"
                f"asetpts=PTS-STARTPTS[a{index}]"
            )
        else:
            graph.append(
                f"anullsrc=r={RATE}:cl=stereo,atrim=duration={length:.3f},asetpts=PTS-STARTPTS[a{index}]"
            )
    count = len(project.clips)
    if project.sound_only:
        graph.append("".join(f"[a{i}]" for i in range(count)) + f"concat=n={count}:v=0:a=1[sound]")
    else:
        pairs = "".join(f"[v{i}][a{i}]" for i in range(count))
        graph.append(f"{pairs}concat=n={count}:v=1:a=1[picture][sound]")
    under = []
    for index, clip in enumerate(project.audio):
        source = take(clip, None if clip.end is None else clip.end - clip.start)
        graph.append(
            f"[{source}:a:0]{sound},volume={clip.volume:g},adelay={int(clip.at * 1000)}:all=1[m{index}]"
        )
        under.append(f"[m{index}]")
    last = "[sound]"
    if under:
        # normalize=0: a second track does not make the first one quieter. The limiter keeps it clean.
        graph.append(
            f"[sound]{''.join(under)}amix=inputs={len(under) + 1}:duration=first:normalize=0,"
            "alimiter=limit=0.97[mixed]"
        )
        last = "[mixed]"
    fade_in = min(project.fade, total / 2)
    # `fade_out` closes the film without also opening it from black.
    fade_out = min(max(project.fade, project.fade_out), total / 2)
    sound_fades, picture_fades = [], []
    if fade_in > 0:
        sound_fades.append(f"afade=t=in:d={fade_in:.3f}")
        picture_fades.append(f"fade=t=in:d={fade_in:.3f}")
    if fade_out > 0:
        sound_fades.append(f"afade=t=out:st={total - fade_out:.3f}:d={fade_out:.3f}")
        picture_fades.append(f"fade=t=out:st={total - fade_out:.3f}:d={fade_out:.3f}")
    if sound_fades:
        graph.append(f"{last}{','.join(sound_fades)}[faded]")
        last = "[faded]"
        if not project.sound_only:
            graph.append(f"[picture]{','.join(picture_fades)}[shown]")
    args += ["-filter_complex", ";".join(graph)]
    if not project.sound_only:
        # concat can produce variable timestamps even when each clip was set to fps.
        # Enforce the requested constant rate at the final encoder, not just per input.
        args += ["-map", "[shown]" if sound_fades else "[picture]", "-r", f"{project.fps:g}"]
    args += ["-map", last, *OUTPUTS[os.path.splitext(project.output)[1].lower()]]
    return [*args, "-t", f"{total:.3f}", partial]


def quoted(args: list[str]) -> str:
    """One line for bash and for cmd. Nothing in it needs more than double quotes (path_in)."""
    return " ".join(arg if re.fullmatch(r"[\w./:+=-]+", arg) else f'"{arg}"' for arg in args)
