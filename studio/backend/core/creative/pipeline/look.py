# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio: the colour of a film's scenes, and the camera on its still pictures.

A look is a name, or a name with corrections, or corrections alone. It is applied to a copy of the
part of the picture or video that the scene shows, so both timeline apps get the same colours and the
original stays as it is. The same copy gives a still picture a slow camera move, and the film's
first shot its way in from black.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from typing import Any, Callable, Optional

DIR = "renders/look"
CORRECTIONS = ("brightness", "contrast", "saturation", "warmth")
# brightness, contrast, saturation, warmth (-1 to 1, 0 is unchanged), then filters of its own.
LOOKS: dict[str, tuple[tuple[float, float, float, float], str]] = {
    "natural": ((0, 0, 0, 0), ""),
    "warm": ((0.03, 0.0, 0.08, 0.35), ""),
    "cool": ((0, 0.04, -0.05, -0.35), ""),
    "vivid": ((0, 0.12, 0.3, 0), ""),
    "soft": ((0.05, -0.12, -0.1, 0.1), "curves=all='0/0.03 1/0.98'"),
    "cinematic": (
        (0, 0.12, -0.05, 0),
        "colorbalance=rs=-0.06:gs=0.01:bs=0.07:rh=0.06:gh=0.01:bh=-0.07",
    ),
    "vintage": ((0.02, -0.08, -0.35, 0.35), "curves=all='0/0.07 0.5/0.52 1/0.93'"),
    "black_and_white": ((0, 0.14, -1, 0), ""),
}


MOTIONS = ("zoom_in", "zoom_out", "right", "left", "down", "up", "still")
# What the scenes of a film get when nobody says: neighbours do not move the same way.
_TURNS = ("zoom_in", "right", "zoom_out", "left")
OPENING_FADE = 0.8
# A picture of another shape than the film is shown whole and still: moving in it would cut it.
_SAME_SHAPE = 0.15


TRANSITIONS = ("dissolve", "cut")
DISSOLVE = 0.7
# Below this average length a film is lively and is cut; above it, it breathes and dissolves.
_CALM_SECONDS = 3.5


class LookError(ValueError):
    pass


def motion_of(value: Any, index: int) -> str:
    """The camera move of a still picture: the one asked for, or one that alternates."""
    if value in (None, ""):
        return _TURNS[index % len(_TURNS)]
    name = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if name not in MOTIONS:
        raise LookError(f"motion must be one of {', '.join(MOTIONS)}, not {value!r}")
    return name


def transition_of(value: Any, average_seconds: float) -> str:
    """How a scene comes in: as asked for, or as the pace of the film suggests."""
    if value in (None, ""):
        return "dissolve" if average_seconds >= _CALM_SECONDS else "cut"
    name = str(value).strip().lower()
    if name not in TRANSITIONS:
        raise LookError(f"transition must be one of {', '.join(TRANSITIONS)}, not {value!r}")
    return name


def fills(path: str, size: tuple[int, int]) -> bool:
    """The picture has nearly the shape of the film."""
    from PIL import Image

    try:
        with Image.open(path) as picture:
            width, height = picture.size
            if picture.getexif().get(274, 1) >= 5:  # a phone's photo, turned when shown
                width, height = height, width
    except (OSError, ValueError):
        return False
    return abs((width / height) / (size[0] / size[1]) - 1) <= _SAME_SHAPE


def backdrop(size: tuple[int, int]) -> str:
    """The filter that shows a picture of another shape whole, on an enlarged and blurred copy of itself
    instead of black bars."""
    width, height = size
    return (
        f"split[behind][whole];[behind]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},gblur=sigma={max(width, height) / 45:.1f},"
        "eq=brightness=-0.06:saturation=0.9[soft];"
        f"[whole]scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos[sharp];"
        "[soft][sharp]overlay=(W-w)/2:(H-h)/2,setsar=1"
    )


def shape_of(path: str, run: Callable[[str, int], str]) -> Optional[float]:
    """Width over height of a picture or a video, as it is shown; None when it cannot be read."""
    from core.media.project import quoted

    ask = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"]
    fields = "stream=width,height:stream_side_data=rotation:stream_tags=rotate"
    said = run(quoted([*ask, fields, "-of", "json", path]), 60)
    try:
        stream = json.loads(said[said.index("{") :])["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    turns = [d.get("rotation") for d in stream.get("side_data_list") or [] if isinstance(d, dict)]
    turns.append((stream.get("tags") or {}).get("rotate"))
    turned = any(str(t).lstrip("-") in ("90", "270") for t in turns if t is not None)
    return (height / width if turned else width / height) if width and height else None


def same_shape(shape: Optional[float], size: tuple[int, int]) -> bool:
    return shape is None or abs(shape / (size[0] / size[1]) - 1) <= _SAME_SHAPE


def filling(path: str, size: tuple[int, int], run: Callable[[str, int], str]) -> str:
    """The filter that makes a generated clip fill the film when it nearly has its shape: 832x480 in
    a 16:9 film left a thin black line on each side. Empty when it fits already or is far from it."""
    from core.media.project import quoted

    ask = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"]
    said = run(quoted([*ask, "stream=width,height", "-of", "csv=p=0", path]), 60)
    found = re.match(r"\s*(\d+),(\d+)", said)
    if not found:
        return ""
    apart = abs((int(found[1]) / int(found[2])) / (size[0] / size[1]) - 1)
    return camera("still", size, 0, 0) if 0.002 < apart <= _SAME_SHAPE else ""


def following(points: list, size: tuple[int, int]) -> str:
    """The filter that cuts a picture or a clip to the shape of the film around its subject.
    ``points``: [(seconds, x, y)], where the subject is, 0 to 1; between two of them it glides."""
    width, height = size

    def path(axis: int) -> str:
        said = f"{points[-1][axis]:.4f}"
        for here, after in reversed(list(zip(points, points[1:]))):
            pace = (after[axis] - here[axis]) / max(0.001, after[0] - here[0])
            glide = f"{here[axis]:.4f}+({pace:.5f})*max(0,t-{here[0]:.3f})"
            said = f"if(lt(t,{after[0]:.3f}),{glide},{said})"
        return said

    return (
        f"crop=w='trunc(min(iw,ih*{width}/{height}))':h='trunc(min(ih,iw*{height}/{width}))'"
        f":x='min(max(iw*({path(1)})-ow/2,0),iw-ow)':y='min(max(ih*({path(2)})-oh/2,0),ih-oh)':exact=1"
    )


def camera(motion: str, size: tuple[int, int], seconds: float, fps: int) -> str:
    """A slow move over a picture. ``perspective`` works between pixels, so it does not shake as
    zoompan does."""
    width, height = size
    fill = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width}:{height},setsar=1"
    )
    if motion == "still":
        return fill
    reach = min(0.12, max(0.03, seconds * 0.018))
    part = f"min(on/{max(1, round(seconds * fps) - 1)},1)"
    if motion in ("zoom_in", "zoom_out"):
        edge = f"{reach / 2:.5f}*{part if motion == 'zoom_in' else f'(1-{part})'}"
        left = top = edge
        right = bottom = f"(1-{edge})"
    else:
        there = f"{reach:.5f}*{part if motion in ('right', 'down') else f'(1-{part})'}"
        still = f"{reach / 2:.5f}"
        left, top = (there, still) if motion in ("right", "left") else (still, there)
        right, bottom = f"({left}+{1 - reach:.5f})", f"({top}+{1 - reach:.5f})"
    corners = [(left, top), (right, top), (left, bottom), (right, bottom)]
    where = ":".join(f"x{i}='W*{x}':y{i}='H*{y}'" for i, (x, y) in enumerate(corners))
    return (
        f"{fill},format=yuv444p," f"perspective={where}:interpolation=cubic:sense=source:eval=frame"
    )


def clean(raw: Any) -> Optional[dict]:
    """{name, brightness, …} without what changes nothing; None when nothing is changed."""
    if raw in (None, "", "none", "natural"):
        return None
    if isinstance(raw, str):
        raw = {"name": raw}
    if not isinstance(raw, dict) or set(raw) - {"name", *CORRECTIONS}:
        raise LookError(f"look is a name or an object with name, {', '.join(CORRECTIONS)}")
    name = str(raw.get("name") or "natural").strip().lower().replace("-", "_").replace(" ", "_")
    if name not in LOOKS:
        raise LookError(f"look must be one of {', '.join(LOOKS)}, not {name!r}")
    look: dict = {"name": name} if name != "natural" else {}
    for key in CORRECTIONS:
        value = raw.get(key, 0)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not -1 <= value <= 1
        ):
            raise LookError(f"look: {key} is a number from -1 to 1 (0 leaves it as it is)")
        if value:
            look[key] = float(value)
    return look or None


def filters(look: dict) -> str:
    base, own = LOOKS[look.get("name", "natural")]
    light, contrast, colour, warmth = (
        max(-1.0, min(1.0, start + look.get(key, 0))) for start, key in zip(base, CORRECTIONS)
    )
    chain = []
    if light or contrast or colour:
        # Gamma for the brightness: black stays black and white does not burn.
        saturation = 1 + colour if colour <= 0 else 1 + colour * 1.2
        chain.append(
            f"eq=gamma={2 ** (light * 0.9):.4f}:contrast={1 + contrast * 0.5:.4f}"
            f":saturation={saturation:.4f}"
        )
    chain.append("format=gbrp")
    if warmth:
        amount = warmth * 0.22
        chain.append(
            f"colorbalance=rm={amount:.4f}:bm={-amount:.4f}:rh={amount / 2:.4f}:bh={-amount / 2:.4f}"
        )
    if own:
        chain.append(own)
    return ",".join(chain)


def graded(
    workdir: str,
    path: str,
    sha: str,
    kind: str,
    look: Optional[dict],
    start: float,
    seconds: float,
    run: Callable[[str, int], str],
    *,
    move: str = "",
    opening: float = 0.0,
    fps: int = 30,
) -> str:
    """The copy of ``path`` with the look: the picture, or that part of the video. ``move`` (from
    ``camera``) makes the picture a video. Made once."""
    from core.media.project import quoted

    chain = ",".join(part for part in (filters(look) if look else "", move) if part)
    if opening:
        chain += f"{',' if chain else ''}fade=t=in:d={opening:.3f}"
    moving = kind == "video" or bool(move)
    recipe = json.dumps([sha, path, chain, start if kind == "video" else 0, seconds]).encode()
    ending = ".mp4" if moving else ".png"
    out = f"{DIR}/{hashlib.sha256(recipe).hexdigest()[:24]}{ending}"
    final = os.path.join(workdir, *out.split("/"))
    if os.path.isfile(final):
        return out
    os.makedirs(os.path.dirname(final), exist_ok = True)
    partial = f"{out[: -len(ending)]}.part{ending}"
    args = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-y"]
    if moving:
        if kind == "video":
            args += ["-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", "-i", path]
        else:
            args += ["-loop", "1", "-framerate", str(fps), "-t", f"{seconds:.3f}", "-i", path]
        args += ["-map", "0:v:0", "-map", "0:a:0?", "-vf", f"{chain},format=yuv420p"]
        args += ["-c:v", "libx264", "-preset", "fast", "-crf", "16"]
        args += ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
        args += ["-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", partial]
    else:
        args += ["-i", path, "-frames:v", "1", "-vf", f"{chain},format=rgb24", partial]
    _make(workdir, args, partial, final, f"the look could not be applied to {path}", run)
    return out


def _make(
    workdir: str,
    args: list[str],
    partial: str,
    final: str,
    trouble: str,
    run: Callable[[str, int], str],
) -> None:
    from core.media.project import quoted

    said = run(quoted(args), 3600)
    temporary = os.path.join(workdir, *partial.split("/"))
    if (
        said.startswith("Exit code")
        or not os.path.isfile(temporary)
        or not os.path.getsize(temporary)
    ):
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise LookError(f"{trouble}: {said.strip()[-300:]}")
    os.replace(temporary, final)


def dissolved(
    workdir: str,
    before: dict,
    clip: dict,
    size: tuple[int, int],
    run: Callable[[str, int], str],
    *,
    framing: str = "contain",
    fps: int = 30,
) -> dict:
    """``clip`` (of a media project) as a copy that comes in over the last picture of ``before``. It
    is as long as it was, so voices, music and the other scenes stay where they are."""
    width, height = size
    start, end = float(clip.get("start") or 0), float(clip["end"])
    seconds = end - start
    lasting = min(DISSOLVE, seconds / 3)

    def still(file: str) -> bool:
        return file.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp"))

    files = []
    for part in (before, clip):
        st = os.stat(os.path.join(workdir, *part["file"].split("/")))
        files.append([part["file"], st.st_size, st.st_mtime_ns, part.get("start"), part["end"]])
    recipe = json.dumps(["dissolve", files, size, framing, lasting, fps]).encode()
    made = f"{DIR}/{hashlib.sha256(recipe).hexdigest()[:24]}.mp4"
    copy = {k: v for k, v in clip.items() if k != "start"}
    copy.update(file = made, start = 0.0, end = round(seconds, 3))
    final = os.path.join(workdir, *made.split("/"))
    if os.path.isfile(final):
        return copy
    os.makedirs(os.path.dirname(final), exist_ok = True)
    partial = f"{made[:-4]}.part.mp4"
    args = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-y"]
    if still(before["file"]):
        args += ["-loop", "1", "-framerate", str(fps), "-t", f"{lasting:.3f}", "-i", before["file"]]
        hold = ""
    else:
        # Its last tenth of a second, then its last picture held while the next one comes in.
        args += ["-ss", f"{max(0.0, float(before['end']) - 0.1):.3f}", "-t", "0.1"]
        args += ["-i", before["file"]]
        hold = f",tpad=stop_mode=clone:stop_duration={lasting:.3f}"
    if still(clip["file"]):
        args += ["-loop", "1", "-framerate", str(fps), "-t", f"{seconds:.3f}"]
    else:
        args += ["-ss", f"{start:.3f}", "-t", f"{seconds:.3f}"]
    args += ["-i", clip["file"]]
    if framing == "cover":
        shape = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
    else:
        shape = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
        )
    same = f"{shape},setsar=1,fps={fps},format=yuv420p"
    graph = (
        f"[0:v:0]{same}{hold},trim=duration={lasting:.3f},setpts=PTS-STARTPTS,settb=1/{fps}[old];"
        f"[1:v:0]{same},setpts=PTS-STARTPTS,settb=1/{fps}[new];"
        f"[old][new]xfade=transition=fade:duration={lasting:.3f}:offset=0,format=yuv420p[shown]"
    )
    args += ["-filter_complex", graph, "-map", "[shown]", "-map", "1:a:0?"]
    args += ["-c:v", "libx264", "-preset", "fast", "-crf", "16"]
    args += ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    args += ["-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", partial]
    _make(workdir, args, partial, final, f"no dissolve could be made into {clip['file']}", run)
    return copy
