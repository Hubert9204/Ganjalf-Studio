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
    said = run(quoted(args), 3600)
    temporary = os.path.join(workdir, *partial.split("/"))
    if (
        said.startswith("Exit code")
        or not os.path.isfile(temporary)
        or not os.path.getsize(temporary)
    ):
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise LookError(f"the look could not be applied to {path}: {said.strip()[-300:]}")
    os.replace(temporary, final)
    return out
