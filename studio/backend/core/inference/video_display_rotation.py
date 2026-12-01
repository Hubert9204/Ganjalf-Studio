# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A video stream display rotation (its side-data matrix) and applying it to a frame. Moved unchanged out of the removed training code."""

from __future__ import annotations

from typing import Any


def display_rotation_degrees(frame: Any, stream: Any) -> int:
    """PyAV ignores the display matrix, so portrait phone clips cache sideways; returns 0 when unset or PyAV is too old, and never raises."""
    import math
    import struct

    matrix = None
    try:
        from av.sidedata.sidedata import Type
        entry = frame.side_data.get(Type.DISPLAYMATRIX)
        if entry is not None:
            raw = bytes(entry)
            if len(raw) >= 36:
                # Native byte order: the matrix is an in-memory int32[9], not a serialised field.
                matrix = struct.unpack("=9i", raw[:36])
    except Exception:  # noqa: BLE001 -- no side-data API, or no matrix on this frame
        matrix = None
    if matrix is None:
        # Legacy MOV/MP4 tag, still what older files carry.
        try:
            tag = (stream.metadata or {}).get("rotate")
            return int(float(tag)) % 360 if tag is not None else 0
        except Exception:  # noqa: BLE001 -- an unparsable tag is not a decode failure
            return 0
    try:
        conv = lambda v: v / (1 << 16)  # noqa: E731
        scale_x = math.hypot(conv(matrix[0]), conv(matrix[3]))
        scale_y = math.hypot(conv(matrix[1]), conv(matrix[4]))
        if not scale_x or not scale_y:
            return 0
        degrees = -math.degrees(math.atan2(conv(matrix[1]) / scale_y, conv(matrix[0]) / scale_x))
    except Exception:  # noqa: BLE001 -- a degenerate matrix means "no rotation", not a failure
        return 0
    theta = int(-round(degrees)) % 360
    # Only the four square turns; anything else cannot be applied without resampling, and no camera writes one.
    return theta if theta in (90, 180, 270) else 0


def apply_display_rotation(image: Any, theta: int, Image: Any) -> Any:
    """Rotate a decoded frame into display orientation. Verified against ffmpeg's autorotate."""
    if theta == 90:
        return image.transpose(Image.ROTATE_270)
    if theta == 180:
        return image.transpose(Image.ROTATE_180)
    if theta == 270:
        return image.transpose(Image.ROTATE_90)
    return image
