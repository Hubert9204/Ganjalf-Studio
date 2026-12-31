# SPDX-License-Identifier: AGPL-3.0-only

"""The measures of a piece that goes on a wall, drawn: where the screws are over the arm, and how much room there is.

Asked how to mount a hook, the model said how far apart its screws were and not how high, twice, with the numbers in front
of it. What has to be marked on a wall is drawn here from the sizes of the piece itself, with no words, so it reads in
every language."""

INK, PIECE, LINE, WALL = (28, 36, 48), (196, 216, 236), (190, 74, 20), (150, 156, 164)
_SIZE = (1000, 640)


def _arrow(draw, a, b, text: str, font, beside: bool) -> None:
    draw.line((a, b), fill = LINE, width = 3)
    across = a[1] == b[1]
    for x, y in (a, b):
        draw.line((x, y - 8, x, y + 8) if across else (x - 8, y, x + 8, y), fill = LINE, width = 3)
    x, y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    if (
        beside and abs(a[1] - b[1]) < 34
    ):  # too short to be written beside: over it, off the line of the arm
        y = min(a[1], b[1]) - 14
    at = (x + 12, y) if beside else (x, y - 12)
    draw.text(at, text, fill = LINE, font = font, anchor = "lm" if beside else "mb")


def draw(piece: dict, target: str) -> None:
    """Two views at one scale: from the side, with the wall and the room for what hangs; and from the front, with the
    heights of the screws over the arm and how far apart they are."""
    from PIL import Image, ImageDraw, ImageFont

    page = Image.new("RGB", _SIZE, "white")
    pen = ImageDraw.Draw(page)
    font = ImageFont.load_default(size = 24)
    xs, ys = [x for x, _ in piece["side"]], [y for _, y in piece["side"]]
    low, high, wide = min(ys), max(ys), piece["width"]
    # 430 and 230 px for the two views across, 440 for the height: the rest is for the measures.
    scale = min(430 / max(xs), 230 / wide, 440 / (high - low))
    foot = 90 + 440 / 2 + (high - low) * scale / 2
    up = lambda y: foot - (y - low) * scale  # noqa: E731

    left = 70
    pen.rectangle((left - 26, 60, left, 570), fill = WALL)
    pen.polygon(
        [(left + x * scale, up(y)) for x, y in piece["side"]], fill = PIECE, outline = INK, width = 3
    )
    near, far = (left + x * scale for x in piece["room"])
    under = foot + 46
    for x in (near, far):
        pen.line((x, up(piece["arm"]), x, under), fill = LINE, width = 1)
    _arrow(
        pen, (near, under), (far, under), f"{piece['room'][1] - piece['room'][0]:g}", font, False
    )

    front = 620
    right = front + wide * scale
    pen.rectangle((front, up(high), right, foot), fill = PIECE, outline = INK, width = 3)
    level = up(piece["arm"])
    pen.line((front - 14, level, right + 120, level), fill = INK, width = 3)
    radius = max(5, piece["screw"] * scale / 2)
    heights = sorted({y for _, y in piece["screws"]})
    for x, y in piece["screws"]:
        cx, cy = front + x * scale, up(y)
        pen.ellipse(
            (cx - radius, cy - radius, cx + radius, cy + radius), fill = "white", outline = INK, width = 3
        )
    for n, y in enumerate(heights):
        # The lower screw nearer, the upper one further out, so that no measure crosses another.
        at = right + 24 + 74 * n
        cx = front + max(x for x, high_ in piece["screws"] if high_ == y) * scale
        pen.line((cx + radius, up(y), at, up(y)), fill = LINE, width = 1)
        _arrow(pen, (at, level), (at, up(y)), f"{y - piece['arm']:.0f}", font, True)
    along = sorted(x for x, y in piece["screws"] if y == heights[0])
    if len(along) > 1:
        above = up(high) - 26
        ends = [front + x * scale for x in along]
        for x in ends:
            pen.line((x, up(heights[0]) - radius, x, above), fill = LINE, width = 1)
        _arrow(pen, (ends[0], above), (ends[-1], above), f"{along[-1] - along[0]:.0f}", font, False)
    pen.text((_SIZE[0] - 24, _SIZE[1] - 20), "mm", fill = INK, font = font, anchor = "rb")
    page.save(target)
