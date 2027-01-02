# SPDX-License-Identifier: AGPL-3.0-only
"""Indexed PNG alpha can live in the palette rather than image.info."""

import io

import pytest
from PIL import Image

from core.inference.mcp_images import flattened_rgb


@pytest.mark.parametrize("roundtrip", [False, True])
@pytest.mark.parametrize(
    "ink, background", [((0, 0, 0), (255, 255, 255)), ((255, 255, 255), (0, 0, 0))]
)
def test_palette_alpha_is_composited_even_without_transparency_metadata(roundtrip, ink, background):
    source = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    source.paste((*ink, 255), (4, 4, 12, 12))
    image = source.quantize(colors = 4)
    if roundtrip:
        buffer = io.BytesIO()
        image.save(buffer, format = "PNG")
        buffer.seek(0)
        image = Image.open(buffer)
        image.load()

    assert image.mode == "P"
    assert image.convert("RGBA").getpixel((0, 0))[3] == 0
    result = flattened_rgb(image)
    assert result.mode == "RGB"
    assert result.getpixel((0, 0)) == background
    assert result.getpixel((8, 8)) == ink


def test_opaque_palette_retains_its_colors():
    source = Image.new("RGB", (16, 16), (30, 70, 190))
    image = source.quantize(colors = 4)
    assert flattened_rgb(image).tobytes() == source.tobytes()
