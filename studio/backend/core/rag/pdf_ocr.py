# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Local scanned-PDF OCR shared by document ingestion and Data Recipes."""

from __future__ import annotations

import functools
import logging
import os

from . import config
from .pdf_apart import apart

logger = logging.getLogger(__name__)


class PDFOCRError(ValueError):
    """An incomplete PDF extraction that should be shown to the uploader."""


def unreadable_pages_error(page_numbers) -> PDFOCRError:
    numbers = sorted(page_numbers)
    label = ", ".join(map(str, numbers[:20]))
    if len(numbers) > 20:
        label += f" (and {len(numbers) - 20} more)"
    return PDFOCRError(
        f"Could not read scanned PDF pages: {label}. "
        "Enable OCR and configure Tesseract language data (TESSDATA_PREFIX), "
        "or upload a PDF with a searchable text layer."
    )


# What Tesseract calls the languages the system may be set to.
_LANGUAGES = {
    "it": "ita", "es": "spa", "fr": "fra", "de": "deu", "pt": "por", "nl": "nld", "sv": "swe", "pl": "pol",
    "cs": "ces", "tr": "tur", "ru": "rus", "uk": "ukr",
}  # fmt: skip


@functools.lru_cache(maxsize = 1)
def ocr_languages() -> str:
    """English and this computer's own language, if Tesseract has it: with English alone Italian notes lose
    every accent. ``RAG_OCR_LANGUAGE`` names others ("ita+eng")."""
    chosen = os.environ.get("RAG_OCR_LANGUAGE")
    if chosen:
        return chosen
    system = next(
        (value for name in ("LC_ALL", "LC_MESSAGES", "LANG") if (value := os.environ.get(name))), ""
    )
    own = _LANGUAGES.get(system[:2].lower())
    folder = os.environ.get("TESSDATA_PREFIX")
    if own and not folder:
        try:
            import pymupdf
            folder = pymupdf.get_tessdata()
        except Exception:  # noqa: BLE001 - no Tesseract here: English, whose failure is reported
            folder = None
    if own and folder and os.path.isfile(os.path.join(folder, f"{own}.traineddata")):
        return f"{own}+eng"
    if own:
        logger.info("Tesseract has no data for %r: scanned pages are read as English", own)
    return "eng"


def _ocr_textpage(page):
    return page.get_textpage_ocr(
        language = ocr_languages(),
        dpi = config.OCR_DPI,
        full = True,
        tessdata = os.environ.get("TESSDATA_PREFIX") or None,
    )


@apart(300)
def _ocr_page(path: str, number: int) -> str:
    import pymupdf
    with pymupdf.open(path) as doc:
        page = doc[number - 1]
        return page.get_text("text", textpage = _ocr_textpage(page)).strip()


def ocr_pages(
    path: str,
    page_numbers,
    *,
    until = None,
) -> dict[int, str]:
    """OCR the requested pages; ``until(number, out)`` returning True stops before that page. MuPDF is held for
    one page at a time: a scanned book takes many minutes, and nobody else could open a PDF meanwhile."""
    out: dict[int, str] = {}
    for number in page_numbers or ():
        if until is not None and until(number, out):
            break
        try:
            text = _ocr_page(path, number)
        except Exception:
            # A missing engine/language pack affects every page, so stop.
            logger.warning("Local PDF OCR failed on page %s", number, exc_info = True)
            break
        if text:
            out[number] = text
    return out


@apart(300, on_failure = lambda: ("", []))
def ocr_image_blocks(path: str) -> tuple[str, list[dict]]:
    """A one-page image's text as ``ocr_pages`` reads it, and its text blocks with ``box``
    ``[x0, y0, x1, y1]`` as fractions of the page."""
    import pymupdf

    try:
        with pymupdf.open(path) as doc:
            page = doc[0]
            textpage = _ocr_textpage(page)
            text = page.get_text("text", textpage = textpage).strip()
            found = page.get_text("dict", textpage = textpage).get("blocks", ())
            width, height = page.rect.width, page.rect.height
    except Exception:
        logger.warning("Local image OCR failed", exc_info = True)
        return "", []
    blocks = []
    for block in found if width > 0 and height > 0 else ():
        lines = [
            " ".join(" ".join(span.get("text", "") for span in line.get("spans", ())).split())
            for line in block.get("lines", ())
        ]
        lines = [line for line in lines if line]
        if not lines:
            continue
        x0, y0, x1, y1 = block["bbox"]
        box = [x0 / width, y0 / height, x1 / width, y1 / height]
        blocks.append(
            {
                "text": " ".join(lines),
                "lines": len(lines),
                "box": [round(min(1.0, max(0.0, v)), 5) for v in box],
            }
        )
    return text, blocks


def extract_text(path: str, ocr: bool, max_pages: int) -> str:
    """Extract a complete PDF in one process, preserving selectable text."""
    from . import parsers

    pages = parsers.parse(path)
    scanned = [page.page_number for page in pages if page.needs_ocr]
    texts = ocr_pages(path, scanned[:max_pages]) if ocr else {}
    if set(scanned) - texts.keys():
        raise unreadable_pages_error(set(scanned) - texts.keys())
    parts = []
    for page in pages:
        original = page.text.strip()
        text = texts.get(page.page_number, "")
        parts.append(
            text
            if not original or original in text
            else "\n\n".join(filter(None, [original, text]))
        )
    return "\n\n".join(parts)
