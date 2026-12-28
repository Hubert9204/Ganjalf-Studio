# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a page of a PDF drawn, and its roots measured, in a process of its own.

MuPDF does not let the other threads run while it draws: a page with some hundred thousand long lines took 88 seconds,
and in them the server answered nobody. Here it has a time and a memory limit, and what is ready when they end is kept."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

# A minus or an exponent of a note set in 10 points needs this much; the picture is sent as drawn (AS_TAKEN_TOOLS).
DPI = 170
MAX_SIDE = 1600
_MARGIN = 12
SECONDS = 25
_MEMORY = 2 * 1024**3
# Each takes a core while it lasts.
_AT_ONCE = threading.BoundedSemaphore(2)


def draw(
    path: str,
    number: int,
    side: int = MAX_SIDE,
    seconds: float = SECONDS,
) -> dict:
    """{"pages": n} when the page is not there; else "picture" (base64 PNG) and "roots" (measured, not measured).

    What did not come in time, or failed, is missing."""
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    from .hnsw_runtime import _env

    if not _AT_ONCE.acquire(timeout = seconds):
        return {}
    try:
        child = subprocess.Popen(
            [
                *(sys.executable, "-X", "utf8", "-m", __name__),
                *(path, str(number), str(side), str(int(seconds) + 1)),
            ],
            stdin = subprocess.DEVNULL,
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            cwd = Path(__file__).resolve().parents[2],
            env = _env(),
            **windows_hidden_subprocess_kwargs(),
        )
        job = _limit_memory_on_windows(child)
        try:
            said, _ = child.communicate(timeout = seconds)
        except subprocess.TimeoutExpired:
            child.kill()
            said, _ = child.communicate()
        finally:
            if job is not None:
                job.close()
    except OSError:
        logger.warning("the page of a document could not be drawn", exc_info = True)
        return {}
    finally:
        _AT_ONCE.release()
    result: dict = {}
    for line in said.splitlines():
        try:
            result.update(json.loads(line))
        except ValueError:  # cut short by the time limit
            break
    return result


def printed_part(page):
    """The page without its empty margins: what is printed comes out larger for the same tokens."""
    import pymupdf

    whole = page.rect
    # Handwritten notes and form fields are not in the list of what is printed.
    if page.rotation or page.first_annot or page.first_widget:
        return whole
    boxes = [box for _, box in page.get_bboxlog()]
    if not boxes:
        return whole
    left, top, right, bottom = zip(*boxes)
    printed = pymupdf.Rect(
        min(left) - _MARGIN, min(top) - _MARGIN, max(right) + _MARGIN, max(bottom) + _MARGIN
    )
    printed &= whole
    # A page of two lines keeps its shape, and one whose content cannot be measured stays whole.
    if printed.is_empty or printed.width < whole.width / 2 or printed.height < whole.height / 3:
        return whole
    return printed


def _limit_memory_on_windows(child: subprocess.Popen, memory: int = _MEMORY):
    """The job object holding the child, to close when it has ended; None elsewhere, or when Windows refuses.

    Windows has no RLIMIT_AS: there the server sets the limit from outside, on the committed memory, a moment after
    the child has started. macOS ignores RLIMIT_AS: only the time limit holds there. Tried with stand-ins for the
    Windows calls, not on a Windows computer."""
    if sys.platform != "win32":
        return None
    try:
        from core.inference.tools import _windows_job_capture

        job = _windows_job_capture(child)
        if job is not None and not job.set_memory_limit(memory):
            logger.warning("the memory of the process that draws a page could not be limited")
        return job
    except Exception:  # noqa: BLE001 - the time limit still holds
        logger.warning("the process that draws a page has no memory limit", exc_info = True)
        return None


def _limit_itself(seconds: int) -> None:
    """Memory and processor time, where the system has these limits (Linux; see _limit_memory_on_windows)."""
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (_MEMORY, _MEMORY))
        # Should the server die meanwhile, this does not go on alone.
        resource.setrlimit(resource.RLIMIT_CPU, (seconds * 2, seconds * 2))
    except (ImportError, OSError, ValueError):  # Windows, or a lower limit already there
        pass


def _main(path: str, number: int, side: int) -> None:
    import base64

    import pymupdf

    from .page_roots import roots_of

    def say(**what) -> None:
        print(json.dumps(what), flush = True)

    with pymupdf.open(path) as pdf:
        if not 1 <= number <= pdf.page_count:
            say(pages = pdf.page_count)
            return
        page = pdf[number - 1]
        clip = printed_part(page)
        longest = max(clip.width, clip.height) / 72
        dpi = min(DPI, int(side / longest)) if longest else DPI
        drawn = page.get_pixmap(dpi = max(36, dpi), clip = clip, alpha = False).tobytes("png")
        say(picture = base64.b64encode(drawn).decode("ascii"))
        say(roots = roots_of(page))


if __name__ == "__main__":
    _limit_itself(int(sys.argv[4]))
    _main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
