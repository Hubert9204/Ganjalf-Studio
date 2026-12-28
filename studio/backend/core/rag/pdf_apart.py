# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: MuPDF works in a process of its own.

It does not let the other threads run while it works: one page with 100,000 characters stopped the whole server for
15 seconds while it was indexed, one with 60,000 lines for 26 while its figures were drawn, and Tesseract for every
scanned page. ``apart`` marks the functions that are sent out; who calls them does not notice. page_drawing.py does the
same for the pages shown in a chat, where what is ready when the time ends is kept."""

from __future__ import annotations

import base64
import dataclasses
import functools
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

# "0": in the server itself, as before. The tests do so, but for those about this.
SWITCH = "GANJALF_PDF_APART"
_IN_CHILD = "GANJALF_PDF_CHILD"
_MEMORY = 8 * 1024**3
# Each takes a core while it lasts, and there are the chats too.
_AT_ONCE = threading.BoundedSemaphore(max(2, min(4, (os.cpu_count() or 4) // 4)))
_SETTINGS = ("PDF_MARKDOWN", "OCR_MIN_CHARS", "OCR_DPI")


class TookTooLong(ValueError):
    pass


def _pack(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        return {"bytes": base64.b64encode(value).decode()}
    if dataclasses.is_dataclass(value):
        fields = {f.name: _pack(getattr(value, f.name)) for f in dataclasses.fields(value)}
        return {"object": type(value).__name__, "fields": fields}
    if isinstance(value, dict):
        return {"pairs": [[_pack(k), _pack(v)] for k, v in value.items()]}
    if isinstance(value, tuple):
        return {"tuple": [_pack(one) for one in value]}
    if isinstance(value, (set, frozenset)):
        return {"set": [_pack(one) for one in value]}
    if isinstance(value, (list, range)):
        return [_pack(one) for one in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _unpack(value: Any) -> Any:
    if isinstance(value, list):
        return [_unpack(one) for one in value]
    if not isinstance(value, dict):
        return value
    if "bytes" in value:
        return base64.b64decode(value["bytes"])
    if "object" in value:
        from . import parsers
        kind = {"Page": parsers.Page, "ParsedImage": parsers.ParsedImage}[value["object"]]
        return kind(**{k: _unpack(v) for k, v in value["fields"].items()})
    if "pairs" in value:
        return {_unpack(k): _unpack(v) for k, v in value["pairs"]}
    if "set" in value:
        return {_unpack(one) for one in value["set"]}
    return tuple(_unpack(one) for one in value["tuple"])


def _env() -> dict:
    """Without the tokens and passwords of the server: a PDF is somebody else's file."""
    from . import pdf_ocr
    from .hnsw_runtime import _env as base

    kept = {
        name: os.environ[name]
        for name in ("TESSDATA_PREFIX", "LANG", "LC_ALL", "LC_MESSAGES", "LD_LIBRARY_PATH")
        if name in os.environ
    }
    return {**base(), **kept, "RAG_OCR_LANGUAGE": pdf_ocr.ocr_languages(), _IN_CHILD: "1"}


def _ask(function: str, args: tuple, kwargs: dict, seconds: float) -> Any:
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    from . import config
    from .page_drawing import _limit_memory_on_windows

    question = {
        "function": function,
        "args": _pack(list(args)),
        "kwargs": _pack(kwargs),
        "settings": {name: getattr(config, name) for name in _SETTINGS},
        "seconds": int(seconds) + 1,
    }
    # The answer goes in a file: what the libraries print is not mixed with it, and no pipe fills up.
    with tempfile.TemporaryDirectory(prefix = "ganjalf-pdf-") as folder:
        answer = Path(folder) / "answer"
        child = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-m", __name__, str(answer)],
            stdin = subprocess.PIPE,
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            cwd = Path(__file__).resolve().parents[2],
            env = _env(),
            **windows_hidden_subprocess_kwargs(),
        )
        job = _limit_memory_on_windows(child, _MEMORY)
        try:
            child.communicate(json.dumps(question).encode(), timeout = seconds)
        except subprocess.TimeoutExpired:
            raise TookTooLong("The document takes too long to read.") from None
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
            if job is not None:
                job.close()
        try:
            said = json.loads(answer.read_bytes())
        except (OSError, ValueError):
            raise ValueError(
                f"The document could not be read: the reader ended ({child.returncode})."
            ) from None
    if "error" in said:
        raise ValueError(said["error"])
    return _unpack(said["result"])


def apart(
    seconds: float,
    each: float = 0,
    on_failure: Callable[[], Any] | None = None,
) -> Callable:
    """Runs the function in a process of its own, for at most ``seconds``, and ``each`` more for every page asked.

    ``on_failure`` is what a function that never raises answers when the process fails."""

    def mark(fn: Callable) -> Callable:
        from .parsers import MUPDF_LOCK

        @functools.wraps(fn)
        def called(*args, **kwargs):
            if os.environ.get(SWITCH, "1") == "0" or os.environ.get(_IN_CHILD):
                with MUPDF_LOCK:
                    return fn(*args, **kwargs)
            pages = args[1] if each and len(args) > 1 else kwargs.get("page_numbers") or ()
            if each and not isinstance(pages, (list, tuple, set)):
                pages = list(pages)
                args = (args[0], pages, *args[2:])
            limit = seconds + each * len(pages)
            with _AT_ONCE:
                try:
                    return _ask(f"{fn.__module__}:{fn.__name__}", args, kwargs, limit)
                except OSError:
                    logger.warning("no process for a PDF: read in the server", exc_info = True)
                except ValueError:
                    if on_failure is None:
                        raise
                    logger.warning("%s failed", fn.__name__, exc_info = True)
                    return on_failure()
            with MUPDF_LOCK:
                return fn(*args, **kwargs)

        return called

    return mark


def _main(answer: str) -> None:
    question = json.loads(sys.stdin.buffer.read())
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (_MEMORY, _MEMORY))
        # Should the server die meanwhile, this does not go on alone.
        resource.setrlimit(resource.RLIMIT_CPU, (question["seconds"] * 2, question["seconds"] * 2))
    except (ImportError, OSError, ValueError):  # Windows, or a lower limit already there
        pass
    from . import config, parsers, pdf_ocr, plain_errors

    for name, value in question["settings"].items():
        setattr(config, name, value)
    module, _, name = question["function"].partition(":")
    args = _unpack(question["args"])
    try:
        where = {parsers.__name__: parsers, pdf_ocr.__name__: pdf_ocr}[module]
        function = getattr(where, name)
        said = {"result": _pack(function(*args, **_unpack(question["kwargs"])))}
    except Exception as exc:  # noqa: BLE001 - told to who asked
        said = {"error": plain_errors.reason(exc, args[0] if isinstance(args[0], str) else None)}
    Path(answer).write_text(json.dumps(said), encoding = "utf-8")


if __name__ == "__main__":
    _main(sys.argv[1])
