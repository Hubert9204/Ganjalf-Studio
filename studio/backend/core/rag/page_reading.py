# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: pages the search cannot find because their text is a drawing, read by the loaded model.

Lecture notes written by hand on a tablet, and slides saved as outlines, open and look right but hold no text, or
a printed footer and nothing else: the index had the footer, and said the document was read. Such pages are
remembered with their document, and the vision model that is loaded reads them one at a time while no chat is
working; a chat that starts stops the page at once. What was read is kept by the fingerprint of the file, so no
page is read twice, whatever is re-indexed, moved or interrupted. Only the model on this computer is asked."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from typing import Callable, Iterable, Optional

from core.account_jobs import account_is_retired, account_key
from core.rag import account_db as rag_db
from utils.account_context import account_thread

from . import captioner, chunking, config, embeddings, page_drawing, parsers, store

logger = logging.getLogger(__name__)

# A page with this many printed letters is found by them.
_ENOUGH_LETTERS = 200
# Of the page, in cells, touched by strokes, shapes and pictures that no text explains.
_CELLS = (24, 32)
_DRAWN_SHARE = 0.08
_BACKGROUND_SHARE = 0.6
_AT_ONCE = 20
_LONG_SCAN = 60
_QUIET_SECONDS = 20.0
_PAGE_SECONDS = 240.0
_MAX_FAILURES = 3
_RETIRE_JOIN_SECONDS = 10.0

_PROMPT = (
    "Transcribe this page of course notes for a search index, in the language it is written in. Copy everything "
    "that is written, by hand or printed, in reading order: titles, sentences, labels of drawings and of axes, "
    "tables row by row, formulas as plain text (V_TH, sqrt(2*q), 10^-3). Then add one line that starts with "
    "'Figure:' for each drawing or graph, saying what it shows. Write [?] for what you cannot read: do not "
    "guess it. Write nothing else, and nothing at all if the page is blank."
)
_NOTE = "Pages still to read from their picture, when no chat is working: "
_WORD = re.compile(r"[^\W\d_]{3,}")
_VOWEL = re.compile(r"[aeiouyàèéìòù]", re.IGNORECASE)

_jobs: dict[str, "_Job"] = {}
_lock = threading.Lock()


class _Stopped(Exception):
    pass


class _Job:
    def __init__(self) -> None:
        self.stop = threading.Event()
        self.thread: Optional[threading.Thread] = None


# ---- which pages -----------------------------------------------------------------------------------------------------


def _letters(text: str) -> int:
    return sum(c.isalpha() for c in text)


def reads_well(text: str) -> bool:
    """Whether a page's text looks like sentences. It cannot tell a word from what Tesseract makes of a word by
    hand ("Paorory", "Prowuerior"), so it is asked only of long scans: see _worth_reading."""
    written = sum(len(piece) for piece in text.split())
    words = sum(len(word) for word in _WORD.findall(text) if _VOWEL.search(word))
    return _letters(text) >= 80 and words >= 0.55 * written


def _drawn(page) -> bool:
    """Little printed text, and strokes or a picture over a good part of the page."""
    letters = _letters(page.get_text("text") or "")
    if letters >= _ENOUGH_LETTERS:
        return False
    frame = page.rect
    if frame.width <= 0 or frame.height <= 0:
        return False
    columns, rows = _CELLS
    wide, high = frame.width / columns, frame.height / rows
    touched: set[tuple[int, int]] = set()
    for kind, (x0, y0, x1, y1) in page.get_bboxlog():
        if "text" in kind:
            continue
        x0, x1 = max(x0, frame.x0), min(x1, frame.x1)
        y0, y1 = max(y0, frame.y0), min(y1, frame.y1)
        if x1 < x0 or y1 < y0:
            continue
        if (x1 - x0) * (y1 - y0) >= _BACKGROUND_SHARE * frame.width * frame.height:
            # A picture as large as a page with next to no text is a scan; anything else is the background.
            if "image" in kind and letters < 40:
                return True
            continue
        for column in range(
            int((x0 - frame.x0) / wide), min(columns - 1, int((x1 - frame.x0) / wide)) + 1
        ):
            for row in range(
                int((y0 - frame.y0) / high), min(rows - 1, int((y1 - frame.y0) / high)) + 1
            ):
                touched.add((column, row))
        if len(touched) >= _DRAWN_SHARE * columns * rows:
            return True
    return False


def _worth_reading(drawn: Iterable[int], text: Callable[[int], str]) -> list[int]:
    """All of them in notes and slides; in a scanned book, hours of work for a model, those Tesseract lost."""
    numbers = sorted(drawn)
    if len(numbers) <= _LONG_SCAN:
        return numbers
    return [number for number in numbers if not reads_well(text(number))]


def drawn_pages(path: str) -> list[int]:
    """The pages of a PDF whose text is mostly a drawing, 1-based."""
    if not path.lower().endswith(".pdf"):
        return []
    import pymupdf

    out = []
    try:
        with parsers.MUPDF_LOCK, pymupdf.open(path) as doc:
            count = 0 if doc.needs_pass else doc.page_count
        for start in range(0, count, _AT_ONCE):
            # A few at a time: nobody else can open a PDF while the lock is held.
            with parsers.MUPDF_LOCK, pymupdf.open(path) as doc:
                numbers = range(start, min(count, start + _AT_ONCE))
                out.extend(number + 1 for number in numbers if _drawn(doc[number]))
    except Exception:  # noqa: BLE001 - a file that does not open has no page to read
        logger.info("no page of %s could be looked at", path, exc_info = True)
    return out


# ---- what was read ---------------------------------------------------------------------------------------------------


def readings(conn, sha256: str) -> dict[int, str]:
    rows = conn.execute("SELECT page, text FROM page_readings WHERE sha256=?", (sha256,))
    return {row["page"]: row["text"] for row in rows}


def _keep(conn, sha256: str, page: int, text: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO page_readings(sha256, page, text) VALUES(?,?,?)",
        (sha256, page, text),
    )
    conn.commit()


def keep(conn, sha256: Optional[str], texts: dict[int, str]) -> None:
    """What the model read while the document was being indexed."""
    for page, text in texts.items() if sha256 else ():
        _keep(conn, sha256, page, text)


def _with_reading(page, text: str):
    own = (page.text or "").strip()
    if text in own:
        return page
    # What Tesseract made of handwriting is not worth keeping beside the reading.
    kept = own if own and own not in text and (reads_well(own) or _letters(own) < 80) else ""
    merged = "\n\n".join(filter(None, [kept, f"[Read from the picture of the page]\n{text}"]))
    return parsers.Page(text = merged, page_number = page.page_number, char_count = len(merged))


def add_readings(conn, sha256: Optional[str], path: str, pages: list) -> tuple[list, list[int]]:
    """The pages with what is already known of them, and the numbers of those still to read."""
    if not config.READ_PAGES or not sha256:
        return pages, []
    known = readings(conn, sha256)
    drawn = set(drawn_pages(path)) | {p.page_number for p in pages if p.needs_ocr}
    own = {page.page_number: page.text or "" for page in pages}
    missing = _worth_reading(drawn - known.keys(), lambda number: own.get(number, ""))
    out = [
        _with_reading(page, known[page.page_number]) if known.get(page.page_number) else page
        for page in pages
    ]
    return out, missing


def note(missing: Iterable[int]) -> Optional[str]:
    numbers = sorted(missing)
    if not numbers:
        return None
    more = f" (and {len(numbers) - 20} more)" if len(numbers) > 20 else ""
    return f"{_NOTE}{', '.join(map(str, numbers[:20]))}{more}"


def remember(conn, document_id: str, missing: Iterable[int]) -> None:
    """The pages left, and the same said to the user beside the document."""
    numbers = sorted(missing)
    conn.execute(
        "UPDATE documents SET pages_to_read=? WHERE id=?", (json.dumps(numbers), document_id)
    )
    conn.execute(
        "UPDATE documents SET error=? WHERE id=? AND (error IS NULL OR error LIKE ?)",
        (note(numbers), document_id, f"{_NOTE}%"),
    )
    conn.commit()


# ---- reading ---------------------------------------------------------------------------------------------------------


async def _transcribe(endpoint: tuple[str, str], picture: str, headers, said: list[str]) -> None:
    import httpx

    base_url, model = endpoint
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{picture}"}},
                    {"type": "text", "text": _PROMPT},
                ],
            }
        ],
        "max_tokens": config.OCR_MAX_TOKENS,
        "temperature": 0.0,
        "stream": True,
        # A thinking model would spend the page's words on its thoughts.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    # trust_env=False: the model is on this computer, whatever proxy the environment names.
    async with (
        httpx.AsyncClient(trust_env = False, timeout = _PAGE_SECONDS) as client,
        client.stream(
            "POST", f"{base_url}/v1/chat/completions", json = payload, headers = headers
        ) as answer,
    ):
        answer.raise_for_status()
        async for line in answer.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            choices = json.loads(line[6:]).get("choices") or [{}]
            said.append((choices[0].get("delta") or {}).get("content") or "")


def _ask(endpoint: tuple[str, str], picture: str, give_up: Callable[[], bool]) -> Optional[str]:
    """The model's transcription, None when a chat came first: leaving closes the connection, and the model
    stops there. What is written when the time ends is kept."""

    async def ask() -> Optional[str]:
        said: list[str] = []
        until = time.monotonic() + _PAGE_SECONDS
        task = asyncio.create_task(
            _transcribe(endpoint, picture, captioner._vision_auth_headers(), said)
        )
        try:
            while not (await asyncio.wait({task}, timeout = 0.5))[0]:
                if give_up():
                    return None
                if time.monotonic() > until:
                    return "".join(said)
            task.result()
            return "".join(said)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions = True)

    with captioner._direct_llama_slot():
        text = asyncio.run(ask())
    return None if text is None else captioner._collapse_runaway(text.strip())


def _chat_busy() -> bool:
    from . import folder_sync
    return folder_sync._local_chat_busy()


def _wait_for_quiet(job: _Job) -> None:
    quiet_since = time.monotonic()
    while True:
        if job.stop.is_set() or account_is_retired():
            raise _Stopped
        if _chat_busy():
            quiet_since = time.monotonic()
        elif time.monotonic() - quiet_since >= _QUIET_SECONDS:
            return
        job.stop.wait(1.0)


def _documents(conn) -> list[dict]:
    """Documents with pages to read, or never looked at, newest first."""
    rows = conn.execute(
        "SELECT id, scope, sha256, stored_path, embedding_model, pages_to_read FROM documents d "
        "WHERE status='completed' AND lower(filename) LIKE '%.pdf' "
        "AND (pages_to_read IS NULL OR pages_to_read != '[]') AND NOT EXISTS "
        "(SELECT 1 FROM linked_folder_retired_scopes r WHERE r.scope=d.scope) "
        "ORDER BY created_at DESC, rowid DESC"
    )
    return [dict(row) for row in rows]


def _look_at(conn, document: dict) -> list[int]:
    """The pages to read of a document indexed before anybody asked."""
    text: dict[int, str] = {}
    for row in conn.execute(
        "SELECT page_number, text FROM chunks WHERE document_id=? ORDER BY chunk_index",
        (document["id"],),
    ):
        text[row["page_number"]] = f"{text.get(row['page_number'], '')} {row['text']}"
    return _worth_reading(drawn_pages(document["stored_path"]), lambda number: text.get(number, ""))


def _rewrite(conn, document: dict) -> bool:
    """Index the document again with what was read, keeping its id. False when it changed meanwhile."""
    from . import ingestion

    path, model = document["stored_path"], config.effective_embedding_model()
    known = readings(conn, document["sha256"])
    pages = [
        _with_reading(page, known[page.page_number]) if known.get(page.page_number) else page
        for page in parsers.parse(path)
    ]
    chunks = chunking.chunk_pages(
        pages,
        max_tokens = embeddings.chunk_tokens(model),
        overlap = config.CHUNK_OVERLAP,
        count = embeddings.token_counter(model),
    )
    if not chunks:
        return False
    vectors, identity = ingestion._embed_all([c.text for c in chunks], model, lambda *_: None)
    try:
        from . import locators
        regions = locators.pdf_regions_for_chunks(path, pages, chunks)
    except Exception:  # noqa: BLE001 - the passage is shown without its place on the page
        regions = None
    return store.replace_document_text(conn, document, chunks, vectors, identity, model, regions)


def _read_document(job: _Job, conn, document: dict, failures: list[int]) -> None:
    wanted = json.loads(document["pages_to_read"])
    known = readings(conn, document["sha256"])
    for number in wanted:
        while number not in known:
            _wait_for_quiet(job)
            endpoint = captioner.vision_endpoint()
            if endpoint is None:
                raise _Stopped
            picture = page_drawing.draw(document["stored_path"], number).get("picture")
            if not picture:
                known[number] = ""
                break
            try:
                text = _ask(endpoint, picture, lambda: job.stop.is_set() or _chat_busy())
            except Exception:  # noqa: BLE001 - the model was unloaded, or does not take pictures after all
                logger.info("page %s was not read", number, exc_info = True)
                failures.append(number)
                if len(failures) >= _MAX_FAILURES:
                    raise _Stopped from None
                continue
            if text is None:
                continue
            failures.clear()
            known[number] = text
            _keep(conn, document["sha256"], number, text)
    if any(known.get(number) for number in wanted) and not _rewrite(conn, document):
        # Changed, deleted or written by another model meanwhile: the readings are kept for its next turn.
        return
    remember(conn, document["id"], [])


def _next_document(job: _Job, conn, seen: set[str]) -> Optional[dict]:
    """The one with the fewest pages left: a lesson by hand before a book of slides."""
    waiting = []
    for document in _documents(conn):
        # A linked folder may not be there today.
        if document["id"] in seen or not os.path.isfile(document["stored_path"] or ""):
            continue
        if document["pages_to_read"] is None:
            if job.stop.is_set() or account_is_retired():
                raise _Stopped
            wanted = _look_at(conn, document)
            remember(conn, document["id"], wanted)
            document["pages_to_read"] = json.dumps(wanted)
        if document["pages_to_read"] != "[]":
            waiting.append(document)
    return min(waiting, key = lambda d: len(json.loads(d["pages_to_read"])), default = None)


def _run(job: _Job) -> None:
    seen: set[str] = set()
    failures: list[int] = []
    try:
        while not job.stop.is_set() and not account_is_retired():
            conn = rag_db.get_connection()
            try:
                document = _next_document(job, conn, seen)
                if document is None:
                    return
                seen.add(document["id"])
                _read_document(job, conn, document, failures)
            finally:
                conn.close()
    except _Stopped:
        pass
    except Exception:  # noqa: BLE001 - tried again at the next search
        logger.warning("reading pages from their pictures stopped", exc_info = True)


def start() -> bool:
    """Read what is left, if a model that sees is loaded and nobody is reading. Called after every search and
    every new document; costs a look at a dictionary when there is nothing to do."""
    if not config.READ_PAGES or account_is_retired() or captioner.vision_endpoint() is None:
        return False
    key = account_key("page-reading")
    with _lock:
        job = _jobs.get(key)
        if job is not None and job.thread is not None and job.thread.is_alive():
            return False
        job = _jobs[key] = _Job()
        job.thread = account_thread(target = _run, args = (job,), name = "rag-page-reading", daemon = True)
        job.thread.start()
    return True


def left_to_read(conn) -> dict:
    """How many pages of how many documents wait for the model."""
    rows = [json.loads(d["pages_to_read"]) for d in _documents(conn) if d["pages_to_read"]]
    return {"documents": len(rows), "pages": sum(len(pages) for pages in rows)}


def progress() -> dict:
    """What the "Lavori" page says: a card at work with no chat open must not be a riddle."""
    with _lock:
        job = _jobs.get(account_key("page-reading"))
    reading = job is not None and job.thread is not None and job.thread.is_alive()
    if not reading:
        return {"reading": False, "documents": 0, "pages": 0}
    conn = rag_db.get_connection()
    try:
        return {"reading": True, **left_to_read(conn)}
    finally:
        conn.close()


def retire_account_reading() -> None:
    """Stop this account's reading before its storage moves."""
    key = account_key("page-reading")
    with _lock:
        job = _jobs.get(key)
    if job is None or job.thread is None:
        return
    job.stop.set()
    if job.thread is not threading.current_thread():
        job.thread.join(timeout = _RETIRE_JOIN_SECONDS)
        if job.thread.is_alive():
            raise RuntimeError("Retired account page reading has not stopped")
    with _lock:
        _jobs.pop(key, None)
