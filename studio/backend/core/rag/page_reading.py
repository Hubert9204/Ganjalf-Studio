# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: pages the search cannot find because their text is a drawing, read by the loaded model.

Lecture notes written by hand on a tablet, and slides saved as outlines, open and look right but hold no text, or
a printed footer and nothing else: the index had the footer, and said the document was read. Such pages are
remembered with their document, and the vision model that is loaded reads them one at a time while no chat is
working; a chat that starts stops the page at once. What was read is kept by the fingerprint of the file, so no
page is read twice, whatever is re-indexed, moved or interrupted. Only the model on this computer is asked.

Only an answer the model ended by itself is a page read. One cut by the time, by its length or by the connection keeps
its words, is marked as a part, and is tried again with more of both; so is a page that could not be drawn. After
three tries, counted in the database, the document says which pages were read in part or not at all.

A reading is added to a page, it takes the place of nothing: a model that writes 4.7 kΩ for 47 kΩ is as sure of itself
as one that is right. What is printed stays word for word. Where the reading gives another value, sign, unit or a
"not" the page does not have, that is written in the passage beside the value, and beside the document. What OCR read
and the reading does not say, however odd its words, stays in a passage of its own."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import re
import threading
import time
from typing import Callable, Iterable, Optional

from core.account_jobs import account_is_retired, account_key, job_accounts
from core.rag import account_db as rag_db
from utils.account_context import AccountContext, account_thread, current_account, run_as
from utils.paths import storage_roots

from . import captioner, chunking, config, embeddings, page_agreement, page_drawing, parsers, store

logger = logging.getLogger(__name__)

# A page with this many printed letters is found by them.
_ENOUGH_LETTERS = 200
# Of the page, in cells, touched by strokes, shapes and pictures that no text explains.
_CELLS = (24, 32)
_DRAWN_SHARE = 0.08
_BACKGROUND_SHARE = 0.6
_AT_ONCE = 20
# With this share of its pages to read, a document cannot be searched at all.
_MOSTLY_DRAWN = 0.9
_LONG_SCAN = 60
_QUIET_SECONDS = 20.0
# While the engine looks at a picture nothing stops it, and a message that comes then waits for the end of it: a
# moment on a graphics card, half a minute on a processor. Seen live: 33 seconds before the first word, at almost
# every message, since twenty seconds is less than one takes to read an answer. The slower it is, the longer the quiet.
_QUIET_TIMES = 6
_MOST_QUIET_SECONDS = 300.0
# Somebody has begun to write: no page is begun, and the one under way is left.
_WRITING_SECONDS = 30.0
_PAGE_SECONDS = 240.0
# Of one page: each time with twice the time and the length. Kept across restarts.
_MAX_TRIES = 3
# Of different pages in a row: it is the model, not the page.
_MAX_FAILURES = 3
_RETIRE_JOIN_SECONDS = 10.0

_PROMPT = (
    "Transcribe this page of course notes for a search index, in the language it is written in. Copy everything "
    "that is written, by hand or printed, in reading order: titles, sentences, labels of drawings and of axes, "
    "tables row by row, formulas as plain text (V_TH, sqrt(2*q), 10^-3). Then add one line that starts with "
    "'Figure:' for each drawing or graph, saying what it shows. Write [?] for what you cannot read: do not "
    "guess it. Write nothing else, and nothing at all if the page is blank."
)
_TO_READ = "Pages still to read from their picture, when no chat is working: "
_IN_PART = "Pages read only in part: "
_NOT_READ = "Pages that could not be read: "
_DIFFERS = "Pages where the reading of the picture and the printed text differ: "
# Written by the indexing for pages neither a model nor Tesseract could read.
_NOT_READ_BY_OCR = re.compile(r"(Pages not read: )(\d+(?:, \d+)*)")
NOT_READ_YET = "[Page not read yet: it is handwriting or a drawing]"
# In the text of a page: our reading, up to the descriptions of figures (captioner.splice_captions) or the end.
_FIGURE = re.compile(r"\n*\[Figure on page \d+: .*?\](?=\s*\[Figure on page |\s*\Z)", re.DOTALL)
_READING = re.compile(
    r"\n*\[Read from the picture of the page(?:, [^\]\n]*)?\]\n.*?(?=\n\n\[Figure on page \d+: |\Z)",
    re.DOTALL,
)
_OCR_HEAD = "[Other text OCR read on this page, not in the reading: some of it may be wrong]"
_OCR_TEXT = re.compile(r"\n*" + re.escape(_OCR_HEAD) + r"\n?(.*)\Z", re.DOTALL)
# With fewer passages, a word that no other has is no sign of a word misread.
_ENOUGH_PASSAGES = 500
_WORD = re.compile(r"[^\W\d_]{3,}")
_NUMBER = re.compile(r"\w*\d\w*")
_VOWEL = re.compile(r"[aeiouyàèéìòù]", re.IGNORECASE)

_jobs: dict[str, "_Job"] = {}
_lock = threading.Lock()
_round: Optional[threading.Thread] = None
# How long the engine last looked at a picture before its first word, of any account: the engine is one.
_looking_seconds = 0.0
_writing_until = 0.0


def quiet_seconds() -> float:
    return max(_QUIET_SECONDS, min(_MOST_QUIET_SECONDS, _QUIET_TIMES * _looking_seconds))


def somebody_writes() -> None:
    """A message is being written, by anybody: the engine must be free when it comes."""
    global _writing_until
    _writing_until = time.monotonic() + _WRITING_SECONDS


class _Stopped(Exception):
    pass


class _Job:
    def __init__(self) -> None:
        self.stop = threading.Event()
        self.thread: Optional[threading.Thread] = None
        # Since when no chat has been seen at work: looked at while waiting and while the model reads.
        self.quiet_since = time.monotonic()

    def chat_busy(self) -> bool:
        busy = _chat_busy() or time.monotonic() < _writing_until
        if busy:
            self.quiet_since = time.monotonic()
        return busy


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
    """What is known of each page, whole or in part."""
    rows = conn.execute(
        "SELECT page, text FROM page_readings WHERE sha256=? AND text!=''", (sha256,)
    )
    return {row["page"]: row["text"] for row in rows}


def _whole(conn, sha256: str) -> set[int]:
    rows = conn.execute("SELECT page FROM page_readings WHERE sha256=? AND complete=1", (sha256,))
    return {row["page"] for row in rows}


def _given_up(conn, sha256: str) -> dict[int, str]:
    """The pages tried as often as they are, with the part that was read, or nothing."""
    rows = conn.execute(
        "SELECT page, text FROM page_readings WHERE sha256=? AND complete=0 AND tries>=?",
        (sha256, _MAX_TRIES),
    )
    return {row["page"]: row["text"] for row in rows}


def _differing(conn, sha256: str) -> list[int]:
    rows = conn.execute("SELECT page FROM page_readings WHERE sha256=? AND differs=1", (sha256,))
    return [row["page"] for row in rows]


def _tries(conn, sha256: str, page: int) -> int:
    row = conn.execute(
        "SELECT tries FROM page_readings WHERE sha256=? AND page=?", (sha256, page)
    ).fetchone()
    return row["tries"] if row else 0


def _keep(
    conn,
    sha256: str,
    page: int,
    text: str,
    complete: bool,
    tries: int = 1,
) -> None:
    """A part never takes the place of a whole page, nor of a longer part."""
    conn.execute(
        "INSERT INTO page_readings(sha256, page, text, complete, tries) VALUES(?,?,?,?,?) "
        "ON CONFLICT(sha256, page) DO UPDATE SET tries=tries+excluded.tries, "
        "text=CASE WHEN excluded.complete>complete OR (excluded.complete=complete AND "
        "length(excluded.text)>length(text)) THEN excluded.text ELSE text END, "
        "complete=max(complete, excluded.complete), differs=NULL",
        (sha256, page, text, int(complete), tries),
    )
    conn.commit()


def keep(
    conn,
    sha256: Optional[str],
    texts: dict[int, str],
    cut: Iterable[int] = (),
) -> None:
    """What the model read while the document was being indexed; ``cut``: the pages it did not end."""
    parts = set(cut)
    for page, text in texts.items() if sha256 else ():
        if text.strip():
            _keep(conn, sha256, page, text, page not in parts, tries = 0)


# ---- a page, with what was read of it --------------------------------------------------------------------------------


def _printed(path: str, numbers: Iterable[int]) -> dict[int, str]:
    """The text the PDF itself holds, apart from what OCR, a caption or a model added."""
    import pymupdf
    try:
        with parsers.MUPDF_LOCK, pymupdf.open(path) as doc:
            return {n: doc[n - 1].get_text("text") or "" for n in numbers if n <= doc.page_count}
    except Exception:  # noqa: BLE001 - then nothing is known to be printed, and nothing is dropped for it
        return {}


def _known_words(conn, words: set[str], own: Iterable[str]) -> Optional[set[str]]:
    """Those of the words that other passages of the index say too; None when it is too small to tell."""
    if conn.execute("SELECT count(*) FROM chunks").fetchone()[0] < _ENOUGH_PASSAGES:
        return None
    mine = json.dumps(list(own))
    return {
        word
        for word in words
        if conn.execute(
            "SELECT 1 FROM chunks_fts WHERE chunks_fts MATCH ? "
            "AND chunk_id NOT IN (SELECT value FROM json_each(?)) LIMIT 1",
            (f'"{word}"', mine),
        ).fetchone()
    }


def _words(text: str) -> list[str]:
    return [word.lower() for word in _WORD.findall(text)]


def _apart(
    conn, own: str, reading: str, printed: str, chunk_ids: Iterable[str]
) -> tuple[list[str], list[str], dict[int, list[str]], bool]:
    """The lines a page had, beside a reading of it: those that stay as they are; those of OCR that may be wrong;
    what to write beside which lines of the reading; whether it is print that the reading does not agree with.

    Only a line of OCR that the reading says too, to the last sign, is left out: print is what can be verified.
    What Tesseract makes of handwriting looks like words ("Paorory"), but no other page of the index has them. Nor
    may it have a rare term, so such a line is put apart and not dropped."""
    said, on_page = page_agreement.Text(reading), page_agreement.Text(printed)
    their_words, printed_words = set(_words(reading)), set(_words(printed))
    known = _known_words(conn, set(_words(own)) - their_words - printed_words, chunk_ids)
    stay, doubtful, beside, differs = [], [], {}, False
    lines = [
        (line, [token for _, part in page_agreement.Text(line).lines for token in part])
        for line in own.splitlines()
    ]
    lines = [(line, tokens) for line, tokens in lines if tokens]
    for i, (line, tokens) in enumerate(lines):
        is_print = on_page.holds(tokens)
        before = lines[i - 1][1][-1] if i else None
        after = lines[i + 1][1][0] if i + 1 < len(lines) else None
        if said.says(tokens, before, after):
            if is_print:
                stay.append(line)
            continue
        other = page_agreement.disagreement(tokens, said)
        if other is not None:
            whose = "the printed text says" if is_print else "OCR read"
            beside.setdefault(other, []).append(f"{whose}: {line.strip()}")
            differs = differs or is_print
        if is_print:
            stay.append(line)
            continue
        solid = sum(c.isalnum() for c in line) / len("".join(line.split()))
        words = _words(line)
        if not words and solid < 0.4:
            continue  # The dots and bars of a drawing.
        right = [
            word in printed_words or word in their_words or known is None or word in known
            for word in words
        ]
        if other is None and (sum(right) >= 0.7 * len(words) if words else solid >= 0.7):
            stay.append(line)
        else:
            doubtful.append(line)
    return stay, doubtful, beside, differs


def _composed(
    conn,
    text: str,
    reading: str,
    whole: bool,
    printed: str,
    chunk_ids: Iterable[str] = (),
) -> tuple[str, bool]:
    """The text of a page with what was read of it, and whether print and reading differ. A reading already there is
    replaced, everything else that was acquired (print, OCR, descriptions of figures) stays."""
    apart = _OCR_TEXT.search(text)
    rest = _OCR_TEXT.sub("", text)
    composed_before = _READING.search(rest) is not None
    rest = _READING.sub("", rest)
    figures = "\n\n".join(found.strip() for found in _FIGURE.findall(rest))
    own = _FIGURE.sub("", rest).strip()
    if NOT_READ_YET in own:
        own = ""
    if not page_agreement.Text(printed).holds(page_agreement.Text(reading).tokens):
        # Read by the same model while the document was being indexed: whole lines, never a piece of one.
        own = f"\n{own}\n".replace(f"\n{reading}\n", "\n").strip()
    if composed_before:
        # The first versions left out print that the reading seemed to say.
        there = page_agreement.Text(own)
        for line in printed.splitlines():
            if not there.holds(page_agreement.Text(line).tokens):
                own = f"{own}\n{line}".strip()
    had = "\n".join(filter(None, [own, apart and apart[1].strip()]))
    stay, doubtful, beside, differs = _apart(conn, had, reading, printed, chunk_ids)
    if not whole:
        # A part says nothing of the lines it does not have.
        stay, doubtful = own.splitlines(), apart[1].splitlines() if apart else []
    lines = [
        f"{line} [{'; '.join(beside[number])}. Look at the page]" if number in beside else line
        for number, line in enumerate(reading.splitlines())
    ]
    head = "Read from the picture of the page"
    head += "" if whole else ", only in part"
    head += ", it differs from the rest of the page where noted" if beside else ""
    parts = ["\n".join(stay).strip(), figures, f"[{head}]\n" + "\n".join(lines)]
    if doubtful:
        parts.append(f"{_OCR_HEAD}\n" + "\n".join(doubtful))
    return "\n\n".join(filter(None, parts)), differs


def _set_differs(conn, sha256: str, found: dict[int, bool]) -> None:
    conn.executemany(
        "UPDATE page_readings SET differs=? WHERE sha256=? AND page=?",
        [(int(differs), sha256, page) for page, differs in found.items()],
    )
    conn.commit()


def passages(pages: list, **options) -> list:
    """The passages of these pages, where doubtful OCR never shares one with what is known to be on the page."""
    parts, places = [], []
    for index, page in enumerate(pages):
        cut = _OCR_TEXT.search(page.text or "")
        ends = [cut.start(), cut.start() + cut[0].index("[")] if cut else []
        for start, end in [(0, ends[0]), (ends[1], None)] if cut else [(0, None)]:
            text = (page.text or "")[start:end]
            parts.append(dataclasses.replace(page, text = text, char_count = len(text)))
            places.append((index, start))
    out = []
    for chunk in chunking.chunk_pages(parts, **options):
        index, start = places[chunk.source_page_index]
        out.append(
            dataclasses.replace(
                chunk,
                source_page_index = index,
                page_char_start = chunk.page_char_start + start,
                page_char_end = chunk.page_char_end + start,
            )
        )
    return out


def with_readings(conn, sha256: Optional[str], path: str, pages: list) -> list:
    """The pages of a document being indexed, with what is known of them. Last, after OCR and captions."""
    if not config.READ_PAGES or not sha256:
        return pages
    known, whole = readings(conn, sha256), _whole(conn, sha256)
    printed = _printed(path, sorted(known))
    out, found = [], {}
    for page in pages:
        number = page.page_number
        if number in known:
            text, found[number] = _composed(
                conn, page.text or "", known[number], number in whole, printed.get(number, "")
            )
            page = parsers.Page(text = text, page_number = number, char_count = len(text))
        out.append(page)
    _set_differs(conn, sha256, found)
    return out


def look(conn, sha256: Optional[str], path: str, pages: list) -> tuple[set[int], list[int]]:
    """Of a document being indexed: the pages something is known of, and those to read."""
    if not config.READ_PAGES or not sha256:
        return set(), []
    # The file was given again: what could not be read has its tries again.
    conn.execute("UPDATE page_readings SET tries=0 WHERE sha256=? AND complete=0", (sha256,))
    conn.commit()
    drawn = set(drawn_pages(path)) | {p.page_number for p in pages if p.needs_ocr}
    own = {page.page_number: page.text or "" for page in pages}
    missing = _wanted(
        conn, sha256, drawn - _whole(conn, sha256), lambda number: own.get(number, "")
    )
    return set(readings(conn, sha256)), missing


def _wanted(conn, sha256: str, drawn: Iterable[int], text: Callable[[int], str]) -> list[int]:
    """The drawn pages worth a model's time, and every page whose reading was begun and not ended: how well its
    text looks says nothing of the part that is missing."""
    begun = conn.execute("SELECT page FROM page_readings WHERE sha256=? AND complete=0", (sha256,))
    return sorted({*_worth_reading(drawn, text), *(row["page"] for row in begun)})


# ---- what the user is told -------------------------------------------------------------------------------------------


def _listed(what: str, pages: Iterable[int]) -> str:
    numbers = sorted(pages)
    more = f" (and {len(numbers) - 20} more)" if len(numbers) > 20 else ""
    return f"{what}{', '.join(map(str, numbers[:20]))}{more}" if numbers else ""


def _note(conn, sha256: str, missing: list[int], error: Optional[str]) -> Optional[str]:
    """What is said beside the document. Another part's note comes first and stays; ours, always last, are written
    anew. "Pages not read" of the indexing loses the pages that ours speak of, or that were read."""
    lost = _given_up(conn, sha256)
    others = error or ""
    ours = [others.find(one) for one in (_TO_READ, _IN_PART, _NOT_READ, _DIFFERS) if one in others]
    if ours:
        others = others[: min(ours)].rstrip(" .")
    spoken_of = {*missing, *lost, *_whole(conn, sha256)}

    def still(found: re.Match) -> str:
        return _listed(found[1], {int(n) for n in re.findall(r"\d+", found[2])} - spoken_of)

    others = _NOT_READ_BY_OCR.sub(still, others).strip(" .")
    said = [
        others,
        _listed(_TO_READ, missing),
        _listed(_IN_PART, (page for page, text in lost.items() if text)),
        _listed(_NOT_READ, (page for page, text in lost.items() if not text)),
        _listed(_DIFFERS, _differing(conn, sha256)),
    ]
    return ". ".join(filter(None, said)) or None


def remember(conn, document_id: str, missing: Iterable[int]) -> None:
    """The pages left, and the same said to the user beside the document."""
    numbers = sorted(missing)
    row = conn.execute("SELECT sha256, error FROM documents WHERE id=?", (document_id,)).fetchone()
    if row is None:
        return
    conn.execute(
        "UPDATE documents SET pages_to_read=?, error=? WHERE id=?",
        (json.dumps(numbers), _note(conn, row["sha256"], numbers, row["error"]), document_id),
    )
    conn.commit()


# ---- reading ---------------------------------------------------------------------------------------------------------


class _Answer:
    def __init__(self) -> None:
        self.words: list[str] = []
        self.finish: Optional[str] = None
        self.last: Optional[dict] = None

    @property
    def text(self) -> str:
        return captioner._collapse_runaway("".join(self.words).strip())

    @property
    def complete(self) -> bool:
        """The model ended it, and said something: a page is asked about because something is drawn on it."""
        return self.finish == "stop" and bool(self.text)


async def _transcribe(
    endpoint: tuple[str, str], picture: str, headers, answer: _Answer, tokens: int, seconds: float
) -> None:
    import httpx

    global _looking_seconds
    asked = time.monotonic()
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
        "max_tokens": tokens,
        "temperature": 0.0,
        "stream": True,
        # A thinking model would spend the page's words on its thoughts.
        "chat_template_kwargs": {"enable_thinking": False},
        **captioner.SAY_SLOT,
    }
    # trust_env=False: the model is on this computer, whatever proxy the environment names.
    async with (
        httpx.AsyncClient(trust_env = False, timeout = seconds) as client,
        client.stream(
            "POST", f"{base_url}/v1/chat/completions", json = payload, headers = headers
        ) as stream,
    ):
        stream.raise_for_status()
        async for line in stream.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            piece = json.loads(line[6:])
            choice = (piece.get("choices") or [{}])[0]
            if "__verbose" in piece:
                answer.last = piece
            if asked:
                _looking_seconds, asked = time.monotonic() - asked, 0.0
            answer.words.append((choice.get("delta") or {}).get("content") or "")
            answer.finish = choice.get("finish_reason") or answer.finish


def _ask(
    endpoint: tuple[str, str],
    picture: str,
    give_up: Callable[[], bool],
    tries: int = 0,
) -> Optional[_Answer]:
    """The model's transcription, None when a chat came first: leaving closes the connection, and the model
    stops there. An answer cut by the time or by the connection has its words and is not complete."""
    seconds, tokens = _PAGE_SECONDS * 2**tries, config.OCR_MAX_TOKENS * 2**tries

    async def ask() -> Optional[_Answer]:
        answer = _Answer()
        until = time.monotonic() + seconds
        task = asyncio.create_task(
            _transcribe(
                endpoint, picture, captioner._vision_auth_headers(), answer, tokens, seconds
            )
        )
        try:
            while not (await asyncio.wait({task}, timeout = 0.5))[0]:
                if give_up():
                    return None
                if time.monotonic() > until:
                    return answer
            try:
                task.result()
            except Exception:
                if not answer.text:
                    raise
                logger.info("the answer about a page broke off", exc_info = True)
            return answer
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions = True)

    with captioner._direct_llama_slot():
        answer = asyncio.run(ask())
        if answer is not None and answer.finish:
            captioner.forget_picture(endpoint[0], answer.last)
        return answer


def _chat_busy() -> bool:
    from . import folder_sync
    return folder_sync._local_chat_busy()


def _wait_for_quiet(job: _Job) -> None:
    """Until no chat has worked for a while. Between two pages with none in the meantime there is nothing to
    wait for: the twenty seconds were a third of the time of each page."""
    while True:
        if job.stop.is_set() or account_is_retired():
            raise _Stopped
        if not job.chat_busy() and time.monotonic() - job.quiet_since >= quiet_seconds():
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


def _page_text(rows: list[dict]) -> str:
    """A page put together again from its passages, which overlap."""
    out, end = "", None
    for row in rows:
        text, start = row["text"], row["page_char_start"]
        if out and start is not None and end is not None:
            text = text[end - start :] if start < end else f"\n{text}"
        elif out:
            # Indexed before the offsets were kept: what the last passage ends with and this one begins with.
            most = min(len(out), len(text))
            text = text[next((n for n in range(most, 0, -1) if out.endswith(text[:n])), 0) :]
        out += text
        end = row["page_char_end"] if row["page_char_end"] is not None else end
    return out


def _look_at(conn, document: dict) -> list[int]:
    """The pages to read of a document indexed before anybody asked."""
    drawn = drawn_pages(document["stored_path"])
    rows = store.page_chunks(conn, document["id"], drawn)
    return _wanted(conn, document["sha256"], drawn, lambda number: _page_text(rows.get(number, [])))


def _write(conn, document: dict, numbers: Iterable[int]) -> bool:
    """Put what was read of these pages in the index. The other pages, with what OCR and the descriptions of
    figures gave them, are neither written nor embedded again. False when the document changed meanwhile."""
    from . import ingestion

    path, model, sha256 = (
        document["stored_path"],
        config.effective_embedding_model(),
        document["sha256"],
    )
    known, whole = readings(conn, sha256), _whole(conn, sha256)
    numbers = sorted(known.keys() & set(numbers))
    before = store.page_chunks(conn, document["id"], numbers)
    printed = _printed(path, numbers)
    pages, found = [], {}
    for number in numbers:
        rows = before.get(number, [])
        old = _page_text(rows)
        text, found[number] = _composed(
            conn,
            old,
            known[number],
            number in whole,
            printed.get(number, ""),
            [row["id"] for row in rows],
        )
        if text.split() != old.split():
            pages.append(parsers.Page(text = text, page_number = number, char_count = len(text)))
    if not pages:
        _set_differs(conn, sha256, found)
        return True
    chunks = passages(
        pages,
        max_tokens = embeddings.chunk_tokens(model),
        overlap = config.CHUNK_OVERLAP,
        count = embeddings.token_counter(model),
    )
    # The place of the page in the document, not in the few written now.
    chunks = [
        dataclasses.replace(chunk, source_page_index = chunk.page_number - 1) for chunk in chunks
    ]
    vectors, identity = ingestion._embed_all([c.text for c in chunks], model, lambda *_: None)
    try:
        from . import locators

        placed = {page.page_number: page for page in pages}
        whole_document = [placed.get(n, parsers.Page("", n)) for n in range(1, max(placed) + 1)]
        regions = locators.pdf_regions_for_chunks(path, whole_document, chunks)
    except Exception:  # noqa: BLE001 - the passage is shown without its place on the page
        regions = None
    old_rows = {page.page_number: before.get(page.page_number, []) for page in pages}
    if not store.replace_pages(conn, document, old_rows, chunks, vectors, identity, model, regions):
        return False
    _set_differs(conn, sha256, found)
    return True


def _read_page(
    job: _Job, conn, document: dict, number: int, failures: list[tuple[str, int]]
) -> None:
    """One try of one page; what came of it is in the database when this returns."""
    import httpx

    sha256 = document["sha256"]
    tries = _tries(conn, sha256, number)
    while True:
        _wait_for_quiet(job)
        endpoint = captioner.vision_endpoint()
        if endpoint is None:
            raise _Stopped
        picture = page_drawing.draw(
            document["stored_path"], number, seconds = page_drawing.SECONDS * 2**tries
        ).get("picture")
        if not picture:
            logger.info("page %s was not drawn, try %d", number, tries + 1)
            _keep(conn, sha256, number, "", False)
            return
        try:
            answer = _ask(endpoint, picture, lambda: job.stop.is_set() or job.chat_busy(), tries)
        except httpx.ConnectError:
            raise _Stopped from None  # The model was unloaded: no fault of the page.
        except Exception:  # noqa: BLE001 - this page, or a model that does not take pictures after all
            logger.info("page %s was not read, try %d", number, tries + 1, exc_info = True)
            _keep(conn, sha256, number, "", False)
            failures.append((sha256, number))
            if len(failures) >= _MAX_FAILURES:
                conn.executemany(
                    "UPDATE page_readings SET tries=max(0, tries-1) WHERE sha256=? AND page=?",
                    failures,
                )
                conn.commit()
                raise _Stopped from None
            return
        if answer is None:
            continue
        failures.clear()
        _keep(conn, sha256, number, answer.text, answer.complete)
        return


def _read_document(job: _Job, conn, document: dict, failures: list[tuple[str, int]]) -> None:
    """One try of each page left. Then the pages read, parts included, are put in the index."""
    sha256, wanted = document["sha256"], json.loads(document["pages_to_read"])
    for number in wanted:
        if number not in _whole(conn, sha256) and _tries(conn, sha256, number) < _MAX_TRIES:
            _read_page(job, conn, document, number, failures)
    if not _write(conn, document, wanted):
        # Changed, deleted or written by another model meanwhile: the readings are kept for its next turn.
        return
    done = _whole(conn, sha256) | _given_up(conn, sha256).keys()
    remember(conn, document["id"], [number for number in wanted if number not in done])


def _at_hand(documents: Iterable[dict]) -> list[dict]:
    """A linked folder may not be there today; and a document of another model is re-embedded first."""
    identity = embeddings.embedding_identity(config.effective_embedding_model())
    return [
        document
        for document in documents
        if os.path.isfile(document["stored_path"] or "")
        and config.embedding_identity_matches(document["embedding_model"], identity)
    ]


def _compose_again(job: _Job) -> None:
    """Pages whose reading was put in the index by a version that left out what it took for a repetition. The
    reading is kept, so no model is asked: the print of the page comes back, and is compared with it."""
    conn = rag_db.get_connection()
    try:
        rows = conn.execute(
            "SELECT d.*, (SELECT json_group_array(r.page) FROM page_readings r "
            "WHERE r.sha256=d.sha256 AND r.differs IS NULL AND r.text!='') AS pages FROM documents d "
            "WHERE d.status='completed' AND d.sha256 IN "
            "(SELECT sha256 FROM page_readings WHERE differs IS NULL AND text!='')"
        ).fetchall()
        for document in _at_hand(map(dict, rows)):
            if job.stop.is_set() or account_is_retired():
                raise _Stopped
            pages = [
                page
                for page, rows in store.page_chunks(
                    conn, document["id"], json.loads(document["pages"])
                ).items()
                if any("[Read from the picture of the page" in row["text"] for row in rows)
            ]
            if pages and _write(conn, document, pages):
                left = json.loads(document["pages_to_read"] or "[]")
                if document["pages_to_read"] is not None:
                    remember(conn, document["id"], left)
    finally:
        conn.close()


def _next_document(job: _Job, conn, seen: set[str]) -> Optional[dict]:
    """First those nobody can search, a lesson all by hand; then slides, which have their titles at least. Among
    them, the one with the fewest pages left."""
    waiting = []
    for document in _at_hand(_documents(conn)):
        if document["id"] in seen:
            continue
        if document["pages_to_read"] is None:
            if job.stop.is_set() or account_is_retired():
                raise _Stopped
            wanted = _look_at(conn, document)
            remember(conn, document["id"], wanted)
            document["pages_to_read"] = json.dumps(wanted)
        if document["pages_to_read"] != "[]":
            waiting.append(document)

    def turn(document: dict) -> tuple[bool, int]:
        left = len(json.loads(document["pages_to_read"]))
        last = conn.execute(
            "SELECT max(page_number) FROM chunks WHERE document_id=?", (document["id"],)
        ).fetchone()[0]
        return left < _MOSTLY_DRAWN * (last or 0), left

    return min(waiting, key = turn, default = None)


def _run(job: _Job) -> None:
    # Pages the model failed on, in a row.
    failures: list[tuple[str, int]] = []
    try:
        _compose_again(job)
        # A pass is one try of every page; those that need another have it after the others had theirs.
        for _ in range(_MAX_TRIES):
            seen: set[str] = set()
            while not job.stop.is_set() and not account_is_retired():
                conn = rag_db.get_connection()
                try:
                    document = _next_document(job, conn, seen)
                    if document is None:
                        break
                    seen.add(document["id"])
                    _read_document(job, conn, document, failures)
                finally:
                    conn.close()
            # An error is not tried again at once: it may be the model, and pass by itself.
            if not seen or failures:
                return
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
    """How many pages of how many documents wait for the model. The list of a document is written when the
    model has gone through it, half an hour for a long one: the pages done meanwhile are taken off here."""
    left = []
    for document in _documents(conn):
        if document["pages_to_read"]:
            sha256 = document["sha256"]
            done = _whole(conn, sha256) | _given_up(conn, sha256).keys()
            left.append(len(set(json.loads(document["pages_to_read"])) - done))
    return {"documents": len(left), "pages": sum(left)}


def start_everybody() -> None:
    """After a model that sees was loaded: who loaded it first, then the others, one at a time. A guest's pages
    waited for the guest to search: 1,400 of them stood still for a night, and that first search went without."""
    global _round
    start()
    if not config.READ_PAGES or captioner.vision_endpoint() is None:
        return
    with _lock:
        if _round is not None and _round.is_alive():
            return
        _round = threading.Thread(
            target = _the_others, args = (current_account(),), name = "rag-page-round", daemon = True
        )
        _round.start()


def _the_others(first: AccountContext) -> None:
    run_as(first, _until_read)
    for account in job_accounts():
        if account.account_id == first.account_id:
            continue
        try:
            if run_as(account, _has_pages_to_read):
                run_as(account, start)
                run_as(account, _until_read)
        except Exception:  # noqa: BLE001 - one account's archive does not stop the others'
            logger.warning("the pages of an account were not read", exc_info = True)


def _until_read() -> None:
    with _lock:
        job = _jobs.get(account_key("page-reading"))
    if job is not None and job.thread is not None:
        job.thread.join()


def _has_pages_to_read() -> bool:
    if account_is_retired() or not storage_roots.rag_db_path().exists():
        return False
    conn = rag_db.get_connection()
    try:
        return (
            conn.execute(
                "SELECT 1 FROM documents WHERE status = 'completed' "
                "AND (pages_to_read IS NULL OR pages_to_read != '[]') LIMIT 1"
            ).fetchone()
            is not None
        )
    finally:
        conn.close()


def progress() -> dict:
    """What the "Lavori" page says: a card at work with no chat open must not be a riddle. Pages that wait for the turn
    of their account are said too: one waited for hours behind another's and saw nothing."""
    with _lock:
        job = _jobs.get(account_key("page-reading"))
        in_turn = _round is not None and _round.is_alive()
    reading = job is not None and job.thread is not None and job.thread.is_alive()
    if not reading and not (in_turn and _has_pages_to_read()):
        return {"reading": False, "documents": 0, "pages": 0}
    conn = rag_db.get_connection()
    try:
        return {"reading": reading, **left_to_read(conn)}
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
