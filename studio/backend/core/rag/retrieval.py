# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Lexical (FTS5) and dense (vec0 cosine) retrieval fused by Reciprocal Rank Fusion; dense_score is
kept so callers can apply a similarity floor."""

from __future__ import annotations

import contextlib
import contextvars
import logging
import re
import sqlite3
import time
from dataclasses import dataclass

from loggers import get_logger
from storage import word_stems

from . import config, embeddings, page_reading, reembed, rerank, store

logger = logging.getLogger(__name__)
written_log = get_logger(__name__)  # the plain one keeps only warnings in the file of the logs

_query_vectors: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "rag_query_vectors", default = None
)


@contextlib.contextmanager
def query_vector_memo():
    """Within the block, each (model, query) is encoded once; a nested entry shares the outer memo."""
    if _query_vectors.get() is not None:
        yield
        return
    token = _query_vectors.set({})
    try:
        yield
    finally:
        _query_vectors.reset(token)


@dataclass
class Hit:
    chunk_id: str
    score: float
    lexical_score: float | None = None
    dense_score: float | None = None
    # Set where rerank read it, with its place before that.
    rerank_score: float | None = None
    place_before: int | None = None


def retrieve_lexical(
    conn: sqlite3.Connection,
    scope: str | list[str],
    query: str,
    k: int | None = None,
    *,
    match_query: str | None = None,
    newest_first: bool = False,
    oldest_first: bool = False,
    documents: list[str] | None = None,
) -> list[Hit]:
    k = k or config.TOP_K_LEXICAL
    return [
        Hit(cid, s, lexical_score = s)
        for cid, s in store.search_lexical(
            conn,
            scope,
            query,
            k,
            match_query = match_query,
            newest_first = newest_first,
            oldest_first = oldest_first,
            documents = documents,
        )
    ]


def retrieve_dense(
    conn: sqlite3.Connection,
    scope: str | list[str],
    query: str,
    k: int | None = None,
    *,
    model_name: str | None = None,
    documents: list[str] | None = None,
) -> list[Hit]:
    k = k or config.TOP_K_DENSE
    effective = model_name or config.effective_embedding_model()
    memo = _query_vectors.get()
    key = (effective, query)
    if memo is not None and key in memo:
        vec, identity = memo[key]
    else:
        # Take identity from the encode, not the process: a concurrent ST failure may have swapped it.
        vectors, identity = embeddings.encode_with_identity(
            [query], model_name = effective, normalize = True
        )
        vec = vectors[0]
        if memo is not None:
            memo[key] = (vec, identity)
    _warn_once_on_untagged(conn)
    try:
        reembed.start_after_backend_change(identity)
    except Exception:  # noqa: BLE001 - re-embedding must never break retrieval
        logger.warning("could not start re-embedding after an embedder change", exc_info = True)
    try:
        page_reading.start()
    except Exception:  # noqa: BLE001 - nor must reading what is left
        logger.warning("could not start reading pages from their pictures", exc_info = True)
    return [
        Hit(cid, s, dense_score = s)
        for cid, s in store.search_dense(
            conn, scope, vec, k, embedding_model = identity, documents = documents
        )
    ]


_untagged_warned = False


def _warn_once_on_untagged(conn: sqlite3.Connection) -> None:
    """Warns once that untagged documents are served as current; reports rather than re-embeds unasked."""
    global _untagged_warned
    if _untagged_warned:
        return
    _untagged_warned = True
    try:
        stale = store.count_untagged_documents(conn)
    except Exception:  # noqa: BLE001 - a diagnostic must never break retrieval
        return
    if stale:
        logger.warning(
            "%d document(s) were indexed before the embedder was recorded; they are "
            "searched as if current. Re-upload them if dense results look wrong.",
            stale,
        )


# A passage with a third of what the question says counts in full: a name and little else.
_ENOUGH_WORDS = 1 / 3


def _word_weights(conn: sqlite3.Connection, query: str, hits: list[Hit]) -> dict[str, float]:
    """How much a passage found by its words counts next to one found by meaning. An Italian question put to
    English slides finds the Italian pages that say "which", "does" and "when": counted in full, as ranks alone
    do, they took half of the results."""
    texts = {
        cid: row["text"]
        for cid, row in store.chunks_by_id(conn, [h.chunk_id for h in hits]).items()
    }
    shares = store.words_covered(conn, query, texts)
    return {cid: min(1.0, share / _ENOUGH_WORDS) for cid, share in shares.items()}


# Words of nearly every sentence of one language and of no sentence of the other.
_ENGLISH = frozenset(
    "the of and is are to for with that this from which when can be as by it its an at or if not you we".split()
)
_ITALIAN = word_stems._ITALIAN
_WORDS = re.compile(r"[^\W\d_]+")
# The dense hits looked at to compare the two languages, and the most a language may be worth.
_COMPARED, _GROUP, _MOST_BIAS = 200, 20, 0.1


def language_of(text: str) -> str | None:
    """ "it", "en" or None for a formula, a name, another language."""
    words = _WORDS.findall(text[:4000].lower())
    italian, english = sum(w in _ITALIAN for w in words), sum(w in _ENGLISH for w in words)
    if max(italian, english) < 2 or italian == english:
        return None
    return "it" if italian > english else "en"


def _without_language_bias(conn: sqlite3.Connection, query: str, hits: list[Hit]) -> list[Hit]:
    """The embedder puts a passage in the language of the question before one that answers it in another: an
    Italian question found the Italian pages of any course before the English slide that says it. What the best of
    one language score more than the best of the other, as groups, is that preference, and is given back. The page
    that answers stands out in its own group and stays ahead."""
    asked = language_of(query)
    if asked is None:
        return hits
    texts = store.chunks_by_id(conn, [h.chunk_id for h in hits])
    foreign = [
        h.chunk_id in texts and language_of(texts[h.chunk_id]["text"]) not in (None, asked)
        for h in hits
    ]
    size = min(_GROUP, sum(foreign), len(hits) - sum(foreign))
    if size < 5:
        return hits
    of_group = lambda wanted: [h.dense_score for h, f in zip(hits, foreign) if f is wanted][:size]  # noqa: E731
    bias = min(_MOST_BIAS, (sum(of_group(False)) - sum(of_group(True))) / size)
    if bias <= 0:
        return hits
    given = {h.chunk_id: h.dense_score + (bias if f else 0.0) for h, f in zip(hits, foreign)}
    return sorted(hits, key = lambda h: -given[h.chunk_id])


def _rrf(
    rankings: list[list[Hit]],
    rrf_k: int,
    top_k: int,
    weights: list[dict[str, float]] | None = None,
) -> list[Hit]:
    """``weights``: for each ranking, what its hits count, 1 when not said."""
    fused: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for number, ranking in enumerate(rankings):
        for rank, hit in enumerate(ranking):
            weight = weights[number].get(hit.chunk_id, 1.0) if weights else 1.0
            fused[hit.chunk_id] = fused.get(hit.chunk_id, 0.0) + weight / (rrf_k + rank + 1)
            cur = best.get(hit.chunk_id)
            if cur is None:
                best[hit.chunk_id] = Hit(hit.chunk_id, 0.0, hit.lexical_score, hit.dense_score)
            else:
                cur.lexical_score = (
                    cur.lexical_score if cur.lexical_score is not None else hit.lexical_score
                )
                cur.dense_score = (
                    cur.dense_score if cur.dense_score is not None else hit.dense_score
                )
    out: list[Hit] = []
    for cid, s in sorted(fused.items(), key = lambda kv: kv[1], reverse = True)[:top_k]:
        h = best[cid]
        h.score = s
        out.append(h)
    return out


def retrieve_hybrid(
    conn: sqlite3.Connection,
    scope: str | list[str],
    query: str,
    *,
    k: int | None = None,
    model_name: str | None = None,
    mode: str = "hybrid",
    lexical_query: str | None = None,
    lexical_k: int | None = None,
    dense_k: int | None = None,
    documents: list[str] | None = None,
    translation: str | None = None,
    in_order: bool = False,
    report: dict | None = None,
) -> list[Hit]:
    """``translation``: the same query in the other language of the documents, searched beside it.
    ``in_order``: the passages found are then read beside the question and put in order (rerank), when its model
    is there; ``report`` is told how that went.
    lexical_query changes only the FTS5 leg; the dense leg always encodes the natural-language query.
    lexical_k / dense_k size the legs (default TOP_K_LEXICAL / TOP_K_DENSE): fused output never exceeds their sum."""
    k = k if k is not None else config.TOP_K_HYBRID
    only = {} if documents is None else {"documents": documents}
    k = int(k)  # tool-call / scope top_k may arrive as a float; LIMIT + slice need int
    if mode == "lexical":
        return retrieve_lexical(conn, scope, query, k, match_query = lexical_query, **only)
    if mode == "dense":
        return retrieve_dense(conn, scope, query, k, model_name = model_name, **only)
    began = time.monotonic()
    # A caller with words of its own (the archive of a chat) has already chosen them.
    documents_search = lexical_query is None
    most = dense_k or config.TOP_K_DENSE
    asked = [query]
    if translation and translation.strip() and translation.strip().lower() != query.strip().lower():
        asked.append(translation)
    rankings: list[list[Hit]] = []
    weights: list[dict[str, float]] = []
    for text in asked:
        lexical = retrieve_lexical(
            conn,
            scope,
            text,
            lexical_k or config.TOP_K_LEXICAL,
            match_query = lexical_query,
            **only,
        )
        wide = documents_search and language_of(text) is not None
        dense = retrieve_dense(
            conn,
            scope,
            text,
            max(most, _COMPARED) if wide else most,
            model_name = model_name,
            **only,
        )
        if wide:
            dense = _without_language_bias(conn, text, dense)[:most]
        by_words: dict[str, float] = {}
        if lexical and dense and documents_search:
            by_words = _word_weights(conn, text, lexical)
            lexical.sort(key = lambda hit: -by_words.get(hit.chunk_id, 1.0))
        rankings += [lexical, dense]
        weights += [by_words, {}]
    total = sum(len(ranking) for ranking in rankings)
    known = {"weights": weights} if any(weights) else {}
    fused = _rrf(rankings, config.RRF_K, total, **known)
    if in_order and documents_search and k > 0:
        found_in = time.monotonic() - began
        report = {} if report is None else report
        hits = _put_in_order(conn, asked, fused, k, report)
        # How long a search takes with others at work can only be told on the computer it runs on; never what
        # was asked.
        written_log.info(
            "documents_search",
            found_ms = int(found_in * 1000),
            ordered_ms = int((time.monotonic() - began - found_in) * 1000),
            on = report.get("device") or "none",
            read = report.get("read", 0),
            passages = len(hits),
            why = report.get("why"),
            not_on_card = report.get("notOnCard"),
        )
        return hits
    return _without_copies(conn, fused, k)


# Of the first results, one for each page; after them a page may come back once.
_FIRST_PLACES = 5


def _put_in_order(
    conn: sqlite3.Connection, asked: list[str], fused: list[Hit], k: int, report: dict | None
) -> list[Hit]:
    """Only what ``fused`` holds, already of the documents this search may see, in another order. Without the
    model, the same results as without this step."""
    if not rerank.available():
        outcome = rerank.order([])
        found = _without_copies(conn, fused, k)
    else:
        pool = _without_copies(conn, fused, max(k, config.RERANK_CANDIDATES))
        rows = store.chunks_by_id(conn, [h.chunk_id for h in pool])
        for place, hit in enumerate(pool, 1):
            hit.place_before = place
        read = pool[: config.RERANK_CANDIDATES]
        outcome = rerank.order([_pair(asked, rows.get(h.chunk_id)) for h in read])
        if outcome.scores:
            for hit, score in zip(read, outcome.scores):
                hit.rerank_score = score
            # Those not read keep their order, after the others.
            pool.sort(key = lambda h: (h.rerank_score is None, -(h.rerank_score or 0.0)))
            pool = _pages_apart(rows, pool)
        found = pool[:k]
    if report is not None:
        report.update(outcome.as_dict())
    return found


def _pair(asked: list[str], row) -> tuple[str, str]:
    """A passage beside the question as it is asked in the passage's language, when it is: two languages at once
    are judged worse than one. A slide often names its subject only in the name of its file."""
    text = (row["text"] or "") if row is not None else ""
    spoken = language_of(text)
    question = next((q for q in asked[1:] if spoken and language_of(q) == spoken), asked[0])
    return question, f"{row['filename'] or ''}\n{text}".strip() if row is not None else ""


def _pages_apart(rows, hits: list[Hit]) -> list[Hit]:
    """A page full of the words asked for was three results of five, and the page that answers the sixth."""
    out: list[Hit] = []
    seen: dict[tuple, int] = {}
    waiting = list(hits)
    while waiting:
        most = 1 if len(out) < _FIRST_PLACES else 2
        for number, hit in enumerate(waiting):
            row = rows.get(hit.chunk_id)
            page = row["page_number"] if row is not None else None
            # A text without pages is one place for each passage.
            key = (hit.chunk_id,) if page is None else (row["document_id"], page)
            if seen.get(key, 0) < most:
                break
        else:
            return out + waiting
        out.append(waiting.pop(number))
        seen[key] = seen.get(key, 0) + 1
    return out


def _without_copies(conn: sqlite3.Connection, hits: list[Hit], k: int) -> list[Hit]:
    """The first k passages that say different things: the same slides saved in five folders were all five
    results of a search, and the notes that had the answer came after them."""
    if k <= 0 or len(hits) < 2:
        return hits[: max(k, 0)]
    texts = {
        cid: row["text"]
        for cid, row in store.chunks_by_id(conn, [h.chunk_id for h in hits]).items()
    }
    kept, seen = [], set()
    for hit in hits:
        text = " ".join((texts.get(hit.chunk_id) or "").split())
        if text and text in seen:
            continue
        seen.add(text)
        kept.append(hit)
        if len(kept) == k:
            break
    return kept


def filter_min_score(hits: list[Hit], min_score: float) -> list[Hit]:
    """Cosine floor; gates only hits with a dense_score (lexical-only pass)."""
    if min_score <= 0:
        return hits
    return [h for h in hits if h.dense_score is None or h.dense_score >= min_score]
