# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: how often the search finds the right page, measured on questions whose page is known.

    python -m core.rag.evaluate questions.json --kb "Dispense" [--k 5] [--json out.json]

questions.json: [{"question": "...", "document": "opamp.pdf", "page": 12}, ...]; "page" may be a list, or
left out when any page of the document will do. Nothing is changed: it reads the index that is there. The
questions and the answers stay apart from what the model reads, or the measure would mean nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from storage import rag_db

from . import rerank, retrieval, store

# "ordered": hybrid, then put in order by the second model, as a chat searches.
MODES = ("lexical", "dense", "hybrid", "ordered")


def read_questions(path: str) -> list[dict]:
    given = json.loads(Path(path).read_text(encoding = "utf-8"))
    if not isinstance(given, list) or not given:
        raise ValueError("the file is a list of questions")
    out = []
    for number, one in enumerate(given, 1):
        if not isinstance(one, dict) or not one.get("question") or not one.get("document"):
            raise ValueError(f"question {number} needs 'question' and 'document'")
        pages = one.get("page")
        pages = pages if isinstance(pages, list) else [] if pages is None else [pages]
        if any(isinstance(p, bool) or not isinstance(p, int) for p in pages):
            raise ValueError(f"question {number}: 'page' is a number or a list of numbers")
        out.append(
            {"question": str(one["question"]), "document": str(one["document"]), "pages": pages}
        )
    return out


def _right(row: Any, wanted: dict) -> bool:
    name, asked = row["filename"].lower(), wanted["document"].replace("\\", "/").lower()
    same = name == asked or name.rsplit("/", 1)[-1] == asked.rsplit("/", 1)[-1]
    return same and (not wanted["pages"] or row["page_number"] in wanted["pages"])


def rank(conn, scope: str, wanted: dict, k: int, mode: str) -> Optional[int]:
    """The place of the first right passage among the first ``k``, or None."""
    how = {"mode": "hybrid", "in_order": True} if mode == "ordered" else {"mode": mode}
    hits = retrieval.retrieve_hybrid(conn, scope, wanted["question"], k = k, **how)
    rows = store.chunks_by_id(conn, [h.chunk_id for h in hits])
    for place, hit in enumerate(hits, 1):
        row = rows.get(hit.chunk_id)
        if row is not None and _right(row, wanted):
            return place
    return None


def measure(
    conn,
    scope: str,
    questions: list[dict],
    k: int = 5,
    modes: Iterable[str] = MODES,
) -> dict:
    out: dict = {"questions": len(questions), "k": k, "modes": {}, "missed": []}
    for mode in modes:
        places, spent = [], []
        for wanted in questions:
            start = time.perf_counter()
            places.append(rank(conn, scope, wanted, k, mode))
            spent.append(time.perf_counter() - start)
        found = [p for p in places if p]
        out["modes"][mode] = {
            "found": len(found),
            "found_percent": round(100 * len(found) / len(questions), 1),
            "first_percent": round(100 * sum(p == 1 for p in found) / len(questions), 1),
            "mean_reciprocal_rank": round(sum(1 / p for p in found) / len(questions), 3),
            "median_seconds": round(sorted(spent)[len(spent) // 2], 3),
            "p95_seconds": round(sorted(spent)[min(len(spent) - 1, int(0.95 * len(spent)))], 3),
        }
        if mode in ("hybrid", "ordered"):
            out["missed"] = [q["question"] for q, p in zip(questions, places) if not p]
    return out


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description = "Measure the search on questions with a known page."
    )
    parser.add_argument("questions")
    parser.add_argument("--kb", required = True, help = "name or id of the knowledge base")
    parser.add_argument("--k", type = int, default = 5)
    parser.add_argument("--json", help = "write the result here too")
    given = parser.parse_args(argv)
    try:
        questions = read_questions(given.questions)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file = sys.stderr)
        return 2
    conn = rag_db.get_connection()
    try:
        known = store.list_kbs(conn)
        chosen = [kb for kb in known if given.kb in (kb["id"], kb["name"])]
        if len(chosen) != 1:
            names = ", ".join(kb["name"] for kb in known) or "none"
            print(
                f"Error: one knowledge base named {given.kb!r} is needed; there are: {names}",
                file = sys.stderr,
            )
            return 2
        modes = MODES if rerank.available() else MODES[:-1]
        result = measure(conn, store.kb_scope(chosen[0]["id"]), questions, given.k, modes)
    finally:
        conn.close()
    from . import config

    result["embedding_model"] = config.effective_embedding_model()
    text = json.dumps(result, ensure_ascii = False, indent = 1)
    print(text)
    if given.json:
        Path(given.json).write_text(text + "\n", encoding = "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
