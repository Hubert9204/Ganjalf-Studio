# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: whether the model may search the documents again in this turn.

Three searches in all left a report on ten subjects with the notes of three. What has to stop is asking
the same thing in other words, and that shows in the passages, which come back the same.
"""

from __future__ import annotations

import re

from .tool_call_parser import RAG_MAX_SEARCHES_PER_TURN

# Searches in a row without new passages are limited by RAG_MAX_SEARCHES_PER_TURN; this is all of them.
MOST_SEARCHES = 30
_CHUNK_TEXT = re.compile(r"<chunk\b[^>]*>\n?(.*?)\n?</chunk>", re.S)


class SearchesOfTurn:
    def __init__(self) -> None:
        self._seen: set[int] = set()
        self._in_vain = 0
        self._all = 0

    def spent(self) -> bool:
        return self._in_vain >= RAG_MAX_SEARCHES_PER_TURN or self._all >= MOST_SEARCHES

    def add(self, result: object) -> None:
        found = {
            hash(text) for text in _CHUNK_TEXT.findall(result if isinstance(result, str) else "")
        }
        new = found - self._seen
        self._seen |= found
        self._all += 1
        self._in_vain = 0 if new and 2 * len(new) >= len(found) else self._in_vain + 1
