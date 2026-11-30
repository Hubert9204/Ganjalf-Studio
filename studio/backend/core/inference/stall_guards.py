# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the shapes of a stuck agent turn, seen in the November model tests, each with a way out.

* The same sentence before tool call after tool call ("Fammi controllare alcuni file aggiuntivi",
  97 times; "Ora ho abbastanza informazioni per fornire un'analisi completa", 60 times): a note at
  the third, and the tool rounds end at the sixth, since the model itself said it had enough.
* A file paged 30 lines at a time (51 reads of one CSS file): a note to search instead.
* The same no-op edit again and again ("identical 'old_string' and 'new_string'"): after two,
  such calls are not run, and they count toward the end of the rounds like other retired calls.
* Search after search that finds nothing (50 globs for Java sources that were not there): a note
  at 8, and glob/grep are put away at 14.

Everything here is per response and never raises into the loop.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional

PREAMBLE_MIN_CHARS = 40
PREAMBLE_WINDOW = 12
PREAMBLE_NOTE_AT = 3
PREAMBLE_FINAL_AT = 6
SMALL_READ_LINES = 60
SMALL_READ_NOTE_EVERY = 3
IDENTICAL_EDITS_ALLOWED = 2
EMPTY_SEARCH_NOTE_AT = 8
EMPTY_SEARCH_RETIRE_AT = 14

IDENTICAL_EDIT_REFUSED = (
    "Not run: this edit has the same old_string and new_string again, so it changes nothing. "
    "The file already says that. Check the behaviour instead (run it, check_page with "
    "evaluate, a console.log), or tell the user what you found."
)

_SPACES = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _SPACES.sub(" ", (text or "").strip().lower()).rstrip(".:!…").strip()[:300]


def _edits(arguments: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    edits = arguments.get("edits")
    if isinstance(edits, list):
        return [edit for edit in edits if isinstance(edit, Mapping)]
    if "old_string" in arguments or "new_string" in arguments:
        return [arguments]
    return []


def is_identical_edit(arguments: Any) -> bool:
    """Every edit in the call puts back exactly what it takes out."""
    if not isinstance(arguments, Mapping):
        return False
    edits = _edits(arguments)
    return bool(edits) and all(
        isinstance(edit.get("old_string"), str)
        and edit.get("old_string")
        and edit.get("old_string") == edit.get("new_string")
        for edit in edits
    )


class StallGuard:
    def __init__(self) -> None:
        self._preambles: list[str] = []
        self._pending_note = ""
        self._small_reads: dict[str, int] = {}
        self._identical_edits = 0
        self._empty_searches = 0
        self.wants_final_answer = False

    # -- what the model writes before its tool calls ------------------------------------------
    def note_preamble(self, text: str) -> None:
        try:
            key = _norm(text)
            if len(key) < PREAMBLE_MIN_CHARS:
                return
            self._preambles = [*self._preambles[-(PREAMBLE_WINDOW - 1) :], key]
            seen = self._preambles.count(key)
            shown = _SPACES.sub(" ", text.strip())[:160]
            if seen >= PREAMBLE_FINAL_AT:
                self.wants_final_answer = True
                self._pending_note = (
                    f'\n\n[Ganjalf] You have now written "{shown}" {seen} times before a tool '
                    "call. No more tools this turn: write the answer from what you have found, "
                    "and say what is still unchecked.]"
                )
            elif seen >= PREAMBLE_NOTE_AT:
                self._pending_note = (
                    f'\n\n[Ganjalf] You wrote "{shown}" {seen} times before a tool call. If you '
                    "have enough to answer, answer now; otherwise do something different from "
                    "the last rounds.]"
                )
        except Exception:  # noqa: BLE001 - a guard must never break the loop
            pass

    # -- before a call runs -------------------------------------------------------------------
    def refuse(self, tool_name: str, arguments: Any) -> str:
        """A call not worth running, with what to tell the model; "" to run it."""
        if (
            tool_name == "edit_file"
            and self._identical_edits >= IDENTICAL_EDITS_ALLOWED
            and is_identical_edit(arguments)
        ):
            return IDENTICAL_EDIT_REFUSED
        return ""

    def retired_tools(self) -> set[str]:
        return {"glob", "grep"} if self._empty_searches >= EMPTY_SEARCH_RETIRE_AT else set()

    # -- after a call ran ---------------------------------------------------------------------
    def note_result(self, tool_name: str, arguments: Any, result_text: str) -> str:
        try:
            note = self._note_result(
                tool_name, arguments if isinstance(arguments, Mapping) else {}, result_text or ""
            )
        except Exception:  # noqa: BLE001 - a guard must never break the loop
            note = ""
        note, self._pending_note = note + self._pending_note, ""
        return note

    def _note_result(self, tool_name: str, arguments: Mapping[str, Any], result: str) -> str:
        if tool_name == "edit_file" and "identical 'old_string' and 'new_string'" in result[:200]:
            self._identical_edits += 1
        if tool_name in ("glob", "grep"):
            empty = result.startswith(("No files match", "No matches for"))
            self._empty_searches = self._empty_searches + 1 if empty else 0
            if empty and self._empty_searches == EMPTY_SEARCH_NOTE_AT:
                return (
                    f"\n\n[Ganjalf] {self._empty_searches} searches in a row found nothing. What "
                    "you look for is probably not in this folder (sources may be missing, only "
                    "built files). Work with what is there, or tell the user what is missing.]"
                )
            if empty and self._empty_searches == EMPTY_SEARCH_RETIRE_AT:
                return (
                    "\n\n[Ganjalf] Still nothing: glob and grep are put away for this turn. "
                    "Answer from what you have, or ask the user where the files are.]"
                )
            return ""
        if tool_name in ("terminal", "edit_file", "python"):
            self._empty_searches = 0
        if tool_name == "read_file":
            limit = arguments.get("limit")
            path = str(arguments.get("path") or "")
            try:
                small = limit is not None and int(limit) <= SMALL_READ_LINES
            except (TypeError, ValueError):
                small = False
            if not small or not path:
                return ""
            count = self._small_reads.get(path, 0) + 1
            self._small_reads[path] = count
            if count % SMALL_READ_NOTE_EVERY == 0:
                return (
                    f"\n\n[Ganjalf] {count} small reads of {path}. To find something in it, "
                    f"search it (grep with the class or function name, e.g. `grep -n "
                    f"'.bella-settings-panel' {path}`), or read 300+ lines at once.]"
                )
        return ""
