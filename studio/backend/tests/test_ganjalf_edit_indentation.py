# SPDX-License-Identifier: AGPL-3.0-only
"""An edit that is right but for its indentation is placed; one that could go elsewhere is still refused."""

from __future__ import annotations

import pytest

from core.inference.tools import _edit_file_apply_all, _fit_edits

CODE = "func a():\n\tif x:\n\t\tone()\n\t\ttwo()\n\nfunc b():\n\tif y:\n\t\tthree()\n"


def _apply(before, *edits):
    fitted, note = _fit_edits(before, [(old, new, False) for old, new in edits])
    after, *_rest, error = _edit_file_apply_all(before, fitted, "a.gd")
    return after, note, error


@pytest.mark.parametrize(
    ("old", "new", "after"),
    [
        # One tab too few, one too many, spaces for tabs, and a trailing line end.
        ("\tone()\n\ttwo()", "\tone()\n\tif z:\n\t\tnine()", "\t\tone()\n\t\tif z:\n\t\t\tnine()"),
        ("\t\tif x:\n\t\t\tone()", "\t\tif x:\n\t\t\tuno()", "\tif x:\n\t\tuno()"),
        ("        one()\n        two()", "        uno()", "\t\tuno()"),
        ("\tone()\n\ttwo()\n", "\tuno()\n", "\t\tuno()\n"),
    ],
)
def test_the_files_own_indentation_is_used(old, new, after):
    got, note, error = _apply(CODE, (old, new))
    assert error == "" and after in got and "with the file's indentation" in note
    # Nothing else moved.
    assert got.endswith("func b():\n\tif y:\n\t\tthree()\n") and got.startswith("func a():\n")


def test_the_others_of_the_batch_are_placed_too():
    got, note, error = _apply(CODE, ("func b():", "func c():"), ("\tone()\n\ttwo()", "\tuno()"))
    assert (
        error == ""
        and "func c():" in got
        and "\t\tuno()\n" in got
        and note.startswith("\nEdit 2 was")
    )


def test_an_exact_edit_is_left_as_it_is():
    edits = [("\t\tone()\n", "one()\n", False)]
    assert _fit_edits(CODE, edits) == (edits, "")


@pytest.mark.parametrize(
    ("before", "old", "new"),
    [
        # In two places, though differently indented.
        ("a:\n\t\tx()\n\t\ty()\nb:\n\t\t\tx()\n\t\t\ty()\n", "\tx()\n\ty()", "\tz()"),
        # The lines are not all off by the same amount: that changes what the code means.
        ("if a:\n\t\tx()\n\t\t\ty()\n", "\tx()\n\ty()", "\tz()"),
        # Another text, not another indentation.
        (CODE, "\tone()\n\tfour()", "\tz()"),
        # The new text cannot be moved as far to the left.
        ("a:\n\tx()\n\ty()\n", "\t\t\tx()\n\t\t\ty()", "\tz()"),
        # Spaces inside a line count.
        ("a:\n\t\tx( )\n", "\tx()\n", "\tz()\n"),
    ],
)
def test_what_is_not_sure_is_refused(before, old, new):
    after, note, error = _apply(before, (old, new))
    assert after == "" and note == "" and "was not found" in error


def test_blank_lines_may_hold_spaces():
    got, _note, error = _apply("a:\n\t\tx()\n\t\n\t\ty()\n", ("\tx()\n\n\ty()", "\tz()"))
    assert error == "" and got == "a:\n\t\tz()\n"
