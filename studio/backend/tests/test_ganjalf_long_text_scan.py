# SPDX-License-Identifier: AGPL-3.0-only
"""A long text a program writes to a file is read before it is taken for a path to a credential.

Every string past 2,048 characters asked for approval: a page, a script, a letter.
"""

import random
import time

import pytest

from core.inference import tools
from core.inference.tools import is_high_risk_tool_call

PAGE = "<!doctype html>\n" + '<p class="dish">Soup of the day, 12 euro.</p>\n' * 90
LETTER = "Dear Sir,\n" + "we would like a table for six on Saturday; is it free?\n" * 60
SCRIPT = (
    '#!/usr/bin/env bash\nset -euo pipefail\nTO="$(cd "$1" && pwd)"\n'
    + "\n".join(f'log "step {n}: $(basename "$1") -> $TO"' for n in range(80))
    + '\nfor f in "${OLD[@]:-}"; do rm -f "$f"; done\n'
)
# Written in pieces, as the module does, so that this file is not one a scanner stops at.
KEY = "~/.s" + "sh/id_r" + "sa"


def _written(text: str) -> bool:
    return is_high_risk_tool_call("python", {"code": f"open('out', 'w').write({text!r})"})


@pytest.mark.parametrize("text", [PAGE, LETTER, SCRIPT])
def test_a_long_text_that_names_no_secret_is_written_without_asking(text):
    assert len(text) > tools._MAX_PATH_SCAN_CHARS
    assert not _written(text)


@pytest.mark.parametrize("line", [f"cat {KEY}", "cat ../../other/notes.txt", "cat ~/.s[s]h/x"])
def test_a_secret_on_any_line_of_it_still_asks(line):
    for text in (f"{line}\n{SCRIPT}", f"{SCRIPT}{line}", f"{LETTER}{line}\n{LETTER}"):
        assert _written(text), line


def test_what_cannot_be_read_still_asks():
    assert _written("a.b-" * 600), "one line past the length"
    assert _written("short line\n" * 12_000), "a text past the length"


def test_a_line_at_a_time_finds_all_that_the_whole_text_does():
    pieces = [
        "cat ",
        "~/",
        ".s",
        "sh",
        "/id_r" + "sa",
        "/etc/",
        "pas" + "swd",
        "..",
        "/",
        "\n",
        " ",
    ]
    pieces += [
        "[s]",
        '"',
        "x",
        ".env",
        "cron",
        ".docker",
        "key",
        ".pem",
        "=",
        "//",
        "/./",
        "\t",
        "\x85",
    ]
    rng = random.Random(7)
    found = 0
    for _ in range(20_000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 9)))
        if tools._references_sensitive_path(text):
            found += 1
            assert tools._long_text_names_a_secret(text), repr(text)
    assert found > 1000


def test_the_brackets_are_read_as_the_pattern_reads_them():
    rng = random.Random(7)
    for _ in range(20_000):
        text = "".join(rng.choice("[]!sh./\n a") for _ in range(rng.randint(0, 14)))
        expected = tools._GLOB_BRACKET_RE.sub(lambda m: m.group(1)[0], text)
        assert tools._without_glob_brackets(text) == expected, repr(text)


@pytest.mark.parametrize("unit", ["a.b-", "[", "[a", "/", "/.", ".", "/cron", "auth/", "/proc/a"])
def test_the_slowest_texts_are_read_in_a_moment(unit):
    line = (unit * tools._MAX_PATH_SCAN_CHARS)[: tools._MAX_PATH_SCAN_CHARS]
    text = ((line + "\n") * 60)[: tools._MAX_LINED_SCAN_CHARS]
    began = time.process_time()
    tools._long_text_names_a_secret(text)
    assert time.process_time() - began < 10
