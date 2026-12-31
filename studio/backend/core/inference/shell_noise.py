# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the parts of a command that cannot do anything, taken away before it is judged.

Only for deciding whether to ask: what runs is always the command as written. Anything this cannot
read with certainty stays in, so the judgement can only be as strict as before or see less noise.
"""

from __future__ import annotations

import re
from typing import NamedTuple

# Forms where a quote or a line does not mean what it looks like: nothing is taken away there.
_UNSURE = re.compile(r"<<|`|\$\(|\$['\"]|[<>]\(|#|\\\n|\r")

_QUOTED = r"'[^'\n]*'|\"[^\"$`\\\n]*\""
_SKIPPED = re.compile(rf"{_QUOTED}|\\.")
_WORD_END = r"(?=[ \t\n;&|)]|\Z)"
# Output thrown away, or sent where the other output goes: no file is written.
_DISCARD = (
    rf"(?:(?<=[ \t\n;&|(])[12]|&)?>>?[ \t]*/dev/null{_WORD_END}|(?<=[ \t])[12]?>&[12]{_WORD_END}"
)
_SCAN = re.compile(
    rf"(?P<skip>{_QUOTED}|\\.)"
    rf"|(?P<discard>{_DISCARD})"
    rf"|(?P<find>(?:(?<=[\n;&|(])|\A)[ \t]*find(?=[ \t]))"
)
_ARGUMENT = re.compile(rf"[ \t]+({_QUOTED}|\\[;()]|[\w./*?!+%=,:{{}}-]+){_WORD_END}")
_PATTERNS = frozenset({"-path", "-ipath", "-wholename", "-name", "-iname"})
_EXCLUDED = re.compile(r"['\"][\w.*?/ -]+['\"]")

# Programs that only read, however many files find hands them (uniq and sort can write to one).
_READERS = frozenset(
    {
        "cat",
        "du",
        "grep",
        "head",
        "ls",
        "md5sum",
        "sha1sum",
        "sha256sum",
        "sha512sum",
        "stat",
        "tail",
        "wc",
    }
)


class Plain(NamedTuple):
    command: str
    # What find starts for each file, to be judged by itself.
    started: tuple[str, ...]


def without_noise(command: str) -> Plain:
    if _UNSURE.search(command):
        return Plain(command, ())
    kept: list[str] = []
    started: list[str] = []
    at = 0
    while found := _SCAN.search(command, at):
        kept.append(command[at : found.start()])
        at = found.end()
        if found["skip"]:
            kept.append(found[0])
        elif found["discard"]:
            kept.append(" ")
        else:
            kept.append(found[0])
            at = _find(command, at, kept, started)
    kept.append(command[at:])
    plain = "".join(kept)
    # A quote left open means bash splits the text otherwise than here.
    if re.search(r"['\"]", _SKIPPED.sub("", command)):
        return Plain(command, ())
    return Plain(plain, tuple(started))


def _find(command: str, at: int, kept: list[str], started: list[str]) -> int:
    """Keep find's own words, without what it leaves out and the readers it starts."""
    words: list[tuple[str, str]] = []
    while found := _ARGUMENT.match(command, at):
        words.append((found[0], found[1]))
        at = found.end()
    i = 0
    while i < len(words):
        word = words[i][1]
        if (
            word in ("-not", "!")
            and i + 2 < len(words)
            and words[i + 1][1] in _PATTERNS
            and _EXCLUDED.fullmatch(words[i + 2][1])
        ):
            i += 3
            continue
        if word in ("\\(", "\\)"):  # find's own grouping, not a new command
            i += 1
            continue
        if word in ("-exec", "-execdir"):
            end = next((j for j in range(i + 1, len(words)) if words[j][1] in ("\\;", "+")), None)
            inner = [w for _, w in words[i + 1 : end]] if end else []
            if inner and inner[0] in _READERS:
                started.append(" ".join("file" if w == "{}" else w for w in inner))
                i = end + 1
                continue
        kept.append(words[i][0])
        i += 1
    return at
