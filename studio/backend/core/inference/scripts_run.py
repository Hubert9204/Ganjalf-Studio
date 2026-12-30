# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a script of the chat's folder is judged by what is in it, when a command runs it.

``rm -rf build`` asks, and ``bash tidy.sh`` did not, whatever tidy.sh held: the check reads the command, and a script
is only a name there. Writing the file asks nothing either, by the owner's rule: it takes nothing away until it is run.
So the shell and Python scripts that a command starts are read from the folder, and what would ask if it was typed asks.

A script in another language, one that a program builds (make, npm), and what a Python program imports are not followed.
"""

from __future__ import annotations

import os
import re
import shlex
from typing import Callable, Iterator, Optional

_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "ash"})
_SOURCE = frozenset({"source", "."})
_PYTHON = re.compile(r"(?:python|pypy)[0-9.]*(?:\.exe)?")
_WRAPPERS = frozenset(
    {
        "env",
        "command",
        "builtin",
        "exec",
        "time",
        "timeout",
        "nice",
        "ionice",
        "stdbuf",
        "nohup",
        "setsid",
        "uv",
        "run",
    }
)
_WORDS = frozenset({"if", "then", "else", "elif", "do", "while", "until", "!", "{", "("})
_ASSIGNMENT = re.compile(r"[A-Za-z_]\w*\+?=")
_NUMBER = re.compile(r"[\d.]+[smhd]?")
# Options of Python and of the shells that take the next word.
_TAKES_A_WORD = frozenset({"-W", "-X", "-O", "-o", "+O", "+o", "--rcfile", "--init-file"})
_MOST_BYTES = 200_000
_DEEPEST = 4
# A name the shell fills in: which file it is cannot be told.
_FILLED_IN = re.compile(r"[$`*?\[{]")


class _Unknown(Exception):
    """What is run cannot be told."""


def _segments(command: str) -> Iterator[list[str]]:
    lexer = shlex.shlex(command, posix = True, punctuation_chars = ";&|()<>")
    lexer.whitespace_split = True
    lexer.commenters = ""
    words: list[str] = []
    for token in lexer:
        if token and not set(token) - set(";&|()"):
            yield words
            words = []
        else:
            words.append(token)
    yield words


def _started(words: list[str]) -> Optional[tuple[str, str]]:
    """``(kind, file)`` of the script the words of one command start; the kind is "" for one named by its path."""
    fed = next(
        (words[i + 1] for i, word in enumerate(words[:-1]) if word == "<"),
        None,
    )
    at = 0
    while at < len(words):
        word = words[at]
        name = os.path.basename(word)
        if word in _WORDS or _ASSIGNMENT.match(word) or name in _WRAPPERS:
            at += 1
            # The wrapper's own: "timeout -k 5 20", "nice -n 5".
            while name in _WRAPPERS and at < len(words):
                if not (words[at].startswith("-") or _NUMBER.fullmatch(words[at])):
                    break
                at += 1
            continue
        break
    if at >= len(words):
        return None
    word, rest = words[at], words[at + 1 :]
    name = os.path.basename(word)
    python = _PYTHON.fullmatch(name) is not None
    if name in _SHELLS or python or word in _SOURCE:
        kind = "python" if python else "shell"
        skip = False
        for index, given in enumerate(rest):
            if skip:
                skip = False
            elif given in ("<", ">", ">>", "<<", "<<<") or set(given) <= set("<>"):
                skip = True
            elif python and given == "-m":
                module = rest[index + 1] if index + 1 < len(rest) else ""
                return "module", module.replace(".", "/")
            elif re.fullmatch(r"-[A-Za-z]*c", given):
                return None  # the program is in the command, and is judged there
            elif given in _TAKES_A_WORD:
                skip = True
            elif given == "-" or not given.startswith(("-", "+")):
                if given != "-":
                    return kind, given
                break
        return (kind, fed) if fed else None
    return ("", word) if "/" in word else None


def _inside(folder: str, place: str, name: str) -> Optional[str]:
    """The file, when it is one of the folder; a script of the system is not the chat's to answer for."""
    path = os.path.realpath(os.path.join(place, os.path.expanduser(name)))
    try:
        within = os.path.commonpath([folder, path]) == folder
    except ValueError:
        return None
    return path if within and os.path.isfile(path) else None


def _files(command: str, folder: str, place: str) -> Iterator[tuple[str, str, str]]:
    """``(kind, path, folder it runs in)`` for every script of the folder that the command starts."""
    for words in _segments(command):
        if words[:1] == ["cd"]:
            to = next((word for word in words[1:] if not word.startswith("-")), "")
            if _FILLED_IN.search(to):
                raise _Unknown
            place = os.path.realpath(os.path.join(place, to)) if to else folder
            continue
        found = _started(words)
        if found is None:
            continue
        kind, name = found
        if _FILLED_IN.search(name):
            raise _Unknown
        if kind == "module":
            names = [f"{name}.py", f"{name}/__main__.py"]
            kind = "python"
        else:
            names = [name]
        for one in names:
            path = _inside(folder, place, one)
            if path is not None:
                yield kind, path, place


def _text(path: str) -> Optional[str]:
    """What the script holds; None for a program that is not text."""
    with open(path, "rb") as source:
        raw = source.read(_MOST_BYTES + 1)
    if b"\0" in raw:
        return None
    if len(raw) > _MOST_BYTES:
        raise _Unknown
    return raw.decode("utf-8", errors = "replace")


def ask(
    command: str,
    folder: str,
    shell_asks: Callable[[str], bool],
    python_asks: Callable[[str], bool],
    as_run: Callable[[str], str],
) -> bool:
    """Whether a script of ``folder`` that ``command`` runs holds something that asks.

    ``as_run`` gives a command as bash reads it: no comments, no text of files, a ";" for each new line.
    """
    folder = os.path.realpath(folder)
    seen: set[str] = set()

    def judged(text: str, place: str, depth: int) -> bool:
        for kind, path, where in _files(as_run(text), folder, place):
            if path in seen:
                continue
            seen.add(path)
            if depth >= _DEEPEST:
                raise _Unknown
            script = _text(path)
            if script is None:
                continue
            if not kind:
                first = script.partition("\n")[0]
                if first.startswith("#!") and not re.search(r"python|pypy", first):
                    if not re.search(r"\b(?:%s)\b" % "|".join(sorted(_SHELLS)), first):
                        continue  # another language
                kind = "python" if first.startswith("#!") and "py" in first else "shell"
            if kind == "python":
                if python_asks(script):
                    return True
            elif shell_asks(script) or judged(script, where, depth + 1):
                return True
        return False

    try:
        return judged(command, folder, 0)
    except (_Unknown, OSError, ValueError):
        return True
