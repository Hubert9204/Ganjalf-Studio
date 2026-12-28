# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: finds code in an answer that cannot run as it is written.

A model that writes code without running it slips now and then on one word: ``const codice = ...`` and, two lines
below, ``if (code >= 48``; ``deftrova_cella(griglia):``; ``.soci = {}``. Measured with Qwen4-35B-A3B on programs of
six functions with Italian names: about one answer in three had such a line, and nothing said so. On 3,080 functions and modules that are right it
speaks 4 times, on 311 JavaScript files never; of 602 modules with one name spoiled it finds 515.

Nothing here runs the code. Python is parsed (``ast``), JavaScript is given to ``node --check``, which only reads
it, when there is a node. Then the names: one that is used and never defined, beside a defined one that is nearly
the same. A piece of a larger program uses many names of others: there nothing is said.
"""

from __future__ import annotations

import ast
import bisect
import builtins
import difflib
import json
import logging
import os
import re
import subprocess
import sys
import textwrap
import unicodedata
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

_FENCE = re.compile(r"^([ \t]*)```[ \t]*([\w+-]*)[^\n]*\n(.*?)^[ \t]*```[ \t]*$", re.S | re.M)
_PYTHON = {"python", "py", "python3"}
_SCRIPT = {"javascript", "js", "mjs", "cjs"}
_FEWEST_LINES = 5
_MOST_CHARS = 60_000
_MOST_TOLD = 3
# What a page shows on purpose: a placeholder, a shell line, a session with its answers.
_ON_PURPOSE = re.compile(r"^\s*(?:>>>|[%!$]\s?\w|[+-]{3}\s|@@|…\s*$|\[\.\.\.\])", re.M)
_PLACEHOLDER = re.compile(r"<[\w -]+>|\.\.\.|…")
_SHOWN_AS_WRONG = re.compile(
    r"❌|\b(?:sbagliat|errat|scorrett|non funziona|rotto|prima[: ]|wrong|incorrect|broken|bad|before|buggy|"
    r"bug|error|errore|fehler|falsch|faux|incorrecto|errado)",
    re.I,
)
_NEAR_LINES = 40


def _plain(name: str) -> str:
    marks = unicodedata.normalize("NFD", name.lower())
    return "".join(c for c in marks if not unicodedata.combining(c))


def _twin(name: str, others: Iterable[str]) -> Optional[str]:
    """The defined name that ``name`` was meant to be. ``item`` and ``items`` are two names, not a slip."""
    best, found = 0.72, None
    plain = _plain(name)
    if len(plain) < 4 or name.isupper():
        return None
    for other in others:
        seen = _plain(other)
        # Signal and signal: a class and one of it.
        if name[0].isupper() != other[0].isupper():
            continue
        if len(seen) < 4 or (plain != seen and (plain in seen or seen in plain)):
            continue
        # numero1 and numero2, riga_a and riga_b: one letter of difference is how people number things.
        if plain[:-1] == seen[:-1] and plain != seen:
            continue
        ratio = difflib.SequenceMatcher(None, plain, seen).ratio()
        if ratio > best:
            best, found = ratio, other
    return found


def _slipped_names(
    used: dict[str, list[int]], defined: dict[str, list[int]], called: set[str], known: set[str]
) -> list[tuple[int, str]]:
    """(line, what is wrong) for the names that are nearly a defined one, when all the others are defined. A name
    that is called may live elsewhere, whatever it looks like: the program told apart is not a slip."""
    missing = {n: lines for n, lines in used.items() if n not in defined and n not in known}
    told = []
    for name, lines in missing.items():
        if name in called:
            return []
        line = min(lines)
        near = [
            n
            for n, at in defined.items()
            if any(line - _NEAR_LINES <= where <= line for where in at)
        ]
        twin = _twin(name, near)
        if twin is None:
            return []
        told.append((line, f"`{name}` is used and never defined; `{twin}` is"))
    return sorted(told)


# ---------------------------------------------------------------- Python


class _Names(ast.NodeVisitor):
    def __init__(self) -> None:
        self.used: dict[str, list[int]] = {}
        self.defined: dict[str, list[int]] = {}
        self.called: set[str] = set()
        self.anything = False

    def _define(self, name: Optional[str], node: ast.AST) -> None:
        if name:
            self.defined.setdefault(name, []).append(getattr(node, "lineno", 1))

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.used.setdefault(node.id, []).append(node.lineno)
        else:
            self._define(node.id, node)

    def visit_arg(self, node: ast.arg) -> None:
        self._define(node.arg, node)
        self.generic_visit(node)

    def visit_alias(self, node: ast.alias) -> None:
        self.anything = self.anything or node.name == "*"
        self._define((node.asname or node.name).split(".")[0], node)

    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            self._define(node.name, node)
            outside = [*node.decorator_list, *getattr(node, "bases", ())]
            self.called.update(n.id for n in outside if isinstance(n, ast.Name))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            self.called.add(node.func.id)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            self._define(node.name, node)
        elif isinstance(node, ast.MatchMapping):
            self._define(node.rest, node)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                self._define(name, node)
        super().generic_visit(node)


_BUILTINS = {
    *dir(builtins),
    *sys.stdlib_module_names,
    "__file__",
    "__name__",
    "__doc__",
    "self",
    "cls",
    "display",
    "get_ipython",
}


def _python(source: str, others: set[str]) -> list[tuple[int, str]]:
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [(error.lineno or 1, error.msg or "invalid syntax")]
    except (ValueError, RecursionError, MemoryError):
        return []
    names = _Names()
    try:
        names.visit(tree)
    except RecursionError:
        return []
    if names.anything:
        return []
    return _slipped_names(names.used, names.defined, names.called, _BUILTINS | others)


# ---------------------------------------------------------------- JavaScript

_WORD = r"[A-Za-z_$\u00c0-\u024f][\w$\u00c0-\u024f]*"
_JS_KNOWN = set(
    "break case catch class const continue debugger default delete do else enum export extends false finally for "
    "function if import in instanceof let new null return static super switch this throw true try typeof var void "
    "while with yield async await of get set undefined NaN Infinity arguments constructor globalThis window "
    "document console Math Number String Array Object Date Map Set WeakMap WeakSet JSON parseInt parseFloat isNaN "
    "isFinite Error TypeError RangeError SyntaxError Intl RegExp Promise Symbol BigInt Boolean Proxy Reflect "
    "setInterval clearInterval setTimeout clearTimeout setImmediate queueMicrotask requestAnimationFrame "
    "cancelAnimationFrame module exports require process Buffer __dirname __filename fetch URL URLSearchParams "
    "FormData Headers Request Response Blob File FileReader Image Audio Event CustomEvent localStorage "
    "sessionStorage location history navigator alert confirm prompt performance crypto structuredClone encodeURI "
    "encodeURIComponent decodeURI decodeURIComponent escape unescape btoa atob WebSocket Worker AbortController "
    "TextEncoder TextDecoder Uint8Array Uint16Array Uint32Array Int8Array Int16Array Int32Array Float32Array "
    "Float64Array ArrayBuffer DataView Function".split()
)
_JS_REGEX_BEFORE = re.compile(r"(?:^|[=(,:!&|?{};\[\n]|\breturn|=>)\s*$")
_JS_PARENS = r"\(([^()]*(?:\([^()]*\)[^()]*)*)\)"
_JS_METHOD = re.compile(
    rf"(?:^|[\n{{}};,])\s*(?:(?:static|async|get|set)\s+)*[*#]?({_WORD})\s*{_JS_PARENS}\s*\{{"
)
_JS_NOT_METHODS = {"if", "for", "while", "switch", "catch", "with", "function", "return"}


def _bare(source: str) -> str:
    """The program without comments, strings and regular expressions, each letter in its place. What a template
    puts in ``${}`` stays."""
    out = list(source)
    size = len(source)

    def blank(start: int, end: int) -> None:
        for k in range(start, min(end, size)):
            if out[k] != "\n":
                out[k] = " "

    def text(at: int, quote: str) -> int:
        blank(at, at + 1)
        at += 1
        while at < size:
            if source[at] == "\\":
                blank(at, at + 2)
                at += 2
            elif source[at] == quote:
                blank(at, at + 1)
                return at + 1
            elif quote == "`" and source.startswith("${", at):
                blank(at, at + 1)
                out[at + 1] = ";"
                at = code(at + 2, inside = True)
            else:
                blank(at, at + 1)
                at += 1
        return at

    def code(at: int, inside: bool = False) -> int:
        depth = 0
        while at < size:
            c = source[at]
            if source.startswith("//", at):
                end = source.find("\n", at)
                end = size if end < 0 else end
                blank(at, end)
                at = end
            elif source.startswith("/*", at):
                end = source.find("*/", at)
                end = size if end < 0 else end + 2
                blank(at, end)
                at = end
            elif c in "\"'`":
                at = text(at, c)
            elif c == "/" and _JS_REGEX_BEFORE.search("".join(out[max(0, at - 12) : at])):
                end, group = at + 1, False
                while end < size and source[end] != "\n" and (group or source[end] != "/"):
                    group = {"[": True, "]": False}.get(source[end], group)
                    end += 2 if source[end] == "\\" else 1
                end += 1
                while end < size and source[end].isalpha():
                    end += 1
                blank(at, end)
                at = end
            else:
                if inside and c == "{":
                    depth += 1
                elif inside and c == "}":
                    if depth == 0:
                        out[at] = ";"
                        return at + 1
                    depth -= 1
                at += 1
        return at

    code(0)
    return "".join(out)


def _js_names(source: str) -> tuple[dict[str, list[int]], dict[str, list[int]], set[str]]:
    """(used, defined, called): every name with its lines. Defined anywhere is defined: this looks for slips of the pen,
    not for scopes."""
    text = _bare(source)
    starts = [0, *(m.end() for m in re.finditer("\n", text))]

    def line(at: int) -> int:
        return bisect.bisect_right(starts, at)

    defined: dict[str, list[int]] = {}

    def define(piece: str, at: int) -> None:
        for m in re.finditer(_WORD, piece):
            defined.setdefault(m.group(), []).append(line(at + m.start()))

    for pattern in (
        rf"\b(?:function\*?|class)\s+({_WORD})",
        rf"\bfunction\*?\s*(?:{_WORD})?\s*{_JS_PARENS}",
        rf"{_JS_PARENS}\s*=>",
        rf"({_WORD})\s*=>",
        r"\bcatch\s*\(([^)]*)\)",
        r"\bimport\s+([^;\n]*?)\s+from\b",
        r"\b(?:const|let|var)\s+([\[{][^=;]*[\]}])\s*(?:=|of\b|in\b)",
    ):
        for m in re.finditer(pattern, text):
            define(m.group(1), m.start(1))
    methods = set()
    for m in _JS_METHOD.finditer(text):
        if m.group(1) not in _JS_NOT_METHODS:
            methods.add(m.group(1))
            define(m.group(2), m.start(2))
    for m in re.finditer(r"\b(?:const|let|var)\s+", text):
        # "a = 1, b = [x, y], c": the names at the top of the list, not what they are given.
        depth, k, expects = 0, m.end(), True
        while k < len(text) and k < m.end() + 4000:
            c = text[k]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
                if depth < 0:
                    break
            elif depth == 0 and c == ";":
                break
            elif depth == 0 and c == ",":
                expects = True
            elif depth == 0 and expects and (w := re.compile(_WORD).match(text, k)):
                define(w.group(), k)
                expects, k = False, w.end()
                continue
            elif depth == 0 and c == "\n" and not re.match(r"\s*[,.?:&|+*/=(\[-]", text[k:]):
                if not re.search(r"[,=+*/&|?:(\[-]\s*$", text[m.end() : k]):
                    break
            k += 1

    used: dict[str, list[int]] = {}
    called: set[str] = set()
    for m in re.finditer(rf"(?<![\w$.#@\u00c0-\u024f]){_WORD}", text):
        name = m.group()
        before = text[max(0, m.start() - 40) : m.start()].rstrip()[-8:]
        after = text[m.end() : m.end() + 40].lstrip()
        if name in _JS_KNOWN or (before.endswith(".") and not before.endswith("...")):
            continue
        # A key of an object, a label, a method where it is written, a property of a class.
        if after.startswith(":") and not before.endswith("?") or name in methods:
            continue
        if before[-1:] in ("{", "}", ";", "") and re.match(r"=(?![=>])", after):
            define(name, m.start())
            continue
        used.setdefault(name, []).append(line(m.start()))
        if after.startswith("(") or re.search(r"\b(?:new|extends)$", before):
            called.add(name)
    return used, defined, called


def _node_says(source: str) -> list[tuple[int, str]]:
    """What ``node --check`` finds, read as a module and as a script: it is right if either is."""
    from utils.node_runtime import resolve_node_executable
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    node = resolve_node_executable()
    if not node:
        return []
    said = ""
    for kind in ("module", "commonjs"):
        try:
            done = subprocess.run(
                [node, "--check", f"--input-type={kind}", "-"],
                input = source,
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 10,
                # Nothing of the server's: no tokens, no NODE_OPTIONS.
                env = {k: os.environ[k] for k in ("SYSTEMROOT", "TEMP") if k in os.environ},
                **windows_hidden_subprocess_kwargs(),
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if done.returncode == 0:
            return []
        said = done.stderr
    wrong = re.search(r"^(SyntaxError: .+)$", said, re.M)
    at = re.search(r"^\S*:(\d+)$", said, re.M)
    return [(int(at.group(1)), wrong.group(1))] if wrong and at else []


def _script(source: str, others: set[str]) -> list[tuple[int, str]]:
    # JSX is no JavaScript, and is written in blocks that say it is.
    if re.search(r"(?:return|=>|=|\()\s*<[A-Za-z>]", source):
        return []
    found = _node_says(source)
    if found:
        return found
    used, defined, called = _js_names(source)
    return _slipped_names(used, defined, called, _JS_KNOWN | others)


# ---------------------------------------------------------------- the answer


def _lines(text: str) -> set[str]:
    return {line.strip() for line in text.splitlines() if len(line.strip()) > 3}


def said_before(messages: Iterable[dict]) -> str:
    """The text of a conversation, with what was given to the tools: code that has run is not read again."""
    said: list[str] = []

    def gather(value) -> None:
        if isinstance(value, str):
            said.append(value)
        elif isinstance(value, dict):
            for part in value.values():
                gather(part)
        elif isinstance(value, list):
            for part in value:
                gather(part)

    for message in messages:
        content = message.get("content")
        for part in content if isinstance(content, list) else [content]:
            gather(part.get("text") if isinstance(part, dict) else part)
        for call in message.get("tool_calls") or []:
            arguments = (call.get("function") or {}).get("arguments")
            try:
                gather(json.loads(arguments) if isinstance(arguments, str) else arguments)
            except ValueError:
                gather(arguments)
    return "\n".join(said)


def find(answer: str, already_said: str = "") -> list[tuple[str, int, str, str]]:
    """(language, line, what is wrong, the line itself) for the code of ``answer`` that does not hold together.
    ``already_said``: the messages before it, whose code may be quoted as it was."""
    if "```" not in (answer or ""):
        return []
    blocks = []
    for m in _FENCE.finditer(answer):
        language = m.group(2).lower()
        kind = "Python" if language in _PYTHON else "JavaScript" if language in _SCRIPT else None
        source = textwrap.dedent(m.group(3))
        if kind and len(source) <= _MOST_CHARS:
            blocks.append((kind, source, answer[max(0, m.start() - 120) : m.start()]))
    quoted = _lines(already_said)
    found = []
    for index, (kind, source, before) in enumerate(blocks):
        lines = _lines(source)
        if len(lines) < _FEWEST_LINES or _ON_PURPOSE.search(source):
            continue
        heading = before.rstrip().rsplit("\n", 1)[-1]
        if _SHOWN_AS_WRONG.search(heading) or len(lines & quoted) * 2 > len(lines):
            continue
        # The same code again below: the answer has corrected itself.
        if any(
            k == kind and len(lines & _lines(s)) * 2 > len(lines) for k, s, _ in blocks[index + 1 :]
        ):
            continue
        others: set[str] = set()
        for k, s, _ in blocks[:index] + blocks[index + 1 :]:
            if k == kind:
                others |= set(re.findall(_WORD, s))
        try:
            wrong = (_python if kind == "Python" else _script)(source, others)
        except Exception:  # noqa: BLE001 - a check that breaks never holds an answer
            logger.debug("the code of an answer could not be checked", exc_info = True)
            continue
        rows = source.splitlines()
        for line, what in wrong[:_MOST_TOLD]:
            row = rows[line - 1].strip() if 0 < line <= len(rows) else ""
            if not what.startswith("`") and _PLACEHOLDER.search(row):
                continue
            found.append((kind, line, what, row[:160]))
    return found[:_MOST_TOLD]


def note(found: list[tuple[str, int, str, str]], language: str = "") -> str:
    """What the model is told: only what was seen, and to write again only what changes."""
    told = "\n".join(f"- {kind}, line {line}: {what}: `{row}`" for kind, line, what, row in found)
    return (
        "A check by Ganjalf, not a message of the user, who has said nothing. The code you have just written was "
        "read, not run, and does not hold together:\n"
        f"{told}\n"
        "The user already sees it. Go on from there, without excuses: one short sentence that says what was wrong, "
        "then the whole function or the lines to replace, corrected, in a code block. Do not write the rest again. "
        "What the user asked still holds, also about tools. "
        f"If it is right as it is, say in one sentence why. {language}".rstrip()
    )
