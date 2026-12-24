# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a file that only says why it could not be made is not the file that was asked for.

A local model that cannot do a task tends to write the reason into the file it had to produce and to end
with "done" (seen live: a result file holding "Error: the module is missing"). The file did change, so
the plan went on. This reads what the task wrote; it never judges whether the work is good.
"""

from __future__ import annotations

import ast
import os
import re
from typing import Iterable

_PLAIN = {".txt", ".md", ".csv", ".json", ".html", ".log", ".yaml", ".yml", ".xml", ""}
# Longer than this it is a document that may well speak of errors.
_LONGEST = 1200
_EXCUSE = re.compile(
    r"^[\s#*\-\[{\"'<>!p]*(?:(?:error|errore|result|risultato|status|stato|output)\"?\s*[:=]\s*\"?)?"
    r"(?:error\b|errore\b|traceback \(most recent|"
    r"(?:it is |è |e' )?(?:impossible|impossibile|not possible|non (?:è |e' )?(?:stato )?possibile)\b|"
    r"(?:i |we )?(?:could ?n[o']t|can ?not|can't|was not able to|am unable to|unable to|failed to)\b|"
    r"(?:il |la |lo |i )?(?:file|modulo|dato|dati|data|module)\b[^.\n]{0,60}"
    r"(?:not found|missing|does not exist|non (?:è stato )?trovat|non esiste|mancant)|"
    r"(?:non (?:sono riuscito|riesco|posso)|manca(?:no)? (?:il|la|i|lo)\b))",
    re.I,
)


def _unwritten_functions(text: str) -> list[str]:
    """Functions whose whole body is `raise NotImplementedError`, outside abstract classes."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    abstract: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and (
            node.bases
            or any(
                "abstract" in ast.dump(d)
                for f in node.body
                for d in getattr(f, "decorator_list", ())
            )
        ):
            abstract.update(node.body)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node in abstract:
            continue
        body = [
            s
            for s in node.body
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
        ]
        if (
            len(body) == 1
            and isinstance(body[0], ast.Raise)
            and "NotImplementedError" in ast.dump(body[0])
        ):
            found.append(node.name)
    return found


def excuse(
    root: str,
    changed: Iterable[str],
    task: str = "",
) -> str:
    """What is wrong with the files a task says are done; "" when nothing is. A task about errors, or for
    a skeleton to fill in later, may well want exactly that."""
    about_errors = bool(
        re.search(r"\b(?:error|errori?|traceback|logs?|message|messaggi)", task, re.I)
    )
    skeleton = bool(
        re.search(
            r"\b(?:skeleton|stubs?|scheletro|interfac|abstract|astratt|placeholder)", task, re.I
        )
    )
    for relative in changed:
        path = os.path.join(root, relative)
        kind = os.path.splitext(relative)[1].lower()
        name = os.path.basename(relative).lower()
        if (
            kind not in _PLAIN | {".py"}
            or os.path.islink(path)
            or name.startswith((".", "readme", "changelog"))
        ):
            continue
        try:
            if os.path.getsize(path) > 200_000:
                continue
            with open(path, encoding = "utf-8") as handle:
                text = handle.read()
        except (OSError, UnicodeDecodeError):
            continue
        if kind == ".py":
            missing = [] if skeleton else _unwritten_functions(text)
            if missing:
                return (
                    f"{relative} still has functions with nothing in them: {', '.join(missing[:5])}"
                )
        elif not about_errors and text.strip() and len(text) <= _LONGEST and _EXCUSE.match(text):
            line = " ".join(text.split())[:140]
            return f'{relative} holds the reason it could not be made, not what was asked: "{line}"'
    return ""
