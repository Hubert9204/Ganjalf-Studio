# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: programs that only ask which libraries are installed.

`for m in ["openpyxl", "docx"]: importlib.import_module(m)` is how a model looks around before a
job. The name is a variable, so the judge of Python programs could not see what is imported and
asked the user every time. Here the names are read when they can only be the ones written in the
program; anything else stays unseen, and the user is asked as before.
"""

from __future__ import annotations

import ast
import sys
from typing import Iterable, Optional

# Ways to change a variable without naming it as a target.
_BEHIND_THE_BACK = frozenset(
    {
        "globals", "locals", "vars", "setattr", "delattr", "exec", "eval", "compile",
        "__dict__", "__setattr__", "f_globals", "f_locals", "_getframe", "currentframe",
        "modify", "ctypes", "gc",
    }
)  # fmt: skip
_ONLY_ABOUT = frozenset({"__version__", "VERSION", "__name__", "__file__"})
_LOOPS = (ast.For, ast.AsyncFor, ast.comprehension)


def _bound(node: ast.AST) -> Iterable[str]:
    """The names a node gives a value to, in every way Python has."""
    if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
        yield node.id
    elif isinstance(node, ast.arg):
        yield node.arg
    elif isinstance(node, ast.alias):
        yield (node.asname or node.name).split(".")[0]
        if node.name == "*":
            yield "*"
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        yield node.name
    elif isinstance(node, (ast.Global, ast.Nonlocal)):
        yield from node.names
    elif isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
        yield node.attr
    else:
        for field in ("name", "rest"):  # except ... as, match ... as, **rest
            value = getattr(node, field, None)
            if isinstance(value, str):
                yield value


def _written(node: Optional[ast.AST]) -> Optional[list[str]]:
    """The words of a list written in the program."""
    if not isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return None
    if all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts):
        return [e.value for e in node.elts]
    return None


def _only_looked_at(call: ast.Call, nodes: list[ast.AST]) -> bool:
    """The library is not used: it is dropped, or only its version, name or place is read."""
    for node in nodes:
        if isinstance(node, ast.Expr) and node.value is call:
            return True
        if isinstance(node, ast.Assign) and node.value is call:
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                return False
            name = node.targets[0].id
            break
    else:
        return False
    uses = {
        id(n)
        for n in nodes
        if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)
    }
    for node in nodes:
        if isinstance(node, ast.Attribute) and node.attr in _ONLY_ABOUT:
            uses.discard(id(node.value))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in _ONLY_ABOUT
        ):
            uses.discard(id(node.args[0]))
    return not uses


def libraries_asked_for(call: ast.Call, nodes: Iterable[ast.AST]) -> Optional[list[str]]:
    """The names an import with a variable can get, or None when they cannot all be known.

    None too for a module of Python itself: those can delete files or open connections under a
    name the other checks do not follow, and nobody needs to ask whether they are installed.
    """
    nodes = list(nodes)
    if len(call.args) != 1 or call.keywords or not isinstance(call.args[0], ast.Name):
        return None
    wanted = call.args[0].id
    for node in nodes:
        word = getattr(node, "id", None) or getattr(node, "attr", None)
        if word in _BEHIND_THE_BACK:
            return None
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            parts = [getattr(node, "module", None) or "", *(a.name for a in node.names)]
            if any(piece in _BEHIND_THE_BACK for part in parts for piece in part.split(".")):
                return None
    bound = [name for node in nodes for name in _bound(node)]
    if "*" in bound:
        return None
    names: list[str] = []
    loops = [
        n for n in nodes
        if isinstance(n, _LOOPS) and isinstance(n.target, ast.Name) and n.target.id == wanted
    ]  # fmt: skip
    if not loops or bound.count(wanted) != len(loops):
        return None
    for loop in loops:
        words = _written(loop.iter)
        if words is None and isinstance(loop.iter, ast.Name):
            # A list with a name: given once, and used only to be gone through.
            listed = loop.iter.id
            given = [
                n for n in nodes
                if isinstance(n, ast.Assign)
                and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == listed
            ]  # fmt: skip
            read = [
                n for n in nodes
                if isinstance(n, ast.Name) and n.id == listed and isinstance(n.ctx, ast.Load)
            ]  # fmt: skip
            through = {id(n.iter) for n in nodes if isinstance(n, _LOOPS)}
            if len(given) == bound.count(listed) == 1 and all(id(n) in through for n in read):
                words = _written(given[0].value)
        if words is None:
            return None
        names += words
    if any(name.split(".")[0] in sys.stdlib_module_names for name in names):
        return None
    if not all(part.isidentifier() for name in names for part in name.split(".")):
        return None
    return names if _only_looked_at(call, nodes) else None
