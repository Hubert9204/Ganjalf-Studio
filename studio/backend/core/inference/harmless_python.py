"""Ganjalf: ``python3 -c "…"`` that only computes and prints, so a word in its strings is no command.

The terminal's scan looks for blocked words after "(" or ";" wherever they are, quotes included: that is how it
sees what a shell or an interpreter would run later. ``print('medio 4,1 (su 255)')`` was refused as ``su``, on
an Italian "out of 255". Such a string is left out of that one search only when nothing could run it:

- the program is given whole, between quotes in which the shell replaces nothing;
- it uses the plain built-in functions and a few modules that only compute, reaches no other module through them,
  and asks values only for their everyday methods;
- the command has no pipe, no redirection and no substitution, so what is printed goes to the user.

Everything else is searched as before, and so is the rest of the same command.
"""

from __future__ import annotations

import ast
import calendar
import cmath
import collections
import csv
import datetime
import decimal
import fractions
import functools
import inspect
import itertools
import json
import math
import random
import re
import statistics
import textwrap

_MODULES = {
    module.__name__: module
    for module in (
        math, cmath, json, re, statistics, datetime, decimal, fractions, itertools, functools, collections,
        random, textwrap, csv, calendar,
    )
}  # fmt: skip
# Not "operator" and "string": attrgetter and Formatter.get_field reach any attribute by its name in a text.
# Of everything else, only these: a frame, a traceback or a function leads back to every module.
_ATTRIBUTES = frozenset(
    {
        "add", "append", "capitalize", "casefold", "center", "clear", "close", "conjugate", "copy", "count",
        "day", "days", "decode", "denominator", "difference", "discard", "elements", "encode", "end",
        "endswith", "expandtabs", "extend", "fieldnames", "find", "findall", "finditer", "format",
        "fullmatch", "group", "groupdict", "groups", "hour", "imag", "index", "insert", "intersection",
        "is_integer", "isalnum", "isalpha", "isdigit", "isnumeric", "isoformat", "isspace", "issubset",
        "isupper", "islower", "items", "join", "keys", "ljust", "lower", "lstrip", "match", "minute", "month",
        "most_common", "numerator", "partition", "pop", "popitem", "popleft", "quantize", "read",
        "readline", "readlines", "real", "remove", "removeprefix", "removesuffix", "replace", "reverse",
        "rfind", "rindex", "rjust", "rpartition", "rsplit", "rstrip", "search", "second", "seconds",
        "setdefault", "sort", "span", "split", "splitlines", "start", "startswith", "strftime", "strip",
        "sub", "swapcase", "symmetric_difference", "title", "total_seconds", "translate", "union", "update",
        "upper", "values", "weekday", "year", "zfill", "bit_length", "fromkeys", "isdecimal", "today", "now",
        "strptime", "fromisoformat", "from_iterable", "timestamp", "date", "time",
    }
)  # fmt: skip
_BUILT_IN = frozenset(
    {
        "abs", "all", "any", "ascii", "bin", "bool", "bytes", "chr", "complex", "dict", "divmod",
        "enumerate", "filter", "float", "format", "frozenset", "hash", "hex", "int", "isinstance", "iter",
        "len", "list", "map", "max", "min", "next", "oct", "ord", "pow", "print", "range", "repr", "reversed",
        "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip", "open",
        "True", "False", "None", "Exception", "ValueError", "KeyError", "IndexError", "TypeError",
        "ZeroDivisionError", "StopIteration", "OverflowError",
    }
)  # fmt: skip
_NOT_ALLOWED = (
    ast.AsyncFunctionDef, ast.Await, ast.AsyncFor, ast.AsyncWith, ast.ClassDef, ast.Global, ast.Nonlocal,
    ast.Delete, ast.Yield, ast.YieldFrom, ast.Match,
)  # fmt: skip
_LONGEST = 20_000

_QUOTED = r"""(?:'[^']*'|"(?:[^"\\$`]|\\[\s\S])*")"""
_PROGRAM = re.compile(
    r"(?<![^\s;&(])python3?(?:\.\d+)?[ \t]+-c[ \t]+(?P<source>" + _QUOTED + r"+)(?=\s|$|[;&)])"
)


def _read_by_the_shell(quoted: str) -> str:
    """The word the shell makes of quoted pieces one after the other: ``'it'"'"'s'``."""
    return "".join(
        piece[1:-1]
        if piece[0] == "'"
        else re.sub(r'\\(["\\$`])', r"\1", piece[1:-1].replace("\\\n", ""))
        for piece in re.findall(_QUOTED, quoted)
    )


def _module_part(module: str, name: str) -> bool:
    """Whether ``module.name`` is there and is no module itself: ``re.enum.sys`` leads anywhere."""
    part = getattr(_MODULES[module], name, None)
    return not name.startswith("_") and part is not None and not inspect.ismodule(part)


def only_computes(source: str) -> bool:
    """Whether a program can do nothing but compute, read a file and print."""
    if len(source) > _LONGEST:
        return False
    try:
        tree = ast.parse(source)
        nodes = list(ast.walk(tree))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    modules: dict[str, str] = {}
    own: set[str] = set()
    for node in nodes:
        if isinstance(node, _NOT_ALLOWED):
            return False
        if isinstance(node, ast.Import):
            for one in node.names:
                if one.name not in _MODULES:
                    return False
                modules[one.asname or one.name] = one.name
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in _MODULES:
                return False
            for one in node.names:
                if not _module_part(node.module, one.name):
                    return False
                own.add(one.asname or one.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            own.add(node.id)
        elif isinstance(node, ast.arg):
            own.add(node.arg)
        elif isinstance(node, ast.FunctionDef):
            own.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            own.add(node.name)
    if own & (set(modules) | _BUILT_IN) or any(
        name.startswith("_") and name != "_" for name in own
    ):
        return False
    parts = {
        id(node.value): node.attr
        for node in nodes
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
    }
    files = {id(node.func): node for node in nodes if isinstance(node, ast.Call)}
    for node in nodes:
        if isinstance(node, ast.Attribute):
            of_module = isinstance(node.value, ast.Name) and node.value.id in modules
            if not of_module and node.attr not in _ATTRIBUTES:
                return False
        if not isinstance(node, ast.Name):
            continue
        if node.id in modules:
            # A module is only ever asked for one of its parts, never handed on.
            if id(node) not in parts or not _module_part(modules[node.id], parts[id(node)]):
                return False
        elif node.id == "open":
            call = files.get(id(node))
            if call is None or not _only_reads(call):
                return False
        elif node.id not in own and node.id not in _BUILT_IN:
            return False
    return True


def _only_reads(call: ast.Call) -> bool:
    given = [*call.args[1:2], *(one.value for one in call.keywords if one.arg == "mode")]
    if any(one.arg in (None, "opener") for one in call.keywords) or len(call.args) > 2:
        return False
    if any(isinstance(one, ast.Starred) for one in call.args):
        return False
    return all(isinstance(one, ast.Constant) and one.value in ("r", "rt", "rb") for one in given)


def without_harmless_programs(command: str, quote_states) -> str:
    """The command as the search for blocked words has to read it."""
    found = [
        match
        for match in _PROGRAM.finditer(command)
        if match.start() < len(quote_states) and not quote_states[match.start()]
    ]
    if not found:
        return command
    rest, at = [], 0
    for match in found:
        rest.append(command[at : match.start()])
        at = match.end()
    outside = "".join([*rest, command[at:]])
    # Even between quotes: what the rest does with them is not looked into here. Nor is another "python3",
    # set up by an alias, a function or a PATH of its own.
    if re.search(r"[|<>`$=]|\(\s*\)|\balias\b", outside):
        return command
    kept, at = [], 0
    for match in found:
        source = _read_by_the_shell(match["source"])
        kept.append(command[at : match.start()])
        kept.append("python3 -c ''" if only_computes(source) else match[0])
        at = match.end()
    return "".join([*kept, command[at:]])
