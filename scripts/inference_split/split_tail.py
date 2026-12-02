# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Move the tail of routes/inference.py (from a marker line to EOF) into its own module.

Every reference the moved code makes to a routes.inference global goes through `_inf.<name>`,
so a test that patches routes.inference.<name> still reaches the moved code, and the moved
top-level names are re-exported on routes.inference. Module-time code (decorators, defaults,
annotations, class bodies) only routes names defined before the tail, since the tail's own names
are not on routes.inference until the tail has run.

usage: split_tail.py <inference.py> <marker substring> <new module path> <patched names file>
"""

import ast
import symtable
import sys
from pathlib import Path

src_path, marker, new_path, patched_file = sys.argv[1:5]
src = Path(src_path).read_text(encoding = "utf-8")
lines = src.split("\n")
# The split starts at the comment rule just above the marker line.
mi = next(i for i, l in enumerate(lines) if marker in l)
start = mi - 1 if lines[mi - 1].startswith("# ─") else mi
head_src = "\n".join(lines[:start]).rstrip("\n") + "\n"
tail_lines = lines[start:]
tail_src = "\n".join(tail_lines)
patched = set(Path(patched_file).read_text().split())

full_tree = ast.parse(src)
tail_tree = ast.parse(tail_src)


def bound_at_top(body) -> set:
    out = set()
    for node in body:
        for sub in ast.walk(node):
            if sub is not node and isinstance(
                sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            ):
                pass
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
            continue
        # Walk only statements that bind at module level (if/try/with/for blocks too).
        stack = [node]
        while stack:
            n = stack.pop()
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(n.name)
                continue
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    out.add((a.asname or a.name).split(".")[0])
                continue
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                out.add(n.id)
            if isinstance(
                n, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
            ):
                continue
            stack.extend(ast.iter_child_nodes(n))
    return out


head_body = [n for n in full_tree.body if n.lineno <= start]
tail_defined = bound_at_top(tail_tree.body)
head_defined = bound_at_top(head_body)
overlap = tail_defined & head_defined
if overlap:
    sys.exit(f"names bound both before and in the tail: {sorted(overlap)}")

# Plain top-level imports before the tail: name -> import line to copy into the new module.
direct_imports = {}
for node in head_body:
    if isinstance(node, ast.Import):
        for a in node.names:
            bound = a.asname or a.name.split(".")[0]
            direct_imports[bound] = f"import {a.name}" + (f" as {a.asname}" if a.asname else "")
    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module != "__future__":
        for a in node.names:
            if a.name == "*":
                continue
            bound = a.asname or a.name
            direct_imports[bound] = f"from {node.module} import {a.name}" + (
                f" as {a.asname}" if a.asname and a.asname != a.name else ""
            )


def declared_global(body) -> set:
    out = set()
    for node in body:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Global):
                out.update(sub.names)
    return out


# Module state some function rebinds through `global`: always read and written off _inf.
mutable = declared_global(head_body) | declared_global(tail_tree.body)


def via_inf(name: str) -> bool:
    """Only names a test patches, or that code rebinds, are read off _inf at run time; the rest
    are imported (third-party), bound once from routes.inference, or the tail's own."""
    return name in patched or name in mutable


edits = []  # (lineno in tail, byte col)
needed_imports = set()
needed_bindings = set()
removed_global_lines = set()

table = symtable.symtable(tail_src, "tail", "exec")


def children_by_line(t):
    out = {}
    for c in t.get_children():
        out.setdefault((c.get_name(), c.get_lineno()), []).append(c)
    return out


def comp_targets(node) -> set:
    names = set()
    for gen in node.generators:
        for n in ast.walk(gen.target):
            if isinstance(n, ast.Name):
                names.add(n.id)
    return names


def lambda_params(node) -> set:
    a = node.args
    return (
        {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
        | ({a.vararg.arg} if a.vararg else set())
        | ({a.kwarg.arg} if a.kwarg else set())
    )


def consider(name_node, table_, runtime, local_stack):
    name = name_node.id
    if any(name in s for s in local_stack):
        return
    if name not in tail_defined and name not in head_defined:
        return  # builtin
    if table_ is not None and table_.get_type() in ("function", "class"):
        try:
            sym = table_.lookup(name)
        except KeyError:
            sym = None
        if sym is not None and not sym.is_global():
            return  # local, free or class-local
        if table_.get_type() == "class":
            runtime = False if not runtime else runtime
    if isinstance(name_node.ctx, (ast.Store, ast.Del)):
        # Only a declared global is stored through _inf; anything else binds a local.
        if table_ is None or table_.get_type() != "function":
            return
        try:
            if not table_.lookup(name).is_declared_global():
                return
        except KeyError:
            return
    if isinstance(name_node.ctx, (ast.Store, ast.Del)):
        edits.append((name_node.lineno, name_node.col_offset))  # a declared global
        return
    if name in tail_defined:
        # Not on routes.inference yet at module time; at run time only patched or rebound names
        # need the indirection, the rest are this module's own.
        if runtime and via_inf(name):
            edits.append((name_node.lineno, name_node.col_offset))
        return
    if via_inf(name):
        edits.append((name_node.lineno, name_node.col_offset))
    elif name in direct_imports:
        needed_imports.add(name)
    else:
        needed_bindings.add(name)


def visit(node, table_, runtime, local_stack):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for d in node.decorator_list:
            visit(d, table_, runtime, local_stack)
        args = node.args
        for dflt in args.defaults + [d for d in args.kw_defaults if d is not None]:
            visit(dflt, table_, runtime, local_stack)
        for a in args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg]:
            if a is not None and a.annotation is not None:
                visit(a.annotation, table_, runtime, local_stack)
        if node.returns is not None:
            visit(node.returns, table_, runtime, local_stack)
        kids = children_by_line(table_).get((node.name, node.lineno)) if table_ else None
        child = kids.pop(0) if kids else None
        if child is None:
            sys.exit(f"no symtable for {node.name} at {node.lineno}")
        for stmt in node.body:
            visit(stmt, child, True, [])
        return
    if isinstance(node, ast.ClassDef):
        for d in node.decorator_list + node.bases + [k.value for k in node.keywords]:
            visit(d, table_, runtime, local_stack)
        kids = children_by_line(table_).get((node.name, node.lineno))
        child = kids.pop(0)
        for stmt in node.body:
            visit(stmt, child, runtime, [])
        return
    if isinstance(node, ast.Lambda):
        args = node.args
        for dflt in args.defaults + [d for d in args.kw_defaults if d is not None]:
            visit(dflt, table_, runtime, local_stack)
        # The body runs when called; free names other than params resolve like the enclosing scope.
        visit(node.body, table_, True, local_stack + [lambda_params(node)])
        return
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        visit(node.generators[0].iter, table_, runtime, local_stack)
        inner = local_stack + [comp_targets(node)]
        for i, gen in enumerate(node.generators):
            if i:
                visit(gen.iter, table_, runtime, inner)
            for cond in gen.ifs:
                visit(cond, table_, runtime, inner)
        if isinstance(node, ast.DictComp):
            visit(node.key, table_, runtime, inner)
            visit(node.value, table_, runtime, inner)
        else:
            visit(node.elt, table_, runtime, inner)
        return
    if isinstance(node, ast.Global):
        if (
            table_ is not None
            and table_.get_type() == "function"
            and all(n in tail_defined or n in head_defined for n in node.names)
        ):
            removed_global_lines.add(node.lineno)
        return
    if isinstance(node, ast.Name):
        consider(
            node,
            table_ if table_ is not None and table_.get_type() != "module" else None,
            runtime,
            local_stack,
        )
        return
    for child in ast.iter_child_nodes(node):
        visit(child, table_, runtime, local_stack)


for stmt in tail_tree.body:
    visit(stmt, table, False, [])

# Apply edits right to left per line, with byte offsets.
by_line = {}
for ln, col in edits:
    by_line.setdefault(ln, set()).add(col)
out_lines = list(tail_lines)
for ln, cols in by_line.items():
    raw = out_lines[ln - 1].encode("utf-8")
    for col in sorted(cols, reverse = True):
        raw = raw[:col] + b"_inf." + raw[col:]
    out_lines[ln - 1] = raw.decode("utf-8")
for ln in sorted(removed_global_lines, reverse = True):
    if out_lines[ln - 1].strip().startswith("global "):
        del out_lines[ln - 1]
    else:
        sys.exit(f"global statement at tail line {ln} is not on its own line")

body = "\n".join(out_lines).strip("\n") + "\n"
import_lines = sorted({direct_imports[n] for n in needed_imports})
header = [
    "# SPDX-License-Identifier: AGPL-3.0-only",
    "# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0",
    "",
    '"""{DOC}"""',
    "",
    *import_lines,
    "",
    "# Set by routes.inference before this module runs (see _load_split_routes there): the module",
    "# whose globals these routes read, so a test that patches routes.inference.X reaches them.",
    "_inf: ModuleType",
    "",
    *(
        ["# Bound once: nothing patches or rebinds these on routes.inference."]
        + [f"{n} = _inf.{n}" for n in sorted(needed_bindings)]
        + [""]
        if needed_bindings
        else []
    ),
    "",
]
if not any(l.startswith("from types import ModuleType") for l in import_lines):
    header.insert(5, "from types import ModuleType")
new_src = "\n".join(header) + body
Path(new_path).write_text(new_src, encoding = "utf-8")

exported = sorted(tail_defined)
Path(new_path + ".exports").write_text("\n".join(exported) + "\n")
Path(src_path + ".head").write_text(head_src, encoding = "utf-8")
print(
    f"split at line {start + 1}: {len(tail_lines)} lines, {len(edits)} _inf refs, "
    f"{len(needed_imports)} direct imports, {len(needed_bindings)} bindings, {len(removed_global_lines)} global stmts dropped, "
    f"{len(exported)} names exported"
)
