# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every name a test patches by string: setattr(x, "name", ...), patch.object(x, "name"), patch("a.b.name")."""

import ast, sys
from pathlib import Path

names = set()
for f in sys.argv[1:]:
    try:
        tree = ast.parse(Path(f).read_text(encoding = "utf-8"))
    except Exception:
        continue
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        fn = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
        args = n.args
        if (
            fn in ("setattr", "delattr", "object", "setitem")
            and len(args) >= 2
            and isinstance(args[1], ast.Constant)
            and isinstance(args[1].value, str)
        ):
            names.add(args[1].value)
        if (
            fn in ("setattr", "delattr", "patch")
            and args
            and isinstance(args[0], ast.Constant)
            and isinstance(args[0].value, str)
            and "." in args[0].value
        ):
            names.add(args[0].value.rsplit(".", 1)[1])
        for kw in n.keywords:
            if (
                kw.arg == "name"
                and isinstance(kw.value, ast.Constant)
                and isinstance(kw.value.value, str)
            ):
                names.add(kw.value.value)
print("\n".join(sorted(n for n in names if n.isidentifier())))
