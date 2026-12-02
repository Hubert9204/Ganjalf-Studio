# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cut the end of studio/backend/routes/inference.py into a part file run in its namespace.

usage: cut_part.py <marker substring> <stem> <one-line description>

The text from the marker line (or the "# ─" rule just above it) to the parts loader at the end of
inference.py moves, unchanged, to routes/inference_parts/<stem>.py. inference.py then runs that file with its own
globals, before any part cut earlier (those held later code), so the module ends up exactly as it
was: same names, same route order, and a test that patches routes.inference.X reaches the part.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROUTES = REPO / "studio" / "backend" / "routes"
# No __init__.py: package walkers (pkgutil, setuptools find) must not import a part on its own.
PARTS = ROUTES / "inference_parts"
INFERENCE = ROUTES / "inference.py"
LOADER_MARK = "# Parts of this module, kept in their own files."

LOADER = """# ──────────────────────────────────────────────────────────────────────────
# Parts of this module, kept in their own files. Each runs here, with this module's globals, in the
# order it held in this file, so the module is the same as when they were inline: same names, same
# route order, and patches on routes.inference.<name> reach them. See scripts/inference_split.
# ──────────────────────────────────────────────────────────────────────────


def _run_part(stem: str) -> None:
    path = Path(__file__).with_name("inference_parts") / f"{stem}.py"
    exec(compile(path.read_text(encoding = "utf-8"), str(path), "exec"), globals())


"""

HEADER = """# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# {description}
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.

"""


def main() -> None:
    marker, stem, description = sys.argv[1:4]
    lines = INFERENCE.read_text(encoding = "utf-8").split("\n")
    loader_at = next((i for i, line in enumerate(lines) if line.startswith(LOADER_MARK)), None)
    if loader_at is None:
        body, loader = lines, LOADER.split("\n")
    else:
        body, loader = lines[: loader_at - 1], lines[loader_at - 1 :]
    start = next(i for i, line in enumerate(body) if marker in line)
    # Take the comment block above the marker along (section banners, notes), blank lines included.
    while start > 0 and (body[start - 1].startswith("#") or not body[start - 1].strip()):
        start -= 1
    while not body[start].strip():
        start += 1
    part = "\n".join(body[start:]).strip("\n") + "\n"
    head = "\n".join(body[:start]).rstrip("\n") + "\n"
    target = PARTS / f"{stem}.py"
    PARTS.mkdir(exist_ok = True)
    if target.exists():
        sys.exit(f"{target} exists")
    target.write_text(HEADER.format(description = description) + part, encoding = "utf-8")
    loader_text = "\n".join(loader).rstrip("\n") + "\n"
    call = f'_run_part("{stem}")\n'
    first = loader_text.find('_run_part("')
    loader_text = (
        (loader_text[:first] + call + loader_text[first:]) if first != -1 else loader_text + call
    )
    INFERENCE.write_text(head + "\n\n" + loader_text, encoding = "utf-8")
    print(f"{target.name}: {len(part.splitlines())} lines from line {start + 1}")


if __name__ == "__main__":
    main()
