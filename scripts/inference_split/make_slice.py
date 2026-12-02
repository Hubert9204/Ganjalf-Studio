# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

r"""Cut one slice off the end of routes/inference.py into routes/<stem>.py and wire the loader.

usage: make_slice.py <backend dir> <marker substring> <stem> <docstring> <patched names file>

The patched names file lists every name a test patches by string; build it with
  python scripts/inference_split/patched_names.py $(grep -rlE "routes\.inference|from routes import|from main import|main\.app" studio/backend/tests tests --include=*.py) > names.txt

Assumes the split-loader block (if present) sits at the end of inference.py; the slice is taken
from the marker to just before that block, and the new stem is loaded before the existing ones
(it held earlier code, so its routes register first).
"""

import subprocess
import sys
import tempfile
from pathlib import Path

backend, marker, stem, doc, patched = sys.argv[1:6]
backend = Path(backend).resolve()
inf = backend / "routes" / "inference.py"
src = inf.read_text(encoding = "utf-8")

LOADER_RULE = "# Routes split out of this module."
loader_at = src.find(LOADER_RULE)
if loader_at != -1:
    # Back up to the "# ─" rule line above the loader comment.
    block_start = src.rfind("\n# ─", 0, loader_at) + 1
    body, loader = src[:block_start], src[block_start:]
else:
    body, loader = src, None

work = Path(tempfile.gettempdir()) / "inference_split_work.py"
work.write_text(body, encoding = "utf-8")
new_path = backend / "routes" / f"{stem}.py"
subprocess.run(
    [
        sys.executable,
        str(Path(__file__).with_name("split_tail.py")),
        str(work),
        marker,
        str(new_path),
        patched,
    ],
    check = True,
)
head = Path(str(work) + ".head").read_text(encoding = "utf-8")
exports = Path(str(new_path) + ".exports").read_text().split()
Path(str(work) + ".head").unlink()
Path(str(new_path) + ".exports").unlink()

text = new_path.read_text(encoding = "utf-8")
text = text.replace(
    '"""{DOC}"""',
    f'"""{doc}\n\nLoaded by routes.inference (never imported on its own), against whose globals it runs: see\n_load_split_routes there."""',
    1,
)
text = text.replace(
    "_inf: ModuleType\n",
    '_inf: ModuleType = globals()["_inf"]\n',
    1,
)
text = text.replace(
    "# Set by routes.inference before this module runs (see _load_split_routes there): the module\n"
    "# whose globals these routes read, so a test that patches routes.inference.X reaches them.\n",
    "# routes.inference puts itself here before this file runs (see _load_split_routes there): the\n"
    "# module whose globals these routes read, so a test that patches routes.inference.X reaches them.\n",
    1,
)
text = (
    text.rstrip("\n")
    + "\n\n\n# Re-exported on routes.inference, where callers and tests have always found them.\n_REEXPORTED = (\n"
    + "".join(f'    "{n}",\n' for n in exports)
    + ")\n"
)
new_path.write_text(text, encoding = "utf-8")

LOADER = '''

# ──────────────────────────────────────────────────────────────────────────
# Routes split out of this module. Each file runs against this module's globals (it reads them as
# `_inf.<name>`) and its top-level names are re-exported here, so callers, and tests that patch
# routes.inference.<name>, keep reaching them. Registration order is unchanged: the split files hold
# what used to be the end of this module, loaded in their original order.
# ──────────────────────────────────────────────────────────────────────────


class _GlobalsView:
    """This module's globals as attributes, for a copy a test executes without registering it."""

    __slots__ = ("_globals",)

    def __init__(self, namespace: dict) -> None:
        object.__setattr__(self, "_globals", namespace)

    def __getattr__(self, name: str):
        try:
            return self._globals[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name: str, value) -> None:
        self._globals[name] = value


def _load_split_routes(stem: str) -> None:
    import importlib.util

    this = sys.modules.get(__name__)
    if this is None or vars(this) is not globals():
        this = _GlobalsView(globals())
    # A test that loads this file under another name gets its own copy, bound to that module.
    name = f"routes.{stem}" if __name__ == "routes.inference" else f"{__name__}.{stem}"
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{stem}.py"))
    module = importlib.util.module_from_spec(spec)
    module._inf = this
    sys.modules[name] = module
    spec.loader.exec_module(module)
    for key in module._REEXPORTED:
        globals()[key] = getattr(module, key)


'''
if loader is None:
    loader = LOADER.lstrip("\n").rstrip("\n") + "\n"
call = f'_load_split_routes("{stem}")\n'
first_call = loader.find('_load_split_routes("')
loader = (
    loader[:first_call] + call + loader[first_call:] if first_call != -1 else loader + "\n\n" + call
)
inf.write_text(head.rstrip("\n") + "\n\n\n" + loader, encoding = "utf-8")
subprocess.run(["ruff", "check", "--select", "I", "--fix", "-q", str(new_path)], check = False)
subprocess.run(
    [
        sys.executable,
        str(backend.parents[1] / "scripts" / "run_ruff_format.py"),
        str(new_path),
        str(inf),
    ],
    check = True,
)
print(f"{new_path.name}: {len(exports)} names")
