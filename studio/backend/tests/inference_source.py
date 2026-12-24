# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The text of routes/inference.py with its parts inlined, for tests that read the module's source.

routes/inference.py keeps parts of itself in routes/inference_parts/ and runs them in its own
namespace (_run_part), so inspect.getsource(routes.inference) and the file alone miss them.
"""

import re
from pathlib import Path

ROUTES = Path(__file__).resolve().parents[1] / "routes"


def inference_source() -> str:
    lines = []
    for line in (ROUTES / "inference.py").read_text(encoding = "utf-8").split("\n"):
        # What left the shared namespace is read where it is imported.
        module = re.fullmatch(r"from routes import (memory_estimate)", line)
        if module:
            lines.append((ROUTES / f"{module.group(1)}.py").read_text(encoding = "utf-8"))
            continue
        part = re.fullmatch(r'_run_part\("(\w+)"\)', line)
        lines.append(
            (ROUTES / "inference_parts" / f"{part.group(1)}.py").read_text(encoding = "utf-8")
            if part
            else line
        )
    return "\n".join(lines)
