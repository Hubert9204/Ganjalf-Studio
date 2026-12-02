# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Undefined-name check for routes/inference.py read as one file with its parts inlined.

A part read alone uses names it does not define (they come from inference.py), so this puts the
parts back where _run_part runs them and asks ruff for undefined names (F821, F822) on the whole.
Only findings inside a part are reported: those are what a cut can break, while inference.py's own
lines are what they were before any cut.
"""

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROUTES = REPO / "studio" / "backend" / "routes"


def combined() -> tuple[str, list[tuple[str, int]]]:
    """The module as one text, and for each of its lines the (file, line) it came from."""
    main = (ROUTES / "inference.py").read_text(encoding = "utf-8").split("\n")
    text: list[str] = []
    origin: list[tuple[str, int]] = []
    for number, line in enumerate(main, 1):
        call = re.fullmatch(r'_run_part\("(\w+)"\)', line)
        if call is None:
            text.append(line)
            origin.append(("inference.py", number))
            continue
        name = f"{call.group(1)}.py"
        for part_number, part_line in enumerate(
            (ROUTES / "inference_parts" / name).read_text(encoding = "utf-8").split("\n"), 1
        ):
            text.append(part_line)
            origin.append((name, part_number))
    return "\n".join(text), origin


def main() -> int:
    text, origin = combined()
    result = subprocess.run(
        [
            "ruff",
            "check",
            "--no-cache",
            "--isolated",
            "--select",
            "F821,F822",
            "--output-format",
            "concise",
            "--stdin-filename",
            "inference_combined.py",
            "-",
        ],
        input = text,
        capture_output = True,
        text = True,
        cwd = REPO,
    )
    findings = []
    for line in result.stdout.splitlines():
        found = re.match(r"inference_combined\.py:(\d+):(\d+): (.*)", line)
        if found:
            name, number = origin[int(found.group(1)) - 1]
            if name == "inference.py":
                continue
            findings.append(
                f"studio/backend/routes/{name}:{number}:{found.group(2)}: {found.group(3)}"
            )
    if findings:
        print("\n".join(findings))
        return 1
    if "inference_combined.py" not in result.stdout and result.returncode != 0:
        print(result.stdout + result.stderr)
        return result.returncode
    print("ok: routes/inference.py and its parts resolve every name")
    return 0


if __name__ == "__main__":
    sys.exit(main())
