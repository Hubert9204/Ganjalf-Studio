# SPDX-License-Identifier: AGPL-3.0-only

"""Ganjalf: no pull request waits for a macOS runner unless GANJALF_MACOS_CI asks for one.

GitHub often has none to give; the job is then cancelled, the run turns red and mails its owner.
"""

import yaml

from test_macos_slots_per_commit import WORKFLOWS, _job_runs_on_macos, _on

SWITCH = "vars.GANJALF_MACOS_CI"
# It measures how long each runner is waited for, and starts only when its own file changes.
MEASURES_THE_WAIT = {"runner-pool-probe.yml"}


def test_pull_requests_start_no_macos_job_by_default():
    waiting = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        doc = yaml.safe_load(path.read_text(encoding = "utf-8"))
        triggers = _on(doc)
        if path.name in MEASURES_THE_WAIT or not isinstance(triggers, dict):
            continue
        if "pull_request" not in triggers:
            continue
        for name, job in doc["jobs"].items():
            if not _job_runs_on_macos(job, doc):
                continue
            matrix = (job.get("strategy") or {}).get("matrix")
            # Either the matrix leaves macOS out, or the job that picks its legs does.
            legs = (
                matrix.get("exclude", []) if isinstance(matrix, dict) else doc["jobs"].get("select")
            )
            if SWITCH not in str(job.get("if", "")) and SWITCH not in str(legs):
                waiting.append(f"{path.name}: {name}")
    assert not waiting, f"these start a macOS job on a pull request: {waiting}"
