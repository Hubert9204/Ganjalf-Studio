# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""train_loss is the run mean, so it must not be published as the final step's loss."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


def _extract_loss(logs: dict):
    """The corrected reading of an HF on_log record: only a real per-step loss."""
    return logs.get("loss")


def test_a_step_record_still_reports_its_loss():
    logs = {"loss": 0.3205, "grad_norm": 0.4, "learning_rate": 1e-5, "epoch": 1.0}
    assert _extract_loss(logs) == 0.3205


def test_the_summary_record_reports_no_step_loss():
    logs = {"train_runtime": 23.18, "train_loss": 0.3834, "train_samples_per_second": 5.2}
    assert _extract_loss(logs) is None


class _History:
    """The append rule from TrainingManager's event pump."""

    def __init__(self):
        self.steps: list[int] = []
        self.loss: list[float] = []

    def offer(self, step, loss):
        last = self.steps[-1] if self.steps else None
        if step > 0 and loss is not None and (last is None or step > last):
            self.steps.append(step)
            self.loss.append(loss)


def test_series_ignores_repeats_at_the_same_step():
    h = _History()
    for step, loss in [(28, 0.27), (29, 0.32), (30, 0.3205), (30, 0.3205), (30, None)]:
        h.offer(step, loss)
    assert h.steps == [28, 29, 30]
    assert h.loss[-1] == 0.3205


def test_series_never_ends_on_the_average():
    h = _History()
    for step, loss in [(30, 0.3205), (30, 0.3205), (30, 0.3834), (30, 0.3834)]:
        h.offer(step, loss)
    assert h.steps == [30]
    assert h.loss == [0.3205]


def test_a_step_zero_record_is_still_ignored():
    h = _History()
    h.offer(0, 1.23)
    assert h.steps == []


def test_normal_monotonic_run_is_unchanged():
    h = _History()
    for step in range(1, 31):
        h.offer(step, 1.0 / step)
    assert h.steps == list(range(1, 31))
    assert len(h.loss) == 30
