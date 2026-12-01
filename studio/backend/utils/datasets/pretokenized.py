# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pre-tokenized text datasets: rows that already hold ``input_ids`` (optionally ``attention_mask`` and ``labels``). Format detection reports them as their own format; only datasets no other format matched are claimed."""

PRETOKENIZED_FORMAT = "pretokenized"
_SAMPLE_ROWS = 20


def _is_token_list(value) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) > 0
        and all(isinstance(x, int) and not isinstance(x, bool) for x in value)
    )


def is_pretokenized_dataset(dataset) -> bool:
    from .format_detection import _sample_dataset_rows

    rows = _sample_dataset_rows(dataset, limit = _SAMPLE_ROWS)
    if not rows:
        return False
    for row in rows:
        if not isinstance(row, dict) or not _is_token_list(row.get("input_ids")):
            return False
        labels = row.get("labels")
        if labels is not None and (
            not _is_token_list(labels) or len(labels) != len(row["input_ids"])
        ):
            return False
    return True


def _column_names(dataset) -> list[str]:
    """Columns the trainer's rows expose: a map-style ``set_format(columns = ...)`` hides the rest."""
    names = getattr(dataset, "column_names", None)
    if names:
        fmt = getattr(dataset, "format", None)
        if (
            isinstance(fmt, dict)
            and fmt.get("columns") is not None
            and not fmt.get("output_all_columns")
        ):
            return [c for c in names if c in fmt["columns"]]
        return list(names)
    return list(next(iter(dataset)).keys())
