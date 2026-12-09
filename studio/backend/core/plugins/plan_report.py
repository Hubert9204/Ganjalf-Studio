# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: everything a plan's records say, as one file to read or to hand on. Only what was recorded:
credentials are masked when a record is written (core/inference/agent_trace.py), and once more here.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from . import plan_files

MAX_VALUE = 1500


def collect(run_id: str) -> Optional[dict]:
    """The plan with its tasks, reviews, checks, changed files and every event; None when it is gone."""
    from core.inference.agent_trace import redact
    from storage import agent_work_db as db

    run = db.get_run(run_id)
    if run is None:
        return None
    traces = [trace for trace_id in run["traceIds"] if (trace := db.get_trace(trace_id))]
    return redact({**run, "files": plan_files.changes(run_id), "traces": traces})


def _time(ms: Optional[int]) -> str:
    return (
        datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if ms else "-"
    )


def _took(start: Optional[int], end: Optional[int]) -> str:
    if not start or not end:
        return "-"
    seconds = max(0, end - start) // 1000
    return f"{seconds // 60} min {seconds % 60} s" if seconds >= 60 else f"{seconds} s"


def _cell(value: Any) -> str:
    return str("" if value is None else value).replace("|", "\\|").replace("\n", " ")[:300]


def _table(head: list[str], rows: list[list[Any]]) -> list[str]:
    return [
        "| " + " | ".join(head) + " |",
        "|" + " --- |" * len(head),
        *("| " + " | ".join(_cell(cell) for cell in row) + " |" for row in rows),
        "",
    ]


def _fenced(text: str) -> list[str]:
    fence = "```"
    while fence in text:
        fence += "`"
    return [fence, text.strip(), fence, ""]


def markdown(data: dict) -> str:
    """The report in English, like the reports of the agents it holds. Times are UTC."""
    out = [f"# Plan {data['id']}", "", f"**Goal:** {data['goal']}", ""]
    proof = data["checks"].get("verification") or {}
    out += [
        f"- Status: {data['status']}" + (f" ({data['error']})" if data.get("error") else ""),
        f"- Verification: {proof.get('state') or 'none'}",
        *(f"  - {reason}" for reason in proof.get("reasons") or []),
        f"- Started {_time(data['createdAt'])} UTC, took {_took(data['createdAt'], data['finishedAt'])}",
        "",
        "## Tasks",
        "",
    ]
    keys = {task["id"]: task["key"] for task in data["tasks"]}
    out += _table(
        ["Task", "Agent", "Status", "Attempts", "After", "Time"],
        [
            [
                f"{task['key']}: {task['content']}",
                task["agent"],
                "replaced" if task["replaced"] else task["status"],
                len(task["history"]),
                ", ".join(keys.get(i, i) for i in task["dependsOn"]),
                _took(task["startedAt"], task["finishedAt"]),
            ]
            for task in data["tasks"]
        ],
    )
    attempts = [
        [
            task["key"],
            one.get("attempt"),
            one.get("agent"),
            one.get("model"),
            one.get("status"),
            one.get("toolCalls"),
            one.get("tokens"),
            one.get("error"),
        ]
        for task in data["tasks"]
        for one in task["history"]
    ]
    if attempts:
        out += ["## Attempts", ""]
        out += _table(
            ["Task", "Attempt", "Agent", "Model", "Status", "Calls", "Tokens", "Problem"], attempts
        )
    if data["files"] is None:
        out += ["## Files", "", "The state before the plan is not known (any more).", ""]
    else:
        out += ["## Files", ""]
        out += _table(
            ["File", "Change", "By"],
            [
                [
                    item["path"],
                    item["change"],
                    ", ".join(t or "somebody else" for t in item["tasks"]),
                ]
                for item in data["files"]
            ],
        )
    comparison = data["checks"].get("comparison") or {}
    if comparison.get("ran"):
        out += ["## The project's tests", ""]
        for name, title in (
            ("regressions", "Broken by the work"),
            ("fixed", "Repaired by the work"),
            ("preexisting", "Failed before and still do"),
            ("unclear", "Cannot be told apart"),
            ("notes", "Notes"),
        ):
            if comparison.get(name):
                out += [f"- {title}: " + ", ".join(comparison[name])]
        out += [
            f"- `{item['command']}`: "
            + {True: "passed", False: "failed", None: f"did not run ({item.get('why')})"}[
                item["passed"]
            ]
            for item in data["checks"].get("after") or []
        ]
        out += [""]
    for number, review in enumerate(data["reviews"], start = 1):
        out += [f"## Review {number}: {review.get('verdict') or review.get('status')}", ""]
        out += [review["summary"], ""] if review.get("summary") else []
        for finding in review.get("findings") or []:
            where = (
                f"{finding['file']}:{finding['line'] or ''}".rstrip(":") if finding["file"] else "-"
            )
            out += [f"- **{finding['severity']}** {where}: {finding['explanation']}"]
        out += [""]
    for trace in data["traces"]:
        out += [f"## Events ({_time(trace['createdAt'])} UTC)", ""]
        out += _table(
            ["Time", "Task", "Agent", "Event", "Status", "Seconds", "Details"],
            [
                [
                    _time(event["at"]).partition(" ")[2],
                    event["taskId"],
                    event["agent"],
                    " ".join(filter(None, (event["kind"], event["name"]))),
                    event["status"],
                    "" if event["durationMs"] is None else round(event["durationMs"] / 1000, 1),
                    "; ".join(
                        f"{k}: {v}" for k, v in event["data"].items() if v not in ("", [], {})
                    ),
                ]
                for event in trace["events"]
            ],
        )
    if data.get("report"):
        out += ["## Report", "", *_fenced(data["report"])]
    return "\n".join(out)
