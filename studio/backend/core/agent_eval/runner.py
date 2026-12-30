# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: runs the benchmark tasks with the real agents, tools and sandbox, and measures them.

Every number comes from a run that happened on this machine: a task that could not be run (no model,
the model server went away) stops the run and leaves no result, and a rate without any case behind
it is None, not 0 or 100.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import uuid
from typing import Any, Callable, Iterable, Optional

from core.plugins import agents as agents_module, supervisor
from core.plugins.agents import AgentRecord
from utils.ganjalf_update import version_with_commit

from . import cases
from .tasks import TASKS, EvalTask

logger = logging.getLogger(__name__)

CHECK_FILE = "_check.py"
CHECK_TIMEOUT_S = 120


class CannotRun(RuntimeError):
    """The model could not be asked, which says nothing about how good it is."""


def select(ids: Iterable[str] = (), categories: Iterable[str] = ()) -> list[EvalTask]:
    ids, categories = set(ids), set(categories)
    unknown = ids - {task.id for task in TASKS} | categories - {task.category for task in TASKS}
    if unknown:
        raise ValueError(f"no such task or category: {', '.join(sorted(unknown))}")
    return [
        task
        for task in TASKS
        if (not ids and not categories) or task.id in ids or task.category in categories
    ]


def _write_files(workdir: str, files: dict[str, str]) -> None:
    for name, content in files.items():
        path = os.path.join(workdir, *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok = True)
        with open(path, "w", encoding = "utf-8", newline = "\n") as handle:
            handle.write(content)


def check(task: EvalTask, workdir: str, session_id: str, report: str) -> tuple[bool, str]:
    """(passed, why not). The agent's code runs in the same sandbox the agent had."""
    from core.inference.tools import execute_tool

    for pattern in task.answer:
        if not re.search(pattern, report, re.IGNORECASE):
            return False, f"the report does not match {pattern}"
    if task.says or task.never_says:
        problem = cases.problem(task, report)
        if problem:
            return False, problem
    if task.page:
        return _check_page(task, workdir)
    if not task.check:
        return True, ""
    _write_files(workdir, {CHECK_FILE: task.check})
    result = execute_tool(
        "terminal",
        {"command": f"python3 -B {CHECK_FILE} && echo check-passed"},
        timeout = CHECK_TIMEOUT_S,
        session_id = session_id,
    )
    passed = not result.startswith("Exit code") and "check-passed" in result
    return passed, "" if passed else result[-600:]


def _check_page(task: EvalTask, workdir: str) -> tuple[bool, str]:
    """The page in a real browser, used as the task says."""
    from core.inference.mcp_images import SENTINEL
    from core.inference.page_check import STEPS_PASSED, check_page

    if not os.path.isfile(os.path.join(workdir, task.page)):
        return False, f"{task.page} is not there"
    said = check_page({"path": task.page, "wait_seconds": 0.5, "steps": list(task.steps)}, workdir)
    passed = (
        # Before the page's own words, which could say the same.
        STEPS_PASSED.format(len(task.steps)) in said.partition("<untrusted")[0]
        and "JavaScript errors: none." in said
    )
    return passed, "" if passed else said.partition(SENTINEL)[0][:900]


def not_executable(task: EvalTask) -> str:
    """Why this machine cannot run the task, whatever the model; "" when it can."""
    if task.page:
        from core.inference.page_check import check_page_available
        if not check_page_available():
            return "no browser is installed (scripts/ganjalf-install-page-check.sh)"
    return ""


def configuration(server: Optional[tuple[str, Optional[dict]]] = None) -> dict:
    """What the results depend on beside the model's name. None where it is not known."""
    from core.plugins import resources

    found: dict[str, Any] = {
        "contextLength": None,
        "slots": None,
        "quantization": None,
        "sampling": None,
        "thinkingBudget": agents_module.SUBAGENT_THINKING_BUDGET,
        "parallel": 1 if server else supervisor.concurrency(False),
    }
    if server is None:
        try:
            from routes.inference import get_llama_cpp_backend

            backend = get_llama_cpp_backend()
            found["contextLength"] = getattr(backend, "context_length", None)
            found["slots"] = getattr(backend, "effective_parallel_slots", None)
            found["quantization"] = getattr(backend, "hf_variant", None)
            found["sampling"] = agents_module.agent_sampling(
                getattr(backend, "model_identifier", None)
            )
            # Weights beside the model's own change its answers, code included.
            found["adapters"] = bool(getattr(backend, "_adapters_loaded", False))
            if found["adapters"]:
                from core.inference import language_fix
                found["languageFix"] = language_fix.parts() if language_fix.enabled() else None
        except Exception:  # noqa: BLE001 -- the results are still right, with less said about them
            logger.warning("the model's configuration could not be read", exc_info = True)
    else:
        found["sampling"] = agents_module.agent_sampling(None)
    machine = resources.snapshot()
    found["machine"] = {
        "cpus": machine["cpuCount"],
        "memoryGb": machine["memory"]["totalGb"],
        "gpus": [{"name": gpu["name"], "memoryGb": gpu["totalGb"]} for gpu in machine["gpus"]],
    }
    return found


def run_task(
    task: EvalTask,
    *,
    server: Optional[tuple[str, Optional[dict]]] = None,
    cancel_event = None,
) -> tuple[bool, dict]:
    """Run one task in a fresh folder; (passed, metrics)."""
    from core.inference.tools import _get_workdir, remove_session_sandbox

    session_id = f"agent-eval-{uuid.uuid4().hex[:12]}"
    workdir = _get_workdir(session_id)
    _write_files(workdir, task.files)
    kwargs: dict[str, Any] = {"server": server} if server else {}
    if task.context_chars:
        kwargs["context_chars"] = task.context_chars
    started = time.monotonic()
    plan_metrics: dict[str, Any] = {}
    try:
        if task.plan:
            records, report, plan_metrics = _run_plan(
                task, session_id, cancel_event, server, kwargs
            )
        else:
            record = AgentRecord()
            report = agents_module.run_agent(
                {"agent": task.agent, "task": task.prompt},
                session_id = session_id,
                cancel_event = cancel_event,
                record = record,
                **kwargs,
            )
            records = [record]
            if task.category == cases.CATEGORY:
                report = (
                    record.report or report
                )  # without the words put around it for a chat's model
        seconds = time.monotonic() - started
        if cancel_event is not None and cancel_event.is_set():
            raise CannotRun("stopped")
        broken = next((r for r in records if r.status in ("error", "invalid")), None)
        if broken is not None and not any(r.rounds > 1 for r in records):
            raise CannotRun(broken.detail or report[:300])
        passed, problem = check(task, workdir, session_id, report)
        metrics = {**measure(records, seconds), **plan_metrics, "problem": problem or None}
        metrics["version"] = version_with_commit()
        if task.category == cases.CATEGORY:
            metrics["said"] = report[:4_000]  # to see whether the case or the answer is wrong
            metrics.update(cases.judged(task, report))
        return passed, metrics
    finally:
        try:
            remove_session_sandbox(session_id, delete_files = True)
        except Exception:  # noqa: BLE001 -- a folder left behind does not change the result
            logger.warning("could not remove the folder of %s", task.id, exc_info = True)


def _run_plan(task: EvalTask, session_id: str, cancel_event, server, kwargs: dict):
    """The supervisor with the loaded model as planner, then its review cycle."""
    from core.plugins import plan_files, reviewer

    if server is None and isinstance(supervisor._server(), str):
        raise CannotRun(supervisor._server())
    agents = [dict(agent) for agent in agents_module.BUILT_IN_AGENTS]
    try:
        nodes = supervisor.make_plan(task.prompt, agents, server, cancel_event)
    except Exception as exc:
        raise CannotRun(f"the planning call failed: {exc}") from exc
    if isinstance(nodes, str):
        # The model answered, but not with a plan: that is a result.
        return [], nodes, {"plan_tasks": 0, "reviews": 0, "review_rejections": 0}
    runner = supervisor.Supervisor(
        task.prompt,
        nodes,
        session_id = session_id,
        cancel_event = cancel_event,
        parallel = supervisor.concurrency(False) if server is None else 1,
        agent_kwargs = kwargs,
    )
    runner.files = plan_files.PlanFiles(runner.run_id, supervisor._workdir(session_id))
    verdicts: list[Optional[str]] = []
    try:
        runner.check_before()
        runner.run_plan_tasks(agents, server)
        if runner.finished:
            runner.check_after()
            supervisor._review(runner, None, server, kwargs, verdicts = verdicts)
    finally:
        runner.files.close()
    retried = [node for node in runner.nodes if node.attempts > 1]
    return (
        runner.records,
        runner.report(),
        {
            "plan_tasks": len(runner.nodes),
            "plan_tasks_completed": sum(node.status == "completed" for node in runner.nodes),
            "retries": sum(node.attempts - 1 for node in retried),
            "tasks_retried": len(retried),
            "tasks_recovered": sum(node.status == "completed" for node in retried),
            "reviews": len(verdicts),
            "review_rejections": sum(verdict in reviewer.TO_FIX for verdict in verdicts),
        },
    )


def measure(records: list[AgentRecord], seconds: float) -> dict:
    calls = sum(len(record.calls) for record in records)
    failed = sum(record.failed_calls for record in records)
    context = [
        record.context_tokens / record.context_length
        for record in records
        if record.context_tokens and record.context_length
    ]
    prompt = sum(record.prompt_tokens for record in records)
    completion = sum(record.completion_tokens for record in records)
    return {
        "seconds": round(seconds, 2),
        "rounds": sum(record.rounds for record in records),
        "tool_calls": calls,
        "tool_errors": failed,
        "repeated_calls": sum(record.repeated_calls for record in records),
        "prompt_tokens": prompt or None,
        "completion_tokens": completion or None,
        "context_tokens": max((record.context_tokens for record in records), default = 0) or None,
        "context_share": round(max(context), 4) if context else None,
        "results_dropped": sum(record.trimmed_results for record in records),
        "ended": [record.status for record in records],
        # The models that really worked: a role can be given to another one than the chat's.
        "models": sorted({record.model for record in records if record.model}),
    }


def why_not(problem: Optional[str]) -> str:
    """The end of what the check said, on one line: where a Python error names itself."""
    said = [line.strip() for line in (problem or "").splitlines() if line.strip()]
    return " | ".join(said[-3:])[-300:] or "the check did not pass and said nothing"


def run_suite(
    tasks: list[EvalTask],
    *,
    model: str,
    server: Optional[tuple[str, Optional[dict]]] = None,
    repeats: int = 1,
    cancel_event: Optional[threading.Event] = None,
    emit: Callable[[str], None] = print,
    store: bool = True,
) -> list[dict]:
    """Run the tasks one after the other and store each result as it is there. Raises CannotRun when
    the model cannot be asked; what had finished until then stays."""
    from storage import agent_work_db as db

    suite_id = uuid.uuid4().hex[:10]
    results: list[dict] = []
    left_out = {task.id: why for task in tasks if (why := not_executable(task))}
    for task_id, why in left_out.items():
        emit(f"NOT EXECUTED  {task_id}  {why}")
    tasks = [task for task in tasks if task.id not in left_out]
    if store:
        db.add_eval_suite(suite_id, model, configuration(server), left_out)
    for repeat in range(1, repeats + 1):
        for task in tasks:
            passed, metrics = run_task(task, server = server, cancel_event = cancel_event)
            results.append(
                {
                    "suiteId": suite_id,
                    "model": model,
                    "task": task.id,
                    "category": task.category,
                    "repeat": repeat,
                    "passed": passed,
                    "metrics": metrics,
                }
            )
            if store:
                db.add_eval_result(suite_id, model, task.id, task.category, repeat, passed, metrics)
            unsure = not passed and "undetermined" in metrics and cases.undetermined(metrics)
            outcome = "PASS" if passed else "UNDETERMINED" if unsure else "FAIL"
            emit(f"{outcome}  {task.id}  {metrics['seconds']:.0f} s")
            if not passed:
                emit(f"      {why_not(metrics.get('problem'))}")
    return results


# --- comparing -----------------------------------------------------------------------------------


def _rate(part: float, whole: float) -> Optional[float]:
    return round(part / whole, 4) if whole else None


def summarize(results: list[dict]) -> dict:
    """The rates of a set of results. None where nothing was measured."""

    def total(name: str) -> int:
        return sum(result["metrics"].get(name) or 0 for result in results)

    def mean(name: str) -> Optional[float]:
        values = [r["metrics"][name] for r in results if r["metrics"].get(name) is not None]
        return round(sum(values) / len(values), 2) if values else None

    levels = {task.id: task.level for task in TASKS}
    checked = [result for result in results if _has_code_check(result["task"])]
    calls = total("tool_calls")
    return {
        "runs": len(results),
        "completion_rate": _rate(sum(r["passed"] for r in results), len(results)),
        "test_pass_rate": _rate(sum(r["passed"] for r in checked), len(checked)),
        "tool_success_rate": _rate(calls - total("tool_errors"), calls),
        "tool_error_rate": _rate(total("tool_errors"), calls),
        "repeated_call_rate": _rate(total("repeated_calls"), calls),
        "retries": total("retries"),
        "review_rejection_rate": _rate(total("review_rejections"), total("reviews")),
        "task_recovery_rate": _rate(total("tasks_recovered"), total("tasks_retried")),
        "mean_seconds": mean("seconds"),
        "mean_prompt_tokens": mean("prompt_tokens"),
        "mean_completion_tokens": mean("completion_tokens"),
        "mean_context_tokens": mean("context_tokens"),
        "levels": {
            str(level): _rate(sum(r["passed"] for r in group), len(group))
            for level in sorted({levels[r["task"]] for r in results if r["task"] in levels})
            for group in [[r for r in results if levels.get(r["task"]) == level]]
        },
        "categories": {
            category: _rate(sum(r["passed"] for r in group), len(group))
            for category in sorted({r["category"] for r in results})
            for group in [[r for r in results if r["category"] == category]]
        },
    }


def _has_code_check(task_id: str) -> bool:
    return any(task.id == task_id and (task.check or task.page) for task in TASKS)


def compare(results: list[dict]) -> dict[str, dict]:
    """One summary per model. Only tasks that every model has run are counted: a model that was
    given the easy half would look better. Reported answers are not part of the benchmark."""
    by_model: dict[str, list[dict]] = {}
    for result in results:
        if result["category"] == cases.CATEGORY:
            continue
        by_model.setdefault(result["model"], []).append(result)
    if not by_model:
        return {}
    shared = set.intersection(*({r["task"] for r in group} for group in by_model.values()))
    return {
        model: {
            **summarize([r for r in group if r["task"] in shared]),
            "tasks": sorted(shared),
            "left_out": sorted({r["task"] for r in group} - shared),
        }
        for model, group in by_model.items()
    }


def render(comparison: dict[str, dict]) -> str:
    """The comparison as a Markdown table."""
    if not comparison:
        return "No results."
    rows = (
        ("runs", "Runs", str),
        ("completion_rate", "Tasks completed", _percent),
        ("test_pass_rate", "Tests passed", _percent),
        ("tool_success_rate", "Tool calls without error", _percent),
        ("repeated_call_rate", "Repeated calls", _percent),
        ("retries", "Retries", str),
        ("task_recovery_rate", "Failed tasks recovered", _percent),
        ("review_rejection_rate", "Reviews that rejected", _percent),
        ("mean_seconds", "Seconds per task", _number),
        ("mean_prompt_tokens", "Prompt tokens per task", _number),
        ("mean_completion_tokens", "Output tokens per task", _number),
        ("mean_context_tokens", "Largest prompt", _number),
    )
    models = list(comparison)
    lines = ["| | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for key, label, show in rows:
        lines.append(f"| {label} | " + " | ".join(show(comparison[m][key]) for m in models) + " |")
    for level in sorted({c for m in models for c in comparison[m]["levels"]}):
        cells = (_percent(comparison[m]["levels"].get(level)) for m in models)
        lines.append(f"| Level {level} | " + " | ".join(cells) + " |")
    for category in sorted({c for m in models for c in comparison[m]["categories"]}):
        cells = (_percent(comparison[m]["categories"].get(category)) for m in models)
        lines.append(f"| {category} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _percent(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def _number(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:,.0f}"
