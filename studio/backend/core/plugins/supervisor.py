# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: run_plan, a supervisor over the sub-agents of run_agent (core/plugins/agents.py).

A plan is a graph of tasks, each given to an agent. The supervisor runs what is ready, hands each
task the results it depends on, retries what failed within limits, has the result reviewed when
asked, and returns one report. It decides nothing by itself that the model or the user did not put
in the plan, except the order.

* The tasks come from the caller, or from one planning call to the loaded model.
* How many agents run at once follows the model server's slots, not a wish: with one slot they take
  turns. Agents that can change files also take turns, unless they name separate files.
* A task that cannot be done does not end the plan at once: the planner may split what is left anew
  (GANJALF_SUPERVISOR_REPLANS times); what is done stays done.
* An agent that needs the user's decision asks for it (``RESULT: question``): the plan stops there and
  goes on with the answer.
* The plan is stored (storage/agent_work_db.py). After a restart it is interrupted, and only an
  explicit ``resume`` continues it, from the tasks that had not completed.

Approving run_plan approves its agents' work, as for run_agent. A read-only task never moves to an
agent that can write.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from core.devices import sync as device_sync
from core.inference import file_history
from storage.agent_work_db import ASKS

from . import (
    agent_toolset,
    agents as agents_module,
    model_router,
    hollow_files,
    plan_files,
    project_checks,
    project_facts,
    project_outline,
    resources,
    reviewer,
)
from .agents import AgentRecord, CIRCLING_CALLS, MAX_LISTED_AGENTS, MAX_PARALLEL

logger = logging.getLogger(__name__)

RUN_PLAN = "run_plan"
MAX_TASKS = 12
MAX_ATTEMPTS = 2
MAX_ATTEMPTS_CAP = 4
DEFAULT_MAX_SECONDS = 3 * 3600
MIN_CONTEXT = 32_768
DEPENDENCY_CHARS = 9_000
REPORT_CHARS = 24_000
RETRY_WAIT_S = 2.0
# After a stop, how long an agent may take to come back before the plan ends without it.
STOP_SECONDS = 90.0
FALLBACK_AGENT = "general-purpose"
# Ganjalf: a review task with its files was retried as "it changed no file", and its last attempt went to
# general-purpose, which can write. A built-in agent keeps its own attempts; only a plugin's hands over.
REVIEWING_AGENTS = frozenset({"reviewer"})
BUILT_IN_AGENTS = frozenset(agent["name"] for agent in agents_module.BUILT_IN_AGENTS)

_RESULT_RE = re.compile(
    r"^\W*RESULT\W*:\W*(done|incomplete|failed|question)\b[\s:.-]*(.*)$", re.I | re.M
)
RESULT_RULE = (
    "End your report with one line: `RESULT: done` when the task is finished and checked, or "
    "`RESULT: incomplete - <what is missing and why>` when it is not. An honest incomplete is "
    "useful: it is tried again with what you found. Only when going on would be a guess about what the "
    "user wants, or could do harm: `RESULT: question - <the question>`. That holds too when you did "
    "everything else and one decision is left to the user: end with the question, not `done`; your "
    "work is kept, the plan asks the user and goes on with the answer. `done` means what the task asks "
    "for exists: when something it needs is missing (a package, data, a service) or the files you may "
    "change do not let you do it, end with `incomplete` or the question; do not write an error message "
    "into the file you were asked to make, and do not work around it in a way the task did not ask for."
)


# What run_agent answers when no model is loaded (core/plugins/agents.py).
MODEL_GONE = "needs a GGUF model loaded"

FOREGROUND_NOTE = (
    "(Run here, not in the background: the model server answers one request at a time, so the "
    "chat's turns would have taken it from the agents.)"
)


# --- settings ------------------------------------------------------------------------------------


def enabled() -> bool:
    """GANJALF_SUPERVISOR=0 leaves run_plan out."""
    return (os.environ.get("GANJALF_SUPERVISOR") or "").strip().lower() not in (
        "0",
        "off",
        "no",
        "false",
    )


def _env_int(name: str, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(os.environ.get(name) or default)))
    except ValueError:
        return default


def max_attempts() -> int:
    """GANJALF_SUPERVISOR_ATTEMPTS: tries per task, the first included (default 2, at most 4)."""
    return _env_int("GANJALF_SUPERVISOR_ATTEMPTS", MAX_ATTEMPTS, 1, MAX_ATTEMPTS_CAP)


def max_replans() -> int:
    """GANJALF_SUPERVISOR_REPLANS: how often the rest of a plan is split anew after a task could not be
    done (default 1, 0 to 3)."""
    return _env_int("GANJALF_SUPERVISOR_REPLANS", 1, 0, 3)


def max_seconds() -> int:
    """GANJALF_SUPERVISOR_MAX_SECONDS: the whole plan (default 3 hours)."""
    return _env_int("GANJALF_SUPERVISOR_MAX_SECONDS", DEFAULT_MAX_SECONDS, 60, 7 * 24 * 3600)


def model_slots() -> int:
    """Requests the loaded model's server answers at once; 1 when that is not known."""
    try:
        from routes.inference import get_llama_cpp_backend
        return max(1, int(get_llama_cpp_backend().effective_parallel_slots))
    except Exception:  # noqa: BLE001 -- one at a time always works
        return 1


def concurrency(background: bool, slots: Optional[int] = None) -> int:
    """Agents at once: the server's slots, minus the chat's own while it goes on (background).
    GANJALF_SUPERVISOR_PARALLEL can only lower it: more agents than slots just wait for each other."""
    slots = model_slots() if slots is None else slots
    room = max(1, slots - 1 if background else slots)
    return min(
        room, MAX_PARALLEL, _env_int("GANJALF_SUPERVISOR_PARALLEL", MAX_PARALLEL, 1, MAX_PARALLEL)
    )


# --- the plan ------------------------------------------------------------------------------------


@dataclass
class Node:
    key: str
    agent: str
    task: str
    depends_on: list[str] = field(default_factory = list)
    files: list[str] = field(default_factory = list)
    # Tools of MCP servers given to this task (core/plugins/agent_toolset.py).
    tools: list[str] = field(default_factory = list)
    read_only: bool = False
    # Writes only through tools that change one scene or add one file in a single step.
    stepwise: bool = False
    status: str = "pending"
    result: str = ""
    error: str = ""
    attempts: int = 0
    history: list[dict] = field(default_factory = list)
    interrupted: bool = False
    # Another task took its place when the rest of the plan was split anew.
    replaced: bool = False
    answer: str = ""

    @property
    def settled(self) -> bool:
        return self.status in ("completed", "blocked", "cancelled")


def is_read_only(agent: dict) -> bool:
    """Whether the agent has no tool that can change anything."""
    if agent.get("read_only"):
        return True
    names = agent.get("tools")
    if not names:
        return False
    mapped = {
        tool
        for name in names
        for tool in agents_module._TOOL_MAP.get(str(name).strip().lower(), ())
    }
    return bool(mapped) and not mapped & (
        {"terminal", "python", "edit_file"} | agents_module.CREATIVE_WRITING_TOOLS
    )


def is_stepwise(agent: dict) -> bool:
    """Whether all the agent can change goes through tools that never disturb another's work: the
    Creative Studio specialists change one scene at a time, under the project's lock."""
    names = agent.get("tools")
    if not names or agent.get("read_only"):
        return False
    writes = {
        tool
        for name in names
        for tool in agents_module._TOOL_MAP.get(str(name).strip().lower(), ())
    } & ({"terminal", "python", "edit_file"} | agents_module.CREATIVE_WRITING_TOOLS)
    return bool(writes) and writes <= agents_module.STEPWISE_TOOLS


def _strings(value: Any) -> list[str]:
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            value = json.loads(value)
        except ValueError:
            value = value.strip("[] ")
    if isinstance(value, str):
        value = [part for part in re.split(r"[,\s]+", value) if part]
    return (
        [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, list)
        else []
    )


def _depends_on(item: dict) -> list[str]:
    """Also under the names models use for it: a dependency dropped in silence changes the plan."""
    for name in ("depends_on", "dependsOn", "dependencies", "depends"):
        if item.get(name):
            return list(dict.fromkeys(_strings(item[name])))
    return []


def _task_key(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-")[:40]


def parse_tasks(
    raw: Any,
    agents: list[dict],
    done: "set[str] | frozenset[str]" = frozenset(),
) -> "list[Node] | str":
    """The plan as nodes in an order that respects the dependencies; a str is what is wrong with it.
    ``done`` are completed tasks these may build on."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = None
    if not isinstance(raw, list) or not raw:
        return "Error: tasks must be a list of {id, agent, task, depends_on} objects."
    if len(raw) > MAX_TASKS:
        return f"Error: at most {MAX_TASKS} tasks in a plan (got {len(raw)}); group small ones together."
    nodes: list[Node] = []
    for index, item in enumerate(raw, start = 1):
        if not isinstance(item, dict):
            return f"Error: task {index} is not an object."
        key = _task_key(str(item.get("id") or index)) or str(index)
        if key in done or any(node.key == key for node in nodes):
            return f"Error: two tasks have the id {key!r}."
        text = str(item.get("task") or "").strip()
        if not text:
            return f"Error: task {key!r} has no 'task' text."
        wanted = str(item.get("agent") or FALLBACK_AGENT).strip()
        agent = agents_module.find_agent(wanted, agents)
        if agent is None:
            return agents_module.unknown_agent_message(wanted, agents)
        nodes.append(
            Node(
                key = key,
                agent = agent["id"],
                task = text,
                depends_on = _depends_on(item),
                files = [
                    path.replace("\\", "/").lstrip("./") for path in _strings(item.get("files"))
                ],
                tools = agent_toolset.wanted(item.get("tools")),
                read_only = is_read_only(agent),
                stepwise = is_stepwise(agent),
            )
        )
    known = {node.key for node in nodes} | set(done)
    for node in nodes:
        unknown = [key for key in node.depends_on if key not in known]
        if unknown:
            return f"Error: task {node.key!r} depends on {unknown[0]!r}, which is not in the plan."
    ordered: list[Node] = []
    left = list(nodes)
    while left:
        before = {node.key for node in ordered} | set(done)
        ready = [node for node in left if set(node.depends_on) <= before]
        if not ready:
            names = ", ".join(node.key for node in left)
            return f"Error: these tasks wait for each other in a circle: {names}."
        ordered += ready
        left = [node for node in left if node not in ready]
    return ordered


# Ganjalf: on a real run a task like "complete the milestone" ended at the rounds limit twice, then the
# same with the replanned one, and the plan failed. An agent has agents.MAX_WORK_ROUNDS tool calls.
TASK_SIZE = (
    "Size each task for one agent in about 30 tool calls: one module or feature with its tests, not "
    "a whole milestone."
)

_PLAN_PROMPT = (
    "Split the goal into the few tasks needed to reach it (2 to 6; one if it is simple) for "
    "sub-agents that work in the project folder. Each task must stand on its own: the agent sees "
    "only its text and the reports of the tasks it depends on. Say what to do, in which files, and "
    "how to check it. "
    + TASK_SIZE
    + " Use depends_on only where a task needs another's result. Give surveys to a "
    "read-only agent. Where tasks change different files, list them in files. No task only reviews "
    "or checks the others' work: the plan has its own review. Agents:\n{agents}\n\n"
    "Goal:\n{goal}"
)


def _plan_schema(agents: list[dict], tools: "list[str] | None" = None) -> dict:
    return {
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_TASKS,
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "agent": {"enum": [a["id"] for a in agents[:MAX_LISTED_AGENTS]]},
                        "task": {"type": "string"},
                        "depends_on": {"type": "array", "items": {"type": "string"}},
                        "files": {"type": "array", "items": {"type": "string"}},
                        **({"tools": {"type": "array", "items": {"enum": tools}}} if tools else {}),
                    },
                    "required": ["id", "agent", "task", "depends_on"],
                },
            }
        },
        "required": ["tasks"],
    }


def ask_json(
    prompt: str,
    schema: dict,
    *,
    role: str = "planner",
    server: Optional[tuple[str, Optional[dict]]] = None,
    cancel_event = None,
) -> Optional[dict]:
    """One model call whose answer must fit ``schema``; None when it does not. Without ``server`` the
    model of ``role`` answers (model_router.py)."""
    if server is None:
        from .model_router import remote_now, using
        with using(role):
            found = remote_now() or _server()
            if isinstance(found, str):
                raise RuntimeError(found)
            return ask_json(prompt, schema, server = found, cancel_event = cancel_event)
    payload = {
        "model": "ganjalf",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": agents_module.turn_tokens(),
        "temperature": 0.2,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": schema},
        },
        "chat_template_kwargs": {"enable_thinking": False},
    }
    reply = agents_module._post(
        server[0], server[1], payload, timeout = 600, cancel_event = cancel_event
    )
    return _json_object(reply["content"])


def _json_object(text: str) -> Optional[dict]:
    """The object in a reply: a server that ignores the schema may wrap it in a sentence or a fence."""
    from core.inference.relaxed_json import relaxed_json_object

    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except ValueError:
        value = relaxed_json_object(text[start : end + 1])
    return value if isinstance(value, dict) else None


def _planned_agents(agents: list[dict]) -> list[dict]:
    """The agents the planner may give tasks to. Ganjalf: with review on, the planner added a task for
    the reviewer, which duplicated the plan's own review (and failed as a task: it changes no file)."""
    kept = [agent for agent in agents if agent.get("id") not in REVIEWING_AGENTS]
    return kept or agents


def make_plan(
    goal: str,
    agents: list[dict],
    server: Optional[tuple[str, Optional[dict]]] = None,
    cancel_event = None,
    outline: str = "",
    offered: Optional[dict[str, dict]] = None,
) -> "list[Node] | str":
    """Tasks for ``goal`` from the loaded model; what was wrong with a first try is told to the second.
    ``outline`` is what is known about the project, ``offered`` the MCP tools a task can be given."""
    agents = _planned_agents(agents)
    listing = "\n".join(
        f"- {agent['id']}: {agent.get('description') or ''}"[:240]
        for agent in agents[:MAX_LISTED_AGENTS]
    )
    prompt = _PLAN_PROMPT.format(agents = listing, goal = goal)
    around = (resources.describe(), outline, agent_toolset.listing(offered or {}))
    if around := "\n\n".join(filter(None, around)):
        prompt += f"\n\n{around}"
    first = prompt
    problem = "Error: no plan"
    for _ in range(2):
        answer = ask_json(
            prompt, _plan_schema(agents), role = "planner", server = server, cancel_event = cancel_event
        )
        nodes = parse_tasks((answer or {}).get("tasks"), agents)
        if not isinstance(nodes, str):
            return nodes
        problem = nodes
        prompt = f"{first}\n\nYour last plan was refused: {problem}"
    return f"{problem} The planning call gave no usable plan: pass the tasks yourself in 'tasks'."


_REPLAN_PROMPT = (
    "A plan for this goal got stuck. Split only what is left to do into new tasks; what is done stays as "
    "it is and may be built on (depends_on its id). Take another way where the old one failed, and leave "
    "out what the goal does not need. A task that ran out of rounds was too big: split it. "
    + TASK_SIZE
    + " If it cannot be reached, answer with no tasks and the reason. "
    "Agents:\n{agents}\n\nGoal:\n{goal}\n\nDone:\n{done}\n\nCould not be done:\n{failed}\n\nNot "
    "started because of it:\n{waiting}"
)


def make_rest(supervisor: "Supervisor", agents: list[dict], server) -> "tuple[list[Node], str]":
    """New tasks for what a stuck plan has not done, or none and why."""
    agents = _planned_agents(agents)

    def listed(nodes: list[Node], show: Callable[[Node], str]) -> str:
        return "\n".join(f"- {n.key}: {n.task[:400]}{show(n)}" for n in nodes) or "- nothing"

    open_nodes = [node for node in supervisor.nodes if not node.replaced]
    done = [node for node in open_nodes if node.status == "completed"]
    failed = [node for node in open_nodes if node.status == "blocked" and node.history]
    waiting = [node for node in open_nodes if node.status == "blocked" and not node.history]
    schema = _plan_schema(agents)
    schema["properties"]["tasks"].pop("minItems")
    schema["properties"]["reason"] = {"type": "string"}
    schema["required"] = ["tasks", "reason"]
    answer = ask_json(
        _REPLAN_PROMPT.format(
            agents = "\n".join(
                f"- {agent['id']}: {agent.get('description') or ''}"[:240]
                for agent in agents[:MAX_LISTED_AGENTS]
            ),
            goal = supervisor.goal,
            done = listed(done, lambda n: f"\n  Report: {_cut(n.result, 700)}"),
            failed = listed(
                failed, lambda n: f"\n  Problem: {n.error[:500]}\n  Report: {_cut(n.result, 700)}"
            ),
            waiting = listed(waiting, lambda _n: ""),
        ),
        schema,
        role = "planner",
        server = server,
        cancel_event = supervisor.stop,
    )
    answer = answer or {}
    reason = str(answer.get("reason") or "").strip()[:500]
    if not answer.get("tasks"):
        return [], reason or "the planner sees no other way"
    taken = {node.key for node in supervisor.nodes}
    raw = [dict(item) for item in answer["tasks"] if isinstance(item, dict)]
    renamed = {}
    for index, item in enumerate(raw, start = 1):
        given = str(item.get("id") or index)
        key, number = _task_key(given), 2
        while key in taken:
            # "page" was replaced, so its successor is "page-2".
            key, number = f"{_task_key(given)}-{number}", number + 1
        item["id"] = key
        renamed[given] = key
    finished = {node.key for node in done}
    for item in raw:
        item["depends_on"] = [
            renamed.get(key, key) if key not in finished else key for key in _depends_on(item)
        ]
    nodes = parse_tasks(raw, agents, finished)
    if isinstance(nodes, str):
        return [], f"the new tasks were not usable ({nodes})"
    # Who may write stays what it was: new tasks do not give a read-only plan hands.
    if all(node.read_only for node in open_nodes) and not all(node.read_only for node in nodes):
        return [], "the new tasks would change files, and this plan was only allowed to read"
    return nodes, reason


# --- running it ----------------------------------------------------------------------------------


def own_result(record: AgentRecord, reply: str) -> tuple[bool, str]:
    """(finished, problem) from how the agent ended and what its report says about it."""
    verdicts = _RESULT_RE.findall(record.report or reply)
    if record.status == "limit" and verdicts and verdicts[-1][0].lower() == "done":
        # It had finished and went on checking: what is done is not done again.
        return True, ""
    if record.status in ("", "completed"):
        # "" is a run_agent that keeps no record: only its reply can tell.
        if not record.status and reply.startswith("Error"):
            return False, reply[:500]
        if verdicts and verdicts[-1][0].lower() == "question" and verdicts[-1][1].strip():
            return False, ASKS + verdicts[-1][1].strip()[:1000]
        if verdicts and verdicts[-1][0].lower() != "done":
            return (
                False,
                f"the agent reports it {verdicts[-1][0].lower()}: {verdicts[-1][1].strip()[:400]}",
            )
        return True, ""
    if record.status == "limit" and record.repeated_calls >= CIRCLING_CALLS:
        return False, f"no progress: {record.repeated_calls} repeated calls until {record.detail}"
    return False, record.detail or {"no_report": "it gave no report"}.get(
        record.status, record.status
    )


class Supervisor:
    """Runs one plan. ``run_one`` is run_agent (a parameter for the tests and the benchmark)."""

    def __init__(
        self,
        goal: str,
        nodes: list[Node],
        *,
        session_id: Optional[str],
        run_id: Optional[str] = None,
        cancel_event = None,
        parallel: int = 1,
        attempts: Optional[int] = None,
        seconds: Optional[float] = None,
        emit: Optional[Callable[[str], None]] = None,
        run_one: Optional[Callable[..., str]] = None,
        agent_kwargs: Optional[dict] = None,
        span = None,
        stored: bool = False,
    ) -> None:
        from core.inference.agent_trace import OFF

        self.goal = goal
        self.nodes = nodes
        self.by_key = {node.key: node for node in nodes}
        self.session_id = session_id
        self.run_id = run_id or uuid.uuid4().hex[:10]
        self.cancel_event = cancel_event
        self.parallel = max(1, parallel)
        self.slots = max(self.parallel, model_slots())
        self.replan_note = ""
        self.held_back = ""
        self.held_tasks: set[str] = set()
        self.attempts = max_attempts() if attempts is None else max(1, attempts)
        self.deadline = time.monotonic() + (max_seconds() if seconds is None else seconds)
        self.emit = emit or (lambda _text: None)
        self.run_one = run_one or agents_module.run_agent
        self.agent_kwargs = agent_kwargs or {}
        self.span = span or OFF
        self.stored = stored
        # Set by the user's stop or the time limit; what the agents and their tools watch.
        self.stop = threading.Event()
        self.stop_reason = ""
        self.left_behind = False  # an agent that ignores the stop still holds its thread
        self.server_stopping = False
        # The model was unloaded under the plan (a restart, a switch): the rest waits for a resume.
        self.model_gone = False
        # The chat's page went away (closed, reloaded) without a Stop: interrupted, not cancelled.
        self.client_gone = False
        self.records: list[AgentRecord] = []
        self.reviews: list[dict] = []
        # What the plan is held to: its files and the project's tests from before it began.
        self.files: Optional[plan_files.PlanFiles] = None
        self.checks_before: Optional[list[dict]] = None
        self.checks_after: Optional[list[dict]] = None
        self.comparison: Optional[dict] = None

    # -- what the caller asked for ----------------------------------------------------------------

    @property
    def cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

    @property
    def by_user(self) -> bool:
        return (
            self.cancelled
            and not self.server_stopping
            and not self.model_gone
            and not self.client_gone
        )

    def _check_stop(self) -> bool:
        if not self.stop.is_set():
            if self.cancelled:
                self.server_stopping = _server_stopping()
                if self.server_stopping:
                    self.stop_reason = "the server stopped"
                elif _model_unloading():
                    # Ganjalf: an unload cancels the chat a foreground plan runs in; that is not the
                    # user stopping the plan, and the plan can be resumed once a model is back.
                    self.model_gone = True
                    self.stop_reason = "the model was unloaded"
                elif _client_left(self.cancel_event):
                    # Ganjalf (QA B-025): the page that ran the chat was closed or reloaded. Nobody
                    # pressed Stop: the plan is interrupted and can be resumed from the chat or Lavori.
                    self.client_gone = True
                    self.stop_reason = "the chat that ran the plan was closed"
                else:
                    self.stop_reason = "stopped by the user"
            elif time.monotonic() > self.deadline:
                self.stop_reason = "the plan's time limit was reached"
            if self.stop_reason:
                self.stop.set()
        return self.stop.is_set()

    # -- one task ---------------------------------------------------------------------------------

    def prompt_for(self, node: Node) -> str:
        parts = [node.task]
        if len(self.nodes) > 1:
            parts.append(
                f"This is one part of a larger goal (do only your part): {self.goal[:1500]}"
            )
        if node.files:
            parts.append("Change only these files: " + ", ".join(node.files))
        done = [self.by_key[key] for key in node.depends_on]
        if done:
            share = DEPENDENCY_CHARS // len(done)
            parts.append(
                "Reports of the tasks yours builds on:\n\n"
                + "\n\n".join(f"### {item.key}\n{_cut(item.result, share)}" for item in done)
            )
        if node.answer:
            parts.append(f"You asked the user about this before. The answer: {node.answer}")
        if node.interrupted:
            parts.append(
                "The server stopped during an earlier attempt, so part of this may already be done. "
                "Look at the files first, and do not repeat a step with effects outside the project "
                "unless you can see it did not happen."
            )
        elif node.history:
            last = node.history[-1]
            parts.append(
                f"An earlier attempt did not finish: {last.get('error') or last['status']}. Look at "
                "what it left in the files and take a different way where it got stuck."
            )
        parts.append(RESULT_RULE)
        return "\n\n".join(parts)

    def _attempt(self, node: Node, agent: str) -> tuple[bool, str]:
        """Run the node once; (finished, problem)."""
        from core.inference.agent_trace import within

        record = AgentRecord(agent = agent)
        started = time.time()
        files = self.files if self.files is not None and not node.read_only else None
        work = file_history.Work(self.run_id, node.key, tuple(node.files)) if files else None
        plan_files.set_busy(work, True)
        resources.plan_task.set((self.run_id, node.key))  # on this task's own worker context
        with within(self.span.child(agent, node.key)), file_history.working(work):
            try:
                reply = self.run_one(
                    {
                        "agent": agent,
                        "task": self.prompt_for(node),
                        **({"tools": node.tools} if node.tools else {}),
                    },
                    session_id = self.session_id,
                    cancel_event = self.stop,
                    record = record,
                    **self.agent_kwargs,
                )
            except Exception as exc:  # noqa: BLE001 -- one task's failure, not the plan's
                logger.warning("plan task %s raised", node.key, exc_info = True)
                reply, record.status, record.detail = "", "error", f"{type(exc).__name__}: {exc}"
            finally:
                plan_files.set_busy(work, False)
        self.records.append(record)
        finished, problem = own_result(record, reply)
        if finished and agent in agents_module.VISUAL_REVIEWERS:
            # A visual QC task cannot succeed from a verbal claim or from text-only file reads.
            required = agents_module.sheets_named(node.task)
            if not required or not required <= record.viewed_images:
                finished, problem = False, "visual QC did not receive every required contact sheet"
        changed = files.touched_by(node.key) if files and files.kept else None
        if finished:
            problem = unfounded(node, record, changed)
            if not problem and changed and files and node.agent not in REVIEWING_AGENTS:
                problem = hollow_files.excuse(files.workdir, changed, node.task)
                problem = f"it says it is done, but {problem}" if problem else ""
            finished = not problem
        if finished:
            # An agent may call done what never reached the device the project's files are on.
            problem = device_sync.unsaved(self.session_id) or ""
            finished = not problem
        if self.stop.is_set() and not finished:
            problem = self.stop_reason or "stopped"
        if reply and not reply.startswith("Error"):
            node.result = reply  # kept from a failed attempt too: the report says what was found
        node.history.append(
            {
                "attempt": node.attempts,
                "agent": agent,
                "model": record.model,
                "status": "completed" if finished else _unfinished(record.status),
                "error": problem or None,
                "startedAt": int(started * 1000),
                "finishedAt": int(time.time() * 1000),
                "toolCalls": len(record.calls),
                "tokens": record.prompt_tokens + record.completion_tokens,
                "evidence": evidence(record, changed),
            }
        )
        _subagent_stop(self.session_id, agent, node, reply)
        return finished, problem

    def _next_agent(
        self, node: Node, agent: str, problem: str, problems: list[str]
    ) -> Optional[str]:
        """Who tries again, or None when trying again is pointless."""
        if (
            node.agent in agents_module.VISUAL_REVIEWERS
            or self.stop.is_set()
            or node.attempts >= self.attempts
        ):
            return None
        status = node.history[-1]["status"]
        if problem.startswith(ASKS):
            return None  # only the user can answer
        if device_sync.unreachable(self.session_id):
            return None  # nobody can work on it now; a resume goes on from here
        if status == "invalid" and MODEL_GONE in problem:
            return None
        if problem in problems and status != "error":
            return None  # the same end twice: a third time would be the same
        if (
            node.read_only
            or node.agent.startswith("creative-")
            or agent == FALLBACK_AGENT
            or agent in BUILT_IN_AGENTS
        ):
            return None if status == "invalid" else agent
        # A plugin's agent that cannot do it hands over for the last attempt.
        last = node.attempts + 1 >= self.attempts
        return FALLBACK_AGENT if last or status == "invalid" else agent

    def _work(self, node: Node) -> None:
        """A node from start to its last attempt, on a worker thread."""
        agent = node.agent
        problems: list[str] = []
        while True:
            node.attempts += 1
            self._store(node, status = "in_progress", agent = agent, attempts = node.attempts, error = None)
            self.emit(f"[{node.key}] {agent} started (attempt {node.attempts})\n")
            finished, problem = self._attempt(node, agent)
            if self.left_behind and self.stop.is_set():
                return  # the plan has ended without it and said so
            if finished:
                node.status, node.error = "completed", ""
                break
            if MODEL_GONE in problem and not self.stop.is_set():
                # Every other task would fail the same way and the plan would read as failed.
                self.model_gone = True
                self.stop_reason = "the model was unloaded"
                self.stop.set()
            following = self._next_agent(node, agent, problem, problems)
            problems.append(problem)
            node.error = problem
            if following is None:
                node.status = "cancelled" if self.by_user else "blocked"
                break
            node.interrupted = False
            self.span.child(agent, node.key).add(
                "retry", following, status = "retry", reason = problem, attempt = node.attempts + 1
            )
            self.emit(f"[{node.key}] not finished ({problem[:200]}); {following} tries again\n")
            self._store(node, status = "pending", error = problem, history = node.history)
            agent = following
            self.stop.wait(RETRY_WAIT_S)
        node.agent = agent
        self._store(
            node,
            status = node.status,
            agent = agent,
            error = node.error or None,
            result = node.result or None,
            history = node.history,
        )
        self.span.child(agent, node.key).add(
            "task_end", node.key, status = node.status, error = node.error or None
        )
        self.emit(f"[{node.key}] {node.status}{': ' + node.error[:200] if node.error else ''}\n")

    def _store(self, node: Node, **changes: Any) -> None:
        if not self.stored:
            return
        from storage import agent_work_db as db
        try:
            db.update_run_task(self.run_id, node.key, **changes)
        except Exception:  # noqa: BLE001 -- the plan goes on from memory
            logger.warning("could not store plan task %s", node.key, exc_info = True)

    # -- the graph --------------------------------------------------------------------------------

    def _fits(self, node: Node, running: list[Node]) -> bool:
        """Two agents that write at once break each other's work, unless their files are apart."""
        if node.read_only:
            return True
        writers = [other for other in running if not other.read_only]
        return all(
            (node.stepwise and other.stepwise)
            or (node.files and other.files and not _overlap(node.files, other.files))
            for other in writers
        )

    def _note_held(self, working: dict) -> None:
        """Ganjalf: once, why a task free to start waits: it writes files a running task writes. On a
        real run nothing said why one of two independent tasks waited with a slot free."""
        running = list(working.values())
        for node in self.nodes:
            if (
                node.key in self.held_tasks
                or node.status != "pending"
                or not all(self.by_key[key].status == "completed" for key in node.depends_on)
                or self._fits(node, running)
            ):
                continue
            others = [
                other.key for other in running if not other.read_only and other.key != node.key
            ]
            shared = sorted(
                {
                    path
                    for other in running
                    if other.key in others
                    for path in node.files
                    if _overlap([path], other.files)
                }
            )
            reason = f"{node.key} waits for {', '.join(others)}: they write the same files" + (
                f" ({', '.join(shared[:6])})" if shared else ""
            )
            self.held_tasks.add(node.key)
            self.emit(f"[plan] {reason}\n")
            self.span.add(
                "wait",
                node.key,
                status = "held",
                reason = reason,
                others = ", ".join(others),
                files = ", ".join(shared[:6]),
            )

    def _ready(self, node: Node, working: dict) -> bool:
        return (
            node.status == "pending"
            and all(self.by_key[key].status == "completed" for key in node.depends_on)
            and self._fits(node, list(working.values()))
        )

    def _wait_for_room(self, reason: str) -> float:
        self.emit(f"[plan] waiting: {reason}\n")
        self.span.add("wait", status = "waiting", reason = reason)
        return time.monotonic()

    @property
    def question(self) -> str:
        """What the plan needs to hear from the user before it can go on."""
        return next(
            (n.error.removeprefix(ASKS) for n in self.nodes if n.error.startswith(ASKS)), ""
        )

    def run_plan_tasks(
        self,
        agents: list[dict],
        server = None,
    ) -> None:
        """run_tasks, and while a task cannot be done and another way may exist, the rest split anew."""
        self.run_tasks()
        for _ in range(max_replans()):
            stuck = [n for n in self.nodes if n.status == "blocked" and not n.replaced]
            if (
                not any(node.history for node in stuck)
                or any(node.agent.startswith("creative-") for node in stuck)
                or self._check_stop()
                or self.question
                or device_sync.unreachable(self.session_id)
                or any("needs a GGUF model" in node.error for node in stuck)
            ):
                return
            self.emit("[plan] looking for another way to do what is left\n")
            started = time.monotonic()
            try:
                nodes, reason = make_rest(self, agents, server)
            except agents_module._Stopped:
                return
            except Exception as exc:  # noqa: BLE001 -- the plan then ends as it is
                logger.warning("plan %s could not be split anew", self.run_id, exc_info = True)
                nodes, reason = [], f"the planning call failed: {exc}"
            self.span.add(
                "replan",
                status = "ok" if nodes else "none",
                seconds = time.monotonic() - started,
                reason = reason,
                replaced = [node.key for node in stuck] if nodes else None,
                tasks = [{"id": n.key, "agent": n.agent, "task": n.task[:300]} for n in nodes],
            )
            self.emit(
                f"[plan] {len(nodes)} new tasks: {reason}\n" if nodes else f"[plan] no: {reason}\n"
            )
            if not nodes:
                self.replan_note = reason
                return
            for node in stuck:
                node.replaced = True
                self._store(node, replaced = 1)
            for node in nodes:
                self.add_node(node)
            self.run_tasks()

    def _block_dependents(self) -> None:
        """What depends on a task that will not finish is not started on half of its input."""
        for node in self.nodes:  # in dependency order, so one pass reaches the whole chain
            if node.status != "pending":
                continue
            broken = [
                k for k in node.depends_on if self.by_key[k].status in ("blocked", "cancelled")
            ]
            if broken:
                node.status, node.error = (
                    "blocked",
                    f"not started: it depends on {broken[0]}, which did not finish",
                )
                self._store(node, status = "blocked", error = node.error)
                self.span.child(node.agent, node.key).add(
                    "task_end", node.key, status = "blocked", error = node.error
                )

    def _give_up_on(self, nodes: list[Node]) -> None:
        """Stopped, and an agent does not come back from what it waits for: the plan ends without it.
        Ganjalf: one that hung before its first turn kept a plan "in progress" after the user's stop,
        for as long as the server ran. Its stop stays set, so it does nothing more if it ever wakes."""
        self.left_behind = True
        for node in nodes:
            logger.warning(
                "plan %s ended without task %s, which does not stop", self.run_id, node.key
            )
            node.status = "cancelled" if self.by_user else "blocked"
            node.error = f"{self.stop_reason or 'stopped'}; its agent did not answer the stop"
            self._store(node, status = node.status, error = node.error)

    def run_tasks(self) -> None:
        """Run every node that can run; returns when all are settled."""
        working: dict[concurrent.futures.Future, Node] = {}
        waiting_since: Optional[float] = None
        stopped_at: Optional[float] = None
        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers = self.parallel, thread_name_prefix = f"ganjalf-plan-{self.run_id}"
        )
        try:
            while True:
                stopping = self._check_stop()
                self._block_dependents()
                if not stopping and len(working) < self.parallel:
                    left = resources.room(self.run_id, self.slots, len(working), self.parallel)
                    waits = any(self._ready(node, working) for node in self.nodes)
                    if left.agents or not waits:
                        waiting_since = None
                    elif not working:
                        # Nothing of the plan runs, and the machine has no room for its next agent.
                        waiting_since = waiting_since or self._wait_for_room(left.reason)
                        if time.monotonic() - waiting_since > resources.wait_seconds():
                            self.stop_reason = f"there was no room for another agent: {left.reason}"
                            self.stop.set()
                        self.stop.wait(1.0)
                        continue
                    elif left.reason != self.held_back:
                        self.held_back = left.reason
                        self.span.add("wait", status = "reduced", reason = left.reason)
                    limit = len(working) + left.agents
                    for node in self.nodes:
                        if len(working) >= limit:
                            break
                        if self._ready(node, working):
                            node.status = "in_progress"
                            self.span.add(
                                "assign", node.key, status = "assigned", agent_id = node.agent
                            )
                            future = pool.submit(contextvars.copy_context().run, self._work, node)
                            working[future] = node
                self._note_held(working)
                if not working:
                    break
                if stopping:
                    stopped_at = stopped_at or time.monotonic()
                    if time.monotonic() - stopped_at > STOP_SECONDS:
                        self._give_up_on(list(working.values()))
                        break
                ended, _ = concurrent.futures.wait(
                    working, timeout = 0.2, return_when = concurrent.futures.FIRST_COMPLETED
                )
                for future in ended:
                    node = working.pop(future)
                    problem = future.exception()
                    if problem is not None:
                        logger.error("plan task %s failed", node.key, exc_info = problem)
                        node.status, node.error = "blocked", f"internal error: {problem}"
                        self._store(node, status = "blocked", error = node.error)
        finally:
            pool.shutdown(wait = not self.left_behind)
        for node in self.nodes:
            if not node.settled:
                node.status = "cancelled" if self.by_user else "blocked"
                node.error = f"not started: {self.stop_reason or 'the plan ended'}"
                self._store(node, status = node.status, error = node.error)

    def add_node(self, node: Node) -> None:
        """A task the review asked for, run after the others."""
        while node.key in self.by_key:  # a resumed plan has the fixes of its first run
            node.key += "b"
        self.nodes.append(node)
        self.by_key[node.key] = node
        if self.stored:
            from storage import agent_work_db as db
            try:
                db.add_run_task(
                    self.run_id,
                    db.scope_for(self.session_id),
                    {
                        "key": node.key,
                        "agent": node.agent,
                        "content": node.task,
                        "depends_on": node.depends_on,
                        "files": node.files,
                    },
                )
            except Exception:  # noqa: BLE001 -- the plan goes on from memory
                logger.warning("could not store plan task %s", node.key, exc_info = True)

    # -- the project's tests and files -------------------------------------------------------------

    def _run_tool(self, name: str, arguments: dict, **options: Any) -> str:
        from core.inference import tools
        kwargs = {
            k: v for k, v in self.agent_kwargs.items() if k in ("disable_sandbox", "website_policy")
        }
        return tools.execute_tool(
            name,
            arguments,
            session_id = self.session_id,
            cancel_event = self.stop,
            **kwargs,
            **options,
        )

    def check_before(self) -> None:
        """The project's tests as the plan finds them."""
        if not project_checks.enabled() or self._check_stop():
            return
        started = time.monotonic()
        self.emit("[checks] the project's tests, before the work\n")
        try:
            self.checks_before = project_checks.run_all(
                _workdir(self.session_id), self._run_tool, stopped = self._check_stop
            )
        except Exception:  # noqa: BLE001 -- without a baseline every failure counts as new
            logger.warning("the tests before plan %s could not run", self.run_id, exc_info = True)
            return
        self._checked("checks_before", self.checks_before, started)

    def check_after(self) -> None:
        """The same tests again, and what the work did to them."""
        if not project_checks.enabled() or self._check_stop():
            return
        started = time.monotonic()
        self.emit("[checks] the project's tests, after the work\n")
        try:
            self.checks_after, self.comparison = project_checks.run_after(
                _workdir(self.session_id), self._run_tool, self.checks_before, self._check_stop
            )
        except Exception:  # noqa: BLE001 -- said as "not verified"
            logger.warning("the tests after plan %s could not run", self.run_id, exc_info = True)
            return
        self._checked("checks_after", self.checks_after, started)

    def _checked(self, name: str, results: list[dict], started: float) -> None:
        bad = (self.comparison or {}).get("regressions") if name == "checks_after" else None
        self.span.add(
            "checks",
            name,
            status = "error" if bad else "ok",
            seconds = time.monotonic() - started,
            tests = [{k: r[k] for k in ("command", "passed", "total", "why")} for r in results],
            regressions = bad,
        )
        self.store_checks()

    def store_checks(self) -> None:
        if not self.stored:
            return
        from storage import agent_work_db as db
        try:
            db.save_run_checks(
                self.run_id,
                {
                    "before": self.checks_before,
                    "after": self.checks_after,
                    "comparison": self.comparison,
                },
            )
        except Exception:  # noqa: BLE001 -- the plan goes on from memory
            logger.warning("could not store the checks of plan %s", self.run_id, exc_info = True)

    def facts(self) -> dict:
        """What a review is told besides the request (reviewer.review)."""
        found: dict[str, Any] = {
            "checksBefore": self.checks_before,
            "checksAfter": self.checks_after,
            "comparison": self.comparison,
        }
        changes = self.files.changes() if self.files is not None else None
        if changes is not None:
            found["changes"] = changes
            found["diff"] = plan_files.diff(self.run_id, changes)
            found["outsideScope"] = plan_files.outside_scope(
                changes, {node.key: node.files for node in self.nodes if node.files}
            )
        return found

    def store_reviews(self) -> None:
        """What the reviews are doing, for who follows the plan while it runs."""
        if not self.stored:
            return
        from storage import agent_work_db as db

        try:
            db.save_run_reviews(self.run_id, self.reviews)
        except Exception:  # noqa: BLE001 -- the plan goes on from memory
            logger.warning("could not store the reviews of plan %s", self.run_id, exc_info = True)

    @property
    def finished(self) -> bool:
        return all(node.status == "completed" for node in self.nodes if not node.replaced)

    def report(self) -> str:
        current = [node for node in self.nodes if not node.replaced]
        done = sum(node.status == "completed" for node in current)
        head = f"Plan {self.run_id}: {done}/{len(current)} tasks completed."
        if len(current) < len(self.nodes):
            head += f" {len(self.nodes) - len(current)} tasks were replaced on the way."
        if self.stop_reason and not self.question:
            head += f" It ended early: {self.stop_reason}."
        if self.question:
            head += (
                f" It waits for the user. Ask them exactly this, and nothing else: {self.question} "
                f"Then call run_plan with resume=\"{self.run_id}\" and the answer in 'answer'."
            )
        elif not self.finished:
            head += (
                " What is not completed is listed as such: do not report it as done. "
                f'run_plan with resume="{self.run_id}" tries those tasks again.'
            )
        share = max(1200, REPORT_CHARS // max(1, len(self.nodes)))
        parts = [head]
        if self.replan_note:
            parts.append(f"No other way was found for what is left: {self.replan_note}")
        for node in current:
            tries = f", {node.attempts} attempts" if node.attempts > 1 else ""
            part = f"## {node.key}: {node.status} ({node.agent}{tries})"
            if node.error:
                part += f"\nProblem: {node.error}"
            if node.result:
                part += f"\n{_cut(node.result, share)}"
            parts.append(part)
        return "\n\n".join(parts)


def evidence(record: AgentRecord, changed: Optional[list[str]]) -> dict:
    """What an attempt left that can be looked at: ``claimed`` when there is only the agent's word,
    ``done`` when it changed files or its commands ran, ``checked`` when a test it ran passed."""
    tests = reviewer.tests_run(record)
    passed = [test["command"] for test in tests if test["passed"]]
    ran = [call for call in record.calls if call["ok"]]
    return {
        "state": "checked" if passed else "done" if changed or ran else "claimed",
        "changed": (changed or [])[:100],
        "viewedImages": sorted(record.viewed_images)[:100],
        "tests": [{"command": t["command"], "passed": t["passed"]} for t in tests[:20]],
    }


def unfounded(node: Node, record: AgentRecord, changed: Optional[list[str]]) -> str:
    """Why an agent's "done" cannot be right; "" when nothing speaks against it."""
    if node.read_only or node.interrupted or node.attempts > 1 or not record.rounds:
        return ""  # what is there may be from an earlier attempt; no rounds: not a run of run_agent
    if not record.calls:
        return "it says it is done, but it used no tool"
    if node.files and changed is not None and not changed and node.agent not in REVIEWING_AGENTS:
        return (
            f"it says it is done, but it changed no file (its files: {', '.join(node.files[:5])})"
        )
    return ""


def verification(supervisor: "Supervisor", verdict: Optional[dict], reviewing: bool) -> dict:
    """How far the finished work is shown to work: ``verified``, ``unverified`` or ``failed``, and why."""
    comparison = supervisor.comparison or {}
    passed = [item for item in supervisor.checks_after or [] if item["passed"]]
    reasons: list[str] = []
    state = "unverified"
    if comparison.get("regressions"):
        state = "failed"
        reasons.append("fails because of the work: " + ", ".join(comparison["regressions"][:8]))
    elif passed or (comparison.get("ran") and not comparison.get("unclear")):
        state = "verified"
        reasons += [
            f"{item['command']}: passed"
            + (f" ({item['total']} tests)" if item["total"] is not None else "")
            for item in passed
        ]
        if comparison.get("preexisting"):
            reasons.append(
                f"failed before the work and still does: {', '.join(comparison['preexisting'][:8])}"
            )
    elif supervisor.checks_after:
        reasons += [
            f"{item['command']}: {item['why']}" for item in supervisor.checks_after if item["why"]
        ]
    elif not project_checks.enabled():
        reasons.append("the project's tests are turned off for plans")
    else:
        reasons.append("the project has no tests that could be run")
    if reviewing:
        name = verdict["verdict"] if verdict else None
        if name in reviewer.TO_FIX:
            state = "failed"
            # Ganjalf: first, since the first reason is what the plan says it failed for; it said
            # "pytest: passed (219 tests)".
            left = len(verdict.get("findings") or [])
            reasons.insert(0, f"review: {name}" + (f" ({left} findings left)" if left else ""))
            return {"state": state, "reasons": reasons}
        reasons.append(f"review: {name or 'not done'}")
        if name in (None, reviewer.UNVERIFIABLE):
            state = "unverified" if state == "verified" and name is None else state
        elif state == "unverified" and any(v["passed"] for v in verdict["verifications"]):
            state = "verified"
        blocked = (verdict or {}).get("blockedRequirements") or []
        if blocked and state != "failed":
            # Ganjalf: a plan whose result could not be made (a package that does not exist) said
            # "verified, 5/5 tasks completed". Finished, yes; shown to do what was asked, no.
            state = "unverified"
            reasons.insert(0, "not met for a reason outside the work: " + "; ".join(blocked[:3]))
    return {"state": state, "reasons": reasons}


# How long a cancel that came from the client going away waits for the Stop that may follow it: the
# browser aborts the stream and posts /inference/cancel at the same moment, in no fixed order.
CLIENT_LEFT_GRACE_S = 1.5


def _client_left(cancel_event) -> bool:
    """The cancel came from the client disconnecting, and no explicit Stop named the request."""
    if not getattr(cancel_event, "ganjalf_client_gone", False):
        return False
    deadline = time.monotonic() + CLIENT_LEFT_GRACE_S
    while time.monotonic() < deadline:
        if getattr(cancel_event, "ganjalf_stop_requested", False):
            return False
        time.sleep(0.05)
    return not getattr(cancel_event, "ganjalf_stop_requested", False)


def _model_unloading() -> bool:
    """An unload began moments ago: the cancel came from it, not from the user."""
    from core.inference import unload_intent
    return unload_intent.recent()


def _server_stopping() -> bool:
    from core.inference.background_jobs import server_stopping
    from utils.process_lifetime import is_process_shutting_down
    return server_stopping() or is_process_shutting_down()


def _unfinished(status: str) -> str:
    """The agent ended normally but says the task is not done."""
    return "incomplete" if status == "completed" else status or "error"


def _subagent_stop(session_id: Optional[str], agent: str, node: Node, reply: str) -> None:
    agents_module._subagent_stop(session_id, {"agent": agent, "task": node.task}, reply)


def _overlap(one: list[str], two: list[str]) -> bool:
    return any(
        a == b or a.startswith(b.rstrip("/") + "/") or b.startswith(a.rstrip("/") + "/")
        for a in one
        for b in two
    )


def _cut(text: str, limit: int) -> str:
    """Head and tail: a report's verdict is at its end."""
    if len(text) <= limit:
        return text
    tail = limit // 3
    return f"{text[: limit - tail]}\n... ({len(text) - limit} chars cut) ...\n{text[-tail:]}"


# --- the tool ------------------------------------------------------------------------------------


def _server() -> "tuple[str, Optional[dict]] | str":
    from core.inference import gpu_coordinator

    gpu_coordinator.wait_for_chat()
    try:
        from routes.inference import get_llama_cpp_backend
        backend = get_llama_cpp_backend()
        if backend.is_loaded:
            return backend.base_url, backend._auth_headers
    except Exception as exc:  # noqa: BLE001
        return f"Error: run_plan needs a GGUF model running in llama.cpp ({exc})."
    return "Error: run_plan needs a GGUF model loaded in llama.cpp; none is loaded."


def _new_texts(given: Any) -> dict[str, str]:
    """What a resume says anew about the plan's tasks, by id."""
    if isinstance(given, str):
        try:
            given = json.loads(given)
        except ValueError:
            given = None
    return {
        str(item.get("id") or "").strip(): str(item.get("task") or "").strip()
        for item in (given if isinstance(given, list) else [])
        if isinstance(item, dict) and str(item.get("task") or "").strip()
    }


def _resumed(
    run: dict,
    agents: list[dict],
    texts: dict[str, str],
    answer: str = "",
) -> list[Node]:
    """The stored plan: completed tasks keep their results, the others start over, with the text of
    ``texts`` where it has one. Who does a task never changes here."""
    by_id = {task["id"]: task["key"] for task in run["tasks"]}
    files = run["config"].get("files") or {}
    nodes = []
    for task in run["tasks"]:
        agent = agents_module.find_agent(task["agent"] or FALLBACK_AGENT, agents)
        done = task["status"] == "completed"
        nodes.append(
            Node(
                key = task["key"],
                agent = task["agent"] or FALLBACK_AGENT,
                task = task["content"] if done else texts.get(task["key"], task["content"]),
                depends_on = [by_id[i] for i in task["dependsOn"] if i in by_id],
                files = files.get(task["key"]) or [],
                tools = (run["config"].get("tools") or {}).get(task["key"]) or [],
                # An agent that is gone counts as read-only: nothing with more rights takes its place.
                read_only = agent is None or is_read_only(agent),
                stepwise = agent is not None and is_stepwise(agent),
                status = "completed" if done else "pending",
                result = task["result"] or "",
                history = task["history"],
                interrupted = task["interrupted"],
                replaced = task["replaced"],
                answer = answer
                if (run.get("errors", {}).get(task["key"]) or "").startswith(ASKS)
                else "",
            )
        )
        if nodes[-1].replaced:
            nodes[-1].status = "blocked"
    return nodes


def run_plan(
    arguments: Any,
    *,
    session_id: Optional[str],
    cancel_event = None,
    server: Optional[tuple[str, Optional[dict]]] = None,
    plan_id: Optional[str] = None,
    **agent_kwargs: Any,
) -> str:
    """The run_plan tool: a new plan or ``resume`` of a stopped one, here or in the background.
    ``plan_id`` names a new plan for a caller that resumes it later (the Creative Studio director)."""
    arguments = arguments if isinstance(arguments, dict) else {}
    agents = agents_module.available_agents(_workdir(session_id))
    goal = str(arguments.get("goal") or "").strip()
    resume = str(arguments.get("resume") or "").strip()
    given = arguments.get("tasks")
    nodes: list[Node] = []
    if given and not resume:
        parsed = parse_tasks(given, agents)
        if isinstance(parsed, str):
            return parsed
        nodes = parsed
    if not resume and not goal:
        return "Error: give the 'goal' of the plan (and its 'tasks', or leave them out to have it split)."
    if any(node.tools for node in nodes):
        # Before anything runs: a plan that stops half-way for a missing tool is worse than none.
        offered = _offered(session_id)
        for node in nodes:
            problem = agent_toolset.assigned(node.tools, offered)
            if isinstance(problem, str):
                return f"{problem} (task {node.key!r})"
    if server is None:
        found = _server()
        if isinstance(found, str) and not model_router.ready_without_local():
            return found
    else:
        agent_kwargs["server"] = server
    copy = device_sync.for_session(session_id)
    if copy is not None:
        # Also what the review compares with: the project as it is on the device now.
        problem = device_sync.before_tool(copy, cancel_event)
        if problem is not None:
            return problem
    background = arguments.get("run_in_background") is True
    # Ganjalf: with one slot the chat's own turns (reading the job every 30 s) took it from the
    # agents, which waited past their timeout, and each switch threw the prompt cache away.
    shared_slot = background and server is None and model_slots() <= 1
    if shared_slot:
        background = False
    run_id = resume or plan_id or uuid.uuid4().hex[:10]

    def work(cancel, emit: Optional[Callable[[str], None]] = None) -> str:
        return _run(
            goal,
            nodes,
            agents,
            run_id = run_id,
            resume = resume,
            texts = _new_texts(given) if resume else {},
            answer = str(arguments.get("answer") or "").strip()[:4000],
            review = arguments.get("review") is True,
            session_id = session_id,
            cancel_event = cancel,
            server = server,
            background = background,
            emit = emit,
            agent_kwargs = agent_kwargs,
        )

    if not background:
        # The call itself is in the chat's trace only when it ends, maybe an hour later.
        from core.inference import agent_trace

        agent_trace.current(session_id).add(
            "plan_call", RUN_PLAN, status = "running", run_id = run_id, arguments = {"goal": goal[:500]}
        )
        report = work(cancel_event)
        return f"{FOREGROUND_NOTE}\n{report}" if shared_slot else report
    from core.inference import background_jobs

    def job(job_cancel, append, _timeout) -> str:
        report = work(job_cancel, append)
        append(report + "\n")
        return report.splitlines()[0] if report.startswith("Error") else ""

    reply = background_jobs.start(f"plan: {(goal or 'resume ' + resume)[:80]}", session_id, job)
    # The chat's card follows the plan by this id.
    return reply if reply.startswith("Error") else f"{reply}\nPlan id: {run_id}"


def _run(
    goal: str,
    nodes: list[Node],
    agents: list[dict],
    *,
    run_id: str,
    resume: str,
    texts: dict[str, str],
    answer: str,
    review: bool,
    session_id: Optional[str],
    cancel_event,
    server: Optional[tuple[str, Optional[dict]]],
    background: bool,
    emit: Optional[Callable[[str], None]],
    agent_kwargs: dict,
) -> str:
    from core.inference import agent_trace
    from storage import agent_work_db as db

    scope = db.scope_for(session_id)
    stored = db.storable(scope)
    reviews: list[dict] = []
    if resume:
        try:
            run = db.claim_run(resume, scope.session_id) if stored else None
        except ValueError as exc:
            return f"Error: plan {resume} cannot be resumed: {exc}."
        if run is None:
            return f"Error: no plan {resume!r} in this chat's project."
        goal, nodes = run["goal"], _resumed(run, agents, texts, answer)
        asked = str(run.get("question") or "")
        if answer and (asked or any(node.answer for node in nodes)):
            project_facts.keep_answer(session_id, asked, answer, run_id)
        for node in nodes:
            if not node.settled and node.key in texts:
                db.update_run_task(run_id, node.key, content = node.task)
        review = review or bool(run["config"].get("review"))
        reviews = run["reviews"]
    span = agent_trace.start(
        session_id,
        kind = "plan",
        run_id = run_id,
        request_id = agent_trace.request_id(),
        model = _model_name(),
    )
    span.add("request", status = "resumed" if resume else "received", goal = goal[:1000])
    supervisor: Optional[Supervisor] = None
    status, verdict, report, proof = "failed", None, None, None
    planned = bool(nodes)
    # A plan whose goal was never split has nothing to show, unless it can be taken up again.
    keep = planned or bool(resume)

    def config() -> dict:
        place = device_sync.place_of(session_id)
        return {
            "review": review,
            "files": {n.key: n.files for n in nodes if n.files},
            "tools": {n.key: n.tools for n in nodes if n.tools},
            **({"device": place} if place else {}),
        }

    def rows() -> list[dict]:
        return [
            {"key": n.key, "agent": n.agent, "content": n.task, "depends_on": n.depends_on}
            for n in nodes
        ]

    if stored and not resume:
        # Before the goal is split, so the plan can be followed from its first step.
        try:
            db.create_run(run_id, scope, goal, config(), rows())
        except Exception:  # noqa: BLE001 -- the plan runs without its record
            logger.warning("could not store plan %s", run_id, exc_info = True)
            stored = False
    try:
        if not nodes:
            if emit:
                emit("[plan] splitting the goal into tasks\n")
            started = time.monotonic()
            try:
                made = make_plan(
                    goal,
                    agents,
                    server,
                    cancel_event,
                    _about(session_id, goal),
                    _offered(session_id),
                )
            except agents_module._Stopped:
                status = "interrupted" if _server_stopping() else "cancelled"
                keep = keep or status == "interrupted"
                return "Error: run_plan was cancelled."
            except Exception as exc:  # noqa: BLE001 -- the model server failed
                made = f"Error: the planning call failed: {exc}"
            span.add(
                "plan",
                status = "error" if isinstance(made, str) else "ok",
                seconds = time.monotonic() - started,
                error = made if isinstance(made, str) else None,
            )
            if isinstance(made, str):
                return made
            nodes = made
        span.add(
            "plan",
            "tasks",
            status = "ok",
            tasks = [
                {"id": n.key, "agent": n.agent, "depends_on": n.depends_on, "task": n.task[:300]}
                for n in nodes
            ],
        )
        if stored and not planned:
            try:
                db.set_run_tasks(run_id, scope, config(), rows())
            except Exception:  # noqa: BLE001 -- the plan runs without its record
                logger.warning("could not store the tasks of plan %s", run_id, exc_info = True)
        keep = True
        supervisor = Supervisor(
            goal,
            nodes,
            session_id = session_id,
            run_id = run_id,
            cancel_event = cancel_event,
            parallel = concurrency(background),
            emit = emit,
            agent_kwargs = agent_kwargs,
            span = span,
            stored = stored,
        )
        supervisor.reviews = reviews
        writes = any(not node.read_only for node in nodes)
        before = None
        if writes:
            supervisor.files = plan_files.PlanFiles(run_id, _workdir(session_id))
            if review and not resume and not supervisor.files.kept:
                before = reviewer.snapshot(_workdir(session_id))
            if resume and run["checks"].get("before") is not None:
                supervisor.checks_before = run["checks"]["before"]
            elif not resume:
                # After a restart the project is no longer as the plan found it.
                supervisor.check_before()
        supervisor.run_plan_tasks(agents, server)
        cycles = 0
        # Half-finished work is not reviewed: the tasks that failed say what is wrong with it.
        reviewing = review and writes and supervisor.finished
        if writes and supervisor.finished:
            supervisor.check_after()
        if reviewing:
            verdict, cycles = _review(supervisor, before, server, agent_kwargs)
        elif writes and supervisor.finished:
            _mend(supervisor)
        approved = verdict is not None and verdict["verdict"] in (
            reviewer.APPROVED,
            reviewer.APPROVED_WITH_WARNINGS,
            # Finished as far as anybody can tell; ``verification`` says that nobody could check.
            reviewer.UNVERIFIABLE,
        )
        proof = (
            verification(supervisor, verdict, reviewing) if writes and supervisor.finished else None
        )
        if supervisor.model_gone or supervisor.client_gone:
            status = "interrupted"
        elif supervisor.cancelled:
            status = "cancelled" if supervisor.by_user else "interrupted"
        elif supervisor.question:
            # Stopped, not failed: it goes on with the answer.
            status, supervisor.stop_reason = "interrupted", ASKS + supervisor.question
        elif supervisor.finished and (approved or not reviewing):
            status = "failed" if proof and proof["state"] == "failed" else "completed"
        report = supervisor.report()
        if proof and supervisor.finished:
            report = f"{report}\n\n{_proof_text(proof)}"
            if status == "failed":
                supervisor.stop_reason = supervisor.stop_reason or proof["reasons"][0]
        apart = device_sync.unsaved(session_id) if status == "completed" else None
        if apart:
            status = "failed"
            report = f"{report}\n\n## NOT finished: {apart}"
            supervisor.stop_reason = apart
        if verdict is not None:
            report = f"{report}\n\n{reviewer.render(verdict, cycles)}"
        elif reviewing:
            report = f"{report}\n\n## Review: not done ({supervisor.stop_reason}): the work was NOT reviewed"
        return report
    finally:
        # Also when something above raised: a run left "running" could not be resumed.
        if stored and keep:
            _finish(
                run_id,
                status,
                report,
                verdict,
                supervisor.stop_reason if supervisor else "",
                proof,
            )
        elif stored:
            _discard(run_id)
        if supervisor is not None and status == "completed":
            try:
                if kept := project_facts.keep(supervisor, proof):
                    span.add("memory", status = "ok", entries = kept)
            except Exception:  # noqa: BLE001 -- the plan is done; its notes are extra
                logger.warning("plan %s left nothing in the memory", run_id, exc_info = True)
        if supervisor is not None and supervisor.files is not None:
            supervisor.files.close()
        span.add("end", status = status, closing = True, verification = proof)
        span.close(status)


def _about(session_id: Optional[str], goal: str) -> str:
    """What the planner should know before it has seen a file."""
    parts = [project_outline.outline(_workdir(session_id))]
    return "\n\n".join(filter(None, (*parts, project_facts.note(session_id, goal, "planner"))))


def _offered(session_id: Optional[str]) -> dict[str, dict]:
    return agent_toolset.available(session_id)


def _proof_text(proof: dict) -> str:
    words = {
        "verified": "## Verified",
        "unverified": "## NOT verified: finished as far as the agents say, but nothing shows that it works",
        "failed": "## NOT finished: the work does not hold",
    }
    return words[proof["state"]] + "\n" + "\n".join(f"- {reason}" for reason in proof["reasons"])


def _mend(supervisor: Supervisor) -> None:
    """Without a review: a plan that broke tests gets one chance to repair them."""
    broken = (supervisor.comparison or {}).get("regressions")
    if not broken or supervisor._check_stop():
        return
    outputs = "\n\n".join(
        f"`{item['command']}`:\n{item['output']}"
        for item in supervisor.checks_after or []
        if item["passed"] is False
    )
    supervisor.add_node(
        Node(
            key = "fix-tests",
            agent = FALLBACK_AGENT,
            task = (
                "The work on this goal broke tests that passed before it, or added tests that fail: "
                + ", ".join(broken[:20])
                + ". Find out why and repair the code. Do not weaken, skip or delete a test to make it "
                f"pass.\n\n{outputs}"
            ),
        )
    )
    supervisor.run_tasks()
    if supervisor.nodes[-1].status == "completed":
        supervisor.check_after()


def _workdir(session_id: Optional[str]) -> str:
    from core.inference.tools import _get_workdir
    return _get_workdir(session_id)


# What the plan's record keeps of each review; the last one is also its ``review``, whole.
_REVIEW_FIELDS = frozenset(
    {
        "verdict",
        "summary",
        "findings",
        "missingTests",
        "unmetRequirements",
        "blockedRequirements",
        "unverifiedRequirements",
        "aspects",
        "regressions",
        "verifications",
        "tests",
        "notes",
        "changed",
    }
)


def _review(
    supervisor: Supervisor,
    before: Optional[dict],
    server: Optional[tuple[str, Optional[dict]]],
    agent_kwargs: dict,
    verdicts: Optional[list] = None,
) -> tuple[Optional[dict], int]:
    """Review, and while it is rejected have it fixed and reviewed again, at most max_cycles times.
    Ends early when a review finds the same as the one before it."""
    from core.inference.agent_trace import within

    requirements = [node.task for node in supervisor.nodes if not node.read_only]
    result: Optional[dict] = None
    cycles = 0
    earlier = len(supervisor.reviews)  # a resumed plan's
    for cycle in range(reviewer.max_cycles() + 1):
        if supervisor._check_stop():
            break
        key = f"review-{earlier + cycle + 1}"
        span = supervisor.span.child(reviewer.AGENT_ID, key)
        supervisor.emit(f"[{key}] independent review\n")
        entry = {"key": key, "status": "running", "startedAt": int(time.time() * 1000)}
        supervisor.reviews.append(entry)
        supervisor.store_reviews()

        def on_start(
            changed: dict,
            entry: dict = entry,
            span = span,
            key: str = key,
        ) -> None:
            entry["changed"] = changed
            supervisor.store_reviews()
            span.add("review_start", key, status = "running", changed = changed)

        def run_one(
            arguments: dict,
            record: AgentRecord,
            entry: dict = entry,
            key: str = key,
        ) -> str:
            # The Resources page shows the reviewer under its plan and review, like a task's agent.
            token = resources.plan_task.set((supervisor.run_id, key))
            try:
                reply = supervisor.run_one(
                    arguments,
                    session_id = supervisor.session_id,
                    cancel_event = supervisor.stop,
                    record = record,
                    **agent_kwargs,
                )
            finally:
                resources.plan_task.reset(token)
            supervisor.records.append(record)
            entry["model"] = record.model
            return reply

        started = time.monotonic()
        previous = result
        with within(span):
            try:
                result = reviewer.review(
                    supervisor.goal,
                    requirements,
                    workdir = _workdir(supervisor.session_id),
                    before = before,
                    run_one = run_one,
                    run_tool = supervisor._run_tool,
                    to_json = lambda prompt, schema: ask_json(
                        prompt, schema, role = "reviewer", server = server, cancel_event = supervisor.stop
                    ),
                    on_start = on_start,
                    facts = _review_facts(supervisor, previous),
                )
            except agents_module._Stopped:
                entry["status"] = "stopped"
                supervisor.store_reviews()
                break
            except Exception as exc:  # noqa: BLE001 -- no verdict, said as such
                logger.warning("the review failed", exc_info = True)
                result = reviewer.settle(
                    None, AgentRecord(status = "error"), "", reviewer.changed_files(None, {})
                )
                result["notes"].append(f"The review failed: {exc}")
        cycles += 1
        entry.update(
            {k: v for k, v in result.items() if k in _REVIEW_FIELDS},
            status = "done",
            finishedAt = int(time.time() * 1000),
        )
        supervisor.store_reviews()
        if verdicts is not None:
            verdicts.append(result["verdict"])
        span.add(
            "review",
            key,
            status = result["verdict"] or "none",
            seconds = time.monotonic() - started,
            findings = [f"{f['severity']} {f['file']}:{f['line']}" for f in result["findings"]],
            tests = [{"command": t["command"], "passed": t["passed"]} for t in result["tests"]],
            notes = result["notes"],
        )
        supervisor.emit(f"[{key}] {result['verdict'] or 'no verdict'}\n")
        if result["verdict"] not in reviewer.TO_FIX or cycle >= reviewer.max_cycles():
            break
        if previous is not None and reviewer.signature(previous) == reviewer.signature(result):
            result["notes"].append(
                "The fix changed nothing the review found, so it was not tried again."
            )
            supervisor.store_reviews()
            break
        fix = Node(key = f"fix-{cycle + 1}", agent = FALLBACK_AGENT, task = reviewer.fix_task(result))
        supervisor.add_node(fix)
        entry["fix"] = fix.key
        supervisor.store_reviews()
        ahead = _project_state(supervisor)
        supervisor.run_tasks()
        if fix.status != "completed":
            result["notes"].append(f"The fix did not finish: {fix.error}")
            supervisor.store_reviews()
            break
        if ahead is not None and _project_state(supervisor) == ahead:
            # Ganjalf: two reviews in a row said a requirement no fix could meet was not met, and the
            # cycle went on; the files were the same, so a new review could only differ by chance.
            result["notes"].append(
                f"The fix ({fix.key}) changed no file, so the work was not reviewed again."
            )
            supervisor.store_reviews()
            break
        supervisor.check_after()
    return result, cycles


def _project_state(supervisor: Supervisor) -> Optional[dict]:
    """The project's files as the review compares them, without the tools' scratch folder; None when
    they cannot be read."""
    try:
        found = reviewer.snapshot(_workdir(supervisor.session_id))
    except Exception:  # noqa: BLE001 -- then the work is reviewed again, as before
        logger.debug("could not read the project before a fix", exc_info = True)
        return None
    return {
        path: value
        for path, value in found.items()
        if not path.startswith(reviewer._TMP_DIRNAME + "/") and "__pycache__/" not in path
    }


def _review_facts(supervisor: Supervisor, previous: Optional[dict]) -> dict:
    """What a review is told; after a refused one, what that one found not met."""
    found = supervisor.facts()
    if previous is not None:
        found["earlierReview"] = {
            "unmet": list(previous.get("unmetRequirements") or []),
            "blocked": list(previous.get("blockedRequirements") or []),
        }
        found["blockedBefore"] = list(previous.get("blockedRequirements") or [])
    return found


def _finish(
    run_id: str,
    status: str,
    report: Optional[str],
    review: Optional[dict],
    stop_reason: str = "",
    proof: Optional[dict] = None,
) -> None:
    from storage import agent_work_db as db
    try:
        db.finish_run(
            run_id,
            status,
            report = report,
            review = review,
            error = stop_reason or None,
            verification = proof,
        )
    except Exception:  # noqa: BLE001
        logger.warning("could not store the end of plan %s", run_id, exc_info = True)


def _discard(run_id: str) -> None:
    from storage import agent_work_db as db
    try:
        db.discard_run(run_id)
    except Exception:  # noqa: BLE001
        logger.warning("could not discard plan %s", run_id, exc_info = True)


def _model_name() -> Optional[str]:
    try:
        from routes.inference import get_llama_cpp_backend
        from .model_router import readable
        return readable(getattr(get_llama_cpp_backend(), "model_identifier", None))
    except Exception:  # noqa: BLE001
        return None


def tool_definition(agents: Optional[list[dict]] = None) -> Optional[dict]:
    """The schema; run_agent's description already lists the agents, so this one does not."""
    agents = agents_module.available_agents() if agents is None else agents
    if not enabled() or not agents:
        return None
    return {
        "type": "function",
        "function": {
            "name": RUN_PLAN,
            "description": (
                "Run a larger job as a plan of sub-agent tasks that depend on each other: it runs "
                "them in order (independent ones together when the model server has room), passes "
                "reports on, retries what fails and returns one report. It runs the project's tests "
                "before and after, so it says what the work broke and what was broken already, keeps "
                "what each task changed so it can be put back, and with review: true has a separate "
                "agent check the result. Use it when the job has several separate parts, or when the "
                "user asks for a plan, sub-agents or a review; for one part use run_agent or do it "
                "yourself. The agents are run_agent's."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "description": "The whole job, with paths, constraints and how to check it.",
                    },
                    "tasks": {
                        "type": "array",
                        "description": (
                            f"The parts, at most {MAX_TASKS}. {TASK_SIZE} Leave out to have the "
                            "goal split for you."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "agent": {"type": "string"},
                                "task": {
                                    "type": "string",
                                    "description": "Complete on its own: the agent sees nothing else.",
                                },
                                "depends_on": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": (
                                        "Ids of the tasks this one builds on: it starts after them "
                                        "and reads their reports. [] for none."
                                    ),
                                },
                                "files": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Files it changes; needed for two writers at once.",
                                },
                                "tools": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Your own mcp__ tools it needs, to read with.",
                                },
                            },
                            "required": ["id", "agent", "task", "depends_on"],
                        },
                    },
                    "review": {
                        "type": "boolean",
                        "description": "Have an independent reviewer check the result at the end.",
                    },
                    "run_in_background": {
                        "type": "boolean",
                        "description": (
                            "Return at once with a job id; read it with terminal_output. Where "
                            "the model server answers one request at a time, the plan runs here "
                            "instead: your turns would take the model from the agents."
                        ),
                    },
                    "answer": {
                        "type": "string",
                        "description": "With resume: what the user answered to the plan's question.",
                    },
                    "resume": {
                        "type": "string",
                        "description": (
                            "Id of a stopped plan: run its unfinished tasks again. Only to change "
                            "what one should do, give it in 'tasks' with the same id."
                        ),
                    },
                },
            },
        },
    }


# The user asks for the agents by name: sub-agents, a reviewer, orchestration (English and Italian).
_ASKS_FOR_PLAN = re.compile(
    r"\b(?:sub[- ]?agents?|sotto[- ]?agent[ei]|reviewers?|orchestrat\w*|orchestrazione"
    r"|multi[- ]?agents?|multi[- ]?agenti|run_plan)\b",
    re.IGNORECASE,
)

PLAN_REQUEST_NOTE = (
    "The user asked for sub-agents, a reviewer or orchestration for this job. Read the folder and "
    "decide the architecture yourself, then build it milestone by milestone with `run_plan` and "
    "`review: true`, one milestone per call, with the decisions every task must keep (stack, "
    "folders, interfaces, security rules) in the `goal`. Do not write the whole project yourself: "
    "work done outside run_plan gets no review, no tests before and after and nothing to put back."
)


def _offers_run_plan(tools: Optional[list[dict]]) -> bool:
    return any(((tool or {}).get("function") or {}).get("name") == RUN_PLAN for tool in tools or ())


def plan_request_note(tools: Optional[list[dict]], messages: Optional[list[dict]]) -> str:
    """The note above, where run_plan is offered and the user asked for the agents in this chat. A
    tool description alone did not move a local model off doing a 20-part job by itself. Any user
    message counts: "resume the interrupted work" comes after the request and does not undo it."""
    if not _offers_run_plan(tools):
        return ""
    from core.inference.skill_mentions import _text

    asked = (_text(m) for m in messages or () if isinstance(m, dict) and m.get("role") == "user")
    return PLAN_REQUEST_NOTE if any(_ASKS_FOR_PLAN.search(text) for text in asked) else ""


def stopped_plan_note(
    tools: Optional[list[dict]], session_id: Optional[str], thread_id: Optional[str]
) -> str:
    """This chat's latest plan stopped with tasks left (Stop, a server restart, a failure): how to
    go on with it. Without this the model redid the tasks by hand, outside the plan."""
    if not (_offers_run_plan(tools) and session_id and thread_id):
        return ""
    from storage import agent_work_db as db

    try:
        stopped = db.stopped_run(str(session_id), str(thread_id))
    except Exception:  # noqa: BLE001 -- a hint must never break a chat
        return ""
    if not stopped:
        return ""
    goal = " ".join(stopped["goal"].split())[:160]
    return (
        f"STOPPED PLAN: plan {stopped['id']} ({goal}) is {stopped['status']} with tasks not done: "
        f"{', '.join(stopped['left'][:12])}. To go on with it, call run_plan with "
        f'resume: "{stopped["id"]}": it keeps what was completed and checked, runs the rest and '
        "reviews it. Do not do those tasks yourself; start a new plan only for different work."
    )


def needs_approval(arguments: Any) -> bool:
    """False only for a plan whose every task is given to a read-only built-in agent. A goal to be
    split, a review (it runs tests) and a resume can do more than the call shows."""
    if (
        not isinstance(arguments, dict)
        or arguments.get("review") is True
        or arguments.get("resume")
    ):
        return True
    nodes = parse_tasks(arguments.get("tasks"), [dict(a) for a in agents_module.BUILT_IN_AGENTS])
    return isinstance(nodes, str) or not all(node.read_only for node in nodes)
