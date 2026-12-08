# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: run_plan, a supervisor over the sub-agents of run_agent (core/plugins/agents.py).

A plan is a graph of tasks, each given to an agent. The supervisor runs what is ready, hands each
task the results it depends on, retries what failed within limits, has the result reviewed when
asked, and returns one report. It decides nothing by itself that the model or the user did not put
in the plan, except the order.

* The tasks come from the caller, or from one planning call to the loaded model.
* How many agents run at once follows the model server's slots, not a wish: with one slot they take
  turns. Agents that can change files also take turns, unless they name separate files.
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

from . import agents as agents_module, reviewer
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
FALLBACK_AGENT = "general-purpose"

_RESULT_RE = re.compile(r"^\W*RESULT\W*:\W*(done|incomplete|failed)\b[\s:.-]*(.*)$", re.I | re.M)
RESULT_RULE = (
    "End your report with one line: `RESULT: done` when the task is finished and checked, or "
    "`RESULT: incomplete - <what is missing and why>` when it is not. An honest incomplete is "
    "useful: it is tried again with what you found."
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
    read_only: bool = False
    status: str = "pending"
    result: str = ""
    error: str = ""
    attempts: int = 0
    history: list[dict] = field(default_factory = list)
    interrupted: bool = False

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
    return bool(mapped) and not mapped & {"terminal", "python", "edit_file"}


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


def parse_tasks(raw: Any, agents: list[dict]) -> "list[Node] | str":
    """The plan as nodes in an order that respects the dependencies; a str is what is wrong with it."""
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
        key = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(item.get("id") or index)).strip("-")[:40] or str(
            index
        )
        if any(node.key == key for node in nodes):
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
                read_only = is_read_only(agent),
            )
        )
    known = {node.key for node in nodes}
    for node in nodes:
        unknown = [key for key in node.depends_on if key not in known]
        if unknown:
            return f"Error: task {node.key!r} depends on {unknown[0]!r}, which is not in the plan."
    ordered: list[Node] = []
    left = list(nodes)
    while left:
        done = {node.key for node in ordered}
        ready = [node for node in left if set(node.depends_on) <= done]
        if not ready:
            names = ", ".join(node.key for node in left)
            return f"Error: these tasks wait for each other in a circle: {names}."
        ordered += ready
        left = [node for node in left if node not in ready]
    return ordered


_PLAN_PROMPT = (
    "Split the goal into the few tasks needed to reach it (2 to 6; one if it is simple) for "
    "sub-agents that work in the project folder. Each task must stand on its own: the agent sees "
    "only its text and the reports of the tasks it depends on. Say what to do, in which files, and "
    "how to check it. Use depends_on only where a task needs another's result. Give surveys to a "
    "read-only agent. Where tasks change different files, list them in files. Agents:\n{agents}\n\n"
    "Goal:\n{goal}"
)


def _plan_schema(agents: list[dict]) -> dict:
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
        from .model_router import using
        with using(role):
            found = _server()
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


def make_plan(
    goal: str,
    agents: list[dict],
    server: Optional[tuple[str, Optional[dict]]] = None,
    cancel_event = None,
) -> "list[Node] | str":
    """Tasks for ``goal`` from the loaded model; what was wrong with a first try is told to the second."""
    listing = "\n".join(
        f"- {agent['id']}: {agent.get('description') or ''}"[:240]
        for agent in agents[:MAX_LISTED_AGENTS]
    )
    prompt = _PLAN_PROMPT.format(agents = listing, goal = goal)
    problem = "Error: no plan"
    for _ in range(2):
        answer = ask_json(
            prompt, _plan_schema(agents), role = "planner", server = server, cancel_event = cancel_event
        )
        nodes = parse_tasks((answer or {}).get("tasks"), agents)
        if not isinstance(nodes, str):
            return nodes
        problem = nodes
        prompt = f"{_PLAN_PROMPT.format(agents = listing, goal = goal)}\n\nYour last plan was refused: {problem}"
    return f"{problem} The planning call gave no usable plan: pass the tasks yourself in 'tasks'."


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
        self.server_stopping = False
        self.records: list[AgentRecord] = []
        self.reviews: list[dict] = []

    # -- what the caller asked for ----------------------------------------------------------------

    @property
    def cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

    @property
    def by_user(self) -> bool:
        return self.cancelled and not self.server_stopping

    def _check_stop(self) -> bool:
        if not self.stop.is_set():
            if self.cancelled:
                self.server_stopping = _server_stopping()
                self.stop_reason = (
                    "the server stopped" if self.server_stopping else "stopped by the user"
                )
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
        with within(self.span.child(agent, node.key)):
            try:
                reply = self.run_one(
                    {"agent": agent, "task": self.prompt_for(node)},
                    session_id = self.session_id,
                    cancel_event = self.stop,
                    record = record,
                    **self.agent_kwargs,
                )
            except Exception as exc:  # noqa: BLE001 -- one task's failure, not the plan's
                logger.warning("plan task %s raised", node.key, exc_info = True)
                reply, record.status, record.detail = "", "error", f"{type(exc).__name__}: {exc}"
        self.records.append(record)
        finished, problem = own_result(record, reply)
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
            }
        )
        _subagent_stop(self.session_id, agent, node, reply)
        return finished, problem

    def _next_agent(
        self, node: Node, agent: str, problem: str, problems: list[str]
    ) -> Optional[str]:
        """Who tries again, or None when trying again is pointless."""
        if self.stop.is_set() or node.attempts >= self.attempts:
            return None
        status = node.history[-1]["status"]
        if device_sync.unreachable(self.session_id):
            return None  # nobody can work on it now; a resume goes on from here
        if status == "invalid" and "needs a GGUF model" in problem:
            return None
        if problem in problems and status != "error":
            return None  # the same end twice: a third time would be the same
        if node.read_only or agent == FALLBACK_AGENT:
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
            if finished:
                node.status, node.error = "completed", ""
                break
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
            node.files and other.files and not _overlap(node.files, other.files)
            for other in writers
        )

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

    def run_tasks(self) -> None:
        """Run every node that can run; returns when all are settled."""
        working: dict[concurrent.futures.Future, Node] = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers = self.parallel, thread_name_prefix = f"ganjalf-plan-{self.run_id}"
        ) as pool:
            while True:
                stopping = self._check_stop()
                self._block_dependents()
                if not stopping:
                    for node in self.nodes:
                        if len(working) >= self.parallel:
                            break
                        if (
                            node.status == "pending"
                            and all(
                                self.by_key[key].status == "completed" for key in node.depends_on
                            )
                            and self._fits(node, list(working.values()))
                        ):
                            node.status = "in_progress"
                            self.span.add(
                                "assign", node.key, status = "assigned", agent_id = node.agent
                            )
                            future = pool.submit(contextvars.copy_context().run, self._work, node)
                            working[future] = node
                if not working:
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
                    {"key": node.key, "agent": node.agent, "content": node.task},
                )
            except Exception:  # noqa: BLE001 -- the plan goes on from memory
                logger.warning("could not store plan task %s", node.key, exc_info = True)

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
        return all(node.status == "completed" for node in self.nodes)

    def report(self) -> str:
        done = sum(node.status == "completed" for node in self.nodes)
        head = f"Plan {self.run_id}: {done}/{len(self.nodes)} tasks completed."
        if self.stop_reason:
            head += f" It ended early: {self.stop_reason}."
        if not self.finished:
            head += (
                " What is not completed is listed as such: do not report it as done. "
                f'run_plan with resume="{self.run_id}" tries those tasks again.'
            )
        share = max(1200, REPORT_CHARS // max(1, len(self.nodes)))
        parts = [head]
        for node in self.nodes:
            tries = f", {node.attempts} attempts" if node.attempts > 1 else ""
            part = f"## {node.key}: {node.status} ({node.agent}{tries})"
            if node.error:
                part += f"\nProblem: {node.error}"
            if node.result:
                part += f"\n{_cut(node.result, share)}"
            parts.append(part)
        return "\n\n".join(parts)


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


def _resumed(run: dict, agents: list[dict], texts: dict[str, str]) -> list[Node]:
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
                # An agent that is gone counts as read-only: nothing with more rights takes its place.
                read_only = agent is None or is_read_only(agent),
                status = "completed" if done else "pending",
                result = task["result"] or "",
                history = task["history"],
                interrupted = task["interrupted"],
            )
        )
    return nodes


def run_plan(
    arguments: Any,
    *,
    session_id: Optional[str],
    cancel_event = None,
    server: Optional[tuple[str, Optional[dict]]] = None,
    **agent_kwargs: Any,
) -> str:
    """The run_plan tool: a new plan or ``resume`` of a stopped one, here or in the background."""
    arguments = arguments if isinstance(arguments, dict) else {}
    agents = agents_module.available_agents()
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
    if server is None:
        found = _server()
        if isinstance(found, str):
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
    run_id = resume or uuid.uuid4().hex[:10]

    def work(cancel, emit: Optional[Callable[[str], None]] = None) -> str:
        return _run(
            goal,
            nodes,
            agents,
            run_id = run_id,
            resume = resume,
            texts = _new_texts(given) if resume else {},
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
        return work(cancel_event)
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
        goal, nodes = run["goal"], _resumed(run, agents, texts)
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
    status, verdict, report = "failed", None, None
    planned = bool(nodes)
    # A plan whose goal was never split has nothing to show, unless it can be taken up again.
    keep = planned or bool(resume)

    def config() -> dict:
        place = device_sync.place_of(session_id)
        return {
            "review": review,
            "files": {n.key: n.files for n in nodes if n.files},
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
                made = make_plan(goal, agents, server, cancel_event)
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
        if review and writes and not resume:
            before = reviewer.snapshot(_workdir(session_id))
        supervisor.run_tasks()
        cycles = 0
        # Half-finished work is not reviewed: the tasks that failed say what is wrong with it.
        reviewing = review and writes and supervisor.finished
        if reviewing:
            verdict, cycles = _review(supervisor, before, server, agent_kwargs)
        approved = verdict is not None and verdict["verdict"] in (
            reviewer.APPROVED,
            reviewer.APPROVED_WITH_WARNINGS,
        )
        if supervisor.cancelled:
            status = "cancelled" if supervisor.by_user else "interrupted"
        elif supervisor.finished and (approved or not reviewing):
            status = "completed"
        report = supervisor.report()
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
            _finish(run_id, status, report, verdict, supervisor.stop_reason if supervisor else "")
        elif stored:
            _discard(run_id)
        span.add("end", status = status, closing = True)
        span.close(status)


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
    from core.inference import tools
    from core.inference.agent_trace import within

    requirements = [node.task for node in supervisor.nodes if not node.read_only]
    tool_kwargs = {
        k: v for k, v in agent_kwargs.items() if k in ("disable_sandbox", "website_policy")
    }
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
        ) -> str:
            reply = supervisor.run_one(
                arguments,
                session_id = supervisor.session_id,
                cancel_event = supervisor.stop,
                record = record,
                **agent_kwargs,
            )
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
                    run_tool = lambda name, arguments: tools.execute_tool(
                        name,
                        arguments,
                        session_id = supervisor.session_id,
                        cancel_event = supervisor.stop,
                        **tool_kwargs,
                    ),
                    to_json = lambda prompt, schema: ask_json(
                        prompt, schema, role = "reviewer", server = server, cancel_event = supervisor.stop
                    ),
                    on_start = on_start,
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
        if result["verdict"] != reviewer.REJECTED or cycle >= reviewer.max_cycles():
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
        supervisor.run_tasks()
        if fix.status != "completed":
            result["notes"].append(f"The fix did not finish: {fix.error}")
            supervisor.store_reviews()
            break
    return result, cycles


def _finish(
    run_id: str,
    status: str,
    report: Optional[str],
    review: Optional[dict],
    stop_reason: str = "",
) -> None:
    from storage import agent_work_db as db
    try:
        db.finish_run(run_id, status, report = report, review = review, error = stop_reason or None)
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
                "reports on, retries what fails and returns one report. Use it when the job has "
                "several separate parts; for one part use run_agent or do it yourself. The agents "
                "are run_agent's."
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
                            f"The parts, at most {MAX_TASKS}. Leave out to have the goal split for you."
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
                        "description": "Return at once with a job id; read it with terminal_output.",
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
