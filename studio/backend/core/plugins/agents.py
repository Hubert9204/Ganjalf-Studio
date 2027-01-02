# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""run_agent: hand a task to one of a plugin's agents, which works in a conversation of its own.

The agent's Markdown body is its system prompt and its ``tools`` line (Claude Code names) picks
Studio tools: Bash, Read, Grep, Glob and LS become ``terminal`` (and ``python``), Edit, Write and
MultiEdit become ``edit_file``, WebSearch and WebFetch ``web_search``. It runs on the GGUF model
already loaded, talking to its llama-server directly, in the chat's working folder and sandbox.
Only its final reply comes back, so a long search or review does not fill the caller's context.

Its tool calls run without asking again: approving run_agent approves the agent's work.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional

from core.creative.generation import batch as generation_batch
from utils.account_context import current_account_id

from . import agent_toolset, resources

logger = logging.getLogger(__name__)

RUN_AGENT = "run_agent"
MAX_ROUNDS = 25
# An agent that writes, runs and corrects needs more than one that looks things up: 21 tests took 24
# calls. One that repeats itself still ends at MAX_ROUNDS.
MAX_WORK_ROUNDS = 50
CIRCLING_CALLS = 5
# The last calls were all repeats: it ends here and not at the last round.
STUCK_CALLS = 4
# Ganjalf: a model that never stops exploring (Qwen3-Coder-Next did it 35 times in the tests) is
# told how many rounds it has left, and its last round has no tools, so a report always comes back.
WRAP_UP_ROUNDS = 3
_SAMPLING_DEFAULTS = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
MAX_SECONDS = 20 * 60
MAX_WORK_SECONDS = 40 * 60
# One reply, thinking included: a source file often comes whole in one call. See turn_tokens.
MAX_TOKENS_PER_TURN = 16_384
MIN_TOKENS_PER_TURN = 4096
TURN_SECONDS = 20 * 60  # a slow machine writes a long file at a few tokens a second
# The longest silence of a local model server before a turn is asked again. llama-server reports its
# progress through a long prompt (return_progress), so this is a wait in its queue or a stuck server.
LOCAL_READ_SECONDS = 60.0
TURN_RETRIES = 2
TURN_RETRY_WAIT_S = 2.0
SUBAGENT_THINKING_BUDGET = 2048
MAX_TOOL_RESULT_CHARS = 6_000
MAX_REPORT_CHARS = 12_000
# Ganjalf: the sub-agent's own conversation is kept under a budget of its own (characters, ~3 per
# token), so 25 rounds of tool output cannot overflow the model's window. Older tool results are
# shortened to a stub first; the system prompt, the task and the last results always stay.
DEFAULT_CONTEXT_CHARS = 64_000
MIN_CONTEXT_CHARS = 16_000
MAX_CONTEXT_CHARS = 400_000
KEEP_RECENT_RESULTS = 2
# Once over its budget, a conversation is shortened to this share of it, not just under it.
TRIM_TO = 0.7
KEEP_ARGUMENT_CHARS = 1000
MAX_LISTED_AGENTS = 30
# Several agents at once share the llama-server slots; more would only queue behind each other.
MAX_PARALLEL = 4

_TOOL_MAP = {
    "bash": ("terminal", "python"),
    # Ganjalf (QA O-011): the terminal alone, for an agent that only reads (see agent_toolset.reads_only).
    "terminal": ("terminal",),
    "read": ("read_file",),
    "viewimage": ("view_image",),
    "grep": ("grep",),
    "glob": ("glob",),
    "ls": ("glob",),
    "edit": ("edit_file",),
    "write": ("edit_file",),
    "multiedit": ("edit_file",),
    "notebookedit": ("edit_file",),
    "websearch": ("web_search",),
    "webfetch": ("web_search",),
    # Creative Studio specialists (core/creative/pipeline/specialists.py).
    "creativeapp": ("creative_app",),
    "creativesuite": ("creative_suite",),
    "creativecad": ("creative_cad",),
    "creativegenerate": ("creative_generate",),
    "creativecheck": ("creative_check",),
    "creativescene": ("creative_scene",),
    "gamestudio": ("game_studio",),
    "engineering": ("engineering",),
    "calculate": ("calculate",),
    "simulatecircuit": ("simulate_circuit",),
    "simulatedigital": ("simulate_digital",),
    "buildfirmware": ("build_firmware",),
    "checkwiring": ("check_wiring",),
    "checkkicad": ("check_kicad",),
}
# Tools that change a creative project, for is_read_only.
# They change one scene, or add one file, in a single step: who only has these never breaks the work
# of another at work in the same project.
STEPWISE_TOOLS = frozenset({"creative_scene", "creative_generate"})
CREATIVE_WRITING_TOOLS = frozenset(
    {
        "creative_app",
        "creative_suite",
        "creative_cad",
        "creative_generate",
        "creative_scene",
        "game_studio",
        "engineering",
        "simulate_circuit",
        "simulate_digital",
        "build_firmware",
        "check_wiring",
        "check_kicad",
    }
)
_WORK_TOOLS = frozenset({"terminal", "python", "edit_file"})
_DEFAULT_TOOLS = ("terminal", "python", "edit_file", "read_file", "grep", "glob", "web_search")

# Ganjalf: agents every chat with code tools has, like Claude Code's Explore and general-purpose.
BUILT_IN_AGENTS = (
    {
        "id": "explore",
        "name": "explore",
        "builtin": True,
        "read_only": True,
        "description": (
            "Read-only. Finds files, definitions and facts in the project and reports them with paths "
            "and line numbers, and counts them with commands that read (wc, grep, find). Use it to "
            "survey a large codebase or answer 'where is X / how does Y work / how many' without "
            "filling your own context."
        ),
        "tools": ["Read", "Grep", "Glob", "Terminal"],
        "body": (
            "You explore a codebase to answer a question. Use glob to see the layout, grep to find "
            "where things are defined and used, and read_file to read only the parts that matter. For "
            "counts and sizes use the terminal with commands that only read, joined with pipes "
            "(`find . -name '*.py' | wc -l`, `grep -rc TODO src`, `du -sh`): it runs nothing that "
            "writes, and no git. Never guess: every claim in your report points to a file and line you "
            "read or a command you ran. You cannot change files."
        ),
    },
    {
        "id": "general-purpose",
        "name": "general-purpose",
        "builtin": True,
        "description": (
            "Does a self-contained multi-step job with the full code tools (read, search, run "
            "commands, edit files, web search) and reports back. Use it for a separate piece of "
            "work, such as researching an error, writing a module with its test, or checking a fix."
        ),
        "tools": None,
        "body": (
            "You complete one self-contained task. Plan briefly, work step by step with your tools, "
            "check what you change by running it, and keep the changes to what the task asks."
        ),
    },
    {
        "id": "reviewer",
        "name": "reviewer",
        "builtin": True,
        "description": (
            "Reviews a change independently: reads the diff and the code around it, runs the tests "
            "and reports a verdict with findings. It does not edit files."
        ),
        "tools": ["Read", "Grep", "Glob", "Bash"],
        "body": (
            "You review work somebody else did, and you did not see them do it. Trust only what you "
            "read and run yourself. Compare the result with the request; read the changed files and "
            "their callers; look for bugs, regressions, security problems and missing tests; run the "
            "tests. Never say a test passed unless you ran it here and it ended without error. Every "
            "finding names a file and line and the evidence. Report real problems, not taste: if the "
            "work is right, approve it. Change nothing in the project: a command that writes files (the "
            "program itself, for instance) runs in a copy made with `mktemp -d`."
        ),
    },
)


# Agents that judge pictures: a task names its sheets, and nothing is judged before all were seen.
VISUAL_REVIEWERS = frozenset({"creative-qc", "game-review"})


def sheets_named(task: str) -> set[str]:
    """The contact sheets a visual task asks to open, as paths in the project."""
    return set(re.findall(r"(?:[\w.-]+/)+(?:review|sheet)-[0-9]+\.jpg", task))


def available_agents(
    workdir: Optional[str] = None,
    *,
    listing: bool = False,
    film: bool = False,
) -> list[dict]:
    """The built-in agents, the Creative Studio specialists in a creative project's ``workdir``, then
    the agents of enabled plugins as ``plugin:agent``. ``listing``: to name them, not to run them.
    ``film``: the project is about to become a creative one (core/creative/start.py)."""
    from .inspect import PluginError, inspect_plugin
    from .manager import enabled_records, plugin_dir

    agents = [dict(agent) for agent in BUILT_IN_AGENTS]
    if workdir:
        try:
            from core.creative.pipeline import specialists
            agents += specialists.agents_for(workdir, listing = listing, film = film)
        except Exception:  # noqa: BLE001 - the other agents still work
            logger.warning("creative specialists not listed", exc_info = True)
        if not listing:  # nobody chooses these: Ganjalf asks them
            from core.games import review as game_review
            from . import request_review
            agents += [dict(request_review.DEFINITION), *game_review.agent_for(workdir)]
    for record in enabled_records():
        if not record.get("agents"):
            continue
        try:
            summary = inspect_plugin(plugin_dir(record["name"]))
        except (PluginError, OSError):
            continue
        for agent in summary.get("agents", []):
            agents.append(
                {**agent, "plugin": record["name"], "id": f"{record['name']}:{agent['name']}"}
            )
    return agents


def unknown_agent_message(wanted: str, agents: list[dict]) -> str:
    """Ganjalf: the model asked for 'coding-agent' (a skill); say what it is and the nearest id."""
    import difflib

    ids = [item["id"] for item in agents[:MAX_LISTED_AGENTS]]
    known = ", ".join(ids) or "none"
    message = f"Error: no agent {wanted!r}. Agents: {known}."
    if _is_skill_name(wanted):
        message += (
            f" {wanted!r} is a skill, not an agent: its instructions are already in yours. Do "
            "the work yourself, or give the task to general-purpose."
        )
    else:
        close = difflib.get_close_matches(wanted, ids, n = 1, cutoff = 0.5)
        if close:
            message += f" Did you mean {close[0]!r}?"
    return message


def _is_skill_name(name: str) -> bool:
    try:
        from pathlib import Path
        roots = [
            Path(__file__).resolve().parents[3] / "ganjalf_skills",
            Path.home() / ".agents" / "skills",
        ]
        return any((root / name / "SKILL.md").is_file() for root in roots)
    except Exception:  # noqa: BLE001 - a hint only
        return False


def tool_definition(agents: Optional[list[dict]] = None) -> Optional[dict]:
    agents = available_agents() if agents is None else agents
    if not agents:
        return None
    listing = "\n".join(
        f"- {agent['id']}: {agent.get('description') or 'no description'}"[:300]
        for agent in agents[:MAX_LISTED_AGENTS]
    )
    return {
        "type": "function",
        "function": {
            "name": RUN_AGENT,
            "description": (
                "Hand a self-contained task to a sub-agent. It works on its own with its own tools "
                "in this chat's working folder and returns only its final report, so use it for "
                "searches, reviews or separate pieces of work that would otherwise fill your "
                "context. Both agent and a non-empty task are mandatory for a single call, even in the background. "
                "Give it everything it needs in `task`: it cannot see this conversation. "
                "`agent` is one of the ids below and nothing else: a skill (such as coding-agent) "
                "is not an agent, its instructions are already yours. "
                "Agents:\n" + listing
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "agent": {
                        "type": "string",
                        "description": "The agent's id, e.g. plugin:agent.",
                        # Ganjalf: a grammar-constrained call can only name a real agent.
                        "enum": [agent["id"] for agent in agents[:MAX_LISTED_AGENTS]],
                    },
                    "task": {
                        "type": "string",
                        "description": "The complete task, with paths, goals and constraints.",
                    },
                    "tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Only when the task needs a connected service: names of your own mcp__ tools "
                            "to lend it. It can only read with them."
                        ),
                    },
                    "tasks": {
                        "type": "array",
                        "description": (
                            f"Instead of agent/task: up to {MAX_PARALLEL} independent tasks run at "
                            "the same time, e.g. several explore surveys of different folders. "
                            "Returns all reports together."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "agent": {"type": "string"},
                                "task": {"type": "string"},
                            },
                            "required": ["agent", "task"],
                        },
                    },
                    "run_in_background": {
                        "type": "boolean",
                        "description": (
                            "Start the agent(s) and return at once with a job id; keep working and "
                            "read the reports later with terminal_output (wait_seconds to wait)."
                        ),
                    },
                },
            },
        },
    }


def _agent_tools(agent: dict, offered: list[dict]) -> list[dict]:
    wanted: list[str] = []
    names = agent.get("tools")
    if names:
        for name in names:
            for mapped in _TOOL_MAP.get(str(name).strip().lower(), ()):
                if mapped not in wanted:
                    wanted.append(mapped)
    else:
        wanted = list(_DEFAULT_TOOLS)
    by_name = {tool["function"]["name"]: tool for tool in offered}
    return [by_name[name] for name in wanted if name in by_name]


def _system_prompt(agent: dict, body: str, workdir: str, tools: list[dict]) -> str:
    names = ", ".join(tool["function"]["name"] for tool in tools) or "none"
    return (
        f"{body.strip()}\n\n---\n\n"
        f"You are the `{agent['id']}` agent, called by another assistant to do one task. "
        f"Your working folder is {workdir}. Your tools: {names}. Work step by step with the tools "
        "and check results instead of guessing. You cannot ask questions: decide, and note "
        "assumptions. When you are done, reply with the report the caller needs (findings, file "
        "paths and line numbers, what you changed, what is unverified). That reply is all it sees."
    )


@dataclass
class AgentRecord:
    """What one run_agent call did, for who needs more than its report: the supervisor decides on
    it, the reviewer checks claims against it, the benchmark measures it.

    ``status``: completed, limit (the rounds or the time ran out), no_report, error (the model
    server failed), invalid (no such agent, no model) or cancelled."""

    agent: str = ""
    model: Optional[str] = None
    status: str = ""
    detail: str = ""
    report: str = ""
    rounds: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # The largest prompt of one turn: how much of the window the agent filled.
    context_tokens: int = 0
    context_length: Optional[int] = None
    trimmed_results: int = 0
    seconds: float = 0.0
    calls: list[dict] = field(default_factory = list)
    # Paths whose pixels were actually included in a successful model turn.
    viewed_images: set[str] = field(default_factory = set)

    def add_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        if isinstance(prompt, int):
            self.prompt_tokens += prompt
            self.context_tokens = max(self.context_tokens, prompt)
        if isinstance(completion, int):
            self.completion_tokens += completion

    @property
    def failed_calls(self) -> int:
        return sum(not call["ok"] for call in self.calls)

    @property
    def repeated_calls(self) -> int:
        """Calls that got the same answer to the same question as an earlier one."""
        seen: set[tuple] = set()
        repeated = 0
        for call in self.calls:
            key = (call["name"], call["arguments"], call["result"])
            repeated += key in seen
            seen.add(key)
        return repeated

    @property
    def repeated_in_a_row(self) -> int:
        """How many of the last calls were all repeats of earlier ones."""
        seen: set[tuple] = set()
        row = 0
        for call in self.calls:
            key = (call["name"], call["arguments"], call["result"])
            row = row + 1 if key in seen else 0
            seen.add(key)
        return row


class _Stopped(Exception):
    pass


class _ServerError(RuntimeError):
    """The model server's own failure. ``again``: the same request may well work the next time."""

    def __init__(self, message: str, again: bool):
        super().__init__(message)
        self.again = again


def _turn(base_url, headers, payload, cancel_event) -> dict:
    """_post, asked again after a passing failure: an agent's work so far is worth more than one reply."""
    for tries_left in range(TURN_RETRIES, -1, -1):
        try:
            return _post(
                base_url, headers, payload, timeout = TURN_SECONDS, cancel_event = cancel_event
            )
        except _ServerError as exc:
            if not exc.again or not tries_left:
                raise
            logger.info("the model server failed a sub-agent's turn, asking again: %s", exc)
        if cancel_event is None:
            time.sleep(TURN_RETRY_WAIT_S)
        elif cancel_event.wait(TURN_RETRY_WAIT_S):
            raise _Stopped()
    raise AssertionError("unreachable")


def turn_tokens(context_tokens: Optional[int] = None) -> int:
    """The limit of one reply: a quarter of the window, between 4096 and 16384 tokens."""
    if not isinstance(context_tokens, int) or context_tokens <= 0:
        return MAX_TOKENS_PER_TURN // 2
    return max(MIN_TOKENS_PER_TURN, min(MAX_TOKENS_PER_TURN, context_tokens // 4))


def _post(
    base_url: str,
    headers: Optional[dict],
    payload: dict,
    timeout: float,
    cancel_event = None,
) -> dict:
    """One model turn, streamed so a stop closes the connection (llama-server then ends the
    generation) instead of waiting for the whole reply. Returns {"content", "reasoning", "tool_calls",
    "usage", "finish_reason"}."""
    import httpx

    from .model_router import Remote

    remote = base_url if isinstance(base_url, Remote) else None
    url = remote.completions if remote else f"{base_url}/v1/chat/completions"
    # Ganjalf: a long prompt read on a slow machine took minutes in silence, past the read timeout,
    # and failed the task. llama-server's progress events keep the stream alive meanwhile.
    payload = remote.shape(payload) if remote else {**payload, "return_progress": True}
    read = min(timeout, 300.0 if remote else LOCAL_READ_SECONDS)
    try:
        return _stream_turn(httpx, url, headers, payload, timeout, read, remote, cancel_event)
    except httpx.ReadTimeout as exc:
        raise _ServerError(f"the model server sent nothing for {read:g} s", again = True) from exc


def _stream_turn(httpx, url, headers, payload, timeout, read, remote, cancel_event) -> dict:
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict] = {}
    usage: Optional[dict] = None
    finish_reason: Optional[str] = None
    started = time.monotonic()
    from core.inference.stream_errors import (
        error_message_from_chunk,
        is_context_oversize,
    )

    with httpx.Client(
        timeout = httpx.Timeout(timeout, read = read),
        headers = headers,
        trust_env = remote is not None,
    ) as client:
        with client.stream(
            "POST",
            url,
            json = {**payload, "stream": True, "stream_options": {"include_usage": True}},
        ) as response:
            if response.status_code >= 400:
                response.read()
                raise _ServerError(
                    f"the model server answered {response.status_code}: {response.text[:300]}",
                    again = response.status_code >= 500 and not is_context_oversize(response.text),
                )
            for line in response.iter_lines():
                if cancel_event is not None and cancel_event.is_set():
                    raise _Stopped()
                if time.monotonic() - started > timeout:
                    raise RuntimeError(f"no reply within {timeout:g} s")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                # Its parser refusing the reply, or a full KV cache, comes in the stream.
                problem = error_message_from_chunk(chunk)
                if problem is not None:
                    raise _ServerError(
                        f"the model server stopped the reply: {problem[:300]}",
                        again = not is_context_oversize(problem),
                    )
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    finish_reason = choice.get("finish_reason") or finish_reason
                    delta = choice.get("delta") or {}
                    if isinstance(delta.get("content"), str):
                        content.append(delta["content"])
                    if isinstance(delta.get("reasoning_content"), str):
                        reasoning.append(delta["reasoning_content"])
                    for call in delta.get("tool_calls") or []:
                        slot = calls.setdefault(
                            int(call.get("index") or 0), {"id": "", "name": "", "arguments": ""}
                        )
                        slot["id"] = call.get("id") or slot["id"]
                        function = call.get("function") or {}
                        slot["name"] += function.get("name") or ""
                        slot["arguments"] += function.get("arguments") or ""
    return {
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "usage": usage,
        "finish_reason": finish_reason,
        "tool_calls": [
            {
                "id": slot["id"],
                "type": "function",
                "function": {"name": slot["name"], "arguments": slot["arguments"]},
            }
            for _, slot in sorted(calls.items())
        ],
    }


def context_budget_chars(context_tokens: Optional[int] = None) -> int:
    """GANJALF_AGENT_CONTEXT_CHARS, else ~3/4 of the model's window (in chars) minus one reply."""
    import os

    raw = (os.environ.get("GANJALF_AGENT_CONTEXT_CHARS") or "").strip()
    if raw:
        try:
            return max(MIN_CONTEXT_CHARS, int(raw))
        except ValueError:
            pass
    if isinstance(context_tokens, int) and context_tokens > 0:
        budget = (context_tokens - turn_tokens(context_tokens)) * 3 * 3 // 4
        return max(MIN_CONTEXT_CHARS, min(MAX_CONTEXT_CHARS, budget))
    return DEFAULT_CONTEXT_CHARS


def _message_chars(message: dict) -> int:
    size = len(str(message.get("content") or ""))
    if message.get("tool_calls"):
        size += len(json.dumps(message["tool_calls"], ensure_ascii = False))
    return size


def trim_history(messages: list[dict], budget: int) -> int:
    """Shorten the oldest tool results, then the oldest long calls, once the conversation is over
    ``budget``, down to TRIM_TO of it; returns how many.

    Ganjalf: trimming just under the budget changed an early message on every later turn, so
    llama-server could not reuse its cache of the prompt and read tens of thousands of tokens again
    each time: minutes per turn on a slow machine. With room left over the prompt stays the same
    for many turns."""
    total = sum(_message_chars(message) for message in messages)
    if total <= budget:
        return 0
    budget = int(budget * TRIM_TO)
    results = [index for index, message in enumerate(messages) if message.get("role") == "tool"]
    trimmed = 0
    for index in results[: max(0, len(results) - KEEP_RECENT_RESULTS)]:
        old = str(messages[index].get("content") or "")
        if old.startswith("[older result shortened"):
            continue
        stub = f"[older result shortened to save context; it was {len(old)} chars: {old[:200]}]"
        if len(stub) >= len(old):
            continue
        messages[index] = {k: v for k, v in messages[index].items() if k != "_agent_image"}
        messages[index]["content"] = stub
        total -= len(old) - len(stub)
        trimmed += 1
        if total <= budget:
            return trimmed
    # Whole files written in earlier calls: they are on disk.
    written = [index for index, message in enumerate(messages) if message.get("tool_calls")]
    for index in written[: max(0, len(written) - KEEP_RECENT_RESULTS)]:
        calls = [_shorter_call(call) for call in messages[index]["tool_calls"]]
        if calls == messages[index]["tool_calls"]:
            continue
        size = _message_chars(messages[index])
        messages[index] = {**messages[index], "tool_calls": calls}
        total -= size - _message_chars(messages[index])
        trimmed += 1
        if total <= budget:
            break
    return trimmed


def _shorter_call(call: dict) -> dict:
    """The call with its long texts cut; its arguments stay a JSON object."""
    arguments = _call_arguments(call["function"].get("arguments"))
    if arguments is None or all(
        not isinstance(value, str) or len(value) <= KEEP_ARGUMENT_CHARS
        for value in arguments.values()
    ):
        return call
    short = {
        name: f"{value[:200]}\n[shortened to save context; it was {len(value)} chars]"
        if isinstance(value, str) and len(value) > KEEP_ARGUMENT_CHARS
        else value
        for name, value in arguments.items()
    }
    return {**call, "function": {**call["function"], "arguments": json.dumps(short)}}


def _clip_result(text: str) -> str:
    """Head and tail: a build or test log ends with what matters."""
    if len(text) <= MAX_TOOL_RESULT_CHARS:
        return text
    tail = MAX_TOOL_RESULT_CHARS // 3
    head = MAX_TOOL_RESULT_CHARS - tail
    return f"{text[:head]}\n... ({len(text) - head - tail} chars cut) ...\n{text[-tail:]}"


def _strip_images(result: str) -> str:
    from core.inference.mcp_images import split_images

    if not isinstance(result, str):
        return json.dumps(result)[:MAX_TOOL_RESULT_CHARS]
    text, images = split_images(result)
    return text + ("\n(image returned)" if images else "")


def _wire_messages(messages: list[dict], vision: bool) -> tuple[list[dict], set[str]]:
    """Only real view_image results can become pixels. Keep base64 out of logs and text budgets.

    Reuse the chat's provenance-aware image promotion, carrying at most the eight most recent
    single-image results. The returned paths are evidence only after the model answers.
    """
    from core.inference.mcp_images import (
        MAX_TOTAL_MODEL_IMAGES,
        SENTINEL,
        count_image_parts,
        promote_history,
    )

    candidates = [i for i, m in enumerate(messages) if m.get("_agent_image")]
    keep = set(candidates[-MAX_TOTAL_MODEL_IMAGES:]) if vision else set()
    wire = []
    paths = set()
    for i, message in enumerate(messages):
        copy = {k: v for k, v in message.items() if k != "_agent_image"}
        if i in keep:
            path, images = message["_agent_image"]
            copy["content"] += "\n" + SENTINEL + json.dumps(images)
            paths.add(path)
        wire.append(copy)
    promoted = promote_history(wire, vision = vision)
    # Do not claim evidence when decoding, provenance or the provider's limit dropped any image.
    if count_image_parts(promoted, "image_url") != len(keep):
        paths.clear()
    return promoted, paths


def run_agent(
    arguments: Any,
    *,
    session_id: Optional[str],
    cancel_event = None,
    disable_sandbox: bool = False,
    website_policy: Optional[dict] = None,
    server: Optional[tuple[str, Optional[dict]]] = None,
    record: Optional[AgentRecord] = None,
    context_chars: Optional[int] = None,
) -> str:
    """`server`: (base_url, headers) of the model server; the loaded llama.cpp model when None.
    `record` is filled in with what the agent did; `context_chars` caps its conversation below what
    the model's window allows."""
    from core.inference import agent_trace

    record = AgentRecord() if record is None else record
    wanted = str(arguments.get("agent") or "") if isinstance(arguments, dict) else ""
    outer = agent_trace.current(session_id)
    span = agent_trace.Span(outer.trace_id, wanted, outer.task_id)
    span.add(
        "agent_start",
        wanted,
        task = str((arguments or {}).get("task") or "")[:500] if wanted else None,
    )
    started = time.monotonic()
    # Seen at work from here on: what it needs before its first turn can take a while too.
    me = resources.AtWork(wanted, current_account_id())
    me.plan_id, me.task = resources.plan_task.get()
    with (
        resources.present(me),
        agent_trace.within(span),
        _model_for(wanted, server, span, session_id),
    ):
        reply = _run_agent(
            arguments,
            me,
            session_id = session_id,
            cancel_event = cancel_event,
            disable_sandbox = disable_sandbox,
            website_policy = website_policy,
            server = server,
            record = record,
            context_chars = context_chars,
        )
    record.seconds = time.monotonic() - started
    if not record.status:
        record.status = "cancelled" if reply == CANCELLED else "invalid"
        record.detail = reply[:500]
    span.add(
        "agent_end",
        wanted,
        status = record.status,
        seconds = record.seconds,
        model = record.model,
        detail = record.detail or None,
        rounds = record.rounds,
        tool_calls = len(record.calls),
        failed_calls = record.failed_calls,
        prompt_tokens = record.prompt_tokens or None,
        completion_tokens = record.completion_tokens or None,
        context_tokens = record.context_tokens or None,
    )
    return reply


@contextmanager
def _model_for(
    wanted: str,
    server: Optional[tuple],
    span,
    session_id: Optional[str] = None,
):
    """The loaded model the user gave this agent's role to (model_router.py), else the chat's."""
    from core.inference.tools import _get_workdir as _workdir_of

    agent = (
        find_agent(wanted, available_agents(_workdir_of(session_id), listing = True))
        if server is None
        else None
    )
    if agent is None:
        yield
        return
    from .model_router import role_of, using

    with using(role_of(agent)) as choice:
        span.add(
            "model",
            choice.role,
            status = "ok",
            model = choice.model,
            reason = choice.reason,
            problem = choice.problem,
        )
        yield


CANCELLED = "Error: run_agent was cancelled."


def _run_agent(
    arguments: Any,
    me: resources.AtWork,
    *,
    session_id: Optional[str],
    cancel_event,
    disable_sandbox: bool,
    website_policy: Optional[dict],
    server: Optional[tuple[str, Optional[dict]]],
    record: AgentRecord,
    context_chars: Optional[int],
) -> str:
    from .inspect import PluginError, read_markdown
    from .manager import plugin_dir

    if not isinstance(arguments, dict):
        return 'Error: run_agent takes {"agent": ..., "task": ...}.'
    wanted = str(arguments.get("agent") or "").strip()
    task = str(arguments.get("task") or "").strip()
    if not wanted or not task:
        return "Error: give both 'agent' (an id from the list) and 'task'."
    from core.inference.tools import _get_workdir as _workdir_of

    agents = available_agents(_workdir_of(session_id))
    agent = find_agent(wanted, agents)
    if agent is None:
        return unknown_agent_message(wanted, agents)
    if agent.get("builtin"):
        body = agent["body"]
    else:
        try:
            _frontmatter, body = read_markdown(plugin_dir(agent["plugin"]) / agent["path"])
        except (PluginError, OSError) as exc:
            return f"Error: the agent's file could not be read: {exc}"
        from .manager import expand
        body = expand(body, agent["plugin"]) if "${" in body else body

    model_name = None
    from .model_router import readable, remote_now

    connection = remote_now() if server is None else None
    follow_local = False
    vision = False
    if connection is not None:
        server, context_tokens = connection, None
    elif server is None:
        follow_local = True
        from core.inference import gpu_coordinator

        # Another agent's picture may have it out of the card right now.
        gpu_coordinator.wait_for_chat(cancel_event)
        try:
            from routes.inference import get_llama_cpp_backend

            backend = get_llama_cpp_backend()
            if not backend.is_loaded:
                return "Error: run_agent needs a GGUF model loaded in llama.cpp; none is loaded."
            server = (backend.base_url, backend._auth_headers)
            context_tokens = getattr(backend, "context_length", None)
            model_name = getattr(backend, "model_identifier", None)
            vision = bool(
                getattr(backend, "is_vision", False)
                and not getattr(backend, "_disable_vision", False)
            )
        except Exception as exc:
            return f"Error: run_agent needs a GGUF model running in llama.cpp ({exc})."
    else:
        context_tokens = None
    base_url, headers = server
    budget = context_budget_chars(context_tokens)
    if context_chars:
        budget = min(budget, max(MIN_CONTEXT_CHARS, context_chars))
    record.agent, record.model = agent["id"], readable(model_name)
    if connection is not None:
        record.model = connection[0].label
    record.context_length = context_tokens

    from core.inference.agent_tools import GLOB_TOOL, GREP_TOOL, READ_FILE_TOOL
    from core.inference.tools import ALL_TOOLS, _get_workdir

    workdir = _get_workdir(session_id)
    pool = [tool for tool in ALL_TOOLS if tool["function"]["name"] != RUN_AGENT]
    pool += [READ_FILE_TOOL, GREP_TOOL, GLOB_TOOL]
    tools = _agent_tools(agent, pool)
    given = agent_toolset.wanted(arguments.get("tools"))
    if given:
        # A str when a server went away since the plan was accepted.
        given = agent_toolset.assigned(given, agent_toolset.available(session_id))
        if isinstance(given, str):
            return given
    tools += [
        *agent_toolset.page_tool(agent, task, workdir),
        *agent_toolset.media_tools(agent, task, workdir),
        *agent_toolset.creative_tools(agent, workdir),
        *agent_toolset.engineering_tools(agent, task, workdir),
        *given,
    ]
    # Remote vision has not been negotiated by the role router; do not send project images there.
    if not vision:
        tools = [t for t in tools if t["function"]["name"] != "view_image"]
    visual_qc = agent["id"] in VISUAL_REVIEWERS
    if visual_qc:
        # The director supplies the relevant settings and measurements. A reviewer
        # should inspect the frames, not spend the visual budget exploring the project.
        tools = [t for t in tools if t["function"]["name"] == "view_image"]
    if visual_qc and not any(t["function"]["name"] == "view_image" for t in tools):
        record.status, record.detail = (
            "invalid",
            "visual QC needs an active vision model with image input enabled",
        )
        return "Error: " + record.detail
    guidance = agent_toolset.page_hint(tools)
    from . import model_router, project_facts, project_outline

    known = (
        "" if visual_qc else project_facts.for_agent(session_id, task, model_router.role_of(agent))
    )
    if agent["id"] == "explore":
        # It would spend its first rounds on finding this out.
        known = "\n\n".join(filter(None, (project_outline.outline(workdir), known)))
    messages: list[dict] = [
        {"role": "system", "content": _system_prompt(agent, body, workdir, tools)},
        {"role": "user", "content": "\n\n".join(filter(None, (known, task, guidance)))},
    ]
    from .plan_files import Guard

    guard = Guard()
    sampling = agent_sampling(model_name)
    writes = not agent.get("read_only") and any(
        tool["function"]["name"] in _WORK_TOOLS for tool in tools
    )
    rounds = MAX_WORK_ROUNDS if writes else MAX_ROUNDS
    seconds = MAX_WORK_SECONDS if writes else MAX_SECONDS
    if visual_qc:
        rounds, seconds = 12, 180
    me.agent, me.model = agent["id"], record.model
    try:
        reply = _rounds(
            agent,
            tools,
            messages,
            record,
            me,
            guard,
            base_url = base_url,
            headers = headers,
            sampling = sampling,
            context_tokens = context_tokens,
            budget = budget,
            rounds = rounds,
            seconds = seconds,
            session_id = session_id,
            cancel_event = cancel_event,
            disable_sandbox = disable_sandbox,
            website_policy = website_policy,
            follow_local = follow_local,
            vision = vision,
        )
    finally:
        generation_batch.over(record)
    if record.status == "completed":
        project_facts.keep_learned(session_id, record.report, me.plan_id)
    return reply


def _local_server(base_url: str, headers: Optional[dict]) -> tuple[str, Optional[dict]]:
    """Where the loaded llama-server answers now; the old address when none is loaded."""
    try:
        from routes.inference import get_llama_cpp_backend
        backend = get_llama_cpp_backend()
        if backend.is_loaded and backend.base_url and backend.base_url != base_url:
            return backend.base_url, backend._auth_headers
    except Exception:  # noqa: BLE001 - the turn says what is wrong
        pass
    return base_url, headers


def _rounds(
    agent: dict,
    tools: list[dict],
    messages: list[dict],
    record: AgentRecord,
    me: resources.AtWork,
    guard: Any,
    *,
    base_url: str,
    headers: Optional[dict],
    sampling: dict,
    context_tokens: Optional[int],
    budget: int,
    rounds: int,
    seconds: int,
    session_id: Optional[str],
    cancel_event,
    disable_sandbox: bool,
    website_policy: Optional[dict],
    follow_local: bool = False,
    vision: bool = False,
) -> str:
    """The agent's turns: the model answers, its calls run, until it reports or has to.
    ``follow_local``: the model is Ganjalf's loaded llama-server, which a tool call can unload and load
    back (a Creative Studio generation, M5): on another port, so each turn asks where it is now."""
    from core.inference.llama_tool_schema import llama_grammar_tools
    from core.inference.tools import _get_workdir, execute_tool

    workdir = _get_workdir(session_id)
    started = time.monotonic()
    steps: list[str] = []
    visual_qc = agent["id"] in VISUAL_REVIEWERS
    required = sheets_named(str(messages[1]["content"])) if visual_qc else set()
    waited = 0.0

    def ask(call, *args, **options):
        """One request to the model. On the chat's own model it is a round of the GPU's queue: a
        generation that unloads that model waits for it, and it waits for the generation."""
        nonlocal base_url, headers, waited
        if not follow_local:
            return call(base_url, headers, *args, **options)
        from core.inference import gpu_coordinator

        try:
            with gpu_coordinator.get().agent_round(
                cancelled = cancel_event.is_set if cancel_event is not None else None,
                waiting = lambda held: me.did(f"waiting for the GPU: {held}"),
            ) as seconds_waited:
                waited += seconds_waited
                me.did("thinking")
                base_url, headers = _local_server(base_url, headers)
                return call(base_url, headers, *args, **options)
        except gpu_coordinator.WaitedTooLong as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise _Stopped() from exc
            raise _ServerError(str(exc), again = False) from exc

    for round_number in range(rounds):
        if cancel_event is not None and cancel_event.is_set():
            return CANCELLED
        me.did("thinking")
        record.trimmed_results += trim_history(messages, budget)
        record.rounds = round_number + 1
        wire, viewed = _wire_messages(messages, vision)
        payload: dict = {
            "model": "ganjalf",
            "messages": wire,
            "max_tokens": turn_tokens(context_tokens),
            **sampling,
        }
        # Waiting for the GPU is not the agent's own time.
        out_of_time = time.monotonic() - started - waited > seconds
        # Once the model has seen all sheets, allow at most one optional batch of
        # larger frames, then reserve a bounded, tool-free turn for the verdict.
        # When time is short, go straight to the report with the current evidence.
        review_final = bool(
            required
            and required <= (record.viewed_images | viewed)
            and (
                required <= record.viewed_images
                or seconds - (time.monotonic() - started) <= 70
                or round_number >= rounds - 2
            )
        )
        circling = record.repeated_calls >= CIRCLING_CALLS and (
            round_number >= MAX_ROUNDS - 1 or record.repeated_in_a_row >= STUCK_CALLS
        )
        if (out_of_time or circling or round_number == rounds - 1) and not (
            review_final and not out_of_time
        ):
            # The QC task must not consume another unbounded turn after its budget.
            if visual_qc:
                _ended(record, "limit", "visual QC reached its review budget", "")
                return _report(agent, steps, "", "did not finish the visual review")
            # The last round (or the time limit): no more tools, the report now.
            try:
                content = ask(_ask_for_report, payload, messages, {}, cancel_event)
            except _Stopped:
                return CANCELLED
            if not content:
                content = _last_results(messages)
            limit = f"{seconds // 60} minutes" if out_of_time else f"{round_number + 1} rounds"
            _ended(record, "limit", f"it reached the {limit} limit", content)
            return _report(agent, steps, content, None, limit = limit)
        if review_final:
            payload["messages"] = [
                *wire,
                {
                    "role": "user",
                    "content": (
                        "Write now the JSON line the task asks for (VISUAL_QC, or the one it names), complete: "
                        "every rule or item, with its evidence or limitation where asked, followed by "
                        "RESULT: done. No further tool calls."
                    ),
                },
            ]
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif tools:
            payload["tools"] = llama_grammar_tools(tools)
            payload["tool_choice"] = "auto"
        # Ganjalf: thinking may not eat the whole turn, or the agent ends with nothing to say.
        payload["thinking_budget_tokens"] = (
            512 if visual_qc else int(agent.get("thinking") or SUBAGENT_THINKING_BUDGET)
        )
        if visual_qc:
            # Fourteen judged points in Italian were cut at 2048 and all of them were lost.
            payload["max_tokens"] = 3072
        if review_final:
            payload.pop("thinking_budget_tokens", None)
        try:
            if visual_qc:
                reply = ask(
                    _post,
                    payload,
                    timeout = max(1, min(120, seconds - (time.monotonic() - started))),
                    cancel_event = cancel_event,
                )
            else:
                reply = ask(_turn, payload, cancel_event)
        except _Stopped:
            return CANCELLED
        except Exception as exc:
            _ended(record, "error", f"the model call failed: {exc}", "")
            return _report(agent, steps, "", f"the model call failed: {exc}")
        record.viewed_images.update(viewed)
        record.add_usage(reply.get("usage"))
        calls = [call for call in reply["tool_calls"] if call["function"]["name"]]
        content = reply["content"]
        if review_final and calls:
            _ended(record, "invalid", "visual QC did not return its final verdict", "")
            return _report(agent, steps, "", record.detail)
        if not calls:
            if not content.strip() and not visual_qc:
                try:
                    content = ask(_ask_for_report, payload, messages, reply, cancel_event)
                except _Stopped:
                    return CANCELLED
            _ended(record, "completed" if content.strip() else "no_report", "", content)
            return _report(agent, steps, content, None)
        # Cut at the token limit: the last call is incomplete even where what came still parses.
        cut = len(calls) - 1 if reply.get("finish_reason") == "length" else None
        messages.append({"role": "assistant", "content": content, "tool_calls": calls})
        for index, call in enumerate(calls):
            function = call.get("function") or {}
            name = str(function.get("name") or "")
            raw = function.get("arguments")
            call_args = None if index == cut else _call_arguments(raw)
            if call_args is None:
                # llama-server reads every earlier call again and refuses the whole conversation
                # when one does not parse, so a broken one may not stay in it.
                calls[index] = {**call, "function": {**function, "arguments": _unreadable(raw)}}
            allowed = {tool["function"]["name"] for tool in tools}
            generation_batch.announce(record, calls, index)
            call_started = time.monotonic()
            me.did(name)
            if name not in allowed:
                result = f"Error: {name or 'that tool'} is not one of your tools ({', '.join(sorted(allowed))})."
            elif index == cut:
                result = cut_off_message(payload["max_tokens"], raw)
            elif call_args is None:
                result = "Error: the arguments were not valid JSON; call again with a JSON object."
            elif (refusal := guard.refuse(name, call_args, workdir)) is not None:
                result = refusal
            elif (refusal := agent_toolset.refuse_for_reader(agent, name, call_args)) is not None:
                result = refusal
            elif (refusal := agent_toolset.refuse(name, call_args, allowed)) is not None:
                result = refusal
            else:
                result = execute_tool(
                    name,
                    call_args,
                    cancel_event = cancel_event,
                    session_id = session_id,
                    disable_sandbox = disable_sandbox,
                    website_policy = website_policy,
                )
            steps.append(name)
            from core.inference.mcp_images import split_images

            plain, pictures = split_images(result) if isinstance(result, str) else (str(result), [])
            # Never include an encoded frame in the stored trace or model's text result.
            _record_call(record, name, raw, plain, time.monotonic() - call_started)
            if cancel_event is not None and cancel_event.is_set():
                return CANCELLED
            text = _clip_result(plain)
            if pictures and not (vision and name == "view_image"):
                text += "\n(image not available to this agent)"
            if record.repeated_in_a_row == STUCK_CALLS - 1:
                text += (
                    "\n\n[You have had this very answer to this very call before. Calling it again "
                    "changes nothing: try another way, or report what stops you.]"
                )
            image_result = {}
            if vision and workdir and name == "view_image" and call_args and len(pictures) == 1:
                path = os.path.realpath(os.path.join(workdir, str(call_args.get("path"))))
                relative = os.path.relpath(path, workdir).replace(os.sep, "/")
                image_result = {"_agent_image": (relative, pictures)}
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(call.get("id") or f"call_{round_number}_{index}"),
                    "content": text,
                    **image_result,
                }
            )
        from core.inference.mcp_images import MAX_TOTAL_MODEL_IMAGES

        image_indices = [i for i, message in enumerate(messages) if message.get("_agent_image")]
        for stale in image_indices[:-MAX_TOTAL_MODEL_IMAGES]:
            messages[stale].pop("_agent_image", None)
        left = rounds - round_number - 2  # rounds that may still call tools
        if 0 <= left <= WRAP_UP_ROUNDS - 1 and messages[-1].get("role") == "tool":
            messages[-1] = {**messages[-1], "content": messages[-1]["content"] + wrap_up_note(left)}
    _ended(record, "limit", f"it reached the {rounds} rounds limit", "")
    return _report(agent, steps, _last_results(messages), None, limit = f"{rounds} rounds")


def _call_arguments(raw: Any) -> Optional[dict]:
    """A call's arguments; None when they are not a JSON object."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except ValueError:
            return None
    return raw if isinstance(raw, dict) else {} if raw is None else None


def _unreadable(raw: Any) -> str:
    from core.inference.tool_loop_controller import _unreadable_arguments_summary
    return json.dumps(_unreadable_arguments_summary(str(raw or "")))


def cut_off_message(tokens: int, raw: Any) -> str:
    return (
        f"Error: not run. Your reply reached its limit of {tokens} tokens inside this call, after "
        f"{len(str(raw or ''))} characters of arguments. Write less in one call: create the file "
        "with its first part, then add the rest with edit_file, a part at a time."
    )


def find_agent(wanted: str, agents: list[dict]) -> Optional[dict]:
    return next(
        (
            item
            for item in agents
            if wanted in (item["id"], item["name"], item["id"].replace(":", "-"))
        ),
        None,
    )


def _ended(record: AgentRecord, status: str, detail: str, report: str) -> None:
    record.status, record.detail, record.report = status, detail, (report or "").strip()


def _record_call(record: AgentRecord, name: str, raw: Any, result: Any, seconds: float) -> None:
    from core.inference.tool_loop_controller import is_tool_error
    from .project_checks import TEST_RE, failures_in

    text = result if isinstance(result, str) else str(result)
    record.calls.append(
        {
            "name": name,
            "arguments": raw if isinstance(raw, str) else json.dumps(raw, default = str),
            "result": text[:2000],
            # A check's verdict is at the end of its output.
            "result_tail": text[-2000:],
            # A command the terminal refused did nothing.
            "ok": not is_tool_error(text) and not text.startswith("Blocked"),
            "seconds": round(seconds, 3),
            # From the whole output: the names of the failing tests can be in the part that is cut.
            "failures": failures_in(text)
            if name == "terminal" and TEST_RE.search(str(raw))
            else [],
        }
    )


def wrap_up_note(left: int) -> str:
    if left <= 0:
        return "\n\n[No tool calls left: your next reply is your report.]"
    rounds = "round" if left == 1 else "rounds"
    return (
        f"\n\n[{left} more {rounds} with tools, then you must report: finish what you are "
        "checking, do not start anything new.]"
    )


def agent_sampling(model_name: Optional[str]) -> dict:
    """The loaded model's recommended sampling (Qwen3-Coder-Next wants 1.0/0.95/40), in
    llama-server's names; the old fixed values when nothing is known."""
    if not model_name:
        return dict(_SAMPLING_DEFAULTS)
    try:
        from utils.inference.inference_config import (
            SAMPLING_FIELD_NAMES,
            resolve_effective_sampling,
        )
        effective = resolve_effective_sampling(
            model_name, {field: None for field in SAMPLING_FIELD_NAMES}, agentic = True
        )
    except Exception:  # noqa: BLE001 - a lookup problem keeps the old values
        return dict(_SAMPLING_DEFAULTS)
    out = {}
    for field, value in effective.items():
        if value is None:
            continue
        if field == "repetition_penalty":
            if float(value) != 1.0:
                out["repeat_penalty"] = value
            continue
        out[field] = value
    return out or dict(_SAMPLING_DEFAULTS)


def _last_results(messages: list[dict], keep: int = 2) -> str:
    """No report at all: the last results it saw stand in, so the work is not lost."""
    results = [str(m.get("content") or "") for m in messages if m.get("role") == "tool"][-keep:]
    if not results:
        return ""
    joined = "\n\n---\n\n".join(results)
    return "(No report; the last results it saw:)\n" + joined[-MAX_REPORT_CHARS // 2 :]


REPORT_NOW = (
    "Stop here and write your report now, as plain text with no tool calls: what you found "
    "(file paths and line numbers), what you checked, and what is still unknown. If your task asked "
    "for a last line in a certain form, end with it."
)


def _ask_for_report(base_url, headers, payload, messages, reply, cancel_event) -> str:
    """An agent that stopped without a word (its thinking used the turn) gets one pass, with no
    tools and no thinking, to say what it found; failing that, the end of its thought stands in."""
    asked = {key: value for key, value in payload.items() if key not in ("tools", "tool_choice")}
    asked.pop("thinking_budget_tokens", None)
    asked["chat_template_kwargs"] = {"enable_thinking": False}
    asked["messages"] = [*payload["messages"], {"role": "user", "content": REPORT_NOW}]
    try:
        again = _post(base_url, headers, asked, timeout = 300, cancel_event = cancel_event)
        text = again["content"].strip()
    except _Stopped:
        raise
    except Exception:  # noqa: BLE001 -- the fallback below still gives the caller something
        text = ""
    if text:
        return text
    thought = (reply.get("reasoning") or "").strip()
    if thought:
        return "(No report; the end of its reasoning:)\n" + thought[-MAX_REPORT_CHARS // 2 :]
    return ""


def requested_tasks(arguments: Any) -> list[dict]:
    """The (agent, task) pairs a run_agent call asks for, from `tasks` or from agent/task."""
    if not isinstance(arguments, dict):
        return []
    tasks = arguments.get("tasks")
    if isinstance(tasks, str):
        try:
            tasks = json.loads(tasks)
        except ValueError:
            tasks = None
    if "tasks" in arguments:
        # Never silently drop a malformed member and run only part of a requested batch.
        if not isinstance(tasks, list) or not tasks or any(not isinstance(t, dict) for t in tasks):
            return []
        supplied = tasks
    else:
        supplied = [arguments]
    if any(
        not isinstance(t.get(key), str) or not t[key].strip()
        for t in supplied
        for key in ("agent", "task")
    ):
        return []
    return [
        {
            "agent": t["agent"].strip(),
            "task": t["task"].strip(),
            **({"tools": t["tools"]} if t.get("tools") else {}),
        }
        for t in supplied
    ]


def run_agents(
    arguments: Any,
    *,
    session_id: Optional[str],
    cancel_event = None,
    **kwargs,
) -> str:
    """run_agent as the tool sees it: one agent, several in parallel, or either in the background."""
    tasks = requested_tasks(arguments)
    if not tasks:
        return (
            'Error: run_agent needs a non-empty "agent" and "task" for every task. '
            'Send {"agent": "...", "task": "..."} or {"tasks": [{"agent": "...", "task": "..."}]}. '
            "Nothing was started."
        )
    if len(tasks) > MAX_PARALLEL:
        return f"Error: at most {MAX_PARALLEL} tasks at once; group the rest or run them after."
    background = isinstance(arguments, dict) and arguments.get("run_in_background") is True

    def run_all(cancel, append = None) -> tuple[str, str]:
        def one(task: dict) -> tuple[str, str]:
            record = AgentRecord()
            report = run_agent(
                task, session_id = session_id, cancel_event = cancel, **{**kwargs, "record": record}
            )
            _subagent_stop(session_id, task, report)
            # The record describes how the run ended, not merely whether it returned text.
            status = record.status or (
                "error" if report.lstrip().startswith("Error:") else "completed"
            )
            if append is not None and len(tasks) > 1:
                append(f"[{task['agent']} {status}]\n")
            return report, status

        if len(tasks) == 1:
            reports = [one(tasks[0])]
            text = reports[0][0]
        else:
            import concurrent.futures
            import contextvars

            with concurrent.futures.ThreadPoolExecutor(
                max_workers = len(tasks), thread_name_prefix = "ganjalf-agents"
            ) as pool:
                futures = [pool.submit(contextvars.copy_context().run, one, task) for task in tasks]
                reports = [future.result() for future in futures]
            text = "\n\n".join(
                f"## {index}. {task['agent']}: {task['task'][:80]}\n{report}"
                for index, (task, (report, _status)) in enumerate(zip(tasks, reports), start = 1)
            )
        incomplete = [
            f"{task['agent']} ({status})"
            for task, (_report, status) in zip(tasks, reports)
            if status != "completed"
        ]
        if not incomplete:
            return text, ""
        if all(status == "cancelled" for _, status in reports):
            return text, "Execution cancelled: all requested agents were cancelled."
        return text, "Error: sub-agent work incomplete: " + ", ".join(incomplete)

    if not background:
        report, outcome = run_all(cancel_event)
        return f"{outcome}\n\n{report}" if outcome else report

    from core.inference import background_jobs

    label = "agent " + ", ".join(task["agent"] for task in tasks) + ": " + tasks[0]["task"][:60]

    def _job(job_cancel, append, _timeout) -> str:
        report, outcome = run_all(job_cancel, append)
        append(report + "\n")
        return outcome

    return background_jobs.start(label, session_id, _job)


def _subagent_stop(session_id: Optional[str], task: dict, report: str) -> None:
    """Plugins' SubagentStop hooks see each finished agent (core/plugins/hooks.py)."""
    try:
        from . import hooks
        hooks.subagent_stop(session_id, task.get("agent") or "", report)
    except Exception:  # noqa: BLE001 -- a hook must never break the agent's report
        pass


def _report(
    agent: dict,
    steps: list[str],
    text: str,
    problem: Optional[str],
    limit: Optional[str] = None,
) -> str:
    used = f"{len(steps)} tool call{'s' if len(steps) != 1 else ''}"
    if limit:
        used += f"; it reached the {limit} limit, so the report may be partial"
    head = (
        f"Agent {agent['id']} finished ({used})."
        if not problem
        else f"Agent {agent['id']} {problem} ({used})."
    )
    text = (text or "").strip()
    if len(text) > MAX_REPORT_CHARS:
        text = text[:MAX_REPORT_CHARS] + "\n... (cut)"
    if not text:
        return head + (
            " It gave no report; do the task yourself or ask it again more narrowly."
            if not problem
            else ""
        )
    return f"{head}\n\nIts report:\n{text}"
