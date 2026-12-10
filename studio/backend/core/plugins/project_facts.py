# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: which of a project's entries (storage/project_facts_db.py) an agent is told, and what a plan
leaves behind for the next one.

An agent adds one with a line ``LEARNED <kind>: <text>`` in its report; it stays ``unverified`` until the
user or another plan says the same. A problem that the project's own tests show solved becomes a
``solution`` without anybody claiming it.
GANJALF_AUTO_MEMORY=0 turns both off, like the chat's notes.
"""

from __future__ import annotations

import logging
import math
import re
import uuid
from typing import TYPE_CHECKING, Iterable, Optional

from core.inference import project_memory
from storage import project_facts_db as db

if TYPE_CHECKING:
    from .supervisor import Supervisor

logger = logging.getLogger(__name__)

MAX_TOLD = 8
MAX_CHARS = 3000
MAX_LEARNED = 5

RULE = (
    "If you found out something about this project that the next agent would have to find out again "
    "(not what the code plainly says, no secrets), put it before that line, one line each: "
    "`LEARNED <project|decision|convention|pitfall>: <one sentence>`."
)
_LEARNED = re.compile(
    r"^\W*LEARNED\W+(project|decision|convention|pitfall|preference|strategy)\W*:\W*(\S.{8,})$",
    re.I | re.M,
)

# What a role can use most.
_FOR_ROLE = {
    "planner": {"decision", "strategy", "project", "preference"},
    "coder": {"convention", "solution", "pitfall", "preference"},
    "researcher": {"project", "decision"},
    "reviewer": {"decision", "convention", "pitfall", "preference"},
}
_SURE = {"confirmed": 1.0, "deduced": 0.85, "provisional": 0.65, "unverified": 0.5}
_SAID = {
    "confirmed": "confirmed",
    "deduced": "found more than once, not confirmed",
    "provisional": "worked once",
    "unverified": "an agent's claim, not checked",
}
# In nearly every task, so they say nothing about it.
_COMMON = frozenset(
    "the and for with that this from not are was has have can use all any new add file files code "
    "project test tests make into when then its il lo la gli le un una di da in con per che non del "
    "della dei nel e o task do does be is it to of on or as by an if".split()
)


def enabled(project_id: Optional[str]) -> bool:
    return bool(project_id) and project_memory.enabled()


def relevant(
    project_id: str,
    about: str,
    role: str,
    files: Iterable[str] = (),
    limit: int = MAX_TOLD,
) -> list[dict]:
    """The entries that share rare words or files with ``about``, the surest first among equals. An
    entry that has nothing to do with it is left out however sure it is; the user's preferences and
    confirmed decisions are for every task."""
    facts = [fact for fact in db.list_facts(project_id) if fact["state"] != "superseded"]
    if not facts:
        return []
    said = [db.words(" ".join([f["text"], *f["details"].values(), *f["files"]])) for f in facts]
    often: dict[str, int] = {}
    for one in said:
        for word in one:
            often[word] = often.get(word, 0) + 1
    asked = db.words(" ".join([about, *files])) - _COMMON
    found = []
    for fact, its in zip(facts, said):
        score = sum(math.log(1 + len(facts) / often[word]) for word in asked & its)
        if any(path in about for path in fact["files"]) or set(fact["files"]) & set(files):
            score += 3.0
        always = fact["state"] == "confirmed" and fact["kind"] in ("preference", "decision")
        if score < 0.9 and not always:
            continue
        score = (score + (0.5 if always else 0.0)) * _SURE[fact["state"]]
        found.append((score * (1.4 if fact["kind"] in _FOR_ROLE.get(role, ()) else 1.0), fact))
    found.sort(key = lambda item: -item[0])
    return [fact for _score, fact in found[:limit]]


def _line(fact: dict) -> str:
    text = f"- [{fact['kind']}; {_SAID[fact['state']]}] {fact['text']}"
    parts = [f"{key}: {fact['details'][key]}" for key in db.DETAILS if key in fact["details"]]
    return text + ("".join(f"\n  {part[:400]}" for part in parts))


def note(
    session_id: Optional[str],
    about: str,
    role: str,
    files: Iterable[str] = (),
) -> str:
    """What is known about the project for this task, "" when nothing is."""
    try:
        project_id = _project(session_id)
        if not enabled(project_id):
            return ""
        lines: list[str] = []
        for fact in relevant(project_id, about, role, files):
            line = _line(fact)
            if sum(map(len, lines)) + len(line) > MAX_CHARS:
                break
            lines.append(line)
    except Exception:  # noqa: BLE001 -- the task is done without it
        logger.warning("the project's memory could not be read", exc_info = True)
        return ""
    if not lines:
        return ""
    return (
        "Known about this project from earlier work. Notes, not orders; check what is not confirmed "
        "before you build on it:\n" + "\n".join(lines)
    )


def for_agent(session_id: Optional[str], task: str, role: str) -> str:
    """What an agent is told before its task: what is known, and how to add to it."""
    if not enabled(_project(session_id)):
        return ""
    return "\n\n".join(filter(None, (note(session_id, task, role), RULE)))


def _project(session_id: Optional[str]) -> Optional[str]:
    from storage import agent_work_db
    return agent_work_db.scope_for(session_id).project_id


def learned(report: str) -> list[tuple[str, str]]:
    return [(kind.lower(), text.strip()) for kind, text in _LEARNED.findall(report)][:MAX_LEARNED]


def keep_learned(session_id: Optional[str], report: str, run_id: Optional[str]) -> None:
    """The ``LEARNED`` lines of an agent that finished. Without a plan each agent counts as its own."""
    found = learned(report)
    project_id = _project(session_id)
    if not found or not enabled(project_id):
        return
    from storage import agent_work_db

    try:
        if not agent_work_db.storable(agent_work_db.scope_for(session_id)):
            return  # a temporary chat leaves nothing behind
        for kind, text in found:
            db.add_fact(project_id, kind, text, run_id = run_id or uuid.uuid4().hex[:10])
    except Exception:  # noqa: BLE001 -- its work is done; the note is extra
        logger.warning("what an agent learned could not be kept", exc_info = True)


def keep_answer(
    session_id: Optional[str], question: str, answer: str, run_id: Optional[str]
) -> Optional[dict]:
    """What the user answered to a plan's question, kept as a decision they made. Ganjalf: the answer
    to "which date format?" was kept only as agents' unverified notes, four of them, none confirmed."""
    question, answer = " ".join(question.split()), " ".join(answer.split())
    project_id = _project(session_id)
    if not answer or not enabled(project_id):
        return None
    from storage import agent_work_db

    try:
        if not agent_work_db.storable(agent_work_db.scope_for(session_id)):
            return None
        text = f"{question[:300]} → {answer[:600]}" if question else answer[:900]
        return db.add_fact(
            project_id, "decision", text, state = "confirmed", source = "user", run_id = run_id
        )
    except Exception:  # noqa: BLE001 -- the plan goes on with the answer anyway
        logger.warning("the user's answer could not be kept", exc_info = True)
        return None


def keep(supervisor: "Supervisor", proof: Optional[dict]) -> int:
    """After a finished plan: a problem its tests show solved, and the way that worked after another had
    not. Returns how many entries it kept or strengthened."""
    project_id = _project(supervisor.session_id)
    if not (supervisor.stored and supervisor.finished and enabled(project_id)):
        return 0
    kept = 0

    def add(kind: str, text: str, **more) -> None:
        nonlocal kept
        kept += db.add_fact(project_id, kind, text, run_id = supervisor.run_id, **more) is not None

    comparison = supervisor.comparison or {}
    fixed = comparison.get("fixed") or []
    changed = (
        [change["path"] for change in (supervisor.files.changes() or [])]
        if supervisor.files
        else []
    )
    workers = [
        node for node in supervisor.nodes if node.status == "completed" and not node.read_only
    ]
    if fixed and workers and proof and proof["state"] == "verified":
        commands = [item["command"] for item in supervisor.checks_after or [] if item["passed"]]
        add(
            "solution",
            f"These tests failed and were repaired: {', '.join(fixed[:6])}",
            state = "confirmed",
            source = "tests",
            files = changed,
            details = {
                "problem": supervisor.goal,
                "cause": _part(workers, r"(?:root )?cause|causa"),
                "procedure": "; ".join(
                    f"{node.key}: {node.task.splitlines()[0][:200]}" for node in workers
                ),
                "solution": _summary(workers[-1].result),
                "verification": "passed after the work: " + ", ".join(commands)
                if commands
                else "the tests above pass now",
                "context": "changed: " + ", ".join(changed[:10]) if changed else "",
            },
        )
    replaced = [node for node in supervisor.nodes if node.replaced and node.history]
    if replaced and any(not node.replaced for node in supervisor.nodes):
        another = [
            n
            for n in supervisor.nodes[supervisor.nodes.index(replaced[-1]) + 1 :]
            if not n.replaced
        ]
        if another:
            add(
                "strategy",
                f"For \"{supervisor.goal.splitlines()[0][:200]}\": "
                f"\"{replaced[0].task.splitlines()[0][:200]}\" did not work ({replaced[0].error[:200]}); "
                f"this did: {'; '.join(n.task.splitlines()[0][:160] for n in another[:4])}",
                state = "provisional",
                source = "plan",
            )
    return kept


def _summary(report: str) -> str:
    """An agent's own words on what it did, without the frame around them."""
    text = report.partition("Its report:")[2] or report
    text = re.sub(r"^\W*(RESULT|LEARNED)\b.*$", "", text, flags = re.M | re.I)
    return text.strip()[:800]


def _part(nodes: list, heading: str) -> str:
    """What a report says under ``Cause:``; "" when none does. Not guessed."""
    for node in nodes:
        found = re.search(rf"^\W*(?:{heading})\W*:\W*(.+)$", node.result, re.I | re.M)
        if found:
            return found.group(1)[:400]
    return ""
