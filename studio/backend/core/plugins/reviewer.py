# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the independent review at the end of a supervisor plan (core/plugins/supervisor.py).

The reviewer is a sub-agent with a conversation of its own. It is not given the developer's report,
only the request and the evidence: which files really changed (found on disk, not taken from a
report), the git diff, the project. Its findings are then put into a fixed form, and the verdict is
checked against what it did:

* a test counts as passed only when the reviewer's own command ran it and ended with exit code 0;
* a failing check or a serious finding is never approved, whatever the model wrote;
* without a readable verdict there is none: the work counts as not reviewed, not as approved.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Optional

from . import agents as agents_module
from .agents import AgentRecord

logger = logging.getLogger(__name__)

APPROVED = "APPROVED"
APPROVED_WITH_WARNINGS = "APPROVED_WITH_WARNINGS"
REJECTED = "REJECTED"
VERDICTS = (APPROVED, APPROVED_WITH_WARNINGS, REJECTED)
SEVERITIES = ("critical", "high", "medium", "low")
SERIOUS = ("critical", "high")
DEFAULT_CYCLES = 2
MAX_CYCLES = 5
MAX_DIFF_CHARS = 12_000
MAX_LISTED_FILES = 60
MAX_FINDINGS = 20
AGENT_ID = "reviewer"

_CODE_EXTS = frozenset(
    ".py .js .mjs .cjs .ts .jsx .tsx .vue .svelte .c .h .cc .cpp .hpp .cs .go .rs .java .kt .swift "
    ".php .rb .lua .sh .sql .scala .dart .zig .jl .r".split()
)
_TEST_RE = re.compile(
    r"\b(?:pytest|py\.test|unittest|tox|nox|vitest|jest|mocha|playwright\s+test|rspec|phpunit|ctest"
    r"|(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:test|t)\b|node\s+--test|deno\s+test"
    r"|(?:cargo|go|dotnet|swift|zig|mix|sbt)\s+(?:build\s+)?test|gradlew?\s+\S*test|mvn\s+\S*test"
    r"|make\s+(?:test|check))",
    re.IGNORECASE,
)
_EXIT_RE = re.compile(r"\s*Exit code (-?\d+)")
# Not found, not executable; pytest's usage error and "no tests collected".
_DID_NOT_RUN = {126, 127}
_PYTEST_DID_NOT_RUN = {4, 5}


def max_cycles() -> int:
    """GANJALF_REVIEW_CYCLES: how often a rejected result is fixed and reviewed again (default 2, 0 to 5)."""
    try:
        return max(
            0, min(MAX_CYCLES, int(os.environ.get("GANJALF_REVIEW_CYCLES") or DEFAULT_CYCLES))
        )
    except ValueError:
        return DEFAULT_CYCLES


# --- what changed --------------------------------------------------------------------------------


def snapshot(workdir: str) -> dict[str, tuple[int, int]]:
    """Every project file with its size and time (dependencies and build output left out)."""
    from core.inference.agent_tools import _walk

    found: dict[str, tuple[int, int]] = {}
    for path in _walk(workdir, include_skipped = False):
        try:
            info = os.lstat(path)
        except OSError:
            continue
        found[os.path.relpath(path, workdir).replace(os.sep, "/")] = (
            info.st_size,
            info.st_mtime_ns,
        )
    return found


def changed_files(before: Optional[dict], after: dict) -> dict[str, list[str]]:
    """Created, modified and deleted paths; everything empty without a ``before`` (a resumed plan)."""
    if before is None:
        return {"created": [], "modified": [], "deleted": []}
    return {
        "created": sorted(after.keys() - before.keys()),
        "modified": sorted(
            path for path in after.keys() & before.keys() if after[path] != before[path]
        ),
        "deleted": sorted(before.keys() - after.keys()),
    }


def git_diff(run_tool: Callable[[str, dict], str]) -> str:
    """The uncommitted diff, through the sandboxed terminal: a repository's own settings can name
    programs for git to run. "" when this is not a repository or git is not there."""
    # Against HEAD, so changes the user had not committed before the plan show up too; the
    # list of files that changed during the plan tells them apart.
    command = (
        "git --no-pager -c core.fsmonitor=false diff --no-ext-diff --no-textconv --no-color HEAD"
        " && git ls-files --others --exclude-standard"
    )
    try:
        text = run_tool("terminal", {"command": command})
    except Exception:  # noqa: BLE001 -- the review goes on from the files
        logger.debug("git diff for the review failed", exc_info = True)
        return ""
    from core.inference.tool_loop_controller import is_tool_error

    text = agents_module._strip_images(text)
    return "" if is_tool_error(text) or text.startswith(("Blocked", "Execution")) else text


# --- what the reviewer really ran ----------------------------------------------------------------


def _exit_is_hidden(command: str) -> bool:
    """`pytest | tail`, `pytest || true`, `pytest; echo x`: the exit code is another command's."""
    match = None
    for match in _TEST_RE.finditer(command):
        pass
    rest = command[match.end() :] if match else command
    rest = re.sub(r"'[^']*'|\"[^\"]*\"|\d?>&\d|&>", " ", rest)
    if "pipefail" in command:
        rest = re.sub(r"\|(?!\|)", " ", rest)
    return bool(re.search(r"\||;|\n\s*\S|(?<!&)&(?!&)", rest))


# `pytest; echo "EXIT=$?"`: how models like to see an exit code.
_ECHOED_RE = re.compile(
    r"^[^|;&\n]*[;\n]\s*echo\s+(?:\"([^\"$`\\]*)\$\?([^\"$`\\]*)\"|([\w=:.-]*)\$\?)\s*(?:$|[;\n]|&&)"
)


def _echoed_exit(command: str, output: str) -> Optional[int]:
    """The test's own exit code where the command prints it right after; None when that cannot be
    told from the output."""
    match = None
    for match in _TEST_RE.finditer(command):
        pass
    if match is None:
        return None
    rest = re.sub(r"\d?>&\d", " ", command[match.end() :])
    echo = _ECHOED_RE.match(rest)
    if echo is None:
        return None
    before, after = (echo.group(1) or echo.group(3) or "").strip(), (echo.group(2) or "").strip()
    printed = re.findall(
        rf"^\s*{re.escape(before)}\s*(\d+)\s*{re.escape(after)}\s*$", output, re.MULTILINE
    )
    if not before and not (echo.end() == len(rest) and re.search(r"(?:^|\n)\s*\d+\s*$", output)):
        return None  # a bare number only as the last thing printed
    return int(printed[0]) if len(printed) == 1 else None


def tests_run(record: AgentRecord) -> list[dict]:
    """Each test command the reviewer ran, its last run counting: passed True, False, or None when
    the command did not run any test or its exit code cannot tell."""
    from core.inference.background_jobs import outcome_of

    found: dict[str, dict] = {}
    for call in record.calls:
        if call["name"] != "terminal":
            continue
        try:
            command = str(json.loads(call["arguments"]).get("command") or "")
        except (ValueError, AttributeError):
            continue
        if not _TEST_RE.search(command):
            continue
        result = call["result"]
        match = _EXIT_RE.match(result)
        code = int(match.group(1)) if match else 0
        echoed = _echoed_exit(command, call["result_tail"])
        code = code if echoed is None else echoed
        ran = not result.lstrip().startswith(
            ("Blocked", "Execution", "Error", "Not run", "Started")
        )
        # The terminal says so after the output, so a suite that hung after "12 passed" starts well.
        ran = ran and outcome_of(call["result_tail"])[0] not in ("timed_out", "cancelled")
        if code in _DID_NOT_RUN or ("pytest" in command and code in _PYTEST_DID_NOT_RUN):
            ran = False
        passed: Optional[bool] = None
        if ran and code != 0:
            passed = False
        elif ran and (echoed is not None or not _exit_is_hidden(command)):
            passed = True
        found.pop(command, None)
        found[command] = {
            "command": command[:300],
            "exitCode": code if ran else None,
            "passed": passed,
            "output": call["result_tail"][-600:],
        }
    return list(found.values())


# --- the verdict ---------------------------------------------------------------------------------

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"enum": list(VERDICTS)},
        "summary": {"type": "string"},
        "findings": {
            "type": "array",
            "maxItems": MAX_FINDINGS,
            "items": {
                "type": "object",
                "properties": {
                    "severity": {"enum": list(SEVERITIES)},
                    "file": {"type": "string"},
                    "line": {"type": "integer"},
                    "explanation": {"type": "string"},
                    "evidence": {"type": "string"},
                    "suggestion": {"type": "string"},
                },
                "required": ["severity", "file", "line", "explanation", "evidence", "suggestion"],
            },
        },
        "missing_tests": {"type": "array", "items": {"type": "string"}},
        "unmet_requirements": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["verdict", "summary", "findings", "missing_tests", "unmet_requirements"],
}


def _texts(value: Any) -> list[str]:
    return (
        [str(v).strip()[:500] for v in value if str(v).strip()][:20]
        if isinstance(value, list)
        else []
    )


# What models write for a finding that is not about one file.
_NO_FILE = frozenset({"none", "n/a", "na", "null", "general", "-", "."})


def _finding(raw: Any, workdir: str) -> Optional[dict]:
    if not isinstance(raw, dict) or not str(raw.get("explanation") or "").strip():
        return None
    severity = str(raw.get("severity") or "").lower()
    file = str(raw.get("file") or "").strip().replace("\\", "/")
    if file.isdigit() or file.lower() in _NO_FILE:
        file = ""
    line = raw.get("line") if isinstance(raw.get("line"), int) and raw.get("line") > 0 else None
    return {
        "severity": severity if severity in SEVERITIES else "medium",
        "file": file or None,
        "line": line,
        # False: the file or the line is not there, so read the finding with that in mind.
        "locationExists": _location_exists(workdir, file, line),
        "explanation": str(raw["explanation"]).strip()[:1500],
        "evidence": str(raw.get("evidence") or "").strip()[:1500],
        "suggestion": str(raw.get("suggestion") or "").strip()[:1500],
    }


def _location_exists(workdir: str, file: str, line: Optional[int]) -> bool:
    if not file:
        return False
    root = os.path.realpath(workdir)
    path = os.path.realpath(os.path.join(root, file))
    if not (path == root or path.startswith(root + os.sep)) or not os.path.isfile(path):
        return False
    if line is None:
        return True
    try:
        with open(path, "rb") as handle:
            return any(number >= line for number, _ in enumerate(handle, start = 1))
    except OSError:
        return False


def settle(raw: Any, record: AgentRecord, workdir: str, changed: dict[str, list[str]]) -> dict:
    """The review in its fixed form, the verdict held to the evidence. ``verdict`` is None when the
    reviewer gave none."""
    tests = tests_run(record)
    raw = raw if isinstance(raw, dict) else {}
    claimed = str(raw.get("verdict") or "").upper().replace(" ", "_")
    items = raw.get("findings") if isinstance(raw.get("findings"), list) else []
    findings = [f for f in (_finding(item, workdir) for item in items[:MAX_FINDINGS]) if f]
    unmet = _texts(raw.get("unmet_requirements"))
    missing = _texts(raw.get("missing_tests"))
    failing = [test for test in tests if test["passed"] is False]
    passing = [test for test in tests if test["passed"]]
    touched = changed["created"] + changed["modified"] + changed["deleted"]
    code_changed = any(os.path.splitext(path)[1].lower() in _CODE_EXTS for path in touched)
    notes: list[str] = []
    verdict: Optional[str] = claimed if claimed in VERDICTS else None
    if verdict is None:
        notes.append("The reviewer gave no readable verdict: this work was not reviewed.")
    else:
        if failing and verdict != REJECTED:
            notes.append(f"Not approved: {failing[0]['command']} failed in the review.")
            verdict = REJECTED
        if verdict != REJECTED and (unmet or any(f["severity"] in SERIOUS for f in findings)):
            notes.append(
                "Not approved: the review itself lists serious findings or unmet requirements."
            )
            verdict = REJECTED
        if code_changed and not passing and not failing:
            notes.append(
                "No test was run to its end with success, so nothing shows that the code works."
            )
            if verdict == APPROVED:
                verdict = APPROVED_WITH_WARNINGS
        if verdict == APPROVED and (findings or missing):
            verdict = APPROVED_WITH_WARNINGS
    return {
        "verdict": verdict,
        "claimedVerdict": claimed or None,
        "summary": str(raw.get("summary") or "").strip()[:2000],
        "findings": findings,
        "missingTests": missing,
        "unmetRequirements": unmet,
        "tests": tests,
        "notes": notes,
        "changed": {key: paths[:MAX_LISTED_FILES] for key, paths in changed.items()},
        "reviewerStatus": record.status,
    }


# --- one review ----------------------------------------------------------------------------------


def review_task(
    goal: str, requirements: list[str], changed: dict[str, list[str]], diff: str
) -> str:
    """What the reviewer is given: the request and the evidence, not the developer's account."""
    parts = [f"Review the work done for this request:\n{goal}"]
    if requirements:
        parts.append("It was split into:\n" + "\n".join(f"- {text[:600]}" for text in requirements))
    listed = [
        f"{label}: {', '.join(paths[:MAX_LISTED_FILES])}"
        + (" ..." if len(paths) > MAX_LISTED_FILES else "")
        for label, paths in changed.items()
        if paths
    ]
    if listed:
        parts.append("Files that changed on disk during the work:\n" + "\n".join(listed))
    if diff.strip():
        cut = (
            diff
            if len(diff) <= MAX_DIFF_CHARS
            else diff[:MAX_DIFF_CHARS] + "\n... (cut: read the files)"
        )
        parts.append(
            f"Uncommitted git diff (new files are listed at its end):\n```diff\n{cut}\n```"
        )
    parts.append(
        "Read the changed code and what uses it, find the project's tests and run the ones that "
        "concern it (the test command alone in its call: no pipe, no `|| true`, nothing after it). "
        "Then report: the verdict "
        "(APPROVED, APPROVED_WITH_WARNINGS or REJECTED); each problem with its severity (critical, "
        "high, medium, low), file and line, why it is one, the evidence and a fix; tests that are "
        "missing; requirements that are not met."
    )
    return "\n\n".join(parts)


def review(
    goal: str,
    requirements: list[str],
    *,
    workdir: str,
    before: Optional[dict],
    run_one: Callable[..., str],
    run_tool: Callable[[str, dict], str],
    to_json: Callable[[str, dict], Optional[dict]],
    on_start: Optional[Callable[[dict[str, list[str]]], None]] = None,
) -> dict:
    """One independent review of the project folder. ``run_one`` runs an agent and fills its record,
    ``to_json`` is a model call that must answer in a schema, ``on_start`` hears what is reviewed."""
    found = snapshot(workdir)
    changed = changed_files(before, found)
    if on_start is not None:
        on_start({key: paths[:MAX_LISTED_FILES] for key, paths in changed.items()})
    record = AgentRecord(agent = AGENT_ID)
    task = review_task(goal, requirements, changed, git_diff(run_tool))
    reply = run_one({"agent": AGENT_ID, "task": task}, record = record)
    raw = None
    if record.report:
        commands = "\n".join(
            f"- {test['command']} -> "
            + {True: "passed", False: f"FAILED (exit code {test['exitCode']})", None: "not proven"}[
                test["passed"]
            ]
            for test in tests_run(record)
        )
        raw = to_json(
            "Put this code review into the JSON form. Keep its findings and its verdict, add nothing "
            "that is not in it; line 0 when it names none.\n\n"
            f"Test commands that really ran:\n{commands or '- none'}\n\nReview:\n{record.report}",
            REVIEW_SCHEMA,
        )
    result = settle(raw, record, workdir, changed)
    left = changed_files(found, snapshot(workdir))
    own = [path for paths in left.values() for path in paths]
    if own:
        # The next one to look at the project should not take it for the developer's work.
        result["notes"].append(
            "The review itself created or changed these files: " + ", ".join(own[:MAX_LISTED_FILES])
        )
    result["report"] = (record.report or reply)[:8000]
    return result


def fix_task(review_result: dict) -> str:
    """The rejected review as a task for the developer agent."""
    lines = []
    for finding in review_result["findings"]:
        if finding["severity"] not in (*SERIOUS, "medium"):
            continue
        where = (
            f"{finding['file'] or 'general'}{':' + str(finding['line']) if finding['line'] else ''}"
        )
        lines.append(
            f"- [{finding['severity']}] {where}: {finding['explanation']}"
            + (f" Evidence: {finding['evidence']}" if finding["evidence"] else "")
            + (f" Suggested: {finding['suggestion']}" if finding["suggestion"] else "")
        )
    lines += [f"- not met: {text}" for text in review_result["unmetRequirements"]]
    lines += [
        f"- failing: `{test['command']}`\n{test['output']}"
        for test in review_result["tests"]
        if test["passed"] is False
    ]
    return (
        "An independent review rejected the work. Check each point against the code before you change "
        "anything (a reviewer can be wrong: say so with the reason), fix what is right, and run the "
        "tests. Do not weaken or delete a test to make it pass.\n\n" + "\n".join(lines)
    )


def signature(review_result: dict) -> str:
    """Equal for two reviews that found the same things."""
    found = [
        f"{f['file']}|{f['severity']}|{f['explanation'][:80].lower()}"
        for f in review_result["findings"]
    ]
    found += [test["command"] for test in review_result["tests"] if test["passed"] is False]
    return "\n".join(sorted(found + review_result["unmetRequirements"]))


def render(review_result: dict, cycles: int) -> str:
    verdict = review_result["verdict"] or "no verdict (the work was NOT reviewed)"
    lines = [f"## Review: {verdict}" + (f" after {cycles} reviews" if cycles > 1 else "")]
    if review_result["summary"]:
        lines.append(review_result["summary"])
    lines += review_result["notes"]
    for finding in review_result["findings"]:
        where = (
            f"{finding['file'] or 'general'}{':' + str(finding['line']) if finding['line'] else ''}"
        )
        unsure = (
            ""
            if finding["locationExists"] or not finding["file"]
            else " (no such place in the file)"
        )
        lines.append(f"- [{finding['severity']}] {where}{unsure}: {finding['explanation']}")
    lines += [f"- requirement not met: {text}" for text in review_result["unmetRequirements"]]
    lines += [f"- missing test: {text}" for text in review_result["missingTests"]]
    words = {True: "passed", False: "FAILED", None: "not proven"}
    lines += [f"- test run: `{t['command']}`: {words[t['passed']]}" for t in review_result["tests"]]
    if not review_result["tests"]:
        lines.append("- no test was run")
    return "\n".join(lines)
