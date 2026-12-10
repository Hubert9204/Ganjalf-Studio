# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the independent review at the end of a supervisor plan (core/plugins/supervisor.py).

The reviewer is a sub-agent with a conversation of its own. It is not given the developer's report,
only the request and the evidence: which files really changed (found on disk, not taken from a
report), the git diff, the project. Its findings are then put into a fixed form, and the verdict is
checked against what it did:

* a test counts as passed only when a command ran it here and ended with exit code 0;
* a failing check or a serious finding is never approved, whatever the model wrote;
* a test that failed before the work (core/plugins/project_checks.py) condemns nobody;
* code that nothing could show to work is not approved but UNVERIFIABLE;
* without a readable verdict there is none: the work counts as not reviewed, not as approved.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Optional

from core.inference.page_check import STEPS_FAILED

from . import agents as agents_module, plan_files, project_checks
from .agents import AgentRecord
from .project_checks import (
    DID_NOT_RUN as _DID_NOT_RUN,
    EXIT_RE as _EXIT_RE,
    PYTEST_DID_NOT_RUN as _PYTEST_DID_NOT_RUN,
    TEST_RE as _TEST_RE,
)

logger = logging.getLogger(__name__)

APPROVED = "APPROVED"
APPROVED_WITH_WARNINGS = "APPROVED_WITH_WARNINGS"
# Right in the main, with problems to fix.
CHANGES_REQUESTED = "CHANGES_REQUESTED"
# Not what was asked for, or harmful.
REJECTED = "REJECTED"
# Nothing could be run that shows whether it works.
UNVERIFIABLE = "UNVERIFIABLE"
# From best to worst: the evidence can only move a verdict to the right.
VERDICTS = (APPROVED, APPROVED_WITH_WARNINGS, UNVERIFIABLE, CHANGES_REQUESTED, REJECTED)
TO_FIX = (CHANGES_REQUESTED, REJECTED)
ASPECTS = ("scope", "completeness", "integration", "security", "architecture")
ASPECT_STATES = ("ok", "problem", "not_checked")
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


_TMP_DIRNAME = "unsloth-tmp"  # core/inference/os_sandbox.TOOL_TEMP_DIRNAME: where `mktemp -d` lands


def remove_scratch(workdir: str, created: list[str]) -> list[str]:
    """Delete the files a review created under the tools' temporary folder in the project, and the
    folders they leave empty; the paths removed. Ganjalf: every review left its `mktemp -d` copies
    there, and the next review reported the stale copies as defects of the work."""
    root = os.path.realpath(os.path.join(workdir, _TMP_DIRNAME))
    removed: list[str] = []
    for path in created:
        if not path.startswith(_TMP_DIRNAME + "/"):
            continue
        full = os.path.realpath(os.path.join(workdir, path))
        if not full.startswith(root + os.sep) or os.path.islink(os.path.join(workdir, path)):
            continue
        try:
            os.remove(full)
            removed.append(path)
        except OSError:
            logger.debug("could not remove the review's scratch file %s", path, exc_info = True)
    for current, _dirs, _files in sorted(os.walk(root), key = lambda item: -len(item[0])):
        if current != root:
            try:
                os.rmdir(current)  # only empty ones
            except OSError:
                pass
    return removed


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
        # Ganjalf: `unittest ... | tail -4; ls | grep -c pycache` ended 1 because grep counted 0, and the
        # review was refused for a suite that had passed. An exit code that is another command's tells
        # nothing about the tests, either way.
        own_exit = echoed is not None or not _exit_is_hidden(command)
        if ran and code != 0 and own_exit:
            passed = False
        elif ran and own_exit:
            passed = True
        found.pop(command, None)
        found[command] = {
            "command": command[:300],
            "exitCode": code if ran else None,
            "passed": passed,
            "failures": call.get("failures") or [],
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
        "blocked_requirements": {"type": "array", "items": {"type": "string"}},
        "unverified_requirements": {"type": "array", "items": {"type": "string"}},
        "aspects": {
            "type": "object",
            "properties": {aspect: {"enum": list(ASPECT_STATES)} for aspect in ASPECTS},
            "required": list(ASPECTS),
        },
    },
    "required": [
        "verdict",
        "summary",
        "findings",
        "missing_tests",
        "unmet_requirements",
        "unverified_requirements",
        "aspects",
    ],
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
    if line is None and file:
        line = _line_in_text(file, f"{raw.get('explanation') or ''} {raw.get('evidence') or ''}")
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


def _line_in_text(file: str, text: str) -> Optional[int]:
    """Ganjalf: on a real run every finding came with line 0 while its text said "main.py:31-33": the
    first such mention of the finding's own file."""
    name = re.escape(file.rsplit("/", 1)[-1])
    found = re.search(rf"(?<![\w.-]){name}:(\d+)", text)
    return int(found.group(1)) if found and int(found.group(1)) > 0 else None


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


def worse(one: str, two: str) -> str:
    return max(one, two, key = VERDICTS.index)


_LOCAL_REQUEST = re.compile(
    r"\b(?:curl|wget|http|https|xh)\b[^|;&\n]*(?:localhost|127\.0\.0\.1|\[::1\])", re.IGNORECASE
)


def _answered(call: dict) -> Optional[bool]:
    """Whether a running program answered a request; None when the request was never made (the terminal
    refused it) or its output does not say."""
    result = call["result"].lstrip()
    if result.startswith(("Blocked", "Execution", "Error", "Not run", "Started")):
        return None
    if _EXIT_RE.match(result) or re.search(r"\bHTTP/[\d.]+ [45]\d\d\b", call["result"]):
        return False
    return True if result and not result.startswith("(no output)") else None


def _page_held(arguments: dict, call: dict) -> Optional[bool]:
    """Whether the page did what it was used for; None when nothing was expected of it."""
    result = call["result"]
    if (
        not call["ok"]
        or "JavaScript errors: none." not in result
        or STEPS_FAILED in result
        or "\nevaluate: failed:" in result
    ):
        return False
    expects = '"expect' in json.dumps(arguments.get("steps") or [])
    return True if expects or arguments.get("evaluate") else None


def verifications(record: AgentRecord, tests: list[dict], own: "list[dict] | None") -> list[dict]:
    """What was really done to see whether the work works, and how: ``tests``, ``api`` (a request to a
    server started for it), ``browser`` (a page that was used) or ``browser_opened`` (a page that was
    only looked at, which shows that it loads and no more)."""
    found = [
        {"kind": "tests", "what": test["command"], "passed": test["passed"]}
        for test in [*(own or []), *tests]
    ]
    for call in record.calls:
        try:
            arguments = json.loads(call["arguments"] or "{}")
        except ValueError:
            arguments = None
        if not isinstance(arguments, dict):
            continue
        if call["name"] == "check_page":
            used = any(arguments.get(name) for name in ("steps", "keys", "evaluate"))
            found.append(
                {
                    "kind": "browser" if used else "browser_opened",
                    "what": str(arguments.get("path") or arguments.get("url") or "")[:300],
                    "passed": _page_held(arguments, call) if used else None,
                }
            )
        elif call["name"] == "check_media":
            found.append(
                {
                    "kind": "media",
                    "what": str(arguments.get("path") or "")[:300],
                    "passed": call["ok"] and "NOT right" not in call["result"],
                }
            )
        elif call["name"] == "terminal" and _LOCAL_REQUEST.search(str(arguments.get("command"))):
            found.append(
                {
                    "kind": "api",
                    "what": str(arguments["command"])[:300],
                    "passed": _answered(call),
                }
            )
    unique = {(item["kind"], item["what"]): item for item in found}
    return list(unique.values())[:40]


def settle(
    raw: Any,
    record: AgentRecord,
    workdir: str,
    changed: dict[str, list[str]],
    facts: "dict | None" = None,
) -> dict:
    """The review in its fixed form, the verdict held to the evidence. ``verdict`` is None when the
    reviewer gave none. ``facts`` is what the supervisor found itself (see ``review``)."""
    facts = facts or {}
    before, after = facts.get("checksBefore"), facts.get("checksAfter")
    comparison = facts.get("comparison") or {}
    tests = tests_run(record)
    for test in tests:
        test["knownFailure"] = test["passed"] is False and project_checks.all_known(
            test["failures"], before
        )
    raw = raw if isinstance(raw, dict) else {}
    claimed = str(raw.get("verdict") or "").upper().replace(" ", "_")
    items = raw.get("findings") if isinstance(raw.get("findings"), list) else []
    findings = [f for f in (_finding(item, workdir) for item in items[:MAX_FINDINGS]) if f]
    unmet = _texts(raw.get("unmet_requirements"))
    # Ganjalf: a requirement no fix can meet (data on a share that is not mounted, a package that does
    # not exist) was "unmet" in one review and "unverified" in another: two fixes that could not work
    # and a failed plan, or a plan said to be verified. It is neither a defect nor checked.
    blocked = [text for text in _texts(raw.get("blocked_requirements")) if text not in unmet]
    blocked += [text for text in facts.get("blockedBefore") or [] if text not in blocked]
    unverified = _texts(raw.get("unverified_requirements"))
    missing = _texts(raw.get("missing_tests"))
    aspects = raw.get("aspects") if isinstance(raw.get("aspects"), dict) else {}
    aspects = {
        name: aspects.get(name) if aspects.get(name) in ASPECT_STATES else "not_checked"
        for name in ASPECTS
    }
    failing = [test for test in tests if test["passed"] is False and not test["knownFailure"]]
    known = [test for test in tests if test["knownFailure"]]
    regressions = comparison.get("regressions") or []
    done = verifications(record, tests, after)
    proven = any(item["passed"] for item in done) or bool(
        # A suite that fails only where it failed before shows the rest.
        comparison.get("ran") and not regressions and not comparison.get("unclear")
    )
    touched = changed["created"] + changed["modified"] + changed["deleted"]
    code_changed = any(os.path.splitext(path)[1].lower() in _CODE_EXTS for path in touched)
    notes: list[str] = []
    verdict: Optional[str] = claimed if claimed in VERDICTS else None

    def at_least(level: str, why: str) -> None:
        nonlocal verdict
        if verdict is not None and worse(verdict, level) != verdict:
            verdict = level
            if why:
                notes.append(why)

    if verdict is None:
        notes.append("The reviewer gave no readable verdict: this work was not reviewed.")
    else:
        serious = [finding for finding in findings if finding["severity"] in SERIOUS]
        blamed = verdict in TO_FIX and not (
            failing or regressions or unmet or any(f["severity"] != "low" for f in findings)
        )
        if blamed and (known or comparison.get("preexisting")):
            verdict = APPROVED_WITH_WARNINGS
            notes.append(
                "The reviewer refused it for tests that already failed before the work and nothing else, "
                "so it is not refused."
            )
        if failing:
            at_least(
                CHANGES_REQUESTED, f"Not approved: {failing[0]['command']} failed in the review."
            )
        if regressions:
            at_least(
                CHANGES_REQUESTED,
                "Not approved: these passed before the work or are new, and fail: "
                + ", ".join(regressions[:8]),
            )
        if any(finding["severity"] == "critical" for finding in serious):
            at_least(REJECTED, "Rejected: the review itself lists a critical finding.")
        if serious or unmet:
            at_least(
                CHANGES_REQUESTED,
                "Not approved: the review itself lists serious findings or unmet requirements.",
            )
        if code_changed and not proven and not failing:
            stuck = [item for item in after or [] if item["passed"] is None]
            if stuck:
                at_least(
                    UNVERIFIABLE,
                    f"The project's tests could not run ({stuck[0]['command']}: {stuck[0]['why']}), so "
                    "nothing shows whether the code works.",
                )
            else:
                notes.append(
                    "No test was run to its end with success, so nothing shows that the code works."
                )
                at_least(APPROVED_WITH_WARNINGS, "")
        if findings or missing:
            at_least(APPROVED_WITH_WARNINGS, "")
        if unverified:
            at_least(
                APPROVED_WITH_WARNINGS,
                "Some requirements could not be checked: " + "; ".join(unverified[:5]),
            )
        if blocked:
            at_least(
                APPROVED_WITH_WARNINGS,
                "Not met for a reason outside the work, so no fix can meet it: "
                + "; ".join(blocked[:5]),
            )
        wrong = [name for name, state in aspects.items() if state == "problem"]
        if wrong:
            at_least(APPROVED_WITH_WARNINGS, f"The review sees a problem in: {', '.join(wrong)}.")
    if known:
        notes.append(
            "Failed already before the work, so not held against it: "
            + ", ".join(sorted({name for test in known for name in test["failures"]})[:10])
        )
    notes += comparison.get("notes") or []
    strays = facts.get("outsideScope") or []
    if strays:
        notes.append(
            "Changed outside the files its task was given: "
            + ", ".join(f"{item['path']} (by {item['task']})" for item in strays[:10])
        )
    return {
        "verdict": verdict,
        "claimedVerdict": claimed or None,
        "summary": str(raw.get("summary") or "").strip()[:2000],
        "findings": findings,
        "missingTests": missing,
        "unmetRequirements": unmet,
        "blockedRequirements": blocked,
        "unverifiedRequirements": unverified,
        "aspects": aspects,
        "tests": tests,
        "regressions": regressions[:50],
        "verifications": done,
        "notes": notes,
        "changed": {key: paths[:MAX_LISTED_FILES] for key, paths in changed.items()},
        "reviewerStatus": record.status,
    }


# --- one review ----------------------------------------------------------------------------------


def review_task(
    goal: str,
    requirements: list[str],
    changed: dict[str, list[str]],
    diff: str,
    facts: "dict | None" = None,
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
    facts = facts or {}
    if diff.strip():
        cut = (
            diff
            if len(diff) <= MAX_DIFF_CHARS
            else diff[:MAX_DIFF_CHARS] + "\n... (cut: read the files)"
        )
        what = (
            "What the work changed"
            if "changes" in facts
            else "Uncommitted git diff (new files are listed at its end)"
        )
        parts.append(f"{what}:\n```diff\n{cut}\n```")
    if strays := facts.get("outsideScope"):
        parts.append(
            "Files a task changed although they were not among the ones it was given (say whether it "
            "had to):\n" + "\n".join(f"- {item['path']} by {item['task']}" for item in strays[:20])
        )
    earlier = facts.get("earlierReview") or {}
    told = [f"- not met: {text[:400]}" for text in earlier.get("unmet") or []] + [
        f"- could not be met: {text[:400]}" for text in earlier.get("blocked") or []
    ]
    if told:
        # Ganjalf: two reviews said a requirement was not met, the third approved the same files
        # without a word about it.
        parts.append(
            "An earlier review of this work found these requirements not met. Say for each whether it "
            "is met now, with the evidence, or still not met:\n" + "\n".join(told[:20])
        )
    checks = project_checks.describe(facts.get("checksBefore"), facts.get("checksAfter"))
    if checks:
        parts.append(
            f"{checks}\n\nA test that failed before the work is not a reason to refuse it. One that "
            "passed before and fails now is."
        )
    parts.append(
        "Read the changed code and what uses it, find the project's tests and run the ones that "
        "concern it (the test command alone in its call: no pipe, no `|| true`, nothing after it). "
        "Look in particular for parts that exist but are not connected to anything, placeholders, "
        "changes nobody asked for and security problems. "
        "Then report: the verdict (APPROVED; APPROVED_WITH_WARNINGS; CHANGES_REQUESTED when it is right "
        "in the main but something must be fixed; REJECTED when it is not what was asked or does harm; "
        "UNVERIFIABLE when nothing could be run that shows whether it works); for each of scope, "
        "completeness, integration, security and architecture whether it is ok, has a problem or was not "
        "checked; each problem with its severity (critical, "
        "high, medium, low), file and line, why it is one, the evidence and a fix; tests that are "
        "missing; requirements that are not met (only what the work should do and does not, so that a "
        "fix can change it: a difference you judge right, such as following the request where a split "
        "task contradicts it, is not one, say it in the summary); requirements that cannot be met for "
        "a reason outside the work (data, a service, a package or a permission that is not there), "
        "which no fix can change; requirements you could not check."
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
    facts: "dict | None" = None,
) -> dict:
    """One independent review of the project folder. ``run_one`` runs an agent and fills its record,
    ``to_json`` is a model call that must answer in a schema, ``on_start`` hears what is reviewed.
    ``facts`` is what the supervisor knows of the plan: ``changes`` and ``diff`` (core/plugins/
    plan_files.py), ``checksBefore``, ``checksAfter`` and ``comparison`` (project_checks.py) and
    ``outsideScope``. Without ``changes`` the files are compared with ``before``."""
    facts = facts or {}
    found = snapshot(workdir)
    known = facts.get("changes") is not None
    changed = plan_files.grouped(facts["changes"]) if known else changed_files(before, found)
    if on_start is not None:
        on_start({key: paths[:MAX_LISTED_FILES] for key, paths in changed.items()})
    record = AgentRecord(agent = AGENT_ID)
    diff = facts.get("diff") or "" if known else git_diff(run_tool)
    task = review_task(goal, requirements, changed, diff, facts)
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
    result = settle(raw, record, workdir, changed, facts)
    left = changed_files(found, snapshot(workdir))
    scratch = remove_scratch(workdir, left["created"])
    if scratch:
        result["notes"].append(
            f"The review's scratch copies were removed from {_TMP_DIRNAME}/ ({len(scratch)} files)."
        )
    own = [path for paths in left.values() for path in paths if path not in scratch]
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
    lines += [f"- fails because of the work: {name}" for name in review_result["regressions"]]
    lines += [
        f"- failing: `{test['command']}`\n{test['output']}"
        for test in review_result["tests"]
        if test["passed"] is False and not test["knownFailure"]
    ]
    return (
        "An independent review did not accept the work. Check each point against the code before you change "
        "anything (a reviewer can be wrong: say so with the reason), fix what is right, and run the "
        "tests. Do not weaken or delete a test to make it pass.\n\n" + "\n".join(lines)
    )


def signature(review_result: dict) -> str:
    """Equal for two reviews that found the same things."""
    found = [
        f"{f['file']}|{f['severity']}|{f['explanation'][:80].lower()}"
        for f in review_result["findings"]
    ]
    found += [
        test["command"]
        for test in review_result["tests"]
        if test["passed"] is False and not test["knownFailure"]
    ]
    found += review_result["regressions"]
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
    lines += [
        f"- cannot be met here: {text}" for text in review_result.get("blockedRequirements") or []
    ]
    lines += [f"- not checked: {text}" for text in review_result["unverifiedRequirements"]]
    lines += [f"- missing test: {text}" for text in review_result["missingTests"]]
    words = {True: "passed", False: "FAILED", None: "not proven"}
    lines += [
        f"- test run: `{t['command']}`: "
        + ("failed as before the work" if t["knownFailure"] else words[t["passed"]])
        for t in review_result["tests"]
    ]
    lines += [
        f"- {'used' if item['kind'] == 'browser' else 'only opened'} in a browser: {item['what']}"
        if item["kind"].startswith("browser")
        else f"- request to the running server: {item['what']}"
        for item in review_result["verifications"]
        if item["kind"] != "tests"
    ]
    if not review_result["tests"]:
        lines.append("- no test was run by the reviewer")
    return "\n".join(lines)
