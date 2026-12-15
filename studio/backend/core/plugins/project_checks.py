# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a project's own tests, run before and after a plan (core/plugins/supervisor.py).

A test that failed before the work is not the work's fault, and one that passed before and fails now
is. So the same commands run twice, and what is compared is each failing test, not the exit code.

The commands are found in the project (pytest or unittest, npm test, go, cargo, make test), or are the
lines of ``.ganjalf/checks.txt``. They run like an agent's own commands: in the project folder, in the
sandbox, within a time limit (GANJALF_CHECK_SECONDS). GANJALF_PLAN_CHECKS=0 turns it off.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

CHECKS_FILE = os.path.join(".ganjalf", "checks.txt")
DEFAULT_SECONDS = 300
MAX_COMMANDS = 4
MAX_FAILURES = 200
OUTPUT_CHARS = 1500

TEST_RE = re.compile(
    r"\b(?:pytest|py\.test|unittest|tox|nox|vitest|jest|mocha|playwright\s+test|rspec|phpunit|ctest"
    r"|(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:test|t)\b|node\s+--test|deno\s+test"
    r"|(?:cargo|go|dotnet|swift|zig|mix|sbt)\s+(?:build\s+)?test|gradlew?\s+\S*test|mvn\s+\S*test"
    r"|make\s+(?:test|check))",
    re.IGNORECASE,
)
EXIT_RE = re.compile(r"\s*Exit code (-?\d+)")
# Not found, not executable; pytest's usage error and "no tests collected".
DID_NOT_RUN = {126, 127}
PYTEST_DID_NOT_RUN = {4, 5}
PYTEST = "python3 -m pytest -q -rfE --no-header -p no:cacheprovider"
UNITTEST = "python3 -m unittest discover"


def enabled() -> bool:
    raw = (os.environ.get("GANJALF_PLAN_CHECKS") or "").strip().lower()
    return raw not in ("0", "off", "no", "false")


def seconds() -> int:
    """GANJALF_CHECK_SECONDS: how long one command may take (default 300, 10 to 7200)."""
    try:
        return max(10, min(7200, int(os.environ.get("GANJALF_CHECK_SECONDS") or DEFAULT_SECONDS)))
    except ValueError:
        return DEFAULT_SECONDS


# --- which tests there are -----------------------------------------------------------------------


def _read(path: str, limit: int = 200_000) -> str:
    """A small text file of the project, never through a link."""
    try:
        if os.path.islink(path) or not os.path.isfile(path):
            return ""
        with open(path, encoding = "utf-8", errors = "replace") as handle:
            return handle.read(limit)
    except OSError:
        return ""


def detect(workdir: str) -> list[str]:
    """The commands that run the project's tests; [] when it has none that are known."""
    given = [
        line.strip()
        for line in _read(os.path.join(workdir, CHECKS_FILE)).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if given:
        return given[:MAX_COMMANDS]
    from core.inference.agent_tools import _walk

    names = [
        os.path.relpath(path, workdir).replace(os.sep, "/")
        for path in _walk(workdir, include_skipped = False)
    ]
    found: list[str] = []
    python_tests = [
        name for name in names if re.search(r"(?:^|/)(?:test_[^/]*|[^/]*_test)\.py$", name)
    ]
    if python_tests:
        settings = _read(os.path.join(workdir, "pyproject.toml")) + _read(
            os.path.join(workdir, "setup.cfg")
        )
        uses_pytest = (
            any(
                name in ("pytest.ini", "tox.ini", "conftest.py") or name.endswith("/conftest.py")
                for name in names
            )
            or "pytest" in settings
            or any(
                re.search(
                    r"^\s*(?:import|from) pytest\b|^(?:async )?def test_",
                    _read(os.path.join(workdir, name)),
                    re.M,
                )
                for name in python_tests[:40]
            )
        )
        found.append(PYTEST if uses_pytest else _unittest_command(python_tests))
    try:
        package = json.loads(_read(os.path.join(workdir, "package.json")) or "{}")
        script = str((package.get("scripts") or {}).get("test") or "")
    except (ValueError, AttributeError):
        script = ""
    if script and "no test specified" not in script:
        found.append("npm test --silent")
    if "go.mod" in names and any(name.endswith("_test.go") for name in names):
        found.append("go test ./...")
    if "Cargo.toml" in names:
        found.append("cargo test")
    if not found and re.search(r"^test\s*:", _read(os.path.join(workdir, "Makefile")), re.M):
        found.append("make test")
    return found[:MAX_COMMANDS]


def _unittest_command(tests: list[str]) -> str:
    folders = {name.rpartition("/")[0] for name in tests}
    if len(folders) == 1 and (folder := folders.pop()):
        # With the project on the path, as `python -m unittest` run from its root has it.
        return (
            f"{UNITTEST} -v -s {folder} -t {'.' if '/' not in folder else folder}"
            if folder
            else UNITTEST
        )
    return f"{UNITTEST} -v"


# --- what a run says -----------------------------------------------------------------------------

_FAILURES = (
    # pytest -rfE; also the header of a failure when the summary is missing.
    re.compile(r"^(?:FAILED|ERROR) +(\S+\.\w+(?:::.+?)?)(?: - .*)?$", re.M),
    # unittest
    re.compile(r"^(?:FAIL|ERROR): +(\w+ \([\w.<>]+\))", re.M),
    # node --test (TAP and spec), tap
    re.compile(r"^\s*not ok \d+ -? *(.+?)(?: # .*)?$", re.M),
    re.compile(r"^\s*✖ (.+?)(?: \([\d.]+ ?m?s\))?$", re.M),
    # jest, vitest
    re.compile(r"^\s*● (?!Console|Test suite failed)(.+? › .+)$", re.M),
    re.compile(r"^ *(?:FAIL|×|✗) +(\S.*? > .+?)(?: \d+ms)?$", re.M),
    # go, cargo
    re.compile(r"^\s*--- FAIL: (\S+)", re.M),
    re.compile(r"^test (\S+) \.\.\. FAILED", re.M),
)
_TOTALS = (
    re.compile(r"^Ran (\d+) tests? in", re.M),
    re.compile(r"^# tests (\d+)", re.M),
    re.compile(r"^ℹ tests (\d+)", re.M),
    re.compile(r"^Tests:.*?(\d+) total", re.M),
)
_PYTEST_END = re.compile(
    r"^=*\s*((?:\d+ (?:passed|failed|errors?|skipped|xfailed|xpassed|deselected|warnings?)(?:, )?)+) in [\d.]+",
    re.M,
)


def failures_in(output: str) -> list[str]:
    """The failing tests an output names, each once."""
    found: dict[str, None] = {}
    for pattern in _FAILURES:
        for match in pattern.finditer(output):
            name = " ".join(match.group(1).split())
            if name and name not in ("tests", "failing tests:"):
                found[name[:300]] = None
    return list(found)[:MAX_FAILURES]


def total_in(output: str) -> Optional[int]:
    """How many tests ran, when the output says it."""
    end = None
    for end in _PYTEST_END.finditer(output):
        pass
    if end is not None:
        return sum(
            int(count)
            for count, what in re.findall(r"(\d+) (\w+)", end.group(1))
            if what in ("passed", "failed", "error", "errors", "xfailed", "xpassed", "skipped")
        )
    for pattern in _TOTALS:
        numbers = pattern.findall(output)
        if numbers:
            return sum(int(number) for number in numbers)
    return None


def run(command: str, run_tool: Callable[..., str]) -> dict:
    """One command's result. ``passed`` is None when it did not run any test."""
    from core.inference.background_jobs import outcome_of

    started = time.monotonic()
    text = run_tool("terminal", {"command": command}, timeout = seconds())
    text = text if isinstance(text, str) else str(text)
    match = EXIT_RE.match(text)
    code = int(match.group(1)) if match else 0
    why = ""
    if text.lstrip().startswith(("Blocked", "Execution", "Error", "Not run", "Started")):
        why = text.strip().splitlines()[0][:300]
    elif outcome_of(text[-2000:])[0] in ("timed_out", "cancelled"):
        why = f"it did not end within {seconds()} seconds"
    elif code in DID_NOT_RUN or "No module named pytest" in text:
        why = "the program that runs the tests is not installed"
    elif "pytest" in command and code in PYTEST_DID_NOT_RUN:
        why = "there were no tests to run"
    elif "unittest" in command and re.search(r"^(?:Ran 0 tests|NO TESTS RAN)", text, re.M):
        why = "there were no tests to run"
    return {
        "command": command,
        "passed": None if why else code == 0,
        "exitCode": None if why else code,
        "failures": [] if why or code == 0 else failures_in(text),
        "total": None if why else total_in(text),
        "seconds": round(time.monotonic() - started, 1),
        "why": why or None,
        "output": "" if code == 0 and not why else text[-OUTPUT_CHARS:],
    }


def run_all(
    workdir: str,
    run_tool: Callable[..., str],
    known: "list[dict] | None" = None,
    stopped: Callable[[], bool] = lambda: False,
) -> list[dict]:
    """Every check of the project. ``known`` are the results from before: their commands run again even
    if the project no longer shows that it has them."""
    commands = [item["command"] for item in known or []]
    covered = {*commands, *(item.get("instead") for item in known or [])}
    commands += [command for command in detect(workdir) if command not in covered]
    split_before = {item["command"] for item in known or [] if item.get("split")}
    results: list[dict] = []
    for command in commands[:MAX_COMMANDS]:
        if stopped():
            break
        if command == PYTEST and command in split_before:
            # It hung before the work: file by file again, without waiting for the whole suite first.
            results.append(run_split(workdir, run_tool, stopped) or run(command, run_tool))
            continue
        result = run(command, run_tool)
        if command == PYTEST and _timed_out(result):
            # O-009: one test that never ends must not cost the whole comparison.
            result = run_split(workdir, run_tool, stopped) or result
        if (
            result["passed"] is None
            and command == PYTEST
            and "not installed" in (result["why"] or "")
        ):
            # Plain unittest runs what does not need pytest.
            plain = run(f"{UNITTEST} -v", run_tool)
            result = {**plain, "instead": command} if plain["passed"] is not None else result
        results.append(result)
    return results


SPLIT_MAX_FILES = 40
SPLIT_FILE_SECONDS = 120


def _timed_out(result: dict) -> bool:
    # The terminal says "Execution timed out after N seconds."; a background job's outcome says the other.
    return bool(re.search(r"timed out|did not end within", str(result.get("why") or ""), re.I))


def _python_test_files(workdir: str) -> list[str]:
    from core.inference.agent_tools import _walk
    names = sorted(
        os.path.relpath(path, workdir).replace(os.sep, "/")
        for path in _walk(workdir, include_skipped = False)
    )
    return [name for name in names if re.search(r"(?:^|/)(?:test_[^/]*|[^/]*_test)\.py$", name)]


def run_split(
    workdir: str,
    run_tool: Callable[..., str],
    stopped: Callable[[], bool] = lambda: False,
) -> Optional[dict]:
    """The pytest suite one file at a time, each with its own shorter limit. A file that does not end
    becomes one named failure, so it fails before and after alike and the rest still compares.
    None when no file ran a test."""
    files = _python_test_files(workdir)[:SPLIT_MAX_FILES]
    limit = min(seconds(), SPLIT_FILE_SECONDS)
    failures: list[str] = []
    total, ran, started, hung = 0, False, time.monotonic(), []
    for name in files:
        if stopped():
            break
        quoted = "'" + name.replace("'", "'\\''") + "'"
        result = run(
            f"{PYTEST} {quoted}", lambda tool, args, timeout: run_tool(tool, args, timeout = limit)
        )
        if _timed_out(result):
            hung.append(name)
            failures.append(f"{name} (did not end within {limit} seconds)")
            ran = True
            continue
        if result["passed"] is None:
            continue
        ran = True
        total += result["total"] or 0
        if not result["passed"]:
            failures += result["failures"] or [f"{name} (exit code {result['exitCode']})"]
    if not ran:
        return None
    if hung:
        logger.info("Project tests that did not end, run file by file: %s", ", ".join(hung))
    return {
        "command": PYTEST,
        "passed": not failures,
        "exitCode": 0 if not failures else 1,
        "failures": failures[:MAX_FAILURES],
        "total": total or None,
        "seconds": round(time.monotonic() - started, 1),
        "why": None,
        "output": "",
        "split": True,
        "hung": hung,
    }


def run_after(
    workdir: str,
    run_tool: Callable[..., str],
    before: "list[dict] | None",
    stopped: Callable[[], bool] = lambda: False,
) -> tuple[list[dict], dict]:
    """The checks after the work and the comparison. What fails anew runs a second time: only a test
    that fails twice counts, so one that depends on luck or load does not condemn the work."""
    after = run_all(workdir, run_tool, before, stopped)
    comparison = compare(before, after)
    if not comparison["regressions"] or stopped():
        return after, comparison
    earlier = {item["command"]: item for item in before or []}
    flaky: list[str] = []
    for index, item in enumerate(after):
        if (
            item["passed"] is not False
            or not compare(
                [earlier[item["command"]]] if item["command"] in earlier else None, [item]
            )["regressions"]
        ):
            continue
        again = run(item["command"], run_tool)
        if again["passed"]:
            flaky += item["failures"] or [item["command"]]
            after[index] = again
        elif again["passed"] is False and item["failures"] and again["failures"]:
            flaky += [name for name in item["failures"] if name not in again["failures"]]
            both = [name for name in item["failures"] if name in again["failures"]]
            after[index] = {**again, "failures": both or again["failures"]}
    comparison = compare(before, after)
    if flaky:
        comparison["notes"].append(
            "These failed once and passed when they ran again: "
            + ", ".join(sorted(set(flaky))[:10])
        )
    return after, comparison


# --- before and after ----------------------------------------------------------------------------


def compare(before: "list[dict] | None", after: list[dict]) -> dict:
    """What the work did to the tests. ``regressions`` passed before or are new and fail;
    ``preexisting`` failed before and still do; ``fixed`` failed before and pass now; ``unclear`` is a
    command whose output names no test, so that its failures cannot be told apart."""
    earlier = {item["command"]: item for item in before or []}
    found: dict[str, Any] = {
        "regressions": [],
        "preexisting": [],
        "fixed": [],
        "unclear": [],
        "notes": [],
    }
    ran = False
    for item in after:
        old = earlier.get(item["command"])
        ran = ran or item["passed"] is not None
        if item["passed"] is None:
            if old is not None and old["passed"] is not None:
                found["regressions"].append(f"{item['command']}: {item['why']}, and it ran before")
            continue
        was = set(old["failures"]) if old else set()
        if old and old["total"] and item["total"] is not None and item["total"] < old["total"]:
            found["notes"].append(
                f"{item['command']}: {item['total']} tests ran, {old['total']} before the work."
            )
        if item["passed"]:
            found["fixed"] += sorted(was)
            continue
        now = set(item["failures"])
        if now:
            found["fixed"] += sorted(was - now)
            if was or not old or old["passed"] is not False:
                found["regressions"] += sorted(now - was)
                found["preexisting"] += sorted(now & was)
            else:
                found["unclear"].append(item["command"])
        elif old and old["passed"] is False:
            found["unclear"].append(item["command"])
        else:
            found["regressions"].append(f"{item['command']} (exit code {item['exitCode']})")
    found["ran"] = ran
    return found


def known_failures(before: "list[dict] | None") -> set[str]:
    return {name for item in before or [] for name in item["failures"]}


def _bare(name: str) -> str:
    """A test's name without the path it was started from: `pkg/tests/t.py::f` run in pkg is `tests/t.py::f`."""
    return name.rpartition("/")[2]


def all_known(failures: list[str], before: "list[dict] | None") -> bool:
    """Whether each of these tests failed before the work as well."""
    known = known_failures(before)
    bare = {_bare(name) for name in known}
    return bool(failures) and all(name in known or _bare(name) in bare for name in failures)


def describe(before: "list[dict] | None", after: "list[dict] | None" = None) -> str:
    """The results in a few lines, for a prompt or a report; "" without any."""

    def line(item: dict) -> str:
        if item["passed"] is None:
            return f"- `{item['command']}`: not run ({item['why']})"
        count = f", {item['total']} tests" if item["total"] is not None else ""
        if item.get("split"):
            count += ", file by file because the whole suite did not end"
        if item["passed"]:
            return f"- `{item['command']}`: passed{count}"
        names = ", ".join(item["failures"][:12]) + (" ..." if len(item["failures"]) > 12 else "")
        return f"- `{item['command']}`: FAILED{count}" + (f": {names}" if names else "")

    parts = []
    if before:
        parts.append("Tests before the work:\n" + "\n".join(map(line, before)))
    if after:
        parts.append("Tests after it:\n" + "\n".join(map(line, after)))
    return "\n\n".join(parts)
