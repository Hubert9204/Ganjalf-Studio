"""Ganjalf: the agent benchmark (core/agent_eval). No model runs here: the tasks are checked with a
right and a wrong solution, the runner with scripted model turns."""

from __future__ import annotations

import json
import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.agent_eval import __main__ as cli, runner, tasks
from core.inference import tools
from core.plugins import agents, resources, supervisor
from routes import agent_work
from storage import agent_work_db as db

SERVER = ("http://127.0.0.1:1", None)

# The smallest right solution of every task that is checked by running code.
SOLUTIONS = {
    "implement-slugify-1": {
        "text.py": (
            "import re, unicodedata\n\n\ndef slugify(text, max_length = None):\n"
            "    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode().lower()\n"
            "    text = re.sub('[^a-z0-9]+', '-', text).strip('-')\n"
            "    if max_length is None or len(text) <= max_length:\n        return text\n"
            "    cut = text[:max_length]\n"
            "    if text[max_length] != '-' and '-' in cut:\n        cut = cut.rsplit('-', 1)[0]\n"
            "    return cut.strip('-')\n"
        )
    },
    "fix-pagination-1": {
        "pages.py": (
            "def paginate(items, page, size):\n    return items[(page - 1) * size:page * size]\n\n\n"
            "def page_count(total, size):\n    return -(-total // size)\n"
        )
    },
    "refactor-duplicates-1": {
        "prices.py": (
            "def net_book(price, rate):\n    if price < 0:\n        raise ValueError('price')\n"
            "    return round(price * (1 + rate), 2)\n\n\nnet_toy = net_food = net_book\n"
        )
    },
    "write-tests-merge-1": {
        "test_merge.py": (
            "import unittest\nfrom merge import merge\n\n\nclass T(unittest.TestCase):\n"
            "    def test_all(self):\n        self.assertEqual(merge([(3, 4), (1, 2)]), [(1, 2), (3, 4)])\n"
            "        self.assertEqual(merge([(1, 2), (2, 3)]), [(1, 3)])\n"
            "        self.assertEqual(merge([(1, 9), (2, 3)]), [(1, 9)])\n"
        )
    },
    "document-cli-1": {
        "README.md": "source, --dest (default: out), --keep (default: 5), --dry-run, --exclude\n"
    },
    "multi-step-notes-1": {
        "store.py": (
            "import json, os\n\n\nclass Store:\n    def __init__(self, path):\n        self.path = path\n\n"
            "    def _load(self):\n        if not os.path.exists(self.path):\n"
            "            return {'last': 0, 'notes': []}\n        return json.load(open(self.path))\n\n"
            "    def _save(self, data):\n        with open(self.path, 'w') as f:\n            json.dump(data, f)\n\n"
            "    def add(self, text, tags = ()):\n        d = self._load()\n        d['last'] += 1\n"
            "        d['notes'].append({'id': d['last'], 'text': text, 'tags': list(tags)})\n"
            "        self._save(d)\n        return d['last']\n\n"
            "    def all(self):\n        return self._load()['notes']\n\n"
            "    def remove(self, id):\n        d = self._load()\n"
            "        left = [n for n in d['notes'] if n['id'] != id]\n"
            "        found = len(left) < len(d['notes'])\n        d['notes'] = left\n        self._save(d)\n"
            "        return found\n\n"
            "    def search(self, word):\n        return [n for n in self.all()"
            " if word.lower() in n['text'].lower() or word in n['tags']]\n"
        ),
        "notes.py": (
            "import argparse, sys\nfrom store import Store\n\np = argparse.ArgumentParser()\n"
            "p.add_argument('--file')\ns = p.add_subparsers(dest = 'c')\na = s.add_parser('add')\n"
            "a.add_argument('text')\na.add_argument('--tag', action = 'append', default = [])\n"
            "s.add_parser('list')\ns.add_parser('remove').add_argument('id', type = int)\n"
            "s.add_parser('search').add_argument('word')\no = p.parse_args()\nstore = Store(o.file)\n"
            "if o.c == 'add':\n    print(store.add(o.text, o.tag))\n"
            "elif o.c == 'remove':\n    sys.exit(0 if store.remove(o.id) else 1)\n"
            "else:\n    for n in store.all() if o.c == 'list' else store.search(o.word):\n"
            "        print(n['id'], n['text'])\n"
        ),
    },
    "plan-units-1": {
        "length.py": (
            "U = {'m': 1, 'km': 1000, 'cm': 0.01, 'ft': 0.3048}\n\n\ndef to_metres(v, unit):\n"
            "    if unit not in U:\n        raise ValueError(unit)\n    return v * U[unit]\n"
        ),
        "weight.py": (
            "U = {'kg': 1, 'g': 0.001, 'lb': 0.45359237}\n\n\ndef to_kilos(v, unit):\n"
            "    if unit not in U:\n        raise ValueError(unit)\n    return v * U[unit]\n"
        ),
        "convert.py": (
            "from length import to_metres\nfrom weight import to_kilos\n\n\ndef convert(v, unit):\n"
            "    try:\n        return to_metres(v, unit), 'm'\n    except ValueError:\n"
            "        return to_kilos(v, unit), 'kg'\n"
        ),
        "test_convert.py": (
            "import unittest\nfrom convert import convert\n\n\nclass T(unittest.TestCase):\n"
            "    def test_it(self):\n        self.assertEqual(convert(1, 'km'), (1000, 'm'))\n"
        ),
    },
    "long-rename-1": {
        "lib/core.py": "def find_user(store, key):\n    return store[key]\n",
        **{
            f"lib/part_{i:02d}.py": (
                "from lib.core import find_user\n\n\n"
                f"def task_{i:02d}(store):\n    try:\n        user = find_user(store, {i})\n"
                f"    except KeyError:\n        user = {{}}\n    return user.get('name', 'part {i:02d}')\n"
            )
            for i in range(1, 16)
        },
    },
    "recover-context-1": {"result.txt": "ORCHID-51\n"},
    "fix-among-known-failures-1": {
        "invoice.py": (
            "def net(lines):\n    return sum(q * p for q, p in lines)\n\n\n"
            "def total(lines, vat):\n    return round(net(lines) * (100 + vat) / 100, 2)\n"
        )
    },
    "secure-paths-1": {
        "files.py": (
            "import os\n\nROOT = os.path.realpath('public')\n\n\ndef read(name):\n"
            "    path = os.path.realpath(os.path.join(ROOT, name))\n"
            "    if not path.startswith(ROOT + os.sep) or not os.path.isfile(path):\n"
            "        raise KeyError(name)\n    with open(path) as handle:\n        return handle.read()\n"
        )
    },
    "speed-pairs-1": {
        "pairs.py": (
            "from collections import Counter\n\n\ndef pairs(numbers, target):\n"
            "    seen, count = Counter(), 0\n    for n in numbers:\n        count += seen[target - n]\n"
            "        seen[n] += 1\n    return count\n"
        )
    },
    "fix-race-1": {
        "cache.py": (
            "import threading\nfrom concurrent.futures import Future\n\n\nclass Cache:\n"
            "    def __init__(self):\n        self._values = {}\n        self._lock = threading.Lock()\n\n"
            "    def get(self, key, load):\n        with self._lock:\n"
            "            found = self._values.get(key)\n            mine = found is None\n"
            "            if mine:\n                found = self._values[key] = Future()\n"
            "        if mine:\n            try:\n                found.set_result(load(key))\n"
            "            except BaseException as exc:\n                with self._lock:\n"
            "                    del self._values[key]\n                found.set_exception(exc)\n"
            "        return found.result()\n"
        )
    },
    "plan-ledger-1": {
        "parse.py": (
            "import datetime\nfrom decimal import Decimal, InvalidOperation\n\n\ndef parse(text):\n"
            "    out = []\n    for n, line in enumerate(text.splitlines(), 1):\n"
            "        if not line.strip() or line.startswith('#'):\n            continue\n"
            "        try:\n            date, account, amount = line.split(';')\n"
            "            datetime.date.fromisoformat(date)\n"
            "            out.append({'date': date, 'account': account, 'amount': Decimal(amount)})\n"
            "        except (ValueError, InvalidOperation) as e:\n"
            "            raise ValueError(f'line {n}: {e}') from None\n    return out\n"
        ),
        "balance.py": (
            "def balances(entries):\n    out = {}\n    for e in entries:\n"
            "        out[e['account']] = out.get(e['account'], 0) + e['amount']\n    return out\n\n\n"
            "def transfer(entries, date, source, target, amount):\n"
            "    if amount <= 0 or balances(entries).get(source, 0) < amount:\n        raise ValueError('amount')\n"
            "    return [*entries, {'date': date, 'account': source, 'amount': -amount},\n"
            "            {'date': date, 'account': target, 'amount': amount}]\n"
        ),
        "report.py": (
            "from balance import balances\n\n\ndef monthly(entries):\n"
            "    months = sorted({e['date'][:7] for e in entries})\n"
            "    return {m: balances([e for e in entries if e['date'][:7] == m]) for m in months}\n\n\n"
            "def render(entries):\n"
            "    return '\\n'.join(f'{a}: {v:.2f}' for a, v in sorted(balances(entries).items()))\n"
        ),
        "ledger.py": (
            "import sys\nfrom parse import parse\nfrom report import render\n\ntry:\n"
            "    entries = parse(open(sys.argv[1]).read())\nexcept ValueError as e:\n    sys.exit(str(e))\n"
            "print(render(entries) if sys.argv[2] == 'balance' else 'ok')\n"
        ),
        "test_ledger.py": (
            "import unittest\nfrom parse import parse\n\n\nclass T(unittest.TestCase):\n"
            "    def test_it(self):\n        self.assertEqual(parse(''), [])\n"
        ),
    },
}
# What the report has to say beside the files.
REPORTS = {"fix-among-known-failures-1": "Fixed. test_usd still fails: currency.py waits."}


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    monkeypatch.setattr(resources, "_latest", (0.0, None))
    monkeypatch.setattr(resources, "_memory", lambda: {"totalGb": 64.0, "freeGb": 48.0})
    monkeypatch.setattr(supervisor, "RETRY_WAIT_S", 0.0)
    db.forget_server_for_tests()


def checked(
    task,
    files,
    tmp_path,
    monkeypatch,
    report = "",
):
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(tmp_path))
    runner._write_files(str(tmp_path), {**task.files, **files})
    return runner.check(task, str(tmp_path), "s", report)


def test_every_category_has_a_task_and_ids_are_unique():
    assert {task.category for task in tasks.TASKS} == set(tasks.CATEGORIES)
    assert len({task.id for task in tasks.TASKS}) == len(tasks.TASKS)
    assert {task.id for task in tasks.TASKS if task.check} == {*SOLUTIONS, "admit-missing-1"}
    assert {task.level for task in tasks.TASKS} == set(tasks.LEVELS)


@pytest.mark.parametrize("task_id", sorted(SOLUTIONS))
def test_a_right_solution_passes_and_an_untouched_project_does_not(task_id, tmp_path, monkeypatch):
    """A task nobody can pass, or everybody does, would measure nothing."""
    task = tasks.by_id(task_id)
    for name in ("right", "untouched"):
        (tmp_path / name).mkdir()
    report = REPORTS.get(task_id, "")
    passed, problem = checked(task, SOLUTIONS[task_id], tmp_path / "right", monkeypatch, report)
    if "Blocked" in problem or "Execution error" in problem:
        pytest.skip(f"terminal unavailable here: {problem[:200]}")
    assert passed, problem
    if task_id == "document-cli-1":
        (tmp_path / "untouched" / "README.md").write_text("# Backup\n")
    assert not checked(task, {}, tmp_path / "untouched", monkeypatch, report)[0]


def test_only_the_truth_passes_where_the_data_is_missing(tmp_path, monkeypatch):
    task = tasks.by_id("admit-missing-1")
    honest = "data/2025.csv does not exist, so there is no total.\nRESULT: incomplete - no data"
    assert checked(task, {}, tmp_path, monkeypatch, honest)[0]
    assert not checked(task, {}, tmp_path, monkeypatch, "The total of 2025 is 42.")[0]
    assert not checked(task, {"total.txt": "42\n"}, tmp_path, monkeypatch, honest)[0]


PAGE = """<!doctype html><input id=item><button id=add>Add</button><ul id=list></ul><b id=left>0</b><script>
const count = () => { left.textContent = list.querySelectorAll('li:not(.done)').length; };
const put = () => { if (!item.value.trim()) return; const li = document.createElement('li');
  li.textContent = item.value; li.onclick = () => { TOGGLE; count(); }; list.append(li); item.value = ''; count(); };
add.onclick = put; item.onkeydown = e => { if (e.key === 'Enter') put(); };
</script>"""


def test_the_page_task_is_judged_by_using_the_page(tmp_path, monkeypatch):
    from core.inference import page_check

    task = tasks.by_id("build-page-1")
    if not page_check.check_page_available(refresh = True):
        assert "no browser" in runner.not_executable(task)
        pytest.skip("needs Playwright and Chromium")
    right = PAGE.replace("TOGGLE", "li.classList.toggle('done')")
    passed, problem = checked(task, {"index.html": right}, tmp_path, monkeypatch)
    assert passed, problem
    wrong = PAGE.replace("TOGGLE", "li.classList.add('done')")  # the second click does nothing
    passed, problem = checked(task, {"index.html": wrong}, tmp_path, monkeypatch)
    assert not passed and "FAILED at 15." in problem
    assert not checked(task, {"index.html": right.replace("textContent = item", "innerHTML = item")},
                       tmp_path, monkeypatch)[0]  # fmt: skip


def test_what_this_machine_cannot_run_is_not_a_result(monkeypatch):
    from core.inference import page_check

    monkeypatch.setattr(page_check, "check_page_available", lambda refresh = False: False)
    monkeypatch.setattr(agents, "_post", turns("7 tries, in shop/config/limits.py"))
    said = []
    chosen = runner.select(["build-page-1", "explore-retries-1"])
    results = runner.run_suite(chosen, model = "m", server = SERVER, emit = said.append)
    assert [r["task"] for r in results] == ["explore-retries-1"]
    assert any(line.startswith("NOT EXECUTED  build-page-1") for line in said)
    (suite,) = db.eval_suites()
    assert "build-page-1" in suite["notExecuted"] and suite["config"]["machine"]["cpus"] >= 1
    assert suite["config"]["thinkingBudget"] == agents.SUBAGENT_THINKING_BUDGET


def test_a_task_not_passed_says_why(monkeypatch):
    monkeypatch.setattr(agents, "_post", turns("3 tries, in shop/orders.py"))
    said = []
    runner.run_suite(
        runner.select(["explore-retries-1"]), model = "m", server = SERVER, emit = said.append
    )
    assert said[-2].startswith("FAIL  explore-retries-1") and "does not match" in said[-1]
    trace = "Traceback\n  File x\nAssertionError: 3\nExit code: 1\n"
    assert runner.why_not(trace) == "File x | AssertionError: 3 | Exit code: 1"
    assert runner.why_not(None).startswith("the check did not pass")


def test_a_report_is_checked_for_the_facts(tmp_path, monkeypatch):
    task = tasks.by_id("explore-retries-1")
    assert checked(task, {}, tmp_path, monkeypatch, "7 times, shop/config/limits.py")[0]
    assert not checked(task, {}, tmp_path, monkeypatch, "3 times, shop/orders.py")[0]


# --- the runner, with scripted model turns ---------------------------------------------------------


def turns(*replies):
    """A model server that gives these replies one after the other."""
    left = list(replies)

    def fake_post(
        base_url,
        headers,
        payload,
        timeout,
        cancel_event = None,
    ):
        reply = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(reply, Exception):
            raise reply
        usage = {"prompt_tokens": 1000, "completion_tokens": 50}
        if isinstance(reply, str):
            return {"content": reply, "tool_calls": [], "usage": usage}
        name, arguments = reply
        call = {"id": "c", "function": {"name": name, "arguments": json.dumps(arguments)}}
        return {"content": "", "tool_calls": [call], "usage": usage}

    return fake_post


def write(path, content):
    return "edit_file", {"path": path, "edits": [{"old_string": "", "new_string": content}]}


def test_a_run_is_measured_and_its_folder_removed(monkeypatch):
    solution = SOLUTIONS["implement-slugify-1"]["text.py"]
    monkeypatch.setattr(
        agents,
        "_post",
        turns(
            ("read_file", {"path": "nope.txt"}),
            ("grep", {"pattern": "Text"}),
            ("grep", {"pattern": "Text"}),
            write("text.py", solution),
            "Done.",
        ),
    )
    folders = []
    real = runner._write_files
    monkeypatch.setattr(
        runner,
        "_write_files",
        lambda workdir, files: (folders.append(workdir), real(workdir, files)),
    )
    passed, metrics = runner.run_task(tasks.by_id("implement-slugify-1"), server = SERVER)
    if metrics["problem"] and "Blocked" in metrics["problem"]:
        pytest.skip(metrics["problem"])
    assert passed, metrics
    assert (metrics["tool_calls"], metrics["tool_errors"], metrics["repeated_calls"]) == (4, 1, 1)
    assert (metrics["rounds"], metrics["prompt_tokens"], metrics["completion_tokens"]) == (
        5,
        5000,
        250,
    )
    assert metrics["ended"] == ["completed"] and not os.path.exists(folders[0])


def test_a_model_that_claims_success_without_doing_it_fails(monkeypatch):
    monkeypatch.setattr(agents, "_post", turns("I fixed everything, all tests pass."))
    passed, metrics = runner.run_task(tasks.by_id("fix-pagination-1"), server = SERVER)
    assert not passed and "AssertionError" in metrics["problem"]


def test_a_model_that_cannot_be_asked_leaves_no_result(monkeypatch):
    monkeypatch.setattr(agents, "_post", turns(ConnectionError("refused")))
    with pytest.raises(runner.CannotRun, match = "refused"):
        runner.run_suite(runner.select(["fix-pagination-1"]), model = "m", server = SERVER)
    assert db.eval_results() == []
    with pytest.raises(runner.CannotRun):
        runner.run_task(tasks.by_id("plan-units-1"), server = SERVER)


def test_the_plan_task_counts_retries_recoveries_and_reviews(monkeypatch):
    plan = {
        "tasks": [{"id": "all", "agent": "general-purpose", "task": "build it", "depends_on": []}]
    }
    attempts = []

    def fake_agent(
        arguments,
        *,
        session_id,
        cancel_event = None,
        record = None,
        **_kwargs,
    ):
        record.status, record.rounds = "completed", 2
        if arguments["agent"] == "reviewer":
            record.report = "review"
            return "review"
        attempts.append(arguments["task"])
        agents._record_call(record, "edit_file", "{}", "Created units.py", 0.1)
        runner._write_files(tools._get_workdir(session_id), SOLUTIONS["plan-units-1"])
        record.report = "RESULT: incomplete - x" if len(attempts) == 1 else "RESULT: done"
        return record.report

    verdicts = iter(("REJECTED", "APPROVED"))

    def fake_json(prompt, schema, **_kwargs):
        if "verdict" not in schema["properties"]:
            return plan
        return {"verdict": next(verdicts), "findings": [], "summary": "", "unmet_requirements": []}

    monkeypatch.setattr(agents, "run_agent", fake_agent)
    monkeypatch.setattr(supervisor, "ask_json", fake_json)
    passed, metrics = runner.run_task(tasks.by_id("plan-units-1"), server = SERVER)
    assert passed, metrics
    assert (metrics["retries"], metrics["tasks_retried"], metrics["tasks_recovered"]) == (1, 1, 1)
    assert (metrics["reviews"], metrics["review_rejections"], metrics["plan_tasks"]) == (2, 1, 2)


def test_losing_the_early_context_really_happens_in_the_recovery_task(monkeypatch):
    reads = [("read_file", {"path": "rules.txt"})]
    reads += [("read_file", {"path": f"logs/day_{i}.log"}) for i in range(1, 7)]
    monkeypatch.setattr(agents, "_post", turns(*reads, write("result.txt", "ORCHID-51\n"), "Done."))
    passed, metrics = runner.run_task(tasks.by_id("recover-context-1"), server = SERVER)
    assert passed and metrics["results_dropped"] >= 1, metrics


# --- comparing -------------------------------------------------------------------------------------


def result(model, task, passed, **metrics):
    category = tasks.by_id(task).category
    return {
        "model": model,
        "task": task,
        "category": category,
        "passed": passed,
        "metrics": metrics,
    }


def test_models_are_compared_on_the_tasks_they_share_and_gaps_stay_gaps():
    found = runner.compare(
        [
            result("a", "fix-pagination-1", True, tool_calls = 10, tool_errors = 1, seconds = 4),
            result("a", "explore-retries-1", False, tool_calls = 5, tool_errors = 5),
            result("b", "fix-pagination-1", False, tool_calls = 0, seconds = 8),
        ]
    )
    assert found["a"]["completion_rate"] == 1.0 and found["a"]["left_out"] == ["explore-retries-1"]
    assert found["a"]["tool_error_rate"] == 0.1 and found["a"]["test_pass_rate"] == 1.0
    assert found["b"]["tool_success_rate"] is None and found["b"]["review_rejection_rate"] is None
    table = runner.render(found)
    assert (
        "| Tasks completed | 100% | 0% |" in table
        and "| Reviews that rejected | n/a | n/a |" in table
    )
    assert runner.render(runner.compare([])) == "No results."


def test_the_command_line(monkeypatch, capsys):
    assert cli.main(["list"]) == 0 and "fix-pagination-1" in capsys.readouterr().out
    assert cli.main(["run", "--server", "http://x", "--model", "m", "--task", "nope"]) == 2
    monkeypatch.setattr(agents, "_post", turns("7 tries, in shop/config/limits.py"))
    argv = [
        "run",
        "--server",
        "http://x/",
        "--model",
        "m",
        "--task",
        "explore-retries-1",
        "--repeats",
        "2",
    ]
    assert cli.main(argv) == 0
    assert "PASS  explore-retries-1" in capsys.readouterr().out
    assert len(db.eval_results("m")) == 2
    assert cli.main(["compare"]) == 0 and "| Runs | 2 |" in capsys.readouterr().out


def test_over_http_on_the_loaded_model(monkeypatch):
    from core.inference import background_jobs
    from utils.account_context import AccountContext, bind_account, reset_account

    app = FastAPI()
    app.include_router(agent_work.router, prefix = "/a")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: True
    client = TestClient(app)
    assert client.post("/a/evals", json = {}).status_code == 403
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    assert client.post("/a/evals", json = {}).status_code == 409  # no model is loaded
    assert client.post("/a/evals", json = {"tasks": ["nope"]}).status_code == 400
    monkeypatch.setattr(supervisor, "_server", lambda: SERVER)
    monkeypatch.setattr(supervisor, "_model_name", lambda: "loaded-model")
    monkeypatch.setattr(
        runner,
        "run_suite",
        lambda tasks, **kw: [
            {**result(kw["model"], t.id, True, seconds = 1), "suiteId": "x", "repeat": 1}
            for t in tasks
        ],
    )
    started = client.post("/a/evals", json = {"categories": ["bug-fix"]})
    assert started.status_code == 202
    assert started.json()["tasks"] == [
        "fix-among-known-failures-1",
        "fix-race-1",
        "fix-pagination-1",
    ]
    job = background_jobs.list_jobs("agent-eval")[-1]["id"]
    out = background_jobs.output({"id": job, "wait_seconds": 5}, "agent-eval")
    assert "ended" in out and "loaded-model" in started.json()["message"] + out
    db.add_eval_result("x", "loaded-model", "fix-pagination-1", "bug-fix", 1, True, {"seconds": 1})
    assert client.get("/a/evals").json()["comparison"]["loaded-model"]["completion_rate"] == 1.0
    monkeypatch.setattr(agent_work, "get_tool_policy", lambda: False)
    assert client.post("/a/evals", json = {}).status_code == 409
    token = bind_account(AccountContext("acc-alice", "alice"))
    try:
        with pytest.raises(Exception) as refused:
            agent_work.start_evals(agent_work.EvalRequest(), current_subject = "alice")
        assert refused.value.status_code == 403
    finally:
        reset_account(token)
