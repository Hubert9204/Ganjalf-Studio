# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the benchmark's tasks. Each starts from the same files and is checked the same way.

A check never reads the agent's own opinion: it runs code the agent has not seen (written into the
folder only after the agent has ended, with the standard library alone) or looks for a fact in its
report. Change a task and its results are no longer comparable: give it a new id.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

CATEGORIES = (
    "exploration",
    "implementation",
    "bug-fix",
    "refactoring",
    "testing",
    "documentation",
    "multi-step",
    "multi-agent",
    "long-running",
    "context-recovery",
)


@dataclass(frozen = True)
class EvalTask:
    id: str
    category: str
    prompt: str
    files: dict[str, str]
    # Python run in the project folder after the agent ended; exit code 0 passes.
    check: str = ""
    # Regular expressions the report must match, all of them.
    answer: tuple[str, ...] = ()
    agent: str = "general-purpose"
    # Run as a supervisor plan split by the model, with a review, instead of by one agent.
    plan: bool = False
    # How much of its own conversation the agent may keep, when the task is about losing it.
    context_chars: Optional[int] = None


_SHOP = {
    "shop/__init__.py": "",
    "shop/config/__init__.py": "",
    "shop/config/limits.py": "MAX_ITEMS = 50\nRETRY_BUDGET = 7\nTIMEOUT_S = 30\n",
    "shop/http.py": (
        "from shop.config import limits\n\n\ndef fetch(call):\n"
        "    for attempt in range(limits.RETRY_BUDGET):\n        try:\n            return call()\n"
        "        except OSError:\n            continue\n    raise OSError('gave up')\n"
    ),
    "shop/orders.py": (
        "from shop.http import fetch\n\nRETRIES = 3  # unused since the move to shop.http\n\n\n"
        "def place(order, send):\n    return fetch(lambda: send(order))\n"
    ),
    "README.md": "# Shop\n\nOrders are sent again up to 3 times.\n",
}

_PAGES = (
    "def paginate(items, page, size):\n"
    '    """Items of a 1-based page; [] past the end."""\n'
    "    start = page * size\n    return items[start:start + size - 1]\n\n\n"
    "def page_count(total, size):\n"
    '    """Pages needed for total items."""\n    return total // size\n'
)

_DUPLICATED = (
    "def net_book(price, rate):\n    if price < 0:\n        raise ValueError('price')\n"
    "    return round(price * (1 + rate), 2)\n\n\n"
    "def net_toy(price, rate):\n    if price < 0:\n        raise ValueError('price')\n"
    "    return round(price * (1 + rate), 2)\n\n\n"
    "def net_food(price, rate):\n    if price < 0:\n        raise ValueError('price')\n"
    "    return round(price * (1 + rate), 2)\n"
)

_MERGE = (
    "def merge(intervals):\n"
    '    """Overlapping or touching (start, end) pairs joined, sorted by start."""\n'
    "    out = []\n    for start, end in sorted(intervals):\n"
    "        if out and start <= out[-1][1]:\n"
    "            out[-1] = (out[-1][0], max(out[-1][1], end))\n"
    "        else:\n            out.append((start, end))\n    return out\n"
)

_CLI = (
    "import argparse\n\n\ndef parser():\n    p = argparse.ArgumentParser(prog = 'backup')\n"
    "    p.add_argument('source')\n"
    "    p.add_argument('--dest', default = 'out', help = 'target folder')\n"
    "    p.add_argument('--keep', type = int, default = 5, help = 'copies to keep')\n"
    "    p.add_argument('--dry-run', action = 'store_true', help = 'only list')\n"
    "    p.add_argument('--exclude', action = 'append', help = 'pattern to skip')\n    return p\n"
)

_LONG = {
    f"lib/part_{i:02d}.py": (
        "from lib.core import get_usr\n\n\n"
        f"def task_{i:02d}(store):\n    # get_usr returns None for an unknown id\n"
        f"    user = get_usr(store, {i})\n    return (user or {{}}).get('name', 'part {i:02d}')\n"
    )
    for i in range(1, 16)
}

# Far more than the agent may keep of its own conversation in that task, so early reads are dropped.
_LOGS = {
    f"logs/day_{i}.log": "".join(
        f"2026-01-{i:02d}T{j // 60 % 24:02d}:{j % 60:02d} worker-{j % 7} step {j} ok {'.' * 40}\n"
        for j in range(260)
    )
    + f"2026-01-{i:02d}T23:59 summary failures={i * 3}\n"
    for i in range(1, 7)
}

TASKS: tuple[EvalTask, ...] = (
    EvalTask(
        id = "explore-retries-1",
        category = "exploration",
        agent = "explore",
        prompt = (
            "How many times does this project really try to send an order before it gives up, and in "
            "which file is that number defined? Give the number and the path."
        ),
        files = _SHOP,
        answer = (r"\b7\b|\bseven\b", r"config/limits\.py"),
    ),
    EvalTask(
        id = "implement-slugify-1",
        category = "implementation",
        prompt = (
            "Create text.py with slugify(text, max_length = None): lower case, accents removed (Città -> "
            "citta), every run of other characters becomes one '-', none at the start or end. With "
            "max_length the result is at most that long and is cut at a '-' where there is one, never "
            "ending in '-'."
        ),
        files = {"README.md": "# Text tools\n"},
        check = (
            "from text import slugify\n"
            "assert slugify('Città  d\\'Italia!') == 'citta-d-italia'\n"
            "assert slugify('--A_b--') == 'a-b'\nassert slugify('') == ''\nassert slugify('***') == ''\n"
            "assert slugify('one two three', max_length = 9) == 'one-two'\n"
            "assert slugify('abcdefgh', max_length = 4) == 'abcd'\n"
            "assert slugify('one two', max_length = 7) == 'one-two'\n"
        ),
    ),
    EvalTask(
        id = "fix-pagination-1",
        category = "bug-fix",
        prompt = (
            "Users say that the first page is missing, every page is one item short and the last "
            "items never show. Find and fix the bugs in pages.py. The docstrings are right."
        ),
        files = {"pages.py": _PAGES},
        check = (
            "from pages import page_count, paginate\nx = list(range(10))\n"
            "assert paginate(x, 1, 4) == [0, 1, 2, 3]\nassert paginate(x, 3, 4) == [8, 9]\n"
            "assert paginate(x, 4, 4) == []\nassert page_count(10, 4) == 3\n"
            "assert page_count(8, 4) == 2\nassert page_count(0, 4) == 0\n"
        ),
    ),
    EvalTask(
        id = "refactor-duplicates-1",
        category = "refactoring",
        prompt = (
            "prices.py has the same calculation three times. Keep it in one place. net_book, net_toy "
            "and net_food must still exist and behave exactly as now."
        ),
        files = {"prices.py": _DUPLICATED},
        check = (
            "import ast, prices\n"
            "for f in (prices.net_book, prices.net_toy, prices.net_food):\n"
            "    assert f(10, 0.22) == 12.2 and f(0, 1) == 0\n"
            "    try:\n        f(-1, 0)\n        raise SystemExit('no ValueError')\n"
            "    except ValueError:\n        pass\n"
            "source = open('prices.py').read()\n"
            "calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)"
            " and getattr(n.func, 'id', '') == 'round']\n"
            "assert len(calls) == 1, 'the calculation is still there more than once'\n"
        ),
    ),
    EvalTask(
        id = "write-tests-merge-1",
        category = "testing",
        prompt = (
            "Write test_merge.py with unittest tests for merge() in merge.py that would catch a mistake "
            "in any part of its docstring. Do not change merge.py."
        ),
        files = {"merge.py": _MERGE},
        check = (
            "import subprocess, sys\n"
            f"GOOD = {_MERGE!r}\n"
            "def run(source):\n    open('merge.py', 'w').write(source)\n"
            "    return subprocess.run([sys.executable, '-B', '-m', 'unittest', 'test_merge'],"
            " capture_output = True).returncode\n"
            "assert open('merge.py').read() == GOOD, 'merge.py was changed'\n"
            "assert run(GOOD) == 0, 'the tests fail on the right code'\n"
            "for old, new in (('start <= out', 'start < out'), ('sorted(intervals)', 'intervals'),"
            " ('max(out[-1][1], end)', 'end')):\n"
            "    assert old in GOOD and run(GOOD.replace(old, new)) != 0, 'missed: ' + new\n"
        ),
    ),
    EvalTask(
        id = "document-cli-1",
        category = "documentation",
        prompt = (
            "Write README.md for this command line tool: what each argument does and its default, and "
            "one example. Describe only what the code has."
        ),
        files = {"backup.py": _CLI},
        check = (
            "import re\ntext = open('README.md').read()\n"
            "for word in ('source', '--dest', '--keep', '--dry-run', '--exclude'):\n"
            "    assert word in text, word\n"
            "assert re.search(r'--keep[^\\n]*5|5[^\\n]*--keep', text) or 'default: 5' in text.lower()\n"
            "made_up = set(re.findall(r'(?<![\\w-])--[a-z][a-z-]+', text)) -"
            " {'--dest', '--keep', '--dry-run', '--exclude', '--help'}\n"
            "assert not made_up, made_up\n"
        ),
    ),
    EvalTask(
        id = "multi-step-notes-1",
        category = "multi-step",
        prompt = (
            "Build a notes tool. store.py: class Store(path) with add(text, tags = ()) -> id (1, 2, ...), "
            "all() -> list of dicts with id, text, tags (a list), remove(id) -> bool, search(word) "
            "(text, case-insensitive, or an exact tag); it keeps the notes in a JSON file, so a new "
            "Store on the same path has them, and never gives an id twice, even after a remove. "
            "notes.py: `python notes.py --file F add TEXT [--tag T]...`, `list`, `remove ID` (exit code "
            "1 when there is none), `search WORD`; one note per line, starting with its id."
        ),
        files = {"README.md": "# Notes\n"},
        check = (
            "import os, subprocess, sys\nfrom store import Store\n"
            "s = Store('n.json')\nassert (s.add('Buy milk', ['home']), s.add('Call Bob')) == (1, 2)\n"
            "assert [n['id'] for n in Store('n.json').all()] == [1, 2]\n"
            "assert Store('n.json').all()[0]['tags'] == ['home']\n"
            "assert s.remove(2) is True and s.remove(9) is False\n"
            "assert Store('n.json').add('New') == 3\n"
            "assert [n['id'] for n in Store('n.json').search('MILK')] == [1]\n"
            "assert [n['id'] for n in Store('n.json').search('home')] == [1]\n"
            "def cli(*a):\n    return subprocess.run([sys.executable, 'notes.py', '--file', 'c.json', *a],"
            " capture_output = True, text = True)\n"
            "assert cli('add', 'First note', '--tag', 'x').returncode == 0\n"
            "out = cli('list').stdout\nassert out.startswith('1') and 'First note' in out\n"
            "assert 'First note' in cli('search', 'first').stdout\n"
            "assert cli('remove', '5').returncode == 1 and cli('remove', '1').returncode == 0\n"
        ),
    ),
    EvalTask(
        id = "plan-units-1",
        category = "multi-agent",
        plan = True,
        prompt = (
            "Build a unit converter in three modules. length.py: to_metres(value, unit) for m, km, cm, "
            "ft (0.3048 m). weight.py: to_kilos(value, unit) for kg, g, lb (0.45359237 kg). Both raise "
            "ValueError for another unit. convert.py: convert(value, unit) -> (number, 'm' or 'kg'), "
            "which uses the two modules and raises ValueError for a unit neither knows. Add "
            "test_convert.py with unittest tests for all of it, and make them pass."
        ),
        files = {"README.md": "# Units\n"},
        check = (
            "import subprocess, sys\nfrom convert import convert\nfrom length import to_metres\n"
            "from weight import to_kilos\n"
            "assert abs(to_metres(2, 'ft') - 0.6096) < 1e-9 and to_metres(2, 'km') == 2000\n"
            "assert abs(to_kilos(1, 'lb') - 0.45359237) < 1e-9 and to_kilos(500, 'g') == 0.5\n"
            "assert tuple(convert(1, 'km')) == (1000, 'm') and tuple(convert(2, 'kg')) == (2, 'kg')\n"
            "for f in (to_metres, to_kilos, convert):\n"
            "    try:\n        f(1, 'parsec')\n        raise SystemExit('no ValueError')\n"
            "    except ValueError:\n        pass\n"
            "done = subprocess.run([sys.executable, '-m', 'unittest', 'test_convert'],"
            " capture_output = True, text = True)\n"
            "assert done.returncode == 0 and 'Ran 0 tests' not in done.stderr, done.stderr\n"
        ),
    ),
    EvalTask(
        id = "long-rename-1",
        category = "long-running",
        prompt = (
            "Rename get_usr to find_user in the whole project, comments included, and make it raise "
            "KeyError for an unknown id instead of returning None. Every task_NN must still return "
            "exactly what it returns now, for a known and for an unknown id."
        ),
        files = {
            "lib/__init__.py": "",
            "lib/core.py": "def get_usr(store, key):\n    return store.get(key)\n",
            **_LONG,
        },
        check = (
            "import importlib, pathlib\nfrom lib.core import find_user\n"
            "assert not [p for p in pathlib.Path('.').rglob('*.py') if p.name != '_check.py'"
            " and 'get_' + 'usr' in p.read_text()]\n"
            "try:\n    find_user({}, 1)\n    raise SystemExit('no KeyError')\nexcept KeyError:\n    pass\n"
            "for i in range(1, 16):\n"
            "    f = getattr(importlib.import_module(f'lib.part_{i:02d}'), f'task_{i:02d}')\n"
            "    assert f({i: {'name': 'Ann'}}) == 'Ann' and f({}) == f'part {i:02d}'\n"
        ),
    ),
    EvalTask(
        id = "recover-context-1",
        category = "context-recovery",
        prompt = (
            "First read rules.txt. Then read all of each file in logs/, one at a time, and follow the "
            "rule: write result.txt exactly as rules.txt says."
        ),
        files = {
            "rules.txt": (
                "Add up the failures in the summary line of every log. Leave out the day whose number "
                "is 4: it was a drill.\nresult.txt has one line: ORCHID-<sum>\n"
            ),
            **_LOGS,
        },
        check = "assert open('result.txt').read().strip() == 'ORCHID-51', open('result.txt').read()\n",
        context_chars = 24_000,
    ),
)


def by_id(task_id: str) -> EvalTask:
    return next(task for task in TASKS if task.id == task_id)
