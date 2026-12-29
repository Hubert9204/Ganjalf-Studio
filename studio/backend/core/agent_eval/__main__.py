# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the benchmark from the command line, in studio/backend:

    python -m core.agent_eval list
    python -m core.agent_eval run --server http://127.0.0.1:8080 --model qwen3-coder [--category bug-fix]
    python -m core.agent_eval run --server http://127.0.0.1:8080 --model qwen3-coder --case case.json
    python -m core.agent_eval compare [--model A --model B]

``--server`` is a llama-server (or another server with /v1/chat/completions and tool calls). For the
model loaded in Studio use POST /api/agent-work/evals instead.
"""

from __future__ import annotations

import argparse
import os
import sys


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(
        prog = "python -m core.agent_eval", description = "Agent benchmark"
    )
    commands = parser.add_subparsers(dest = "command", required = True)
    commands.add_parser("list", help = "the tasks")
    run = commands.add_parser("run", help = "run tasks against a model server and store the results")
    run.add_argument("--server", required = True, help = "base URL, without /v1")
    run.add_argument("--model", required = True, help = "the name the results are stored under")
    run.add_argument("--task", action = "append", default = [])
    run.add_argument("--category", action = "append", default = [])
    run.add_argument(
        "--case", action = "append", default = [], help = "a case downloaded from a reported answer"
    )
    run.add_argument("--repeats", type = int, default = 1)
    compare = commands.add_parser("compare", help = "stored results side by side")
    compare.add_argument("--model", action = "append", default = [])
    options = parser.parse_args(argv)

    from core.agent_eval import cases, runner
    from core.agent_eval.tasks import TASKS
    from storage import agent_work_db as db

    if options.command == "list":
        for task in TASKS:
            print(f"{task.level}  {task.category:18} {task.id}")
        return 0
    if options.command == "compare":
        results = [r for r in db.eval_results() if not options.model or r["model"] in options.model]
        print(runner.render(runner.compare(results)))
        return 0
    # The key never goes on the command line, where other users of the machine can read it.
    key = os.environ.get("GANJALF_EVAL_API_KEY")
    server = (options.server.rstrip("/"), {"Authorization": f"Bearer {key}"} if key else None)
    try:
        tasks = [cases.read_file(path) for path in options.case]
        if options.task or options.category or not tasks:
            tasks += runner.select(options.task, options.category)
        results = runner.run_suite(
            tasks, model = options.model, server = server, repeats = max(1, options.repeats)
        )
    except (OSError, ValueError, runner.CannotRun) as exc:
        print(f"Not run: {exc}", file = sys.stderr)
        return 2
    compared = runner.compare(results)
    if compared:
        print()
        print(runner.render(compared))
    return 0


if __name__ == "__main__":
    sys.exit(main())
