# SPDX-License-Identifier: AGPL-3.0-only

from .factory_base import Factory, seeder

TASK = "agent-task-matrix-step"
COMMAND = "agent-job-matrix-command"
GOAL = "agent-run-matrix-goal"
EVENT = "agent-trace-matrix-event"


@seeder("agent-task")
def seed_agent_task(account) -> dict[str, str]:
    """A step a stopped server left behind, waiting for its owner's decision."""
    from storage import agent_work_db as db
    from utils.account_context import run_as

    def seed() -> str:
        (task_id,) = db.save_list(
            db.Scope("agent-task-matrix"), [{"content": TASK, "status": "in_progress"}]
        )
        with db.connect() as conn:
            conn.execute("UPDATE agent_tasks SET server_id = 'gone' WHERE id = ?", (task_id,))
        db.recover()
        return task_id

    return {"task_id": run_as(account, seed)}


@seeder("agent-job")
def seed_agent_job(account) -> dict[str, str]:
    from storage import agent_work_db as db
    from utils.account_context import run_as

    run_as(account, db.add_job, 4711, db.Scope("agent-job-matrix"), COMMAND)
    return {"job_id": "bg4711"}


@seeder("agent-run")
def seed_agent_run(account) -> dict[str, str]:
    from storage import agent_work_db as db
    from utils.account_context import run_as

    run_as(account, db.create_run, "run-matrix", db.Scope("agent-run-matrix"), GOAL, {}, [])
    return {"run_id": "run-matrix"}


@seeder("agent-run-interrupted")
def seed_interrupted_run(account) -> dict[str, str]:
    """A plan a stopped server left behind, which only its owner may give up."""
    from storage import agent_work_db as db
    from utils.account_context import run_as

    def seed() -> None:
        db.create_run("run-matrix-cut", db.Scope("agent-run-matrix"), GOAL, {}, [])
        with db.connect() as conn:
            conn.execute("UPDATE agent_runs SET server_id = 'gone' WHERE id = 'run-matrix-cut'")
        db.recover()

    run_as(account, seed)
    return {"run_id": "run-matrix-cut"}


@seeder("agent-trace")
def seed_agent_trace(account) -> dict[str, str]:
    from storage import agent_work_db as db
    from utils.account_context import run_as

    def seed() -> None:
        db.open_trace(
            "trace-matrix",
            db.Scope("agent-trace-matrix"),
            kind = "plan",
            request_id = None,
            run_id = None,
            model = None,
        )
        db.add_trace_event("trace-matrix", {"kind": "tool", "name": EVENT})

    run_as(account, seed)
    return {"trace_id": "trace-matrix"}


FACTORIES = {
    "routes.agent_work:GET:/runs/{run_id}": Factory("agent-run", fragment = GOAL, absent = GOAL),
    "routes.agent_work:POST:/runs/{run_id}/close": Factory(
        "agent-run-interrupted", fragment = '"status":"cancelled"', absent = GOAL
    ),
    "routes.agent_work:GET:/traces/{trace_id}": Factory(
        "agent-trace", fragment = EVENT, absent = EVENT
    ),
    "routes.agent_work:POST:/tasks/{task_id}/decide": Factory(
        "agent-task", {"decision": "resume"}, fragment = '"status":"pending"', absent = TASK
    ),
    "routes.agent_work:GET:/jobs/{job_id}": Factory("agent-job", fragment = COMMAND, absent = COMMAND),
}

SKIPPED: dict[str, str] = {}
