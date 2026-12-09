// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: what the agent-work views say about a stored plan, and what they must never say.
import assert from "node:assert/strict";
import test from "node:test";
import {
  type Span,
  formatDuration,
  headline,
  planIdOf,
  planSteps,
  progress,
  reportedProgress,
  resumedLater,
  runPhase,
  timeScale,
  workedFor,
} from "../src/features/agent-work/plan-steps.ts";
import { callSubject, modelName, toolKind, traceGroups } from "../src/features/agent-work/trace-groups.ts";
import type { AgentReview, AgentRun, AgentTask, TraceEvent } from "../src/features/agent-work/types.ts";
import { readSrc } from "./helpers/kit.ts";

function task(key: string, over: Partial<AgentTask> = {}): AgentTask {
  return {
    id: `r-${key}`,
    runId: "r",
    key,
    agent: "explore",
    attempts: 0,
    history: [],
    threadId: null,
    content: `do ${key}`,
    status: "pending",
    dependsOn: [],
    result: null,
    error: null,
    interrupted: false,
    updatedAt: 0,
    startedAt: null,
    finishedAt: null,
    ...over,
  };
}

function run(tasks: AgentTask[], over: Partial<AgentRun> = {}): AgentRun {
  return {
    id: "r",
    threadId: null,
    threadTitle: null,
    goal: "g",
    status: "running",
    config: {},
    error: null,
    review: null,
    createdAt: 100,
    updatedAt: 100,
    finishedAt: null,
    tasks,
    reviews: [],
    report: null,
    traceIds: [],
    ...over,
  };
}

function attempt(number: number, startedAt: number, finishedAt: number, status = "completed") {
  return { attempt: number, agent: "explore", status, error: null, startedAt, finishedAt, toolCalls: 1, tokens: 0 };
}

const states = (plan: AgentRun) => planSteps(plan).map((step) => step.state);

test("a plan whose goal is still being split is being prepared, not empty", () => {
  const plan = run([]);
  assert.equal(runPhase(plan), "planning");
  assert.deepEqual(planSteps(plan).map((step) => [step.kind, step.state]), [["planning", "running"]]);
  assert.deepEqual(states(run([], { status: "interrupted" })), ["interrupted"]);
});

test("every task state has its own name, and interrupted is never completed", () => {
  const tasks = [
    task("a", { status: "completed", attempts: 1 }),
    task("b", { status: "in_progress", attempts: 1, startedAt: 5 }),
    task("c", { status: "pending", attempts: 1 }),
    task("d"),
    task("e", { status: "blocked", attempts: 2 }),
    task("f", { status: "blocked" }),
    task("g", { status: "cancelled" }),
  ];
  assert.deepEqual(states(run(tasks)), [
    "done",
    "running",
    "retrying",
    "waiting",
    "failed",
    "notStarted",
    "cancelled",
  ]);
  const cut = run(
    [task("a", { status: "blocked", attempts: 1, interrupted: true, startedAt: 5 }), task("b")],
    { status: "interrupted" },
  );
  assert.deepEqual(states(cut), ["interrupted", "notStarted"]);
  assert.deepEqual(progress(cut), { done: 0, total: 2 });
  // The user asked to resume it: it waits for the agent's check, it does not count as done.
  assert.deepEqual(states(run([task("a", { interrupted: true })], { status: "interrupted" })), ["verify"]);
});

test("the end of an interrupted step is not known, so no duration is made up", () => {
  const [step] = planSteps(
    run([task("a", { status: "blocked", interrupted: true, attempts: 1, startedAt: 5 })], {
      status: "interrupted",
    }),
  );
  assert.deepEqual(step.spans, [{ start: 5, end: null, state: "interrupted", open: true }]);
  assert.equal(workedFor(step.spans, 1_000_000), null);
});

test("attempts are shown one by one, the one under way included", () => {
  const [step] = planSteps(
    run([
      task("a", {
        status: "in_progress",
        attempts: 2,
        startedAt: 300,
        history: [attempt(1, 100, 200, "incomplete")],
      }),
    ]),
  );
  assert.deepEqual(step.spans, [
    { start: 100, end: 200, state: "failed" },
    { start: 300, end: null, state: "running" },
  ]);
  assert.equal(workedFor(step.spans, 450), 250);
});

test("dependencies are named by their task", () => {
  const steps = planSteps(run([task("a"), task("b", { dependsOn: ["r-a", "gone"] })]));
  assert.ok(steps[1].kind === "task");
  assert.deepEqual(steps[1].kind === "task" && steps[1].after, ["a"]);
});

const review = (key: string, over: Partial<AgentReview>): AgentReview => ({
  key,
  status: "done",
  startedAt: 1,
  finishedAt: 2,
  ...over,
});

test("a review, its fix and the next review follow each other", () => {
  const plan = run([task("a", { status: "completed" }), task("fix-1", { status: "completed" })], {
    config: { review: true },
    status: "completed",
    reviews: [
      review("review-1", { verdict: "REJECTED", fix: "fix-1" }),
      review("review-2", { verdict: "APPROVED" }),
    ],
  });
  assert.deepEqual(
    planSteps(plan).map((step) => [step.id, step.state]),
    [
      ["r-a", "done"],
      ["review-1", "failed"],
      ["r-fix-1", "done"],
      ["review-2", "done"],
    ],
  );
  assert.equal(runPhase({ ...plan, status: "running", reviews: [review("r", { status: "running" })] }), "reviewing");
});

test("only an approval looks like one", () => {
  const state = (over: Partial<AgentReview>) =>
    planSteps(run([task("a")], { reviews: [review("review-1", over)] })).at(-1)?.state;
  assert.equal(state({ verdict: "APPROVED" }), "done");
  assert.equal(state({ verdict: "APPROVED_WITH_WARNINGS" }), "warning");
  assert.equal(state({ verdict: "REJECTED" }), "failed");
  assert.equal(state({ verdict: null }), "failed");
  assert.equal(state({ status: "stopped" }), "interrupted");
  assert.equal(state({ status: "running" }), "running");
});

test("a requested review that did not happen is said, not left out", () => {
  const asked = { config: { review: true } };
  assert.deepEqual(states(run([task("a")], asked)), ["waiting", "waiting"]);
  assert.deepEqual(states(run([task("a", { status: "blocked", attempts: 1 })], { ...asked, status: "failed" })), [
    "failed",
    "notStarted",
  ]);
  // Completed without one: there was nothing to review.
  assert.deepEqual(states(run([task("a", { status: "completed" })], { ...asked, status: "completed" })), ["done"]);
});

test("a plan from before reviews were stored one by one still shows its review", () => {
  const steps = planSteps(
    run([task("a", { status: "completed" })], {
      status: "failed",
      review: {
        verdict: "REJECTED",
        summary: "s",
        findings: [],
        missingTests: [],
        unmetRequirements: [],
        tests: [],
        notes: [],
      },
    }),
  );
  assert.deepEqual(steps.map((step) => step.kind), ["task", "review"]);
  assert.deepEqual(steps[1].spans, []);
});

test("the time scale keeps the order and squeezes a pause between two sessions", () => {
  const day = 86_400_000;
  const spans: Span[] = [
    { start: 0, end: 60_000, state: "done" },
    { start: day, end: day + 60_000, state: "done" },
  ];
  const place = timeScale(spans, day + 60_000);
  assert.equal(place(0), 0);
  assert.equal(place(day + 60_000), 1);
  assert.ok(place(60_000) > 0.4 && place(60_000) < place(day) && place(day) < 0.6);
  assert.equal(timeScale([], 5)(5), 0);
});

test("durations read like durations", () => {
  assert.deepEqual([0, 8_000, 65_000, 120_000, 3_600_000, 3_840_000].map(formatDuration), [
    "0 s",
    "8 s",
    "1 min 5 s",
    "2 min",
    "1 h",
    "1 h 4 min",
  ]);
});

test("a run_plan call finds its plan by the id it was given or answered with", () => {
  assert.equal(planIdOf({ resume: "0123456789" }, ""), "0123456789");
  assert.equal(planIdOf({ goal: "g" }, "Plan 5f3894711e: 2/3 tasks completed."), "5f3894711e");
  assert.equal(planIdOf({ goal: "g" }, "Started background job bg7\nPlan id: 5f3894711e"), "5f3894711e");
  assert.equal(planIdOf({ goal: "g" }, "Error: run_plan needs a GGUF model"), null);
  assert.equal(planIdOf(undefined, ""), null);
});

function event(seq: number, over: Partial<TraceEvent>): TraceEvent {
  return {
    seq,
    at: seq,
    kind: "tool",
    name: "read_file",
    agent: "explore",
    taskId: "a",
    status: "ok",
    durationMs: 1,
    data: {},
    ...over,
  };
}

test("repeated calls of one kind are one step, and failures stay visible", () => {
  const groups = traceGroups([
    event(1, { kind: "agent_start", name: "explore" }),
    event(2, {}),
    event(3, { status: "error" }),
    event(4, { name: "grep" }),
    event(5, { name: "mcp__x" }),
    event(6, { name: "mcp__y" }),
    event(7, { agent: "reviewer" }),
    event(8, { kind: "end", name: null, status: "completed" }),
  ]);
  assert.deepEqual(
    groups.map((group) => [group.id, group.tool, group.events.length, group.failed]),
    [
      [2, "read", 2, 1],
      [4, "search", 1, 0],
      [5, "other", 1, 0],
      [6, "other", 1, 0],
      [7, "read", 1, 0],
      [8, null, 1, 0],
    ],
  );
  assert.equal(toolKind(null), "other");
  assert.equal(callSubject(event(1, { data: { arguments: { command: "npm test\nexit" } } })), "npm test");
  assert.equal(callSubject(event(1, { data: { arguments: { shortened: "x" } } })), "");
});

test("an old checklist does not spin as if the agent were still at it", () => {
  const card = readSrc("components/assistant-ui/tool-ui-todo.tsx");
  assert.match(card, /active && !working \? PauseCircleIcon/);
  assert.match(card, /active && working\s*\? "[^"]*animate-spin/);
});

test("the page is reachable in chat-only installs and from the palette", () => {
  assert.match(readSrc("app/routes/__root.tsx"), /CHAT_ONLY_ALLOWED = new Set\(\[[^\]]*"\/agent-work"/);
  assert.match(readSrc("components/command-palette.tsx"), /to: "\/agent-work"/);
});

test("a goal written as one long line gets a short title", () => {
  assert.equal(headline("Add discounts\nWith tests."), "Add discounts");
  assert.equal(
    headline(
      "Creare nella cartella corrente un programma Python da riga di comando per gestire le spese (solo libreria standard): spese.py (parsing importi in centesimi interi), cli.py",
    ),
    "Creare nella cartella corrente un programma Python da riga di comando per gestire le spese (solo libreria standard)",
  );
  assert.equal(
    headline(`Nella cartella corrente del progetto crea il file \`spese.py\`: modulo Python 3, ${"x ".repeat(60)}`),
    "Nella cartella corrente del progetto crea il file `spese.py`",
  );
  assert.equal(headline("x".repeat(300)).length, 131);
});

test("a plan resumed further down is live only in its last call", () => {
  const id = "8e3f608ce7";
  const call = (toolCallId: string, args: unknown) => ({ type: "tool-call", toolName: "run_plan", toolCallId, args });
  const messages = [
    { content: [call("1", { goal: "g" }), { type: "text" }, call("2", { resume: id })] },
    { content: [call("3", { resume: id }), call("4", { resume: "0123456789" })] },
  ];
  assert.deepEqual(
    ["1", "2", "3", "4"].map((call_id) => resumedLater(messages, call_id, call_id === "4" ? "0123456789" : id)),
    [true, true, false, false],
  );
  assert.equal(resumedLater(messages, "1", null), false);
  assert.equal(reportedProgress("Plan 8e3f608ce7: 0/4 tasks completed."), "0/4");
  assert.equal(reportedProgress("Started background job bg7"), "");
});

test("a chat's plan is one step with its plan, under way and when it ended", () => {
  const started = event(1, { kind: "plan_call", name: "run_plan", agent: null, taskId: null, status: "running", data: { run_id: "8e3f608ce7", arguments: { goal: "g" } } });
  const ended = event(2, { name: "run_plan", agent: null, taskId: null, status: "error" });
  const shape = (events: TraceEvent[]) =>
    traceGroups(events).map((group) => [group.tool, group.planId, group.events.map((item) => item.seq), group.failed]);
  assert.deepEqual(shape([started]), [["agent", "8e3f608ce7", [1], 0]]);
  assert.equal(callSubject(started), "g");
  assert.deepEqual(shape([started, ended]), [["agent", "8e3f608ce7", [2], 1]]);
});

test("a model is shown by its repository", () => {
  const cached = "/home/u/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187:UD-Q4_K_XL";
  assert.equal(modelName(cached), "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL");
  assert.equal(modelName("/models/mine.gguf"), "/models/mine.gguf");
});

test("a review that could not verify anything is neither passed nor failed", () => {
  const state = (verdict: AgentReview["verdict"]) =>
    planSteps(
      run([task("a", { status: "completed" })], {
        status: "completed",
        reviews: [{ key: "review-1", status: "done", startedAt: 1, verdict }],
      }),
    ).at(-1)?.state;
  assert.equal(state("UNVERIFIABLE"), "verify");
  assert.equal(state("CHANGES_REQUESTED"), "failed");
  assert.equal(state("REJECTED"), "failed");
  assert.equal(state("APPROVED_WITH_WARNINGS"), "warning");
});

test("a replaced task is shown and no longer counted", () => {
  const plan = run(
    [
      task("a", { status: "completed" }),
      task("b", { status: "blocked", attempts: 2, replaced: true }),
      task("b2", { status: "completed" }),
    ],
    { status: "completed" },
  );
  assert.deepEqual(progress(plan), { done: 2, total: 2 });
  assert.deepEqual(
    planSteps(plan).map((step) => step.state),
    ["done", "replaced", "done"],
  );
});

test("every verdict has words of its own, in the plan and in the trace", () => {
  const details = readSrc("features/agent-work/review-details.tsx");
  const trace = readSrc("features/agent-work/trace-view.tsx");
  for (const verdict of ["APPROVED", "APPROVED_WITH_WARNINGS", "UNVERIFIABLE", "CHANGES_REQUESTED", "REJECTED"]) {
    assert.match(details, new RegExp(`"${verdict}"`));
    assert.match(trace, new RegExp(`\\b${verdict}: "agentWork`));
  }
});

test("media tools are a kind of work of their own", () => {
  assert.equal(toolKind("edit_media"), "media");
  assert.equal(toolKind("check_media"), "media");
});
