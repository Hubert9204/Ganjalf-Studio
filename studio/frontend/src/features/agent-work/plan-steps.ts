// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: a stored plan as the steps of its timeline. Only reads what the server recorded.

import type {
  AgentReview,
  AgentRun,
  AgentRunSummary,
  AgentTask,
  RunStatus,
  TaskStatus,
} from "./types.ts";

export type StepState =
  | "waiting"
  | "running"
  | "retrying"
  | "done"
  | "warning"
  | "failed"
  | "interrupted"
  | "verify"
  | "notStarted"
  | "cancelled"
  | "replaced";

/** When something ran. `end` null: it goes on. `open`: the server stopped, so the end is not known. */
export interface Span {
  start: number;
  end: number | null;
  state: StepState;
  open?: boolean;
}

export type PlanStep =
  | { kind: "planning"; id: string; state: StepState; spans: Span[] }
  | {
      kind: "task";
      id: string;
      state: StepState;
      spans: Span[];
      task: AgentTask;
      after: string[];
      /** The number of the review whose problems this task fixes. */
      fixes?: number;
    }
  | { kind: "review"; id: string; state: StepState; spans: Span[]; review: AgentReview; number: number }
  | { kind: "reviewPlanned"; id: string; state: StepState; spans: Span[] };

export function taskState(task: AgentTask, run: Pick<AgentRun, "status">): StepState {
  if (task.replaced) return "replaced";
  switch (task.status) {
    case "completed":
      return "done";
    case "cancelled":
      return "cancelled";
    case "in_progress":
      return "running";
    case "blocked":
      if (task.interrupted) return "interrupted";
      return task.attempts > 0 ? "failed" : "notStarted";
    default:
      if (task.interrupted) return "verify";
      if (run.status !== "running") return "notStarted";
      return task.attempts > 0 ? "retrying" : "waiting";
  }
}

export function reviewState(review: AgentReview): StepState {
  if (review.status === "running") return "running";
  if (review.status === "stopped") return "interrupted";
  if (review.verdict === "APPROVED") return "done";
  if (review.verdict === "APPROVED_WITH_WARNINGS") return "warning";
  // Neither shown to work nor to be wrong.
  if (review.verdict === "UNVERIFIABLE") return "verify";
  // Rejected, or no readable verdict: neither is an approval.
  return "failed";
}

function taskSpans(task: AgentTask, state: StepState): Span[] {
  const spans: Span[] = task.history.map((attempt) => ({
    start: attempt.startedAt,
    end: attempt.finishedAt,
    state: attempt.status === "completed" ? "done" : "failed",
  }));
  const last = task.history.at(-1);
  // The attempt under way, or the one a server stop cut off, is not in the history yet.
  if (task.startedAt !== null && (!last || task.startedAt > last.finishedAt)) {
    if (state === "running") spans.push({ start: task.startedAt, end: null, state });
    else if (state === "interrupted" || state === "verify") {
      spans.push({ start: task.startedAt, end: null, state: "interrupted", open: true });
    }
  }
  return spans;
}

/** Every review of the plan; one from before reviews were kept apart only has its result. */
function reviewsOf(run: AgentRun): AgentReview[] {
  if (run.reviews.length > 0 || !run.review) return run.reviews;
  return [{ ...run.review, key: "review-1", status: "done", startedAt: null }];
}

/** The plan in the order it happens: splitting the goal, the tasks, each review and its fix. */
export function planSteps(run: AgentRun): PlanStep[] {
  if (run.tasks.length === 0) {
    const running = run.status === "running";
    return [
      {
        kind: "planning",
        id: "planning",
        state: running ? "running" : run.status === "interrupted" ? "interrupted" : "failed",
        spans: running ? [{ start: run.createdAt, end: null, state: "running" }] : [],
      },
    ];
  }
  const keys = new Map(run.tasks.map((task) => [task.id, task.key ?? task.id]));
  const step = (task: AgentTask, fixes?: number): PlanStep => {
    const state = taskState(task, run);
    return {
      kind: "task",
      id: task.id,
      state,
      spans: taskSpans(task, state),
      task,
      after: task.dependsOn.flatMap((id) => keys.get(id) ?? []),
      ...(fixes === undefined ? {} : { fixes }),
    };
  };
  const reviews = reviewsOf(run);
  const fixes = new Set(reviews.flatMap((review) => review.fix ?? []));
  const steps = run.tasks.filter((task) => !fixes.has(task.key ?? "")).map((task) => step(task));
  reviews.forEach((review, index) => {
    const state = reviewState(review);
    steps.push({
      kind: "review",
      id: review.key,
      state,
      spans:
        review.startedAt === null
          ? []
          : [
              {
                start: review.startedAt,
                end: review.finishedAt ?? null,
                state,
                open: state === "interrupted",
              },
            ],
      review,
      number: index + 1,
    });
    const fix = run.tasks.find((task) => task.key === review.fix);
    if (fix) steps.push(step(fix, index + 1));
  });
  // A completed plan without a review had nothing to review.
  if (run.config.review && reviews.length === 0 && run.status !== "completed") {
    steps.push({
      kind: "reviewPlanned",
      id: "review-planned",
      state: run.status === "running" ? "waiting" : "notStarted",
      spans: [],
    });
  }
  return steps;
}

export type RunPhase = RunStatus | "planning" | "reviewing" | "asking";

export function runPhase(run: AgentRun | AgentRunSummary): RunPhase {
  if (run.status === "interrupted" && run.question) return "asking";
  if (run.status !== "running") return run.status;
  const reviewing =
    "reviewing" in run ? run.reviewing : run.reviews.some((review) => review.status === "running");
  if (reviewing) return "reviewing";
  return progress(run).total === 0 ? "planning" : "running";
}

export function progress(run: AgentRun | AgentRunSummary): { done: number; total: number } {
  const counts: Partial<Record<TaskStatus, number>> = "taskCounts" in run ? run.taskCounts : {};
  if ("tasks" in run) {
    for (const task of run.tasks.filter((one) => !one.replaced)) counts[task.status] = (counts[task.status] ?? 0) + 1;
  }
  const total = Object.values(counts).reduce((sum, count) => sum + count, 0);
  return { done: counts.completed ?? 0, total };
}

/** Maps times to 0..1. A long pause (a plan resumed the next day) is squeezed to a short gap. */
export function timeScale(spans: Span[], now: number): (at: number) => number {
  const ranges = spans
    .map((span) => ({ start: span.start, end: Math.max(span.start, span.end ?? (span.open ? span.start : now)) }))
    .sort((a, b) => a.start - b.start);
  const busy: { start: number; end: number }[] = [];
  for (const range of ranges) {
    const last = busy.at(-1);
    if (last && range.start <= last.end) last.end = Math.max(last.end, range.end);
    else busy.push({ ...range });
  }
  const active = busy.reduce((sum, range) => sum + range.end - range.start, 0);
  const longest = Math.max(1000, active * 0.08);
  const segments: { start: number; end: number; from: number; width: number }[] = [];
  let at = 0;
  busy.forEach((range, index) => {
    const previous = busy[index - 1];
    if (previous) {
      const width = Math.min(range.start - previous.end, longest);
      segments.push({ start: previous.end, end: range.start, from: at, width });
      at += width;
    }
    segments.push({ ...range, from: at, width: range.end - range.start });
    at += range.end - range.start;
  });
  const total = Math.max(1, at);
  return (time) => {
    const segment = segments.find((candidate) => time <= candidate.end) ?? segments.at(-1);
    if (!segment) return 0;
    const length = Math.max(1, segment.end - segment.start);
    const share = Math.min(1, Math.max(0, (time - segment.start) / length));
    return (segment.from + share * segment.width) / total;
  };
}

/** "8 s", "3 min 5 s", "1 h 4 min". */
export function formatDuration(ms: number): string {
  const seconds = Math.max(0, Math.round(ms / 1000));
  if (seconds < 60) return `${seconds} s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return seconds % 60 ? `${minutes} min ${seconds % 60} s` : `${minutes} min`;
  return minutes % 60 ? `${Math.floor(minutes / 60)} h ${minutes % 60} min` : `${minutes / 60} h`;
}

/** The time the step really worked, its pauses left out; null when that is not recorded. */
export function workedFor(spans: Span[], now: number): number | null {
  const known = spans.filter((span) => !span.open);
  if (known.length === 0) return null;
  return known.reduce((sum, span) => sum + Math.max(0, (span.end ?? now) - span.start), 0);
}

const PLAN_ID = /\bPlan(?: id:)? ([0-9a-f]{10})\b/;

/** The plan a run_plan call is about: named by the call (resume) or by its answer. */
export function planIdOf(args: unknown, result: string): string | null {
  const resume = (args as { resume?: unknown } | undefined)?.resume;
  if (typeof resume === "string" && /^[0-9a-f]{10}$/.test(resume.trim())) return resume.trim();
  return PLAN_ID.exec(result)?.[1] ?? null;
}

/** "2/4" of a run_plan report: how far the plan was when that call ended. */
export function reportedProgress(result: string): string {
  return /\b(\d+\/\d+) tasks completed/.exec(result)?.[1] ?? "";
}

interface MessageLike {
  content: readonly { type: string; toolName?: string; toolCallId?: string; args?: unknown }[];
}

/** Whether a later call in the chat took this call's plan up again: that one shows it from then on. */
export function resumedLater(
  messages: readonly MessageLike[],
  toolCallId: string,
  planId: string | null,
): boolean {
  if (planId === null) return false;
  let seen = false;
  for (const { content } of messages) {
    for (const part of content) {
      if (part.type !== "tool-call" || part.toolName !== "run_plan") continue;
      if (part.toolCallId === toolCallId) seen = true;
      else if (seen && planIdOf(part.args, "") === planId) return true;
    }
  }
  return false;
}

const HEADLINE_CHARS = 130;

/** A goal or a task is a whole instruction: its first line names it, up to where the details start. */
export function headline(text: string): string {
  const line = text.trim().split("\n", 1)[0].trim();
  if (line.length <= HEADLINE_CHARS) return line;
  const start = line.slice(0, HEADLINE_CHARS + 1);
  const clause = /^.{30,}?(?=[:;.]\s)/.exec(start)?.[0];
  if (clause) return clause;
  const space = start.lastIndexOf(" ");
  return `${start.slice(0, space > 30 ? space : HEADLINE_CHARS)}…`;
}
