// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: what /api/agent-work answers with. Times are milliseconds since the epoch.

export type RunStatus = "running" | "completed" | "failed" | "cancelled" | "interrupted";
export type TaskStatus = "pending" | "in_progress" | "completed" | "blocked" | "cancelled";

export interface WorkOverview {
  running: number;
  interruptedRuns: number;
  interruptedTasks: number;
  approvals: number;
}

/** A tool call that waits for the user, in whichever chat and from whichever device it was asked. */
export interface WaitingApproval {
  approvalId: string;
  sessionId: string;
  threadId: string | null;
  tool: string | null;
  arguments: string | null;
  /** False when not all of it is shown: it is answered in the chat then. */
  complete: boolean;
  since: number;
}

/** One try of a plan's task, written when it ends. `model` is absent from plans before it existed. */
export interface TaskAttempt {
  attempt: number;
  agent: string;
  model?: string | null;
  status: string;
  error: string | null;
  startedAt: number;
  finishedAt: number;
  toolCalls: number;
  tokens: number;
}

export interface AgentTask {
  id: string;
  runId: string | null;
  key: string | null;
  agent: string | null;
  attempts: number;
  history: TaskAttempt[];
  threadId: string | null;
  threadTitle?: string | null;
  content: string;
  status: TaskStatus;
  dependsOn: string[];
  result: string | null;
  error: string | null;
  /** A server stop cut it off. With status `pending` the user already asked to resume it. */
  interrupted: boolean;
  updatedAt: number;
  startedAt: number | null;
  finishedAt: number | null;
}

export type Verdict = "APPROVED" | "APPROVED_WITH_WARNINGS" | "REJECTED";
export type Severity = "critical" | "high" | "medium" | "low";

export interface ReviewFinding {
  severity: Severity;
  file: string | null;
  line: number | null;
  locationExists: boolean;
  explanation: string;
  evidence: string;
  suggestion: string;
}

export interface ReviewTest {
  command: string;
  exitCode: number | null;
  /** null: it did not run, or its exit code proves nothing. */
  passed: boolean | null;
  output: string;
}

export interface ReviewResult {
  verdict: Verdict | null;
  summary: string;
  findings: ReviewFinding[];
  missingTests: string[];
  unmetRequirements: string[];
  tests: ReviewTest[];
  notes: string[];
}

export interface ChangedFiles {
  created: string[];
  modified: string[];
  deleted: string[];
}

/** Everything but the key, the status and the start arrives as the review goes on. */
export interface AgentReview extends Partial<ReviewResult> {
  key: string;
  status: "running" | "done" | "stopped";
  startedAt: number | null;
  finishedAt?: number | null;
  model?: string | null;
  changed?: ChangedFiles;
  /** The task that fixes what this review rejected. */
  fix?: string;
}

interface RunBase {
  id: string;
  threadId: string | null;
  threadTitle: string | null;
  goal: string;
  status: RunStatus;
  /** `device`: where the files of the plan are, when they are not on the Ganjalf computer. */
  config: { review?: boolean; device?: { name: string | null; path: string } | null };
  /** Why it ended early, when it did. */
  error: string | null;
  review: (ReviewResult & { changed?: ChangedFiles }) | null;
  createdAt: number;
  updatedAt: number;
  finishedAt: number | null;
}

export interface AgentRunSummary extends RunBase {
  taskCounts: Partial<Record<TaskStatus, number>>;
  reviewing: boolean;
}

export interface AgentRun extends RunBase {
  tasks: AgentTask[];
  reviews: AgentReview[];
  report: string | null;
  traceIds: string[];
}

export interface AgentTraceSummary {
  id: string;
  kind: string;
  runId: string | null;
  threadId: string | null;
  threadTitle: string | null;
  goal: string | null;
  model: string | null;
  status: string;
  eventCount: number;
  failedTools: number;
  createdAt: number;
  updatedAt: number;
  finishedAt: number | null;
}

export interface TraceEvent {
  seq: number;
  at: number;
  kind: string;
  name: string | null;
  agent: string | null;
  taskId: string | null;
  status: string | null;
  durationMs: number | null;
  data: Record<string, unknown>;
}

export interface AgentTrace extends AgentTraceSummary {
  events: TraceEvent[];
}

export interface StoredJob {
  id: string;
  threadId: string | null;
  command: string;
  status: string;
  exitCode: number | null;
  detail: string | null;
  createdAt: number;
  startedAt: number | null;
  finishedAt: number | null;
}

export const AGENT_ROLES = ["planner", "coder", "researcher", "reviewer"] as const;
export type AgentRole = (typeof AGENT_ROLES)[number];
export type RoleProblem = "not_loaded" | "no_tools" | "small_context";

export interface LoadedModel {
  id: string;
  contextLength: number | null;
  supportsTools: boolean;
  unfit: Record<AgentRole, RoleProblem | null>;
}

export interface ModelRoles {
  /** null: the chat's own model. */
  roles: Record<AgentRole, string | null>;
  loaded: LoadedModel[];
  now: Record<AgentRole, { model: string | null; reason: string }>;
  problems: Record<AgentRole, RoleProblem | null>;
  minContext: number;
}
