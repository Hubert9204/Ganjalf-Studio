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
  /** What the attempt left that can be looked at; absent from plans before it was kept. */
  evidence?: { state: "claimed" | "done" | "checked" };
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
  /** The plan took another way: kept to be seen, no longer part of what is to do. */
  replaced?: boolean;
  updatedAt: number;
  startedAt: number | null;
  finishedAt: number | null;
}

export type Verdict =
  | "APPROVED"
  | "APPROVED_WITH_WARNINGS"
  | "UNVERIFIABLE"
  | "CHANGES_REQUESTED"
  | "REJECTED";
export const REVIEW_ASPECTS = ["scope", "completeness", "integration", "security", "architecture"] as const;
export type ReviewAspect = (typeof REVIEW_ASPECTS)[number];
export type VerificationKind = "tests" | "api" | "browser" | "browser_opened" | "media";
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
  /** Every test that failed here failed before the work too. */
  knownFailure?: boolean;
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
  /** The rest came later than the first plans. */
  unverifiedRequirements?: string[];
  regressions?: string[];
  aspects?: Partial<Record<ReviewAspect, "ok" | "problem" | "not_checked">>;
  verifications?: { kind: VerificationKind; what: string; passed: boolean | null }[];
}

export interface Proof {
  state: "verified" | "unverified" | "failed";
  reasons: string[];
}

/** The project's own tests before and after the plan. */
export interface RunChecks {
  comparison?: { regressions: string[]; preexisting: string[]; fixed: string[] } | null;
  verification?: Proof | null;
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
  /** What the plan has to hear from the user before it can go on. */
  question?: string | null;
  review: (ReviewResult & { changed?: ChangedFiles }) | null;
  createdAt: number;
  updatedAt: number;
  finishedAt: number | null;
}

export interface AgentRunSummary extends RunBase {
  taskCounts: Partial<Record<TaskStatus, number>>;
  reviewing: boolean;
  verification?: Proof | null;
}

export interface AgentRun extends RunBase {
  tasks: AgentTask[];
  reviews: AgentReview[];
  checks?: RunChecks;
  report: string | null;
  traceIds: string[];
}

export interface AgentTraceSummary {
  id: string;
  kind: string;
  runId: string | null;
  threadId: string | null;
  threadTitle: string | null;
  projectId?: string | null;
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
export type RoleProblem = "not_loaded" | "no_tools" | "small_context" | "no_connection";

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
  /** Models elsewhere that a role can be given to. */
  connections?: { id: string; name: string; models: string[] }[];
  /** How the models did in the plans so far, by the name they go by there. */
  observed?: Record<string, { attempts: number; finished: number; seconds: number }>;
}

export interface PlanFile {
  path: string;
  change: "created" | "modified" | "deleted";
  /** The tasks that changed it; "" is somebody outside the plan. */
  tasks: string[];
}

export interface PlanFiles {
  /** null: the state before the plan is not kept. */
  files: PlanFile[] | null;
  outsideScope: { path: string; task: string; owner: string | null }[];
}

export interface RestoreReport {
  restored: string[];
  deleted: string[];
  recreated: string[];
  conflicts: string[];
  untracked: string[];
  errors: string[];
  undo_turn_id: string | null;
}

export interface GpuJob {
  id: number;
  kind: "model" | "render" | "generation" | "ffmpeg";
  state: "waiting" | "running" | "done" | "failed" | "cancelled";
  label: string | null;
  startedAt?: number | null;
  askedAt?: number;
}

export interface GpuQueue {
  measured: boolean;
  gpu: { name: string; totalMib: number; usedMib: number; freeMib: number } | null;
  models: string[];
  running: GpuJob[];
  waiting: GpuJob[];
  chatUnloaded: string | null;
}

export interface MachineNow {
  memory: { totalGb: number; freeGb: number };
  cpuPercent: number;
  swap?: { diskUsedGb: number; zramUsedGb: number } | null;
  gpus: { name: string | null; totalGb: number | null; usedGb: number | null }[];
  models: { id: string; slots: number; busy: number | null; waiting: number | null }[];
  agents: number;
  gpuQueue?: GpuQueue;
  /** Pages of documents, by hand or drawn, the loaded model reads while nobody works. */
  pagesToRead?: number;
  atWork: {
    agent: string;
    planId: string | null;
    task: string | null;
    model: string | null;
    step: string;
    startedAt: number;
    activeAt: number;
  }[];
}

export const FACT_KINDS = [
  "project",
  "decision",
  "convention",
  "pitfall",
  "solution",
  "preference",
  "strategy",
] as const;
export type FactKind = (typeof FACT_KINDS)[number];
export type FactState = "confirmed" | "deduced" | "provisional" | "unverified" | "superseded";
export const FACT_DETAILS = ["problem", "cause", "procedure", "solution", "verification", "context"] as const;

export interface ProjectFact {
  id: string;
  kind: FactKind;
  state: FactState;
  text: string;
  details: Partial<Record<(typeof FACT_DETAILS)[number], string>>;
  files: string[];
  source: string;
  runIds: string[];
  updatedAt: number;
  /** Other confirmed entries this one may contradict (QA O-008). */
  conflictsWith?: string[];
}

export interface EvalSummary {
  runs: number;
  completion_rate: number | null;
  tool_error_rate: number | null;
  mean_seconds: number | null;
  mean_completion_tokens: number | null;
  levels: Record<string, number | null>;
  tasks: string[];
}

export interface Benchmark {
  tasks: {
    id: string;
    category: string;
    level: number;
    prompt: string;
    notExecutable: string | null;
  }[];
  results: {
    suiteId: string;
    model: string;
    task: string;
    passed: boolean;
    metrics: { problem?: string | null };
    createdAt: number;
  }[];
  suites: { id: string; model: string; config: Record<string, unknown>; notExecuted: Record<string, string> }[];
  comparison: Record<string, EvalSummary>;
}
