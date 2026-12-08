// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the agent's durable work (backend routes/agent_work.py).

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import type {
  AgentRole,
  AgentRun,
  AgentRunSummary,
  AgentTask,
  AgentTrace,
  AgentTraceSummary,
  ModelRoles,
  StoredJob,
  WaitingApproval,
  WorkOverview,
} from "./types";

async function request<T>(path: string, init?: { method: string; body?: unknown }): Promise<T> {
  const response = await authFetch(`/api/agent-work${path}`, {
    method: init?.method ?? "GET",
    ...(init?.body === undefined
      ? {}
      : { headers: { "Content-Type": "application/json" }, body: JSON.stringify(init.body) }),
  });
  if (!response.ok) throw new Error(await readFastApiError(response));
  return (await response.json()) as T;
}

const enc = encodeURIComponent;

export function getOverview(): Promise<WorkOverview> {
  return request("/overview");
}

export async function listApprovals(): Promise<WaitingApproval[]> {
  return (await request<{ approvals: WaitingApproval[] }>("/approvals")).approvals;
}

export async function listRuns(threadId?: string): Promise<AgentRunSummary[]> {
  const query = threadId ? `?thread_id=${enc(threadId)}` : "?limit=100";
  return (await request<{ runs: AgentRunSummary[] }>(`/runs${query}`)).runs;
}

export function getRun(id: string): Promise<AgentRun> {
  return request(`/runs/${enc(id)}`);
}

export function closeRun(id: string): Promise<AgentRun> {
  return request(`/runs/${enc(id)}/close`, { method: "POST" });
}

/** Steps of chats' own task lists that a restart cut off; a plan's tasks belong to their plan. */
export async function listInterruptedTasks(threadId?: string): Promise<AgentTask[]> {
  const thread = threadId ? `&thread_id=${enc(threadId)}` : "";
  const { tasks } = await request<{ tasks: AgentTask[] }>(`/tasks?interrupted=true${thread}`);
  return tasks.filter((task) => task.runId === null);
}

export function decideTask(id: string, decision: "resume" | "cancel" | "complete"): Promise<AgentTask> {
  return request(`/tasks/${enc(id)}/decide`, { method: "POST", body: { decision } });
}

export async function listTraces(): Promise<AgentTraceSummary[]> {
  return (await request<{ traces: AgentTraceSummary[] }>("/traces?limit=200")).traces;
}

export function getTrace(id: string): Promise<AgentTrace> {
  return request(`/traces/${enc(id)}`);
}

export async function listStoredJobs(): Promise<StoredJob[]> {
  return (await request<{ jobs: StoredJob[] }>("/jobs?limit=200")).jobs;
}

export function getStoredJob(id: string): Promise<StoredJob & { output: string }> {
  return request(`/jobs/${enc(id)}`);
}

export function getModelRoles(): Promise<ModelRoles> {
  return request("/model-roles");
}

export function setModelRole(role: AgentRole, model: string | null): Promise<ModelRoles> {
  return request("/model-roles", { method: "PUT", body: { [role]: model } });
}
