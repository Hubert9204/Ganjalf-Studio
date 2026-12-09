// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the events of a trace as readable steps; repeated calls of one kind become one step.

import type { TraceEvent } from "./types.ts";

export type ToolKind =
  | "read"
  | "search"
  | "edit"
  | "command"
  | "python"
  | "web"
  | "page"
  | "media"
  | "tasks"
  | "agent"
  | "other";

const TOOL_KINDS: Record<string, ToolKind> = {
  read_file: "read",
  view_image: "read",
  read_skill: "read",
  studio_load_skill: "read",
  terminal_output: "read",
  grep: "search",
  glob: "search",
  search_knowledge_base: "search",
  search_conversation: "search",
  edit_file: "edit",
  terminal: "command",
  terminal_kill: "command",
  python: "python",
  web_search: "web",
  check_page: "page",
  check_media: "media",
  edit_media: "media",
  todo_write: "tasks",
  run_agent: "agent",
  run_plan: "agent",
};

export function toolKind(name: string | null): ToolKind {
  return TOOL_KINDS[name ?? ""] ?? "other";
}

export interface TraceGroup {
  /** The first event's number: stable while the trace grows. */
  id: number;
  kind: string;
  tool: ToolKind | null;
  events: TraceEvent[];
  failed: number;
  /** The plan a run_plan call works on. */
  planId?: string;
}

function groupKey(event: TraceEvent): string | null {
  if (event.kind !== "tool") return null;
  const kind = toolKind(event.name);
  return [kind === "other" ? event.name : kind, event.agent, event.taskId].join("|");
}

// Said better by the event next to it: what was planned, who starts, which model.
const QUIET = new Set(["assign", "agent_start"]);

export function traceGroups(events: TraceEvent[]): TraceGroup[] {
  const groups: TraceGroup[] = [];
  let lastKey: string | null = null;
  for (const event of events) {
    if (QUIET.has(event.kind)) continue;
    const failed = event.status === "error" ? 1 : 0;
    const last = groups.at(-1);
    // A plan's call is recorded when it starts and when it ends: one step.
    if (event.kind === "plan_call") {
      groups.push({ id: event.seq, kind: "tool", tool: "agent", events: [event], failed: 0, planId: dataText(event, "run_id") });
      lastKey = null;
      continue;
    }
    if (event.name === "run_plan" && last?.planId && last.events[0].kind === "plan_call") {
      last.events = [event];
      last.failed = failed;
      continue;
    }
    const key = groupKey(event);
    if (key !== null && key === lastKey && last) {
      last.events.push(event);
      last.failed += failed;
      continue;
    }
    lastKey = key;
    groups.push({
      id: event.seq,
      kind: event.kind,
      tool: event.kind === "tool" ? toolKind(event.name) : null,
      events: [event],
      failed,
    });
  }
  return groups;
}

/** What a call was about, in a few words: the file, the command, the question. */
export function callSubject(event: TraceEvent): string {
  const args = event.data.arguments;
  if (!args || typeof args !== "object") return "";
  const record = args as Record<string, unknown>;
  for (const key of ["path", "command", "pattern", "query", "url", "goal", "agent", "id", "code"]) {
    const value = record[key];
    if (typeof value === "string" && value.trim()) return value.trim().split("\n", 1)[0];
  }
  return "";
}

/** A model from the Hugging Face cache by its repository, not by the folder it was loaded from. */
export function modelName(model: string): string {
  return model.replace(/^.*[/\\]models--([^/\\]+?)--([^/\\]+)[/\\]snapshots[/\\][^/\\:]+/, "$1/$2");
}

export function dataText(event: TraceEvent, key: string): string {
  const value = event.data[key];
  return typeof value === "string" ? value : "";
}

export function dataNumber(event: TraceEvent, key: string): number | null {
  const value = event.data[key];
  return typeof value === "number" ? value : null;
}
