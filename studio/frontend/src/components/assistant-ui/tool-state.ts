// SPDX-License-Identifier: AGPL-3.0-only

import type { ToolCallMessagePartStatus } from "@assistant-ui/react";
import { isToolCallCancelled, isToolCallRunning } from "./tool-arg-text.ts";

export type ToolState = "running" | "waiting" | "done" | "failed" | "cancelled";

/** How the server's own failures open: TOOL_ERROR_PREFIXES in core/inference/tool_call_parser.py. And a command that
 *  was refused before it began, as one with sudo in the sandbox: core/inference/sudo_prompt.py. */
const FAILED_RESULT =
  /^\s*(?:Error[: ]|Search failed|Execution error|Blocked:|Blocked command\(s\) for safety|Exit code|Not run: (?!already installed)|Not run\.|Failed to (?:fetch|resolve)|No query provided|The model stopped before completing its tool calls|The tool call was cut off)/;

/** Its output comes first and this line last: _timed_out_result in core/inference/tools.py. */
const TIMED_OUT = /(?:^|\n)Execution timed out after \d+ seconds\.\s*(?:$|\n__(?:FILES|IMAGES)__:)/;

/** Refused by the user, or never answered: TOOL_REJECTED_MESSAGE and its neighbour in state/tool_approvals.py. */
const NOT_RUN = /^\s*(?:The user declined to run this tool call|This tool call was not run)/;

function resultText(result: unknown): string {
  if (typeof result === "string") return result;
  const text = (result as { text?: unknown } | null | undefined)?.text;
  return typeof text === "string" ? text : "";
}

export function toolState(
  status: ToolCallMessagePartStatus | undefined,
  result: unknown,
  awaitingApproval = false,
): ToolState {
  if (isToolCallCancelled(status)) return "cancelled";
  if (awaitingApproval) return "waiting";
  if (isToolCallRunning(status)) return "running";
  if (status?.type === "incomplete" && status.reason === "error")
    return "failed";
  const text = resultText(result);
  if (NOT_RUN.test(text)) return "cancelled";
  return FAILED_RESULT.test(text) || TIMED_OUT.test(text) ? "failed" : "done";
}

const MAX_PARAMS = 3;
const MAX_VALUE = 48;

/** The call's first few plain arguments on one line; "" while they are still being written. */
export function toolParamsSummary(argsText: string | undefined): string {
  if (!argsText) return "";
  let args: unknown;
  try {
    args = JSON.parse(argsText);
  } catch {
    return "";
  }
  if (typeof args !== "object" || args === null || Array.isArray(args))
    return "";
  const shown: string[] = [];
  for (const [name, value] of Object.entries(args)) {
    if (shown.length === MAX_PARAMS) break;
    if (!["string", "number", "boolean"].includes(typeof value)) continue;
    const text = String(value).replace(/\s+/g, " ").trim();
    if (!text) continue;
    shown.push(
      `${name}: ${text.length > MAX_VALUE ? `${text.slice(0, MAX_VALUE - 1)}…` : text}`,
    );
  }
  return shown.join(" · ");
}

/** What a folded run of calls says on its one row, as a string so it can be compared cheaply. */
export function toolRunSummary(
  parts: readonly {
    type: string;
    toolName?: unknown;
    argsText?: string;
    result?: unknown;
  }[],
  running: boolean,
): { current: string; params: string; failed: number } {
  const calls = parts.filter((part) => part.type === "tool-call");
  const live = running
    ? calls.filter((part) => part.result === undefined).pop()
    : undefined;
  return {
    current: live ? String(live.toolName ?? "") : "",
    params: live ? toolParamsSummary(live.argsText) : "",
    failed: calls.filter(
      (part) =>
        part.result !== undefined &&
        toolState({ type: "complete" }, part.result) === "failed",
    ).length,
  };
}
