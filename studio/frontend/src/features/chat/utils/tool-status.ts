// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Mirrors NUDGE_TOOL_CALLS_STATUS in backend core/inference/tool_call_parser.py; keep in sync. */
export const NUDGE_TOOL_CALLS_STATUS = "Nudging tool calls";

export type ToolStatusKind = "nudge" | "terminal" | "web" | "queue";

/** "queued:2" from the backend's admission wait: how many replies the model gives before this one. */
export function queuedAhead(status: string): number | null {
  const found = /^queued:(\d+)$/.exec(status);
  return found ? Number(found[1]) : null;
}

export function toolStatusKind(status: string): ToolStatusKind {
  if (status === NUDGE_TOOL_CALLS_STATUS) {
    return "nudge";
  }
  if (queuedAhead(status) !== null) {
    return "queue";
  }
  // edit_file reports "Editing: name" and check_page "Checking page: name"; both are local, so no globe.
  return status.startsWith("Running") || status.startsWith("Editing") || status.startsWith("Checking page")
    ? "terminal"
    : "web";
}
