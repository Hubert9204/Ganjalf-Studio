// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

// Session only: the server's compaction record is what persists.
export interface CompactRequestState {
  // Ganjalf: the value is the `/compact <focus>` text ("" for a bare /compact).
  requested: Record<string, string>;
  request: (threadId: string, focus?: string) => void;
  clear: (threadId: string) => void;
}

export const useCompactRequestStore = create<CompactRequestState>()((set) => ({
  requested: {},
  request: (threadId, focus = "") =>
    set((state) =>
      state.requested[threadId] === focus
        ? state
        : { requested: { ...state.requested, [threadId]: focus } },
    ),
  clear: (threadId) =>
    set((state) => {
      if (!(threadId in state.requested)) return state;
      const requested = { ...state.requested };
      delete requested[threadId];
      return { requested };
    }),
}));

export function requestThreadCompaction(threadId: string, focus = ""): void {
  useCompactRequestStore.getState().request(threadId, focus);
}

/** The focus of a pending /compact, read before takeThreadCompactionRequest clears it. */
export function peekThreadCompactionFocus(threadId: string | undefined): string {
  if (!threadId) return "";
  return useCompactRequestStore.getState().requested[threadId] ?? "";
}

export function takeThreadCompactionRequest(threadId: string | undefined): boolean {
  if (!threadId) return false;
  const state = useCompactRequestStore.getState();
  if (!(threadId in state.requested)) return false;
  state.clear(threadId);
  return true;
}

const COMPACT_COMMAND = /^\/compact(?:\s+([\s\S]*))?$/i;

/** `/compact` alone, or `/compact <what the summary must keep>`. */
export function isCompactCommand(text: string): boolean {
  return COMPACT_COMMAND.test(text.trim());
}

export function compactFocus(text: string): string {
  const match = COMPACT_COMMAND.exec(text.trim());
  return (match?.[1] ?? "").trim().slice(0, 2000);
}
