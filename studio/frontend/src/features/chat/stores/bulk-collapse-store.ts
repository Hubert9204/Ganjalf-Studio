// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Ganjalf: state of the chat header's "Expand all" / "Collapse all" control.
// Deliberately NOT persisted and not part of chat-preferences-store: it is a command for the chat
// on screen, and the rules (utils/bulk-collapse.ts) say how every block reads it.
import { useCallback, useState } from "react";
import { create } from "zustand";

import {
  type BulkMode,
  type BulkOpenState,
  effectiveVisibility,
  initialBulkOpen,
  syncBulkOpen,
} from "../utils/bulk-collapse.ts";
import type { DisplayVisibility } from "../utils/display-visibility.ts";
import { useChatPreferencesStore } from "./chat-preferences-store.ts";

interface BulkCollapseState {
  /** null: no command, every block follows its own setting. */
  mode: BulkMode | null;
  /** Counts presses, so a press reaches blocks even when the mode did not change. */
  epoch: number;
  expandAll: () => void;
  collapseAll: () => void;
  /** Back to the stored settings (the chat changed, or the control went away). */
  reset: () => void;
}

export const useBulkCollapseStore = create<BulkCollapseState>()((set) => ({
  mode: null,
  epoch: 0,
  expandAll: () => set((s) => ({ mode: "expanded", epoch: s.epoch + 1 })),
  collapseAll: () => set((s) => ({ mode: "collapsed", epoch: s.epoch + 1 })),
  reset: () =>
    set((s) => (s.mode === null ? s : { mode: null, epoch: s.epoch + 1 })),
}));

/**
 * The visibility a thinking block or a tool card should obey: the command while one is set, else the
 * stored setting. `epoch` moves on every press; callers that keep a hand-set override drop it when
 * it changes.
 */
export function useBulkVisibility(kind: "thinking" | "tool"): {
  visibility: DisplayVisibility;
  epoch: number;
} {
  const preference = useChatPreferencesStore((s) =>
    kind === "thinking" ? s.thinkingVisibility : s.toolVisibility,
  );
  const mode = useBulkCollapseStore((s) => s.mode);
  const epoch = useBulkCollapseStore((s) => s.epoch);
  return { visibility: effectiveVisibility(preference, mode), epoch };
}

/**
 * Open state for a block that has no setting of its own (a details element, "Show passages",
 * "Expand code", a generated-image card). It starts where the command puts it, a press sets it, and
 * a toggle by hand is kept until the next press.
 */
export function useBulkOpen(
  fallback: boolean,
): [open: boolean, setOpen: (open: boolean) => void] {
  const mode = useBulkCollapseStore((s) => s.mode);
  const epoch = useBulkCollapseStore((s) => s.epoch);
  const [state, setState] = useState<BulkOpenState>(() => ({
    open: initialBulkOpen(mode, fallback),
    epoch,
  }));
  const synced = syncBulkOpen(state, mode, epoch);
  if (synced !== state) {
    setState(synced);
  }
  const setOpen = useCallback((open: boolean) => {
    setState((current) => (current.open === open ? current : { ...current, open }));
  }, []);
  return [synced.open, setOpen];
}
