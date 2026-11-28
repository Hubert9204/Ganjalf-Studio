// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Ganjalf: the "Expand all" / "Collapse all" command for the open chat.
//
// It is a transient command, not a preference: it never touches the persisted thinking / tool
// visibility, and it is dropped when the chat changes. While a mode is set it stands in for the
// preference (`effectiveVisibility`), so cards opened later (streaming, regenerate) follow it.
// `epoch` counts presses: every press hands every card back to the mode, including a card closed
// by hand while the mode did not change.
import type { DisplayVisibility } from "./display-visibility.ts";

export type BulkMode = "expanded" | "collapsed";

/** What a mode means for a single open/closed block; `null` leaves the block to its own rules. */
export function bulkOpenFor(mode: BulkMode | null): boolean | null {
  return mode === null ? null : mode === "expanded";
}

/** The mode stands in for the stored preference while it is set. */
export function effectiveVisibility(
  preference: DisplayVisibility,
  mode: BulkMode | null,
): DisplayVisibility {
  return mode ?? preference;
}

/** Block whose open state is a plain boolean (details, "Show passages", "Expand code"). */
export interface BulkOpenState {
  open: boolean;
  /** The press this block has already applied. */
  epoch: number;
}

/**
 * A press (`epoch` moved) sets the block to the mode; anything else, including a manual toggle,
 * is left alone. A reset (mode back to null) leaves the block where it is.
 */
export function syncBulkOpen(
  current: BulkOpenState,
  mode: BulkMode | null,
  epoch: number,
): BulkOpenState {
  if (current.epoch === epoch) {
    return current;
  }
  return { open: bulkOpenFor(mode) ?? current.open, epoch };
}

/** A block that opens later starts where the mode puts it, else where it would have started. */
export function initialBulkOpen(
  mode: BulkMode | null,
  fallback: boolean,
): boolean {
  return bulkOpenFor(mode) ?? fallback;
}

/** The control's next press: anything but "expanded" expands, so a fresh chat's first press expands. */
export function nextBulkMode(mode: BulkMode | null): BulkMode {
  return mode === "expanded" ? "collapsed" : "expanded";
}

/**
 * The chat changed: a different one drops the command. The first id a new chat gets (`null` to an
 * id) is the same chat, so it keeps it.
 */
export function bulkModeSurvivesThreadChange(
  previousThreadId: string | null | undefined,
  nextThreadId: string | null | undefined,
): boolean {
  return (
    previousThreadId == null ||
    nextThreadId == null ||
    previousThreadId === nextThreadId
  );
}
