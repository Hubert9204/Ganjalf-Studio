// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports -- this file is in the startup cycle; the chat barrel closes it.
import {
  type DisplayVisibility,
  defaultOpenFor,
} from "@/features/chat/utils/display-visibility";

interface ToolActivityTransition {
  currentOpen: boolean;
  visibility: DisplayVisibility;
  previousVisibility: DisplayVisibility;
  isRunning: boolean;
  hasText: boolean;
  override?: boolean | null;
  /**
   * True when the call starts again, or when "Expand all" / "Collapse all" was pressed; regenerate
   * reuses this card, and a bulk command hands every card back to the setting, so hand-set state is stale.
   */
  startedNewRound?: boolean;
}

/** Changing the setting re-applies it to every card; auto closes a hand-set card once text starts. */
export function resolveToolActivityOpen({
  currentOpen,
  visibility,
  previousVisibility,
  isRunning,
  hasText,
  startedNewRound = false,
  override = null,
}: ToolActivityTransition) {
  if (visibility !== previousVisibility || startedNewRound) {
    // A new round starts where the setting puts it; the old round's hand-set state is dropped.
    return defaultOpenFor(visibility, isRunning);
  }
  if (override !== null) {
    return override;
  }
  // Only auto keeps moving on its own; the other two stay where the user last put them.
  if (visibility !== "auto") {
    return currentOpen;
  }
  if (isRunning) {
    return true;
  }
  if (hasText) {
    return false;
  }
  return currentOpen;
}

export function startsNewToolRound(
  isRunning: boolean,
  wasRunning: boolean,
): boolean {
  return isRunning && !wasRunning;
}

export interface ToolActivityPreferenceState {
  visibility: DisplayVisibility;
  active: boolean;
  override: boolean | null;
  /** The "Expand all" / "Collapse all" command this state has already applied. Absent means 0. */
  epoch?: number;
}

/**
 * A setting change hands the card back; activity only moves cards the user has not touched.
 * A bulk command (`epoch` moved) hands every card back too, even when the effective setting is the
 * same as before: that is what lets "Expand all" reopen a card closed by hand while already expanded.
 */
export function syncToolActivityPreference(
  current: ToolActivityPreferenceState,
  visibility: DisplayVisibility,
  active: boolean,
  epoch: number = current.epoch ?? 0,
): ToolActivityPreferenceState {
  const currentEpoch = current.epoch ?? 0;
  if (
    current.visibility === visibility &&
    current.active === active &&
    currentEpoch === epoch
  ) {
    return current;
  }
  const kept =
    current.visibility === visibility &&
    currentEpoch === epoch &&
    !startsNewToolRound(active, current.active);
  return {
    visibility,
    active,
    override: kept ? current.override : null,
    ...(epoch === 0 ? {} : { epoch }),
  };
}

export function toolActivityOpen(state: ToolActivityPreferenceState): boolean {
  return state.override ?? defaultOpenFor(state.visibility, state.active);
}
