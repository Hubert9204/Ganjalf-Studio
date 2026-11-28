// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports -- the feature barrel imports consumers of this hook
import { useBulkVisibility } from "@/features/chat/stores/bulk-collapse-store";
// eslint-disable-next-line no-restricted-imports -- this file is in the startup cycle; the chat barrel closes it.
import { defaultOpenFor } from "@/features/chat/utils/display-visibility";
import { useEffect, useRef, useState } from "react";
import {
  resolveToolActivityOpen,
  startsNewToolRound,
} from "./tool-activity-open-state";

export function useToolActivityOpen(isRunning: boolean, hasText: boolean) {
  // The header's Expand all / Collapse all stands in for the stored setting while it is set.
  const { visibility, epoch } = useBulkVisibility("tool");
  const [state, setState] = useState(() => ({
    open: defaultOpenFor(visibility, isRunning),
    override: null as boolean | null,
  }));
  const previousVisibility = useRef(visibility);
  const previousEpoch = useRef(epoch);
  const previousRunning = useRef(isRunning);

  useEffect(() => {
    const previous = previousVisibility.current;
    previousVisibility.current = visibility;
    // A press hands the card back to the setting even when the setting did not change.
    const pressed = previousEpoch.current !== epoch;
    previousEpoch.current = epoch;
    // Regenerate reuses this card; clear the previous round's hand-set state like reasoning does.
    const startedNewRound =
      startsNewToolRound(isRunning, previousRunning.current) || pressed;
    previousRunning.current = isRunning;
    setState((current) => {
      const override =
        previous === visibility && !startedNewRound ? current.override : null;
      return {
        override,
        open: resolveToolActivityOpen({
          currentOpen: current.open,
          visibility,
          previousVisibility: previous,
          isRunning,
          hasText,
          override,
          startedNewRound,
        }),
      };
    });
  }, [isRunning, hasText, visibility, epoch]);

  return [
    state.open,
    (open: boolean) => setState({ open, override: open }),
  ] as const;
}
