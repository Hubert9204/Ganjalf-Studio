// SPDX-License-Identifier: AGPL-3.0-only

import { type TranslationKey, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import {
  Alert02Icon,
  CancelCircleIcon,
  CheckmarkCircle02Icon,
  Clock01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ToolState } from "./tool-state";

const LOOK = {
  waiting: { icon: Clock01Icon, tone: "text-amber-600 dark:text-amber-400" },
  done: {
    icon: CheckmarkCircle02Icon,
    tone: "text-emerald-600 dark:text-emerald-400",
  },
  failed: { icon: Alert02Icon, tone: "text-destructive" },
  cancelled: { icon: CancelCircleIcon, tone: "text-muted-foreground" },
} as const;

const LABEL = {
  running: "shell.toolState.running",
  waiting: "shell.toolState.waiting",
  done: "shell.toolState.done",
  failed: "shell.toolState.failed",
  cancelled: "shell.toolState.cancelled",
} as const satisfies Record<ToolState, TranslationKey>;

/** Where a tool call stands, in a word and a colour, at the end of its row. */
export function ToolStateChip({
  state,
  count,
}: {
  state: ToolState;
  /** How many of a folded run's calls it speaks for. */
  count?: number;
}) {
  const t = useT();
  return (
    <span
      data-slot="tool-state-chip"
      data-tool-state={state}
      className={cn(
        "inline-flex shrink-0 items-center gap-1 text-ui-11 leading-none",
        state === "running" ? "text-primary" : LOOK[state].tone,
      )}
    >
      {state === "running" ? (
        <span
          aria-hidden="true"
          className="ganjalf-status-busy size-1.5 rounded-full bg-primary"
        />
      ) : (
        <HugeiconsIcon
          icon={LOOK[state].icon}
          strokeWidth={2}
          className="size-3.5"
        />
      )}
      {t(LABEL[state])}
      {count === undefined ? null : ` (${count})`}
    </span>
  );
}
