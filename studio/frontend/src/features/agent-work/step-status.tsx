// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the look of each state, the same in the timeline, the lists and the chat.

import {
  Alert02Icon,
  CancelCircleIcon,
  CheckmarkCircle02Icon,
  CircleIcon,
  HelpCircleIcon,
  Loading03Icon,
  MinusSignCircleIcon,
  PauseCircleIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { TranslationKey } from "@/i18n";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import type { RunPhase, StepState } from "./plan-steps";

const DONE = "text-emerald-600 dark:text-emerald-400";
const WARN = "text-amber-600 dark:text-amber-400";
const FAIL = "text-destructive";
const QUIET = "text-muted-foreground";

const STEP_LOOK: Record<StepState, { icon: typeof CircleIcon; tone: string; bar: string }> = {
  waiting: { icon: CircleIcon, tone: QUIET, bar: "bg-muted-foreground/40" },
  running: { icon: Loading03Icon, tone: "text-primary", bar: "bg-primary" },
  retrying: { icon: Loading03Icon, tone: WARN, bar: "bg-amber-500" },
  done: { icon: CheckmarkCircle02Icon, tone: DONE, bar: "bg-emerald-500" },
  warning: { icon: Alert02Icon, tone: WARN, bar: "bg-amber-500" },
  failed: { icon: CancelCircleIcon, tone: FAIL, bar: "bg-destructive" },
  interrupted: { icon: PauseCircleIcon, tone: WARN, bar: "bg-amber-500" },
  verify: { icon: HelpCircleIcon, tone: WARN, bar: "bg-amber-500" },
  notStarted: { icon: MinusSignCircleIcon, tone: QUIET, bar: "bg-muted-foreground/40" },
  cancelled: { icon: MinusSignCircleIcon, tone: QUIET, bar: "bg-muted-foreground/40" },
  replaced: { icon: MinusSignCircleIcon, tone: QUIET, bar: "bg-muted-foreground/40" },
};

export function stepBar(state: StepState): string {
  return STEP_LOOK[state].bar;
}

export function StepIcon({ state, className }: { state: StepState; className?: string }) {
  const look = STEP_LOOK[state];
  return (
    <HugeiconsIcon
      icon={look.icon}
      strokeWidth={1.75}
      aria-hidden="true"
      className={cn(
        "size-5 shrink-0",
        look.tone,
        (state === "running" || state === "retrying") && "animate-spin motion-reduce:animate-none",
        className,
      )}
    />
  );
}

/** The state in words; `text` says it better where there is more to say. */
export function StepLabel({ state, text }: { state: StepState; text?: string }) {
  const t = useT();
  return (
    <span className={cn("text-ui-12 font-medium", STEP_LOOK[state].tone)}>
      {text ?? t(`agentWork.state.${state}`)}
    </span>
  );
}

const PHASE_STATE: Record<RunPhase, StepState> = {
  planning: "running",
  running: "running",
  reviewing: "running",
  completed: "done",
  failed: "failed",
  cancelled: "cancelled",
  interrupted: "interrupted",
  asking: "verify",
};

const PHASE_LABEL = {
  planning: "agentWork.phase.planning",
  running: "agentWork.state.running",
  reviewing: "agentWork.phase.reviewing",
  completed: "agentWork.phase.completed",
  failed: "agentWork.phase.failed",
  cancelled: "agentWork.phase.cancelled",
  interrupted: "agentWork.phase.interrupted",
  asking: "agentWork.approval.heading",
} as const satisfies Record<RunPhase, TranslationKey>;

export function phaseState(phase: RunPhase): StepState {
  return PHASE_STATE[phase];
}

export function usePhaseLabel(phase: RunPhase): string {
  return useT()(PHASE_LABEL[phase]);
}

export function PhasePill({ phase }: { phase: RunPhase }) {
  const label = usePhaseLabel(phase);
  const state = PHASE_STATE[phase];
  return (
    <span className="inline-flex shrink-0 items-center gap-1.5 rounded-full bg-muted px-2.5 py-1 text-ui-12 font-medium">
      <StepIcon state={state} className="size-3.5" />
      <span className={STEP_LOOK[state].tone}>{label}</span>
    </span>
  );
}
