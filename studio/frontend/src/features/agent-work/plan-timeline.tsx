// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: a plan step by step: who did what, when, in which order, and how it ended.

import { type ReactNode, useMemo, useState } from "react";
import type { TranslationKey } from "@/i18n";
import { useLocale, useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { useTimeFormat, withTimeFormat } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { Disclosure, TextBlock } from "./disclosure";
import { useNow } from "./live";
import {
  type PlanStep,
  type Span,
  formatDuration,
  headline,
  planSteps,
  timeScale,
  workedFor,
} from "./plan-steps";
import { ReviewDetails, reviewOutcome } from "./review-details";
import { StepIcon, StepLabel, stepBar } from "./step-status";
import { modelName } from "./trace-groups";
import type { AgentRun, AgentTask } from "./types";

const BUILT_IN: Record<string, TranslationKey> = {
  "general-purpose": "agentWork.roles.coder",
  explore: "agentWork.roles.researcher",
  reviewer: "agentWork.roles.reviewer",
};

export function useAgentName(): (agent: string | null) => string {
  const t = useT();
  // A plugin's agent goes by its own name.
  return (agent) => (agent && BUILT_IN[agent] ? t(BUILT_IN[agent]) : (agent ?? ""));
}

function Bars({ spans, place, now }: { spans: Span[]; place: (at: number) => number; now: number }) {
  return (
    <div aria-hidden="true" className="relative h-2 w-full overflow-hidden rounded-full bg-muted">
      {spans.map((span) => {
        const left = place(span.start);
        const right = span.open ? left : place(span.end ?? now);
        return (
          <span
            key={span.start}
            className={cn(
              "absolute inset-y-0 min-w-1.5 rounded-full",
              stepBar(span.state),
              span.end === null && !span.open && "animate-pulse motion-reduce:animate-none",
            )}
            style={{
              insetInlineStart: `${Math.min(left, 0.98) * 100}%`,
              width: `${Math.max(0, right - left) * 100}%`,
            }}
          />
        );
      })}
    </div>
  );
}

function Attempts({ task }: { task: AgentTask }) {
  const t = useT();
  const locale = useLocale();
  const agentName = useAgentName();
  useTimeFormat();
  const clock = new Intl.DateTimeFormat(
    locale,
    withTimeFormat({ day: "numeric", month: "short", hour: "numeric", minute: "2-digit" }, locale),
  );
  return (
    <ul className="space-y-2">
      {task.history.map((attempt, index) => (
        <li key={attempt.startedAt} className="flex items-start gap-2 text-ui-12">
          <StepIcon
            state={attempt.status === "completed" ? "done" : "failed"}
            className="mt-px size-4"
          />
          <div className="min-w-0 flex-1">
            <p>
              <span className="font-medium">{t("agentWork.attempt", { number: index + 1 })}</span>
              {" · "}
              {agentName(attempt.agent)}
              {" · "}
              {clock.format(attempt.startedAt)}
              {" · "}
              {formatDuration(attempt.finishedAt - attempt.startedAt)}
            </p>
            {attempt.error ? <p className="break-words text-muted-foreground">{attempt.error}</p> : null}
            {attempt.evidence && attempt.status === "completed" ? (
              <p className="text-muted-foreground">{t(`agentWork.evidence.${attempt.evidence.state}`)}</p>
            ) : null}
            <p className="break-all text-muted-foreground">
              {[
                attempt.model ? modelName(attempt.model) : null,
                t("agentWork.toolCalls", { count: attempt.toolCalls }),
                attempt.tokens > 0
                  ? t("agentWork.tokens", { count: attempt.tokens.toLocaleString(locale) })
                  : null,
              ]
                .filter(Boolean)
                .join(" · ")}
            </p>
          </div>
        </li>
      ))}
    </ul>
  );
}

function TaskDetails({ step }: { step: Extract<PlanStep, { kind: "task" }> }) {
  const t = useT();
  const { task, state } = step;
  return (
    <div className="space-y-3">
      {state === "interrupted" || state === "verify" ? (
        <p className="text-ui-13">{t(`agentWork.explain.${state}`)}</p>
      ) : task.error ? (
        <p className="break-words text-ui-13 text-destructive">{task.error}</p>
      ) : null}
      {task.history.length > 0 ? <Attempts task={task} /> : null}
      {task.result ? (
        <Disclosure label={t("agentWork.taskReport")}>
          <TextBlock>{task.result}</TextBlock>
        </Disclosure>
      ) : null}
      <Disclosure label={t("agentWork.instructions")}>
        <TextBlock>{task.content}</TextBlock>
      </Disclosure>
    </div>
  );
}

function StepRow({
  step,
  last,
  place,
  now,
  compact,
}: {
  step: PlanStep;
  last: boolean;
  place: (at: number) => number;
  now: number;
  compact: boolean;
}) {
  const t = useT();
  const agentName = useAgentName();
  const [open, setOpen] = useState(false);
  const expandable = step.kind === "task" || step.kind === "review";
  const worked = workedFor(step.spans, now);

  let title: string;
  let label: string | undefined;
  let meta: (string | null)[] = [];
  let details: ReactNode = null;
  if (step.kind === "task") {
    title =
      step.fixes === undefined
        ? headline(step.task.content)
        : t("agentWork.review.fix", { number: step.fixes });
    meta = [
      agentName(step.task.agent),
      step.spans.length > 1 ? t("agentWork.attempts", { count: step.spans.length }) : null,
      step.after.length > 0 ? t("agentWork.after", { tasks: step.after.join(", ") }) : null,
    ];
    details = <TaskDetails step={step} />;
  } else if (step.kind === "review") {
    title = t("agentWork.review.title", { number: step.number });
    label = t(reviewOutcome(step.review));
    details = <ReviewDetails review={step.review} />;
  } else if (step.kind === "reviewPlanned") {
    title = t("agentWork.review.plannedTitle");
    label = t(step.state === "waiting" ? "agentWork.review.planned" : "agentWork.review.notDone");
  } else {
    title = t("agentWork.planning");
  }

  const heading = (
    <>
      <span className="flex min-w-0 items-baseline gap-2">
        {step.kind === "task" && step.task.key ? (
          <code className="shrink-0 rounded bg-muted px-1.5 py-0.5 text-ui-11 text-muted-foreground">
            {step.task.key}
          </code>
        ) : null}
        <span className={cn("min-w-0 text-ui-14 font-medium", open ? "break-words" : "line-clamp-2 break-words")}>
          {title}
        </span>
      </span>
      <span className="mt-0.5 flex min-w-0 flex-wrap items-center gap-x-2 text-ui-12 text-muted-foreground">
        <StepLabel state={step.state} text={label} />
        {meta.filter(Boolean).map((text) => (
          <span key={text} className="min-w-0 break-words">
            {text}
          </span>
        ))}
      </span>
    </>
  );

  return (
    <li className="relative flex gap-3 pb-4 last:pb-0" data-step-state={step.state}>
      {last ? null : (
        <span aria-hidden="true" className="absolute bottom-0 start-[calc(9.5px*var(--ui-space-scale,1))] top-6 w-px bg-border" />
      )}
      <StepIcon state={step.state} className="mt-0.5 bg-background" />
      <div className="min-w-0 flex-1">
        <div className="flex items-start gap-4">
          {expandable ? (
            <button
              type="button"
              aria-expanded={open}
              onClick={() => setOpen(!open)}
              className="min-w-0 flex-1 cursor-pointer rounded-md text-left focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            >
              {heading}
            </button>
          ) : (
            <div className="min-w-0 flex-1">{heading}</div>
          )}
          <div className={cn("mt-1 w-40 shrink-0 items-center gap-2", compact ? "hidden" : "hidden sm:flex")}>
            {step.spans.length > 0 ? <Bars spans={step.spans} place={place} now={now} /> : null}
          </div>
          <span className="mt-0.5 min-w-16 shrink-0 whitespace-nowrap text-right text-ui-12 tabular-nums text-muted-foreground">
            {worked === null ? "" : formatDuration(worked)}
          </span>
          {expandable ? (
            <HugeiconsIcon
              icon={ChevronDownStandardIcon}
              aria-hidden="true"
              className={cn("mt-1 size-3.5 shrink-0 text-muted-foreground transition-transform", open && "rotate-180")}
            />
          ) : (
            <span className="w-3.5 shrink-0" />
          )}
        </div>
        {open ? <div className="mt-3">{details}</div> : null}
      </div>
    </li>
  );
}

/** `compact` leaves the time bars out, for the narrow card in a chat. */
export function PlanTimeline({ run, compact = false }: { run: AgentRun; compact?: boolean }) {
  const t = useT();
  const now = useNow(run.status === "running");
  const steps = useMemo(() => planSteps(run), [run]);
  const place = useMemo(() => timeScale(steps.flatMap((step) => step.spans), now), [steps, now]);
  return (
    <ol aria-label={t("agentWork.timeline")}>
      {steps.map((step, index) => (
        <StepRow
          key={step.id}
          step={step}
          last={index === steps.length - 1}
          place={place}
          now={now}
          compact={compact}
        />
      ))}
    </ol>
  );
}
