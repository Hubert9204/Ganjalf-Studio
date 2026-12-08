// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the page for the agent's larger work: plans, the record of executions, processes.

import { AiBrain01Icon, ArrowLeft02Icon, CheckListIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Link, useSearch } from "@tanstack/react-router";
import type { ReactNode } from "react";
import { Button, buttonVariants } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { Skeleton } from "@/components/ui/skeleton";
import { useSettingsDialogStore } from "@/features/settings";
import { type TranslationKey, formatRelativeTime, useLocale, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import {
  getRun,
  getStoredJob,
  getTrace,
  listInterruptedTasks,
  listRuns,
  listStoredJobs,
  listTraces,
} from "./api";
import { WaitingApprovals } from "./approvals";
import { Disclosure, TextBlock } from "./disclosure";
import { InterruptedPlan, InterruptedStep } from "./interrupted-notice";
import { ACTIVE_POLL_MS, type Live, useLive, useNow } from "./live";
import { PlanProgress } from "./plan-card";
import { headline, formatDuration, progress, runPhase } from "./plan-steps";
import { PlanTimeline } from "./plan-timeline";
import { PhasePill, StepIcon, phaseState } from "./step-status";
import { TraceView } from "./trace-view";
import type { AgentRun, AgentRunSummary, AgentTraceSummary, RunStatus, StoredJob } from "./types";

const IDLE_MS = 10_000;

export type WorkView = "plans" | "history" | "processes";
const VIEWS: WorkView[] = ["plans", "history", "processes"];

const LINK_BUTTON = buttonVariants({ variant: "primary", size: "sm" });

function useAgo(): (at: number) => string {
  const locale = useLocale();
  const now = useNow(true);
  return (at) => {
    const seconds = Math.min(-1, Math.round((at - now) / 1000));
    if (seconds > -60) return formatRelativeTime(locale, seconds, "second");
    if (seconds > -3600) return formatRelativeTime(locale, Math.round(seconds / 60), "minute");
    if (seconds > -86_400) return formatRelativeTime(locale, Math.round(seconds / 3600), "hour");
    return formatRelativeTime(locale, Math.round(seconds / 86_400), "day");
  };
}

function ChatLink({ threadId, className }: { threadId: string; className?: string }) {
  const t = useT();
  return (
    <Link
      to="/chat"
      search={{ thread: threadId }}
      className={className ?? "shrink-0 text-ui-13 font-medium underline-offset-2 hover:underline"}
    >
      {t("agentWork.openChat")}
    </Link>
  );
}

/** Loading, a failure with nothing to show, an empty list, or the content. */
function Loaded<T>({
  live,
  empty,
  children,
}: {
  live: Live<T>;
  empty?: { when: (data: T) => boolean; title: TranslationKey; text: TranslationKey };
  children: (data: T) => ReactNode;
}) {
  const t = useT();
  if (live.data === null) {
    if (live.error === null) {
      return (
        <div className="space-y-3" aria-busy="true">
          <Skeleton className="h-14 rounded-xl" />
          <Skeleton className="h-14 rounded-xl" />
          <Skeleton className="h-14 rounded-xl" />
        </div>
      );
    }
    return (
      <div className="mt-12 flex flex-col items-center gap-3 text-center">
        <p className="text-sm text-muted-foreground">{t("agentWork.loadFailed")}</p>
        <p className="max-w-md text-ui-13 text-muted-foreground">{live.error}</p>
        <Button variant="outline" onClick={() => void live.refresh()}>
          {t("agentWork.retry")}
        </Button>
      </div>
    );
  }
  if (empty?.when(live.data)) {
    return (
      <div className="mt-12 flex flex-col items-center gap-2 text-center">
        <span className="mb-2 flex size-12 items-center justify-center rounded-2xl bg-muted text-foreground/70">
          <HugeiconsIcon icon={CheckListIcon} strokeWidth={1.75} className="size-6" />
        </span>
        <p className="text-ui-15 font-semibold">{t(empty.title)}</p>
        <p className="max-w-md text-sm text-muted-foreground">{t(empty.text)}</p>
      </div>
    );
  }
  return (
    <>
      {live.error ? (
        <p role="status" className="mb-3 text-ui-12 text-destructive">
          {t("agentWork.stale")}
        </p>
      ) : null}
      {children(live.data)}
    </>
  );
}

const ROW =
  "flex items-center gap-4 rounded-xl px-4 py-3 transition-colors hover:bg-muted/70 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring";

function PlanRow({ run, ago }: { run: AgentRunSummary; ago: (at: number) => string }) {
  const t = useT();
  const phase = runPhase(run);
  const { done, total } = progress(run);
  return (
    <li>
      <Link to="/agent-work" search={{ plan: run.id }} className={ROW}>
        <StepIcon state={phaseState(phase)} />
        <div className="min-w-0 flex-1">
          <p className="truncate text-ui-15 font-semibold">{headline(run.goal)}</p>
          <p className="truncate text-ui-12 text-muted-foreground">
            {[
              total > 0 ? t("agentWork.progress", { done, total }) : null,
              run.threadTitle,
              ago(run.createdAt),
            ]
              .filter(Boolean)
              .join(" · ")}
          </p>
        </div>
        {run.status === "running" && total > 0 ? (
          <Progress
            aria-hidden="true"
            className="hidden h-1.5 w-24 shrink-0 sm:flex"
            value={(done / total) * 100}
          />
        ) : null}
        <PhasePill phase={phase} />
      </Link>
    </li>
  );
}

function PlansView() {
  const t = useT();
  const ago = useAgo();
  const live = useLive(
    "plans",
    async () => ({ runs: await listRuns(), steps: await listInterruptedTasks() }),
    (data) => (data?.runs.some((run) => run.status === "running") ? ACTIVE_POLL_MS : IDLE_MS),
  );
  const changed = () => void live.refresh();
  return (
    <Loaded
      live={live}
      empty={{
        when: ({ runs, steps }) => runs.length + steps.length === 0,
        title: "agentWork.empty.plans",
        text: "agentWork.empty.plansText",
      }}
    >
      {({ runs, steps }) => (
        <div className="space-y-6">
          {steps.length > 0 ? (
            <section className="space-y-2" aria-label={t("agentWork.interrupted.heading")}>
              <h2 className="px-4 text-ui-14 font-medium text-muted-foreground">
                {t("agentWork.interrupted.heading")}
              </h2>
              {steps.map((task) => (
                <InterruptedStep
                  key={task.id}
                  task={task}
                  onChanged={changed}
                  goToChat={
                    task.threadId ? <ChatLink threadId={task.threadId} className={LINK_BUTTON} /> : null
                  }
                />
              ))}
            </section>
          ) : null}
          <ul>
            {runs.map((run) => (
              <PlanRow key={run.id} run={run} ago={ago} />
            ))}
          </ul>
        </div>
      )}
    </Loaded>
  );
}

const TRACE_STATES: Record<string, RunStatus> = {
  queued: "running",
  running: "running",
  cancelling: "running",
  completed: "completed",
  failed: "failed",
  cancelled: "cancelled",
  interrupted: "interrupted",
  timed_out: "failed",
};

function TraceRow({ trace, ago }: { trace: AgentTraceSummary; ago: (at: number) => string }) {
  const t = useT();
  const status = TRACE_STATES[trace.status];
  return (
    <li>
      <Link to="/agent-work" search={{ trace: trace.id }} className={ROW}>
        <div className="min-w-0 flex-1">
          <p className="truncate text-ui-14 font-medium">
            {headline(trace.goal ?? trace.threadTitle ?? t("agentWork.untitled"))}
          </p>
          <p className="truncate text-ui-12 text-muted-foreground">
            {[
              t(trace.kind === "plan" ? "agentWork.kind.plan" : "agentWork.kind.chat"),
              t("agentWork.events", { count: trace.eventCount }),
              trace.failedTools > 0 ? t("agentWork.failedCalls", { count: trace.failedTools }) : null,
              ago(trace.createdAt),
            ]
              .filter(Boolean)
              .join(" · ")}
          </p>
        </div>
        {status ? <PhasePill phase={status} /> : <span className="text-ui-12">{trace.status}</span>}
      </Link>
    </li>
  );
}

function HistoryView() {
  const ago = useAgo();
  const live = useLive("traces", listTraces, (data) =>
    data?.some((trace) => TRACE_STATES[trace.status] === "running") ? ACTIVE_POLL_MS * 2 : IDLE_MS,
  );
  return (
    <Loaded
      live={live}
      empty={{
        when: (traces) => traces.length === 0,
        title: "agentWork.empty.history",
        text: "agentWork.empty.historyText",
      }}
    >
      {(traces) => (
        <ul>
          {traces.map((trace) => (
            <TraceRow key={trace.id} trace={trace} ago={ago} />
          ))}
        </ul>
      )}
    </Loaded>
  );
}

function JobOutput({ id }: { id: string }) {
  const t = useT();
  const live = useLive(`job:${id}`, () => getStoredJob(id), (job) =>
    job && TRACE_STATES[job.status] === "running" ? ACTIVE_POLL_MS : null,
  );
  return (
    <Loaded live={live}>
      {(job) =>
        job.output ? (
          <TextBlock mono>{job.output}</TextBlock>
        ) : (
          <p className="text-ui-12 text-muted-foreground">{t("agentWork.noOutput")}</p>
        )
      }
    </Loaded>
  );
}

function JobRow({ job, ago }: { job: StoredJob; ago: (at: number) => string }) {
  const t = useT();
  const status = TRACE_STATES[job.status];
  return (
    <li className="space-y-1.5 px-4 py-3">
      <div className="flex items-start gap-4">
        <div className="min-w-0 flex-1">
          <code className="line-clamp-2 break-all text-ui-13">{job.command}</code>
          <p className="text-ui-12 text-muted-foreground">
            {[
              job.id,
              job.exitCode === null ? null : t("agentWork.exitCode", { code: job.exitCode }),
              job.startedAt !== null && job.finishedAt !== null && job.status !== "interrupted"
                ? formatDuration(job.finishedAt - job.startedAt)
                : null,
              ago(job.createdAt),
            ]
              .filter(Boolean)
              .join(" · ")}
          </p>
          {job.status === "interrupted" ? (
            <p className="text-ui-12 text-muted-foreground">{t("agentWork.explain.job")}</p>
          ) : job.detail && job.exitCode === null ? (
            <p className="break-words text-ui-12 text-muted-foreground">{job.detail}</p>
          ) : null}
        </div>
        {status ? <PhasePill phase={status} /> : <span className="text-ui-12">{job.status}</span>}
      </div>
      <Disclosure label={t("agentWork.output")}>
        <JobOutput id={job.id} />
      </Disclosure>
    </li>
  );
}

function ProcessesView() {
  const ago = useAgo();
  const live = useLive("jobs", listStoredJobs, (data) =>
    data?.some((job) => TRACE_STATES[job.status] === "running") ? ACTIVE_POLL_MS * 2 : IDLE_MS,
  );
  return (
    <Loaded
      live={live}
      empty={{
        when: (jobs) => jobs.length === 0,
        title: "agentWork.empty.processes",
        text: "agentWork.empty.processesText",
      }}
    >
      {(jobs) => (
        <ul className="divide-y divide-border/60">
          {jobs.map((job) => (
            <JobRow key={job.id} job={job} ago={ago} />
          ))}
        </ul>
      )}
    </Loaded>
  );
}

function BackLink({ view }: { view: WorkView }) {
  const t = useT();
  return (
    <Link
      to="/agent-work"
      search={view === "plans" ? {} : { view }}
      className="inline-flex items-center gap-1.5 rounded-md text-ui-13 font-medium text-muted-foreground hover:text-foreground"
    >
      <HugeiconsIcon icon={ArrowLeft02Icon} strokeWidth={1.75} className="size-4 rtl:rotate-180" />
      {t(`agentWork.view.${view}`)}
    </Link>
  );
}

function PlanDetail({ id }: { id: string }) {
  const t = useT();
  const ago = useAgo();
  const live = useLive(`plan:${id}`, () => getRun(id), (run: AgentRun | null) =>
    run?.status === "running" ? ACTIVE_POLL_MS : IDLE_MS,
  );
  return (
    <div className="space-y-6">
      <BackLink view="plans" />
      <Loaded live={live}>
        {(run) => (
          <div className="space-y-6">
            <header className="space-y-2">
              <h1 className="break-words text-ui-21 font-semibold leading-tight">{headline(run.goal)}</h1>
              <p className="flex flex-wrap items-center gap-x-3 gap-y-1 text-ui-13 text-muted-foreground">
                <span>{ago(run.createdAt)}</span>
                {run.threadTitle ? <span className="min-w-0 truncate">{run.threadTitle}</span> : null}
                {run.threadId ? <ChatLink threadId={run.threadId} /> : null}
                {run.config.device ? (
                  <span className="min-w-0 break-all">
                    {[run.config.device.name, run.config.device.path].filter(Boolean).join(" · ")}
                  </span>
                ) : null}
              </p>
              {run.goal.trim() !== headline(run.goal) ? (
                <Disclosure label={t("agentWork.wholeGoal")}>
                  <TextBlock>{run.goal}</TextBlock>
                </Disclosure>
              ) : null}
            </header>
            {run.status === "interrupted" ? (
              <InterruptedPlan
                run={run}
                onChanged={() => void live.refresh()}
                goToChat={run.threadId ? <ChatLink threadId={run.threadId} className={LINK_BUTTON} /> : null}
              />
            ) : null}
            <PlanProgress run={run} />
            {run.error && run.status !== "interrupted" ? (
              <p className="break-words text-ui-13 text-muted-foreground">{run.error}</p>
            ) : null}
            <PlanTimeline run={run} />
            {run.report && run.status !== "running" ? (
              <Disclosure label={t("agentWork.report")}>
                <TextBlock>{run.report}</TextBlock>
              </Disclosure>
            ) : null}
            {run.traceIds.map((traceId, index) => (
              <Link
                key={traceId}
                to="/agent-work"
                search={{ trace: traceId }}
                className="me-4 text-ui-13 font-medium underline-offset-2 hover:underline"
              >
                {t("agentWork.everyStep")}
                {run.traceIds.length > 1 ? ` (${index + 1})` : ""}
              </Link>
            ))}
          </div>
        )}
      </Loaded>
    </div>
  );
}

function TraceDetail({ id }: { id: string }) {
  const t = useT();
  const ago = useAgo();
  const live = useLive(`trace:${id}`, () => getTrace(id), (trace) =>
    trace && TRACE_STATES[trace.status] === "running" ? ACTIVE_POLL_MS : IDLE_MS,
  );
  return (
    <div className="space-y-6">
      <BackLink view="history" />
      <Loaded live={live}>
        {(trace) => {
          const status = TRACE_STATES[trace.status];
          return (
            <div className="space-y-6">
              <header className="space-y-2">
                <div className="flex items-start justify-between gap-4">
                  <h1 className="min-w-0 break-words text-ui-21 font-semibold leading-tight">
                    {headline(trace.goal ?? trace.threadTitle ?? t("agentWork.untitled"))}
                  </h1>
                  {status ? <PhasePill phase={status} /> : null}
                </div>
                <p className="flex flex-wrap items-center gap-x-3 gap-y-1 text-ui-13 text-muted-foreground">
                  <span>{t(trace.kind === "plan" ? "agentWork.kind.plan" : "agentWork.kind.chat")}</span>
                  <span>{ago(trace.createdAt)}</span>
                  {trace.threadId ? <ChatLink threadId={trace.threadId} /> : null}
                </p>
              </header>
              <TraceView trace={trace} />
            </div>
          );
        }}
      </Loaded>
    </div>
  );
}

function Overview({ view }: { view: WorkView }) {
  const t = useT();
  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-4">
        <h1 className="text-ui-30 font-semibold leading-[1.04] tracking-[-0.028em] sm:text-ui-34">
          {t("agentWork.title")}
        </h1>
        <Button
          variant="outline"
          onClick={() =>
            useSettingsDialogStore.getState().openDialog("chat", { scrollTarget: "chat-model-roles" })
          }
        >
          <HugeiconsIcon icon={AiBrain01Icon} strokeWidth={1.75} className="size-icon" />
          {t("agentWork.roles.title")}
        </Button>
      </div>
      <p className="mt-4 max-w-2xl text-ui-15 text-muted-foreground">{t("agentWork.description")}</p>
      <nav className="mb-6 mt-8 flex flex-wrap gap-1 border-b border-border/60" aria-label={t("agentWork.title")}>
        {VIEWS.map((candidate) => (
          <Link
            key={candidate}
            to="/agent-work"
            search={candidate === "plans" ? {} : { view: candidate }}
            aria-current={candidate === view ? "page" : undefined}
            className={cn(
              "-mb-px border-b-2 px-3 py-2 text-ui-14 font-medium",
              candidate === view
                ? "border-foreground text-foreground"
                : "border-transparent text-muted-foreground hover:text-foreground",
            )}
          >
            {t(`agentWork.view.${candidate}`)}
          </Link>
        ))}
      </nav>
      <WaitingApprovals chatLink={(threadId) => <ChatLink threadId={threadId} />} />
      {view === "plans" ? <PlansView /> : view === "history" ? <HistoryView /> : <ProcessesView />}
    </>
  );
}

export function WorkPage() {
  const { plan, trace, view } = useSearch({ from: "/agent-work" });
  return (
    <main className="mx-auto w-full max-w-4xl px-6 pb-10 pt-8 font-heading max-sm:px-4 sm:px-10">
      {plan ? (
        <PlanDetail key={plan} id={plan} />
      ) : trace ? (
        <TraceDetail key={trace} id={trace} />
      ) : (
        <Overview view={view ?? "plans"} />
      )}
    </main>
  );
}
