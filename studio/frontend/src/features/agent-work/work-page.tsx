// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the page for the agent's larger work: plans, the record of executions, processes.

import { AiBrain01Icon, ArrowLeft02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Link, useSearch } from "@tanstack/react-router";
import { lazy, Suspense, useState } from "react";
import { Button, buttonVariants } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { useChatProjects } from "@/features/chat";
import { useSettingsDialogStore } from "@/features/settings";
import { formatRelativeTime, useLocale, useT } from "@/i18n";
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
import { ALL, Filter } from "./filter";
import { InterruptedPlan, InterruptedStep } from "./interrupted-notice";
import { ACTIVE_POLL_MS, useLive, useNow } from "./live";
import { Loaded } from "./loaded";
import { PlanProgress } from "./plan-card";
import { PlanFilesSection, PlanProof, ReportDownload } from "./plan-result";
import { headline, formatDuration, progress, runPhase } from "./plan-steps";
import { PlanTimeline } from "./plan-timeline";
import { MachineStrip } from "./machine-strip";
import { saidGoal } from "./said";
import { PhasePill, StepIcon, phaseState } from "./step-status";
import { modelName } from "./trace-groups";
import { TraceView } from "./trace-view";
import type { AgentRun, AgentRunSummary, AgentTraceSummary, RunStatus, StoredJob } from "./types";

const IDLE_MS = 10_000;

export type WorkView = "plans" | "history" | "processes" | "memory" | "benchmark";
const VIEWS: WorkView[] = ["plans", "history", "processes", "memory", "benchmark"];
// Looked at now and then: not part of what opens the page.
const MemoryView = lazy(() => import("./memory-view"));
const BenchmarkView = lazy(() => import("./benchmark-view"));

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
          <p className="truncate text-ui-15 font-semibold">{headline(saidGoal(run.goal, t))}</p>
          <p className="truncate text-ui-12 text-muted-foreground">
            {[
              total > 0 ? t("agentWork.progress", { done, total }) : null,
              (run.status === "completed" || run.status === "failed") && run.verification && run.verification.state !== "verified"
                ? t(`agentWork.proof.${run.verification.state}`)
                : null,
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

/** Ganjalf (QA O-014): an interrupted plan belongs in the box too, not only in the list below it. */
export function interruptedPlans(runs: AgentRunSummary[]): AgentRunSummary[] {
  return runs.filter((run) => run.status === "interrupted");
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
          {steps.length + interruptedPlans(runs).length > 0 ? (
            <section className="space-y-2" aria-label={t("agentWork.interrupted.heading")}>
              <h2 className="px-4 text-ui-14 font-medium text-muted-foreground">
                {t("agentWork.interrupted.heading")}
              </h2>
              {interruptedPlans(runs).map((run) => (
                <InterruptedPlan
                  key={run.id}
                  run={run}
                  onChanged={changed}
                  goToChat={
                    run.threadId ? <ChatLink threadId={run.threadId} className={LINK_BUTTON} /> : null
                  }
                  extra={
                    <Link
                      to="/agent-work"
                      search={{ plan: run.id }}
                      className="px-2 text-ui-13 font-medium underline-offset-2 hover:underline"
                    >
                      {t("agentWork.details")}
                    </Link>
                  }
                />
              ))}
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
            {headline(saidGoal(trace.goal ?? trace.threadTitle ?? t("agentWork.untitled"), t))}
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
  const t = useT();
  const { projects } = useChatProjects();
  const [project, setProject] = useState(ALL);
  const [model, setModel] = useState(ALL);
  const [status, setStatus] = useState(ALL);
  const names = new Map(projects.map((item) => [item.id, item.name]));
  return (
    <Loaded
      live={live}
      empty={{
        when: (traces) => traces.length === 0,
        title: "agentWork.empty.history",
        text: "agentWork.empty.historyText",
      }}
    >
      {(traces) => {
        const only = <T extends string>(values: (T | null | undefined)[]) =>
          [...new Set(values.filter((value): value is T => Boolean(value)))].sort();
        const shown = traces.filter(
          (trace) =>
            (project === ALL || trace.projectId === project) &&
            (model === ALL || trace.model === model) &&
            (status === ALL || TRACE_STATES[trace.status] === status),
        );
        return (
          <div className="space-y-3">
            <div className="flex flex-wrap gap-3 px-4">
              <Filter
                label={t("agentWork.filter.project")}
                value={project}
                onChange={setProject}
                options={only(traces.map((trace) => trace.projectId)).map((id) => [id, names.get(id) ?? id])}
              />
              <Filter
                label={t("agentWork.model")}
                value={model}
                onChange={setModel}
                options={only(traces.map((trace) => trace.model)).map((id) => [id, modelName(id)])}
              />
              <Filter
                label={t("agentWork.filter.status")}
                value={status}
                onChange={setStatus}
                options={only(traces.map((trace) => TRACE_STATES[trace.status])).map((id) => [
                  id,
                  t(id === "running" ? "agentWork.state.running" : `agentWork.phase.${id}`),
                ])}
              />
            </div>
            {shown.length === 0 ? (
              <p className="px-4 text-ui-13 text-muted-foreground">{t("agentWork.filter.none")}</p>
            ) : null}
            <ul>
              {shown.map((trace) => (
                <TraceRow key={trace.id} trace={trace} ago={ago} />
              ))}
            </ul>
          </div>
        );
      }}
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
              <h1 className="break-words text-ui-21 font-semibold leading-tight">{headline(saidGoal(run.goal, t))}</h1>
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
            <PlanProof run={run} />
            {run.error && run.status !== "interrupted" ? (
              <p className="break-words text-ui-13 text-muted-foreground">{run.error}</p>
            ) : null}
            <PlanTimeline run={run} />
            <PlanFilesSection run={run} />
            {run.report && run.status !== "running" ? (
              <Disclosure label={t("agentWork.report")}>
                <TextBlock>{run.report}</TextBlock>
              </Disclosure>
            ) : null}
            {run.status === "running" ? null : <ReportDownload id={run.id} />}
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
                    {headline(saidGoal(trace.goal ?? trace.threadTitle ?? t("agentWork.untitled"), t))}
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
      {view === "plans" ? (
        <>
          <MachineStrip />
          <PlansView />
        </>
      ) : view === "history" ? (
        <HistoryView />
      ) : view === "processes" ? (
        <ProcessesView />
      ) : (
        <Suspense fallback={null}>{view === "memory" ? <MemoryView /> : <BenchmarkView />}</Suspense>
      )}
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
