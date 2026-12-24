// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: one execution from start to end, in plain words; the technical data is one switch away.

import {
  AiBrain01Icon,
  BrowserIcon,
  BotIcon,
  CheckListIcon,
  CodeIcon,
  ComputerTerminal01Icon,
  File01Icon,
  FlowIcon,
  Globe02Icon,
  Message01Icon,
  PauseCircleIcon,
  PencilEdit02Icon,
  PlayIcon,
  RefreshIcon,
  Search01Icon,
  Tick02Icon,
  Wrench01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Link } from "@tanstack/react-router";
import { useId, useMemo, useState } from "react";
import { Switch } from "@/components/ui/switch";
import type { TranslationKey } from "@/i18n";
import { useLocale, useT } from "@/i18n";
import { useTimeFormat, withTimeFormat } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import { Disclosure, TextBlock } from "./disclosure";
import { ALL, Filter } from "./filter";
import { formatDuration } from "./plan-steps";
import { useAgentName } from "./plan-timeline";
import { saidGoal } from "./said";
import { type ToolKind, type TraceGroup, callSubject, dataNumber, dataText, modelName, traceGroups } from "./trace-groups";
import type { AgentTrace, TraceEvent } from "./types";

const TOOL_ICONS: Record<ToolKind, typeof File01Icon> = {
  read: File01Icon,
  search: Search01Icon,
  edit: PencilEdit02Icon,
  command: ComputerTerminal01Icon,
  python: CodeIcon,
  web: Globe02Icon,
  page: BrowserIcon,
  media: PlayIcon,
  tasks: CheckListIcon,
  agent: BotIcon,
  other: Wrench01Icon,
};

const EVENT_ICONS: Record<string, typeof File01Icon> = {
  request: Message01Icon,
  plan: FlowIcon,
  model: AiBrain01Icon,
  agent_end: BotIcon,
  task_end: Tick02Icon,
  retry: RefreshIcon,
  review_start: Search01Icon,
  review: CheckListIcon,
  checks: CheckListIcon,
  wait: PauseCircleIcon,
  replan: FlowIcon,
  memory: AiBrain01Icon,
  end: Tick02Icon,
};

const VERDICTS: Record<string, TranslationKey> = {
  APPROVED: "agentWork.review.approved",
  APPROVED_WITH_WARNINGS: "agentWork.review.warnings",
  UNVERIFIABLE: "agentWork.review.unverifiable",
  CHANGES_REQUESTED: "agentWork.review.rejected",
  REJECTED: "agentWork.review.refused",
  none: "agentWork.review.none",
};

const TASK_ENDINGS: Record<string, TranslationKey> = {
  completed: "agentWork.state.done",
  cancelled: "agentWork.state.cancelled",
  blocked: "agentWork.state.failed",
};

const PLAN_ENDINGS: Record<string, TranslationKey> = {
  completed: "agentWork.phase.completed",
  failed: "agentWork.phase.failed",
  cancelled: "agentWork.phase.cancelled",
  interrupted: "agentWork.phase.interrupted",
};

/** A step the user should notice: a failed call, a task that did not finish, a rejection. */
function isProblem(group: TraceGroup): boolean {
  const { status } = group.events[0];
  if (group.kind === "tool") return group.failed === group.events.length;
  if (group.kind === "retry") return true;
  if (group.kind === "agent_end") return status !== "completed";
  return ["error", "blocked", "failed", "CHANGES_REQUESTED", "REJECTED", "none"].includes(status ?? "");
}

function useGroupText(): (group: TraceGroup) => string {
  const t = useT();
  const agentName = useAgentName();
  return (group) => {
    const event = group.events[0];
    const ending = (group.kind === "end" ? PLAN_ENDINGS : TASK_ENDINGS)[event.status ?? ""];
    switch (group.kind) {
      case "tool":
        return group.tool === "other"
          ? t("agentWork.tool.other", { tool: event.name ?? "" })
          : t(`agentWork.tool.${group.tool ?? "other"}`, { tool: event.name ?? "" });
      case "request":
        return t(event.status === "resumed" ? "agentWork.event.resumed" : "agentWork.event.request");
      case "plan":
        return event.status === "error"
          ? t("agentWork.event.planFailed")
          : event.name === "tasks"
            ? t("agentWork.event.tasks", {
                count: Array.isArray(event.data.tasks) ? event.data.tasks.length : 0,
              })
            : t("agentWork.event.planned");
      case "model":
        return t("agentWork.event.model", { model: modelName(dataText(event, "model")) || "?" });
      case "agent_end":
        return t(event.status === "completed" ? "agentWork.event.agentDone" : "agentWork.event.agentStopped", {
          agent: agentName(event.name),
        });
      case "retry":
        return t("agentWork.event.retry", { agent: agentName(event.name) });
      case "task_end":
        return t("agentWork.event.taskEnd", {
          task: event.name ?? "",
          state: ending ? t(ending) : (event.status ?? ""),
        });
      case "review_start":
        return t("agentWork.review.running");
      case "review":
        return t(VERDICTS[event.status ?? "none"] ?? "agentWork.review.none");
      case "checks":
        return t(event.name === "checks_before" ? "agentWork.event.checks" : "agentWork.event.checksAfter");
      case "wait":
        if (event.status === "held") return t("agentWork.event.held");
        return t(event.status === "reduced" ? "agentWork.event.reduced" : "agentWork.event.wait");
      case "replan":
        return t(event.status === "ok" ? "agentWork.event.replan" : "agentWork.event.noReplan");
      case "memory":
        return t("agentWork.event.memory", { count: dataNumber(event, "entries") ?? 0 });
      case "end":
        return t("agentWork.event.end", { state: ending ? t(ending) : (event.status ?? "") });
      default:
        return event.name ?? group.kind;
    }
  };
}

const PROBLEMS: Record<string, TranslationKey> = {
  not_loaded: "agentWork.roles.problem.not_loaded",
  no_tools: "agentWork.roles.problem.no_tools",
};

/** The one line that says what a step was about. */
function groupSubject(group: TraceGroup, t: ReturnType<typeof useT>): string {
  const [event] = group.events;
  if (group.kind === "model") {
    const problem = PROBLEMS[dataText(event, "problem")];
    if (problem) return t(problem);
    const reason = dataText(event, "reason");
    // That the chat's model works, or the chosen one, needs no explanation.
    return reason === "the chat's model" || reason === "chosen for this role" ? "" : reason;
  }
  if (group.kind === "tool") {
    return [...new Set(group.events.map(callSubject).filter(Boolean))].slice(0, 4).join(" · ");
  }
  if (event.status === "held" && dataText(event, "others")) {
    return [`${event.name} ← ${dataText(event, "others")}`, dataText(event, "files")].filter(Boolean).join(" · ");
  }
  return saidGoal(dataText(event, "goal"), t) || dataText(event, "reason") || dataText(event, "error") || dataText(event, "detail");
}

function Technical({ event }: { event: TraceEvent }) {
  const t = useT();
  const tokens = dataNumber(event, "prompt_tokens");
  const result = dataText(event, "result");
  const rest = Object.fromEntries(Object.entries(event.data).filter(([name]) => name !== "result"));
  return (
    <li className="space-y-1.5 rounded-lg border border-border/60 p-2.5">
      <p className="flex flex-wrap gap-x-2 text-ui-11 text-muted-foreground">
        <code>#{event.seq}</code>
        <code>{[event.kind, event.name].filter(Boolean).join(" / ")}</code>
        {event.status ? <code>{event.status}</code> : null}
        {event.durationMs !== null ? <span>{(event.durationMs / 1000).toFixed(1)} s</span> : null}
        {tokens !== null ? (
          <span>
            {tokens} + {dataNumber(event, "completion_tokens") ?? 0} tok
          </span>
        ) : null}
      </p>
      {Object.keys(rest).length > 0 ? <TextBlock mono>{JSON.stringify(rest, null, 2)}</TextBlock> : null}
      {result ? (
        <Disclosure label={t("agentWork.output")}>
          <TextBlock mono>{result}</TextBlock>
        </Disclosure>
      ) : null}
    </li>
  );
}

function GroupRow({ group, technical, clock }: { group: TraceGroup; technical: boolean; clock: Intl.DateTimeFormat }) {
  const t = useT();
  const text = useGroupText()(group);
  const agentName = useAgentName();
  const [event] = group.events;
  const problem = isProblem(group);
  const subject = groupSubject(group, t);
  const ms = group.events.reduce((sum, item) => sum + (item.durationMs ?? 0), 0);
  const icon = group.tool ? TOOL_ICONS[group.tool] : (EVENT_ICONS[group.kind] ?? FlowIcon);
  const who = [event.agent && group.kind !== "agent_end" ? agentName(event.agent) : null, event.taskId]
    .filter(Boolean)
    .join(" · ");
  return (
    <li className="flex gap-3 py-2">
      <HugeiconsIcon
        icon={icon}
        strokeWidth={1.75}
        aria-hidden="true"
        className={cn("mt-0.5 size-4 shrink-0", problem ? "text-destructive" : "text-muted-foreground")}
      />
      <div className="min-w-0 flex-1">
        <p className="flex items-baseline gap-2 text-ui-13">
          <span className={cn("min-w-0 break-words font-medium", problem && "text-destructive")}>{text}</span>
          {group.events.length > 1 ? (
            <span className="shrink-0 text-muted-foreground">×{group.events.length}</span>
          ) : null}
          {group.failed > 0 && group.events.length > 1 ? (
            <span className="shrink-0 text-destructive">{t("agentWork.failedCalls", { count: group.failed })}</span>
          ) : null}
          <span className="ms-auto shrink-0 text-ui-11 tabular-nums text-muted-foreground">
            {clock.format(event.at)}
            {ms >= 1000 ? ` · ${formatDuration(ms)}` : ""}
          </span>
        </p>
        {who || subject ? (
          <p className="truncate text-ui-12 text-muted-foreground" title={subject || undefined}>
            {[who, subject].filter(Boolean).join(" — ")}
          </p>
        ) : null}
        {group.planId ? (
          <Link
            to="/agent-work"
            search={{ plan: group.planId }}
            className="text-ui-12 font-medium underline-offset-2 hover:underline"
          >
            {t("agentWork.details")}
          </Link>
        ) : null}
        {technical ? (
          <ul className="mt-2 space-y-2">
            {group.events.map((item) => (
              <Technical key={item.seq} event={item} />
            ))}
          </ul>
        ) : null}
      </div>
    </li>
  );
}

function known(events: TraceEvent[], name: (event: TraceEvent) => string | null): string[] {
  return [...new Set(events.flatMap((event) => name(event) ?? []))].sort();
}

export function TraceView({ trace }: { trace: AgentTrace }) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const id = useId();
  const [technical, setTechnical] = useState(false);
  const [agent, setAgent] = useState(ALL);
  const [tool, setTool] = useState(ALL);
  const [problems, setProblems] = useState(false);
  const agentName = useAgentName();
  const agents = useMemo(() => known(trace.events, (event) => event.agent), [trace.events]);
  const tools = useMemo(
    () => known(trace.events, (event) => (event.kind === "tool" ? event.name : null)),
    [trace.events],
  );
  // Before they are put together: a step of five calls with one failure shows that one.
  const groups = useMemo(() => {
    const chosen = trace.events.filter(
      (event) =>
        (agent === ALL || event.agent === agent) &&
        (tool === ALL || (event.kind === "tool" && event.name === tool)) &&
        (!problems || event.kind !== "tool" || event.status === "error"),
    );
    return traceGroups(chosen).filter((group) => !problems || isProblem(group));
  }, [trace.events, agent, tool, problems]);
  const clock = new Intl.DateTimeFormat(
    locale,
    withTimeFormat({ hour: "numeric", minute: "2-digit", second: "2-digit" }, locale),
  );
  return (
    <section className="space-y-3">
      <div className="flex items-center justify-between gap-4">
        <label htmlFor={id} className="text-ui-13">
          {t("agentWork.technical")}
          <span className="block text-ui-12 text-muted-foreground">{t("agentWork.technicalHint")}</span>
        </label>
        <Switch id={id} checked={technical} onCheckedChange={setTechnical} />
      </div>
      {technical ? (
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-ui-12">
          {[
            ["ID", trace.id],
            [t("agentWork.kind.plan"), trace.runId],
            [t("agentWork.model"), trace.model ? modelName(trace.model) : null],
          ].map(([label, value]) =>
            value ? (
              <div key={label} className="contents">
                <dt className="text-muted-foreground">{label}</dt>
                <dd className="break-all font-mono">{value}</dd>
              </div>
            ) : null,
          )}
        </dl>
      ) : null}
      {trace.events.length > 0 ? (
        <div className="flex flex-wrap items-center gap-3">
          <Filter label={t("agentWork.filter.agent")} value={agent} onChange={setAgent} options={agents.map((id) => [id, agentName(id)])} />
          <Filter label={t("agentWork.filter.tool")} value={tool} onChange={setTool} options={tools.map((id) => [id, id])} />
          <label className="flex items-center gap-2 text-ui-13">
            <Switch checked={problems} onCheckedChange={setProblems} />
            {t("agentWork.filter.failed")}
          </label>
        </div>
      ) : null}
      {groups.length === 0 ? (
        <p className="text-ui-13 text-muted-foreground">
          {t(trace.events.length > 0 ? "agentWork.filter.none" : "agentWork.noEvents")}
        </p>
      ) : (
        <ol className="divide-y divide-border/60">
          {groups.map((group) => (
            <GroupRow key={group.id} group={group} technical={technical} clock={clock} />
          ))}
        </ol>
      )}
    </section>
  );
}
