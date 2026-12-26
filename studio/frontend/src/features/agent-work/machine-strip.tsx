// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the computer as the supervisor sees it when it decides how many agents may work.

import { Link } from "@tanstack/react-router";
import { useLocale, useT } from "@/i18n";
import { getMachine } from "./api";
import { ACTIVE_POLL_MS, useLive, useNow } from "./live";
import { formatDuration } from "./plan-steps";
import { useAgentName } from "./plan-timeline";
import { saidJob, saidStep, waitsForGpu } from "./said";
import { modelName } from "./trace-groups";
import type { GpuQueue } from "./types";

const QUIET_MS = 10_000;
// An agent that has not done anything for this long is worth a look; a long command takes minutes.
const SILENT_MS = 60_000;

export function MachineStrip() {
  const t = useT();
  const locale = useLocale();
  const agentName = useAgentName();
  const { data } = useLive("machine", getMachine, (now) =>
    now?.agents || gpuBusy(now?.gpuQueue) ? ACTIVE_POLL_MS : QUIET_MS,
  );
  const working = (data?.atWork?.length ?? 0) > 0;
  const now = useNow(working || gpuBusy(data?.gpuQueue));
  if (!data?.memory) return null;
  const gb = (value: number | null) =>
    value === null ? "?" : value.toLocaleString(locale, { maximumFractionDigits: 1 });
  const facts = [
    t("agentWork.resources.memory", { free: gb(data.memory.freeGb), total: gb(data.memory.totalGb) }),
    ...(data.swap
      ? [t("agentWork.resources.swap", { disk: gb(data.swap.diskUsedGb), zram: gb(data.swap.zramUsedGb) })]
      : []),
    ...data.gpus.map((gpu) =>
      t("agentWork.resources.gpu", {
        name: gpu.name ?? "GPU",
        used: gb(gpu.usedGb),
        total: gb(gpu.totalGb),
      }),
    ),
    t("agentWork.resources.cpu", { percent: Math.round(data.cpuPercent) }),
    ...data.models.map((model) =>
      t("agentWork.resources.model", {
        model: modelName(model.id),
        busy: model.busy ?? 0,
        slots: model.slots,
        waiting: model.waiting ?? 0,
      }),
    ),
    ...(data.pagesToRead ? [t("agentWork.resources.pages", { count: data.pagesToRead })] : []),
    ...(data.agents > 0 ? [t("agentWork.resources.agents", { count: data.agents })] : []),
  ];
  return (
    <section
      aria-label={t("agentWork.resources.title")}
      className="mb-5 space-y-2 rounded-xl bg-muted/50 px-4 py-3 text-ui-12"
    >
      <p className="flex flex-wrap gap-x-4 gap-y-1 text-muted-foreground">
        {facts.map((fact) => (
          <span key={fact}>{fact}</span>
        ))}
      </p>
      <GpuQueueLine queue={data.gpuQueue} now={now} />
      {working ? (
        <ul className="space-y-1">
          {data.atWork.map((agent) => {
            const silent = now - agent.activeAt;
            return (
              <li key={`${agent.startedAt}:${agent.planId}:${agent.task}`} className="flex flex-wrap gap-x-2">
                <span className="font-medium">{agentName(agent.agent)}</span>
                {agent.planId ? (
                  <Link
                    to="/agent-work"
                    search={{ plan: agent.planId }}
                    className="underline-offset-2 hover:underline"
                  >
                    {agent.task}
                  </Link>
                ) : null}
                <span className="text-muted-foreground">
                  {[agent.model ? modelName(agent.model) : null, saidStep(agent.step, t), formatDuration(now - agent.startedAt)]
                    .filter(Boolean)
                    .join(" · ")}
                </span>
                {silent > SILENT_MS && !waitsForGpu(agent.step) ? (
                  <span className="text-amber-700 dark:text-amber-300">
                    {t("agentWork.resources.silent", { time: formatDuration(silent) })}
                  </span>
                ) : null}
              </li>
            );
          })}
        </ul>
      ) : null}
    </section>
  );
}

function gpuBusy(queue?: GpuQueue): boolean {
  return Boolean(queue && (queue.running.length > 0 || queue.waiting.length > 0));
}

/** Who has the GPU and who waits for it: Ganjalf's models and the work queued beside them. */
function GpuQueueLine({ queue, now }: { queue?: GpuQueue; now: number }) {
  const t = useT();
  if (!queue) {
    return null;
  }
  const name = (label: string | null) =>
    label === null ? t("agentWork.resources.gpuQueue.other") : saidJob(label, t);
  const holding = [
    ...queue.running.map((job) =>
      job.startedAt
        ? `${name(job.label)} (${t("agentWork.resources.gpuQueue.since", {
            time: formatDuration(Math.max(0, now - job.startedAt)),
          })})`
        : name(job.label),
    ),
    ...queue.models,
  ];
  const lines = [
    holding.length > 0 ? t("agentWork.resources.gpuQueue.holds", { jobs: holding.join(" · ") }) : null,
    queue.waiting.length > 0
      ? t("agentWork.resources.gpuQueue.waiting", { jobs: queue.waiting.map((job) => name(job.label)).join(" → ") })
      : null,
    queue.chatUnloaded ? t("agentWork.resources.gpuQueue.chatOut", { model: queue.chatUnloaded }) : null,
    !queue.measured && gpuBusy(queue) ? t("agentWork.resources.gpuQueue.unmeasured") : null,
  ].filter((line): line is string => Boolean(line));
  if (lines.length === 0) {
    return null;
  }
  return (
    <ul aria-label="GPU" className="space-y-0.5 text-muted-foreground">
      {lines.map((line) => (
        <li key={line}>{line}</li>
      ))}
    </ul>
  );
}
