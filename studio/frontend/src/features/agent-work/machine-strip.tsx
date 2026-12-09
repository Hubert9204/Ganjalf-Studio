// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the computer as the supervisor sees it when it decides how many agents may work.

import { Link } from "@tanstack/react-router";
import { useLocale, useT } from "@/i18n";
import { getMachine } from "./api";
import { ACTIVE_POLL_MS, useLive, useNow } from "./live";
import { formatDuration } from "./plan-steps";
import { useAgentName } from "./plan-timeline";
import { modelName } from "./trace-groups";

const QUIET_MS = 10_000;
// An agent that has not done anything for this long is worth a look; a long command takes minutes.
const SILENT_MS = 60_000;

export function MachineStrip() {
  const t = useT();
  const locale = useLocale();
  const agentName = useAgentName();
  const { data } = useLive("machine", getMachine, (now) => (now?.agents ? ACTIVE_POLL_MS : QUIET_MS));
  const working = (data?.atWork?.length ?? 0) > 0;
  const now = useNow(working);
  if (!data?.memory) return null;
  const gb = (value: number | null) =>
    value === null ? "?" : value.toLocaleString(locale, { maximumFractionDigits: 1 });
  const facts = [
    t("agentWork.resources.memory", { free: gb(data.memory.freeGb), total: gb(data.memory.totalGb) }),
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
                  {[agent.model ? modelName(agent.model) : null, agent.step, formatDuration(now - agent.startedAt)]
                    .filter(Boolean)
                    .join(" · ")}
                </span>
                {silent > SILENT_MS ? (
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
