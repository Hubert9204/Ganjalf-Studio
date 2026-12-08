// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the plan a run_plan call works on, live, for its card in the chat.

import { Link } from "@tanstack/react-router";
import { useEffect } from "react";
import { Progress } from "@/components/ui/progress";
import { useT } from "@/i18n";
import { getRun, listRuns } from "./api";
import { ACTIVE_POLL_MS, useLive, useWorkOverview } from "./live";
import { progress, runPhase } from "./plan-steps";
import { PlanTimeline } from "./plan-timeline";
import { PhasePill } from "./step-status";
import type { AgentRun } from "./types";

/**
 * The plan named `planId`. While the call still runs it has not said its id: then it is the plan
 * that runs in this chat (a chat runs one call of it at a time) for this goal.
 */
export function usePlanOfCall(
  planId: string | null,
  threadId: string | null,
  goal: string,
  calling: boolean,
): AgentRun | null {
  const key = planId ?? (calling && threadId ? `running:${threadId}:${goal}` : null);
  const { data } = useLive<AgentRun | null>(
    key,
    async () => {
      if (planId) return getRun(planId);
      const running = (await listRuns(threadId ?? undefined)).filter((run) => run.status === "running");
      const found = running.find((run) => run.goal.trim() === goal.trim()) ?? running[0];
      return found ? getRun(found.id) : null;
    },
    (run) => (calling || run?.status === "running" ? ACTIVE_POLL_MS : null),
  );
  const refreshOverview = useWorkOverview((state) => state.refresh);
  const status = data?.status;
  useEffect(() => {
    if (status) void refreshOverview();
  }, [status, refreshOverview]);
  return data;
}

export function PlanProgress({ run }: { run: AgentRun }) {
  const t = useT();
  const { done, total } = progress(run);
  const planning = runPhase(run) === "planning";
  const label = planning ? t("agentWork.planning") : t("agentWork.progress", { done, total });
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-3 text-ui-13">
        <span>{label}</span>
        <PhasePill phase={runPhase(run)} />
      </div>
      <Progress
        aria-label={label}
        className="h-1.5"
        indeterminate={planning}
        value={total > 0 ? (done / total) * 100 : 0}
      />
    </div>
  );
}

export function PlanCard({ run }: { run: AgentRun }) {
  const t = useT();
  return (
    <div className="space-y-4">
      <PlanProgress run={run} />
      <PlanTimeline run={run} compact={true} />
      <Link
        to="/agent-work"
        search={{ plan: run.id }}
        className="inline-block text-ui-12 font-medium underline-offset-2 hover:underline"
      >
        {t("agentWork.details")}
      </Link>
    </div>
  );
}
