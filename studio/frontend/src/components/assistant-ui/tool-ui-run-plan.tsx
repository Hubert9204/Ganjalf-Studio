// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: a run_plan call: the plan with its tasks and reviews, live while it works.

import { PlanCard, planIdOf, planProgress, usePlanOfCall } from "@/features/agent-work";
import { useT } from "@/i18n";
import { stringifyToolResult } from "@/lib/strip-ansi";
import { type ToolCallMessagePartComponent, useAuiState } from "@assistant-ui/react";
import { CheckListIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState } from "react";
import { isToolCallRunning, toolArgText } from "./tool-arg-text";
import { ToolFallback, ToolFallbackContent, ToolFallbackRoot, ToolFallbackTrigger } from "./tool-fallback";

function PlanIcon(props: { className?: string }) {
  return <HugeiconsIcon icon={CheckListIcon} strokeWidth={1.75} {...props} />;
}

export const RunPlanToolUI: ToolCallMessagePartComponent = (props) => {
  const t = useT();
  const { args, result, status } = props;
  const [chosen, setChosen] = useState<boolean | null>(null);
  const threadId = useAuiState(({ threadListItem }) => threadListItem.remoteId) ?? null;
  const text = result == null ? "" : stringifyToolResult(result);
  const goal = toolArgText((args as { goal?: unknown } | undefined)?.goal);
  const run = usePlanOfCall(
    planIdOf(args, text),
    threadId,
    goal,
    isToolCallRunning(status) && result == null,
  );
  // No stored plan (a temporary chat, a refused call, an old one that was cleaned up): the call itself.
  if (!run) return <ToolFallback {...props} />;
  const { done, total } = planProgress(run);
  const count = total > 0 ? ` ${done}/${total}` : "";
  // Work under way, or that ended badly, is shown whatever the setting for tool cards; a finished
  // plan is one line until asked for.
  return (
    <ToolFallbackRoot open={chosen ?? run.status !== "completed"} onOpenChange={setChosen}>
      <ToolFallbackTrigger
        toolName={`${t("agentWork.kind.plan")}${count} · ${run.goal.trim().split("\n", 1)[0]}`}
        status={status}
        icon={PlanIcon}
        singleLine
      />
      <ToolFallbackContent>
        <PlanCard run={run} />
      </ToolFallbackContent>
    </ToolFallbackRoot>
  );
};
