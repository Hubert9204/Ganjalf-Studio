// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: work a server stop cut off. It is never called done, and nothing restarts by itself: the
// user decides, and the agent is told to look at what is already there first.

import { PauseCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useState } from "react";
import { Button } from "@/components/ui/button";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { closeRun, decideTask } from "./api";
import { useWorkOverview } from "./live";
import { headline, progress } from "./plan-steps";
import { saidGoal } from "./said";
import type { AgentRun, AgentRunSummary, AgentTask } from "./types";

/** Runs an action on interrupted work, then reads everything again. */
export function useWorkAction(onDone: () => void): {
  busy: boolean;
  act: (action: () => Promise<unknown>) => Promise<boolean>;
} {
  const t = useT();
  const refreshOverview = useWorkOverview((state) => state.refresh);
  const [busy, setBusy] = useState(false);
  return {
    busy,
    act: async (action) => {
      setBusy(true);
      try {
        await action();
        return true;
      } catch (error) {
        toast.error(t("agentWork.actionFailed"), {
          description: error instanceof Error ? error.message : undefined,
        });
        return false;
      } finally {
        setBusy(false);
        onDone();
        void refreshOverview();
      }
    },
  };
}

export function Notice({ title, text, children }: { title: string; text: ReactNode; children: ReactNode }) {
  return (
    <div
      role="status"
      className="rounded-xl border border-amber-500/30 bg-amber-500/8 p-3.5 text-ui-13"
      data-testid="interrupted-work"
    >
      <div className="flex gap-2.5">
        <HugeiconsIcon
          icon={PauseCircleIcon}
          strokeWidth={1.75}
          aria-hidden="true"
          className="mt-px size-5 shrink-0 text-amber-600 dark:text-amber-400"
        />
        <div className="min-w-0 flex-1 space-y-2">
          <p className="break-words font-medium">{title}</p>
          <div className="text-muted-foreground">{text}</div>
          <div className="flex flex-wrap items-center gap-2">{children}</div>
        </div>
      </div>
    </div>
  );
}

/** Ganjalf (QA O-020): an Eject or a closed page is not a server stop; the texts said it was. */
export function interruptionCause(
  error: string | null | undefined,
): "reasonUnloaded" | "reasonChatClosed" | null {
  if (error === "the model was unloaded") return "reasonUnloaded";
  if (error === "the chat that ran the plan was closed") return "reasonChatClosed";
  return null;
}

/** `onResume` puts the request in a chat's message box; without it, `goToChat` leads to one. */
export function InterruptedPlan({
  run,
  onResume,
  goToChat,
  onChanged,
  extra,
}: {
  run: AgentRun | AgentRunSummary;
  onResume?: () => void;
  goToChat?: ReactNode;
  onChanged: () => void;
  extra?: ReactNode;
}) {
  const t = useT();
  const { busy, act } = useWorkAction(onChanged);
  const { done, total } = progress(run);
  const asks = run.question;
  const because = interruptionCause(run.error);
  return (
    <Notice
      title={t(asks ? "agentWork.question.title" : "agentWork.interrupted.plan", { goal: headline(saidGoal(run.goal, t)) })}
      text={
        asks ? (
          <p className="whitespace-pre-wrap break-words text-foreground">{asks}</p>
        ) : because
          ? t("agentWork.interrupted.planTextBecause", {
              reason: t(`agentWork.interrupted.${because}`),
              done,
              total,
            })
          : total === 0
          ? t("agentWork.interrupted.planningText")
          : done === total
            ? t("agentWork.interrupted.reviewText", { total })
            : t("agentWork.interrupted.planText", { done, total })
      }
    >
      {onResume ? (
        <Button size="sm" variant="primary" onClick={onResume}>
          {t(asks ? "agentWork.question.answer" : "agentWork.interrupted.resume")}
        </Button>
      ) : (
        goToChat
      )}
      <Button size="sm" variant="ghost" disabled={busy} onClick={() => void act(() => closeRun(run.id))}>
        {t("agentWork.interrupted.giveUp")}
      </Button>
      {extra}
    </Notice>
  );
}

export function InterruptedStep({
  task,
  onResume,
  goToChat,
  onChanged,
}: {
  task: AgentTask;
  onResume?: () => void;
  goToChat?: ReactNode;
  onChanged: () => void;
}) {
  const t = useT();
  const { busy, act } = useWorkAction(onChanged);
  return (
    <Notice
      title={t("agentWork.interrupted.task", { task: task.content })}
      text={t("agentWork.interrupted.taskText")}
    >
      {onResume ? (
        <Button
          size="sm"
          variant="primary"
          disabled={busy}
          onClick={() =>
            void act(() => decideTask(task.id, "resume")).then((ok) => {
              if (ok) onResume();
            })
          }
        >
          {t("agentWork.interrupted.resume")}
        </Button>
      ) : (
        goToChat
      )}
      <Button
        size="sm"
        variant="ghost"
        disabled={busy}
        onClick={() => void act(() => decideTask(task.id, "complete"))}
      >
        {t("agentWork.interrupted.alreadyDone")}
      </Button>
      <Button
        size="sm"
        variant="ghost"
        disabled={busy}
        onClick={() => void act(() => decideTask(task.id, "cancel"))}
      >
        {t("agentWork.interrupted.giveUp")}
      </Button>
    </Notice>
  );
}
