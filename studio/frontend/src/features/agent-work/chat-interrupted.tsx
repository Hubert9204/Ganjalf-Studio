// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: above a chat's message box, the work a server stop cut off in that chat.

import { useAui, useAuiState } from "@assistant-ui/react";
import { Link } from "@tanstack/react-router";
import { useT } from "@/i18n";
import { listInterruptedTasks, listRuns } from "./api";
import { InterruptedPlan, InterruptedStep } from "./interrupted-notice";
import { useLive, useWorkOverview } from "./live";

export function ChatInterruptedWork() {
  const t = useT();
  const aui = useAui();
  const threadId = useAuiState(({ threadListItem }) => threadListItem.remoteId) ?? null;
  const replying = useAuiState(({ thread }) => thread.isRunning);
  // The account's counts say whether there is anything to look for, and change when it does.
  const runs = useWorkOverview((state) => state.interruptedRuns);
  const tasks = useWorkOverview((state) => state.interruptedTasks);
  const wanted = threadId !== null && runs + tasks > 0 && !replying;
  const { data, refresh } = useLive(
    wanted ? `${threadId}:${runs}:${tasks}` : null,
    async () => ({
      runs: (await listRuns(threadId ?? undefined)).filter((run) => run.status === "interrupted"),
      tasks: await listInterruptedTasks(threadId ?? undefined),
    }),
    () => null,
  );
  if (!wanted || !data || data.runs.length + data.tasks.length === 0) return null;

  const write = (text: string) => {
    const composer = aui.composer();
    const typed = composer.getState().text.trim();
    composer.setText(typed ? `${typed}\n\n${text}` : text);
  };
  const changed = () => void refresh();
  return (
    <div className="mb-2 max-h-[40dvh] space-y-2 overflow-y-auto">
      {data.runs.map((run) => (
        <InterruptedPlan
          key={run.id}
          run={run}
          onResume={() =>
            write(
              run.question
                ? t("agentWork.question.prompt", { id: run.id, question: run.question })
                : t("agentWork.interrupted.planPrompt", { id: run.id }),
            )
          }
          onChanged={changed}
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
      {data.tasks.map((task) => (
        <InterruptedStep
          key={task.id}
          task={task}
          onResume={() => write(t("agentWork.interrupted.taskPrompt", { task: task.content }))}
          onChanged={changed}
        />
      ))}
    </div>
  );
}
