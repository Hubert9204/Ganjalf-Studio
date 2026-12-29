// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: a question the agent asked with ask_user, answered with one click.

import { useT } from "@/i18n";
import { type ToolCallMessagePartComponent, useAui, useAuiState } from "@assistant-ui/react";
import { HelpCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState } from "react";
import { askAnswerText, askOptions } from "./ask-user-options";
import { toolArgText } from "./tool-arg-text";
import { ToolFallbackContent, ToolFallbackRoot, ToolFallbackTrigger } from "./tool-fallback";

function AskIcon(props: { className?: string }) {
  return <HugeiconsIcon icon={HelpCircleIcon} strokeWidth={1.75} {...props} />;
}

export const AskUserToolUI: ToolCallMessagePartComponent<{
  question?: unknown;
  options?: unknown;
  multi_select?: unknown;
}> = ({ args, status }) => {
  const t = useT();
  const aui = useAui();
  const question = toolArgText(args?.question);
  const options = askOptions(args?.options);
  const multi = args?.multi_select === true;
  const [picked, setPicked] = useState<ReadonlySet<string>>(new Set());
  const [sent, setSent] = useState(false);
  // Only the question that ended the latest turn can still be answered from the card.
  const open = useAuiState(({ thread, message }) => message.isLast && !thread.isRunning);
  const isLast = useAuiState(({ message }) => message.isLast);
  if (!question || options.length === 0) return null;
  const canAnswer = open && !sent && status?.type === "complete";
  // Whatever the setting for tool cards, a question stays in sight until it has an answer: seen live folded into
  // "Question, completed", with the model below saying it waits for a choice nobody could see.
  const unanswered = isLast && !sent && status?.type === "complete";
  const send = (text: string) => {
    if (!text || aui.thread().getState().isRunning) return;
    setSent(true);
    aui.thread().append({
      role: "user",
      content: [{ type: "text", text }],
      createdAt: new Date(),
    } as never);
  };
  const toggle = (label: string) => {
    const next = new Set(picked);
    if (next.has(label)) next.delete(label);
    else next.add(label);
    setPicked(next);
  };
  return (
    <ToolFallbackRoot defaultOpen awaitingApproval={unanswered}>
      <ToolFallbackTrigger
        toolName={t("askUser.cardTitle")}
        status={status}
        icon={AskIcon}
        singleLine
      />
      <ToolFallbackContent>
        <div className={unanswered ? "space-y-3 text-foreground" : "space-y-3"}>
          <p className="whitespace-pre-wrap break-words text-sm font-medium">{question}</p>
          <div className="flex flex-col gap-1.5">
            {options.map((option) => {
              const chosen = picked.has(option.label);
              return (
                <button
                  key={option.label}
                  type="button"
                  disabled={!canAnswer}
                  aria-pressed={multi ? chosen : undefined}
                  onClick={() => (multi ? toggle(option.label) : send(option.label))}
                  className={
                    "rounded-lg border px-3 py-2 text-left text-sm transition-colors disabled:cursor-default disabled:opacity-70 " +
                    (chosen
                      ? "border-primary bg-primary/10"
                      : "border-border hover:bg-muted/60 disabled:hover:bg-transparent")
                  }
                >
                  <span className="font-medium">{option.label}</span>
                  {option.description ? (
                    <span className="mt-0.5 block text-ui-12 text-muted-foreground">
                      {option.description}
                    </span>
                  ) : null}
                </button>
              );
            })}
          </div>
          {canAnswer ? (
            <div className="flex flex-wrap items-center gap-2">
              {multi ? (
                <button
                  type="button"
                  disabled={picked.size === 0}
                  className="rounded-md bg-primary px-3 py-1 text-ui-12 font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-50"
                  onClick={() => send(askAnswerText(options, picked))}
                >
                  {t("askUser.send")}
                </button>
              ) : null}
              <span className="text-ui-11 text-muted-foreground">{t("askUser.hint")}</span>
            </div>
          ) : null}
        </div>
      </ToolFallbackContent>
    </ToolFallbackRoot>
  );
};
