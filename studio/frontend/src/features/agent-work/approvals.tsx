// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: tool calls that wait for the user, answered from any page and device of the account. The
// first answer counts, wherever it came from.

import { useNavigate, useRouterState } from "@tanstack/react-router";
import { type ReactNode, useEffect, useEffectEvent, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
// Not from the index: this is on every page, and the chat page is not.
import { ToolApprovalGoneError, resolveToolConfirmation } from "@/features/chat/api/chat-api";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useOnLive } from "@/features/live";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { listApprovals } from "./api";
import { TextBlock } from "./disclosure";
import { Notice, useWorkAction } from "./interrupted-notice";
import { useLive, useWorkOverview } from "./live";
import type { WaitingApproval } from "./types";

/** The call's arguments as a person reads them: code with its line breaks, not a JSON string. */
function readable(text: string): string {
  try {
    const value: unknown = JSON.parse(text);
    if (value === null || typeof value !== "object" || Array.isArray(value)) return text;
    return Object.entries(value)
      .map(([key, item]) => {
        const shown = typeof item === "string" ? item : JSON.stringify(item, null, 2);
        return shown.includes("\n") ? `${key}:\n${shown}` : `${key}: ${shown}`;
      })
      .join("\n");
  } catch {
    return text;
  }
}

function Approval({
  item,
  chatLink,
  onAnswered,
}: {
  item: WaitingApproval;
  chatLink: ReactNode;
  onAnswered: () => void;
}) {
  const t = useT();
  const { busy, act } = useWorkAction(onAnswered);
  const answer = (decision: "allow" | "deny") =>
    void act(async () => {
      try {
        await resolveToolConfirmation(item.sessionId, item.approvalId, decision);
      } catch (error) {
        // Answered on another device, or no longer wanted: the list that is read next shows it.
        if (!(error instanceof ToolApprovalGoneError)) throw error;
      }
    });
  return (
    <Notice
      title={t("agentWork.approval.title", { tool: item.tool ?? t("agentWork.approval.skill") })}
      text={
        item.complete && item.arguments ? (
          <TextBlock mono={true}>{readable(item.arguments)}</TextBlock>
        ) : (
          t("agentWork.approval.inChat")
        )
      }
    >
      {item.complete ? (
        <Button size="sm" variant="primary" disabled={busy} onClick={() => answer("allow")}>
          {t("agentWork.approval.allow")}
        </Button>
      ) : null}
      <Button size="sm" variant="ghost" disabled={busy} onClick={() => answer("deny")}>
        {t("agentWork.approval.deny")}
      </Button>
      {chatLink}
    </Notice>
  );
}

export function WaitingApprovals({ chatLink }: { chatLink: (threadId: string) => ReactNode }) {
  const t = useT();
  const live = useLive("approvals", listApprovals, (data) => (data?.length ? 5_000 : 30_000));
  useOnLive(["approvals"], () => void live.refresh());
  if (!live.data?.length) return null;
  return (
    <section className="mb-6 space-y-2" aria-label={t("agentWork.approval.heading")}>
      <h2 className="text-ui-14 font-medium text-muted-foreground">{t("agentWork.approval.heading")}</h2>
      {live.data.map((item) => (
        <Approval
          key={item.approvalId}
          item={item}
          chatLink={item.threadId ? chatLink(item.threadId) : null}
          onAnswered={() => void live.refresh()}
        />
      ))}
    </section>
  );
}

const TOAST = "waiting-approval";

/** Says on every page that something waits, unless the page shows it already; mounted once. */
export function ApprovalNotice(): null {
  const t = useT();
  const navigate = useNavigate();
  const waiting = useWorkOverview((state) => state.approvals);
  const openThread = useChatRuntimeStore((state) => state.activeThreadId);
  const path = useRouterState({ select: ({ location }) => location.pathname });
  const told = useRef(new Set<string>());
  const look = useEffectEvent(async () => {
    const items = waiting > 0 ? await listApprovals().catch(() => []) : [];
    const inView = (item: WaitingApproval) =>
      path === "/agent-work" || (path === "/chat" && item.threadId === openThread);
    const elsewhere = items.filter((item) => !inView(item));
    if (elsewhere.length === 0) {
      toast.dismiss(TOAST);
      return;
    }
    if (elsewhere.every((item) => told.current.has(item.approvalId))) return;
    for (const item of elsewhere) told.current.add(item.approvalId);
    toast(t("agentWork.approval.waiting"), {
      id: TOAST,
      duration: Number.POSITIVE_INFINITY,
      action: {
        label: t("agentWork.approval.show"),
        onClick: () => void navigate({ to: "/agent-work" }),
      },
    });
  });
  const [beat, setBeat] = useState(0);
  useOnLive(["approvals"], () => setBeat((count) => count + 1));
  useEffect(() => void look(), [waiting, path, openThread, beat]);
  return null;
}
