// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { say } from "@/i18n/say";
import { Button } from "@/components/ui/button";
import { AlertDialog } from "@/components/ui/alert-dialog";
import { getAuthSessionEpoch } from "@/features/auth";
import { useFullAccessAllowed } from "@/features/auth/account-session";
import { FullAccessConfirmContent } from "@/features/chat/permission-mode-select";
import { hasChatFullAccess, withChatFullAccess } from "@/features/chat/utils/chat-full-access";
import {
  resolveToolConfirmation,
  ToolApprovalGoneError,
} from "@/features/chat/api/chat-api";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { alwaysAllowComputerUseApp } from "@/features/computer-use/store";
import { COMPUTER_USE_TOOL, alwaysAllowableApp } from "@/features/computer-use/summary";
import { useT } from "@/i18n";
import {
  COMPOSER_INPUT_SELECTOR,
  isSurfaceBackgrounded,
  useShortcut,
} from "@/features/settings";
import type {
  ToolCallMessagePartComponent,
  ToolCallMessagePartStatus,
} from "@assistant-ui/react";
import { useCallback, useEffect, useState } from "react";
import { useChatActive, useChatNavigationStore } from "@/features/chat";
import {
  addPermissionRule,
  commandOf,
  suggestPermissionRule,
} from "@/features/chat/api/permission-rules-api";

/** What is asked before a picture, a video or a song. Their cards show only that one is being made: seen live, "Allow" and "Deny"
 *  under an empty picture, with nothing said of what it was, nor that the chat's model would be set aside. */
const MAKES = {
  generate_image: "chatRag.makePicture",
  generate_video: "chatRag.makeVideo",
  generate_music: "chatRag.makeMusic",
} as const;

/** Whether this call is still waiting for the user's answer: nothing is being made yet. */
export function useAwaitsAnswer(toolCallId: string, toolName: string): boolean {
  return useChatRuntimeStore((s) => s.toolConfirmations[toolCallId]?.toolName === toolName);
}

/** Shown only when the adapter registered a backend-gated pending call for this card. */
export function ToolConfirmationControls({
  toolCallId,
  toolName,
  result,
  status,
  args,
}: {
  toolCallId?: string;
  toolName: string;
  result: unknown;
  status?: ToolCallMessagePartStatus;
  args?: unknown;
}) {
  const confirmation = useChatRuntimeStore((s) =>
    toolCallId &&
    Object.prototype.hasOwnProperty.call(s.toolConfirmations, toolCallId)
      ? s.toolConfirmations[toolCallId]
      : undefined,
  );
  const fullAccessAllowed = useFullAccessAllowed();
  const permissionMode = useChatRuntimeStore((s) =>
    withChatFullAccess(s, s.chatFullAccessGrants, confirmation?.threadId).permissionMode,
  );
  const grantChatFullAccess = useChatRuntimeStore((s) => s.grantChatFullAccess);
  const chatFullAccess = useChatRuntimeStore((s) =>
    fullAccessAllowed && confirmation && !confirmation.imageDisclosure &&
    hasChatFullAccess(s.chatFullAccessGrants, confirmation.threadId, confirmation.runId),
  );
  const allowToolAlways = useChatRuntimeStore((s) => s.allowToolAlways);
  const clearToolConfirmation = useChatRuntimeStore(
    (s) => s.clearToolConfirmation,
  );
  const autoAllowKey = confirmation?.autoAllowKey ?? "";
  // Sharing the user's image is asked every time: no Always allow, no keyboard chord.
  const disclosure = confirmation?.imageDisclosure;
  // The server decides when a computer call asks, so only an app can be always allowed.
  const computer = toolName === COMPUTER_USE_TOOL;
  const computerAsk = computer ? confirmation?.computerUse : undefined;
  const alwaysApp = permissionMode === "ask" ? null : alwaysAllowableApp(computerAsk);
  const autoAllowed = useChatRuntimeStore(
    (s) =>
      !disclosure &&
      !computer &&
      (s.alwaysAllowToolsBySession.get(autoAllowKey)?.has(toolName) ?? false),
  );
  const t = useT();

  const [fullAccessOpen, setFullAccessOpen] = useState(false);
  const [decided, setDecided] = useState(false);
  const [pending, setPending] = useState<"allow" | "deny" | null>(null);
  // "retry" can succeed on another press; "gone" means the backend no longer holds the approval.
  const [failure, setFailure] = useState<"retry" | "gone" | null>(null);
  const failed = failure !== null;

  // tool_start stores the approval before a reused card redraws: until the card names the approval's
  // tool it neither asks nor answers, so another tool's "Always allow" cannot approve this call.
  const awaiting =
    confirmation !== undefined &&
    confirmation.toolName === toolName &&
    result === undefined &&
    status?.type === "running";
  const showControls = awaiting && !decided;

  const resolve = useCallback(
    async (decision: "allow" | "deny", alsoAlways = false, fullAccess = false, alwaysApp = "") => {
      if (!toolCallId || !confirmation) return;
      const epoch = getAuthSessionEpoch();
      const choiceVersion = useChatRuntimeStore.getState().chatPermissionChoiceVersion;
      setPending(decision);
      setFailure(null);
      try {
        const ok = await resolveToolConfirmation(
          confirmation.sessionId,
          confirmation.approvalId,
          decision,
          fullAccess,
        );
        if (ok && getAuthSessionEpoch() === epoch) {
          if (fullAccess && confirmation.runId &&
            useChatRuntimeStore.getState().chatPermissionChoiceVersion === choiceVersion) {
            // Autosave may adopt the first turn while the POST is in flight.
            const current = useChatRuntimeStore.getState().toolConfirmations[toolCallId];
            const target = current?.approvalId === confirmation.approvalId ? current : confirmation;
            grantChatFullAccess({
              runId: confirmation.runId,
              sessionId: confirmation.sessionId,
              threadId: target.threadId,
            });
          }
          // Record the session grant only after the backend accepted, or a failed press auto-approves.
          if (alsoAlways && autoAllowKey) allowToolAlways(autoAllowKey, toolName);
          // The call is allowed for this chat either way; a failed save only means it asks again.
          if (alwaysApp) void alwaysAllowComputerUseApp(alwaysApp).catch(() => undefined);
          // Hide only once the backend confirms, or the generation stays blocked with no retry.
          setDecided(true);
          clearToolConfirmation(toolCallId);
        } else {
          setFailure("retry");
        }
      } catch (err) {
        setFailure(err instanceof ToolApprovalGoneError ? "gone" : "retry");
      } finally {
        setPending(null);
      }
    },
    [
      toolCallId,
      confirmation,
      clearToolConfirmation,
      allowToolAlways,
      grantChatFullAccess,
      autoAllowKey,
      toolName,
    ],
  );

  useEffect(() => {
    if (showControls && (autoAllowed || chatFullAccess) && pending === null && !failed) {
      // A sibling loop in this chat needs its own backend policy upgrade.
      void resolve("allow", false, !!chatFullAccess);
    }
  }, [showControls, autoAllowed, chatFullAccess, pending, failed, resolve]);

  // Chords only while this card asks and the chat is visible; with a second request parked, both
  // cards fall back to buttons.
  const chatActive = useChatActive();
  const soleRequest = useChatRuntimeStore(
    (s) => Object.keys(s.toolConfirmations).length === 1,
  );
  // A sidebar selection also handles Escape without consuming it; defer so dismissing it cannot deny.
  const selectionActive = useChatNavigationStore((s) => s.selectionActive);
  const keyboardReady =
    !disclosure &&
    chatActive &&
    !fullAccessOpen &&
    soleRequest &&
    !selectionActive &&
    showControls &&
    pending === null &&
    !((autoAllowed || chatFullAccess) && !failed);
  // keyboardReady stays true under a dialog, so the chords claim only while chat is uncovered;
  // answering a tool call the user cannot see must never happen by accident.
  const chatUncovered = () => !isSurfaceBackgrounded(COMPOSER_INPUT_SELECTOR);
  useShortcut("approveToolRequest", () => void resolve("allow"), {
    enabled: keyboardReady,
    claims: chatUncovered,
    skipInTextFields: true,
  });
  useShortcut("declineToolRequest", () => void resolve("deny"), {
    enabled: keyboardReady,
    claims: chatUncovered,
    skipInTextFields: true,
    // Escape passes the gate from the composer (it types nothing there); Enter does not: it sends.
    textFieldException: COMPOSER_INPUT_SELECTOR,
  });

  // Ganjalf: project rules ("always allow `npm run build` here", "accept edits here"), kept by the server.
  const ruleSession = confirmation?.sessionId ?? "";
  const ruleCommand = toolName === "terminal" ? commandOf(args) : "";
  const [rulePrefix, setRulePrefix] = useState("");
  useEffect(() => {
    if (!showControls || !ruleSession || !ruleCommand) return;
    let live = true;
    void suggestPermissionRule(ruleSession, ruleCommand).then((found) => {
      if (live) setRulePrefix(found?.suggested_prefix ?? "");
    });
    return () => {
      live = false;
    };
  }, [showControls, ruleSession, ruleCommand]);
  const allowWithRule = useCallback(
    async (rule: { command_prefix?: string; tool?: string }) => {
      // A rule that fails to save still allows this call; the next one asks again.
      await addPermissionRule(ruleSession, rule).catch(() => undefined);
      await resolve("allow");
    },
    [ruleSession, resolve],
  );
  const offersEditRule = toolName === "edit_file" && !!ruleSession;

  const computerReasons = [
    ...(computerAsk?.risks ?? []),
    ...(computerAsk?.apps ?? []).map((app) => t("computerUse.approval.newApp", { app })),
  ];

  const makes = toolName in MAKES ? MAKES[toolName as keyof typeof MAKES] : null;
  // The words of a song say more to who asked for it than how it is described to the model.
  const { prompt, lyrics } = (args ?? {}) as { prompt?: unknown; lyrics?: unknown };
  const wanted = lyrics || prompt;

  if (!showControls) return null;
  // Auto-approved tools resolve silently unless the post fails.
  if ((autoAllowed || chatFullAccess) && !failed) return null;

  return (
    <div className="flex flex-wrap items-center gap-2 pt-1">
      {disclosure ? (
        <p className="w-full text-xs text-muted-foreground">
          Send your attached image ({Math.ceil(disclosure.size_bytes / 1024)}{" "}
          KB) to {disclosure.server} ({disclosure.tool}) at{" "}
          {disclosure.destination}? The server may keep it.
        </p>
      ) : null}
      {makes && !disclosure ? (
        <div className="flex w-full flex-col gap-1 text-xs text-muted-foreground" data-slot="make-ask">
          <p className="text-sm text-foreground">{t(makes)}</p>
          {typeof wanted === "string" && wanted.trim() ? (
            <p className="max-h-24 overflow-y-auto scroll-rounded whitespace-pre-wrap break-words">{wanted.trim()}</p>
          ) : null}
          <p>{t("chatRag.makeNote")}</p>
        </div>
      ) : null}
      {computer && !disclosure ? (
        <p className="w-full text-xs text-muted-foreground" data-slot="computer-use-ask">
          {computerReasons.length > 0
            ? t("computerUse.approval.because", { reasons: computerReasons.join("; ") })
            : t("computerUse.approval.note")}
        </p>
      ) : null}
      <Button
        size="xs"
        disabled={pending !== null || failure === "gone"}
        onClick={() => void resolve("allow")}
      >
        {disclosure ? say("Share image once") : t("browser.agent.allow")}
      </Button>
      {alwaysApp && !disclosure ? (
        <Button
          size="xs"
          variant="outline"
          disabled={pending !== null || failure === "gone"}
          onClick={() => void resolve("allow", false, false, alwaysApp)}
        >
          {t("computerUse.approval.alwaysAllowApp", { app: alwaysApp })}
        </Button>
      ) : null}
      {disclosure || computer ? null : (
        <Button
          size="xs"
          variant="outline"
          disabled={pending !== null || failure === "gone"}
          onClick={() => void resolve("allow", true)}
        >
          {t("browser.agentSettings.alwaysAllow")}
        </Button>
      )}
      {rulePrefix && !disclosure ? (
        <Button
          size="xs"
          variant="outline"
          disabled={pending !== null || failure === "gone"}
          onClick={() => void allowWithRule({ command_prefix: rulePrefix })}
          title={t("permissionRules.commandHint")}
        >
          {t("permissionRules.allowCommand", { command: rulePrefix })}
        </Button>
      ) : null}
      {offersEditRule && !disclosure ? (
        <Button
          size="xs"
          variant="outline"
          disabled={pending !== null || failure === "gone"}
          onClick={() => void allowWithRule({ tool: "edit_file" })}
          title={t("permissionRules.editsHint")}
        >
          {t("permissionRules.allowEdits")}
        </Button>
      ) : null}
      <Button
        size="xs"
        variant="destructive"
        disabled={pending !== null || failure === "gone"}
        onClick={() => void resolve("deny")}
      >
        {t("browser.agent.deny")}
      </Button>
      {!disclosure && fullAccessAllowed && permissionMode !== "full" && confirmation?.sessionId && confirmation?.runId ? (
        <>
          <Button
            size="xs"
            variant="destructive"
            disabled={pending !== null || failure === "gone"}
            onClick={() => setFullAccessOpen(true)}
          >
            {t("settings.general.permissions.names.full")}
          </Button>
          <AlertDialog open={fullAccessOpen} onOpenChange={setFullAccessOpen}>
            <FullAccessConfirmContent
              onConfirm={() => {
                setFullAccessOpen(false);
                void resolve("allow", false, true);
              }}
              onClose={() => setFullAccessOpen(false)}
            />
          </AlertDialog>
        </>
      ) : null}
      {failure !== null ? (
        <span className="text-xs text-destructive">
          {failure === "gone"
            ? t("chatRag.expired")
            : t("chatRag.sendFailed")}
        </span>
      ) : null}
    </div>
  );
}

export function withToolConfirmation(
  Component: ToolCallMessagePartComponent,
): ToolCallMessagePartComponent {
  const WithToolConfirmation: ToolCallMessagePartComponent = (props) => (
    <>
      <Component {...props} />
      <ToolConfirmationControls
        toolCallId={props.toolCallId}
        toolName={props.toolName}
        result={props.result}
        status={props.status}
        args={props.args}
      />
    </>
  );
  return WithToolConfirmation;
}
