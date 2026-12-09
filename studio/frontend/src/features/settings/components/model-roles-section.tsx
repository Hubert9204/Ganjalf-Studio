// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: which loaded model the agents use in each role, for whoever has more than one loaded.

import { useCallback, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  AGENT_ROLES,
  type AgentRole,
  type ModelRoles,
  type RoleProblem,
  formatDuration,
  getModelRoles,
  setModelRole,
} from "@/features/agent-work";
import { useIsAccountOwner } from "@/features/auth";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";
import { SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";

// A Select item cannot have an empty value.
const CHAT_MODEL = "__chat__";
// Models are loaded and unloaded elsewhere while this is open.
const POLL_MS = 5_000;

function same(one: string, two: string): boolean {
  return one.toLowerCase() === two.toLowerCase();
}

function RoleRow({
  role,
  state,
  busy,
  onChange,
}: {
  role: AgentRole;
  state: ModelRoles;
  busy: boolean;
  onChange: (model: string | null) => void;
}) {
  const t = useT();
  const chosen = state.roles[role];
  const problem = state.problems[role];
  const working = state.now[role].model;
  const known = state.loaded.find((model) => chosen !== null && same(model.id, chosen));
  const remote = (state.connections ?? []).flatMap((connection) =>
    connection.models.map((model) => ({
      id: `connection:${connection.id}/${model}`,
      name: `${connection.name} · ${model}`,
    })),
  );
  const away = remote.find((model) => model.id === chosen);
  const seen = working ? state.observed?.[working.replace(/:[^:/]*$/, "")] ?? state.observed?.[working] : undefined;
  const explain = (code: RoleProblem) =>
    t(`agentWork.roles.problem.${code}`, { tokens: state.minContext });
  return (
    <SettingsRow
      label={t(`agentWork.roles.${role}`)}
      description={
        <>
          {t(`agentWork.roles.${role}Hint`)}
          {working ? (
            <span className="mt-1 block break-all text-foreground">
              {t("agentWork.roles.now", { model: working })}
            </span>
          ) : null}
          {seen ? (
            <span className="mt-0.5 block">
              {t("agentWork.roles.observed", {
                finished: seen.finished,
                attempts: seen.attempts,
                time: formatDuration(seen.seconds * 1000),
              })}
            </span>
          ) : null}
          {away && !problem ? (
            <span className="mt-0.5 block text-amber-700 dark:text-amber-300">{t("agentWork.roles.remote")}</span>
          ) : null}
          {problem ? (
            <span className="mt-0.5 block text-amber-700 dark:text-amber-300">{explain(problem)}</span>
          ) : null}
        </>
      }
    >
      <Select
        value={known?.id ?? chosen ?? CHAT_MODEL}
        disabled={busy}
        onValueChange={(value) => onChange(value === CHAT_MODEL ? null : value)}
      >
        <SelectTrigger className="w-64" aria-label={t(`agentWork.roles.${role}`)}>
          {/* The name alone: an item's explanation does not fit here, and the row has it. */}
          <SelectValue>
            {chosen === null ? t("agentWork.roles.chatModel") : (away?.name ?? chosen.split("/").at(-1))}
          </SelectValue>
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={CHAT_MODEL}>{t("agentWork.roles.chatModel")}</SelectItem>
          {chosen !== null && !known && !away ? (
            <SelectItem value={chosen}>
              {chosen.split("/").at(-1)} ({t("agentWork.roles.notLoaded")})
            </SelectItem>
          ) : null}
          {state.loaded.map((model) => {
            const unfit = model.unfit[role];
            return (
              <SelectItem key={model.id} value={model.id} disabled={unfit !== null && model !== known}>
                <span className="flex flex-col items-start">
                  <span className="break-all">{model.id}</span>
                  {unfit ? <span className="text-ui-11 text-muted-foreground">{explain(unfit)}</span> : null}
                </span>
              </SelectItem>
            );
          })}
          {remote.length > 0 ? (
            <SelectGroup>
              <SelectLabel>{t("agentWork.roles.connections")}</SelectLabel>
              {remote.map((model) => (
                <SelectItem key={model.id} value={model.id}>
                  <span className="break-all">{model.name}</span>
                </SelectItem>
              ))}
            </SelectGroup>
          ) : null}
        </SelectContent>
      </Select>
    </SettingsRow>
  );
}

export function ModelRolesSection() {
  const t = useT();
  const owner = useIsAccountOwner();
  const [state, setState] = useState<ModelRoles | null>(null);
  const [failed, setFailed] = useState(false);
  const [busy, setBusy] = useState(false);
  // A poll that left before a change must not bring the old choice back.
  const changes = useRef(0);
  const section = useRef<HTMLDivElement | null>(null);
  const scrollTarget = useSettingsDialogStore((store) => store.scrollTarget);

  const load = useCallback(() => {
    const before = changes.current;
    getModelRoles().then(
      (roles) => {
        if (changes.current === before) setState(roles);
        setFailed(false);
      },
      () => setFailed(true),
    );
  }, []);

  useEffect(() => {
    load();
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") load();
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [load]);

  // Once the rows are there, so the section does not move away from under the scroll.
  const ready = state !== null || failed;
  useEffect(() => {
    if (scrollTarget !== "chat-model-roles" || !ready) return;
    const frame = requestAnimationFrame(() => {
      section.current?.scrollIntoView({ block: "start" });
      useSettingsDialogStore.getState().consumeScrollTarget("chat-model-roles");
    });
    return () => cancelAnimationFrame(frame);
  }, [scrollTarget, ready]);

  async function change(role: AgentRole, model: string | null) {
    changes.current += 1;
    setBusy(true);
    try {
      setState(await setModelRole(role, model));
    } catch (error) {
      toast.error(t("agentWork.roles.saveFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      changes.current += 1;
      setBusy(false);
    }
  }

  return (
    <div ref={section} className="scroll-mt-6">
      <SettingsSection title={t("agentWork.roles.title")} description={t("agentWork.roles.description")}>
        {state
          ? AGENT_ROLES.map((role) => (
              <RoleRow
                key={role}
                role={role}
                state={state}
                busy={busy}
                onChange={(model) => void change(role, model)}
              />
            ))
          : null}
        {state === null && failed ? (
          <p className="py-3 text-sm text-muted-foreground">{t("agentWork.loadFailed")}</p>
        ) : null}
        {state && state.loaded.length < 2 ? (
          <div className="flex flex-wrap items-center justify-between gap-3 py-3 text-xs text-muted-foreground">
            <p className="min-w-0 flex-1 basis-60">
              {t(
                state.loaded.length === 0 ? "agentWork.roles.noModel" : "agentWork.roles.oneModel",
              )}
            </p>
            {owner ? (
              <Button
                variant="outline"
                size="sm"
                onClick={() =>
                  useSettingsDialogStore
                    .getState()
                    .openDialog("resources", { scrollTarget: "resources-model-memory" })
                }
              >
                {t("settings.resources.modelMemory.multiModel")}
              </Button>
            ) : null}
          </div>
        ) : null}
      </SettingsSection>
    </div>
  );
}
