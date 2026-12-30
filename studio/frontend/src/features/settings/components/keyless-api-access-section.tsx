// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Switch } from "@/components/ui/switch";
import { usePlatformStore } from "@/config/env";
import {
  type KeylessApiAccessScope,
  type KeylessApiAccessSettings,
  loadKeylessApiAccess,
  updateKeylessApiAccess,
} from "@/features/settings/api/keyless-api-access";
import { useT } from "@/i18n";
import { LaptopIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useCallback, useEffect, useState } from "react";
import { SettingsRow } from "./settings-row";

type PendingGrant = Exclude<KeylessApiAccessScope, "off"> | "tools";

const EXPOSED = {
  public_url: "keylessAccess.urlActive",
  colab: "keylessAccess.colab",
} as const;

const CONFIRM_COPY = {
  inference: {
    title: "keylessAccess.askChat",
    body: "keylessAccess.askChatAbout",
    action: "keylessAccess.allowChat",
  },
  full: {
    title: "keylessAccess.askAll",
    body: "keylessAccess.askAllAbout",
    action: "keylessAccess.allowAll",
  },
  tools: {
    title: "keylessAccess.askTools",
    body: "keylessAccess.askToolsAbout",
    action: "keylessAccess.tools",
  },
} as const satisfies Record<PendingGrant, object>;

export function KeylessApiAccessSection({
  onSettingsChange,
}: {
  onSettingsChange?: (settings: {
    scope: KeylessApiAccessScope;
    tools: boolean;
    exposure: KeylessApiAccessSettings["exposure"];
  }) => void;
}) {
  const t = useT();
  const cloudflareUrl = usePlatformStore((state) => state.cloudflareUrl);
  const [settings, setSettings] = useState<KeylessApiAccessSettings | null>(
    null,
  );
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [pending, setPending] = useState<PendingGrant | null>(null);
  // the examples follow what the server admits, not the saved choice
  const notify = useCallback(
    (next: KeylessApiAccessSettings) =>
      onSettingsChange?.({
        scope: next.suspendedByAccounts ? "off" : next.scope,
        tools: next.tools,
        exposure: next.exposure,
      }),
    [onSettingsChange],
  );

  // biome-ignore lint/correctness/useExhaustiveDependencies: cloudflareUrl is a trigger, not an input -- exposure is recomputed by the backend when a tunnel appears or goes away
  useEffect(() => {
    let cancelled = false;
    loadKeylessApiAccess()
      .then((next) => {
        if (!cancelled) {
          setSettings(next);
          setError(null);
          notify(next);
        }
      })
      .catch((cause: unknown) => {
        if (!cancelled) {
          setError(
            cause instanceof Error
              ? cause.message
              : t("keylessAccess.notLoaded"),
          );
        }
      });
    return () => {
      cancelled = true;
    };
  }, [cloudflareUrl, notify, t]);

  const save = async (next: KeylessApiAccessScope, tools?: boolean) => {
    setSaving(true);
    setError(null);
    try {
      const saved = await updateKeylessApiAccess(next, tools);
      setSettings(saved);
      notify(saved);
    } catch (cause: unknown) {
      setError(
        cause instanceof Error
          ? cause.message
          : t("keylessAccess.notSaved"),
      );
    } finally {
      setSaving(false);
      setPending(null);
    }
  };

  // re-read who the dialog names, held busy so no second click lands during the round trip
  const confirm = async (confirmAs: PendingGrant) => {
    setSaving(true);
    try {
      const refreshed = await loadKeylessApiAccess();
      setSettings(refreshed);
      notify(refreshed);
    } catch {
      // keep the exposure already on screen; the dialog still states the scope
    } finally {
      setSaving(false);
    }
    setPending(confirmAs);
  };

  const scope = settings?.scope ?? "off";
  const tools = settings?.tools === true;
  const busy = settings === null || saving;
  const exposure = settings?.exposure;
  const exposed =
    exposure === "public_url" || exposure === "colab" ? exposure : null;

  const request = (next: KeylessApiAccessScope, confirmAs: PendingGrant) => {
    if (next === "off" || scope === "full") {
      void save(next);
      return;
    }
    void confirm(confirmAs);
  };

  const requestTools = (on: boolean) => {
    if (!on) {
      void save(scope, false);
      return;
    }
    void confirm("tools");
  };

  const applyPending = () => {
    if (pending === "tools") {
      void save(scope, true);
      return;
    }
    if (pending) {
      void save(pending);
    }
  };

  return (
    <section
      data-settings-label={t("networkWords.keyless")}
      className="overflow-hidden rounded-xl border border-border/70"
    >
      <div className="flex items-start justify-between gap-4 bg-muted/30 p-4">
        <div className="flex min-w-0 items-start gap-3">
          <div className="flex size-8 shrink-0 items-center justify-center icon-disc">
            <HugeiconsIcon
              icon={LaptopIcon}
              className="size-4 text-foreground"
            />
          </div>
          <div className="flex min-w-0 flex-col gap-0.5">
            <h2 className="settings-heading text-base font-semibold font-heading">
              {t("networkWords.keyless")}
            </h2>
            <p className="text-xs text-muted-foreground leading-relaxed">
              {t("keylessAccess.about")}
            </p>
          </div>
        </div>
      </div>

      {settings?.suspendedByAccounts ? (
        <p className="border-t border-border/60 px-4 py-2.5 text-xs leading-snug text-muted-foreground">
          {t("keylessAccess.others")}
        </p>
      ) : null}

      {error ? (
        <p className="border-t border-border/60 px-4 py-2.5 text-xs leading-snug text-destructive">
          {error}
        </p>
      ) : null}

      <div className="border-t border-border/60 px-4 py-1">
        <SettingsRow
          label={t("keylessAccess.chat")}
          description={t("keylessAccess.chatAbout")}
        >
          <Switch
            checked={scope !== "off"}
            disabled={busy}
            onCheckedChange={(on) =>
              request(on ? "inference" : "off", "inference")
            }
            aria-label={t("keylessAccess.chat")}
          />
        </SettingsRow>

        <SettingsRow
          label={t("keylessAccess.rest")}
          description={t("keylessAccess.restAbout")}
        >
          <Switch
            checked={scope === "full"}
            disabled={busy}
            onCheckedChange={(on) => request(on ? "full" : "inference", "full")}
            aria-label={t("keylessAccess.rest")}
          />
        </SettingsRow>

        <SettingsRow
          label={t("keylessAccess.tools")}
          description={t("keylessAccess.toolsAbout")}
        >
          <Switch
            checked={tools}
            disabled={busy || scope === "off"}
            onCheckedChange={requestTools}
            aria-label={t("keylessAccess.tools")}
          />
        </SettingsRow>
      </div>

      <Dialog
        open={pending !== null}
        onOpenChange={(open) => !open && setPending(null)}
      >
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>
              {pending ? t(CONFIRM_COPY[pending].title) : ""}
            </DialogTitle>
            <DialogDescription>
              {pending ? t(CONFIRM_COPY[pending].body) : ""}
              {exposed ? ` ${t(EXPOSED[exposed])}` : ""}
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setPending(null)}>
              {t("common.cancel")}
            </Button>
            <Button
              variant={
                pending === "full" || pending === "tools"
                  ? "destructive"
                  : "dark"
              }
              disabled={saving}
              onClick={applyPending}
            >
              {pending ? t(CONFIRM_COPY[pending].action) : ""}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </section>
  );
}
