// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Switch } from "@/components/ui/switch";
import { authFetch } from "@/features/auth";
import { useT } from "@/i18n";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { toast } from "@/lib/toast";
import { useEffect, useState } from "react";
import { SettingsRow } from "./settings-row";

const URL = "/api/settings/language-fix";

export function LanguageFixSetting() {
  const t = useT();
  const [enabled, setEnabled] = useState<boolean | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let cancelled = false;
    authFetch(URL)
      .then(async (res) =>
        res.ok ? Boolean((await res.json()).enabled) : null,
      )
      .then((value) => {
        if (!cancelled) {
          setEnabled(value);
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  const save = async (next: boolean) => {
    setSaving(true);
    try {
      const res = await authFetch(URL, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: next }),
      });
      if (!res.ok) {
        throw new Error(
          await readFastApiError(
            res,
            t("settings.resources.modelMemory.saveError"),
          ),
        );
      }
      setEnabled(Boolean((await res.json()).enabled));
    } catch (error) {
      toast.error(
        error instanceof Error
          ? error.message
          : t("settings.resources.modelMemory.saveError"),
      );
    } finally {
      setSaving(false);
    }
  };

  return (
    <SettingsRow
      label={t("settings.resources.modelMemory.languageFix")}
      hint={t("settings.resources.modelMemory.languageFixHint")}
    >
      <Switch
        aria-label={t("settings.resources.modelMemory.languageFix")}
        checked={enabled ?? true}
        disabled={enabled === null || saving}
        onCheckedChange={(next) => void save(next)}
      />
    </SettingsRow>
  );
}
