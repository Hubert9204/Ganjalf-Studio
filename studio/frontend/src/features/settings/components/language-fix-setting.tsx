// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { authFetch } from "@/features/auth";
import { useT } from "@/i18n";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { toast } from "@/lib/toast";
import { useEffect, useState } from "react";
import { SettingsRow } from "./settings-row";

const URL = "/api/settings/language-fix";

const CHOICES = {
  off: "settings.resources.modelMemory.multiModelOff",
  characters: "settings.resources.modelMemory.languageFixCharacters",
  words: "settings.resources.modelMemory.languageFixWords",
  both: "settings.resources.modelMemory.languageFixBoth",
} as const;

type Choice = keyof typeof CHOICES;

const isChoice = (value: unknown): value is Choice =>
  typeof value === "string" && value in CHOICES;

/** What the server keeps, as one choice. */
const readChoice = async (res: Response): Promise<Choice> => {
  const { enabled, parts } = await res.json();
  return enabled ? (isChoice(parts) ? parts : "characters") : "off";
};

export function LanguageFixSetting() {
  const t = useT();
  const [choice, setChoice] = useState<Choice | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let cancelled = false;
    authFetch(URL)
      .then((res) => (res.ok ? readChoice(res) : null))
      .then((value) => {
        if (!cancelled) {
          setChoice(value);
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  const save = async (next: Choice) => {
    setSaving(true);
    try {
      const res = await authFetch(URL, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(
          next === "off" ? { enabled: false } : { enabled: true, parts: next },
        ),
      });
      if (!res.ok) {
        throw new Error(
          await readFastApiError(
            res,
            t("settings.resources.modelMemory.saveError"),
          ),
        );
      }
      setChoice(await readChoice(res));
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
      <Select
        value={choice ?? "characters"}
        disabled={choice === null || saving}
        onValueChange={(next) => {
          if (isChoice(next)) {
            void save(next);
          }
        }}
      >
        <SelectTrigger
          aria-label={t("settings.resources.modelMemory.languageFix")}
          className="w-48"
          size="sm"
        >
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {Object.entries(CHOICES).map(([value, label]) => (
            <SelectItem key={value} value={value}>
              {t(label)}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </SettingsRow>
  );
}
