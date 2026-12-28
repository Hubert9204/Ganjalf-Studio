// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { sanitizeStoredExtraArgs } from "../model-config/llama-extra-args";
import {
  type PerModelConfig,
  resolveInitialConfig,
  storedSpeculativeAuto,
} from "../model-config/per-model-config";
import { loadManagedLlamaFlags } from "./llama-flags";
import {
  fetchLoadModelOverride,
  fromApiOverride,
  panelOverrideRow,
} from "./model-overrides";

/** A pick does not wait longer than this for the server. */
const WAIT_MS = 5000;

export interface PickedModel {
  id: string;
  loadId?: string | null;
  ggufVariant?: string | null;
  isGguf: boolean;
}

async function serverSettings(pick: PickedModel): Promise<PerModelConfig | null> {
  const row = panelOverrideRow(
    await fetchLoadModelOverride(pick.loadId || pick.id, pick.id, pick.ggufVariant),
    pick.isGguf,
  );
  if (!row) {
    return null;
  }
  const config = storedSpeculativeAuto(fromApiOverride(row), !pick.isGguf);
  if (pick.isGguf && config.llamaExtraArgs?.length) {
    // /load refuses a list with a flag it manages itself.
    const flags = await loadManagedLlamaFlags();
    config.llamaExtraArgs = sanitizeStoredExtraArgs(
      config.llamaExtraArgs,
      flags?.managed ?? new Set<string>(),
      {
        maxBytes: flags?.maxBytes,
        windowsCommandBudget: flags?.windowsCommandBudget,
      },
    );
  }
  return config;
}

/**
 * What a model loads with when Run settings is not opened. A new browser, and one where another account
 * signed in, has no settings of its own: the server has the account's, or the owner's for a guest who saved
 * none. Without them a model saved at 128000 tokens loaded on Auto, at 8192.
 */
export async function settingsForPick(
  pick: PickedModel,
  waitMs = WAIT_MS,
): Promise<PerModelConfig | null> {
  const local = resolveInitialConfig(pick.id, pick.ggufVariant);
  if (local.remembered) {
    return local.config;
  }
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      serverSettings(pick),
      new Promise<null>((resolve) => {
        timer = setTimeout(() => resolve(null), waitMs);
      }),
    ]);
  } catch {
    // The model still loads, on Auto, as it did before.
    return null;
  } finally {
    clearTimeout(timer);
  }
}
