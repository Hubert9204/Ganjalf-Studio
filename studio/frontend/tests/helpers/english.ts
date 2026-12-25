// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { en } from "../../src/i18n/locales/en.ts";

/** The English text of a key: what `useT()` gives a component a test renders with stubs. */
export function english(key: string, values: Record<string, unknown> = {}): string {
  let node: unknown = en;
  for (const part of key.split(".")) node = (node as Record<string, unknown> | undefined)?.[part];
  if (typeof node !== "string") throw new Error(`no English text for ${key}`);
  return node.replace(/\{(\w+)\}/g, (whole, name) => (name in values ? String(values[name]) : whole));
}

export const englishI18n = { useT: () => english, translate: english };
