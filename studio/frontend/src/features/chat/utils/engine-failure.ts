// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TranslationKey } from "@/i18n";

/** How the engine's failures begin (routes/inference.py `_friendly_error`), and what the page says of
 * each: a crash, a reply that froze, a first word that never came and a server that does not answer
 * are not the same thing, nor a stop of the user's. */
const FAILURES: readonly (readonly [string, TranslationKey])[] = [
  ["Lost connection to the model server.", "chatUi.engineCrashed"],
  ["The model stopped producing tokens", "chatUi.engineStalled"],
  ["The model did not produce a first token", "chatUi.engineNoFirstToken"],
  ["Timed out communicating with the model server.", "chatUi.engineTimeout"],
  ["An internal error occurred", "chatUi.engineInternal"],
];

export function engineFailureKey(error: unknown): TranslationKey | null {
  if (typeof error !== "string") {
    return null;
  }
  // With its detail ("An internal error occurred: <what the template says>") it already says why.
  if (error.startsWith("An internal error occurred:")) {
    return null;
  }
  return FAILURES.find(([start]) => error.startsWith(start))?.[1] ?? null;
}
