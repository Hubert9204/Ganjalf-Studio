// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Swipe blocking lives on the Toaster via `swipeDirections={[]}`.

import { Spinner } from "@/components/ui/spinner";
import { loadDetailsInWords, loadTitleInWords } from "@/i18n/load-words";
import { translate } from "@/i18n/messages";
import { PHRASES } from "@/i18n/phrases";
import { createElement, isValidElement } from "react";
import { toast as plain } from "sonner";

function createLoadingToastIcon() {
  return createElement(Spinner, {
    className: "size-4 text-muted-foreground",
  });
}

/** The notice in the language of the interface, when its English text is one that has been translated. */
function inWords<T>(text: T): T {
  if (typeof text !== "string") return text;
  if (Object.hasOwn(PHRASES, text)) return translate(PHRASES[text]) as T;
  return (loadTitleInWords(text, translate) ?? loadDetailsInWords(text, translate) ?? text) as T;
}

const WITH_WORDS = ["title", "description", "loading", "success", "error", "label", "action", "cancel"];

function inOptions<T>(options: T): T {
  if (typeof options !== "object" || options === null || isValidElement(options)) return options;
  const shown = { ...options } as Record<string, unknown>;
  for (const name of WITH_WORDS) {
    const value = shown[name];
    if (typeof value === "string") shown[name] = inWords(value);
    else if (name === "action" || name === "cancel") shown[name] = inOptions(value);
  }
  return shown as T;
}

type Say = (text: unknown, options?: unknown) => unknown;
const translated = (say: unknown): Say => (text, options) => (say as Say)(inWords(text), inOptions(options));

/** Every notice goes through here, so its text can stay in English where it is written. */
export const toast = Object.assign(translated(plain), plain, {
  message: translated(plain.message),
  success: translated(plain.success),
  info: translated(plain.info),
  warning: translated(plain.warning),
  error: translated(plain.error),
  loading: translated(plain.loading),
  promise: translated(plain.promise),
}) as typeof plain;
export type { ExternalToast } from "sonner";
export { createLoadingToastIcon };
