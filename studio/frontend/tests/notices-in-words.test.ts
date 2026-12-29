// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { en } from "../src/i18n/locales/en.ts";
import { PHRASES } from "../src/i18n/phrases.ts";

function read(path: string): string {
  return readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");
}

function english(key: string): unknown {
  return key.split(".").reduce<unknown>((at, name) => (at as Record<string, unknown>)?.[name], en);
}

test("every phrase leads to a text", () => {
  for (const [text, key] of Object.entries(PHRASES)) {
    assert.equal(typeof english(key), "string", `${text} -> ${key}`);
  }
});

test("a notice says in English what is written in the code", () => {
  // Two notices share one text; the others are the same, so nothing changes for who reads English.
  const shared = new Set(["Another model is already loading", "Loading last used model…"]);
  for (const [text, key] of Object.entries(PHRASES)) {
    if (key.startsWith("notices.") && !shared.has(text)) assert.equal(english(key), text);
  }
});

test("the notices of the chat are still written with these words", () => {
  const code = [
    "features/chat/api/chat-adapter.ts",
    "features/chat/hooks/use-chat-model-runtime.ts",
    "features/chat/thread-sidebar.tsx",
    "features/chat/components/chat-row-menu.ts",
    "features/chat/components/temporary-chat-save.tsx",
    "features/chat/components/working-folder-picker.tsx",
    "features/chat/utils/fork-toast.ts",
    "features/chat/adapters/studio-speech-synthesis-adapter.ts",
    "components/assistant-ui/thread.tsx",
  ]
    .map(read)
    .join("\n")
    // A long text is written on several lines.
    .replace(/["'] \+\s*["']/g, "");
  for (const [text, key] of Object.entries(PHRASES)) {
    if (key.startsWith("notices.")) assert.ok(code.includes(text), text);
  }
});

test("the notices of the chat go through the place that translates them", () => {
  for (const path of [
    "features/chat/api/chat-adapter.ts",
    "features/chat/hooks/use-chat-model-runtime.ts",
    "features/chat/runtime-provider.tsx",
    "features/chat/thread-sidebar.tsx",
    "features/chat/utils/fork-toast.ts",
    "components/assistant-ui/thread.tsx",
  ]) {
    assert.doesNotMatch(read(path), /from "sonner"/, path);
  }
});

test("a chat without a title is called so in the language of the interface", () => {
  const shown = read("features/chat/components/chat-title-text.tsx");
  assert.match(shown, /const UNTITLED = "New Chat"/);
  // The name the store gives it, which nothing renames for the sake of a language.
  assert.match(read("features/chat/runtime-provider.tsx"), /const defaultTitle = "New Chat"/);
  for (const path of [
    "features/chat/components/chat-header-menu.tsx",
    "features/chat/chat-page.tsx",
    "components/app-sidebar.tsx",
  ]) {
    assert.match(read(path), /<ChatTitleText title=/, path);
  }
});
