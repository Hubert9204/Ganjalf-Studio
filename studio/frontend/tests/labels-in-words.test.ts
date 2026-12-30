// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Labels of the chat, its menus and its composer follow the interface's language. */

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";

import { inEnglish, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { PHRASES } = await import("../src/i18n/phrases.ts");
const { messages } = await import("../src/i18n/messages.ts");

const SRC = new URL("../src/", import.meta.url);
const read = (path: string) => readFileSync(new URL(path, SRC), "utf8");

function value(tree: unknown, key: string): unknown {
  return key
    .split(".")
    .reduce<unknown>((node, part) => (node as Record<string, unknown>)?.[part], tree);
}

test("a label given to say() has a translation, and in English reads as written", () => {
  const files = (readdirSync(SRC, { recursive: true }) as string[])
    .map((name) => name.replaceAll("\\", "/"))
    .filter((name) => /\.tsx?$/.test(name) && !name.startsWith("i18n/"));
  let seen = 0;
  for (const name of files) {
    const source = read(name);
    // A component with a say() of its own imports this one by another name.
    const imported = /import \{ say(?: as (\w+))? \} from "@\/i18n\/say"/.exec(source);
    if (!imported) continue;
    const label = new RegExp(`\\b${imported[1] ?? "say"}\\("([^"\\n]*)"[,)]`, "g");
    for (const [, text] of source.matchAll(label)) {
      seen += 1;
      const key = (PHRASES as Record<string, string>)[text];
      assert.ok(key, `${name}: "${text}" has no translation`);
      assert.equal(value(messages.en, key), text, `${name}: ${key}`);
    }
  }
  assert.ok(seen > 290, `only ${seen} labels found`);
});

test("a number or a name goes where each language wants it", async () => {
  const { say } = await import("../src/i18n/say.ts");
  assert.equal(say("Step {n}", { n: 3 }), "Step 3");
  assert.equal(say("Searching for “{query}”…", { query: "a {n} b" }), "Searching for “a {n} b”…");
});

test("the menus of a chat and of a project have no English label left", () => {
  for (const name of ["components/app-sidebar.tsx", "features/chat/chat-page.tsx"]) {
    const items = [...read(name).matchAll(/<span>([A-Z][A-Za-z ]+)<\/span>/g)].map((m) => m[1]);
    assert.deepEqual(items.filter((text) => text !== "Creative Studio"), [], name);
  }
});

test("the buttons under code, tables and files of an answer speak the reader's language", async () => {
  const locale = await import("../src/i18n/locales/it.ts");
  const words = Object.values(locale)[0];
  // Seen in Italian: "Copy table", "Enable word wrap" and "Save biblioteca.py" under every answer.
  const italian = (text: string) => value(words, (PHRASES as Record<string, string>)[text]);
  const labels = read("components/assistant-ui/table-labels.ts");
  for (const text of ["Copy table", "Download table", "View fullscreen"]) {
    assert.ok(labels.includes(`say("${text}")`), text);
  }
  const code = read("components/assistant-ui/markdown-text.tsx");
  assert.match(code, /translations=\{tableLabels\}/);
  for (const name of ["wrapLabel", "expandLabel"]) {
    assert.equal(code.split(`{say(${name})}`).length - 1, 2, name);
  }
  assert.doesNotMatch(read("components/assistant-ui/sandbox-files-view.tsx"), /title=(\{`|")[A-Z]/);
  for (const text of ["Enable word wrap", "Disable word wrap", "Expand code", "Collapse code", "Save {name}"]) {
    assert.ok(italian(text) && italian(text) !== text, text);
  }
});

test("inEnglish gives back the label as it was written", () => {
  assert.equal(inEnglish('<b aria-label={say("Pin")}>{say("Pin chat")}</b>'), '<b aria-label="Pin">Pin chat</b>');
  assert.equal(inEnglish('{say(pinned ? "Unpin" : "Pin")}'), '{pinned ? "Unpin" : "Pin"}');
  assert.equal(inEnglish('{on ? say("A") : say("B")}'), '{on ? "A" : "B"}');
});
