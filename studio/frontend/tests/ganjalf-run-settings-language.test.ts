// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const src = (path: string) =>
  readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");
const source = src("i18n/panel-text.tsx");
const entries = [...source.matchAll(/^ {2}(?:"([^"]+)"|(\w+)): "runSettings\.(\w+)",$/gm)].map(
  (m) => [m[1] ?? m[2], m[3]] as const,
);

test("every label of the run settings is the English text of its key", async () => {
  const { en } = await import("../src/i18n/locales/en.ts");
  assert.ok(entries.length > 50);
  for (const [text, key] of entries) {
    assert.equal((en.runSettings as Record<string, string>)[key], text);
  }
  assert.equal(entries.length, Object.keys(en.runSettings).length);
});

test("the labels the panel shows are translated, in every language", async () => {
  const dir = new URL("../src/i18n/locales/", import.meta.url);
  const { en } = await import("../src/i18n/locales/en.ts");
  for (const file of readdirSync(dir)) {
    if (file === "en.ts") continue;
    const locale = Object.values(await import(new URL(file, dir).href))[0] as {
      runSettings: Record<string, string>;
    };
    for (const key of ["memoryEstimate", "advanced", "unsaved", "reload", "expertNote"]) {
      assert.notEqual(
        locale.runSettings[key],
        (en.runSettings as Record<string, string>)[key],
        `${file} ${key}`,
      );
    }
  }
});

test("a section remembers whether it is open by its English name, not by the shown one", () => {
  const sheet = src("features/chat/chat-settings-sheet.tsx");
  assert.match(sheet, /saveCollapsibleOpen\(label, next\)/);
  assert.match(sheet, /<PanelText>\{label\}<\/PanelText>/);
});
