// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

async function load(rows: Map<string, any>) {
  const dependencies: Record<string, any> = {
    Dexie: class {
      version() { return { stores() {} }; }
      close() {}
      table() {
        return {
          get: async (key: string) => rows.get(key),
          put: async (row: any) => { rows.set(row.id, row); },
          delete: async (key: string) => { rows.delete(key); },
        };
      }
    },
    create: (initial: () => any) => {
      let state = initial();
      const store = () => state;
      store.getState = () => state;
      store.setState = (patch: any) => { state = { ...state, ...patch }; };
      return store;
    },
    useEffect() {},
    accountDatabaseName: () => "test-background",
    sanitizeAdjustments: (value: any) => ({ ...value }),
    DEFAULT_ADJUSTMENTS: { visibility: 70 },
    fetch: async () => ({ ok: true, blob: async () => new Blob(["built-in"]) }),
  };
  (globalThis as any).__backgroundDefault = dependencies;
  const source = stripTypeScriptTypes(readSrc("features/chat-background/storage.ts"))
    .replace(/^import[\s\S]*?;\n/gm, "")
    .replaceAll("import.meta.url", JSON.stringify("file:///app/features/chat-background/storage.js"));
  const bindings = `const {${Object.keys(dependencies).join(",")}} = globalThis.__backgroundDefault;\n`;
  return import(`data:text/javascript;base64,${Buffer.from(bindings + source + `\n//${Math.random()}`).toString("base64")}`);
}

test("the built-in picture is bundled", () => {
  assert.ok(existsSync(new URL("../src/assets/default-chat-background.webp", import.meta.url)));
});

test("a browser with no choice shows the built-in picture without saving it", async () => {
  const rows = new Map<string, any>();
  const storage = await load(rows);
  await storage.hydrateBackground();
  const { value } = storage.useBackgroundStore.getState();
  assert.equal(await value.blob.text(), "built-in");
  assert.equal(storage.isDefaultBackground(value), true);
  assert.equal(rows.size, 0);
});

test("removing it is a choice: it does not come back", async () => {
  const rows = new Map<string, any>();
  const storage = await load(rows);
  await storage.hydrateBackground();
  await storage.resetChatBackground();
  assert.equal(storage.useBackgroundStore.getState().value, null);
  const again = await load(rows);
  await again.hydrateBackground();
  assert.equal(again.useBackgroundStore.getState().value, null);
});

test("an image the user chose is never replaced", async () => {
  const own = new Blob(["own"]);
  const storage = await load(new Map([["current", { value: { blob: own }, sha256: "x" }]]));
  await storage.hydrateBackground();
  const { value } = storage.useBackgroundStore.getState();
  assert.equal(value.blob, own);
  assert.equal(storage.isDefaultBackground(value), false);
});

test("the account's own choice, or removal, wins over the built-in picture", () => {
  const sync = readSrc("features/chat-background/sync.ts");
  assert.match(sync, /const local = isDefault \? null : shown;/);
  assert.match(sync, /if \(isDefault && remote\.saved && !remote\.image\) \{/);
});
