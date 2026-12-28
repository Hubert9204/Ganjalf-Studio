// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

const made: string[] = [];
const shown = async (storage: any) => {
  const { value } = storage.useBackgroundStore.getState();
  return value && (await value.blob.text());
};
const choices = (rows: Map<string, any>) => [...rows.keys()].filter((key) => key !== "automatic");

async function load(rows: Map<string, any>, theme: { palette: string; settled?: Promise<void> } = { palette: "standard" }) {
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
    TINT_VERSION: 1,
    getPalette: () => theme.palette,
    usePalette: () => theme,
    whenPaletteSettled: () => theme.settled ?? Promise.resolve(),
    automaticPicture: async (palette: string) => {
      made.push(palette);
      return new Blob([palette === "standard" ? "built-in" : `built-in, ${palette}`]);
    },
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
  assert.deepEqual(choices(rows), []);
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

test("the starting picture is in the colour of the account's theme, and never blue first", async () => {
  const theme: any = { palette: "standard" };
  let settle!: () => void;
  theme.settled = new Promise<void>((done) => { settle = done; });
  const storage = await load(new Map(), theme);
  made.length = 0;
  const hydrated = storage.hydrateBackground();
  await new Promise((done) => setTimeout(done, 5));
  // The browser still has the colour of who was here before.
  assert.equal(await shown(storage), null);
  assert.deepEqual(made, []);
  theme.palette = "cherry";
  settle();
  await hydrated;
  assert.equal(await shown(storage), "built-in, cherry");
  assert.deepEqual(made, ["cherry"]);
});

test("the next time it is there at once, without waiting for the account", async () => {
  const rows = new Map<string, any>();
  await (await load(rows, { palette: "mint" })).hydrateBackground();
  made.length = 0;
  const again = await load(rows, { palette: "mint", settled: new Promise(() => {}) });
  await again.hydrateBackground();
  assert.equal(await shown(again), "built-in, mint");
  assert.deepEqual(made, []);
});

test("a change of colour changes the automatic picture and saves nothing", async () => {
  const rows = new Map<string, any>();
  const theme = { palette: "standard" };
  const storage = await load(rows, theme);
  let sent = 0;
  storage.setBackgroundChangeListener(() => { sent += 1; });
  await storage.hydrateBackground();
  theme.palette = "honey";
  await storage.followPalette();
  assert.equal(await shown(storage), "built-in, honey");
  assert.deepEqual(choices(rows), []);
  assert.equal(sent, 0);
  assert.equal(storage.isDefaultBackground(storage.useBackgroundStore.getState().value), true);
});

test("a change of colour leaves alone a picture of the user, and no picture", async () => {
  const own = new Blob(["own"]);
  for (const rows of [
    new Map<string, any>([["current", { value: { blob: own }, sha256: "x" }]]),
    // Removed: a sync row and no picture.
    new Map<string, any>([["sync", { state: { updatedAt: 5, dirty: false } }]]),
  ]) {
    const theme = { palette: "standard" };
    const storage = await load(rows, theme);
    await storage.hydrateBackground();
    const before = await shown(storage);
    theme.palette = "cherry";
    await storage.followPalette();
    assert.equal(await shown(storage), before);
    assert.equal(before, rows.has("current") ? "own" : null);
  }
});

test("changing how it looks keeps it automatic, also after a reload", async () => {
  const rows = new Map<string, any>();
  const theme = { palette: "standard" };
  const storage = await load(rows, theme);
  await storage.hydrateBackground();
  storage.patchBackground({ visibility: 40 });
  await new Promise((done) => setTimeout(done, 5));
  // Only that it is automatic is kept, not the picture.
  assert.deepEqual(rows.get("current").value, { visibility: 40, automatic: true });
  theme.palette = "taro";
  await storage.followPalette();
  assert.equal(await shown(storage), "built-in, taro");
  const again = await load(rows, theme);
  await again.hydrateBackground();
  assert.equal(await shown(again), "built-in, taro");
  assert.equal(again.useBackgroundStore.getState().value.visibility, 40);
});

test("one step goes back to the automatic picture, from a picture and from none", async () => {
  for (const first of ["current", "sync"]) {
    const rows = new Map<string, any>([
      first === "current"
        ? ["current", { value: { blob: new Blob(["own"]) }, sha256: "x" }]
        : ["sync", { state: { updatedAt: 5, dirty: false } }],
    ]);
    const storage = await load(rows, { palette: "plum" });
    let sent = 0;
    storage.setBackgroundChangeListener(() => { sent += 1; });
    await storage.hydrateBackground();
    assert.equal(await storage.restoreAutomaticBackground(), true);
    assert.equal(await shown(storage), "built-in, plum");
    assert.equal(rows.get("sync").state.dirty, true);
    assert.equal(sent, 1);
  }
});

test("a starting picture that was saved before it followed the theme stays as it is", async () => {
  // Changing its visibility used to save the blue picture as the user's own: it cannot be told whether it was
  // wanted blue, so it is not touched; one step brings back the automatic one.
  const saved = new Blob(["built-in"]);
  const rows = new Map<string, any>([["current", { value: { visibility: 30, blob: saved }, sha256: "x" }]]);
  const storage = await load(rows, { palette: "cherry" });
  await storage.hydrateBackground();
  await storage.followPalette();
  assert.equal(storage.useBackgroundStore.getState().value.blob, saved);
});
