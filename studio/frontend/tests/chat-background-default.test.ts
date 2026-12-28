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

type Theme = {
  palette: string;
  settled?: Promise<void>;
  /** The account in the browser, and what each of the others keeps. */
  account?: string;
  stores?: Record<string, Map<string, any>>;
  /** Holds the making of a picture, or a write, until it is let go. */
  slow?: Promise<void>;
  slowWrite?: Promise<void>;
};

async function load(rows: Map<string, any>, theme: Theme = { palette: "standard" }) {
  const dependencies: Record<string, any> = {
    Dexie: class {
      rows: Map<string, any>;
      constructor(name: string) { this.rows = theme.stores?.[name] ?? rows; }
      version() { return { stores() {} }; }
      close() {}
      table() {
        const { rows } = this;
        return {
          get: async (key: string) => rows.get(key),
          put: async (row: any) => {
            if (row.id === "current") await theme.slowWrite;
            rows.set(row.id, row);
          },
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
    accountDatabaseName: () => theme.account ?? "test-background",
    sanitizeAdjustments: (value: any) => ({ ...value }),
    DEFAULT_ADJUSTMENTS: { visibility: 70 },
    TINT_VERSION: 1,
    getPalette: () => theme.palette,
    usePalette: () => theme,
    whenPaletteSettled: () => theme.settled ?? Promise.resolve(),
    automaticPicture: async (palette: string) => {
      made.push(palette);
      await theme.slow;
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

function gate() {
  let open!: () => void;
  const wait = new Promise<void>((done) => { open = done; });
  return { wait, open };
}
const ownPicture = () => new Map<string, any>([["current", { value: { blob: new Blob(["own"]) }, sha256: "x" }]]);

test("the last choice wins over a restore that is still being made: a removal", async () => {
  // Independent review: the honey picture came back, and was saved, after the removal.
  for (const slow of [false, true]) {
    const rows = ownPicture();
    const making = gate();
    const theme: Theme = { palette: "honey", ...(slow && { slow: making.wait }) };
    const storage = await load(rows, theme);
    await storage.hydrateBackground();
    const restoring = storage.restoreAutomaticBackground();
    const removing = storage.resetChatBackground();
    await removing;
    making.open();
    assert.equal(await restoring, false);
    assert.equal(await shown(storage), null);
    assert.equal(rows.has("current"), false);
    assert.equal(storage.useBackgroundStore.getState().error, null);
  }
});

test("the last choice wins over a restore: a new picture, also one still being read", async () => {
  const rows = ownPicture();
  const making = gate();
  const storage = await load(rows, { palette: "honey", slow: making.wait });
  await storage.hydrateBackground();
  const restoring = storage.restoreAutomaticBackground();
  const upload = storage.beginBackgroundUpload();
  making.open();
  assert.equal(await restoring, false);
  // The restore that gave up did not end the upload that took over.
  assert.equal(storage.useBackgroundStore.getState().busy, true);
  assert.equal(await storage.finishBackgroundUpload(upload, { blob: new Blob(["new"]) }), true);
  assert.equal(await shown(storage), "new");
  assert.equal(await rows.get("current").value.blob.text(), "new");
});

test("a restore after the others wins, and a change of how it looks does not stop it", async () => {
  const rows = ownPicture();
  const making = gate();
  const storage = await load(rows, { palette: "honey", slow: making.wait });
  await storage.hydrateBackground();
  const upload = storage.beginBackgroundUpload();
  await storage.resetChatBackground();
  const first = storage.restoreAutomaticBackground();
  const last = storage.restoreAutomaticBackground();
  storage.patchBackground({ visibility: 20 });
  making.open();
  assert.deepEqual(await Promise.all([first, last]), [false, true]);
  assert.equal(await storage.finishBackgroundUpload(upload, { blob: new Blob(["late"]) }), false);
  assert.equal(await shown(storage), "built-in, honey");
  assert.equal(rows.get("current").value.automatic, true);
});

test("what ends after a change of account writes nothing for the new one", async () => {
  const late: Record<string, (storage: any, theme: Theme) => Promise<() => Promise<unknown>>> = {
    "a restore": async (storage, theme) => {
      const making = gate();
      theme.slow = making.wait;
      const restoring = storage.restoreAutomaticBackground();
      return () => { making.open(); return restoring; };
    },
    "an upload": async (storage) => {
      const upload = storage.beginBackgroundUpload();
      return () => storage.finishBackgroundUpload(upload, { blob: new Blob(["of a"]) });
    },
    "a write": async (storage, theme) => {
      const writing = gate();
      theme.slowWrite = writing.wait;
      const upload = storage.beginBackgroundUpload();
      const saving = storage.finishBackgroundUpload(upload, { blob: new Blob(["of a"]) });
      await new Promise((done) => setTimeout(done, 5));
      return () => { writing.open(); return saving; };
    },
    "what the server had": async (storage) => {
      const revision = storage.backgroundRevision();
      return () => storage.applyServerBackground({ blob: new Blob(["of a"]) }, { updatedAt: 3, sha256: "s" }, revision);
    },
    "what was sent": async (storage) => {
      const account = storage.backgroundAccount();
      return () => storage.writeBackgroundSync({ dirty: false, updatedAt: 9 }, account);
    },
  };
  for (const [what, start] of Object.entries(late))
    // Whether the page already looked at the new account, or not yet.
    for (const looked of [true, false]) {
      const theme: Theme = { palette: "honey", account: "a", stores: { a: ownPicture(), b: new Map() } };
      const storage = await load(new Map(), theme);
      let sent = 0;
      storage.setBackgroundChangeListener(() => { sent += 1; });
      await storage.hydrateBackground();
      const finish = await start(storage, theme);
      theme.account = "b";
      const hydrating = looked ? storage.hydrateBackground() : null;
      await finish();
      await hydrating;
      await storage.hydrateBackground();
      await new Promise((done) => setTimeout(done, 5));
      assert.deepEqual(choices(theme.stores!.b), [], what);
      assert.equal(await shown(storage), "built-in, honey", `${what}, ${looked}`);
      assert.equal(sent, 0, what);
      assert.equal(storage.useBackgroundStore.getState().busy, false, what);
    }
});
