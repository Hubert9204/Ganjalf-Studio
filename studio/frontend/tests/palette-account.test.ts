// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import test from "node:test";
import { ACCOUNT_CHROME_KEYS } from "../src/lib/account-transition.ts";

const kept = new Map<string, string>([["palette", "honey"]]);
const attributes = new Map<string, string>();
const g = globalThis as Record<string, unknown>;
const localStorage = {
  getItem: (key: string) => kept.get(key) ?? null,
  setItem: (key: string, value: string) => void kept.set(key, value),
};
g.document = {
  documentElement: {
    classList: { add() {}, remove() {}, contains: () => false, toggle() {} },
    style: {},
    getAttribute: (key: string) => attributes.get(key) ?? null,
    setAttribute: (key: string, value: string) => void attributes.set(key, value),
    removeAttribute: (key: string) => void attributes.delete(key),
  },
};
g.window = {
  localStorage,
  matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }),
  addEventListener() {},
  removeEventListener() {},
};
const store = await import("../src/features/settings/stores/theme-store.ts");

test("an account that never chose a colour does not start with that of another", () => {
  // Not known whose it is, from before this was written down: it stays.
  assert.equal(store.startPaletteOf("a"), "honey");
  store.notePaletteAccount("a");
  assert.equal(store.startPaletteOf("a"), "honey");
  assert.equal(store.startPaletteOf("b"), "standard");
  assert.equal(kept.get("palette"), "standard");
  // Whose it is has to outlive the change of account, which clears the rest.
  assert.ok(ACCOUNT_CHROME_KEYS.has("unsloth_palette_account"));
});

test("the picture waits for the colour of the account, and not for ever", async () => {
  let ready = false;
  store.setPaletteSettled(false);
  const waiting = store.whenPaletteSettled().then(() => {
    ready = true;
  });
  await new Promise((done) => setTimeout(done, 20));
  assert.equal(ready, false);
  store.setPaletteSettled(true);
  await waiting;
  await store.whenPaletteSettled();
  store.setPaletteSettled(false);
  const from = Date.now();
  await store.whenPaletteSettled();
  assert.ok(Date.now() - from < 4000);
});
