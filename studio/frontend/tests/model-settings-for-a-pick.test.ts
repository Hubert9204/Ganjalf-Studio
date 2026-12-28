// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Signing in as another account clears this browser's per-model settings, and a guest may never have saved
// any. The quick picker read only the browser, so a model saved at 128000 tokens loaded on Auto, at 8192.

import assert from "node:assert/strict";
import test from "node:test";

import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
const { store } = installLocalStorageFake();

const { DEFAULT_PER_MODEL_CONFIG, resolveInitialConfig, savePerModelConfig } = await import(
  "../src/features/model-picker/model-config/per-model-config.ts"
);
const { settingsForPick } = await import(
  "../src/features/model-picker/api/settings-for-pick.ts"
);
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");

const PICK = {
  id: "unsloth/Qwen4-35B-A3B-GGUF",
  ggufVariant: "UD-Q6_K_XL",
  isGguf: true,
};

let asked: string[] = [];
function serve(resolved: Record<string, unknown> | null): void {
  asked = [];
  setAuthFetchHandler(async (url: unknown) => {
    asked.push(String(url));
    return new Response(JSON.stringify({ overrides: {}, resolved }), { status: 200 });
  });
}

test("with nothing in the browser, the server's settings are used", async () => {
  store.clear();
  // What the server resolves: the account's own row, or the owner's for a guest without one.
  serve({ custom_context_length: 128000, kv_cache_dtype: "q8_0", n_parallel: 2 });
  const config = await settingsForPick(PICK);
  assert.equal(config?.customContextLength, 128000);
  assert.equal(config?.kvCacheDtype, "q8_0");
  assert.equal(config?.nParallel, 2);
  assert.match(asked[0], /gguf_variant=UD-Q6_K_XL/);
  // Not kept as this account's own: it may be the owner's, who can change it.
  assert.equal(resolveInitialConfig(PICK.id, PICK.ggufVariant).remembered, false);
});

test("the browser's own settings win, and nothing is asked", async () => {
  store.clear();
  savePerModelConfig(PICK.id, PICK.ggufVariant, {
    ...DEFAULT_PER_MODEL_CONFIG,
    customContextLength: 32000,
  });
  serve({ custom_context_length: 128000 });
  assert.equal((await settingsForPick(PICK))?.customContextLength, 32000);
  assert.deepEqual(asked, []);
});

test("nothing saved anywhere stays on Auto", async () => {
  store.clear();
  serve(null);
  assert.equal(await settingsForPick(PICK), null);
});

test("a server that fails or never answers does not stop the pick", async () => {
  store.clear();
  setAuthFetchHandler(async () => {
    throw new Error("offline");
  });
  assert.equal(await settingsForPick(PICK), null);
  setAuthFetchHandler(() => new Promise(() => {}));
  assert.equal(await settingsForPick(PICK, 20), null);
});
