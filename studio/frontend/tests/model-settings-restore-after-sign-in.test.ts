// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Signing in as another account clears this browser's per-model settings. The quick picker reads only
// the browser, so a model saved at 128000 tokens loaded on Auto (8192) until Run settings was opened.

import assert from "node:assert/strict";
import test from "node:test";

import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
const { store } = installLocalStorageFake();

const { DEFAULT_PER_MODEL_CONFIG, deletePerModelConfig, resolveInitialConfig, savePerModelConfig } =
  await import("../src/features/model-picker/model-config/per-model-config.ts");
const { afterModelSettingsRestored, restoreModelSettings } = await import(
  "../src/features/model-picker/api/migrate-model-overrides.ts"
);
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");

const MODEL = "unsloth/Qwen4-35B-A3B-GGUF";
const VARIANT = "UD-Q6_K_XL";

function serve(overrides: Record<string, unknown>, before?: () => void): void {
  setAuthFetchHandler(async () => {
    before?.();
    return new Response(JSON.stringify({ overrides }), { status: 200 });
  });
}

test("a browser with no settings gets the account's back from the server", async () => {
  store.clear();
  // The server keeps keys lowercased.
  serve({
    [`${MODEL}:${VARIANT}`.toLowerCase()]: {
      custom_context_length: 128000,
      kv_cache_dtype: "q8_0",
      n_parallel: 2,
    },
  });
  assert.equal(resolveInitialConfig(MODEL, VARIANT).remembered, false);

  await restoreModelSettings();

  const { remembered, config } = resolveInitialConfig(MODEL, VARIANT);
  assert.equal(remembered, true);
  assert.equal(config.customContextLength, 128000);
  assert.equal(config.kvCacheDtype, "q8_0");
  assert.equal(config.nParallel, 2);
});

test("settings this browser already has are left alone", async () => {
  store.clear();
  savePerModelConfig(MODEL, VARIANT, {
    ...DEFAULT_PER_MODEL_CONFIG,
    customContextLength: 32000,
  });
  serve({ [`${MODEL}:${VARIANT}`]: { custom_context_length: 128000 } });

  await restoreModelSettings();

  assert.equal(
    resolveInitialConfig(MODEL, VARIANT).config.customContextLength,
    32000,
  );
});

test("settings forgotten while the server was answering do not come back", async () => {
  store.clear();
  savePerModelConfig(MODEL, VARIANT, {
    ...DEFAULT_PER_MODEL_CONFIG,
    customContextLength: 32000,
  });
  serve({ [`${MODEL}:${VARIANT}`]: { custom_context_length: 32000 } }, () =>
    deletePerModelConfig(MODEL, VARIANT),
  );

  await restoreModelSettings();

  assert.equal(resolveInitialConfig(MODEL, VARIANT).remembered, false);
});

test("a pick made during the restore waits for it", async () => {
  store.clear();
  serve({ [`${MODEL}:${VARIANT}`]: { custom_context_length: 128000 } });
  const restored = restoreModelSettings();
  let picked: number | null | undefined;
  afterModelSettingsRestored(() => {
    picked = resolveInitialConfig(MODEL, VARIANT).config.customContextLength;
  });
  assert.equal(picked, undefined);
  await restored;
  await Promise.resolve();
  assert.equal(picked, 128000);
});

test("an unreachable server never blocks a pick", async () => {
  store.clear();
  setAuthFetchHandler(async () => {
    throw new Error("offline");
  });
  await restoreModelSettings();
  let picked = false;
  afterModelSettingsRestored(() => {
    picked = true;
  });
  assert.equal(picked, true);
});
