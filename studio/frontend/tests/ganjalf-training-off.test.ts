// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the training UI is gone; /api/health always reports training_enabled=false.
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { test } from "node:test";

import { readSrc } from "./helpers/kit.ts";

const SRC = new URL("../src/", import.meta.url);

test("the platform store reads training_enabled; until a backend answers it is unknown", () => {
  const env = readSrc("config/env.ts");
  assert.match(env, /trainingEnabled: null,/);
  assert.match(env, /data\.training_enabled === undefined\s*\?\s*previous\.trainingEnabled\s*:\s*data\.training_enabled === true/);
});

test("the Train, Data Recipes and image training sources are gone", () => {
  for (const path of [
    "features/studio",
    "features/training",
    "features/recipe-studio",
    "features/data-recipes",
    "features/dataset-picker",
    "features/train-model-picker",
    "features/images/train",
    "app/routes/studio.tsx",
    "app/routes/data-recipes.tsx",
    "app/training-guard.ts",
  ]) {
    assert.equal(existsSync(new URL(path, SRC)), false, path);
  }
  const router = readSrc("app/router.tsx");
  assert.doesNotMatch(router, /routes\/studio"|routes\/data-recipes/);
});

test("Train and Data Recipes never show in the sidebar, Images has no Train mode", () => {
  const sidebar = readSrc("components/app-sidebar.tsx");
  assert.match(sidebar, /TRAINING_NAV_IDS: ReadonlySet<SidebarNavItemId> = new Set\(\["train", "recipes"\]\)/);
  assert.match(sidebar, /storedSidebarNav\.filter\(\(item\) => !TRAINING_NAV_IDS\.has\(item\.id\)\)/);
  assert.match(readSrc("features/settings/components/sidebar-nav-customizer.tsx"), /\.\.\.hiddenNav,/);
  assert.doesNotMatch(readSrc("features/images/images-page.tsx"), /pageMode/);
});

test("Export converts local or Hugging Face models to GGUF when training is off", () => {
  const page = readSrc("features/export/export-page.tsx");
  assert.match(page, /trainingEnabled \? SOURCE_TAB_OPTIONS : MODEL_SOURCE_TAB_OPTIONS/);
  assert.match(page, /\["merged", "lora", \.\.\.diffusionDisabledMethods\]/);
});
