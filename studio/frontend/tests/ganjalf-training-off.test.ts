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

test("Train and Data Recipes are gone from the sidebar ids, shortcuts and menus", async () => {
  const { SIDEBAR_NAV_ITEM_IDS, sanitizeCustomization } = await import(
    "../src/features/settings/stores/appearance-custom-store.ts"
  );
  assert.equal((SIDEBAR_NAV_ITEM_IDS as readonly string[]).includes("train"), false);
  assert.equal((SIDEBAR_NAV_ITEM_IDS as readonly string[]).includes("recipes"), false);
  // A layout saved before the removal loses the rows on load, and keeps everything else.
  const saved = sanitizeCustomization({
    sidebarNav: [
      { id: "train", pinned: true },
      { id: "hub", pinned: true },
      { id: "recipes", pinned: true },
    ],
  });
  assert.deepEqual(
    saved.sidebarNav
      .map((item): string => item.id)
      .filter((id) => id === "train" || id === "recipes"),
    [],
  );
  assert.equal(saved.sidebarNav[0].id, "hub");
  assert.doesNotMatch(readSrc("features/settings/lib/keyboard-shortcuts.ts"), /switchToTrain|switchToRecipes/);
  assert.doesNotMatch(readSrc("app/app-menu-chords.ts"), /go-train|go-recipes/);
  assert.doesNotMatch(readSrc("app/routes/__root.tsx"), /"\/studio|"\/data-recipes/);
  assert.doesNotMatch(readSrc("features/images/stores/image-workflow-store.ts"), /pageMode/);
});

test("Export converts local or Hugging Face models to GGUF when training is off", () => {
  const page = readSrc("features/export/export-page.tsx");
  assert.match(page, /trainingEnabled \? SOURCE_TAB_OPTIONS : MODEL_SOURCE_TAB_OPTIONS/);
  assert.match(page, /\["merged", "lora", \.\.\.diffusionDisabledMethods\]/);
});
