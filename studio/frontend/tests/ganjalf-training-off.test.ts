// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: training is off unless /api/health reports training_enabled (GANJALF_TRAINING=1).
import assert from "node:assert/strict";
import { test } from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("the platform store reads training_enabled; until a backend answers it is unknown", () => {
  const env = readSrc("config/env.ts");
  assert.match(env, /trainingEnabled: null,/);
  assert.match(env, /data\.training_enabled === undefined\s*\?\s*previous\.trainingEnabled\s*:\s*data\.training_enabled === true/);
});

test("the training pages send the user to the chat when training is off", () => {
  const guard = readSrc("app/training-guard.ts");
  assert.match(guard, /if \(usePlatformStore\.getState\(\)\.trainingEnabled === false\) throw redirect\(\{ to: "\/chat" \}\)/);
  for (const route of ["app/routes/studio.tsx", "app/routes/data-recipes.tsx", "app/routes/data-recipes.$recipeId.tsx"]) {
    assert.match(readSrc(route), /beforeLoad: \(\) => requireTraining\(\),/, route);
  }
});

test("Train and Data Recipes leave the sidebar and its customizer, Images keeps only Create", () => {
  assert.match(readSrc("components/app-sidebar.tsx"), /TRAINING_NAV_IDS: ReadonlySet<SidebarNavItemId> = new Set\(\["train", "recipes"\]\)/);
  assert.match(readSrc("features/settings/components/sidebar-nav-customizer.tsx"), /\.\.\.hiddenNav,/);
  assert.match(readSrc("features/images/images-page.tsx"), /const pageMode: typeof storedPageMode = trainingEnabled \? storedPageMode : "create";/);
});

test("Export converts local or Hugging Face models to GGUF when training is off", () => {
  const page = readSrc("features/export/export-page.tsx");
  assert.match(page, /trainingEnabled \? SOURCE_TAB_OPTIONS : MODEL_SOURCE_TAB_OPTIONS/);
  assert.match(page, /\["merged", "lora", \.\.\.diffusionDisabledMethods\]/);
});
