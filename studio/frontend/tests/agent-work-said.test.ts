// SPDX-License-Identifier: AGPL-3.0-only
// The plans, steps and jobs that Ganjalf names in English are said in the app's language.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as strings from "../src/features/agent-work/said.ts";

const at = (path: string) => fileURLToPath(new URL(path, import.meta.url));
const source = readFileSync(at("../src/features/agent-work/said.ts"), "utf8");
type T = Parameters<typeof strings.saidGoal>[1];
const t = ((key: string, values: Record<string, string> = {}) => [key.split(".").at(-1), ...Object.values(values)].join("|")) as unknown as T;

test("a goal of Ganjalf's own is translated, anybody else's is not", () => {
  assert.equal(strings.saidGoal("The film's pictures, cuts and voice-over", t), "filmWork");
  assert.equal(strings.saidGoal("Fixes from quality control, round 2", t), "filmFixes|2");
  assert.equal(strings.saidGoal("vorrei un gioco", t), "vorrei un gioco");
  assert.equal(strings.saidGoal("constructor", t), "constructor");
});

test("every goal known to the page is one the backend writes", () => {
  const director = readFileSync(at("../../backend/core/creative/pipeline/director.py"), "utf8");
  const review = readFileSync(at("../../backend/core/games/review.py"), "utf8");
  for (const goal of source.matchAll(/^ {2}"([^"]+)": "agentWork/gm)) {
    assert.ok(director.includes(goal[1]) || review.includes(goal[1]), goal[1]);
  }
});

test("jobs and steps", () => {
  assert.equal(strings.saidJob("image for Dolce Nina", t), "image|Dolce Nina");
  assert.equal(strings.saidJob("FilmCraft export", t), "FilmCraft export");
  assert.equal(strings.saidStep("waiting for the GPU: voice for Dolce Nina", t), "waitingGpu|voice|Dolce Nina");
  assert.equal(strings.saidStep("read_file", t), "read_file");
  assert.equal(strings.waitsForGpu("waiting for the GPU: x"), true);
  assert.equal(strings.waitsForGpu("thinking"), false);
});
