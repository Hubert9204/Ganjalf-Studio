// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf (QA O-021): a reply cut by a backend restart is saved once the backend is back.

import assert from "node:assert/strict";
import test from "node:test";

import {
  RUN_END_SAVE_RETRY_DELAYS_MS,
  saveUntilStored,
} from "../src/features/chat/utils/run-checkpoint-scheduler.ts";
import { readSrc } from "./helpers/kit.ts";

const RUNTIME = readSrc("features/chat/runtime-provider.tsx");

test("the last save is tried again until the server takes it", async () => {
  let calls = 0;
  const slept: number[] = [];
  const ok = await saveUntilStored(
    async () => {
      calls += 1;
      if (calls < 4) throw new Error("Failed to fetch");
    },
    { delaysMs: [1, 2, 3, 4], sleep: async (ms) => void slept.push(ms) },
  );
  assert.equal(ok, true);
  assert.equal(calls, 4);
  assert.deepEqual(slept, [1, 2, 3]);
});

test("it gives up after the last delay and reports the error once", async () => {
  const reported: unknown[] = [];
  let calls = 0;
  const ok = await saveUntilStored(
    async () => {
      calls += 1;
      throw new Error(`down ${calls}`);
    },
    { delaysMs: [1, 1], sleep: async () => {}, onGiveUp: (error) => reported.push(error) },
  );
  assert.equal(ok, false);
  assert.equal(calls, 3);
  assert.equal(reported.length, 1);
  assert.match(String(reported[0]), /down 3/);
});

test("about two minutes in all, and the run's end uses it", () => {
  const total = RUN_END_SAVE_RETRY_DELAYS_MS.reduce((a, b) => a + b, 0);
  assert.ok(total >= 90_000 && total <= 180_000, String(total));
  assert.match(RUNTIME, /useAuiEvent\("thread\.runEnd"[\s\S]{0,200}saveRunEnd\(threadId\)/);
  assert.match(RUNTIME, /const saveRunEnd = useCallback\([\s\S]{0,120}saveUntilStored\(/);
});
