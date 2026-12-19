// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import { stripLegacyStreamMetadata } from "../src/features/chat/utils/remote-live-stream.ts";

test("a fresh heartbeat cannot claim liveness after F5", () => {
  const clean = stripLegacyStreamMetadata({ incomplete: { reason: "interrupted" }, streamHeartbeatAt: Date.now() });
  assert.deepEqual(clean, { incomplete: { reason: "interrupted" } });
});

test("old view markers recover the interruption and cannot suppress retry", () => {
  assert.deepEqual(stripLegacyStreamMetadata({ liveElsewhere: true, streamHeartbeatAt: Date.now(), extra: 1 }),
    { incomplete: { reason: "interrupted" }, extra: 1 });
});

test("ordinary metadata and durable run IDs are preserved", () => {
  const custom = { generationRunId: "run", generationStatus: "running" };
  assert.equal(stripLegacyStreamMetadata(custom), custom);
  assert.deepEqual(stripLegacyStreamMetadata({ ...custom, liveElsewhere: true }), custom);
});
