// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** An answer stopped in the middle of a tool said nothing: no line, no word on its half-made files. */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();

const { isContinuableContent, stoppedWhileWorking } = await import(
  "../src/features/chat/utils/continuation.ts"
);

const THREAD = readFileSync(
  new URL("../src/components/assistant-ui/thread.tsx", import.meta.url),
  "utf8",
);

test("a stopped answer that used tools cannot be resumed in place, and still says it stopped", () => {
  const content = [
    { type: "text", text: "I plot it." },
    { type: "tool-call", toolName: "terminal" },
  ];
  assert.equal(isContinuableContent(content), false);
  assert.equal(
    stoppedWhileWorking({ reason: "cancelled", running: false, usedTools: true }),
    true,
  );
});

test("not while it still runs, nor for an answer without tools or one cut by something else", () => {
  const stopped = { reason: "cancelled", running: false, usedTools: true } as const;
  assert.equal(stoppedWhileWorking({ ...stopped, running: true }), false);
  assert.equal(stoppedWhileWorking({ ...stopped, usedTools: false }), false);
  assert.equal(stoppedWhileWorking({ ...stopped, reason: "interrupted" }), false);
  assert.equal(stoppedWhileWorking({ ...stopped, reason: null }), false);
});

test("the line then offers no button that would drop the steps, and says how to go on", () => {
  const start = THREAD.indexOf("if (stoppedAtWork && !remedy && !resumable)");
  assert.ok(start > 0, "a stopped answer that used tools says nothing again");
  const line = THREAD.slice(start, THREAD.indexOf("\n  }\n", start));
  assert.match(line, /chatUi\.stopped"/);
  assert.match(line, /leftFiles \?/);
  assert.match(line, /chatUi\.stoppedWrite/);
  assert.doesNotMatch(line, /startContinuation|<Button/);
});
