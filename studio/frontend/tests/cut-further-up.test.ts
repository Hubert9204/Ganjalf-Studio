// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A program cut in the middle said so only while it was the last answer: with messages waiting in the queue the
 *  chat went on, and what was left looked whole. */

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();

const { cutBeforeItsEnd } = await import("../src/features/chat/utils/continuation.ts");

const cut = (reason: string) => cutBeforeItsEnd({ custom: { incomplete: { reason } } });

test("an answer further up that was cut keeps its word about it", () => {
  for (const reason of ["looped", "length", "context_window", "empty"]) {
    assert.equal(cut(reason), reason);
  }
});

test("one that is whole, that its reader stopped or that only may have ended early says nothing", () => {
  for (const reason of ["cancelled", "quote_cut", "interrupted", "something"]) {
    assert.equal(cut(reason), null);
  }
  assert.equal(cutBeforeItsEnd({}), null);
  assert.equal(cutBeforeItsEnd(undefined), null);
});

test("the line has no button: only the newest answer can go on in place", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  const bar = thread.slice(
    thread.indexOf("const ContinueMessageBar: FC"),
    thread.indexOf("const ContinueMessageBarForLastMessage: FC"),
  );
  assert.match(bar, /message\.isLast \? "last" : cutBeforeItsEnd\(message\.metadata\)/);
  assert.match(bar, /INCOMPLETE_LABEL_KEYS\[place\]/);
  assert.doesNotMatch(bar, /<Button/);
});
