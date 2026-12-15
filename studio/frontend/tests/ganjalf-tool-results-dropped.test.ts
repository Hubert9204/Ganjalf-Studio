// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf (QA B-023): a window too small for tool work says so in the thread.

import assert from "node:assert/strict";
import test from "node:test";
import {
  mergeContextTruncation,
  toolResultsDropped,
  toolResultsDroppedText,
} from "../src/features/chat/utils/context-truncation.ts";

import { readSrc } from "./helpers/kit.ts";

const DIVIDER = readSrc("components/assistant-ui/compaction-divider.tsx");

test("dropped tool results are counted across the fits of one tool loop", () => {
  const first = { dropped_messages: 4, fits: true, dropped_tool_results: 3, context_length: 32768 };
  const second = { dropped_messages: 6, fits: true, dropped_tool_results: 10, context_length: 32768 };
  assert.equal(toolResultsDropped(mergeContextTruncation(first, second)), 13);
  assert.equal(toolResultsDropped(mergeContextTruncation(first, { dropped_messages: 2, fits: true })), 3);
  assert.equal(toolResultsDropped({ dropped_messages: 2, fits: true }), 0);
  assert.equal(toolResultsDropped(undefined), 0);
});

test("the notice names the count, the window and the setting to change", () => {
  const text = toolResultsDroppedText({
    dropped_messages: 20,
    fits: true,
    dropped_tool_results: 13,
    context_length: 32768,
  });
  assert.match(text, /13 tool results were dropped/);
  assert.match(text, /32k-token context is too small/);
  assert.match(text, /Context Length/);
  assert.match(
    toolResultsDroppedText({ dropped_messages: 1, fits: true, dropped_tool_results: 1 }),
    /1 tool result was dropped/,
  );
});

test("the divider shows the notice in the thread, not only on hover", () => {
  assert.match(DIVIDER, /data-testid="tool-results-dropped-notice"/);
  assert.match(DIVIDER, /toolResultsDroppedText\(truncation\)/);
  assert.match(DIVIDER, /if \(!lostToolResults\) return divider;/);
});
