// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the ask_user card (AskUserQuestion): options parsed leniently, one click answers.
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  askAnswerText,
  askOptions,
} from "../src/components/assistant-ui/ask-user-options.ts";
import { readSrc } from "./helpers/kit.ts";

test("options come as objects, strings or a JSON string, at most four and no repeats", () => {
  assert.deepEqual(askOptions([{ label: "Rust", description: "fast" }, "Go", "Go", { label: " " }]), [
    { label: "Rust", description: "fast" },
    { label: "Go", description: undefined },
  ]);
  assert.deepEqual(askOptions('["a","b"]').map((o) => o.label), ["a", "b"]);
  assert.equal(askOptions(["a", "b", "c", "d", "e"]).length, 4);
  assert.deepEqual(askOptions("not json"), []);
  assert.deepEqual(askOptions(null), []);
});

test("several picks are sent in the order the model listed them", () => {
  const options = askOptions(["Tests", "Docs", "Lint"]);
  assert.equal(askAnswerText(options, new Set(["Lint", "Tests"])), "Tests, Lint");
});

test("the card is registered for ask_user and answers only the latest, idle turn", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /ask_user: AskUserToolUI,/);
  const card = readSrc("components/assistant-ui/tool-ui-ask.tsx");
  assert.match(card, /message\.isLast && !thread\.isRunning/);
  assert.match(card, /aui\.thread\(\)\.append\(/);
});
