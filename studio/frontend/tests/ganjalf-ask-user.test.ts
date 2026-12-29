// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the ask_user card (AskUserQuestion): options parsed leniently, one click answers.
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  askAnswerText,
  askOptions,
  endsOnQuestion,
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

test("a chat that stops on a question says so, until something follows it", () => {
  const user = { role: "user", content: [{ type: "text", text: "plan me a trip" }] };
  const ask = (args: unknown, status = "complete") => ({
    role: "assistant",
    status: { type: status },
    content: [
      { type: "reasoning", text: "which season?" },
      { type: "tool-call", toolName: "ask_user", args },
      { type: "text", text: "I wait for your choice." },
    ],
  });
  const question = { question: "In which season?", options: ["Summer", "Winter"] };
  assert.equal(endsOnQuestion([user, ask(question)]), true);
  assert.equal(endsOnQuestion([user, ask({ ...question, options: '["Summer","Winter"]' })]), true);
  assert.equal(endsOnQuestion([user, ask(question), user]), false);
  assert.equal(endsOnQuestion([user, ask(question, "running")]), false);
  // A card that shows nothing to press cannot be answered, so nothing waits for it.
  assert.equal(endsOnQuestion([user, ask({ question: "", options: ["a"] })]), false);
  assert.equal(endsOnQuestion([user, ask({ question: "Which?", options: [] })]), false);
  assert.equal(endsOnQuestion([]), false);
  assert.equal(endsOnQuestion([user]), false);
});

test("the queue waits for the answer, puts a typed one first and can be told to go on", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  const dispatch = thread.slice(thread.indexOf("async function dispatchQueuedPrompt("));
  const held = dispatch.indexOf("!item.passesQuestion && item.target.asksTheUser()");
  assert.ok(held > 0 && held < dispatch.indexOf("appendQueuedPrompt(run, item);"));
  assert.match(thread, /if \(existingRun\.waitsForAnswer\) \{[\s\S]{0,200}splice\(existingRun\.index, 0, \.\.\.newItems\)/);
  assert.match(thread, /if \(run\.waitsForAnswer && next\) \{\s*next\.passesQuestion = true;/);
});

test("a question stays open, and out of a folded group, until it has an answer", () => {
  const card = readSrc("components/assistant-ui/tool-ui-ask.tsx");
  assert.match(card, /const unanswered = isLast && !sent && status\?\.type === "complete";/);
  assert.match(card, /<ToolFallbackRoot defaultOpen awaitingApproval=\{unanswered\}>/);
  const root = readSrc("components/assistant-ui/tool-fallback.tsx");
  assert.match(root, /const isOpen =\s*awaitingApproval \|\|/);
});
