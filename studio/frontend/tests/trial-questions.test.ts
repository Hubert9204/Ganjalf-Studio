// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import { test } from "node:test";
import { trialQuestions } from "../src/features/rag/lib/trial-questions.ts";

test("one question for each line, with its translation after a bar", () => {
  assert.deepEqual(trialQuestions(" Che cos'è? | What is it? \n\n  Solo una\n | only this\nA|B | C | D\n"), [
    { query: "Che cos'è?", translation: "What is it?" },
    { query: "Solo una" },
    { query: "A|B", translation: "C | D" },
  ]);
  assert.deepEqual(trialQuestions("\n  \n"), []);
});
