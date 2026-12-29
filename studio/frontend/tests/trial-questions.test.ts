// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import { test } from "node:test";
import { expectedPlaces, quantile, trialQuestions } from "../src/features/rag/lib/trial-questions.ts";

test("one question for each line, with its translation after a bar", () => {
  assert.deepEqual(trialQuestions(" Che cos'è? | What is it? \n\n  Solo una\n | only this\nA|B | C | D\n"), [
    { query: "Che cos'è?", translation: "What is it?" },
    { query: "Solo una" },
    { query: "A|B", translation: "C | D" },
  ]);
  assert.deepEqual(trialQuestions("\n  \n"), []);
});

test("the page expected comes after an arrow", () => {
  assert.deepEqual(trialQuestions("a => b? | c => Course/Lesson 7.pdf p. 12\nx => notes.md\nno=>arrow"), [
    { query: "a => b?", translation: "c", expected: { filename: "Course/Lesson 7.pdf", page: 12 } },
    { query: "x", expected: { filename: "notes.md", page: null } },
    { query: "no=>arrow" },
  ]);
});

test("its place now, and the best it had", () => {
  const results = [
    { filename: "a", page: 1, placeBefore: 9 },
    { filename: "a", page: 2, placeBefore: 4 },
    { filename: "a", page: 2, placeBefore: 3 },
  ];
  assert.deepEqual(expectedPlaces({ filename: "a", page: 2 }, results), { now: 2, before: 3 });
  assert.deepEqual(expectedPlaces({ filename: "a", page: null }, results), { now: 1, before: 3 });
  assert.deepEqual(expectedPlaces({ filename: "b", page: 2 }, results), { now: null, before: null });
  assert.deepEqual(expectedPlaces({ filename: "a", page: 1 }, [{ filename: "a", page: 1 }]), { now: 1, before: 1 });
});

test("a file in a folder is known by its own name, and not by the end of another's", () => {
  const results = [
    { filename: "Course/My notes.pdf", page: 3 },
    { filename: "Course/notes.pdf", page: 3 },
  ];
  assert.equal(expectedPlaces({ filename: "notes.pdf", page: 3 }, results).now, 2);
  assert.equal(expectedPlaces({ filename: "Course/notes.pdf", page: 3 }, results).now, 2);
  assert.equal(expectedPlaces({ filename: "Other/notes.pdf", page: 3 }, results).now, null);
});

test("half of the searches, and all but the slowest", () => {
  const times = [5, 1, 2, 3, 4, 6, 7, 8, 9, 10];
  assert.equal(quantile(times, 0.5), 6);
  assert.equal(quantile(times, 0.95), 10);
  assert.equal(quantile([], 0.5), 0);
});
