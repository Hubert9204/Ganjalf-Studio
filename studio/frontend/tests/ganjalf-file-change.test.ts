// SPDX-License-Identifier: AGPL-3.0-only

// What is approved is read as text, not as JSON; and nothing of the call is left out of it.

import assert from "node:assert/strict";
import { test } from "node:test";

import { readFileChange } from "../src/lib/file-change.ts";

const read = (args: unknown) => readFileChange(JSON.stringify(args));

test("a new file is its text", () => {
  assert.deepEqual(read({ path: "nota.md", content: "uno\ndue" }), {
    path: "nota.md",
    parts: [{ removed: null, added: "uno\ndue", everywhere: false }],
  });
});

test("replacements say what goes and what comes, and which are made everywhere", () => {
  assert.deepEqual(read({ path: "a.py", old_string: "x = 1", new_string: "x = 2" })?.parts, [
    { removed: "x = 1", added: "x = 2", everywhere: false },
  ]);
  assert.deepEqual(
    read({
      path: "a.py",
      edits: [
        { old_string: "x", new_string: "y", replace_all: true },
        { old_string: "riga\n", new_string: "" },
      ],
    })?.parts,
    [
      { removed: "x", added: "y", everywhere: true },
      { removed: "riga\n", added: "", everywhere: false },
    ],
  );
});

test("a call with anything more or anything odd is shown as it was sent", () => {
  for (const args of [
    { path: "a", content: "x", mode: "append" },
    { path: "a", content: "x", edits: [{ old_string: "a", new_string: "b" }] },
    { path: "a", edits: [{ old_string: "a", new_string: "b", count: 2 }] },
    { path: "a", edits: [{ old_string: "a" }] },
    { path: "a", edits: [{ old_string: "a", new_string: "b", replace_all: "true" }] },
    { path: "a", edits: [] },
    { path: "a", old_string: "a" },
    { path: "a" },
    { content: "x" },
    ["a"],
  ]) {
    assert.equal(read(args), null, JSON.stringify(args));
  }
  assert.equal(readFileChange('{"path":"a","content":"half'), null);
  assert.equal(readFileChange(undefined), null);
});
