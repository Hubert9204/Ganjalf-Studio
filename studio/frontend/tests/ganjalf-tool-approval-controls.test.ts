// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: every tool card that can wait for an approval shows the controls to give it (QA B-026).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

const THREAD = fileURLToPath(
  new URL("../src/components/assistant-ui/thread.tsx", import.meta.url),
);

// Cards that never wait on the permission prompt: they answer the user or show the plan.
const WITHOUT_CONTROLS = new Set(["todo_write", "exit_plan_mode", "ask_user"]);

function byNameEntries(source: string): Array<[string, string]> {
  const start = source.indexOf("by_name: {");
  assert.ok(start >= 0, "the tool card map was not found in thread.tsx");
  const end = source.indexOf("},", start);
  const block = source.slice(start, end);
  return [...block.matchAll(/^\s+(\w+):\s*([^,\n]+),/gm)].map((match) => [
    match[1],
    match[2].trim(),
  ]);
}

test("the read tools have approval controls", () => {
  const entries = new Map(byNameEntries(readFileSync(THREAD, "utf8")));
  for (const tool of [
    "read_file",
    "grep",
    "glob",
    "terminal_output",
    "terminal_kill",
  ]) {
    const card = entries.get(tool);
    assert.ok(card, `${tool} has no card`);
    assert.match(
      card,
      /Confirmable|withToolConfirmation/,
      `${tool} has no approval controls`,
    );
  }
});

test("no tool card that can be asked about is left without controls", () => {
  const source = readFileSync(THREAD, "utf8");
  const missing = byNameEntries(source)
    .filter(([tool]) => !WITHOUT_CONTROLS.has(tool))
    .filter(([, card]) => !/Confirmable|withToolConfirmation/.test(card))
    .map(([tool]) => tool);
  assert.deepEqual(missing, []);
});

test("a picture and a video say what is asked, and are not drawn as being made while they wait", () => {
  // Seen live: "Allow" and "Deny" under an empty picture that moved, and not a word on what it was.
  const controls = readFileSync(THREAD.replace("thread.tsx", "tool-confirmation-controls.tsx"), "utf8");
  for (const [tool, key] of [["generate_image", "makePicture"], ["generate_video", "makeVideo"]])
    assert.match(controls, new RegExp(`${tool}: "chatRag\\.${key}"`));
  assert.match(controls, /\{wanted\.trim\(\)\}/);
  assert.match(controls, /chatRag\.makeNote/);
  const cards = readFileSync(THREAD.replace("thread.tsx", "tool-ui-image-generation.tsx"), "utf8");
  const placeholders = [...cards.matchAll(/^ {2}if \([^\n]*\) \{\n([^\n]*)\n {4}return \(\n[^\n]*\n\s*<GeneratedImagePlaceholder/gm)];
  assert.equal(placeholders.length, 2);
  for (const [, first] of placeholders) assert.match(first, /if \(awaitsAnswer\) return null;/);
});
