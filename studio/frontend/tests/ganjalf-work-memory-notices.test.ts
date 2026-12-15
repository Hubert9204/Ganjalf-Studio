// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: QA O-014 (interrupted plans in the Interrotte box) and O-008 (conflicting memory entries).

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const WORK = readSrc("features/agent-work/work-page.tsx");
const MEMORY = readSrc("features/agent-work/memory-view.tsx");
const EN = readSrc("i18n/locales/en.ts");

test("the Interrotte box lists interrupted plans, not only interrupted steps", () => {
  assert.match(WORK, /run\.status === "interrupted"/);
  assert.match(WORK, /steps\.length \+ interruptedPlans\(runs\)\.length > 0/);
  assert.match(WORK, /interruptedPlans\(runs\)\.map\(\(run\) => \(\s*<InterruptedPlan/);
});

test("an entry that may contradict another confirmed one says so", () => {
  assert.match(MEMORY, /fact\.conflictsWith\?\.includes\(other\.id\)/);
  assert.match(MEMORY, /t\("agentWork\.memory\.conflict", \{ text: other\.text \}\)/);
  assert.match(EN, /conflict: "May contradict another confirmed entry: “\{text\}”/);
});
