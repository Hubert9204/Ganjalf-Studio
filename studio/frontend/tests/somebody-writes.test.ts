// SPDX-License-Identifier: AGPL-3.0-only
// The server is told that a message is being written, once and then now and again, and never at every letter.
import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("the first letter tells the server, and the next ones not before a while", () => {
  const sent: string[] = [];
  const { somebodyWrites } = loadWithStubs<{ somebodyWrites: (now: number) => void }>(
    new URL("../src/features/rag/lib/somebody-writes.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (path: string, init: { method: string }) => {
          sent.push(`${init.method} ${path}`);
          throw new Error("the server is away: nobody is told");
        },
      },
    },
  );
  for (const now of [5, 100, 14_000, 15_006, 15_100]) somebodyWrites(now);
  assert.deepEqual(sent, ["POST /api/rag/writing", "POST /api/rag/writing"]);
});

test("the message box says so while it is written in", () => {
  assert.match(readSrc("components/assistant-ui/thread.tsx"), /onInputCapture=\{\(event\) => \{[^}]*somebodyWrites\(\);/);
});
