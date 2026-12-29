// SPDX-License-Identifier: AGPL-3.0-only

// A hook called after an early return passes the type check and every source test, and takes the page down the
// first time the component goes from nothing to something: a list of sources did, while an answer streamed.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));

function misplacedHooks(target: string): string[] {
  const run = spawnSync(
    process.execPath,
    [
      join(root, "node_modules/@biomejs/biome/bin/biome"),
      "lint",
      "--only=correctness/useHookAtTopLevel",
      "--max-diagnostics=100",
      target,
    ],
    { cwd: root, encoding: "utf8", maxBuffer: 1 << 26 },
  );
  const said = `${run.stdout}${run.stderr}`;
  assert.match(said, /Checked \d+ file/, run.error?.message ?? said);
  return said.split("\n").filter((line) => line.includes("lint/correctness/useHookAtTopLevel"));
}

test("no hook is called after an early return or inside a condition", () => {
  assert.deepEqual(misplacedHooks("src"), []);
});

test("one that is would be found", () => {
  const folder = mkdtempSync(join(tmpdir(), "hooks-"));
  try {
    const file = join(folder, "late.tsx");
    writeFileSync(
      file,
      'import { useState } from "react";\nexport function Late({ n }: { n: number }) {\n  if (n === 0) return null;\n  const [a] = useState(n);\n  return a;\n}\n',
    );
    assert.equal(misplacedHooks(file).length, 1);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});
