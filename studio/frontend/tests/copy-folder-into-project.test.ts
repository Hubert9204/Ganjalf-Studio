// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { type WorkingFile, copyAll, workingFolder } from "../src/lib/working-folder-files.ts";

const picked = (...paths: string[]): File[] =>
  paths.map((path) => ({ name: path.split("/").pop(), webkitRelativePath: path }) as File);
const at = (paths: string[]): WorkingFile[] => paths.map((path) => ({ path, file: {} as File }));
const failure = (status?: number) => Object.assign(new Error(`no ${status}`), { status });
const wait = async () => {};

test("every file keeps its place, whatever its kind, and empty ones too", () => {
  const sent = ["sito/index.html", "sito/src/lib/__init__.py", "sito/.gitignore", "sito/Makefile"];
  const folder = workingFolder(picked(...sent), false);
  assert.equal(folder.name, "sito");
  assert.deepEqual(
    folder.files.map((one) => one.path),
    ["index.html", "src/lib/__init__.py", ".gitignore", "Makefile"],
  );
  // Into a project that has files already, under its own name.
  assert.deepEqual(
    workingFolder(picked(...sent), true).files.map((one) => one.path),
    sent,
  );
});

test("what a command makes again and Git's own files are left out, and counted", () => {
  const folder = workingFolder(
    picked(
      "a/.git/hooks/pre-commit",
      "a/node_modules/x/index.js",
      "a/src/__pycache__/m.pyc",
      "a/.DS_Store",
      "a/src/m.py",
      "a/venv.md",
    ),
    false,
  );
  assert.deepEqual(folder.files.map((one) => one.path), ["src/m.py", "venv.md"]);
  assert.equal(folder.leftOut, 4);
  // The folder itself can have such a name: it was chosen.
  assert.deepEqual(workingFolder(picked("venv/a.txt"), false).files.map((one) => one.path), ["a.txt"]);
});

test("the same names as the program for devices leaves out", () => {
  const python = readFileSync(
    new URL("../../backend/core/devices/ganjalf_device.py", import.meta.url),
    "utf8",
  );
  const listed = (from: string, to: string) =>
    [...python.slice(python.indexOf(from), python.indexOf(to)).matchAll(/"([^"]+)"/g)].flatMap((one) =>
      one[1].trim().toLowerCase().split(/\s+/),
    );
  const folders = listed("SKIP_DIRS = ", "# Ganjalf's own marks");
  assert.ok(folders.length > 15);
  for (const name of folders) {
    assert.equal(workingFolder(picked(`a/${name}/b`), false).leftOut, 1, name);
  }
  // The marks too: the one of another project would take the place of this one's.
  const files = listed("OWN_MARKS = ", "_WINDOWS_NAMES = ");
  assert.ok(files.length === 5 && files.includes(".unsloth_sandbox"));
  for (const name of files) {
    assert.equal(workingFolder(picked(`a/${name}`, "a/kept.txt"), false).leftOut, 1, name);
  }
});

test("in a project that had files, one found there after a dropped line is said to be there", async () => {
  let turn = 0;
  const result = await copyAll(
    at(["a"]),
    async () => {
      turn += 1;
      throw failure(turn === 1 ? undefined : 409);
    },
    { wait },
  );
  assert.deepEqual([result.copied, result.there.length], [0, 1]);
});

test("a line that drops is tried again, and a file that had arrived is not a file that was there", async () => {
  const turns = new Map<string, number>();
  const result = await copyAll(
    at(["ok", "drops", "arrived", "there", "refused", "never"]),
    async ({ path }) => {
      const turn = (turns.get(path) ?? 0) + 1;
      turns.set(path, turn);
      if (path === "drops" && turn < 3) throw failure(turn === 1 ? undefined : 502);
      if (path === "arrived") throw failure(turn === 1 ? undefined : 409);
      if (path === "there") throw failure(409);
      if (path === "refused") throw failure(400);
      if (path === "never") throw failure(524);
    },
    { wait, fresh: true },
  );
  assert.equal(result.copied, 3);
  assert.deepEqual(result.there.map((one) => one.path), ["there"]);
  assert.deepEqual(result.failed.map((one) => one.path).sort(), ["never", "refused"]);
  assert.deepEqual([turns.get("refused"), turns.get("there"), turns.get("never")], [1, 1, 3]);
});

test("a few at a time, and none after a stop", async () => {
  const stop = new AbortController();
  let now = 0;
  let most = 0;
  let sent = 0;
  const result = await copyAll(
    at(Array.from({ length: 100 }, (_, i) => `${i}`)),
    async () => {
      now += 1;
      most = Math.max(most, now);
      await new Promise((resolve) => setImmediate(resolve));
      now -= 1;
      sent += 1;
      if (sent === 20) stop.abort();
    },
    { signal: stop.signal },
  );
  assert.equal(most, 4);
  assert.ok(result.copied >= 20 && result.copied < 25);
});

test("replacing asks the server to replace, and a folder in the way is a failure", async () => {
  const seen: boolean[] = [];
  const result = await copyAll(
    at(["a"]),
    async (_, overwrite) => {
      seen.push(overwrite);
      throw failure(409);
    },
    { overwrite: true, wait },
  );
  assert.deepEqual(seen, [true]);
  assert.deepEqual([result.copied, result.there.length, result.failed.length], [0, 0, 1]);
});
