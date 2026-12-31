// SPDX-License-Identifier: AGPL-3.0-only
// The user saves a file while Ganjalf changes it through the page. The save is put before every single thing the page
// asks of the browser, one run for each, in the two ways programs save; and the page is closed at each of them. The
// program's own are in studio/backend/tests/test_ganjalf_device_races.py: it can promise more, and that is told here too.

import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, statSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { type Begun, BrowserFolder, Changed, type Entry, NoRoom, TRASH, Trash, type Unfinished } from "../src/features/devices/in-browser/folder.ts";
import { type Bytes, bytesOf, sha256 } from "../src/features/devices/in-browser/messages.ts";
import { diskFolder } from "./helpers/disk-folder.ts";

const MINE = "saved by the user";
const NEW = "by Ganjalf";
const OLD = "as it was";
const entry = async (text: string): Promise<Entry> => [await sha256(bytesOf(text)), bytesOf(text).length, -1];
async function* pieces(text: string): AsyncGenerator<Bytes> {
  yield bytesOf(text);
}

const over = (path: string) => writeFileSync(path, MINE);
const withANewFile = (path: string) => {
  writeFileSync(`${path}.user-tmp`, MINE);
  renameSync(`${path}.user-tmp`, path);
};

/** Every call on a handle, and on what it gives, goes by here first. */
function watched<T extends object>(handle: T, step: (what: string) => void, name = ""): T {
  const own = (handle as { name?: string }).name ?? name;
  return new Proxy(handle, {
    get(target, key) {
      const value = Reflect.get(target, key);
      if (typeof value !== "function" || typeof key === "symbol") return value;
      return (...given: unknown[]) => {
        const subject = typeof given[0] === "string" && ["removeEntry"].includes(key) ? given[0] : own;
        step(`${key} ${subject}`);
        const answer = value.apply(target, given);
        if (key === "keys" || !(answer instanceof Promise)) {
          if (key !== "values") return answer;
          return (async function* () {
            for await (const item of answer) yield watched(item, step);
          })();
        }
        return answer.then((result: unknown) =>
          result && typeof result === "object" && !(result instanceof Blob) ? watched(result, step, own) : result,
        );
      };
    },
  });
}

const operations: Record<string, (folder: BrowserFolder) => Promise<void>> = {
  write: async (folder) => folder.write("a.txt", pieces(NEW), await entry(NEW), await entry(OLD)),
  delete: async (folder) => folder.delete("a.txt", await entry(OLD)),
  move: async (folder) => folder.move("a.txt", "sub/b.txt", await entry(OLD)),
  new: async (folder) => folder.write("sub/new.txt", pieces(NEW), await entry(NEW), null),
  "move onto": async (folder) => folder.move("a.txt", "sub/new.txt", await entry(OLD)),
};

function prepared(): string {
  const at = mkdtempSync(join(tmpdir(), "race-"));
  mkdirSync(join(at, "sub"));
  writeFileSync(join(at, "a.txt"), OLD);
  return at;
}

function everything(at: string, inside = ""): Map<string, string> {
  const found = new Map<string, string>();
  for (const name of readdirSync(join(at, inside))) {
    const path = inside ? `${inside}/${name}` : name;
    if (statSync(join(at, path)).isDirectory()) for (const [one, text] of everything(at, path)) found.set(one, text);
    else if (name !== ".gitignore") found.set(path, readFileSync(join(at, path), "utf8"));
  }
  return found;
}

// The one thing after the last look: the browser puts the file in place, or takes it away.
const LAST: Record<string, string> = {
  write: "close a.txt",
  delete: "removeEntry a.txt",
  move: "removeEntry a.txt",
  new: "close new.txt",
  "move onto": "close new.txt",
};

for (const [name, save] of Object.entries({ over, withANewFile }))
  for (const [what, operation] of Object.entries(operations))
    test(`${what}: what the user saves meanwhile (${name}) stays, but for the moment a browser leaves open`, async () => {
      const where = ["new", "move onto"].includes(what) ? "sub/new.txt" : "a.txt";
      const lostAt = new Set<string>();
      let changed = 0;
      let steps = 0;
      for (let k = 1; ; k += 1) {
        const at = prepared();
        let count = 0;
        let before = "";
        const folder = new BrowserFolder(
          watched(diskFolder(at), (step) => {
            count += 1;
            if (count !== k) return;
            before = step;
            save(join(at, where));
          }),
        );
        let end = "ok";
        try {
          await operation(folder);
        } catch (error) {
          if (!(error instanceof Changed)) throw error;
          end = "changed";
          changed += 1;
        }
        if (count < k) break;
        steps = k;
        const files = everything(at);
        if (files.get(where) !== MINE) lostAt.add(before);
        assert.ok(![...files.keys()].some((path) => path.endsWith(".crswap")), `${k} ${before}`);
        // The version before is never lost: in the folder, in the trash, or written over by the user.
        const texts = [...files.values()];
        assert.ok(what === "new" || texts.includes(OLD) || files.get("a.txt") === MINE || (what === "move onto" && end === "ok"), `${k} ${before} ${end}`);
      }
      assert.ok(steps > 8 && changed > 3, `${steps} steps, ${changed} seen`);
      // Honest about it: exactly there, and nowhere else. If a browser ever offers more, this is where it shows.
      assert.deepEqual([...lostAt], [LAST[what]]);
    });

for (const [what, operation] of Object.entries(operations).slice(0, 4))
  test(`${what}: a page closed at any moment loses nothing, and the next one finds the folder whole`, async () => {
    for (let k = 1; ; k += 1) {
      const at = prepared();
      let noted: ReturnType<Unfinished["read"]> = [];
      let count = 0;
      let dead = false;
      const unfinished: Unfinished = { read: () => noted, write: (steps) => { if (!dead) noted = steps; } };
      const folder = new BrowserFolder(
        watched(diskFolder(at), () => {
          count += 1;
          if (count === k) dead = true;
          if (dead) throw new Error("closed");
        }),
        { unfinished },
      );
      await operation(folder).catch((error: Error) => {
        if (error.message !== "closed") throw error;
      });
      if (count < k) break;
      dead = false; // the next page
      const next = new BrowserFolder(diskFolder(at), { unfinished });
      const { found, leftOut } = await next.scan();
      const files = everything(at);
      const seen = [...found].filter(([, [kind]]) => kind !== "d").map(([path]) => files.get(path));
      assert.ok([...files.values()].includes(OLD), `${k}: the version before`);
      assert.ok(seen.every((text) => text === OLD || text === NEW), `${k}: ${JSON.stringify(seen)}`);
      if (what === "write") assert.ok(found.has("a.txt"), `${k}: it would look deleted`);
      // An empty file that was left is still there, told, and no file of the project; the same exchange finishes it, or
      // where the page was closed before it could see its date, stops at it.
      const left = noted[0];
      const empty = [...files].filter(([path, text]) => text === "" && !path.startsWith(TRASH)).map(([path]) => path);
      assert.deepEqual(empty, left ? [left.path] : [], `${k}`);
      assert.equal(leftOut.length, empty.length, `${k}`);
      if (!left) continue;
      const again = operation(next);
      if (left.made === null) await assert.rejects(again, Changed);
      else {
        await again;
        assert.deepEqual([noted, everything(at).get(left.path)], [[], what === "move" ? OLD : NEW]);
      }
    }
  });

const remembering = (noted: Begun[]): Unfinished & { noted: () => Begun[] } => ({
  noted: () => noted,
  read: () => noted,
  write: (begun) => { noted = begun; },
});

// Found by an independent review: the note said only that a new file was being made, and any empty one was deleted.
for (const [when, made] of Object.entries({ "it had seen the date of its own": Date.now() - 60_000, "it had seen nothing": null }))
  test(`an empty file the user makes later, where a page was closed, is of the user (${when})`, async () => {
    const at = prepared();
    const unfinished = remembering([{ path: "sub/new.txt", at: Date.now() - 60_000, made }]);
    writeFileSync(join(at, "sub", "new.txt"), "");
    const { found, leftOut } = await new BrowserFolder(diskFolder(at), { unfinished }).scan();
    assert.ok(found.has("sub/new.txt") && existsSync(join(at, "sub", "new.txt")));
    assert.deepEqual([leftOut, unfinished.noted()], [[], []]);
  });

test("where it cannot be told whose an empty file is, it stays, nothing is written in it, and it is said", async () => {
  const at = prepared();
  const unfinished = remembering([{ path: "sub/new.txt", at: Date.now(), made: null }]);
  writeFileSync(join(at, "sub", "new.txt"), "");
  const folder = new BrowserFolder(diskFolder(at), { unfinished });
  const { found, leftOut } = await folder.scan();
  assert.ok(!found.has("sub/new.txt") && /it cannot be told whether the user made it/.test(leftOut.join()));
  await assert.rejects(operations.new(folder), Changed);
  assert.equal(readFileSync(join(at, "sub", "new.txt"), "utf8"), "");
  writeFileSync(join(at, "sub", "new.txt"), MINE); // now it can
  assert.deepEqual((await folder.scan()).found.get("sub/new.txt"), await entry(MINE));
  assert.deepEqual(unfinished.noted(), []);
});

test("a note of the version before proves nothing, and nothing is deleted for it", async () => {
  const at = prepared();
  writeFileSync(join(at, "sub", "new.txt"), "");
  const unfinished = remembering([{ path: "sub/new.txt", fresh: true } as unknown as Begun]);
  assert.ok((await new BrowserFolder(diskFolder(at), { unfinished }).scan()).found.has("sub/new.txt"));
});

test("the browser's half of a file is no file of the project: it stays, and is said", async () => {
  const at = prepared();
  writeFileSync(join(at, "a.txt.crswap"), "hal");
  const folder = diskFolder(at);
  const { values } = folder as unknown as { values: () => AsyncGenerator<unknown> };
  Object.assign(folder, {
    async *values() {
      yield* values.call(folder);
      yield { kind: "file", name: "a.txt.crswap" }; // browsers differ in whether they show it
    },
  });
  const { found, leftOut } = await new BrowserFolder(folder).scan();
  assert.ok(!found.has("a.txt.crswap") && /half of a file/.test(leftOut.join()) && existsSync(join(at, "a.txt.crswap")));
});

test("the same size and the same date are not the same file", async () => {
  const at = prepared();
  const old = new Date("2020-01-01");
  const put = (text: string) => {
    writeFileSync(join(at, "a.txt"), text);
    utimesSync(join(at, "a.txt"), old, old);
  };
  put("one");
  const folder = new BrowserFolder(diskFolder(at));
  const seen = (await folder.scan()).found.get("a.txt") as Entry;
  put("two");
  // It is refused by what it holds, though the browser says that nothing changed.
  await assert.rejects(folder.write("a.txt", pieces(NEW), await entry(NEW), seen), Changed);
  assert.equal(readFileSync(join(at, "a.txt"), "utf8"), "two");
  // And the next look tells the other side.
  assert.deepEqual((await folder.scan()).found.get("a.txt"), await entry("two"));
});

test("copies stay a week, and when they fill their space nothing more is replaced", async () => {
  const at = prepared();
  for (const name of ["b", "c"]) writeFileSync(join(at, name), OLD);
  const trash = new Trash(diskFolder(at), OLD.length * 2 + 1);
  const folder = new BrowserFolder(diskFolder(at), { trash });
  await folder.delete("a.txt", await entry(OLD));
  await folder.delete("b", await entry(OLD));
  await assert.rejects(folder.delete("c", await entry(OLD)), NoRoom);
  await assert.rejects(folder.write("c", pieces(NEW), await entry(NEW), await entry(OLD)), /no room to keep the version before/);
  assert.equal(readFileSync(join(at, "c"), "utf8"), OLD);
  const [day] = readdirSync(join(at, TRASH)).filter((name) => name !== ".gitignore");
  assert.equal(readdirSync(join(at, TRASH, day)).length, 2); // none made room for another
  renameSync(join(at, TRASH, day), join(at, TRASH, "2020-01-01"));
  await folder.delete("c", await entry(OLD));
  assert.ok(!existsSync(join(at, "c")) && !existsSync(join(at, TRASH, "2020-01-01")));
});
