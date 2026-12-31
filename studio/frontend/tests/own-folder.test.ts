// SPDX-License-Identifier: AGPL-3.0-only
// The page as a device: its rules on their own. Against the real server it is tried by
// studio/backend/tests/test_ganjalf_own_folder.py, and in a real browser by tests/studio/playwright_own_folder.py.

import assert from "node:assert/strict";
import { mkdtemp, mkdir, readFile, readdir, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { BrowserFolder, Changed, checkPath, type Entry, Refused, TRASH, Trash } from "../src/features/devices/in-browser/folder.ts";
import { type Bytes, bytesOf, derive, importKey, pack, sha256, sign, splitCode, unpack } from "../src/features/devices/in-browser/messages.ts";
import { browserName } from "../src/features/devices/in-browser/support.ts";
import { diskFolder } from "./helpers/disk-folder.ts";

const place = () => mkdtemp(join(tmpdir(), "own-"));
async function* pieces(...texts: string[]): AsyncGenerator<Bytes> {
  for (const text of texts) yield bytesOf(text);
}
const entry = async (text: string): Promise<Entry> => [await sha256(bytesOf(text)), bytesOf(text).length, -1];

test("it signs and packs as the program does", async () => {
  // Made with core/devices/ganjalf_device.py: sign(b"k" * 26, "ask", "/p", "s", 7, "è".encode()) and derive().
  const key = await importKey(bytesOf("k".repeat(26)));
  assert.equal(await sign(key, "ask", "/p", "s", 7, bytesOf("è")), "0627c0bfaa9970e93e59f60577365988876fee61c1df84222a60a81ca18160eb");
  assert.equal(await sign(await derive(key, "session", "c", "s"), "x"), "feff4294367295cc0aa146f8accad1b5333f4932b0ecf905d2cd90e7485edf05");
  assert.deepEqual(splitCode("abcd-efgh-ijkl-mnop-qrst-uvwx-yz23-4567").pairing, "ABCDEF");
  assert.throws(() => splitCode("abc"), /not complete/);
  const items = unpack(pack([[{ path: "è.txt" }, bytesOf("uno")], [{ ok: true }, new Uint8Array()]]));
  assert.deepEqual(items.map(([about, data]) => [about.path, new TextDecoder().decode(data)]), [["è.txt", "uno"], [undefined, ""]]);
  assert.throws(() => unpack(pack([[{}, bytesOf("abc")]]).slice(0, -1)), /cut short/);
});

test("a path stays in the folder, and Git's settings are the user's", () => {
  for (const good of ["a", "a/b c.txt", ".git/objects/ab/cd", ".github/workflows/x.yml", "è/ü.md", "hooks/x"])
    assert.equal(checkPath(good, { writing: true }), good);
  for (const bad of ["", "/a", "a//b", "..", "a/../b", "a\\b", "./a", "a\u0000b", "a\u202eb", "x".repeat(256), "GIT~1/x", `${TRASH}/x`, `${TRASH.toUpperCase()}/x`])
    assert.throws(() => checkPath(bad), Refused, JSON.stringify(bad));
  for (const theirs of [".git/config", ".git/hooks/pre-commit", ".GIT/Config", "sub/.git/hooks", ".ganjalfignore", ".git /config."]) {
    assert.throws(() => checkPath(theirs, { writing: true }), Refused, theirs);
    assert.equal(checkPath(theirs), theirs);
  }
  for (const name of ["con", "aux.txt", "a.", "a:b"]) {
    assert.equal(checkPath(name), name);
    assert.throws(() => checkPath(name, { windows: true }), Refused, name);
  }
});

test("a file somebody has just changed is not written over, and what is replaced is kept", async () => {
  const at = await place();
  await writeFile(join(at, "a.txt"), "one");
  const folder = new BrowserFolder(diskFolder(at));
  const { found } = await folder.scan();
  const seen = found.get("a.txt") as Entry;
  await writeFile(join(at, "a.txt"), "two"); // the user, as large as before and at the same moment
  await assert.rejects(folder.write("a.txt", pieces("three"), await entry("three"), seen), Changed);
  await assert.rejects(folder.delete("a.txt", seen), Changed);
  assert.equal(await readFile(join(at, "a.txt"), "utf8"), "two");
  await folder.write("a.txt", pieces("th", "ree"), await entry("three"), await folder.entry("a.txt"));
  assert.equal(await readFile(join(at, "a.txt"), "utf8"), "three");
  // What came is not what was announced: nothing is written.
  await assert.rejects(folder.write("b.txt", pieces("x"), await entry("y"), null), Changed);
  await assert.rejects(folder.write("b.txt", pieces("too much"), [(await entry("x"))[0], 1, 0], null), Refused);
  assert.deepEqual((await readdir(at)).sort(), [TRASH, "a.txt"]);
  const kept = (await readdir(join(at, TRASH), { recursive: true })).filter((name) => name.endsWith("a.txt"));
  assert.equal(await readFile(join(at, TRASH, kept[0]), "utf8"), "two");
  assert.equal((await folder.scan()).found.size, 1); // the kept ones are not of the project
});

test("the ignore list, made-again folders and hooks stay out", async () => {
  const at = await place();
  const files = ["a.key", "b.txt", "node_modules/x.js", ".git/hooks/pre-commit", ".git/HEAD", "build/out.o", "docs/build/x", "cache/CACHEDIR.TAG", "cache/big", "n1.log", "nx.log", "[x].md"];
  for (const file of files) {
    await mkdir(join(at, file, ".."), { recursive: true });
    await writeFile(join(at, file), file);
  }
  await writeFile(join(at, ".ganjalfignore"), "# mine\r\n*.key\n/build/\nn[0-9].log\n[[]x].md\n");
  const { found } = await new BrowserFolder(diskFolder(at)).scan();
  const paths = [...found].filter(([, [kind]]) => kind !== "d").map(([path]) => path);
  // "/build/" is the one in the folder itself, not another further down.
  assert.deepEqual(paths.sort(), [".ganjalfignore", ".git/HEAD", "b.txt", "docs/build/x", "nx.log"].sort());
});

test("what was kept goes after a week", async () => {
  const at = await place();
  for (const day of ["2026-12-01", "2026-12-30"]) {
    await mkdir(join(at, TRASH, day, "10-00-00-000"), { recursive: true });
    await writeFile(join(at, TRASH, day, "10-00-00-000", "x"), "x");
  }
  await writeFile(join(at, "mine.txt"), "x");
  await utimes(join(at, "mine.txt"), 0, 0);
  await new Trash(diskFolder(at)).clean(Date.parse("2026-12-31"));
  assert.deepEqual(await readdir(join(at, TRASH)), ["2026-12-30"]);
  assert.equal(await readFile(join(at, "mine.txt"), "utf8"), "x");
});

test("the device has a name the user knows", () => {
  assert.deepEqual(browserName("Mozilla/5.0 (Windows NT 10.0) Chrome/159 Safari/537 Edg/159", false), { browser: "Edge", system: "Windows" });
  assert.deepEqual(browserName("Mozilla/5.0 (X11; Linux x86_64) Chrome/159 Safari/537", true), { browser: "Brave", system: "Linux" });
  assert.deepEqual(browserName("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15) Chrome/159", false), { browser: "Chrome", system: "macOS" });
});
