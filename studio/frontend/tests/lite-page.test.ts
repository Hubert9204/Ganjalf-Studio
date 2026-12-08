// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the simple view must run where the whole interface does not.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import vm from "node:vm";

const read = (path: string) => readFileSync(new URL(path, import.meta.url), "utf8");
const LITE = read("../public/lite.js");
const BOOT = read("../public/lite-boot.js");

test("nothing newer than ES5, and text is never parsed as HTML", () => {
  for (const [name, source] of [["lite.js", LITE], ["lite-boot.js", BOOT]] as const) {
    const code = source.replace(/\/\*[\s\S]*?\*\/|(^|\s)\/\/.*$/gm, "");
    assert.doesNotMatch(code, /=>|`|\b(?:let|const|class|async|await|fetch|Promise)\b|\?\.|\?\?|\.\.\./, name);
    assert.doesNotMatch(code, /innerHTML|insertAdjacentHTML|document\.write|\beval\b/, name);
    new vm.Script(source);
  }
});

function boot(supports: boolean, search = "", stored: string | null = null): string | null {
  let sent: string | null = null;
  const storage = new Map(stored ? [["ganjalf_whole_interface", stored]] : []);
  const window = { CSS: { supports: () => supports } };
  vm.runInNewContext(BOOT, {
    window,
    CSS: window.CSS,
    document: { createElement: () => ({ noModule: false }) },
    location: { search, replace: (to: string) => { sent = to; } },
    sessionStorage: {
      getItem: (key: string) => storage.get(key) ?? null,
      setItem: (key: string, value: string) => storage.set(key, value),
    },
  });
  return sent;
}

test("only a browser that cannot show the interface is sent to the simple view", () => {
  assert.equal(boot(true), null);
  assert.equal(boot(false), "/lite.html");
  assert.equal(boot(false, "?whole=1"), null, "the user asked for the whole one");
  assert.equal(boot(false, "", "1"), null);
});

test("the check comes before every script that such a browser could not read", () => {
  const scripts = [...read("../index.html").matchAll(/<script\b[^>]*src="([^"]+)"/g)].map((match) => match[1]);
  assert.equal(scripts[0], "/lite-boot.js");
});
