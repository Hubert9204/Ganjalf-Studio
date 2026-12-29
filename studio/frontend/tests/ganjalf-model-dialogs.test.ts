// SPDX-License-Identifier: AGPL-3.0-only

// The questions asked before a model is deleted or updated, in the reader's language: they were in English for everyone,
// and they are the last thing read before something leaves the disk.

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { test } from "node:test";

import { it } from "../src/i18n/locales/it.ts";
import { PHRASES } from "../src/i18n/phrases.ts";
import { loadWithStubs, type StubElement } from "./helpers/module-stubs.ts";

const { sayWith } = loadWithStubs<{
  sayWith: (text: string, nodes: Record<string, unknown>) => StubElement[];
}>(new URL("../src/i18n/say-with.tsx", import.meta.url), {
  react: { Fragment: "fragment" },
  "react/jsx-runtime": {
    jsx: (type: unknown, props: Record<string, unknown>) => ({ type, props }),
  },
  "./say": {
    say: (text: string) => {
      const [section, key] = (PHRASES[text] ?? "").split(".");
      const words = it as unknown as Record<string, Record<string, string>>;
      return words[section]?.[key] ?? text;
    },
  },
});

const shown = (parts: StubElement[]) =>
  parts.map((part) => part.props.children).filter((part) => part !== "");

test("the name stands where the reader's grammar wants it", () => {
  const name = { type: "span", props: { children: "acme/lume" } };
  const parts = shown(
    sayWith("This will remove {model} from disk. This cannot be undone.", {
      model: name,
    }),
  );
  assert.equal(parts[0], name, "first in Italian, third in English");
  assert.equal(parts[1], " verrà tolto dal disco. Non si può annullare.");
});

test("a sentence nobody translated is shown as it is, and a name nobody gave stays readable", () => {
  assert.deepEqual(shown(sayWith("Take {this} and {that}.", { this: "A" })), [
    "Take ",
    "A",
    " and ",
    "{that}",
    ".",
  ]);
});

test("every question about a model's files has its translation", () => {
  const catalog = new URL("../src/features/hub/catalog/", import.meta.url);
  const files = [
    new URL(
      "../src/components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
      import.meta.url,
    ),
    new URL(
      "../src/features/model-picker/components/model-selector/pickers.tsx",
      import.meta.url,
    ),
    ...readdirSync(catalog)
      .filter((name) => name.endsWith(".tsx"))
      .map((name) => new URL(name, catalog)),
  ];
  let asked = 0;
  for (const file of files) {
    const source = readFileSync(file, "utf8");
    const said = [
      ...source.matchAll(/title(?:: |=)"((?:Delete|Update) [^"]+\?)"/g),
      ...source.matchAll(/"(This will (?:remove|update|re-download|permanently)[^"]+)"/g),
    ];
    for (const [, text] of said) {
      asked += 1;
      assert.ok(Object.hasOwn(PHRASES, text), `${file.pathname}: ${text}`);
    }
    assert.doesNotMatch(
      source,
      /^\s*This will (?:remove|update|re-download|permanently)/m,
      `${file.pathname} has a sentence outside the translations`,
    );
  }
  assert.ok(asked > 20, `${asked} sentences found`);
});
