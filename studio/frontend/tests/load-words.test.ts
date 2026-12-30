// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { loadDetailsInWords, loadTitleInWords } = await import("../src/i18n/load-words.ts");
const { expertSpillNote, offloadWarning } = await import("../src/features/chat/lib/partial-offload.ts");
const { loadFallbackNotice } = await import("../src/features/chat/utils/mmproj-fallback.ts");
const { en } = await import("../src/i18n/locales/en.ts");
const { it } = await import("../src/i18n/locales/it.ts");

const words = (locale: typeof en) => (key: string, values?: Record<string, string | number>) => {
  const said = key.split(".").reduce<unknown>((at, name) => (at as Record<string, unknown>)[name], locale) as string;
  return said.replace(/\{(\w+)\}/g, (_, name) => String(values?.[name]));
};
const english = words(en);
const italian = words(it as unknown as typeof en);

const weights = { gpuWeightsMib: 3000, hostWeightsMib: 45_000 };
const experts = { offloaded: 42, total: 42, overflowLayers: 39, ...weights };
const NOTICES = [
  loadFallbackNotice("Loaded org/Nome-GGUF (Q6)", null, "cpu_offload", offloadWarning(experts), expertSpillNote(experts)),
  loadFallbackNotice("Nome loaded", null, "cpu_offload", offloadWarning({ offloaded: 38, total: 42, ...weights }), null),
  loadFallbackNotice("Nome loaded", null, null, offloadWarning({ offloaded: 0, total: 42, ...weights }), null),
  loadFallbackNotice("Loaded Nome", null, null, null, expertSpillNote({ ...experts, overflowLayers: 1 })),
];

test("the notices of a load, as the code writes them, are recognised whole", () => {
  for (const { title, description } of NOTICES) {
    assert.ok(loadTitleInWords(title, english), title);
    const said = loadDetailsInWords(description ?? "", english);
    assert.equal(said, description?.replace("1 layer are", "1 layers are"));
  }
});

test("the notice seen on every load is in the user's words", () => {
  const { title, description } = NOTICES[0];
  assert.equal(loadTitleInWords(title, italian), "org/Nome-GGUF (Q6) è pronto, le immagini sul processore");
  const said = loadDetailsInWords(description ?? "", italian) ?? "";
  assert.match(said, /^Tutti i 42 livelli sono sulla scheda grafica\. .*39 livelli.* Pesi del modello: 2\.9 GiB .* 4\d GiB/);
  assert.doesNotMatch(said, / the | GPU/);
});

test("another text, or one with a sentence that is not known, stays as it is", () => {
  assert.equal(loadTitleInWords("Model loaded", italian), null);
  assert.equal(loadTitleInWords("Loaded", italian), null);
  assert.equal(loadDetailsInWords("Your settings were saved.", italian), null);
  assert.equal(loadDetailsInWords(`${NOTICES[0].description} Something new.`, italian), null);
});
