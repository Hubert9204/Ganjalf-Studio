// SPDX-License-Identifier: AGPL-3.0-only

import type { TranslationKey } from "./messages";

type Say = (key: TranslationKey, values?: Record<string, string | number>) => string;

const SIZE = "[\\d.,]+ (?:GiB|MiB)";
/** The sentences a notice about a loaded model is made of (partial-offload.ts, mmproj-fallback.ts), which have
 *  numbers in them and so are not among PHRASES. */
const SENTENCES: [RegExp, TranslationKey][] = [
  [/All (?<total>\d+) layers are on the GPU\. The expert weights of (?<count>\d+) layers? are on the CPU\./y, "loadWords.expertsOnCpu"],
  [/(?<done>\d+) of (?<total>\d+) layers are on the GPU\. The rest run on CPU, so generation will be slower\. A smaller quantization or a shorter context may let more of it fit on the GPU\./y, "loadWords.partOnGpu"],
  [/None of the (?<total>\d+) layers fit on the GPU, so the model runs entirely on CPU and generation will be slow\. A smaller quantization or a shorter context may leave room on the GPU\./y, "loadWords.noneOnGpu"],
  [new RegExp(`Model weights: (?<gpu>${SIZE}) on the GPU, (?<cpu>${SIZE}) on the CPU\\.`, "y"), "loadWords.weights"],
  [/Ganjalf is running the vision projector in system memory rather than on the GPU\. Image input remains available, but image processing may be slower\./y, "loadWords.eyesInMemory"],
];
const SUFFIXES: [string, TranslationKey][] = [
  [" with vision on CPU", "loadWords.eyesOnCpu"],
  [", partly on CPU", "loadWords.partlyOnCpu"],
  [", on CPU", "loadWords.onCpu"],
];

/** The title "Loaded <model>, partly on CPU, without vision", or null when the text is another one. */
export function loadTitleInWords(text: string, say: Say): string | null {
  let rest = text;
  const after: TranslationKey[] = [];
  const blind = /,? without vision$/.exec(rest);
  if (blind) {
    rest = rest.slice(0, blind.index);
    after.unshift("loadWords.noEyes");
  }
  const suffix = SUFFIXES.find(([said]) => rest.endsWith(said));
  if (suffix) {
    rest = rest.slice(0, -suffix[0].length);
    after.unshift(suffix[1]);
  }
  const model = /^Loaded (.+)$/.exec(rest)?.[1] ?? /^(.+) loaded$/.exec(rest)?.[1];
  if (!model || model === "Model") return null;
  return after.reduce((title, key) => say(key, { title }), say("loadWords.loaded", { model }));
}

/** The description, whole: with one sentence that is not known it stays as it is, never half and half. */
export function loadDetailsInWords(text: string, say: Say): string | null {
  const said: string[] = [];
  let at = 0;
  while (at < text.length) {
    if (text[at] === " ") {
      at += 1;
      continue;
    }
    let found = false;
    for (const [sentence, key] of SENTENCES) {
      sentence.lastIndex = at;
      const match = sentence.exec(text);
      if (!match) continue;
      said.push(say(key, { ...match.groups }));
      at += match[0].length;
      found = true;
      break;
    }
    if (!found) return null;
  }
  return said.length > 0 ? said.join(" ") : null;
}
