// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as PickModule from "../src/features/rag/components/pick-source-folder.ts";
import { englishI18n } from "./helpers/english.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function pick(folder: { files: { name: string }[]; truncated: number }) {
  const said: string[] = [];
  const added: string[] = [];
  const { pickSourceFolder } = loadWithStubs<typeof PickModule>(
    new URL("../src/features/rag/components/pick-source-folder.ts", import.meta.url),
    {
      "@/i18n": englishI18n,
      "@/lib/dropped-folders": {
        MAX_FOLDER_FILES: 2000,
        openFolderPicker: (onFiles: (picked: unknown) => void) => onFiles(folder),
      },
      "@/lib/toast": { toast: { info: (text: string) => said.push(text) } },
      "./source-drop-policy": { SUPPORTED_SOURCES_HINT: "", isSupportedSourceName: () => true },
    },
  );
  pickSourceFolder((items) => added.push(...items.map((item) => (item as { file: File }).file.name)));
  return { said, added };
}

test("a chosen folder adds all its documents", () => {
  assert.deepEqual(pick({ files: [{ name: "a.pdf" }, { name: "b.pdf" }], truncated: 0 }), {
    said: [],
    added: ["a.pdf", "b.pdf"],
  });
});

test("an empty folder and one that is too large say so", () => {
  const empty = pick({ files: [], truncated: 0 });
  assert.deepEqual(empty.added, []);
  assert.match(empty.said[0], /No supported files/);
  const large = pick({ files: [{ name: "a.pdf" }], truncated: 5 });
  assert.deepEqual(large.added, ["a.pdf"]);
  assert.match(large.said[0], /first 2000 files/);
});

test("a folder can be added wherever files can", () => {
  for (const file of ["thread-documents-bar", "knowledge-base-dialog", "project-sources-panel"]) {
    assert.match(readSrc(`features/rag/components/${file}.tsx`), /pickSourceFolder\(/, file);
  }
});
