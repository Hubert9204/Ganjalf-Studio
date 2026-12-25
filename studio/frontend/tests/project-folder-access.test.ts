// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import test from "node:test";

import type * as AccessModule from "../src/features/chat/hooks/use-project-folder-access.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("switching remote access off is seen without reloading the page", async () => {
  let remote = true;
  let asked = 0;
  const { loadProjectFolderAccess } = loadWithStubs<typeof AccessModule>(
    new URL("../src/features/chat/hooks/use-project-folder-access.ts", import.meta.url),
    {
      react: { useEffect: () => undefined, useState: () => [undefined, () => undefined] },
      "../api/chat-api": {
        getProjectFolderAccess: async () => {
          asked += 1;
          if (asked === 3) throw new Error("offline");
          return { serverPath: !remote, thisComputer: !remote };
        },
      },
    },
  );
  assert.equal((await loadProjectFolderAccess(0)).serverPath, false);
  remote = false;
  // Several parts of one page ask together: one request serves them.
  assert.equal((await loadProjectFolderAccess(1000)).serverPath, false);
  assert.equal(asked, 1);
  assert.equal((await loadProjectFolderAccess(10_000)).serverPath, true);
  assert.equal((await loadProjectFolderAccess(20_000)).serverPath, false);
  assert.equal((await loadProjectFolderAccess(20_001)).serverPath, true, "a failure is not kept");
});
