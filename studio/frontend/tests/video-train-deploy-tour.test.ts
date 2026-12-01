// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { readSrc } from "./helpers/kit.ts";

test("the tour attaches to the first visible target, not a hidden page's", () => {
  const src = readSrc("features/tour/components/guided-tour.tsx");
  assert.match(src, /document\.querySelectorAll\(sel\)/);
  assert.match(src, /found\.find\(isUsableTarget\) \?\? found\[0\] \?\? null/);
  assert.doesNotMatch(src, /document\.querySelector\(sel\)/);
});

