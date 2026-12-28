// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { sidebarStatusView } from "../src/components/sidebar-status-view.ts";

const base = {
  offline: false,
  connecting: false,
  loadingModel: null,
  loadPercent: null,
  generating: true,
  loadedModels: [],
  remoteModel: null,
};

test("a chat model out for a generation is set aside, not missing", () => {
  const view = sidebarStatusView({ ...base, setAside: "Qwen4" });
  assert.deepEqual([view.model, view.state], ["Qwen4", "setAside"]);
  assert.equal(sidebarStatusView({ ...base, generating: false }).state, "noModel");
  // Back, or another one loading: that is what is said.
  assert.equal(
    sidebarStatusView({ ...base, setAside: "Qwen4", loadedModels: ["Qwen4"] }).state,
    "generating",
  );
  assert.equal(
    sidebarStatusView({ ...base, setAside: "Qwen4", loadingModel: "Qwen4" }).state,
    "loading",
  );
});

test("a chat model another account took the place of is said to be so", () => {
  const idle = { ...base, generating: false, taken: true };
  assert.equal(sidebarStatusView(idle).state, "taken");
  assert.equal(sidebarStatusView({ ...idle, loadedModels: ["Qwen4"] }).state, "ready");
  assert.equal(sidebarStatusView({ ...idle, loadingModel: "Qwen4" }).state, "loading");
  assert.equal(sidebarStatusView({ ...idle, setAside: "Qwen4" }).state, "setAside");
});
