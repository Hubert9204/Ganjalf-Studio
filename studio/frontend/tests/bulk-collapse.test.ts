// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The chat header's "Expand all" / "Collapse all": the rules, the transient store, and the wiring
// of every collapsible block. The components are .tsx, which node's type stripping cannot import,
// so their shape is pinned from source.

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const {
  bulkModeSurvivesThreadChange,
  bulkOpenFor,
  effectiveVisibility,
  initialBulkOpen,
  nextBulkMode,
  syncBulkOpen,
} = await import("../src/features/chat/utils/bulk-collapse.ts");
const { resolveToolActivityOpen, syncToolActivityPreference, toolActivityOpen } =
  await import("../src/components/assistant-ui/tool-activity-open-state.ts");
const { useBulkCollapseStore } =
  await import("../src/features/chat/stores/bulk-collapse-store.ts");

test("a mode stands in for the stored preference, and null leaves the preference alone", () => {
  assert.equal(effectiveVisibility("auto", "expanded"), "expanded");
  assert.equal(effectiveVisibility("expanded", "collapsed"), "collapsed");
  assert.equal(effectiveVisibility("auto", null), "auto");
  assert.equal(effectiveVisibility("collapsed", null), "collapsed");
  assert.equal(bulkOpenFor("expanded"), true);
  assert.equal(bulkOpenFor("collapsed"), false);
  assert.equal(bulkOpenFor(null), null);
});

test("the control alternates, and a chat with no command expands first", () => {
  assert.equal(nextBulkMode(null), "expanded");
  assert.equal(nextBulkMode("collapsed"), "expanded");
  assert.equal(nextBulkMode("expanded"), "collapsed");
});

test("the store is transient and every press moves epoch, even to the same mode", () => {
  const initial = useBulkCollapseStore.getInitialState();
  assert.equal(initial.mode, null);
  const store = useBulkCollapseStore.getState();
  const start = store.epoch;
  store.expandAll();
  assert.equal(useBulkCollapseStore.getState().mode, "expanded");
  assert.equal(useBulkCollapseStore.getState().epoch, start + 1);
  // Same mode again: epoch still moves, which is what reaches blocks closed by hand.
  store.expandAll();
  assert.equal(useBulkCollapseStore.getState().mode, "expanded");
  assert.equal(useBulkCollapseStore.getState().epoch, start + 2);
  store.collapseAll();
  assert.equal(useBulkCollapseStore.getState().mode, "collapsed");
  assert.equal(useBulkCollapseStore.getState().epoch, start + 3);
  store.reset();
  assert.equal(useBulkCollapseStore.getState().mode, null);
  // Resetting a chat with no command is not a press.
  const settled = useBulkCollapseStore.getState().epoch;
  store.reset();
  assert.equal(useBulkCollapseStore.getState().epoch, settled);
  assert.ok(
    !/persist\(/.test(readSrc("features/chat/stores/bulk-collapse-store.ts")),
    "the command must not be persisted",
  );
});

test("a boolean block: a press sets it, a hand toggle sticks until the next press", () => {
  let state = { open: false, epoch: 0 };
  // Nothing pressed: left alone, so a manual toggle is not undone by a re-render.
  assert.equal(syncBulkOpen(state, null, 0), state);
  state = syncBulkOpen(state, "expanded", 1);
  assert.deepEqual(state, { open: true, epoch: 1 });
  // Re-render at the same epoch keeps a block the reader closed by hand.
  const closedByHand = { ...state, open: false };
  assert.equal(syncBulkOpen(closedByHand, "expanded", 1), closedByHand);
  // The mode did not change, but the press did: the block opens again.
  assert.deepEqual(syncBulkOpen(closedByHand, "expanded", 2), {
    open: true,
    epoch: 2,
  });
  assert.deepEqual(syncBulkOpen(state, "collapsed", 3), {
    open: false,
    epoch: 3,
  });
  // A reset (mode back to null) leaves a block where it is.
  assert.deepEqual(syncBulkOpen(state, null, 4), { open: true, epoch: 4 });
});

test("a block that appears later starts where the mode puts it", () => {
  assert.equal(initialBulkOpen("expanded", false), true);
  assert.equal(initialBulkOpen("collapsed", true), false);
  assert.equal(initialBulkOpen(null, true), true);
  assert.equal(initialBulkOpen(null, false), false);
});

test("a press clears a tool card's hand-set override even when the setting did not change", () => {
  const closedByHand = {
    visibility: "expanded" as const,
    active: false,
    override: false,
    epoch: 1,
  };
  assert.equal(toolActivityOpen(closedByHand), false);
  // Same effective setting, same epoch: the hand-set state stays (no re-render closes or reopens it).
  assert.equal(
    syncToolActivityPreference(closedByHand, "expanded", false, 1),
    closedByHand,
  );
  // Same effective setting, new epoch: handed back, so Expand all reopens it.
  const pressed = syncToolActivityPreference(closedByHand, "expanded", false, 2);
  assert.equal(pressed.override, null);
  assert.equal(pressed.epoch, 2);
  assert.equal(toolActivityOpen(pressed), true);
  // And Collapse all closes one opened by hand.
  const openedByHand = { ...pressed, override: true };
  const collapsed = syncToolActivityPreference(openedByHand, "collapsed", false, 3);
  assert.equal(collapsed.override, null);
  assert.equal(toolActivityOpen(collapsed), false);
});

test("callers that know nothing of epoch behave exactly as before", () => {
  const state = { visibility: "auto" as const, active: false, override: true };
  assert.equal(syncToolActivityPreference(state, "auto", false), state);
  const next = syncToolActivityPreference(state, "collapsed", false);
  assert.deepEqual(next, { visibility: "collapsed", active: false, override: null });
  assert.ok(!("epoch" in next), "no epoch key appears until a press has happened");
});

test("a press restarts a controlled card like a new round", () => {
  const base = {
    currentOpen: false,
    visibility: "expanded" as const,
    previousVisibility: "expanded" as const,
    isRunning: false,
    hasText: true,
    override: false,
  };
  // Without the press the hand-set value wins.
  assert.equal(resolveToolActivityOpen(base), false);
  // With it, the setting does.
  assert.equal(resolveToolActivityOpen({ ...base, startedNewRound: true }), true);
});

test("the command is dropped for a different chat, not for a new chat's first id", () => {
  assert.equal(bulkModeSurvivesThreadChange("a", "b"), false);
  assert.equal(bulkModeSurvivesThreadChange("a", "a"), true);
  assert.equal(bulkModeSurvivesThreadChange(null, "a"), true);
  assert.equal(bulkModeSurvivesThreadChange(undefined, "a"), true);
  assert.equal(bulkModeSurvivesThreadChange("a", null), true);
});

test("thinking blocks and tool cards read the command and clear overrides on every press", () => {
  const reasoning = readSrc("components/assistant-ui/reasoning.tsx");
  assert.match(reasoning, /useBulkVisibility\("thinking"\)/);
  assert.match(reasoning, /const settingKey = `\$\{visibility\}:\$\{epoch\}`;/);
  assert.match(
    reasoning,
    /if \(lastSettingKey !== settingKey\) \{\s*setLastSettingKey\(settingKey\);\s*setOverride\(null\);/,
  );

  const fallback = readSrc("components/assistant-ui/tool-fallback.tsx");
  const group = readSrc("components/assistant-ui/tool-group.tsx");
  for (const [name, source] of [
    ["tool-fallback", fallback],
    ["tool-group", group],
  ] as const) {
    // Read through useChatPreferencesStore (tool-activity-preference.test.ts checks that shape).
    assert.match(source, /effectiveVisibility\(state\.toolVisibility, bulkMode\)/, name);
    assert.match(source, /const epoch = useBulkCollapseStore\(\(s\) => s\.epoch\);/, name);
    assert.match(
      source,
      /syncToolActivityPreference\(\s*uncontrolledState,\s*visibility,\s*defaultOpen,\s*epoch,\s*\)/,
      name,
    );
  }

  const hook = readSrc("components/assistant-ui/use-tool-activity-open.ts");
  assert.match(hook, /effectiveVisibility\(state\.toolVisibility, bulkMode\)/);
  assert.match(hook, /const pressed = previousEpoch\.current !== epoch;/);
  assert.match(hook, /startsNewToolRound\(isRunning, previousRunning\.current\) \|\| pressed/);
});

test("collapse-by-default decisions use the command too, so Collapse all is not undone", () => {
  for (const file of ["components/assistant-ui/tool-group.tsx", "components/assistant-ui/tool-ui-python.tsx"]) {
    assert.match(
      readSrc(file),
      /const collapseByDefault = useChatPreferencesStore\(\s*\(state\) => effectiveVisibility\(state\.toolVisibility, bulkMode\) === "collapsed",\s*\);/,
      file,
    );
  }
});

test("the other expandable details follow the command", () => {
  assert.match(
    readSrc("components/assistant-ui/tool-ui-image-generation.tsx"),
    /const \[open, setOpen\] = useBulkOpen\(true\);[\s\S]*const \[open, setOpen\] = useBulkOpen\(true\);/,
  );
  assert.match(
    readSrc("components/assistant-ui/tool-ui-knowledge-base.tsx"),
    /const \[showPassages, setShowPassages\] = useBulkOpen\(false\);/,
  );
  assert.match(
    readSrc("components/assistant-ui/sources.tsx"),
    /const \[expanded, setExpanded\] = useBulkOpen\(false\);/,
  );
  assert.match(
    readSrc("components/assistant-ui/tool-ui-web-search.tsx"),
    /<BulkDetails\s+data-slot="tool-web-search-args"/,
  );
  const details = readSrc("components/assistant-ui/bulk-details.tsx");
  assert.match(details, /useBulkOpen\(false\)/);
  assert.match(details, /onToggle=\{\(event\) => setOpen\(event\.currentTarget\.open\)\}/);
});

test("code blocks take the press, respect a hand choice, and ignore a choice older than the press", () => {
  const markdown = readSrc("components/assistant-ui/markdown-text.tsx");
  assert.match(markdown, /useBulkCollapseStore\(\(s\) => s\.epoch\)/);
  assert.match(markdown, /\(remembered\.epoch \?\? 0\) === bulkEpoch/);
  assert.match(markdown, /manualRef\.current = true;/);
  assert.match(markdown, /bulkModeRef\.current === "expanded" && !manualRef\.current/);
  assert.match(markdown, /if \(lastBulkEpochRef\.current === bulkEpoch\) return;/);
  // Only a capped block has anything to expand; Collapse all closes every one.
  assert.match(
    markdown,
    /const next = bulkMode === "expanded" \? overflowingRef\.current : false;/,
  );
});

test("the header button is compact, labelled, and rides in ChatHeaderMenu", () => {
  const button = readSrc("features/chat/components/bulk-collapse-button.tsx");
  assert.match(button, /expanded \? "Collapse all" : "Expand all"/);
  assert.match(button, /tooltip-compact/);
  assert.match(button, /size-\[calc\(30px\*var\(--ui-space-scale,1\)\)\]/);
  const menu = readSrc("features/chat/components/chat-header-menu.tsx");
  assert.match(menu, /<BulkCollapseButton \/>/);
  // The temporary-chat button still gives way to the title menu; the new one does not.
  assert.match(menu, /const showTemporary = temporary \|\| !menu;/);
});
