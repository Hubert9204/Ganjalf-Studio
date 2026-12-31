// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";
import {
  toolParamsSummary,
  toolRunSummary,
  toolState,
} from "../src/components/assistant-ui/tool-state.ts";
import {
  loadPercentOf,
  memoryMovedLikeAModel,
  sidebarStatusView,
} from "../src/components/sidebar-status-view.ts";
import { ownPicture } from "../src/features/profile/utils/own-picture.ts";
import { readSrc } from "./helpers/kit.ts";

const read = (path: string) =>
  readFileSync(new URL(`../${path}`, import.meta.url), "utf8");

const idle = {
  offline: false,
  connecting: false,
  loadingModel: null,
  loadPercent: null,
  generating: false,
  loadedModels: [],
  remoteModel: null,
};

test("the status box names the most urgent thing first", () => {
  assert.equal(sidebarStatusView(idle).state, "noModel");
  assert.equal(
    sidebarStatusView({ ...idle, connecting: true }).state,
    "connecting",
  );
  const loaded = { ...idle, loadedModels: ["Qwen3.8-9B", "bge-small"] };
  assert.deepEqual(sidebarStatusView(loaded), {
    tone: "ready",
    state: "ready",
    model: "Qwen3.8-9B",
    others: 1,
    percent: null,
  });
  assert.equal(
    sidebarStatusView({ ...loaded, generating: true }).state,
    "generating",
  );
  const swap = sidebarStatusView({
    ...loaded,
    loadingModel: "Gemma 4",
    loadPercent: 40,
  });
  assert.deepEqual(
    [swap.state, swap.model, swap.percent],
    ["loading", "Gemma 4", 40],
  );
  assert.equal(
    sidebarStatusView({ ...loaded, loadingModel: "Gemma 4", offline: true })
      .state,
    "offline",
  );
  assert.equal(
    sidebarStatusView({ ...loaded, remoteModel: "Cloud" }).model,
    "Cloud",
  );
});

test("a load shows a share only when the server knows one", () => {
  const at = (phase: string | null, fraction: number, bytes_total = 100) =>
    loadPercentOf({ phase, fraction, bytes_total });
  assert.equal(at("mmap", 0.426), 43);
  assert.equal(at("mmap", 1), 99);
  assert.equal(at("ready", 1), 100);
  assert.equal(at("fit", 0), null);
  assert.equal(at("mmap", 0.5, 0), null);
  assert.equal(loadPercentOf(null), null);
});

test("models are read again when memory jumps, not on a timer", () => {
  assert.equal(memoryMovedLikeAModel([null, null], [null, null]), false);
  assert.equal(memoryMovedLikeAModel([null, null], [1.2, 0.9]), true);
  assert.equal(memoryMovedLikeAModel([1.2, 0.9], [1.35, 1.1]), false);
  assert.equal(memoryMovedLikeAModel([1.2, 0.9], [6.4, 0.9]), true);
  assert.equal(memoryMovedLikeAModel([6.4, 0.9], [1.2, 0.9]), true);
});

test("a tool row says whether the call runs, waits, worked or failed", () => {
  assert.equal(toolState({ type: "running" }, undefined), "running");
  assert.equal(toolState({ type: "running" }, undefined, true), "waiting");
  assert.equal(toolState({ type: "complete" }, "42 files"), "done");
  assert.equal(toolState(undefined, { text: "ok" }), "done");
  assert.equal(toolState({ type: "complete" }, "Exit code 1:\nboom"), "failed");
  // "rm -rf" turned away by the sandbox was shown as done.
  assert.equal(toolState({ type: "complete" }, "Blocked command(s) for safety: rm. Approval allows"), "failed");
  assert.equal(
    toolState({ type: "complete" }, { text: "Error: no such file" }),
    "failed",
  );
  // Cut by the output limit, the call never ran: it said "Completed".
  assert.equal(
    toolState(
      { type: "complete" },
      "The model stopped before completing its tool calls. These tool calls were not run.",
    ),
    "failed",
  );
  // Seen live: a command refused for its sudo said "Completed".
  const refused = "Not run: sudo cannot work inside the sandbox (it blocks becoming root).";
  assert.equal(toolState({ type: "complete" }, refused), "failed");
  assert.equal(
    toolState({ type: "complete" }, "Not run: already installed on this computer."),
    "done",
  );
  assert.equal(
    toolState({ type: "complete" }, "Errors were fixed in 3 files"),
    "done",
  );
  assert.equal(
    toolState({ type: "incomplete", reason: "cancelled" }, "Error: x"),
    "cancelled",
  );
});

test("failures are recognised by the server's own prefixes", () => {
  const parser = read("../backend/core/inference/tool_call_parser.py");
  const list = parser.slice(parser.indexOf("TOOL_ERROR_PREFIXES = ("));
  const prefixes = [
    ...list.slice(0, list.indexOf("\n)")).matchAll(/^ {4}"([^"]+)",$/gm),
  ].map((m) => m[1]);
  assert.ok(prefixes.length >= 9);
  for (const prefix of prefixes) {
    assert.equal(
      toolState({ type: "complete" }, `${prefix} something`),
      "failed",
      prefix,
    );
  }
});

test("a command that ran out of time is not shown as done", () => {
  const tools = read("../backend/core/inference/tools.py");
  assert.match(tools, /f"Execution timed out after \{timeout\} seconds\."/);
  const ended = "Execution timed out after 240 seconds.";
  for (const text of [ended, `/usr/bin/soffice\n${ended}`, `a\n${ended}\n__FILES__:[]`]) {
    assert.equal(toolState({ type: "complete" }, text), "failed", text);
  }
  // Read in a file, or said along the way.
  assert.equal(toolState({ type: "complete" }, `${ended}\nretried: ok`), "done");
});

test("a call's arguments fit on its row", () => {
  assert.equal(
    toolParamsSummary('{"path":"src/a.ts","nested":{"a":1},"line":4}'),
    "path: src/a.ts · line: 4",
  );
  assert.equal(toolParamsSummary('{"path":"src/a'), "");
  assert.equal(toolParamsSummary("[1,2]"), "");
  assert.ok(
    toolParamsSummary(JSON.stringify({ q: "x".repeat(500) })).length < 60,
  );
});

test("a folded run names the call under way and counts the ones that failed", () => {
  const parts = [
    { type: "tool-call", toolName: "read_file", argsText: "{}", result: "ok" },
    { type: "tool-call", toolName: "edit_file", result: "Error: no" },
    { type: "tool-call", toolName: "terminal", argsText: '{"command":"ls"}' },
  ];
  assert.deepEqual(toolRunSummary(parts, true), {
    current: "terminal",
    params: "command: ls",
    failed: 1,
  });
  assert.equal(toolRunSummary(parts, false).current, "");
});

test("everyone starts with the logo, and only a picture of one's own replaces it", () => {
  assert.equal(ownPicture(null), null);
  assert.equal(ownPicture("/Sloth%20emojis/large%20sloth%20yay.png"), null);
  assert.equal(ownPicture("/studio/Sloth emojis/a.png"), null);
  assert.equal(
    ownPicture("data:image/png;base64,AA=="),
    "data:image/png;base64,AA==",
  );
  assert.equal(
    readdirSync(new URL("../public", import.meta.url)).includes("Sloth emojis"),
    false,
  );
});

test("Ganjalf opens dark until told otherwise, before and after the first paint", () => {
  assert.match(read("public/theme-boot.js"), /var theme = "dark";/);
  assert.match(
    read("public/theme-boot.js"),
    /localStorage\.getItem\("theme"\) \|\| "dark"/,
  );
  assert.match(
    readSrc("features/settings/stores/theme-store.ts"),
    /DEFAULT_THEME: Theme = "dark"/,
  );
});

test("brand icons carry a version, so browsers drop the old ones", () => {
  const html = read("index.html");
  for (const file of [
    "favicon.svg",
    "favicon.png",
    "apple-touch-icon.png",
    "manifest.webmanifest",
  ]) {
    assert.match(
      html,
      new RegExp(`href="/${file.replace(".", "\\.")}\\?v=\\d+"`),
    );
  }
  const manifest = JSON.parse(read("public/manifest.webmanifest"));
  for (const icon of manifest.icons) assert.match(icon.src, /\?v=\d+$/);
});

test("signals of work keep moving under the app's setting and stop under the computer's", () => {
  const css = readSrc("ganjalf-theme.css");
  assert.match(
    css,
    /html\.force-reduced-motion \.ganjalf-status-busy \{\s*animation-duration: 1\.4s !important;/,
  );
  const still = css.slice(
    css.lastIndexOf("@media (prefers-reduced-motion: reduce)"),
  );
  assert.match(
    still,
    /\.ganjalf-status-busy,[\s\S]*animation: none !important;/,
  );
});

test("the sidebar is a plain list: no section titles, no settings row above the foot", () => {
  const sidebar = readSrc("components/app-sidebar.tsx");
  assert.doesNotMatch(sidebar, /NavHeading|navSections/);
  const menu = sidebar.slice(0, sidebar.indexOf("<SidebarFooter"));
  assert.doesNotMatch(menu, /label=\{t\("shell\.navigation\.settings"\)\}/);
});

test("a call the user refused, or never answered, did not complete", () => {
  const server = read("../backend/state/tool_approvals.py");
  const said = [...server.matchAll(/^TOOL_\w+_MESSAGE = \(?\s*"([^"]+)"/gm)].map((m) => m[1]);
  assert.equal(said.length, 2);
  for (const message of said) {
    assert.equal(toolState({ type: "complete" }, message), "cancelled", message);
  }
  assert.equal(toolState({ type: "complete" }, "The user declined the offer"), "done");
});
