// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: "Install all" and "Install selected" in Creative Studio, and its row in the sidebar.
import assert from "node:assert/strict";
import test from "node:test";
import { canInstall, chosen, toInstall, type Installable } from "../src/features/creative/app-installs.ts";
import { readSrc } from "./helpers/kit.ts";

const app = (name: string, more: Partial<Installable> = {}): Installable => ({
  app: name, available: false, installed: false, installable: true, ...more,
});
const idle = { now: null, waiting: [], done: [], failed: {}, running: false };

test("all means what is missing and can be installed here", () => {
  const apps = [
    app("filmcraft", { available: true }), // the system's own
    app("ffmpeg", { installable: undefined }),
    app("soundcraft"),
    app("photocraft", { installed: true }),
    app("effectcraft", { installable: false }),
    app("vectorcraft", { checking: true }),
  ];
  assert.deepEqual(toInstall(apps, idle), ["soundcraft"]);
  assert.equal(canInstall(app("filmcraft")), true);
});

test("the realistic models are offered only when the game tools come with them", () => {
  const pack = app("gamekit-real", { installable: false });
  assert.deepEqual(toInstall([app("gamekit"), pack], idle), ["gamekit", "gamekit-real"]);
  assert.deepEqual(toInstall([app("gamekit", { installable: false }), pack], idle), []);
  assert.deepEqual(
    toInstall([app("gamekit", { installed: true }), { ...pack, installable: true }], null),
    ["gamekit-real"],
  );
});

test("what is in the queue is not asked for again", () => {
  const apps = [app("soundcraft"), app("photocraft"), app("effectcraft")];
  const queue = { ...idle, running: true, now: "soundcraft", waiting: ["photocraft"] };
  assert.deepEqual(toInstall(apps, queue), ["effectcraft"]);
});

test("the selected ones are only those still possible, in the order shown", () => {
  assert.deepEqual(chosen(["a", "b", "c"], new Set(["c", "gone", "a"])), ["a", "c"]);
  assert.deepEqual(chosen(["a"], new Set()), []);
});

test("the row is the owner's, in the sidebar, its settings and the palette", () => {
  assert.match(readSrc("components/app-sidebar.tsx"), /\.filter\(\(item\) => isOwner \|\| item\.id !== "creative"\)/);
  assert.match(
    readSrc("features/settings/components/sidebar-nav-customizer.tsx"),
    /\.filter\(\(item\) => isOwner \|\| item\.id !== "creative"\)/,
  );
  assert.match(readSrc("components/command-palette.tsx"), /\{isOwner && \(\s*<PaletteItem\s*onSelect=\{runAndClose\(\(\) => void navigate\(\{ to: "\/creative" \}\)\)\}/);
});
