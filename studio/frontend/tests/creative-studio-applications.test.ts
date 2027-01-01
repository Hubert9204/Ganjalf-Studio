// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import { createElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";
import * as appInstalls from "../src/features/creative/app-installs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function renderApps(grants?: { gpu: boolean; outsideProject: string[] }, engine?: "auto" | "filmcraft" | "ffmpeg", specialty?: { app: string; installed: boolean; installable: boolean; restricted: boolean; available: boolean }, loaded = false) {
  const app = {
    app: "ffmpeg", available: true, capabilities: {},
    problems: [], ...(grants ? { grants } : {}), ...specialty,
  };
  let firstState = true;
  const ui = loadWithStubs<{
    ApplicationsPanel: (props: { path: string; tr: (en: string) => string; engine?: "auto" | "filmcraft" | "ffmpeg"; onEngineChange?: () => void }) => ReactNode;
  }>(new URL("../src/features/creative/settings-panels.tsx", import.meta.url), {
    "react/jsx-runtime": jsxRuntime,
    react: {
      useState: (initial: unknown) => {
        const value = firstState ? [app] : loaded && typeof initial === "boolean" ? !initial : initial; // loaded, and no longer busy
        firstState = false;
        return [value, () => {}];
      },
      useEffect: () => {},
    },
    "@/features/devices": { useDevices: () => ({}) },
    "@/features/chat": {},
    "./api": {},
    "./app-installs": appInstalls,
    "./ui": {
      Panel: ({ title, children, action }: { title: string; children: ReactNode; action?: ReactNode }) =>
        createElement("section", null, title, action, children),
      Notice: ({ children }: { children: ReactNode }) => createElement("p", null, children),
      Field: ({ label, children }: { label: string; children: ReactNode }) =>
        createElement("label", null, label, children),
      Action: ({ children, disabled }: { children: ReactNode; disabled: boolean }) =>
        createElement("button", { disabled }, children),
      inputClass: "",
    },
  });
  return renderToStaticMarkup(createElement(ui.ApplicationsPanel, {
    path: "/projects/p", tr: en => en, engine, onEngineChange: engine ? () => {} : undefined,
  }));
}

test("application listing without grant metadata does not crash or offer to overwrite permissions", () => {
  const html = renderApps();
  assert.match(html, /FFmpeg/);
  assert.match(html, /Permissions unavailable/);
  assert.doesNotMatch(html, /Save permissions|Allow GPU for this app/);
});

test("application listing with persisted grants shows actual values", () => {
  const html = renderApps({ gpu: true, outsideProject: ["/media/library"] });
  assert.match(html, /Save permissions/);
  assert.match(html, /type="checkbox"[^>]*checked=""/);
  assert.match(html, /\/media\/library/);
  assert.doesNotMatch(html, /Permissions unavailable/);
});

test("timeline engine selector displays the saved project preference", () => {
  const html = renderApps(undefined, "ffmpeg");
  assert.match(html, /Timeline engine/);
  assert.match(html, /<option value="ffmpeg" selected="">FFmpeg<\/option>/);
  assert.match(html, /no silent fallback/);
});


test("specialty apps have real labels and install buttons but no broad grants", () => {
  for (const app of ["SoundCraft", "PhotoCraft", "EffectCraft"]) {
    const html = renderApps(undefined, undefined, {app: app.toLowerCase(), installed: false, installable: true, restricted: true, available: false});
    assert.match(html, new RegExp(app));
    assert.match(html, /Install pinned version/);
    assert.match(html, /project media only/);
    assert.doesNotMatch(html, /Save permissions|Allow GPU for this app/);
    const failed = renderApps(undefined, undefined, {app: app.toLowerCase(), installed: true, installable: true, restricted: true, available: false});
    assert.match(failed, /Unavailable/);
    assert.doesNotMatch(failed, /Install pinned version/);
  }
});

test("what is missing can be installed all together, and the selected ones only once some are", () => {
  const missing = { app: "soundcraft", installed: false, installable: true, restricted: true, available: false };
  const html = renderApps(undefined, undefined, missing, true);
  assert.match(html, /<button>Install all \(1\)<\/button>/);
  assert.match(html, /<button disabled="">Install selected \(0\)<\/button>/);
  assert.match(html, /<input type="checkbox"[^>]*\/>SoundCraft/);
  const none = renderApps(undefined, undefined, { ...missing, installed: true, available: true }, true);
  assert.doesNotMatch(none, /Install all|Install selected/);
});
