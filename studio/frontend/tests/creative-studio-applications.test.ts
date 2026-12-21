// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import { createElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function renderApps(grants?: { gpu: boolean; outsideProject: string[] }, engine?: "auto" | "filmcraft" | "ffmpeg") {
  const app = {
    app: "ffmpeg", available: true, capabilities: {},
    problems: [], ...(grants ? { grants } : {}),
  };
  let firstState = true;
  const ui = loadWithStubs<{
    ApplicationsPanel: (props: { path: string; tr: (en: string) => string; engine?: "auto" | "filmcraft" | "ffmpeg"; onEngineChange?: () => void }) => ReactNode;
  }>(new URL("../src/features/creative/settings-panels.tsx", import.meta.url), {
    "react/jsx-runtime": jsxRuntime,
    react: {
      useState: (initial: unknown) => {
        const value = firstState ? [app] : initial;
        firstState = false;
        return [value, () => {}];
      },
      useEffect: () => {},
    },
    "@/features/devices": { useDevices: () => ({}) },
    "@/features/chat": {},
    "./api": {},
    "./ui": {
      Panel: ({ title, children }: { title: string; children: ReactNode }) =>
        createElement("section", null, title, children),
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
