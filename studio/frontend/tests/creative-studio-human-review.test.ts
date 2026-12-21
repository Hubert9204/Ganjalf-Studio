// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import { createElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import type { ReviewRequest } from "../src/features/creative/api";

function renderReview(evidence: Record<number, string>, answered = false, busy = false) {
  let first = true;
  const ui = loadWithStubs<{
    HumanReview: (props: { request: ReviewRequest; path: string; tr: (en: string) => string; busy: boolean; submit: (value: Record<number, string>) => void }) => ReactNode;
  }>(new URL("../src/features/creative/creative-page.tsx", import.meta.url), {
    "react/jsx-runtime": jsxRuntime,
    react: {
      useState: (initial: unknown) => {
        const value = first ? evidence : initial;
        first = false;
        return [value, () => {}];
      },
      useEffect: () => {},
    },
    "@tanstack/react-router": {},
    "@/features/auth": {},
    "@/features/chat": {},
    "@/i18n": {},
    "@/components/ui/button": {},
    "./api": {},
    "./settings-panels": {},
    "./ui": {
      Panel: ({ title, children }: { title: string; children: ReactNode }) =>
        createElement("section", null, title, children),
      Notice: ({ children }: { children: ReactNode }) => createElement("p", null, children),
      Action: ({ children, disabled }: { children: ReactNode; disabled: boolean }) =>
        createElement("button", { disabled }, children),
      inputClass: "",
    },
  });
  return renderToStaticMarkup(createElement(ui.HumanReview, {
    request: {
      token: "sealed", draft_sha: "hash", answered,
      pending: [{ id: 2, rule: "Consent", reason: "Not recorded" }, { id: 3, rule: "Source", reason: "Not verified" }],
    },
    path: "/projects/p", tr: en => en, busy, submit: () => {},
  }));
}

test("all missing rules require specific evidence before owner confirmation", () => {
  const incomplete = renderReview({ 2: "confirmed", 3: " " });
  assert.match(incomplete, /Consent/);
  assert.match(incomplete, /Source/);
  assert.match(incomplete, /Preview \/ download/);
  assert.match(incomplete, /<button disabled="">Confirm my evidence for this draft<\/button>/);
  assert.match(renderReview({ 2: "confirmed", 3: "checked" }), /<button>Confirm my evidence for this draft<\/button>/);
  assert.match(renderReview({ 2: "confirmed", 3: "checked" }, false, true), /<button disabled="">Confirm my evidence for this draft<\/button>/);
});

test("answered evidence asks the owner to resume rather than confirm again", () => {
  const html = renderReview({}, true);
  assert.match(html, /Evidence recorded/);
  assert.doesNotMatch(html, /Confirm my evidence for this draft|<textarea/);
});
