// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import { createElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import type { Asset, ReviewRequest, VariantDraft, VoiceConsentRequest } from "../src/features/creative/api";

function loadUi(evidence: Record<number, string> = {}) {
  let first = true;
  return loadWithStubs<{
    AssetCard: (props: { asset: Asset; path: string; tr: (en: string) => string }) => ReactNode;
    VariantsPanel: (props: { drafts: VariantDraft[]; path: string; tr: (en: string) => string }) => ReactNode;
    VoiceConsent: (props: { request: VoiceConsentRequest; tr: (en: string) => string; busy: boolean; submit: () => void }) => ReactNode;
    HumanReview: (props: { request: ReviewRequest; path: string; tr: (en: string) => string; busy: boolean; submit: (value: Record<number, string>) => void }) => ReactNode;
  }>(new URL("../src/features/creative/creative-page.tsx", import.meta.url), {
    "react/jsx-runtime": jsxRuntime,
    react: {
      useState: (initial: unknown) => {
        const value = first && typeof initial === "object" ? evidence : initial;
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
}

function renderReview(evidence: Record<number, string>, answered = false, busy = false) {
  const ui = loadUi(evidence);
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


test("saved voice authorization is explicit and independent of quality approval", () => {
  const ui = loadUi();
  const render = (answered: boolean, busy = false) => renderToStaticMarkup(createElement(ui.VoiceConsent, {
    request: { scope: "scope", selections: ["saved:Test voice"], takes: 5, answered, decided_at: answered ? 1 : null },
    tr: en => en, busy, submit: () => {},
  }));
  assert.match(render(false), /Test voice · 5 recorded takes/);
  assert.match(render(false), /not approval of any quality check/);
  assert.match(render(false), /<button>I authorize these voice takes for this project<\/button>/);
  assert.match(render(false, true), /<button disabled="">I authorize/);
  assert.match(render(true), /Authorization recorded for these takes/);
  assert.doesNotMatch(render(true), /<button/);
});

test("each variant says what its own quality control found, and nothing of the main film", () => {
  const ui = loadUi();
  const draft: VariantDraft = { sequence: "vertical", size: "720x1280", app: "filmcraft", status: "draft", qc: "not_reviewed", stale: true, preview: true, film: "renders/variants/vertical/draft.mp4", bytes: 42, sha256: "hash" };
  const failed: VariantDraft = { ...draft, sequence: "square", framing: "cover", status: "failed", stale: false, preview: false, error: "Render unavailable" };
  const html = renderToStaticMarkup(createElement(ui.VariantsPanel, { path: "/projects/p", tr: en => en, drafts: [draft, failed] }));
  assert.match(html, /FilmCraft/);
  assert.match(html, /720x1280/);
  assert.match(html, /Whole picture/);
  assert.match(html, /Fills the frame, following the subject/);
  assert.match(html, /quality not checked yet/);
  const say = (qc: VariantDraft["qc"]) => renderToStaticMarkup(createElement(ui.VariantsPanel, { path: "/projects/p", tr: en => en, drafts: [{ ...draft, qc }] }));
  assert.match(say("passed"), /Its own quality control passed/);
  assert.match(say("failed"), /did not pass/);
  assert.match(say("incomplete"), /review was not finished/);
  assert.match(html, /From earlier production settings/);
  assert.match(html, /Render unavailable/);
  assert.equal((html.match(/Preview \/ download/g) ?? []).length, 1);
  assert.doesNotMatch(html, /Confirm my evidence|Delivered versions/);
});


test("registered specialty media displays provenance and editable project", () => {
  const ui = loadUi();
  const asset: Asset = {
    id: "photocraft-qa", path: "assets/generated/photocraft-qa/image.png",
    kind: "image", origin: "generated",
    processing: { app: "photocraft", version: "0.24.6", capability: "photo.sharpen",
      editable: "assets/generated/photocraft-qa/image.pcraft", inputs: [] },
  };
  const html = renderToStaticMarkup(createElement(ui.AssetCard, { asset, path: "/projects/p", tr: en => en }));
  assert.match(html, /Processed with.*photocraft.*0.24.6/);
  assert.match(html, /photo.sharpen/);
  assert.match(html, /Editable project.*image.pcraft/);
  assert.match(html, /Asset ID.*photocraft-qa/);
  assert.match(html, /Preview \/ download/);
});
