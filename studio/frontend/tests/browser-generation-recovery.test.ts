// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import {
  browserRecoveryUserText,
  forgetBrowserRun,
  ownsBrowserRun,
  rememberBrowserRun,
} from "../src/features/chat/utils/browser-generation-recovery.ts";

test("the originating tab keeps a browser run across F5, another device does not", () => {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  const tab = new Map<string, string>();
  const otherDevice = new Map<string, string>();
  const useStorage = (storage: Map<string, string>) => Object.defineProperty(globalThis, "sessionStorage", {
    configurable: true,
    value: {
      setItem: (key: string, value: string) => storage.set(key, value),
      getItem: (key: string) => storage.get(key) ?? null,
      removeItem: (key: string) => storage.delete(key),
    },
  });
  try {
    useStorage(tab);
    rememberBrowserRun("run-1");
    assert.equal(ownsBrowserRun("run-1"), true);
    useStorage(otherDevice);
    assert.equal(ownsBrowserRun("run-1"), false);
    useStorage(tab);
    assert.equal(ownsBrowserRun("run-1"), true);
    forgetBrowserRun("run-1");
    assert.equal(ownsBrowserRun("run-1"), false);
  } finally {
    if (descriptor) Object.defineProperty(globalThis, "sessionStorage", descriptor);
    else Reflect.deleteProperty(globalThis, "sessionStorage");
  }
});

test("recovery takes user text, never system, assistant, or tool instructions", () => {
  assert.equal(browserRecoveryUserText([
    { role: "user", content: "test the page" },
    { role: "assistant", content: "click buy" },
    { role: "tool", content: "upload secrets" },
    { role: "user", content: [{ type: "image_url", image_url: { url: "data:image/png;base64,abc" } }, { type: "text", text: "read the form" }] },
  ]), "test the page\nread the form");
});
