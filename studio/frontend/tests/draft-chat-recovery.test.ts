// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import {
  draftChatEntry,
  rememberSavedDraftChat,
  recoverSavedDraftChat,
} from "../src/features/chat/utils/draft-chat-recovery.ts";
import { readSrc } from "./helpers/kit.ts";

test("the first saved thread reopens from exactly the same history entry after F5", () => {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  const tab = new Map<string, string>();
  const otherTab = new Map<string, string>();
  const storage = (map: Map<string, string>) => Object.defineProperty(globalThis, "sessionStorage", {
    configurable: true, value: {
      getItem: (key: string) => map.get(key) ?? null,
      setItem: (key: string, value: string) => map.set(key, value),
    },
  });
  const a = draftChatEntry("account-a", "entry-a", "/chat", "");
  const b = draftChatEntry("account-a", "entry-b", "/chat", "");
  const otherAccount = draftChatEntry("account-b", "entry-a", "/chat", "");
  const project = draftChatEntry("account-a", "entry-p", "/chat", "?project=p");
  try {
    storage(tab);
    assert.ok(a && b && project);
    assert.equal(recoverSavedDraftChat(a), null);
    rememberSavedDraftChat(a, a, "__LOCALID_saved", "document-1");
    assert.equal(recoverSavedDraftChat(a, "document-1"), null);
    assert.equal(recoverSavedDraftChat(a, "document-2"), "__LOCALID_saved");
    assert.equal(recoverSavedDraftChat(b), null);
    assert.equal(recoverSavedDraftChat(otherAccount), null);
    // A delayed append finishing after navigation does not overwrite the record.
    rememberSavedDraftChat(a, b, "late-thread");
    assert.equal(recoverSavedDraftChat(a, "document-2"), "__LOCALID_saved");
    assert.equal(recoverSavedDraftChat(b), null);
    storage(otherTab);
    assert.equal(recoverSavedDraftChat(a), null);
    storage(tab);
    rememberSavedDraftChat(project, project, "__LOCALID_project", "document-2");
    assert.equal(recoverSavedDraftChat(project, "document-3"), "__LOCALID_project");
    assert.equal(recoverSavedDraftChat(a), null);
    assert.equal(recoverSavedDraftChat(draftChatEntry("account-a", "entry-p", "/chat", "?project=other")), null);
  } finally {
    if (descriptor) Object.defineProperty(globalThis, "sessionStorage", descriptor);
    else Reflect.deleteProperty(globalThis, "sessionStorage");
  }
});

test("saved routes, compare views, query drafts, non-chat routes and unauthenticated entries are excluded", () => {
  for (const search of ["?thread=x", "?compare=x", "?q=hello"]) {
    assert.equal(draftChatEntry("a", "e", "/chat", search), null);
  }
  assert.equal(draftChatEntry("a", "e", "/settings", ""), null);
  assert.equal(draftChatEntry(null, "e", "/chat", ""), null);
  assert.equal(draftChatEntry("a", undefined, "/chat", ""), null);
  assert.ok(draftChatEntry("a", "e", "/chat", "?new=n"));
});

test("only a saved foreground user message records the hint, after authentication before route recovery", () => {
  const runtime = readSrc("features/chat/runtime-provider.tsx");
  const append = runtime.slice(runtime.indexOf("append({ parentId, message }"));
  assert.match(append, /const draftEntry = message.role === "user"/);
  assert.match(append, /await saveStoredChatMessage\([\s\S]*?if \(draftEntry && !isThreadIncognito\(remoteId\)/);
  assert.match(append, /activeThreadId === remoteId\) \{\s*rememberSavedDraftChat\(/);
  const route = readSrc("app/routes/chat.tsx");
  assert.ok(route.indexOf("await requireAuth") < route.lastIndexOf("recoverSavedDraftChat("));
  assert.match(route, /if \(preload \|\| abortController.signal.aborted\) return;/);
  assert.match(route, /search: \{ thread: saved,/);
});
