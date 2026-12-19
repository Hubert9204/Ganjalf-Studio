// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: QA O-020 (an Eject or a closed page is not a server stop) and B-005 (after a restart the
// reply says it was cut, not that "another device" stopped).

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const NOTICE = readSrc("features/agent-work/interrupted-notice.tsx");
const THREAD = readSrc("components/assistant-ui/thread.tsx");
const EN = readSrc("i18n/locales/en.ts");
const IT = readSrc("i18n/locales/it.ts");

test("an interrupted plan names its real cause when the backend gave one", () => {
  assert.match(NOTICE, /if \(error === "the model was unloaded"\) return "reasonUnloaded";/);
  assert.match(NOTICE, /if \(error === "the chat that ran the plan was closed"\) return "reasonChatClosed";/);
  assert.match(NOTICE, /t\("agentWork\.interrupted\.planTextBecause", \{/);
  assert.match(EN, /planTextBecause: "The plan stopped before the end because \{reason\}\./);
  assert.match(IT, /reasonUnloaded: "il modello è stato scaricato"/);
});

test("a reply the server is not generating says it was interrupted", () => {
  const continuation = readSrc("features/chat/utils/continuation.ts");
  const runtime = readSrc("features/chat/runtime-provider.tsx");
  assert.doesNotMatch(THREAD, /Generating on another device|LiveElsewhereNotice/);
  assert.match(runtime, /stripLegacyStreamMetadata\(\(m.metadata/);
  assert.match(continuation, /reason: "error", error: INTERRUPTED_REPLY_MESSAGE/);
});
