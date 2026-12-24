// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { engineFailureKey } from "../src/features/chat/utils/engine-failure.ts";

const messages = {
  "chatUi.engineCrashed":
    "Lost connection to the model server. It may have crashed -- try reloading the model.",
  "chatUi.engineStalled":
    "The model stopped producing tokens before the response completed. Try stopping and retrying, or reduce max tokens.",
  "chatUi.engineNoFirstToken":
    "The model did not produce a first token within the waiting limit. For a local GGUF model, increase",
  "chatUi.engineTimeout":
    "Timed out communicating with the model server. Try again shortly.",
};

test("a crash, a freeze, a late first word and a timeout are told apart", () => {
  for (const [key, message] of Object.entries(messages)) {
    assert.equal(engineFailureKey(message), key);
  }
  assert.equal(engineFailureKey("An internal error occurred"), "chatUi.engineInternal");
  assert.equal(engineFailureKey("An internal error occurred: only 2 images"), null);
  assert.equal(engineFailureKey("llama-server error: x"), null);
  assert.equal(engineFailureKey(undefined), null);
});

test("they begin as the server writes them", () => {
  const source = readFileSync(
    new URL("../../backend/routes/inference.py", import.meta.url),
    "utf8",
  );
  for (const start of [
    "Lost connection to the model server.",
    "The model stopped producing tokens",
    "The model did not produce a first token",
    "Timed out communicating with the model server.",
  ]) {
    assert.ok(source.includes(start), start);
  }
});
