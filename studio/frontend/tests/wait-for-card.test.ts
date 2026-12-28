// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();

const { StoppedWaitingError, cardBusyFor, whenCardIsFree } = await import("../src/lib/wait-for-card.ts");
const { LoadRequestError } = await import("../src/lib/multi-model-refusal.ts");
const { toolStatusText } = await import("../src/features/chat/utils/tool-status.ts");

const src = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");
const busy = () => new LoadRequestError("Another account is generating", 409, { "retry-after": "2" });
const quick = { pause: 0 };

test("a load refused because the card is busy is asked again until it goes through", async () => {
  let tries = 0;
  let waits = 0;
  const answer = await whenCardIsFree(
    async () => {
      tries += 1;
      if (tries < 4) throw busy();
      return "loading";
    },
    { wanted: () => true, waiting: () => (waits += 1), ...quick },
  );
  assert.deepEqual([answer, tries, waits], ["loading", 4, 3]);
});

test("cancelling ends the wait without another try and without a failure to report", async () => {
  let tries = 0;
  let wanted = true;
  await assert.rejects(
    whenCardIsFree(
      async () => {
        tries += 1;
        throw busy();
      },
      { wanted: () => wanted, waiting: () => (wanted = false), ...quick },
    ),
    StoppedWaitingError,
  );
  assert.equal(tries, 1);
});

test("a refusal that waiting cannot change is reported at once", async () => {
  // "Keep multiple models loaded: Always" is a 409 too, without Retry-After.
  for (const failure of [
    new LoadRequestError("is set to Always", 409, { "x-unsloth-refusal": "multi-model-always" }),
    new LoadRequestError("bad file", 400, {}),
    new Error("offline"),
  ]) {
    assert.equal(cardBusyFor(failure), null);
    let waits = 0;
    await assert.rejects(
      whenCardIsFree(async () => { throw failure; }, { wanted: () => true, waiting: () => (waits += 1), ...quick }),
      failure,
    );
    assert.equal(waits, 0);
  }
});

test("the chat model says it in the body of its refusal", () => {
  const refused = (detail: unknown, status = 409) => Object.assign(new Error("x"), { status, detail });
  assert.equal(cardBusyFor(refused({ error: "gpu_busy", retry_after: 5 })), 5);
  assert.equal(cardBusyFor(refused({ error: "gpu_busy", retry_after: 120 })), 15);
  assert.equal(cardBusyFor(refused({ error: "active_generations" })), null);
  assert.equal(cardBusyFor(refused("no")), null);
  assert.equal(cardBusyFor(refused({ error: "gpu_busy" }, 500)), null);
  const hook = src("features/chat/hooks/use-chat-model-runtime.ts");
  assert.match(hook, /wanted: \(\) => !abortCtrl\.signal\.aborted,\s+waiting: sayWaiting,/);
});

test("a chat model asked for while the card is busy waits, with the refusal as the server writes it", async () => {
  // Seen live: gpu_busy_route sends the body flat, without `detail` around it, and the chat gave up at once.
  const flat = { error: "gpu_busy", message: "Another account is generating.", retry_after: 2 };
  const answers = [
    { ok: false, status: 409, json: async () => flat },
    { ok: true, status: 200, json: async () => ({ model: "a/b" }) },
  ];
  const nothing = () => new Proxy({}, { get: () => () => undefined });
  const names = [...src("features/chat/api/chat-api.ts").matchAll(/from "([^"]+)"/g)].map((found) => found[1]);
  const api = loadWithStubs<{ loadModel: (body: object, how: object) => Promise<{ model: string }> }>(
    new URL("../src/features/chat/api/chat-api.ts", import.meta.url),
    {
      ...Object.fromEntries(names.map((name) => [name, nothing()])),
      "@/features/auth": { authFetch: async () => answers.shift() },
      "@/features/hf-auth": { prepareHfTokenForUse: async () => ({ proceed: true, token: null }) },
      "@/lib/format-fastapi-error": { formatApiErrorBody: () => flat.message },
      "@/lib/model-lifecycle-events": { withModelLoadNotice: (_: string, __: string, load: () => unknown) => load() },
    },
  );
  let waits = 0;
  const turn = (load: () => Promise<unknown>) =>
    whenCardIsFree(load, { wanted: () => true, waiting: () => (waits += 1), ...quick });
  assert.equal((await api.loadModel({ model_path: "a/b" }, { turn })).model, "a/b");
  assert.equal(waits, 1);
});

test("every place that loads a model on the card waits: chat, automatic, compare, voice", () => {
  const places: [string, number][] = [
    ["features/chat/hooks/use-chat-model-runtime.ts", 1],
    ["features/chat/api/chat-adapter.ts", 2],
    ["features/chat/shared-composer.tsx", 1],
    ["features/audio/hooks/use-audio-model-slot.ts", 1],
  ];
  for (const [path, times] of places) {
    assert.equal(src(path).match(/whenCardIsFree\(load,/g)?.length, times, path);
  }
});

test("Images and Video wait on their own load notice, and a cancelled wait is no error", () => {
  for (const path of ["features/images/images-page.tsx", "features/video/video-page.tsx"]) {
    const page = src(path);
    assert.match(page, /\}, \{\s+\/\/ [^\n]+\s+wanted: \(\) => startSeq === cancelSeq\.current && startLoad === loadSeq\.current,\s+waiting: \(\) => loadToast\.update\(WAITING_PROGRESS\)/);
    assert.match(page, /= inTurn\(start(?:Image|Video)Load\);/);
    assert.match(page, /if \(failure instanceof StoppedWaitingError\) return;/);
    assert.match(page, /if \(err instanceof StoppedWaitingError && startLoad !== loadSeq\.current\) return settle\(false\);/);
  }
});

test("what a load says of itself has a text in every language", async () => {
  const dir = new URL("../src/i18n/locales/", import.meta.url);
  const { en } = await import("../src/i18n/locales/en.ts");
  const english = en.modelLoad as Record<string, string>;
  const map = src("i18n/phrases.ts");
  for (const [key, text] of Object.entries(english)) {
    assert.match(map, new RegExp(`: "modelLoad\\.${key}",`));
    assert.ok(map.includes(text), text);
  }
  for (const file of readdirSync(dir)) {
    if (file === "en.ts") continue;
    const locale = Object.values(await import(new URL(file, dir).href))[0] as { modelLoad: Record<string, string> };
    for (const [key, text] of Object.entries(english)) assert.notEqual(locale.modelLoad[key], text, `${file} ${key}`);
  }
});

test("the wait for an approval is said in the user's language", () => {
  const t = () => "In attesa di approvazione";
  assert.equal(toolStatusText("Waiting for approval: command", t), "In attesa di approvazione…");
  assert.equal(toolStatusText("Waiting for approval: generate_image", t), "In attesa di approvazione: generate_image");
});
