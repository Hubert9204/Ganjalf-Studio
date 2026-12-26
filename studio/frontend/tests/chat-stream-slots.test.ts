// SPDX-License-Identifier: AGPL-3.0-only
/** Ganjalf: six chats writing at once held the browser's six connections, and the page could not even be reloaded. */

import assert from "node:assert/strict";
import { register } from "node:module";
import test, { afterEach } from "node:test";

import type { ChatGenerationRun } from "../src/features/chat/api/chat-generation-api.ts";
import {
  installLocalStorageFake,
  registerBundlerResolver,
} from "./helpers/kit.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);
registerBundlerResolver();
installLocalStorageFake();

const originalFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = originalFetch;
});

const { followChatGenerationRun } = await import(
  "../src/features/chat/api/chat-generation-api.ts"
);
const { MAX_OPEN_STREAMS, STREAM_TURN_MS, takeStreamSlot } = await import(
  "../src/features/chat/api/stream-slots.ts"
);

const LAST = 60;
const run = (id: string, seq: number): ChatGenerationRun => ({
  id,
  threadId: `thread-${id}`,
  userMessageId: "user-1",
  assistantMessageId: "assistant-1",
  requestHash: "hash",
  requestPayload: { model: "local", messages: [], stream: true, max_tokens: 8 },
  status: seq >= LAST ? "completed" : "running",
  cancelRequested: false,
  lastEventSeq: seq,
  finishReason: null,
  error: null,
  createdAt: 1,
  startedAt: 1,
  completedAt: null,
  updatedAt: seq,
});

/** A server whose answers go on by themselves, one event every 200 ms, whoever is listening. */
function serverOfAnswers() {
  const started = Date.now();
  const now = () => Math.min(LAST, Math.floor((Date.now() - started) / 200));
  const state = { open: 0, most: 0 };
  globalThis.fetch = ((input: RequestInfo | URL) => {
    const url = String(input);
    const id = /chat-runs\/([^/?]+)/.exec(url)?.[1] ?? "";
    if (!url.includes("/events")) {
      return Promise.resolve(Response.json(run(id, now())));
    }
    let cursor = Number(/after=(\d+)/.exec(url)?.[1]);
    let timer: ReturnType<typeof setInterval>;
    state.open += 1;
    state.most = Math.max(state.most, state.open);
    const close = () => {
      clearInterval(timer);
      state.open -= 1;
    };
    return Promise.resolve(
      new Response(
        new ReadableStream({
          start(controller) {
            timer = setInterval(() => {
              while (cursor < now()) {
                cursor += 1;
                const event = {
                  seq: cursor,
                  type: cursor === LAST ? "terminal" : "chunk",
                  payload: {},
                  run: run(id, cursor),
                };
                controller.enqueue(
                  new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`),
                );
              }
              if (cursor >= LAST) {
                close();
                controller.close();
              }
            }, 50);
          },
          cancel: close,
        }),
        { headers: { "content-type": "text/event-stream" } },
      ),
    );
  }) as typeof fetch;
  return state;
}

test("seven answers at once never hold more than their streams, and none loses an event", async () => {
  const state = serverOfAnswers();
  const seen = await Promise.all(
    Array.from({ length: 7 }, async (_, index) => {
      const events: number[] = [];
      for await (const update of followChatGenerationRun(`run-${index}`, {
        initialRun: run(`run-${index}`, 0),
        replayFrom: 0,
      })) {
        if (update.event) events.push(update.event.seq);
      }
      return events;
    }),
  );
  assert.ok(state.most <= MAX_OPEN_STREAMS, `${state.most} streams were open`);
  assert.equal(state.open, 0);
  const all = Array.from({ length: LAST }, (_, index) => index + 1);
  for (const events of seen) assert.deepEqual(events, all);
});

test("alone, or two together, nobody is asked to leave", async () => {
  let asked = 0;
  const slots = [
    await takeStreamSlot(() => (asked += 1)),
    await takeStreamSlot(() => (asked += 1)),
  ];
  await new Promise((resolve) => setTimeout(resolve, STREAM_TURN_MS + 300));
  assert.equal(asked, 0);
  for (const slot of slots) slot.release();
});

test("a chat that is stopped while it waits leaves the queue", async () => {
  const slots = [
    await takeStreamSlot(() => undefined),
    await takeStreamSlot(() => undefined),
  ];
  const stopped = new AbortController();
  const waiting = takeStreamSlot(() => undefined, stopped.signal);
  stopped.abort(new Error("stopped"));
  await assert.rejects(waiting, /stopped/);
  for (const slot of slots) slot.release();
  const again = await Promise.all([
    takeStreamSlot(() => undefined),
    takeStreamSlot(() => undefined),
  ]);
  for (const slot of again) slot.release();
});
