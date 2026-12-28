// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import test from "node:test";

import { fetchThatCanWait } from "../src/features/auth/late-answer.ts";

async function ask(page: string, answer: Response, method = "POST") {
  const before = { fetch: globalThis.fetch, location: globalThis.location };
  let sent = new Headers();
  globalThis.fetch = async (_input, init) => {
    sent = new Headers(init?.headers);
    return answer;
  };
  Object.defineProperty(globalThis, "location", { value: new URL(page), configurable: true });
  try {
    const response = await fetchThatCanWait("/api/inference/images/generate", {
      method,
      headers: { Authorization: "Bearer x" },
    });
    return { response, sent };
  } finally {
    globalThis.fetch = before.fetch;
    Object.defineProperty(globalThis, "location", { value: before.location, configurable: true });
  }
}

function late(status: number, body: string, type = "application/json") {
  const whole = { status, headers: [["content-type", type]], body: btoa(body) };
  return new Response(`: still here\n\n: still here\n\ndata: ${JSON.stringify(whole)}\n\n`, {
    headers: { "x-ganjalf-late": "1" },
  });
}

test("a late answer reads as the answer", async () => {
  const { response, sent } = await ask("https://a.example", late(200, '{"images":[1]}'));
  assert.equal(sent.get("x-ganjalf-waits"), "1");
  assert.equal(sent.get("authorization"), "Bearer x");
  assert.equal(response.ok, true);
  assert.deepEqual(await response.json(), { images: [1] });
});

test("a late refusal is still a refusal, and bytes stay bytes", async () => {
  const refused = (await ask("https://a.example", late(409, '{"detail":"no"}'))).response;
  assert.equal(refused.status, 409);
  assert.deepEqual(await refused.json(), { detail: "no" });
  const sound = (await ask("https://a.example", late(200, "\xff\x00\xfe", "audio/wav"))).response;
  assert.deepEqual([...new Uint8Array(await sound.arrayBuffer())], [255, 0, 254]);
  assert.equal(sound.headers.get("content-type"), "audio/wav");
});

test("a connection lost half way is an error, not an empty answer", async () => {
  const cut = new Response(": still here\n\n", { headers: { "x-ganjalf-late": "1" } });
  await assert.rejects(ask("https://a.example", cut), TypeError);
});

test("on the computer itself nothing is asked, and a prompt answer is left alone", async () => {
  for (const page of ["http://localhost:8888", "https://localhost:8888", "http://192.168.1.5:8888"]) {
    assert.equal((await ask(page, new Response("{}"))).sent.has("x-ganjalf-waits"), false);
  }
  assert.equal((await ask("https://a.example", new Response("{}"), "GET")).sent.has("x-ganjalf-waits"), false);
  const prompt = new Response("{}", { status: 201 });
  assert.equal((await ask("https://a.example", prompt)).response, prompt);
});
