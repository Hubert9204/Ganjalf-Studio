// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function api(response: Response) {
  const calls: { url: string; init: RequestInit; options: { retryNetworkErrors: boolean } }[] = [];
  const client = loadWithStubs<{
    projectPath: (id: string) => string;
    creative: <T>(path: string, method?: string, data?: unknown, signal?: AbortSignal) => Promise<T>;
  }>(new URL("../src/features/creative/api.ts", import.meta.url), {
    "@/features/auth": {
      authFetch: async (url: string, init: RequestInit, options: { retryNetworkErrors: boolean }) => {
        calls.push({ url, init, options });
        return response;
      },
    },
    "@/lib/format-fastapi-error": { formatFastApiDetail: (value: unknown) => String(value) },
  });
  return { client, calls };
}

test("creative mutations are authenticated and never retried automatically", async () => {
  const { client, calls } = api(Response.json({ approved: true }));
  const path = client.projectPath("project / #1");
  const payload = { request_token: "r", expect: "sha" };
  assert.deepEqual(await client.creative(path + "/pipeline/approve", "POST", payload), { approved: true });
  assert.equal(calls[0].url, "/api/creative/projects/project%20%2F%20%231/pipeline/approve");
  assert.equal(calls[0].init.body, JSON.stringify(payload));
  assert.equal(calls[0].options.retryNetworkErrors, false);
});

test("creative reads can reconnect and expose conflicts to the UI", async () => {
  const { client, calls } = api(Response.json({ detail: "storyboard changed" }, { status: 409 }));
  const controller = new AbortController();
  await assert.rejects(client.creative("/projects/p", "GET", undefined, controller.signal), {
    status: 409, message: "storyboard changed",
  });
  assert.equal(calls[0].init.signal, controller.signal);
  assert.equal(calls[0].options.retryNetworkErrors, true);
});
