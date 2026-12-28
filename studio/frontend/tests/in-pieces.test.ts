// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import test from "node:test";

import { fetchInPieces, packed, sizeOf } from "../src/features/auth/in-pieces.ts";

const NONE = [0, 0, 0];
const URL_ = "https://a.example/api/rag/projects/1/documents";

function form(size: number): FormData {
  const made = new FormData();
  const bytes = new Uint8Array(size).map((_, i) => i % 251);
  made.append("file", new File([bytes], 'dispensa "1" è.pdf', { type: "application/pdf" }));
  made.append("ocr", "true");
  return made;
}

/** A server that keeps pieces; `trouble` may answer, or fail, in its place. */
function server(piece: number, trouble: (n: number, init: RequestInit, url: string) => Response | undefined = () => undefined) {
  const state = { body: [] as number[], size: 0, type: "", calls: [] as string[], whole: null as Headers | null };
  const json = (value: unknown, status = 200) => new Response(JSON.stringify(value), { status });
  const send = async (url: string, init: RequestInit): Promise<Response> => {
    const at = new URL(url);
    state.calls.push(`${init.method} ${at.pathname}${at.search}`);
    const odd = trouble(state.calls.length, init, url);
    if (odd) return odd;
    if (at.pathname === "/api/pieces") {
      const said = JSON.parse(init.body as string);
      Object.assign(state, { size: said.size, type: said.type, body: [] });
      return json({ id: "abc", piece });
    }
    if (at.pathname === "/api/pieces/abc") {
      if (init.method === "GET") return json({ have: state.body.length });
      const from = Number(at.searchParams.get("at"));
      if (from !== state.body.length) return json({ detail: { have: state.body.length } }, 409);
      state.body.push(...new Uint8Array(await (init.body as Blob).arrayBuffer()));
      return json({ have: state.body.length });
    }
    state.whole = new Headers(init.headers);
    assert.equal(init.body ?? null, null);
    return json({ ok: true });
  };
  return { state, send };
}

async function arrived(state: { body: number[]; type: string }): Promise<FormData> {
  return new Response(new Uint8Array(state.body), { headers: { "content-type": state.type } }).formData();
}

test("what is sent by hand is what the browser would have sent", async () => {
  const mine = await new Response(packed(form(5000))).formData();
  const file = mine.get("file") as File;
  assert.equal(file.name, 'dispensa "1" è.pdf');
  assert.equal(file.type, "application/pdf");
  assert.deepEqual(await file.arrayBuffer(), await (form(5000).get("file") as File).arrayBuffer());
  assert.equal(mine.get("ocr"), "true");
  assert.ok(sizeOf(form(5000)) >= 5000);
  assert.equal(sizeOf("text"), 0);
});

test("the pieces make the request again, with its login and nothing in its body", async () => {
  const { state, send } = server(1000);
  const answer = await fetchInPieces(send, URL_, { method: "POST", headers: { authorization: "Bearer x" }, body: form(4500) }, NONE);
  assert.deepEqual(await answer.json(), { ok: true });
  assert.equal(state.whole?.get("x-ganjalf-pieces"), "abc");
  assert.equal(state.whole?.get("authorization"), "Bearer x");
  assert.equal(((await arrived(state)).get("file") as File).size, 4500);
  assert.equal(state.calls.length, 1 + Math.ceil(state.size / 1000) + 1);
});

test("a line that drops costs one piece, also when only the answer was lost", async () => {
  const lost = { answer: false };
  const made = server(1000, (n) => {
    if (n === 3 || n === 4) throw new TypeError("network");
    if (n === 6) return new Response("", { status: 502 });
    return undefined;
  });
  const send = async (url: string, init: RequestInit) => {
    const answer = await made.send(url, init);
    if (made.state.calls.length === 8 && !lost.answer) {
      lost.answer = true;
      throw new TypeError("the piece arrived, its answer did not");
    }
    return answer;
  };
  const answer = await fetchInPieces(send, URL_, { method: "POST", body: form(6000) }, NONE);
  assert.equal(answer.ok, true);
  assert.equal(((await arrived(made.state)).get("file") as File).size, 6000);
  assert.equal(made.state.body.length, made.state.size);
});

test("a login that runs out in the middle goes on from there with the new one", async () => {
  const { state, send } = server(1000, (_n, init, url) =>
    new Headers(init.headers).get("authorization") === "Bearer old" && url.endsWith("at=2000")
      ? new Response("", { status: 401 })
      : undefined,
  );
  const body = form(5000);
  const first = await fetchInPieces(send, URL_, { method: "POST", headers: { authorization: "Bearer old" }, body }, NONE);
  assert.equal(first.status, 401);
  const before = state.calls.length;
  const second = await fetchInPieces(send, URL_, { method: "POST", headers: { authorization: "Bearer new" }, body }, NONE);
  assert.equal(second.ok, true);
  assert.equal(state.calls[before], "GET /api/pieces/abc");
  assert.equal(state.calls[before + 1], "PUT /api/pieces/abc?at=2000");
  assert.equal(((await arrived(state)).get("file") as File).size, 5000);
});

test("a refusal is the answer, and an older server gets the request as it was", async () => {
  const full = await fetchInPieces(async () => new Response('{"detail":"full"}', { status: 507 }), URL_, { method: "POST", body: form(10) }, []);
  assert.equal(full.status, 507);
  const seen: unknown[] = [];
  const old = await fetchInPieces(
    async (url, init) => {
      seen.push(init.body);
      return url.endsWith("/api/pieces") ? new Response("", { status: 404 }) : new Response("old");
    },
    URL_,
    { method: "POST", body: form(10) },
    NONE,
  );
  assert.equal(await old.text(), "old");
  assert.ok(seen[1] instanceof FormData);
});

test("a line that stays down ends as an error, and the page can stop it", async () => {
  await assert.rejects(
    fetchInPieces(async () => { throw new TypeError("network"); }, URL_, { method: "POST", body: form(10) }, NONE),
    TypeError,
  );
  const stop = new AbortController();
  const going = fetchInPieces(async () => { throw new TypeError("network"); }, URL_, { method: "POST", body: form(10), signal: stop.signal }, [60]);
  stop.abort();
  await assert.rejects(going, { name: "AbortError" });
});
