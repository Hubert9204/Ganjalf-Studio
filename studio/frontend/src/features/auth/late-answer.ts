// SPDX-License-Identifier: AGPL-3.0-only

// Ganjalf: Cloudflare drops a request that says nothing for about 100 seconds. For the ones that can take
// longer the server begins to answer, says that it is still there, and ends with the real answer
// (utils/late_answer.py). This puts it back together, so nobody above can tell.

import { fetchInPieces, sizeOf, WORTH_IT } from "./in-pieces.ts";

const ASKS = "x-ganjalf-waits";
const IS_LATE = "x-ganjalf-late";
const ON_THIS_COMPUTER = ["localhost", "127.0.0.1", "[::1]", "tauri.localhost"];

async function readLateAnswer(response: Response): Promise<Response> {
  const lines = (await response.text()).split("\n");
  const line = lines.filter((one) => one.startsWith("data: ")).at(-1);
  if (!line) {
    // As when the connection is lost: the callers know what to do.
    throw new TypeError("The connection closed before the answer came.");
  }
  const { status, headers, body } = JSON.parse(line.slice(6)) as {
    status: number;
    headers: [string, string][];
    body: string;
  };
  // A Response refuses a body with these.
  const empty = status === 204 || status === 205 || status === 304;
  const bytes = Uint8Array.from(atob(body), (char) => char.charCodeAt(0));
  return new Response(empty ? null : bytes, { status, headers });
}

/** `fetch`, for a page that may be behind a tunnel. */
export async function fetchThatCanWait(
  input: RequestInfo | URL,
  init?: RequestInit,
): Promise<Response> {
  const page = globalThis.location;
  if (
    init?.method !== "POST" ||
    page?.protocol !== "https:" ||
    ON_THIS_COMPUTER.includes(page.hostname)
  ) {
    return fetch(input, init);
  }
  const headers = new Headers(init.headers);
  headers.set(ASKS, "1");
  const asked = { ...init, headers };
  const response =
    sizeOf(init.body) > WORTH_IT
      ? await fetchInPieces(
          (url, one) => fetch(url, one),
          new URL(input instanceof Request ? input.url : input, page.href).href,
          { ...asked, body: init.body as FormData | Blob },
        )
      : await fetch(input, asked);
  return response.headers.get(IS_LATE) === "1"
    ? readLateAnswer(response)
    : response;
}
