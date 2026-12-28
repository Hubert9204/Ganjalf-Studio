// SPDX-License-Identifier: AGPL-3.0-only

// Ganjalf: through a tunnel a large upload can be refused for its size, and a line that drops loses all of it.
// It is sent in pieces, again from the last one that arrived, and then the request is made with the name of the
// pieces in place of its body: the server puts it back (utils/body_in_pieces.py), so nobody above or behind can tell.

const NAMED = "x-ganjalf-pieces";
/** Smaller ones go as they are. */
export const WORTH_IT = 16 * 1024 * 1024;
const PAUSES = [1, 2, 4, 8, 15, 30, 30, 30, 60, 60];

/** Uploads on their way, by their body: asked again after a new login, one goes on from where it was. */
const onTheWay = new WeakMap<object, { id: string; piece: number; body: Blob }>();

type Send = (input: string, init: RequestInit) => Promise<Response>;

const quoted = (text: string): string =>
  text.replace(/\r\n|\r|\n/g, "%0D%0A").replace(/"/g, "%22");

/** What the browser would send, without reading a file into memory: a Blob made of blobs only points to them. */
export function packed(body: FormData | Blob): Blob {
  if (body instanceof Blob) return body;
  // In small letters: the type of a Blob is made so, and a boundary is told apart by them.
  const boundary = `----ganjalf${crypto.randomUUID().replace(/-/g, "")}`;
  const parts: BlobPart[] = [];
  for (const [name, value] of body.entries()) {
    const head = `--${boundary}\r\nContent-Disposition: form-data; name="${quoted(name)}"`;
    if (typeof value === "string") {
      parts.push(`${head}\r\n\r\n${value.replace(/\r\n|\r|\n/g, "\r\n")}\r\n`);
    } else {
      const type = value.type || "application/octet-stream";
      parts.push(
        `${head}; filename="${quoted(value.name)}"\r\nContent-Type: ${type}\r\n\r\n`,
        value,
        "\r\n",
      );
    }
  }
  parts.push(`--${boundary}--\r\n`);
  return new Blob(parts, { type: `multipart/form-data; boundary=${boundary}` });
}

export function sizeOf(body: unknown): number {
  if (body instanceof Blob) return body.size;
  if (!(body instanceof FormData)) return 0;
  let size = 0;
  for (const value of body.values()) {
    size += typeof value === "string" ? value.length : value.size;
  }
  return size;
}

function pause(seconds: number, signal?: AbortSignal | null): Promise<void> {
  return new Promise((resolve, reject) => {
    const stop = () => {
      clearTimeout(timer);
      reject(signal?.reason ?? new DOMException("Aborted", "AbortError"));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", stop);
      resolve();
    }, seconds * 1000);
    if (signal?.aborted) stop();
    else signal?.addEventListener("abort", stop, { once: true });
  });
}

/** Whether the line, or something between here and the server, may do better the next time. */
const worthAnotherTry = (status: number): boolean =>
  status === 408 || status === 429 || status >= 500;

/**
 * Make a request whose body is large. `send` is `fetch`; the login of the request goes with every piece, and an answer
 * of refusal to a piece is given back as the answer to the request, so the caller renews the login or shows it.
 */
export async function fetchInPieces(
  send: Send,
  url: string,
  init: RequestInit & { body: FormData | Blob },
  pauses = PAUSES,
): Promise<Response> {
  const { signal } = init;
  const login = new Headers(init.headers).get("authorization");
  const headers: Record<string, string> = login ? { authorization: login } : {};
  const base = new URL("/api/pieces", url).href;
  let failures = 0;

  /** The answer, asked again while the line is down; how much has arrived is asked first by `redo`. */
  const patiently = async (attempt: () => Promise<Response>): Promise<Response> => {
    for (;;) {
      try {
        const answer = await attempt();
        if (!worthAnotherTry(answer.status) || failures >= pauses.length) return answer;
      } catch (error) {
        if (signal?.aborted) throw signal.reason;
        if (failures >= pauses.length) throw error;
      }
      await pause(pauses[failures], signal);
      failures += 1;
    }
  };

  let known = onTheWay.get(init.body);
  let have = 0;
  if (known) {
    const { id } = known;
    const there = await patiently(() =>
      send(`${base}/${encodeURIComponent(id)}`, { method: "GET", signal, headers }),
    );
    if (there.ok) have = ((await there.json()) as { have: number }).have;
    else known = undefined;
  }
  if (!known) {
    const body = packed(init.body);
    const begun = await patiently(() =>
      send(base, {
        method: "POST",
        signal,
        headers: { ...headers, "content-type": "application/json" },
        body: JSON.stringify({
          size: body.size,
          type: body.type || "application/octet-stream",
          path: new URL(url).pathname,
        }),
      }),
    );
    // An older server knows nothing of pieces: as it was.
    if (begun.status === 404 || begun.status === 405) return send(url, init);
    if (!begun.ok) return begun;
    const { id, piece } = (await begun.json()) as { id: string; piece: number };
    known = { id, piece, body };
    onTheWay.set(init.body, known);
  }
  const { id, piece, body } = known;
  const mine = `${base}/${encodeURIComponent(id)}`;

  while (have < body.size) {
    const at = have;
    const answer = await patiently(() =>
      send(`${mine}?at=${at}`, {
        method: "PUT",
        signal,
        headers: { ...headers, "content-type": "application/octet-stream" },
        body: body.slice(at, at + piece),
      }),
    );
    if (answer.status === 409) {
      // A piece whose answer was lost, or one the server does not have after all.
      const said = (await answer.json()) as { detail?: { have?: unknown } };
      const there = said.detail?.have;
      if (typeof there !== "number" || there === at) return answer;
      have = there;
      continue;
    }
    if (!answer.ok) return answer;
    have = ((await answer.json()) as { have: number }).have;
    failures = 0;
  }

  const whole = new Headers(init.headers);
  whole.set(NAMED, id);
  return send(url, { ...init, headers: whole, body: null });
}
