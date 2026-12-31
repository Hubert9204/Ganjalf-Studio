// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: a page as one of the user's devices. It speaks to the server as ganjalf-device.py does: it asks for
// orders, both sides sign what they say, and only the folders the user opened to the page are touched.

import {
  BUNDLE_BYTES,
  BrowserFolder,
  Changed,
  checkPath,
  DIRECTORY,
  type Entry,
  Refused,
  Trash,
  type Unfinished,
} from "./folder.ts";
import {
  type Bytes,
  bytesOf,
  derive,
  importKey,
  type Item,
  PROTOCOL,
  pack,
  randomHex,
  sign,
  splitCode,
  textOf,
  unpack,
} from "./messages.ts";

export const VERSION = "browser-1";
const MANY_DELETES = 25;

/** Ganjalf could not be reached, or did not answer as it should. */
export class LinkError extends Error {}
/** The session ended: greet again. */
export class SessionEnded extends LinkError {}
/** Ganjalf does not know this device any more. */
export class Unknown extends LinkError {}

export interface OpenRoot {
  id: string;
  name: string;
  handle: FileSystemDirectoryHandle;
}

type Send = (path: string, init: RequestInit) => Promise<Response>;

async function call(send: Send, path: string, about: object, signal?: AbortSignal): Promise<Record<string, unknown>> {
  let response: Response;
  try {
    response = await send(path, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: JSON.stringify(about),
      signal,
    });
  } catch (error) {
    throw new LinkError(error instanceof Error ? error.message : "not reachable");
  }
  const answer = (await response.json().catch(() => ({}))) as Record<string, unknown>;
  if (response.ok) return answer;
  const said = String(answer.detail ?? `answer ${response.status}`);
  throw response.status === 403 ? new Unknown(said) : new LinkError(said);
}

export interface Paired {
  device: string;
  key: CryptoKey;
}

/** Proves the code and makes the key both sides then have; it never travels. */
export async function pair(send: Send, code: string, name: string, platform: string): Promise<Paired> {
  const { pairing, secret } = splitCode(code);
  const proof = await importKey(secret);
  const nonce = randomHex(16);
  const answer = await call(send, "/api/devices/link/pair", {
    pairing,
    nonce,
    name,
    platform,
    sign: await sign(proof, "pair", pairing, nonce, name, platform),
  });
  const device = String(answer.device);
  const theirs = String(answer.nonce);
  if (answer.sign !== (await sign(proof, "paired", pairing, nonce, theirs, device)))
    throw new LinkError("the answer does not come from the Ganjalf that made the code");
  return { device, key: await derive(proof, "device", device, nonce, theirs) };
}

interface Step {
  do: string;
  path: string;
  from?: string;
  new?: Entry;
  was?: Entry | null;
}

interface Order {
  id: string;
  do: string;
  root?: string;
  folder?: string;
  since?: string;
  files?: [path: string, offset: number, length: number][];
  steps?: Step[];
  known?: number;
  confirmed?: boolean | number;
  name?: string;
}

const same = (one: Entry | undefined, other: Entry): boolean =>
  one !== undefined && one[0] === other[0] && one[1] === other[1] && one[2] === other[2];

export class BrowserDevice {
  private readonly send: Send;
  private readonly paired: Paired;
  private readonly platform: string;
  private readonly roots: () => Promise<OpenRoot[]>;
  private session = "";
  private key: CryptoKey | null = null;
  private counter = 0;
  private open: OpenRoot[] = [];
  private folders = new Map<string, BrowserFolder>();
  private readonly trashBytes: number | undefined;
  private trashes = new Map<string, Trash>();
  private readonly unfinished: ((folder: string) => Unfinished) | undefined;
  private told = new Map<string, { mark: string; found: Map<string, Entry> }>();

  /** `roots`: the folders the page may use at this moment. Asked before every question to the server, so that one
   *  whose permission the user takes back is closed at once. */
  constructor(options: {
    send: Send;
    paired: Paired;
    platform: string;
    roots: () => Promise<OpenRoot[]>;
    /** What was being written in a folder when the page before this one was closed. */
    unfinished?: (folder: string) => Unfinished;
    /** For the tests: how much the versions from before may take. */
    trashBytes?: number;
  }) {
    this.trashBytes = options.trashBytes;
    this.unfinished = options.unfinished;
    this.send = options.send;
    this.paired = options.paired;
    this.platform = options.platform;
    this.roots = options.roots;
  }

  // -- the link -----------------------------------------------------------------------------------

  private async look(): Promise<string> {
    this.open = await this.roots();
    for (const key of this.folders.keys())
      if (!this.open.some((root) => key.startsWith(`${root.id}\n`))) this.folders.delete(key);
    return JSON.stringify(this.open.map(({ id, name }) => ({ id, name, path: name, there: true })));
  }

  private async hello(signal: AbortSignal): Promise<string> {
    const { device, key } = this.paired;
    const roots = await this.look();
    const { challenge } = await call(this.send, "/api/devices/link/challenge", { device }, signal);
    const about = JSON.stringify({
      platform: this.platform,
      version: VERSION,
      protocol: PROTOCOL,
      roots: JSON.parse(roots),
      bridge: [],
    });
    const answer = await call(
      this.send,
      "/api/devices/link/hello",
      { device, challenge, about, sign: await sign(key, "hello", device, String(challenge), about) },
      signal,
    );
    const session = String(answer.session);
    if (answer.sign !== (await sign(key, "welcome", device, String(challenge), session)))
      throw new LinkError("this is not the Ganjalf the page was paired with");
    this.session = session;
    this.key = await derive(key, "session", String(challenge), session);
    this.counter = 0;
    this.told.clear();
    return roots;
  }

  /** A request of the session; the answer is only believed when Ganjalf signed it for this very request. */
  private async signed(path: string, body: Bytes, signal: AbortSignal): Promise<Bytes> {
    const { session, key } = this;
    if (!key) throw new SessionEnded("no session");
    const counter = ++this.counter;
    let response: Response;
    let raw: Bytes;
    try {
      response = await this.send(path, {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Ganjalf-Session": session,
          "X-Ganjalf-Counter": String(counter),
          "X-Ganjalf-Sign": await sign(key, "ask", path, session, counter, body),
        },
        body,
        signal,
      });
      raw = new Uint8Array(await response.arrayBuffer());
    } catch (error) {
      throw new LinkError(error instanceof Error ? error.message : "not reachable");
    }
    if (response.status === 401) throw new SessionEnded("the session ended");
    const expected = await sign(key, "answer", path, session, counter, response.status, raw);
    if (response.headers.get("x-ganjalf-sign") !== expected) throw new LinkError("an answer was not signed by Ganjalf");
    if (response.status !== 200) throw new LinkError(textOf(raw.slice(0, 300)));
    return raw;
  }

  /** One session, until it ends or the page lets go. */
  async serve(outside: AbortSignal, onLinked: () => void): Promise<void> {
    const ended = new AbortController();
    const signal = AbortSignal.any([outside, ended.signal]);
    let work = Promise.resolve();
    try {
      let known = await this.hello(signal);
      onLinked();
      while (!signal.aborted) {
        const roots = await this.look();
        const news = roots === known ? {} : { roots: JSON.parse(roots) };
        const raw = await this.signed("/api/devices/link/poll", bytesOf(JSON.stringify(news)), signal);
        known = roots;
        const { orders } = JSON.parse(textOf(raw)) as { orders: Order[] };
        // One after the other, while the next question is already asked: a question that is open says that the page is
        // there.
        for (const order of orders) work = work.then(() => this.answer(order, signal));
      }
    } finally {
      // What is left of an order of this session is not done in the next: Ganjalf looks again and asks for what is
      // missing. The step that is under way ends first, so that two never work on one folder.
      ended.abort();
      await work;
    }
  }

  private async answer(order: Order, signal: AbortSignal): Promise<void> {
    if (signal.aborted) return;
    let body: Bytes;
    try {
      body = await this.obey(order, signal);
    } catch (error) {
      if (error instanceof LinkError) return; // the order is lost with the link; Ganjalf notices and asks again
      const said = error instanceof Error ? error.message || error.name : String(error);
      body = pack([[{ ok: false, error: said.slice(0, 500) }, new Uint8Array()]]);
    }
    await this.signed(`/api/devices/link/result/${order.id}`, body, signal).catch(() => undefined);
  }

  // -- the orders ---------------------------------------------------------------------------------

  private async folder(order: Order): Promise<BrowserFolder> {
    const root = this.open.find((one) => one.id === order.root);
    if (!root) throw new Refused("that folder is not open to the page");
    const inside = order.folder ?? "";
    const key = `${root.id}\n${inside}`;
    const windows = this.platform === "Windows";
    const known = this.folders.get(key);
    // The folder itself may have been renamed or deleted since: not an empty project.
    const handle = await new BrowserFolder(root.handle, { windows }).open(inside);
    for await (const _ of handle.keys()) break;
    if (known) return known;
    const trash = this.trashes.get(root.id) ?? new Trash(root.handle, this.trashBytes);
    this.trashes.set(root.id, trash);
    const folder = new BrowserFolder(handle, { windows, trash, inside, unfinished: this.unfinished?.(key) });
    this.folders.set(key, folder);
    return folder;
  }

  private async obey(order: Order, signal: AbortSignal): Promise<Bytes> {
    const plain = (about: object): Bytes => pack([[{ ok: true, ...about }, new Uint8Array()]]);
    switch (order.do) {
      case "look":
        return this.list(order);
      case "send":
        return this.give(order);
      case "change":
        return plain({ ends: await this.change(order, signal) });
      case "folders": {
        const names: string[] = [];
        for await (const item of (await this.where(order)).values())
          if (item.kind === "directory" && !item.name.startsWith(".")) names.push(item.name);
        return plain({ folders: names.sort((a, b) => a.localeCompare(b)).slice(0, 2000) });
      }
      case "create": {
        const name = checkPath(order.name, { writing: true });
        const folder = await this.folder(order);
        const fresh = (await folder.entry(name)) === null;
        await folder.makeFolder(name);
        return plain({ created: fresh });
      }
      default:
        throw new Refused("a page does not know that order");
    }
  }

  private async where(order: Order): Promise<FileSystemDirectoryHandle> {
    return (await this.folder(order)).open("");
  }

  /** What is in the folder: everything, or what changed since the answer named by `since`. */
  private async list(order: Order): Promise<Bytes> {
    const { found, leftOut } = await (await this.folder(order)).scan();
    const key = `${order.root}\n${order.folder ?? ""}`;
    const last = this.told.get(key);
    const mark = randomHex(6);
    this.told.set(key, { mark, found });
    const about: Record<string, unknown> = {
      ok: true,
      mark,
      leftOut: leftOut.slice(0, 50),
      leftOutCount: leftOut.length,
    };
    let changed = found;
    if (order.since && last?.mark === order.since) {
      changed = new Map([...found].filter(([path, entry]) => !same(last.found.get(path), entry)));
      about.gone = [...last.found.keys()].filter((path) => !found.has(path));
    } else about.whole = true;
    return pack([[about, bytesOf(JSON.stringify(Object.fromEntries(changed)))]]);
  }

  /** Files, or a piece of a large one. */
  private async give(order: Order): Promise<Bytes> {
    const folder = await this.folder(order);
    const items: Item[] = [[{ ok: true }, new Uint8Array()]];
    let room = BUNDLE_BYTES;
    for (const [path, offset, length] of order.files ?? []) {
      const data = await folder.read(path, offset, Math.min(length, room));
      items.push([{ path, offset }, data]);
      room -= data.length;
      if (room <= 0) break;
    }
    return pack(items);
  }

  /** Writes, moves and deletes, in the given order. Each says for itself how it ended: one file somebody has just
   *  changed does not hold back the others. */
  private async change(order: Order, signal: AbortSignal): Promise<string[]> {
    const folder = await this.folder(order);
    const steps = order.steps ?? [];
    const deletes = steps.filter((step) => step.do === "delete" && step.was?.[0] !== "d").length;
    if (deletes > MANY_DELETES && deletes * 2 > (order.known ?? 0) && !order.confirmed)
      throw new Refused("so many deletions need the user's confirmation");
    const ready = new Map<number, Bytes>();
    const ends: string[] = [];
    for (const [number, step] of steps.entries()) {
      if (signal.aborted) throw new LinkError("the session ended");
      try {
        if (step.do === "write")
          await folder.write(step.path, this.pieces(order.id, steps, number, ready, signal), step.new ?? DIRECTORY, step.was ?? null);
        else if (step.do === "folder") await folder.makeFolder(step.path);
        else if (step.do === "delete") await folder.delete(step.path, step.was ?? null);
        else if (step.do === "move") await folder.move(step.from ?? "", step.path, step.was ?? null);
        else throw new Refused("unknown step");
        ends.push("ok");
      } catch (error) {
        if (error instanceof LinkError) throw error;
        const said = error instanceof Error ? error.message || error.name : String(error);
        ends.push(error instanceof Changed ? "changed" : `${error instanceof Refused ? "refused" : "failed"}: ${said}`);
      }
    }
    return ends;
  }

  /** The content of one file. Small files that follow come with it, to save the trips. */
  private async *pieces(
    order: string,
    steps: readonly Step[],
    number: number,
    ready: Map<number, Bytes>,
    signal: AbortSignal,
  ): AsyncGenerator<Bytes> {
    const fetchPieces = async (wanted: number[][]): Promise<Item[]> =>
      unpack(await this.signed(`/api/devices/link/content/${order}`, bytesOf(JSON.stringify(wanted)), signal));
    const sizeOf = (at: number): number => steps[at].new?.[1] ?? 0;
    const size = sizeOf(number);
    if (size > BUNDLE_BYTES) {
      for (let offset = 0; offset < size; offset += BUNDLE_BYTES)
        for (const [, data] of await fetchPieces([[number, offset, BUNDLE_BYTES]])) yield data;
      return;
    }
    if (!ready.has(number)) {
      const wanted: number[][] = [];
      let room = BUNDLE_BYTES;
      for (let later = number; later < steps.length; later += 1) {
        if (steps[later].do !== "write" || sizeOf(later) > room) break;
        wanted.push([later, 0, sizeOf(later)]);
        room -= sizeOf(later);
      }
      for (const [about, data] of await fetchPieces(wanted)) ready.set(Number(about.step), data);
    }
    const data = ready.get(number) ?? new Uint8Array();
    ready.delete(number);
    yield data;
  }
}
