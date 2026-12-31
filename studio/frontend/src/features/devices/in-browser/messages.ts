// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the messages between a device and the server, as core/devices/ganjalf_device.py writes them.

export const PROTOCOL = 1;

const encoder = new TextEncoder();
const decoder = new TextDecoder();

export type Bytes = Uint8Array<ArrayBuffer>;

export const bytesOf = (text: string): Bytes => encoder.encode(text);
export const textOf = (bytes: Bytes): string => decoder.decode(bytes);

export const hex = (bytes: Uint8Array): string =>
  Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");

const fromHex = (text: string): Bytes =>
  Uint8Array.from(text.match(/../g) ?? [], (pair) => Number.parseInt(pair, 16));

export function joined(parts: readonly Uint8Array[]): Bytes {
  const whole = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  let at = 0;
  for (const part of parts) {
    whole.set(part, at);
    at += part.length;
  }
  return whole;
}

export const randomHex = (bytes: number): string => hex(crypto.getRandomValues(new Uint8Array(bytes)));

export const sha256 = async (bytes: Bytes): Promise<string> =>
  hex(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)));

/** The page can sign with it and nobody can read it back, this page included. */
export const importKey = (raw: Bytes): Promise<CryptoKey> =>
  crypto.subtle.importKey("raw", raw, { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);

type Part = string | number | Bytes;

/** An HMAC over the parts, each with its length so that none can run into the next. */
export async function sign(key: CryptoKey, ...parts: Part[]): Promise<string> {
  const framed = parts.flatMap((part) => {
    const raw = part instanceof Uint8Array ? part : bytesOf(String(part));
    return [bytesOf(`${raw.length}:`), raw];
  });
  return hex(new Uint8Array(await crypto.subtle.sign("HMAC", key, joined(framed))));
}

export const derive = async (key: CryptoKey, ...parts: Part[]): Promise<CryptoKey> =>
  importKey(fromHex(await sign(key, "derive", ...parts)));

/** The public name of a pairing and the secret that proves it. */
export function splitCode(code: string): { pairing: string; secret: Bytes } {
  const plain = code.toUpperCase().replace(/[^A-Z2-7]/g, "");
  if (plain.length !== 32) throw new Error("the code is not complete");
  return { pairing: plain.slice(0, 6), secret: bytesOf(plain.slice(6)) };
}

export type Item = [about: Record<string, unknown>, data: Bytes];

/** Several files in one message: the length of the list, the list, the contents. */
export function pack(items: readonly Item[]): Bytes {
  const head = bytesOf(JSON.stringify(items.map(([about, data]) => ({ ...about, length: data.length }))));
  return joined([bytesOf(head.length.toString(16).padStart(8, "0")), head, ...items.map(([, data]) => data)]);
}

export function unpack(raw: Bytes): Item[] {
  const size = Number.parseInt(textOf(raw.subarray(0, 8)), 16);
  const head = JSON.parse(textOf(raw.subarray(8, 8 + size))) as Record<string, unknown>[];
  let at = 8 + size;
  return head.map((about) => {
    const length = Number(about.length);
    if (!(length >= 0) || at + length > raw.length) throw new Error("a message is cut short");
    const data = raw.slice(at, at + length);
    at += length;
    return [about, data];
  });
}
