// SPDX-License-Identifier: AGPL-3.0-only
// The device of a page, out of the page: `node own-folder-device.ts SERVER CODE FOLDER KEPT`. It is the page's own code,
// run against the real server by studio/backend/tests/test_ganjalf_own_folder.py. KEPT holds the key for the next start.

import { existsSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { BrowserDevice, LinkError, pair, Unknown } from "../../src/features/devices/in-browser/device.ts";
import { diskFolder } from "./disk-folder.ts";

const [server, code, folder, keptAt] = process.argv.slice(2);
// Here alone the key can be read back, to go on after a restart.
const importKey = crypto.subtle.importKey.bind(crypto.subtle);
crypto.subtle.importKey = ((format: "raw", data: Uint8Array, about: HmacImportParams, _: boolean, uses: KeyUsage[]) =>
  importKey(format, data as BufferSource, about, true, uses)) as typeof crypto.subtle.importKey;

const send = (path: string, init: RequestInit) => fetch(server + path, init);
let paired: { device: string; key: CryptoKey };
if (existsSync(keptAt)) {
  const { device, key } = JSON.parse(readFileSync(keptAt, "utf8"));
  paired = {
    device,
    key: await crypto.subtle.importKey("raw", Buffer.from(key, "hex"), { name: "HMAC", hash: "SHA-256" }, true, ["sign"]),
  };
} else {
  paired = await pair(send, code, "Laptop", "Linux");
  const key = Buffer.from(await crypto.subtle.exportKey("raw", paired.key)).toString("hex");
  writeFileSync(keptAt, JSON.stringify({ device: paired.device, key }));
}
const device = new BrowserDevice({
  send,
  paired,
  platform: "Linux",
  trashBytes: process.env.GANJALF_DEVICE_TRASH_GB ? Number(process.env.GANJALF_DEVICE_TRASH_GB) * 2 ** 30 : undefined,
  // As the page notes it: at once, and for the page that comes after it.
  unfinished: () => ({
    read: () => (existsSync(`${keptAt}.unfinished`) ? JSON.parse(readFileSync(`${keptAt}.unfinished`, "utf8")) : []),
    // The memory of a browser has the old note or the new one, never half: a kill in the middle of this must not either.
    write: (steps) => {
      writeFileSync(`${keptAt}.unfinished-new`, JSON.stringify(steps));
      renameSync(`${keptAt}.unfinished-new`, `${keptAt}.unfinished`);
    },
  }),
  // A folder is open to the page until the file "shut" is beside the key: the permission taken back.
  roots: async () => (existsSync(`${keptAt}.shut`) ? [] : [{ id: "r1", name: "Projects", handle: diskFolder(folder) }]),
});
for (;;) {
  try {
    await device.serve(new AbortController().signal, () => console.log("linked"));
  } catch (error) {
    if (error instanceof Unknown) process.exit(3);
    if (!(error instanceof LinkError)) console.error(error);
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
}
