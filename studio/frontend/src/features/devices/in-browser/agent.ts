// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the folders of this computer that the user opened to the page. While a page of Ganjalf is open here, one of
// them (a lock says which) does for the server what the program does in the other browsers.

import { AUTH_SESSION_CLEARED_EVENT, hasAuthToken } from "@/features/auth";
import { startPairing } from "../api";
import { BrowserDevice, LinkError, pair, SessionEnded, Unknown } from "./device";
import { Trash, type Unfinished } from "./folder";
import { type Kept, type KeptRoot, readKept, writeKept } from "./kept";
import { type OwnFolders, useOwnFolders } from "./state";
import { browserName } from "./support";

type Access = PermissionState;
type Permitted = FileSystemDirectoryHandle & {
  queryPermission?: (about: { mode: "readwrite" }) => Promise<Access>;
  requestPermission?: (about: { mode: "readwrite" }) => Promise<Access>;
};

const LOCK = "ganjalf-own-folders";
const access = async (root: KeptRoot): Promise<Access> =>
  (await (root.handle as Permitted).queryPermission?.({ mode: "readwrite" })) ?? "granted";

const about = () =>
  browserName(navigator.userAgent, "brave" in navigator);

let kept: Kept = { paired: null, roots: [] };
let turn: AbortController | null = null;
let waiting: AbortController | null = null;

async function show(): Promise<KeptRoot[]> {
  const known = await Promise.all(
    kept.roots.map(async (root) => ({ root, open: (await access(root)) === "granted" })),
  );
  const next: OwnFolders = {
    deviceId: kept.paired?.device ?? null,
    roots: known.map(({ root, open }) => ({ id: root.id, name: root.name, open })),
  };
  if (JSON.stringify(next) !== JSON.stringify(useOwnFolders.getState())) useOwnFolders.setState(next);
  return known.filter(({ open }) => open).map(({ root }) => root);
}

/** Beside the browser's own memory, not in the folder, and written at once: a page that is closed has no time left. */
function unfinished(folder: string): Unfinished {
  const key = `ganjalf-unfinished:${kept.paired?.device}:${folder}`;
  return {
    read: () => {
      try {
        return JSON.parse(localStorage.getItem(key) ?? "[]");
      } catch {
        return [];
      }
    },
    write: (steps) => {
      try {
        if (steps.length) localStorage.setItem(key, JSON.stringify(steps));
        else localStorage.removeItem(key);
      } catch {
        // A full memory: the write goes on without the note.
      }
    },
  };
}

const pause = (ms: number, signal: AbortSignal): Promise<void> =>
  new Promise((resolve) => {
    const done = () => {
      window.clearTimeout(timer);
      window.removeEventListener("online", done);
      signal.removeEventListener("abort", done);
      resolve();
    };
    const timer = window.setTimeout(done, ms);
    window.addEventListener("online", done);
    signal.addEventListener("abort", done);
  });

async function serve(signal: AbortSignal): Promise<void> {
  kept = await readKept();
  let wait = 1_000;
  while (!signal.aborted) {
    const paired = kept.paired;
    if (!paired) return;
    const device = new BrowserDevice({
      send: (path, init) => fetch(path, { ...init, credentials: "omit", cache: "no-store" }),
      paired,
      platform: about().system,
      roots: show,
      unfinished,
    });
    try {
      for (const root of await show()) void new Trash(root.handle).clean().catch(() => undefined);
      await device.serve(signal, () => {
        wait = 1_000;
      });
    } catch (error) {
      if (signal.aborted) return;
      if (error instanceof Unknown) {
        // Removed in Ganjalf: the key is of no more use. The folders are the user's and stay as they are.
        kept = { paired: null, roots: [] };
        await writeKept(kept);
        await show();
        return;
      }
      if (error instanceof SessionEnded) continue;
      if (!(error instanceof LinkError)) console.warn("own folders:", error);
      await pause(wait, signal);
      wait = Math.min(wait * 2, 15_000);
    }
  }
}

/** Takes the turn when no other page has it, or takes it from the one that has: a folder was just opened here. */
function take(steal: boolean): void {
  turn?.abort();
  waiting?.abort();
  const mine = new AbortController();
  const queue = new AbortController();
  turn = mine;
  waiting = queue;
  void navigator.locks
    .request(LOCK, steal ? { steal: true } : { signal: queue.signal }, () => serve(mine.signal))
    .catch(() => {
      mine.abort();
      // Another page took it. When that one is closed the turn comes back here.
      if (turn === mine && !queue.signal.aborted) take(false);
    });
}

let started = false;

/** For every page, once the user is in. Nothing happens for who never opened a folder. */
export async function startOwnFolders(): Promise<void> {
  if (started || !("locks" in navigator) || !hasAuthToken()) return;
  started = true;
  kept = await readKept();
  await show();
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
    turn?.abort();
    waiting?.abort();
    started = false;
    useOwnFolders.setState({ deviceId: null, roots: [] });
  });
  if (kept.paired) take(false);
}

/** Opens a folder to Ganjalf, and this browser as a device the first time. `folder`: where it is in one that was open
 *  already, so that the server can tell two projects on the same files. */
export async function openFolder(
  handle: FileSystemDirectoryHandle,
): Promise<{ deviceId: string; rootId: string; folder: string }> {
  kept = await readKept();
  let paired = kept.paired;
  if (!paired) {
    const { browser, system } = about();
    const { code } = await startPairing();
    paired = await pair((path, init) => fetch(path, init), code, `${browser} · ${system}`, system);
  }
  let root: KeptRoot | null = null;
  let folder = "";
  for (const one of kept.roots) {
    const inside = (await access(one)) === "granted" ? await one.handle.resolve(handle) : null;
    if (inside || (await one.handle.isSameEntry(handle))) {
      root = one;
      folder = inside?.join("/") ?? "";
      break;
    }
  }
  if (!root) {
    root = { id: crypto.randomUUID().replaceAll("-", ""), name: handle.name, handle };
    kept = { paired, roots: [...kept.roots, root] };
  } else kept = { ...kept, paired };
  await writeKept(kept);
  await show();
  take(true);
  return { deviceId: paired.device, rootId: root.id, folder };
}

/** After the browser was closed it asks again. Call it from a click. */
export async function reopenFolder(rootId: string): Promise<boolean> {
  const root = kept.roots.find((one) => one.id === rootId);
  if (!root) return false;
  const answer = (await (root.handle as Permitted).requestPermission?.({ mode: "readwrite" })) ?? "granted";
  await show();
  if (answer === "granted") take(true);
  return answer === "granted";
}

/** Ganjalf can no longer use it from here; nothing in it is touched. */
export async function closeFolder(rootId: string): Promise<void> {
  kept = await readKept();
  kept = { ...kept, roots: kept.roots.filter((one) => one.id !== rootId) };
  await writeKept(kept);
  await show();
  take(true);
}
