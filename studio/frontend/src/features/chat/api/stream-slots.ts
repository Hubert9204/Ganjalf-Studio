// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Ganjalf: how many answers one page follows at once.
 *
 * A browser opens six connections to an address, and every answer being written holds one. With six chats writing,
 * nothing else got through: "server unreachable", and not even a reload of the page. Two streams stay open; with more
 * chats they take turns, and each goes on from the event where it had stopped.
 */

export const MAX_OPEN_STREAMS = 2;
/** Long enough to be worth a request, short enough for the others to look alive. */
export const STREAM_TURN_MS = 3000;

export interface StreamSlot {
  release(): void;
}

interface Holder {
  since: number;
  leaving: boolean;
  giveWay: () => void;
}

interface Waiter {
  grant: () => void;
}

const holders = new Set<Holder>();
const waiters: Waiter[] = [];
let timer: ReturnType<typeof globalThis.setTimeout> | undefined;

function schedule(): void {
  if (timer !== undefined || waiters.length === 0) return;
  const oldest = [...holders]
    .filter((holder) => !holder.leaving)
    .sort((a, b) => a.since - b.since)[0];
  if (!oldest) return;
  const wait = Math.max(0, oldest.since + STREAM_TURN_MS - Date.now());
  timer = globalThis.setTimeout(() => {
    timer = undefined;
    if (waiters.length > 0 && holders.has(oldest)) {
      oldest.leaving = true;
      oldest.giveWay();
    }
    schedule();
  }, wait);
}

function hold(giveWay: () => void): StreamSlot {
  const holder: Holder = { since: Date.now(), leaving: false, giveWay };
  holders.add(holder);
  return {
    release() {
      if (!holders.delete(holder)) return;
      waiters.shift()?.grant();
      schedule();
    },
  };
}

/** Resolves when this stream may open; `giveWay` asks it to close, because others are waiting. */
export function takeStreamSlot(
  giveWay: () => void,
  signal?: AbortSignal,
): Promise<StreamSlot> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason);
      return;
    }
    if (holders.size < MAX_OPEN_STREAMS && waiters.length === 0) {
      resolve(hold(giveWay));
      return;
    }
    const leave = () => {
      const index = waiters.indexOf(waiter);
      if (index >= 0) waiters.splice(index, 1);
      reject(signal?.reason);
    };
    const waiter: Waiter = {
      grant() {
        signal?.removeEventListener("abort", leave);
        resolve(hold(giveWay));
      },
    };
    signal?.addEventListener("abort", leave, { once: true });
    waiters.push(waiter);
    schedule();
  });
}
