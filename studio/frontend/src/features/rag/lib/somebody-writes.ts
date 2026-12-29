// SPDX-License-Identifier: AGPL-3.0-only

import { authFetch } from "@/features/auth";

/** Less than the server holds its background reading for (page_reading._WRITING_SECONDS). */
const AGAIN_MS = 15_000;
let told = Number.NEGATIVE_INFINITY;

/** Tells the server that a message is being written, at its first letters and while it goes on: the engine cannot stop
 *  looking at a picture of a page, and the message waited for the end of it. */
export function somebodyWrites(now = performance.now()): void {
  if (now - told < AGAIN_MS) return;
  told = now;
  authFetch("/api/rag/writing", { method: "POST" }).catch(() => {});
}
