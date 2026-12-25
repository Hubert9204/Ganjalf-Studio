// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ThreadRecord } from "../types";

const claimed = new Set<string>();

/** assistant-ui titles only threads it created ("new"); a fork opens as "regular", so an untitled
 *  chat's fork, left "New Chat" by the backend, would never be named. True once per fork per page. */
export function claimUntitledForkTitle(
  record:
    | Pick<ThreadRecord, "id" | "title" | "forkedFromThreadId">
    | null
    | undefined,
): boolean {
  if (
    !record?.forkedFromThreadId ||
    record.title !== "New Chat" ||
    claimed.has(record.id)
  ) {
    return false;
  }
  claimed.add(record.id);
  return true;
}

const createdHere = new Set<string>();

/** assistant-ui names a chat at the end of its first reply, but only on the page that created it. */
export function noteThreadCreatedHere(threadId: string): void {
  createdHere.add(threadId);
}

/** Ganjalf: a chat whose page was closed during the first reply is opened as "regular", so nobody
 *  would ever name it. True once per page; its own opening words then become the title. */
export function claimAbandonedTitle(
  record:
    | Pick<ThreadRecord, "id" | "title" | "forkedFromThreadId">
    | null
    | undefined,
): boolean {
  if (
    !record ||
    record.forkedFromThreadId ||
    record.title !== "New Chat" ||
    createdHere.has(record.id) ||
    claimed.has(record.id)
  ) {
    return false;
  }
  claimed.add(record.id);
  return true;
}
