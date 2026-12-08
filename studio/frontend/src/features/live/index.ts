// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the page's one connection for changes made elsewhere (./channel).

import { useEffect, useRef } from "react";
import {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_STORED_EVENT,
  authFetch,
  hasAuthToken,
} from "@/features/auth";
import { type LiveChannel, type LiveTopic, type LiveTopics, createLiveChannel } from "./channel";

export type { LiveTopic } from "./channel";

// Over the server's hold: a connection that died without a word is given up.
const ANSWER_WITHIN_MS = 40_000;

async function wait(since: string, signal: AbortSignal): Promise<LiveTopics> {
  const late = new AbortController();
  const giveUp = () => late.abort();
  const timer = window.setTimeout(giveUp, ANSWER_WITHIN_MS);
  signal.addEventListener("abort", giveUp);
  try {
    const response = await authFetch(`/api/live?since=${encodeURIComponent(since)}`, {
      signal: late.signal,
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return ((await response.json()) as { topics: LiveTopics }).topics;
  } finally {
    window.clearTimeout(timer);
    signal.removeEventListener("abort", giveUp);
  }
}

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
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
}

let channel: LiveChannel | null = null;

function live(): LiveChannel {
  if (channel === null) {
    const created = createLiveChannel({
      wait,
      sleep,
      wanted: () => document.visibilityState === "visible" && hasAuthToken(),
    });
    document.addEventListener("visibilitychange", created.wake);
    window.addEventListener("pageshow", created.wake);
    window.addEventListener(AUTH_SESSION_STORED_EVENT, created.wake);
    window.addEventListener(AUTH_SESSION_CLEARED_EVENT, created.restart);
    channel = created;
  }
  return channel;
}

/** Calls `listener` when one of `topics` changed on the server, whoever changed it and wherever. */
export function onLive(topics: readonly LiveTopic[], listener: () => void): () => void {
  if (typeof window === "undefined" || typeof document === "undefined") return () => {};
  // Its own function: the same one may listen twice.
  return live().on(topics, () => listener());
}

/** `onLive` for a component; `topics` is fixed for its life, null listens to nothing. */
export function useOnLive(topics: readonly LiveTopic[] | null, listener: () => void): void {
  const latest = useRef(listener);
  useEffect(() => {
    latest.current = listener;
  });
  const key = topics?.join() ?? null;
  useEffect(() => {
    if (key === null) return;
    return onLive(key.split(",") as LiveTopic[], () => latest.current());
  }, [key]);
}
