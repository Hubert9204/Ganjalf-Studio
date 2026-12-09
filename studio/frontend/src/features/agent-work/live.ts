// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: keeping agent work on screen current. It is read again when the server says that it changed
// (features/live), and every few seconds: what a running command prints is not announced.

import { useCallback, useEffect, useRef, useState } from "react";
import { create } from "zustand";
import { getAuthSessionEpoch, hasAuthToken } from "@/features/auth";
import { useOnLive } from "@/features/live";
import { getOverview } from "./api";
import type { WorkOverview } from "./types";

export const ACTIVE_POLL_MS = 2_000;
const IDLE_POLL_MS = 30_000;

export interface Live<T> {
  data: T | null;
  error: string | null;
  refresh: () => Promise<void>;
}

/**
 * Loads `load` and again every `interval(data)` ms while the window is visible; null stops it. Also
 * on returning to the window. `key` names what is loaded: another one starts over.
 */
export function useLive<T>(
  key: string | null,
  load: () => Promise<T>,
  interval: (data: T | null) => number | null,
  /** False: not read again for every change of the agents' work. */
  follow = true,
): Live<T> {
  const [state, setState] = useState<{ key: string | null; data: T | null; error: string | null }>({
    key,
    data: null,
    error: null,
  });
  const latest = useRef({ load, interval, key });
  useEffect(() => {
    latest.current = { load, interval, key };
  });
  const current = state.key === key ? state : { key, data: null, error: null };

  const refresh = useCallback(async () => {
    if (key === null) return;
    const epoch = getAuthSessionEpoch();
    const stale = () => latest.current.key !== key || getAuthSessionEpoch() !== epoch;
    try {
      const data = await latest.current.load();
      if (!stale()) setState({ key, data, error: null });
    } catch (error) {
      if (stale()) return;
      const message = error instanceof Error ? error.message : String(error);
      // A failed refresh keeps what is on screen, and says so.
      setState((held) => ({ key, data: held.key === key ? held.data : null, error: message }));
    }
  }, [key]);

  useEffect(() => {
    void refresh();
    const onVisible = () => {
      if (document.visibilityState === "visible") void refresh();
    };
    document.addEventListener("visibilitychange", onVisible);
    window.addEventListener("focus", onVisible);
    return () => {
      document.removeEventListener("visibilitychange", onVisible);
      window.removeEventListener("focus", onVisible);
    };
  }, [refresh]);

  useOnLive(key === null || !follow ? null : ["work"], () => void refresh());

  // Keyed on the answer: each one sets the wait for the next.
  useEffect(() => {
    const wait = key === null ? null : latest.current.interval(state.key === key ? state.data : null);
    if (wait === null) return;
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") void refresh();
    }, wait);
    return () => window.clearInterval(timer);
  }, [key, state, refresh]);

  return { data: current.data, error: current.error, refresh };
}

/** The clock of a running step; it stands still while nothing runs. */
export function useNow(running: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1_000);
    return () => window.clearInterval(timer);
  }, [running]);
  return now;
}

interface OverviewState extends WorkOverview {
  refresh: () => Promise<void>;
}

const NOTHING: WorkOverview = { running: 0, interruptedRuns: 0, interruptedTasks: 0, approvals: 0 };

export const useWorkOverview = create<OverviewState>((set) => ({
  ...NOTHING,
  refresh: async () => {
    if (!hasAuthToken()) return set(NOTHING);
    const epoch = getAuthSessionEpoch();
    try {
      const overview = await getOverview();
      if (getAuthSessionEpoch() === epoch) set(overview);
    } catch {
      // The next look tries again; the last known counts stay.
    }
  },
}));

/** Keeps the counts behind the sidebar's spinner and dot current; mounted once. */
export function WorkOverviewWatcher(): null {
  const running = useWorkOverview((state) => state.running > 0);
  const refresh = useWorkOverview((state) => state.refresh);
  useEffect(() => {
    const look = () => {
      if (document.visibilityState === "visible") void refresh();
    };
    look();
    const timer = window.setInterval(look, running ? ACTIVE_POLL_MS * 3 : IDLE_POLL_MS);
    window.addEventListener("focus", look);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", look);
    };
  }, [running, refresh]);
  useOnLive(["work", "approvals"], () => void refresh());
  return null;
}
