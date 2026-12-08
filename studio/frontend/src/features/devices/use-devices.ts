// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the devices as the server sees them, read once for all that show them.

import { useEffect } from "react";
import { create } from "zustand";
import { getAuthSessionEpoch } from "@/features/auth";
import { onLive } from "@/features/live";
import { type DeviceOverview, type DeviceProject, getDevices } from "./api";

interface DevicesState {
  data: DeviceOverview | null;
  error: string | null;
  epoch: number;
  refresh: () => Promise<void>;
}

const useDevicesStore = create<DevicesState>((set) => ({
  data: null,
  error: null,
  epoch: -1,
  refresh: async () => {
    const epoch = getAuthSessionEpoch();
    try {
      const data = await getDevices();
      if (getAuthSessionEpoch() === epoch) set({ data, error: null, epoch });
    } catch (error) {
      if (getAuthSessionEpoch() !== epoch) return;
      set({ error: error instanceof Error ? error.message : String(error) });
    }
  },
}));

// While the live connection is away.
const FALLBACK_MS = 20_000;
let users = 0;
let stop: (() => void) | null = null;

function watch(): () => void {
  const { refresh } = useDevicesStore.getState();
  if (users++ === 0) {
    const look = () => {
      if (document.visibilityState === "visible") void refresh();
    };
    const timer = window.setInterval(look, FALLBACK_MS);
    const unlisten = onLive(["devices"], look);
    document.addEventListener("visibilitychange", look);
    stop = () => {
      window.clearInterval(timer);
      unlisten();
      document.removeEventListener("visibilitychange", look);
    };
    look();
  }
  return () => {
    if (--users === 0) stop?.();
  };
}

export interface Devices {
  data: DeviceOverview | null;
  error: string | null;
  refresh: () => Promise<void>;
}

export function useDevices(): Devices {
  const { data, error, epoch, refresh } = useDevicesStore();
  useEffect(watch, []);
  // Another account's devices are not shown for the moment until its own arrive.
  return { data: epoch === getAuthSessionEpoch() ? data : null, error, refresh };
}

/** Where a project's files are when they are on a device; null: on the Ganjalf computer. */
export function useDeviceProject(projectId: string | null): DeviceProject | null {
  const { data } = useDevices();
  return data?.projects.find((project) => project.projectId === projectId) ?? null;
}
