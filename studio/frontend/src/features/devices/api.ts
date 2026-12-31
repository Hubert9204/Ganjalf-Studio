// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the user's devices and the projects whose files are on one (backend routes/devices.py).

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

export interface DeviceFolder {
  id: string;
  path: string;
  name: string;
}

export interface Device {
  id: string;
  name: string;
  platform: string;
  createdAt: number;
  lastSeenAt: number | null;
  online: boolean;
  /** Its program is not the one this Ganjalf gives out. */
  outdated: boolean;
  /** The folders it allows; only known while it is connected. */
  roots: DeviceFolder[];
}

export type DeviceProjectState = "ready" | "held" | "noRoom" | "offline" | "notAllowed" | "removed";

export interface DeviceProject {
  projectId: string;
  deviceId: string;
  deviceName: string | null;
  rootId: string;
  path: string;
  state: DeviceProjectState;
  heldDeletions: number | null;
  syncedAt: number | null;
}

export interface DeviceOverview {
  devices: Device[];
  projects: DeviceProject[];
}

export interface Pairing {
  code: string;
  seconds: number;
  sha256: string;
}

/** A folder on a device; `create` is one to make in it. */
export interface DevicePlace {
  deviceId: string;
  rootId: string;
  folder: string;
  create?: string;
}

async function request<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  const response = await authFetch(`/api/devices${path}`, {
    method,
    ...(body === undefined
      ? {}
      : { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  });
  if (!response.ok) throw new Error(await readFastApiError(response));
  return (await response.json()) as T;
}

const enc = encodeURIComponent;

export async function getDevices(): Promise<DeviceOverview> {
  const { devices, projects } = await request<Partial<DeviceOverview>>("");
  // This is read on every project page: an answer of another kind must not take the page down.
  return {
    devices: Array.isArray(devices) ? devices : [],
    projects: Array.isArray(projects) ? projects : [],
  };
}

export const startPairing = () => request<Pairing>("/pairing", "POST");

export const renameDevice = (id: string, name: string) =>
  request<Device>(`/${enc(id)}`, "PATCH", { name });

export const removeDevice = (id: string) => request<unknown>(`/${enc(id)}`, "DELETE");

export const listDeviceFolders = async (id: string, rootId: string, folder: string) =>
  (await request<{ folders: string[] }>(`/${enc(id)}/folders`, "POST", { rootId, folder })).folders;

export const placeProject = (projectId: string, place: DevicePlace) =>
  request<DeviceProject>(`/projects/${enc(projectId)}`, "PUT", place);

/** `force` without the device: what was changed there since the last exchange is not in the copy. */
export const releaseProject = (projectId: string, force = false) =>
  request<unknown>(`/projects/${enc(projectId)}${force ? "?force=true" : ""}`, "DELETE");

/** `confirm` is how many deletions the user was shown; null brings the files back. */
export const decideDeletions = (projectId: string, confirm: number | null) =>
  request<DeviceProject>(`/projects/${enc(projectId)}/deletions`, "POST", { confirm });

export const syncProject = (projectId: string) =>
  request<DeviceProject & { leftOut: string[] }>(`/projects/${enc(projectId)}/sync`, "POST");
