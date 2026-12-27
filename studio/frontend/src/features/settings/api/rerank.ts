// SPDX-License-Identifier: AGPL-3.0-only

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

/** Ganjalf: the second model that puts search results in order. */
export interface RerankSettings {
  enabled: boolean;
  /** RAG_RERANK=0 turns it off, whatever is chosen here. */
  locked: boolean;
  /** Null when the model is a file of this computer. */
  repo: string | null;
  file: string;
  downloadBytes: number | null;
  onDisk: boolean;
  loaded: boolean;
  last: { read: number; asked: number; seconds: number; device: string | null; why: string | null } | null;
}

async function call(init?: RequestInit): Promise<RerankSettings> {
  const response = await authFetch("/api/settings/rerank", init);
  if (!response.ok) {
    throw new Error(await readFastApiError(response, "Failed to load the setting"));
  }
  const v = await response.json();
  return {
    enabled: v.enabled,
    locked: v.locked,
    repo: v.repo,
    file: v.file,
    downloadBytes: v.download_bytes,
    onDisk: v.on_disk,
    loaded: v.loaded,
    last: v.last,
  };
}

export const loadRerankSettings = () => call();

export const updateRerankSettings = (enabled: boolean) =>
  call({
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
  });
