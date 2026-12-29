// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, getAuthToken } from "@/features/auth";
import { apiUrl } from "@/lib/api-base";
import { downloadUrlStreaming } from "@/lib/native-files";

import { sandboxFilePath, sandboxRoutePrefix } from "./sandbox-files";

// Streamed to disk rather than buffered: artifacts can be gigabytes. The bearer goes in the query.
export async function saveSandboxFile(
  sessionId: string,
  name: string,
  saveAs = name,
  path = sandboxFilePath(sessionId, name),
): Promise<void> {
  // The URL bearer is never refreshed, so authFetch refreshes first; the HEAD confirms the file.
  const probe = await authFetch(apiUrl(path), { method: "HEAD" });
  if (!probe.ok) throw new Error(`Download refused (${probe.status})`);
  const token = getAuthToken();
  const separator = path.includes("?") ? "&" : "?";
  // Absolute: the native command rejects a relative URL.
  const url = apiUrl(
    token ? `${path}${separator}token=${encodeURIComponent(token)}` : path,
  );
  await downloadUrlStreaming(url, saveAs);
}

/** The whole folder of a project as a ZIP, made by the server while it is sent. */
export function saveSandboxArchive(
  sessionId: string,
  name: string,
): Promise<void> {
  const query = new URLSearchParams({ session: sessionId, name });
  const path = `/api/inference/sandbox-archive/_?${query}`;
  return saveSandboxFile(sessionId, name, `${name}.zip`, path);
}

/** Relative names in this chat's folder; [] when nothing has been written yet. `complete`: that is all of it. */
export async function listSandboxFiles(
  sessionId: string,
): Promise<{ names: string[]; complete: boolean }> {
  const { prefix, query } = sandboxRoutePrefix(sessionId);
  const response = await authFetch(apiUrl(`${prefix}${query}`));
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const { files, complete } = (await response.json()) as {
    files?: unknown;
    complete?: unknown;
  };
  if (!Array.isArray(files)) return { names: [], complete: false };
  const names = files
    .map((entry) => (entry as { name?: unknown } | null)?.name)
    .filter(
      (name): name is string => typeof name === "string" && name.length > 0,
    );
  return { names, complete: complete === true };
}
