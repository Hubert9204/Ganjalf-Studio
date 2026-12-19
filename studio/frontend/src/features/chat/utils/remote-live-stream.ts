// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Compatibility with older saved checkpoints. A timestamp written by a tab is
 * not proof of a server-side run, let alone of another device. Only the durable
 * run registry establishes liveness. An old legacy view marker represented an
 * interrupted checkpoint, so restore that status rather than inventing a lock. */
export function stripLegacyStreamMetadata(custom: Record<string, unknown>): Record<string, unknown> {
  if (!("liveElsewhere" in custom) && !("streamHeartbeatAt" in custom)) return custom;
  const { liveElsewhere, streamHeartbeatAt: _heartbeat, ...rest } = custom;
  if (liveElsewhere === true && !rest.incomplete && typeof rest.generationRunId !== "string") {
    rest.incomplete = { reason: "interrupted" };
  }
  return rest;
}
