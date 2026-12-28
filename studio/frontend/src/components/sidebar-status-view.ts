// SPDX-License-Identifier: AGPL-3.0-only

// Import-free so it is testable: what the status box says for each state of the server.

export type SidebarStatusInput = {
  /** The last read of the server failed. */
  offline: boolean;
  /** Nothing has been read yet. */
  connecting: boolean;
  loadingModel: string | null;
  loadPercent: number | null;
  generating: boolean;
  /** Every model held in memory, the chat one first. */
  loadedModels: readonly string[];
  /** The chat's model when it runs somewhere else. */
  remoteModel: string | null;
  /** The chat's model, out of memory while the GPU makes a picture, a voice or a video. */
  setAside?: string | null;
  /** Another account loaded an image or video model in its place. */
  taken?: boolean;
};

export type SidebarStatusView = {
  tone: "off" | "idle" | "ready" | "busy";
  state:
    | "offline"
    | "connecting"
    | "loading"
    | "generating"
    | "ready"
    | "setAside"
    | "taken"
    | "noModel";
  model: string | null;
  /** Models beyond the one named. */
  others: number;
  percent: number | null;
};

export function sidebarStatusView(
  input: SidebarStatusInput,
): SidebarStatusView {
  const model = input.remoteModel ?? input.loadedModels[0] ?? null;
  const others = Math.max(
    0,
    input.loadedModels.length - (input.remoteModel ? 0 : 1),
  );
  const view = { model, others, percent: null };
  if (input.offline) return { ...view, tone: "off", state: "offline" };
  if (input.loadingModel !== null) {
    return {
      tone: "busy",
      state: "loading",
      model: input.loadingModel || model,
      others: 0,
      percent: input.loadPercent,
    };
  }
  // It comes back by itself: "no chat model loaded" sent people to load it again.
  if (!model && input.setAside && !input.connecting) {
    return { ...view, model: input.setAside, tone: "busy", state: "setAside" };
  }
  if (input.generating) return { ...view, tone: "busy", state: "generating" };
  if (input.connecting) return { ...view, tone: "idle", state: "connecting" };
  if (model) return { ...view, tone: "ready", state: "ready" };
  return { ...view, tone: "idle", state: input.taken ? "taken" : "noModel" };
}

/** A load's share done, or null while there is nothing honest to show. */
export function loadPercentOf(
  progress: {
    phase: string | null;
    fraction: number;
    bytes_total: number;
  } | null,
): number | null {
  if (!progress || progress.bytes_total <= 0) return null;
  if (progress.phase === "ready") return 100;
  if (!(progress.fraction > 0)) return null;
  return Math.min(99, Math.round(progress.fraction * 100));
}

/** Memory a model coming or going moves at least, in GB; readings drift by less on their own. */
const MODEL_SIZED_GB = 0.3;

/** Whether held memory moved enough for a model to have come or gone since `before`. */
export function memoryMovedLikeAModel(
  before: readonly (number | null)[],
  now: readonly (number | null)[],
): boolean {
  return now.some((value, index) => {
    const old = before[index] ?? null;
    if (value === null || old === null) return value !== old;
    return Math.abs(value - old) >= MODEL_SIZED_GB;
  });
}
