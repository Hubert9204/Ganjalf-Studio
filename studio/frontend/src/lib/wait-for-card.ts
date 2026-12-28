// SPDX-License-Identifier: AGPL-3.0-only

// Ganjalf: a model that cannot load because someone else is using the graphics card waits for its turn instead of
// giving up. The server refuses such a load at once and says when to ask again (409 with Retry-After).

const SOONEST_S = 2;
const LATEST_S = 15;
const SLICE_MS = 250;

/** The person stopped waiting: nothing failed. */
export class StoppedWaitingError extends Error {
  /** Read by the automatic load: this is no fault of the model. */
  readonly unslothUserCancelled = true;
  constructor() {
    super("The wait for the graphics card was cancelled.");
    this.name = "StoppedWaitingError";
  }
}

/** After how many seconds to ask again, or null where waiting would change nothing. */
export function cardBusyFor(failure: unknown): number | null {
  if (!(failure instanceof Error)) return null;
  const { status, headers, detail } = failure as { status?: unknown; headers?: unknown; detail?: unknown };
  if (status !== 409) return null;
  // Images and Video keep the headers of the refusal, the chat model its body.
  const said = detail as { error?: unknown; retry_after?: unknown } | null | undefined;
  const asked =
    (headers as Record<string, string> | undefined)?.["retry-after"] ??
    (said?.error === "gpu_busy" ? (said.retry_after ?? LATEST_S) : null);
  if (asked === null) return null;
  // The estimate is for the whole answer; the card is often free sooner.
  return Math.min(LATEST_S, Math.max(SOONEST_S, Number(asked) || LATEST_S));
}

export interface Turn {
  /** Whether the load is still asked for: false ends the wait. */
  wanted: () => boolean;
  /** Called at every refusal, to say so. */
  waiting: () => void;
  pause?: number;
}

/** Runs `start` again until the card is free. */
export async function whenCardIsFree<T>(
  start: () => Promise<T>,
  { wanted, waiting, pause = SLICE_MS }: Turn,
): Promise<T> {
  for (;;) {
    try {
      return await start();
    } catch (failure) {
      const seconds = cardBusyFor(failure);
      if (seconds === null) throw failure;
      if (!wanted()) throw new StoppedWaitingError();
      waiting();
      for (let slices = (seconds * 1000) / SLICE_MS; slices > 0; slices--) {
        await new Promise((resolve) => setTimeout(resolve, pause));
        if (!wanted()) throw new StoppedWaitingError();
      }
    }
  }
}

/** A load that waits for its turn. */
export const inTurn =
  <Body, T>(start: (body: Body) => Promise<T>) =>
  (body: Body, turn: Turn): Promise<T> =>
    whenCardIsFree(() => start(body), turn);
