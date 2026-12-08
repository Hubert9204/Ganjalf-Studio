// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: hears from the server that something changed, on whichever device it was done
// (backend core/live.py). The answer is a value per topic: after a break the page compares values, so
// no change is missed and none is applied twice. Free of imports for the tests.

export type LiveTopic = "chats" | "projects" | "work" | "devices" | "approvals" | "running";
export type LiveTopics = Partial<Record<LiveTopic, string>>;

export interface LiveDeps {
  /** One request the server holds until a topic is not what `since` says; throws when it fails. */
  wait: (since: string, signal: AbortSignal) => Promise<LiveTopics>;
  /** Whether this page should listen now: in view, and signed in. */
  wanted: () => boolean;
  sleep: (ms: number, signal: AbortSignal) => Promise<void>;
}

export interface LiveChannel {
  /** Calls `listener` when one of `topics` changed, and after a break in the connection. */
  on: (topics: readonly LiveTopic[], listener: () => void) => () => void;
  /** Looks again whether to listen: the page went out of view, or came back. */
  wake: () => void;
  /** Starts over: another account signed in, or none is. */
  restart: () => void;
}

const BETWEEN_MS = 500;
const FIRST_RETRY_MS = 1_000;
const LAST_RETRY_MS = 30_000;

function describe(topics: LiveTopics): string {
  return Object.entries(topics)
    .map(([name, value]) => `${name}:${value}`)
    .join(",");
}

export function createLiveChannel(deps: LiveDeps): LiveChannel {
  const listeners = new Map<() => void, readonly LiveTopic[]>();
  let running: AbortController | null = null;
  // Kept while the page is out of view, so that coming back shows what happened meanwhile.
  let known: LiveTopics | null = null;
  let broken = false;

  const tell = (changed: ((topic: LiveTopic) => boolean) | null) => {
    for (const [listener, topics] of [...listeners]) {
      if (changed === null || topics.some(changed)) listener();
    }
  };

  const listen = async (signal: AbortSignal) => {
    let retry = FIRST_RETRY_MS;
    while (!signal.aborted) {
      try {
        const topics = await deps.wait(known ? describe(known) : "", signal);
        if (signal.aborted) return;
        const before = known;
        known = topics;
        retry = FIRST_RETRY_MS;
        if (broken) {
          // Perhaps another server now, with the same values for other content: read all again.
          broken = false;
          tell(null);
        } else if (before) {
          // Without one, the pages just loaded what they show: this is only where to start from.
          tell((topic) => topics[topic] !== before[topic]);
        }
        // An agent at work changes something all the time: twice a second is enough for a reader.
        if (before) await deps.sleep(BETWEEN_MS, signal);
      } catch {
        if (signal.aborted) return;
        known = null;
        broken = true;
        await deps.sleep(retry, signal);
        retry = Math.min(retry * 2, LAST_RETRY_MS);
      }
    }
  };

  const wake = () => {
    const wanted = listeners.size > 0 && deps.wanted();
    if (wanted && running === null) {
      const controller = new AbortController();
      running = controller;
      void listen(controller.signal).finally(() => {
        if (running === controller) running = null;
      });
    } else if (!wanted && running !== null) {
      running.abort();
      running = null;
    }
  };

  return {
    on(topics, listener) {
      listeners.set(listener, topics);
      wake();
      return () => {
        listeners.delete(listener);
        wake();
      };
    },
    wake,
    restart() {
      running?.abort();
      running = null;
      known = null;
      broken = false;
      wake();
    },
  };
}
