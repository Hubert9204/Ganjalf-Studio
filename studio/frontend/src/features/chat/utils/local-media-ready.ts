// SPDX-License-Identifier: AGPL-3.0-only

// The images and video barrels export only their pages; the status calls alone keep those pages out of the chat chunk.
// eslint-disable-next-line no-restricted-imports
import { getDiffusionStatus } from "@/features/images/api";
// eslint-disable-next-line no-restricted-imports
import { getVideoStatus } from "@/features/video/api";
import {
  localMediaReadyFromStatus,
  useChatRuntimeStore,
} from "../stores/chat-runtime-store";

/** Reads from the server whether this chat can make pictures or videos here. */
export async function readLocalMediaReady(signal?: AbortSignal): Promise<void> {
  const [image, video] = await Promise.allSettled([
    getDiffusionStatus(signal),
    getVideoStatus(signal),
  ]);
  if (signal?.aborted) return;
  const store = useChatRuntimeStore.getState();
  const ready = localMediaReadyFromStatus(
    image.status === "fulfilled" ? image.value : null,
    video.status === "fulfilled" ? video.value : null,
  );
  // A request that failed says nothing: a tool taken away for it would have the whole chat read again.
  store.setLocalMediaModelsReady({
    image: image.status === "fulfilled" ? ready.image : store.localImageModelReady,
    video: video.status === "fulfilled" ? ready.video : store.localVideoModelReady,
  });
}

const LONGEST_WAIT_MS = 1500;

/**
 * Before a message is sent: the page read this when it opened, with no chat model loaded yet, and learnt of the
 * change only after the first message. The second one then offered a tool more, at the head of the prompt, and a chat
 * of 71,000 tokens was read again from the start.
 */
export async function settleLocalMediaReady(): Promise<void> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), LONGEST_WAIT_MS);
  try {
    await readLocalMediaReady(controller.signal);
  } catch {
    // The message goes with what the page knew.
  } finally {
    clearTimeout(timer);
  }
}
