// SPDX-License-Identifier: AGPL-3.0-only

/** The stickers offered before Ganjalf 3.0. They are gone: who had picked one gets the default. */
const OLD_STICKER = /(?:^|\/)Sloth(?:%20| )emojis\//i;

/** The picture an account chose itself, or null for the default avatar. */
export function ownPicture(url: string | null | undefined): string | null {
  return url && !OLD_STICKER.test(url) ? url : null;
}
