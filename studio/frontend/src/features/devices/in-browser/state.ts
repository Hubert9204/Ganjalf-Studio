// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: what the pages show of the folders this browser opened. Apart from ./agent, which is loaded when needed.

import { create } from "zustand";

export interface OwnFolders {
  /** This browser among the devices of the account; null until a folder is opened. */
  deviceId: string | null;
  roots: { id: string; name: string; open: boolean }[];
}

export const useOwnFolders = create<OwnFolders>(() => ({ deviceId: null, roots: [] }));
