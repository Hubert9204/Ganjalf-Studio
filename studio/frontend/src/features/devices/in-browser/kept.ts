// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: what the browser keeps for one account: the key of this device, which a page can use and not read, and the
// folders the user opened. Each account has its own, so another who signs in here finds nothing.

import { accountDatabaseName } from "@/lib/account-transition";
import type { Paired } from "./device";

export interface KeptRoot {
  id: string;
  name: string;
  handle: FileSystemDirectoryHandle;
}

export interface Kept {
  paired: Paired | null;
  roots: KeptRoot[];
}

const NAME = "ganjalf-folders";
const STORE = "kept";

async function within<T>(mode: IDBTransactionMode, act: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open(accountDatabaseName(NAME), 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error("the browser keeps nothing"));
  });
  try {
    return await new Promise<T>((resolve, reject) => {
      const work = db.transaction(STORE, mode);
      const request = act(work.objectStore(STORE));
      work.oncomplete = () => resolve(request.result);
      work.onabort = () => reject(work.error ?? new Error("the browser could not keep it"));
    });
  } finally {
    db.close();
  }
}

export async function readKept(): Promise<Kept> {
  const kept = await within<Kept | undefined>("readonly", (store) => store.get("all"));
  return kept ?? { paired: null, roots: [] };
}

export const writeKept = async (kept: Kept): Promise<void> => {
  await within("readwrite", (store) => store.put(kept, "all"));
};
