// SPDX-License-Identifier: AGPL-3.0-only

// The runtime deliberately keeps the "new chat" route while the first turn runs.
// Changing routes at that point can remount a legacy runtime and abort inference.
// Instead bind the saved chat to this tab's current history entry, then resolve
// that entry to the normal thread route on the next page load.
type DraftEntry = {
  session: string;
  entry: string;
  path: string;
};

const STORAGE_KEY = "ganjalf.saved-draft-chat";
// A router invalidation in the current document can call beforeLoad again.
// Only a different document (reload) may redirect an entry we just saved.
const DOCUMENT_ID = `${Date.now()}.${Math.random()}`;

export function draftChatEntry(
  session: string | null,
  entry: unknown,
  pathname: string,
  search: string,
): DraftEntry | null {
  if (!session || typeof entry !== "string" || !entry || pathname !== "/chat") return null;
  const params = new URLSearchParams(search);
  if (params.has("thread") || params.has("compare") || params.has("q")) return null;
  return { session, entry, path: pathname + search };
}

export function currentDraftChatEntry(session: string | null): DraftEntry | null {
  if (typeof window === "undefined") return null;
  try {
    return draftChatEntry(
      session, window.history.state?.__TSR_key,
      window.location.pathname, window.location.search,
    );
  } catch {
    return null;
  }
}

function sameDraft(a: DraftEntry | null, b: DraftEntry | null): boolean {
  return Boolean(a && b && a.session === b.session && a.entry === b.entry && a.path === b.path);
}

export function rememberSavedDraftChat(
  started: DraftEntry | null,
  current: DraftEntry | null,
  threadId: string,
  documentId = DOCUMENT_ID,
): void {
  if (!started || !sameDraft(started, current) || !threadId) return;
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify({ ...started, threadId, documentId }));
  } catch { /* Storage restrictions only disable automatic reopen. */ }
}

export function recoverSavedDraftChat(
  current: DraftEntry | null,
  documentId = DOCUMENT_ID,
): string | null {
  if (!current) return null;
  try {
    const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? "null");
    if (!sameDraft(current, saved) || saved.documentId === documentId ||
      typeof saved?.threadId !== "string" || !saved.threadId) return null;
    return saved.threadId;
  } catch {
    return null;
  }
}
