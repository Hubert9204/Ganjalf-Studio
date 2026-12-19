// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { validateChatSearch } from "@/features/chat/chat-search";
import { getAuthSessionMark } from "@/features/auth/session";
import { draftChatEntry, recoverSavedDraftChat } from "@/features/chat/utils/draft-chat-recovery";
import {
  rememberQueryDraftToResume,
  seedQueryDraft,
  takeQueryDraftToResume,
} from "@/features/chat/query-draft";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { isQueryDraftId } from "@/features/chat/utils/composer-draft";
import { createRoute, redirect } from "@tanstack/react-router";
import { requireAuth } from "../auth-guards";
import { Route as rootRoute } from "./__root";

export const Route = createRoute({
  getParentRoute: () => rootRoute,
  path: "/chat",
  staticData: { titleKey: "routes.chat" },
  beforeLoad: async ({ search, location, preload, abortController }) => {
    try {
      await requireAuth(search.q);
    } catch (signIn) {
      if (!preload && isQueryDraftId(search.new)) rememberQueryDraftToResume(search.new);
      throw signIn;
    }
    if (preload || abortController.signal.aborted) return;
    if (!search.q) {
      const saved = recoverSavedDraftChat(draftChatEntry(
        getAuthSessionMark(), location.state.__TSR_key,
        location.pathname, location.searchStr,
      ));
      if (saved) {
        // The normal thread route validates that this row still exists and is
        // readable by the signed-in account; never restore private draft data.
        throw redirect({
          to: "/chat",
          search: { thread: saved, ...(search.project ? { project: search.project } : {}) },
          replace: true,
        });
      }
      const bare = !search.new && !search.thread && !search.compare && !search.project;
      const resume = bare ? takeQueryDraftToResume() : null;
      if (resume) throw redirect({ to: "/chat", search: { new: resume }, replace: true });
      return;
    }
    const store = useChatRuntimeStore.getState();
    const nonce = seedQueryDraft(search.q, store.incognito);
    store.setActiveThreadId(null);
    store.setActiveProjectId(null);
    // Dropping `q` from the URL means a reload or Back never seeds it again.
    throw redirect({ to: "/chat", search: { new: nonce }, replace: true });
  },
  validateSearch: (search: Record<string, unknown>) => validateChatSearch(search),
  component: () => null,
});
