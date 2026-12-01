// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the training pages (Train, Data Recipes) exist only while the backend reports
// training_enabled (GANJALF_TRAINING=1); otherwise they lead to the chat.

import { redirect } from "@tanstack/react-router";
import { usePlatformStore } from "@/config/env";
import { requireAuth } from "./auth-guards";

export async function requireTraining(): Promise<void> {
  await requireAuth();
  // null: no backend has answered yet (a frontend-only preview); only an explicit false redirects.
  if (usePlatformStore.getState().trainingEnabled === false) throw redirect({ to: "/chat" });
}
