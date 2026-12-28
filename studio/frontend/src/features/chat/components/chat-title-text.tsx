// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";

/** What the server calls a chat until it has a title. It stays the stored name: only what is shown changes. */
const UNTITLED = "New Chat";

export function ChatTitleText({ title }: { title: string }) {
  const t = useT();
  return title === UNTITLED ? t("linkMenu.newChat") : title;
}
