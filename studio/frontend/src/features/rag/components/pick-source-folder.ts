// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { translate } from "@/i18n";
import { MAX_FOLDER_FILES, openFolderPicker } from "@/lib/dropped-folders";
import { toast } from "@/lib/toast";
import { SUPPORTED_SOURCES_HINT, isSupportedSourceName } from "./source-drop-policy";
import type { RagUploadItem } from "./use-rag-documents";

/** Every document of a chosen folder and its subfolders. Call from a click handler. */
export function pickSourceFolder(onItems: (items: RagUploadItem[]) => void): void {
  openFolderPicker(({ files, truncated }) => {
    if (files.length === 0) {
      toast.info(translate("chatRag.noneInFolder"), { description: SUPPORTED_SOURCES_HINT });
      return;
    }
    if (truncated > 0) {
      toast.info(translate("chatRag.folderCut", { count: MAX_FOLDER_FILES }));
    }
    onItems(files.map((file) => ({ kind: "file" as const, file })));
  }, isSupportedSourceName);
}
