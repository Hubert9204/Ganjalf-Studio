// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useLocale } from "@/i18n";
import { say } from "@/i18n/say";
import { useMemo } from "react";
import type { StreamdownProps } from "streamdown";

/** What the buttons of a table say, in the reader's language: Streamdown speaks English. */
export function useTableLabels(): NonNullable<StreamdownProps["translations"]> {
  const locale = useLocale();
  // biome-ignore lint/correctness/useExhaustiveDependencies: say() reads the language, which locale stands for
  return useMemo(
    () => ({
      close: say("Close"),
      copied: say("Copied"),
      copyTable: say("Copy table"),
      copyTableAsCsv: say("Copy table as {format}", { format: "CSV" }),
      copyTableAsMarkdown: say("Copy table as {format}", { format: "Markdown" }),
      copyTableAsTsv: say("Copy table as {format}", { format: "TSV" }),
      downloadTable: say("Download table"),
      downloadTableAsCsv: say("Download table as {format}", { format: "CSV" }),
      downloadTableAsMarkdown: say("Download table as {format}", { format: "Markdown" }),
      imageNotAvailable: say("Image not available"),
      viewFullscreen: say("View fullscreen"),
      exitFullscreen: say("Exit fullscreen"),
    }),
    [locale],
  );
}
