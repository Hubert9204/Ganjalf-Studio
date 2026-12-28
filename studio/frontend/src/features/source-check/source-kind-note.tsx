// SPDX-License-Identifier: AGPL-3.0-only

import { useT } from "@/i18n";
import type { TranslationKey } from "@/i18n";
import { useAuiState } from "@assistant-ui/react";
import type { FC } from "react";
import { type SourceKind, sourceKind } from "./source-kind";

const LABEL: Record<SourceKind, TranslationKey> = {
  documents: "answerReports.readDocuments",
  web: "answerReports.readWeb",
  both: "answerReports.readBoth",
  nothing: "answerReports.readNothing",
};

/** Under an answer that looked something up: in the user's documents, on the web, in both, or in vain. */
export const SourceKindNote: FC = () => {
  const t = useT();
  const kind = useAuiState(({ message }) =>
    message.status?.type === "running" || !Array.isArray(message.content) ? null : sourceKind(message.content),
  );
  if (!kind) return null;
  return (
    <p
      role="note"
      className={`mt-2 text-ui-12 ${kind === "nothing" ? "text-amber-600 dark:text-amber-400" : "text-muted-foreground"}`}
    >
      {t(LABEL[kind])}
    </p>
  );
};
