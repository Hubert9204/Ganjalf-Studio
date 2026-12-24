// SPDX-License-Identifier: AGPL-3.0-only

import { useT } from "@/i18n";
import { useAui, useAuiState } from "@assistant-ui/react";
import { type FC, useMemo } from "react";
import { pagesCitedUnread } from "./cited-pages";

/** Under an answer that names pages of the user's documents the model never had. */
export const UnreadPagesNote: FC = () => {
  const t = useT();
  const aui = useAui();
  const id = useAuiState(({ message }) => message.id);
  const content = useAuiState(({ message }) => message.content);
  const running = useAuiState(({ message }) => message.status?.type === "running");
  const pages = useMemo(() => {
    if (running) return [];
    const messages = aui.thread().getState().messages;
    const at = messages.findIndex((message) => message.id === id);
    return pagesCitedUnread([...messages.slice(0, at).map((message) => message.content), content]);
  }, [aui, id, content, running]);
  if (pages.length === 0) return null;
  return (
    <p role="note" className="mt-2 text-ui-12 text-amber-600 dark:text-amber-400">
      {t("answerReports.pagesNotRead", { pages: pages.slice(0, 8).join(", ") })}
    </p>
  );
};
