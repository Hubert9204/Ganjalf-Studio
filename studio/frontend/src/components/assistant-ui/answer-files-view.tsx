// SPDX-License-Identifier: AGPL-3.0-only

import { useAuiState } from "@assistant-ui/react";
import { type FC, useMemo } from "react";
import { answerFiles } from "./answer-files";
import { SandboxFiles } from "./sandbox-files-view";

/** Under a finished answer, the files it says are ready. */
export const AnswerFiles: FC = () => {
  const content = useAuiState(({ message }) =>
    message.status?.type === "running" || !Array.isArray(message.content) ? null : message.content,
  );
  const made = useMemo(() => (content ? answerFiles(content) : []), [content]);
  return made.map(({ sessionId, files }) => (
    <SandboxFiles key={sessionId} className="mt-3" sessionId={sessionId} files={files} />
  ));
};
