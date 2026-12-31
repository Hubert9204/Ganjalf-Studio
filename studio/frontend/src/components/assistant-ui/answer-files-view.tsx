// SPDX-License-Identifier: AGPL-3.0-only

import { useAuiState } from "@assistant-ui/react";
import { type FC, useMemo } from "react";
import { answerFiles } from "./answer-files";
import { AudioPlayer } from "./audio-player";
import { sandboxFilePath } from "./sandbox-files";
import { SandboxFiles } from "./sandbox-files-view";
import { useSandboxImage } from "./use-sandbox-image";

/** What every browser plays, and the type it wants: the server sends any file as bytes. */
const SOUNDS: Record<string, string> = { mp3: "audio/mpeg", wav: "audio/wav", ogg: "audio/ogg", m4a: "audio/mp4" };
const soundOf = (name: string) => SOUNDS[name.slice(name.lastIndexOf(".") + 1).toLowerCase()];

const Sound: FC<{ sessionId: string; name: string }> = ({ sessionId, name }) => {
  const { ref, state } = useSandboxImage<HTMLDivElement>(sandboxFilePath(sessionId, name), soundOf(name));
  return (
    <div ref={ref} data-slot="answer-sound">
      {state.status === "loaded" ? <AudioPlayer src={state.url} filename={name.slice(name.lastIndexOf("/") + 1)} /> : null}
    </div>
  );
};

/** Under a finished answer, the files it says are ready. */
export const AnswerFiles: FC = () => {
  const content = useAuiState(({ message }) =>
    message.status?.type === "running" || !Array.isArray(message.content) ? null : message.content,
  );
  const made = useMemo(() => (content ? answerFiles(content) : []), [content]);
  return made.map(({ sessionId, files }) => (
    <div key={sessionId} className="mt-3">
      {files
        .filter((file) => soundOf(file.name))
        .slice(0, 4)
        .map((file) => (
          <Sound key={file.name} sessionId={sessionId} name={file.name} />
        ))}
      <SandboxFiles sessionId={sessionId} files={files} />
    </div>
  ));
};
