// SPDX-License-Identifier: AGPL-3.0-only

// Ganjalf: files of the device this page is on, copied into a project's folder. It works from anywhere Ganjalf is
// opened, for any account: only a folder of the computer that runs Ganjalf is the owner's to choose.

import {
  sandboxUploadListeners,
  uploadToSandbox,
} from "@/components/assistant-ui/sandbox-upload";
import { noteProjectWork } from "@/features/rag/api/rag-api";
import { translate } from "@/i18n";
import { chooseFolder } from "@/lib/dropped-folders";
import { toast } from "@/lib/toast";
import {
  MAX_WORKING_FILES,
  type WorkingFile,
  type WorkingFolder,
  copyAll,
  workingFolder,
} from "@/lib/working-folder-files";

/** Call from a click handler. Says why when there is nothing to copy. */
export function pickWorkingFolder(
  inside: boolean,
  onPicked: (folder: WorkingFolder) => void,
): void {
  chooseFolder((list) => {
    const folder = workingFolder(list, inside);
    if (folder.files.length === 0) {
      toast.info(translate("chatUi.folderEmpty"));
    } else if (folder.files.length > MAX_WORKING_FILES) {
      // A part of a project is worse than none.
      toast.error(
        translate("chatUi.folderTooMany", { count: folder.files.length, max: MAX_WORKING_FILES }),
      );
    } else {
      onPicked(folder);
    }
  });
}

/** Goes on while the page is used; the project's chats wait for it. */
export async function copyIntoProject(
  projectId: string,
  files: readonly WorkingFile[],
  options: { overwrite?: boolean; fresh?: boolean; leftOut?: number } = {},
): Promise<void> {
  if (files.length === 0) return;
  const session = `project-${projectId}`;
  const stop = new AbortController();
  const total = files.length;
  const words = (done: number) => translate("chatUi.folderCopying", { done, total });
  const cancel = { label: translate("common.cancel"), onClick: () => stop.abort() };
  const id = toast.loading(words(0), { duration: Number.POSITIVE_INFINITY, cancel });
  const leaving = (event: BeforeUnloadEvent) => event.preventDefault();
  window.addEventListener("beforeunload", leaving);
  noteProjectWork(projectId, 1);
  let shown = 0;
  try {
    const { copied, there, failed } = await copyAll(
      files,
      ({ file, path }, overwrite) => uploadToSandbox(session, file, overwrite, path),
      {
        overwrite: options.overwrite,
        fresh: options.fresh,
        signal: stop.signal,
        onProgress: (done) => {
          const now = Date.now();
          if (now - shown < 250) return;
          shown = now;
          toast.loading(words(done), { id, duration: Number.POSITIVE_INFINITY, cancel });
        },
      },
    );
    const notes = [
      there.length > 0 && translate("chatUi.folderThere", { count: there.length }),
      failed.length > 0 && translate("chatUi.folderFailed", { count: failed.length }),
      failed.length > 0 && `${failed[0].path}: ${failed[0].reason}`,
      options.leftOut && translate("chatUi.folderLeftOut", { count: options.leftOut }),
    ].filter((note): note is string => typeof note === "string");
    const said = stop.signal.aborted
      ? translate("chatUi.folderStopped", { done: copied, total })
      : translate("chatUi.folderCopied", { count: copied });
    const more = {
      id,
      duration: notes.length > 0 ? 20_000 : 6000,
      description: notes.join("\n") || undefined,
      cancel: undefined,
      action:
        there.length > 0
          ? {
              label: translate("library.chats.folder.replace"),
              onClick: () => void copyIntoProject(projectId, there, { overwrite: true }),
            }
          : undefined,
    };
    if (failed.length > 0) toast.error(said, more);
    else if (there.length > 0 || stop.signal.aborted) toast.info(said, more);
    else toast.success(said, more);
  } finally {
    window.removeEventListener("beforeunload", leaving);
    noteProjectWork(projectId, -1);
    for (const listener of sandboxUploadListeners) listener(session);
  }
}
