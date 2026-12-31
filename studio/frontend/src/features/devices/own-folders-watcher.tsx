// SPDX-License-Identifier: AGPL-3.0-only

import { useEffect } from "react";
import { AUTH_SESSION_STORED_EVENT } from "@/features/auth";
import { folderSupport } from "./in-browser/support";

/** Ganjalf: goes on serving the folders this browser opened, on whichever page the user is. */
export function OwnFoldersWatcher(): null {
  useEffect(() => {
    if (folderSupport() !== "yes") return;
    const start = () =>
      void import("./in-browser/agent").then(
        ({ startOwnFolders }) => startOwnFolders(),
        () => undefined,
      );
    start();
    window.addEventListener(AUTH_SESSION_STORED_EVENT, start);
    return () => window.removeEventListener(AUTH_SESSION_STORED_EVENT, start);
  }, []);
  return null;
}
