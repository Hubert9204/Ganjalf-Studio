// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: what this browser may do with the folders of the computer Ganjalf runs on. The server
// decides by the connection, so 127.0.0.1 and the LAN address of the same computer are alike.

import { useEffect, useState } from "react";
import { getProjectFolderAccess } from "../api/chat-api";

type Access = Awaited<ReturnType<typeof getProjectFolderAccess>>;

const NONE: Access = { serverPath: false, thisComputer: false };
let known: Promise<Access> | null = null;

function load(): Promise<Access> {
  known ??= getProjectFolderAccess().catch(() => {
    known = null;
    return NONE;
  });
  return known;
}

export function useProjectFolderAccess(enabled = true): Access {
  const [access, setAccess] = useState(NONE);
  useEffect(() => {
    if (!enabled) return;
    let live = true;
    void load().then((value) => {
      if (live) setAccess(value);
    });
    return () => {
      live = false;
    };
  }, [enabled]);
  return enabled ? access : NONE;
}

/** The browser runs on the machine Ganjalf runs on: what opens there is seen here. */
export function useThisComputer(): boolean {
  return useProjectFolderAccess().thisComputer;
}
