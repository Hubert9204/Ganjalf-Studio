// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: what this browser may do with the folders of the computer Ganjalf runs on. The server
// decides by the connection, so 127.0.0.1 and the LAN address of the same computer are alike.

import { useEffect, useState } from "react";
import { getProjectFolderAccess } from "../api/chat-api";

type Access = Awaited<ReturnType<typeof getProjectFolderAccess>>;

const NONE: Access = { serverPath: false, thisComputer: false };
/** The answer changes when remote access is switched on or off, so it is asked again, not kept. */
const FRESH_MS = 3000;
let last = NONE;
let asked: { at: number; answer: Promise<Access> } | null = null;

export function loadProjectFolderAccess(now = Date.now()): Promise<Access> {
  if (!asked || now - asked.at > FRESH_MS) {
    const request = {
      at: now,
      answer: getProjectFolderAccess().then(
        (value) => {
          last = value;
          return value;
        },
        () => {
          if (asked === request) asked = null;
          return NONE;
        },
      ),
    };
    asked = request;
  }
  return asked.answer;
}

export function useProjectFolderAccess(enabled = true): Access {
  const [access, setAccess] = useState(last);
  useEffect(() => {
    if (!enabled) return;
    let live = true;
    const ask = () =>
      void loadProjectFolderAccess().then((value) => {
        if (live) setAccess(value);
      });
    ask();
    window.addEventListener("focus", ask);
    return () => {
      live = false;
      window.removeEventListener("focus", ask);
    };
  }, [enabled]);
  return enabled ? access : NONE;
}

/** The browser runs on the machine Ganjalf runs on: what opens there is seen here. */
export function useThisComputer(): boolean {
  return useProjectFolderAccess().thisComputer;
}
