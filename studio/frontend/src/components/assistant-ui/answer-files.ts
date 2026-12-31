// SPDX-License-Identifier: AGPL-3.0-only

import { SANDBOX_FILE_TOOLS, type SandboxFile, isSandboxToolResult } from "./sandbox-files.ts";

interface Part {
  type?: string;
  toolName?: string;
  result?: unknown;
  text?: string;
}

const escaped = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Whether a text names a file, by itself: "guida.html", not "la-guida.html" nor "guida.html.bak". */
const names = (text: string, name: string) =>
  new RegExp(`(?<![\\p{L}\\p{N}_-])${escaped(name)}(?![\\p{L}\\p{N}_-]|\\.[\\p{L}\\p{N}])`, "iu").test(text);

/** Whether it is already there to click: a link, or a picture shown in the text. */
const linked = (text: string, name: string) =>
  new RegExp(`\\]\\([^)\\n]*${escaped(encodeURI(name))}[)?#]|\\]\\([^)\\n]*${escaped(name)}[)?#]`, "iu").test(text);

/** What creative_cad exports: cad-<name>/<part>.stl, the same for another CAD, and the measures to mount it. */
const PIECE = /^cad-[^/]+\/[^/]+(?:\.(?:stl|step|3mf)|-mm\.png)$/;
/** A song, to be played under the answer whatever the answer says of it. */
const SONG = /^[^/]+\.(?:mp3|wav)$/;
/** The drawing of the wires, by the check that passed them. */
const WIRES = /^wiring\/.*\.(?:png|pdf|kicad_sch)$/;
const WIRES_FROM = /^(?:check_wiring|engineering)$/;

/**
 * The files an answer hands over: made in this turn and named in its closing words. "The guide is ready:
 * guida.html" gave nothing to click, and the file was in a closed card far above. The drawing of the wires that
 * were checked is handed over also when the answer does not name it: another one in its place is not checked. So is
 * the piece to print, of the last build: "mensola.stl" was named, and the file was mensola-cassa.stl.
 */
export function answerFiles(parts: readonly Part[]): { sessionId: string; files: SandboxFile[] }[] {
  const made = new Map<string, { sessionId: string; file: SandboxFile; always?: boolean }>();
  let closing = "";
  for (const part of parts) {
    if (part.type === "text") closing += `${part.text ?? ""}\n`;
    if (part.type !== "tool-call") continue;
    closing = "";
    if (!SANDBOX_FILE_TOOLS.has(part.toolName ?? "") || !isSandboxToolResult(part.result)) continue;
    const { sessionId, files } = part.result as { sessionId: string; files?: SandboxFile[] | null };
    // Handed over by themselves: what was exported or checked last. The wires before those were on the mains, and were
    // left for others.
    const kind =
      part.toolName === "creative_cad"
        ? PIECE
        : part.toolName === "generate_music"
          ? SONG
          : WIRES_FROM.test(part.toolName ?? "")
            ? WIRES
            : null;
    const own = kind ? (files ?? []).filter((file) => kind.test(file.name)) : [];
    if (kind && own.length > 0)
      for (const one of made.values()) if (kind.test(one.file.name) && one.sessionId === sessionId) one.always = false;
    // The last time a file was written has its size.
    for (const file of sessionId ? (files ?? []) : []) {
      const always = own.includes(file);
      made.set(`${sessionId}\n${file.name}`, { sessionId, file, always });
    }
  }
  const found = new Map<string, SandboxFile[]>();
  for (const { sessionId, file, always } of made.values()) {
    const name = file.name.slice(file.name.lastIndexOf("/") + 1);
    if (!(always || names(closing, name)) || linked(closing, name)) continue;
    found.set(sessionId, [...(found.get(sessionId) ?? []), file]);
  }
  return [...found].map(([sessionId, files]) => ({ sessionId, files }));
}
