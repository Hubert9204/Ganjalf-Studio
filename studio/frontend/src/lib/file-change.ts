// SPDX-License-Identifier: AGPL-3.0-only

/** A change to a file as a person reads it: which file, what goes, what comes. The user approves what they can read, and
 *  a call written as JSON has its line ends as "\n" and everything on one line. */

export type FileChange = {
  path: string;
  /** `removed` is null for a whole file written from the start. */
  parts: { removed: string | null; added: string; everywhere: boolean }[];
};

const KNOWN = new Set(["path", "content", "old_string", "new_string", "edits"]);
const KNOWN_IN_EDIT = new Set(["old_string", "new_string", "replace_all"]);

function record(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

/** Null when the call has anything this does not show: the card then shows it as it was sent, never a part of it. */
export function readFileChange(argsText: string | undefined): FileChange | null {
  let sent: Record<string, unknown> | null;
  try {
    sent = record(JSON.parse(argsText ?? ""));
  } catch {
    return null;
  }
  if (!sent || typeof sent.path !== "string" || !sent.path) return null;
  if (Object.keys(sent).some((key) => !KNOWN.has(key))) return null;
  const { content, edits } = sent;
  const pair = sent.old_string !== undefined || sent.new_string !== undefined;
  // One way of writing at a time: with two, which one counts is the server's to say.
  if ([content !== undefined, pair, edits !== undefined].filter(Boolean).length !== 1) return null;
  if (content !== undefined) {
    return typeof content === "string"
      ? { path: sent.path, parts: [{ removed: null, added: content, everywhere: false }] }
      : null;
  }
  const list = pair ? [{ old_string: sent.old_string, new_string: sent.new_string }] : edits;
  if (!Array.isArray(list) || list.length === 0) return null;
  const parts: FileChange["parts"] = [];
  for (const item of list) {
    const edit = record(item);
    if (!edit || Object.keys(edit).some((key) => !KNOWN_IN_EDIT.has(key))) return null;
    const { old_string: old, new_string: fresh, replace_all: all } = edit;
    if (typeof old !== "string" || typeof fresh !== "string") return null;
    if (all !== undefined && typeof all !== "boolean") return null;
    parts.push({ removed: old || null, added: fresh, everywhere: all === true });
  }
  return { path: sent.path, parts };
}
