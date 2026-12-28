// SPDX-License-Identifier: AGPL-3.0-only

// Ganjalf: what was read for an answer. It says where the model looked and found something, not that every sentence
// comes from there: for that there is "Check the sources".

import { parseCitations } from "../../components/assistant-ui/citation-utils.ts";
import { toolState } from "../../components/assistant-ui/tool-state.ts";

export type SourceKind = "documents" | "web" | "both" | "nothing";

interface Part {
  type?: string;
  toolName?: string;
  result?: unknown;
  sourceType?: string;
}

/** Mirrors EMPTY_SEARCH_RESULTS and EMPTY_PAGE_TEXT in backend core/inference/tools.py. */
const NOTHING =
  /^(?:No results found(?: within the website access limits)?\.|No images found for: .*|Search cancelled\.|\(page returned no readable text\)|\((?:PDF contains no extractable text|PDF content could not be read as text|[^()]*; not readable as text)[^()]*\))$/;

/** Asked to open what is no document of the chat, such as a file it had just made: nothing was looked for. */
const NO_DOCUMENT = /^Error: (?:no documents are attached|there is no document named)/;

function foundSomething(result: unknown): boolean {
  const text = typeof result === "string" ? result.trim() : JSON.stringify(result ?? "");
  return text.length > 2 && toolState(undefined, result) === "done" && !NOTHING.test(text);
}

/** Null where nothing was looked for: an answer that needed no source is no lesser one. */
export function sourceKind(parts: readonly Part[]): SourceKind | null {
  let documents = false;
  let web = false;
  let looked = false;
  for (const part of parts) {
    if (part.type === "source" && part.sourceType === "url") web = true;
    // A search the user refused was not made.
    if (part.type !== "tool-call" || part.result == null || toolState(undefined, part.result) === "cancelled") continue;
    if (part.toolName === "search_knowledge_base") {
      looked = true;
      documents ||= parseCitations(part.result).some((one) => one.text.trim() !== "");
    } else if (part.toolName === "view_document_page") {
      if (NO_DOCUMENT.test(String(part.result))) continue;
      looked = true;
      documents ||= foundSomething(part.result);
    } else if (part.toolName === "web_search") {
      looked = true;
      web ||= foundSomething(part.result);
    }
  }
  if (documents && web) return "both";
  if (documents) return "documents";
  if (web) return "web";
  return looked ? "nothing" : null;
}
