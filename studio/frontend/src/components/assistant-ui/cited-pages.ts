// SPDX-License-Identifier: AGPL-3.0-only

import { parseCitations } from "./citation-utils.ts";

const WORDS = [
  "pages?|pp?\\.|pagin[ae]|pagg?\\.|páginas?|págs?\\.|seiten?|sidan?|sidor|stron[aęyie]*|str\\.",
  "stran[aěuy]*|sayfa|halaman|hal\\.|trang|страниц[аеуы]?|стр\\.|сторінк[аиу]|сторінці|с\\.",
  "صفحة|الصفحة|صفحه|עמוד|पृष्ठ|หน้า|ページ|페이지|第",
].join("|");
const CITED = new RegExp(
  `(?<![\\p{L}\\p{N}])(?:${WORDS})\\s*((?:\\d{1,4})(?:\\s*(?:[-–,]|e|and|y|et|und|en)\\s*\\d{1,4}(?!\\p{L}))*)`,
  "giu",
);
const LONGEST_RANGE = 40;
// "9 A a pagina 1 e 5 A a pagina 3": the 5 is a current. Case counts: "pagine 1 e 5 a colori" are two pages.
const MEASURED =
  /^(?:[.,]\d+)?\s*(?:[°%€$Ω]|(?:[pnµumckMG]?(?:A|V|W|Hz|Ω|F|H|Pa|J|N|m|g|s|l|B|bit|byte|bar)|dB|rpm|min|h|K|LUFS|MiB|GiB)(?![\p{L}\p{N}]))/u;
const LAST = /\s*(?:[-–,]|e|and|y|et|und|en)\s*\d{1,4}(?:,\d{1,4})?$/iu;
// "Pagina 142 (pag. 3-6 del capitolo)": the number printed on that page, chapter and page. Of several pages
// one writes "pagine 3-6", so only the singular is read this way, and only inside brackets.
const PRINTED =
  /(\([^()\n]{0,60}?)(?<!\p{L})(?:page|p\.|pagina|pag\.|página|pág\.|seite|s\.|sida)\s*\d{1,3}\s*[-–.]\s*\d{1,3}(?!\d)/giu;

/** Every page number a text refers to: "pagina 12", "pp. 3-5, 9". A count ("12 pagine") is not one. */
export function pagesInText(text: string): number[] {
  const found = new Set<number>();
  // Code and formulas hold numbers that are no page.
  const plain = text
    .replace(/```[\s\S]*?(?:```|$)|`[^`\n]*`|\$\$[\s\S]*?\$\$/g, " ")
    .replace(PRINTED, "$1");
  for (const match of plain.matchAll(CITED)) {
    const rest = plain.slice(match.index + match[0].length);
    const list = MEASURED.test(rest) ? match[1].replace(LAST, "") : match[1];
    for (const range of list.matchAll(/(\d+)(?:\s*[-–]\s*(\d+))?/g)) {
      const from = Number(range[1]);
      const to = range[2] ? Number(range[2]) : from;
      for (let page = from; page <= Math.min(to, from + LONGEST_RANGE); page++)
        found.add(page);
    }
  }
  return [...found].sort((a, b) => a - b);
}

/**
 * The text without its page references, to look at the other numbers it holds. "Pagina 2, 4600 ore" names one page:
 * a number that has a measure after it, or is no page known here, stays.
 */
export function withoutPages(
  text: string,
  known: ReadonlySet<number>,
  measured: (rest: string) => boolean,
): string {
  return text.replace(CITED, (whole: string, list: string, at: number) => {
    const first = /^\d+(?:\s*[-–]\s*\d+)?/.exec(list)?.[0] ?? list;
    const others = list.slice(first.length);
    const rest = text.slice(at + whole.length);
    if (measured(rest) || /^[.,]\d/.test(rest))
      return ` ${list.slice(/^\d+/.exec(list)?.[0].length)}`;
    return ` ${others.replace(/\d+/g, (number) => (known.has(Number(number)) ? " " : number))}`;
  });
}

interface Part {
  type?: string;
  toolName?: string;
  args?: unknown;
  result?: unknown;
  text?: string;
}

/** The pages of the user's documents the model was given: found by a search, or opened. */
export function pagesRead(parts: readonly Part[]): Set<number> {
  const read = new Set<number>();
  for (const part of parts) {
    if (part.type !== "tool-call" || part.result == null) continue;
    if (part.toolName === "search_knowledge_base") {
      for (const citation of parseCitations(part.result)) {
        if (citation.page != null) read.add(citation.page);
      }
    } else if (part.toolName === "view_document_page") {
      const page = Number((part.args as { page?: unknown } | undefined)?.page);
      if (Number.isInteger(page) && !String(part.result).startsWith("Error"))
        read.add(page);
    }
  }
  return read;
}

/**
 * Pages the last answer refers to that the model never had before it. Empty where no page was read at
 * all: then the numbers are not about these documents.
 */
export function pagesCitedUnread(
  messages: readonly (readonly Part[])[],
): number[] {
  const read = pagesRead(messages.flat());
  if (read.size === 0) return [];
  // What the user wrote or a passage says can be repeated: only a number from nowhere is flagged.
  const known = new Set(
    messages.slice(0, -1).flatMap((parts) => pagesInText(textOf(parts))),
  );
  for (const part of messages.flat()) {
    if (part.type !== "tool-call" || part.toolName !== "search_knowledge_base")
      continue;
    for (const citation of parseCitations(part.result)) {
      for (const page of pagesInText(citation.text)) known.add(page);
    }
  }
  const answer = messages.at(-1) ?? [];
  return pagesInText(textOf(answer)).filter(
    (page) => !(read.has(page) || known.has(page)),
  );
}

function textOf(parts: readonly Part[]): string {
  return parts
    .filter((part) => part.type === "text")
    .map((part) => part.text ?? "")
    .join("\n");
}
