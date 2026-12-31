// SPDX-License-Identifier: AGPL-3.0-only

import { measured } from "../../features/source-check/measures.ts";
import { parseCitations } from "./citation-utils.ts";

const WORDS = [
  "pages?|pp?\\.|pagin[ae]|pagg?\\.|páginas?|págs?\\.|seiten?|sidan?|sidor|stron[aęyie]*|str\\.",
  "stran[aěuy]*|sayfa|halaman|hal\\.|trang|страниц[аеуы]?|стр\\.|сторінк[аиу]|сторінці|с\\.",
  "صفحة|الصفحة|صفحه|עמוד|पृष्ठ|หน้า|ページ|페이지|第(?=\\s*\\d+(?:\\s*[-–,、]\\s*\\d+)*\\s*[页頁])",
].join("|");
// Between words of Chinese or Japanese there is no space to look for.
const BEFORE = "(?<![\\p{L}\\p{N}])|(?=[第ペ페])";
const CITED = new RegExp(
  `(?:${BEFORE})(?:${WORDS})\\s*((?:\\d{1,4}(?!\\d))(?:\\s*(?:[-–,]|e|and|y|et|und|en)\\s*\\d{1,4}(?![\\d\\p{L}]))*)`,
  "giu",
);
const FIRST = new RegExp(`(?:${BEFORE})(?:${WORDS})\\s*(?=\\d{1,4}(?!\\d))`, "giu");
const LONGEST_RANGE = 40;
const AND = "e|o|and|or|y|et|ou|und|oder|en|и|или";
/** What may stand before the next page of a list. A word wants its spaces: "3e5" is a number. */
const NEXT = new RegExp(
  `^(?:\\s*([-–])\\s*|\\s*[,;&、，]\\s*(?:(?:${AND})\\s+)?|\\s+(?:${AND})\\s+)(?=\\d)`,
  "iu",
);
// The rest of a number that is no page: its decimals, its power of ten, its thousands.
const GOES_ON = /^(?:[.,'’]\d|\s\d{3}(?!\d)|\s*[x×·*]\s*\d|e[+\-−]?\d)/iu;
const DECIMALS = /^(?:[.,]\d+)?(?:\s*[x×·*]\s*10\s*(?:\^\s*)?[+\-−⁺⁻]?[\d⁰¹²³⁴⁵⁶⁷⁸⁹]+|e[+\-−]?\d+)?/iu;
const COUNTED = /^\s*(?:[€$£¥]|(?:euros?|dollar[is]?|volte|times|fois|veces|mal|dBm|dBi|ppm|LUFS|bits?|bytes?|pagin[ae]|pages?|seiten|páginas?)(?!\p{L}))/iu;
// Case counts here: "7 А" is a current, "7 а также" is not.
const CYRILLIC =
  /^\s*(?:[кмМГ]?(?:Гц|Вт|В|А|Ом|Па|Дж|Н)|[мск]?м|[мк]?г|час(?:а|ов)?|минут[аы]?|секунд[аы]?|дн(?:я|ей)|лет|год(?:а|ов)?)(?!\p{L})/u;
// Words that are also symbols once they stand alone: German and Portuguese "um", English "us", "l'autore".
const A_WORD = /^\s+(?:um|us)(?!\p{L})|^\s*\p{L}['’]/iu;

// "p. 31; 15_Forni.pdf p. 4", "p. 3, 2008 - Rossi - Forni.pdf": the number opens the name of the next document.
const OPENS_A_NAME =
  /^(?:_|\s?[-–]\s?\p{L}[^;|\n]{0,120}?\.(?:pdf|docx?|odt|pptx?|odp|xlsx?|ods|csv|txt|md|html?|epub)(?!\p{L}))/iu;

/** Whether a number is a measure, by what follows it: "50mA", "72 ore", "3,5 kPa", "2·10³ Hz". */
function isMeasure(rest: string): boolean {
  const after = rest.slice(DECIMALS.exec(rest)?.[0].length ?? 0);
  return !A_WORD.test(after) && (COUNTED.test(after) || CYRILLIC.test(after) || measured(after));
}

/**
 * The pages named from here on, "12", "3-5, 9" or "1, 2 e 7": the list ends at the first number that is
 * something else. "9 A a pagina 1 e 50mA a pagina 3" has two pages, "pagina 2, 72 ore" has one.
 */
function listAt(text: string): { pages: [number, number][]; length: number } {
  const pages: [number, number][] = [];
  let length = 0;
  let at = 0;
  for (;;) {
    const first = /^\d{1,4}(?!\d)/.exec(text.slice(at))?.[0];
    if (!first) return { pages, length };
    let end = at + first.length;
    let last = first;
    const dash = NEXT.exec(text.slice(end));
    if (dash?.[1]) {
      const to = /^\d{1,4}(?!\d)/.exec(text.slice(end + dash[0].length))?.[0];
      const after = end + dash[0].length + (to?.length ?? 0);
      // "Pagina 2 - 5 V": the page, and then a voltage. "Pagina 1, 3-5 V": no page at all in "3-5".
      if (to && !(pages.length === 0 && isMeasure(text.slice(after)))) {
        last = to;
        end = after;
      }
    }
    const rest = text.slice(end);
    // The number after "pagina" is a page unless its unit is stuck to it. "第12页" goes on with a letter too.
    const other =
      pages.length === 0
        ? /^\p{L}/u.test(rest) && isMeasure(rest)
        : /^\p{L}/u.test(rest) ||
          OPENS_A_NAME.test(rest) ||
          isMeasure(rest) ||
          (GOES_ON.test(rest) && !NEXT.test(rest));
    if (other) return { pages, length };
    pages.push([Number(first), Number(last)]);
    length = end;
    const next = NEXT.exec(rest);
    if (!next || next[1]) return { pages, length };
    at = end + next[0].length;
  }
}
// "Pagina 142 (pag. 3-6 del capitolo)": the number printed on that page, chapter and page. Of several pages
// one writes "pagine 3-6", so only the singular is read this way, and only inside brackets.
const PRINTED =
  /(\([^()\n]{0,60}?)(?<!\p{L})(?:page|p\.|pagina|pag\.|página|pág\.|seite|s\.|sida)\s*\d{1,3}\s*[-–.]\s*\d{1,3}(?!\d)/giu;

const spread = (ranges: [number, number][]): number[] => {
  const found = new Set<number>();
  for (const [from, to] of ranges) {
    for (let page = from; page <= Math.min(to, from + LONGEST_RANGE); page++) found.add(page);
    if (to < from) found.add(from);
  }
  return [...found].sort((a, b) => a - b);
};

export interface PageMention {
  from: number;
  to: number;
  pages: number[];
}

/** Where a sentence names pages, "pagina 12" or "pp. 3-5, 9" each one, in the order it names them. */
export const pageMentions = (text: string): PageMention[] =>
  [...text.matchAll(FIRST)].flatMap((match) => {
    const start = match.index + match[0].length;
    const { pages, length } = listAt(text.slice(start));
    return pages.length > 0 ? [{ from: match.index, to: start + length, pages: spread(pages) }] : [];
  });

/** Every page number a text refers to: "pagina 12", "pp. 3-5, 9". A count ("12 pagine") is not one. */
export function pagesInText(text: string): number[] {
  // Code and formulas hold numbers that are no page.
  const plain = text
    .replace(/```[\s\S]*?(?:```|$)|`[^`\n]*`|\$\$[\s\S]*?\$\$/g, " ")
    .replace(PRINTED, "$1");
  return [...new Set(pageMentions(plain).flatMap(({ pages }) => pages))].sort((a, b) => a - b);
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
