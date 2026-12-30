// SPDX-License-Identifier: AGPL-3.0-only

// Ganjalf: "page 2 gives 150 °C and 31 °C/W, page 4 gives 125 °C and 38 °C/W" says one thing of each page. Asked about
// it whole, the model copies the words of the first page and stops, and a true sentence came out as not clear.
//
// It is taken apart only where nothing can get lost between the parts. Each has its page and its values, and every
// other word is one that only holds them together, or one of the page itself. A word that ties the parts, "higher
// than", or turns them round, "not", or any that is not known here, leaves the sentence whole.

import { type PageMention, pageMentions } from "../../components/assistant-ui/cited-pages.ts";
import { type Decimal, quantitiesIn } from "./measures.ts";

export interface Apart {
  text: string;
  pages: number[];
  /** What the values of this part are of, when that is said once for all of them. */
  about: string;
}

const set = (list: string) => new Set(list.split(/\s+/));
/** What holds a page and its value together, in the languages the answers are written in. */
const HOLDS = set(
  [
    "la il lo le gli i l un una uno di del della dell dei a al alla all ad nel nella nell in da dal dalla per con su sul sulla e ed o ma mentre invece ora secondo dà danno dice dicono riporta riportano indica indicano segna scrive ha hanno è sono era vale valgono pari come valore valori vedi mostra parla",
    "the a an of on at in to for with by and or but while whereas instead now according gives give says say states state reports report shows show lists list has have is are was were as value values see",
    "der die das den dem des ein eine einen einem einer von vom auf an am in im bei für mit und oder aber während dagegen jetzt laut gibt geben sagt nennt nennen zeigt steht hat haben ist sind war beträgt betragen als wert werte siehe",
    "la le les l un une des de du d à au aux en dans sur pour avec par et ou mais tandis que alors maintenant selon donne donnent dit disent indique indiquent montre rapporte a ont est sont était vaut valent comme valeur valeurs voir",
    "la el los las un una unos unas de del a al en por para con y o pero mientras que ahora según da dan dice dicen indica indican muestra informa tiene es son era vale valen como valor valores ver",
    "o os as um uma de do da dos das no na nos nas em ao à por para com e ou mas enquanto agora segundo dá dão diz dizem mostra tem têm é são era vale valem como valor valores ver",
  ].join(" "),
);
/** Never, though the page may have them: they say something of two values together, or the opposite. */
const TIES =
  /(?<!\p{L})(?:non|né|n[ei]ssun\p{L}*|senza|mai|not|no|nor|neither|never|without|cannot|nicht|kein\p{L}*|nie|ohne|weder|pas|ne|jamais|sans|aucun\p{L}*|ni|nunca|jamás|sin|ningun\p{L}*|não|nem|sem|nenhum\p{L}*|fals\p{L}*|errat\p{L}*|sbagliat\p{L}*|wrong|falsch\p{L}*|faux|fausse|più|meno|maggior\p{L}*|minor\p{L}*|superior\p{L}*|inferior\p{L}*|oltre|quasi|circa|doppi\p{L}*|metà|stess\p{L}*|ugual\p{L}*|divers\p{L}*|more|less|than|\p{L}*(?:higher|lower|greater|larger|smaller)|above|below|over|under|about|twice|double|half|same|equal\p{L}*|different|mehr|weniger|höher\p{L}*|niedriger\p{L}*|größer\p{L}*|kleiner\p{L}*|über|unter|etwa|doppelt\p{L}*|hälfte|gleich\p{L}*|plus|moins|supérieur\p{L}*|inférieur\p{L}*|environ|moitié|même\p{L}*|égal\p{L}*|différent\p{L}*|más|menos|mayor\p{L}*|menor\p{L}*|mitad|mism\p{L}*|igual\p{L}*|distint\p{L}*|diferent\p{L}*|mais|maior\p{L}*|metade|mesm\p{L}*)(?!\p{L})/iu;

const fold = (word: string) => word.normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase();
const EDGES = /^[\s,;:–—-]+|[\s,;:–—-]+$/gu;
const JOINS = /[\s,;]+(?:e|ed|ma|mentre|and|but|while|whereas|und|aber|während|et|mais|y|pero|mientras(?: que)?|enquanto|tandis que)\s*$/iu;
const STARTS = /^(?:e|ed|ma|mentre|and|but|while|whereas|und|aber|während|et|mais|y|pero|mientras(?: que)?|enquanto|tandis que)\s+/iu;
/** "a", "alla", "on": it goes with the page after it. */
const LEADS = /(?:(?<!\p{L})(?:a|alla|nella|in|on|at|the|la|auf|der|die|à|en|na|a)\s+){1,2}$/iu;

/** Where a text names pages, with the brackets round them: "(manual.pdf, p. 2)". */
const mentions = (text: string): PageMention[] =>
  pageMentions(text).map((one) => {
    const open = text.slice(0, one.from).lastIndexOf("(");
    const shut = text.indexOf(")", one.to);
    const alone = open >= 0 && shut >= 0 && !/[()]/.test(text.slice(open + 1, shut));
    return alone ? { ...one, from: open, to: shut + 1 } : one;
  });

/** The parts of a sentence that gives values page by page, and what it says before them; null to leave it whole.
 *  `words`: those of the pages it names. */
export function onePageEach(
  text: string,
  words: (pages: number[]) => string,
  decimal?: Decimal,
): { parts: Apart[]; before: string } | null {
  const named = mentions(text);
  if (named.length < 2 || named.some(({ pages }) => pages.length !== 1)) return null;
  if (new Set(named.map(({ pages }) => pages[0])).size !== named.length) return null;
  let hidden = text;
  for (const { from, to } of named) hidden = hidden.slice(0, from) + " ".repeat(to - from) + hidden.slice(to);
  const values = quantitiesIn(hidden, decimal);
  const between = (from: number, to: number) => values.some((one) => one.from >= from && one.to <= to);
  const first = named[0];
  const last = named[named.length - 1];
  const pageFirst = !between(0, first.from) && between(last.to, text.length);
  const pageLast = between(0, first.from) && !between(last.to, text.length);
  if (pageFirst === pageLast) return null;

  let cuts: [number, number][];
  let head = "";
  if (pageFirst) {
    const starts = named.map(({ from }) => from - (LEADS.exec(text.slice(0, from))?.[0].length ?? 0));
    cuts = starts.map((from, at) => [from, starts[at + 1] ?? text.length]);
    head = text.slice(0, starts[0]);
  } else {
    if (/[\p{L}\p{N}]/u.test(text.slice(last.to))) return null;
    cuts = named.map(({ to }, at) => [at === 0 ? 0 : named[at - 1].to, to]);
  }
  if (!cuts.every(([from, to]) => between(from, to))) return null;

  const apart = pageFirst && /[:：]\s*$/u.test(head);
  const known = (from: number, to: number, pages: number[]) => {
    let rest = hidden.slice(from, to);
    for (const one of values)
      if (one.from >= from && one.to <= to)
        rest = rest.slice(0, one.from - from) + " ".repeat(one.to - one.from) + rest.slice(one.to - from);
    if (TIES.test(rest) || /[<>=≠≤≥~≈]/u.test(rest)) return false;
    const there = new Set((words(pages).match(/\p{L}+/gu) ?? []).map(fold));
    return (rest.match(/\p{L}+/gu) ?? []).every((word) => HOLDS.has(word.toLowerCase()) || there.has(fold(word)));
  };
  if (!cuts.every(([from, to], at) => known(from, to, named[at].pages))) return null;
  if (pageFirst && !apart && !known(0, cuts[0][0], named.flatMap(({ pages }) => pages))) return null;
  // What is said before the colon is of the values together. The caller tells it was not checked.
  if (apart && /(?<!\p{L})(?:non|not|nicht|pas|no|não)(?!\p{L})/iu.test(head)) return null;

  /** What a part says before its first value, without its page. */
  const naming = (at: number) => {
    const [from, to] = cuts[at];
    const value = values.find((one) => one.from >= from && one.to <= to);
    return hidden.slice(from, value?.from ?? from);
  };
  const names = (said: string) => (said.match(/\p{L}+/gu) ?? []).some((word) => !HOLDS.has(word.toLowerCase()));
  let about = pageFirst ? head : "";
  const parts = cuts.map(([from, to], at): Apart => {
    const mine = naming(at);
    // Said once, of the first value: the next ones are of the same thing until another is named.
    const own = names(mine);
    const part = {
      text: text.slice(from, to).replace(JOINS, "").replace(EDGES, "").replace(STARTS, "").replace(EDGES, ""),
      pages: named[at].pages,
      about: own ? "" : about.replace(/\s+/g, " ").replace(EDGES, ""),
    };
    if (own) about = mine;
    return part;
  });
  return { parts, before: apart ? head.replace(EDGES, "") : "" };
}
