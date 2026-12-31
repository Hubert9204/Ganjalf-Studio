// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import test from "node:test";

import { pagesCitedUnread, pagesInText } from "../src/components/assistant-ui/cited-pages.ts";

const said = (text: string) => ({ type: "text", text });
const search = (...pages: [number, string?][]) => ({
  type: "tool-call",
  toolName: "search_knowledge_base",
  result: `x__RAG_SOURCES__:${JSON.stringify(
    pages.map(([page, text = "t"]) => ({ filename: "a.pdf", page, text, chunkId: String(page) })),
  )}`,
});

test("page numbers are read in the user's language, counts are not", () => {
  assert.deepEqual(pagesInText("Vedi pagina 12 e pp. 3-5, 9 (pag. 40)."), [3, 4, 5, 9, 12, 40]);
  assert.deepEqual(pagesInText("Siehe Seite 7; см. стр. 8; page 9 and 10"), [7, 8, 9, 10]);
  assert.deepEqual(pagesInText("第12页"), [12]);
  // A number with its unit after "and" belongs to the next value, not to the list of pages.
  assert.deepEqual(pagesInText("la scheda dice 9 A a pagina 1 e 5 A a pagina 3"), [1, 3]);
  assert.deepEqual(pagesInText("12 V a pagina 4, 3,5 kPa a pagina 6 e 20 °C a pagina 8"), [4, 6, 8]);
  assert.deepEqual(pagesInText("le pagine 1 e 5 a colori; pagine 2, 7 e 9."), [1, 2, 5, 7, 9]);
  assert.deepEqual(pagesInText("Il PDF ha 200 pagine. Tensione 12 V, app. 3, map 4"), []);
  assert.deepEqual(pagesInText("`page 3`\n```\npage 4\n```"), []);
});

test("a measure beside a page is not a page, however its unit is written", () => {
  const read: [string, number[]][] = [
    ["la targa dice 9 A a pagina 1 e 50mA a pagina 3", [1, 3]],
    ["Pagina 1 e 150kHz a pagina 3", [1, 3]],
    ["La tabella a pagina 2, 72 ore", [2]],
    ["pagina 150kHz", []],
    // Prefixes, signs, decimals, thousands, powers of ten.
    ["pagina 3 e 4 chiloohm", [3]],
    ["pagina 3 e 20 µs", [3]],
    ["pagina 3, 4 mm²", [3]],
    ["pagina 3, 20 km/h", [3]],
    ["pagina 3, ±5 V", [3]],
    ["pagina 4 e -3 °C", [4]],
    ["pagina 4 e 3,5 kPa", [4]],
    ["pagina 4 e 12 500 N", [4]],
    ["pagina 4, 12.500 N", [4]],
    ["pagina 4, 2·10³ Hz", [4]],
    ["pagina 4 e 3e5 Pa", [4]],
    ["pagina 4 e 10×10⁻³ m", [4]],
    ["pagina 3 e 5€", [3]],
    ["pagina 2 - 5 V", [2]],
    ["pagina 1, 3-5 V", [1]],
    // Written out, in other languages.
    ["pages 3 and 20 milliamps", [3]],
    ["page 6, 30 minutes", [6]],
    ["Seite 7 und 45 Minuten", [7]],
    ["Seite 7, 20 Ohm", [7]],
    ["página 8 y 15 voltios", [8]],
    ["page 5 et 12 ampères", [5]],
    ["стр. 4, 7 кГц", [4]],
    ["стр. 4 и 7 часов", [4]],
  ];
  for (const [text, pages] of read) assert.deepEqual(pagesInText(text), pages, text);
});

test("lists and ranges of pages are still read whole", () => {
  const read: [string, number[]][] = [
    ["pagine 12, 14, 18-20 e 25.", [12, 14, 18, 19, 20, 25]],
    ["pagine 1 e 2 l'autore", [1, 2]],
    ["pagine 2,7 e 9", [2, 7, 9]],
    ["pagina 3 o 4", [3, 4]],
    ["pagina 5 V", [5]],
    ["pages 7 & 9", [7, 9]],
    ["Seiten 4 und 8 um das zu sehen", [4, 8]],
    ["páginas 8 y 15", [8, 15]],
    ["стр. 4, 7 и 9", [4, 7, 9]],
    ["第12页和第15页，第3章", [12, 15]],
    ["ページ4、7", [4, 7]],
  ];
  for (const [text, pages] of read) assert.deepEqual(pagesInText(text), pages, text);
});

test("a document whose name begins with a number is not one more page", () => {
  for (const [text, pages] of [
    ["7 | 15_Forni.pdf p. 7; 21-Camini.pdf p. 31; 15_Forni.pdf p. 10", [7, 10, 31]],
    ["Stufe.pdf p. 3; 2008 - Rossi - Stufe a legna.pdf p. 40", [3, 40]],
    ["Forni.pdf, pagina 4, 09_Tegole posa.docx, pagina 6", [4, 6]],
    ["pagine 3, 5 - la posa è in 12 file", [3, 5]],
    ["pagine 3; 5-9 di Forni.pdf", [3, 5, 6, 7, 8, 9]],
    ["pagine 2 e 4 di Forni.pdf", [2, 4]],
  ] as const) {
    assert.deepEqual(pagesInText(text), pages, text);
  }
});

test("the number printed on a page is not four other pages", () => {
  assert.deepEqual(pagesInText("Dispense, pagina 142 (pag. 3-6 del capitolo)."), [142]);
  assert.deepEqual(pagesInText("a pagina 142 delle dispense (capitolo 3.1.2, pagina 3-6 del PDF)"), [142]);
  assert.deepEqual(pagesInText("see page 12 (p. 2.7)"), [12]);
  assert.deepEqual(pagesInText("pagina 12 (pagine 30-32 per la prova)"), [12, 30, 31, 32]);
  assert.deepEqual(pagesInText("pagina 12 (pag. 40)"), [12, 40]);
  assert.deepEqual(pagesInText("pag. 3-5"), [3, 4, 5]);
});

test("a page nobody opened is pointed out", () => {
  const answer = [search([12], [13]), said("La formula è a pagina 12, la prova a pagina 47.")];
  assert.deepEqual(pagesCitedUnread([answer]), [47]);
});

test("a page opened, named by the user or by the document is not", () => {
  const opened = {
    type: "tool-call",
    toolName: "view_document_page",
    args: { document: "a.pdf", page: 47 },
    result: "a.pdf, page 47.",
  };
  const missing = { ...opened, args: { page: 48 }, result: "Error: a.pdf has 47 pages" };
  assert.deepEqual(pagesCitedUnread([[search([1]), opened, missing, said("pagine 47 e 48")]]), [48]);
  const first = [said("che c'è a pagina 90?")];
  const second = [search([1, "si veda pagina 91"]), said("Pagina 90 e pagina 91 non sono qui.")];
  assert.deepEqual(pagesCitedUnread([first, second]), []);
});

test("without the user's documents no number is judged", () => {
  assert.deepEqual(pagesCitedUnread([[said("Vedi pagina 47")]]), []);
});
