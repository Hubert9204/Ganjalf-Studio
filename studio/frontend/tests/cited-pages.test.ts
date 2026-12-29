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
