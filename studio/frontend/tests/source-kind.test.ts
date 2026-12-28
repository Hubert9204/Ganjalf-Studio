// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { sourceKind } from "../src/features/source-check/source-kind.ts";

const call = (toolName: string, result?: unknown) => ({ type: "tool-call", toolName, result });
const found = (...texts: string[]) =>
  call(
    "search_knowledge_base",
    `x\n__RAG_SOURCES__:${JSON.stringify(texts.map((text, n) => ({ filename: "a.pdf", page: n + 1, text })))}`,
  );
const web = call("web_search", "Title: Pompe\nURL: https://example.org\nSnippet: portata 4,2 m3/h");
const said = { type: "text", text: "La portata è 4,2 m3/h." };

test("documents, web and both are told apart", () => {
  assert.equal(sourceKind([found("Portata 4,2 m3/h"), said]), "documents");
  assert.equal(sourceKind([call("view_document_page", "Page 4: Portata 4,2 m3/h"), said]), "documents");
  assert.equal(sourceKind([web, said]), "web");
  assert.equal(sourceKind([found("Portata"), web, said]), "both");
  // One search in vain does not cancel the other.
  assert.equal(sourceKind([found(), web, said]), "web");
});

test("an answer that searched in vain says so", () => {
  for (const result of [
    "No results found.",
    "No results found within the website access limits.",
    "(page returned no readable text)",
    "Error: search failed",
    "Search failed: the search engines did not respond in 20 seconds.",
    "Blocked: this address is not allowed.",
    "",
  ]) {
    assert.equal(sourceKind([call("web_search", result), said]), "nothing", result);
  }
  assert.equal(sourceKind([found(), said]), "nothing");
  assert.equal(sourceKind([call("view_document_page", "Error: no such page"), said]), "nothing");
});

test("an answer that needed no search says nothing about it", () => {
  assert.equal(sourceKind([said]), null);
  assert.equal(sourceKind([call("calculate", "4.2 m3/h"), said]), null);
  assert.equal(sourceKind([call("web_search", "The user declined to run this tool call."), said]), null);
  // Stopped before the result came.
  assert.equal(sourceKind([call("web_search"), said]), null);
});

test("the empty results are those the server gives", () => {
  const tools = readFileSync(new URL("../../backend/core/inference/tools.py", import.meta.url), "utf8");
  const listed = /EMPTY_SEARCH_RESULTS = \(([\s\S]*?)\n\)/.exec(tools)?.[1].match(/"[^"]+"/g) ?? [];
  const page = /EMPTY_PAGE_TEXT = (".*")/.exec(tools)?.[1] ?? "";
  assert.equal(listed.length, 2);
  for (const text of [...listed, page]) assert.equal(sourceKind([call("web_search", JSON.parse(text))]), "nothing", text);
});

test("opening a file the model had just made is no search that found nothing", () => {
  const open = (result: string) => sourceKind([{ type: "tool-call", toolName: "view_document_page", result }]);
  assert.equal(open("Error: no documents are attached to this chat."), null);
  assert.equal(open("Error: there is no document named 'report.pdf' here. Use the source of a search."), null);
  assert.equal(open("Error: Notes.pdf has 4 pages: there is no page 9."), "nothing");
});
