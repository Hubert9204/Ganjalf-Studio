// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  askForTheRest,
  claimsOf,
  heldBy,
  judge,
  numbersNotThere,
  passagesOf,
  question,
  sentences,
  sortedOf,
  withCurrent,
} from "../src/features/source-check/claims.ts";

const said = (text: string) => ({ type: "text", text });
const search = (...found: [string, number, string][]) => ({
  type: "tool-call",
  toolName: "search_knowledge_base",
  result: `x__RAG_SOURCES__:${JSON.stringify(
    found.map(([filename, page, text]) => ({ filename, page, text, chunkId: `${filename}${page}` })),
  )}`,
});
const PUMP: [string, number, string] = [
  "Pompa_QA77.pdf",
  2,
  "Sostituire la tenuta ogni 6400 ore.\nIngrassare i cuscinetti ogni 900 ore con 14 g di\ngrasso. Portata 4,2 m3/h, massimo 1.500 giri/min.",
];
const claim = (text: string) => claimsOf([[search(PUMP), said(text)]])[0];
const reply = (verdict: string, quote = "") => JSON.stringify({ verdict, quote });

test("the sentences that name a page read here are the ones to check", () => {
  const answer = [
    "## Manutenzione",
    "La pompa va controllata spesso. La tenuta si cambia ogni 6400 ore (pag. 2). Vedi anche il manuale.",
    "- I cuscinetti vogliono 14 g di grasso ogni 900 ore. (Pompa_QA77.pdf, p. 2)",
    "| Portata | 4,2 m³/h a pagina 2 del manuale |",
    "```\nil valore è a pagina 2 del file\n```",
    "Altro a pagina 2.",
  ].join("\n");
  assert.deepEqual(
    claimsOf([[search(PUMP), said(answer)]]).map((one) => one.text),
    [
      "La tenuta si cambia ogni 6400 ore (pag. 2).",
      "I cuscinetti vogliono 14 g di grasso ogni 900 ore. (Pompa_QA77.pdf, p. 2)",
      "Portata | 4,2 m³/h a pagina 2 del manuale",
    ],
  );
  assert.deepEqual(claimsOf([[said("La tenuta si cambia ogni 6400 ore, pagina 2.")]]), []);
});

test("a table that names the pages in its head has them in every row", () => {
  // As the model writes it, seen live: two pages that say different things, side by side.
  const beside = [
    "| Valore | Pagina 2 | Pagina 4 |",
    "|---|:---:|---|",
    "| Temperatura massima della giunzione | **150 °C** | 125 °C |",
    "| Resistenza termica verso l'aria | 31 °C/W | — |",
    "",
    "Va chiarito quale fa fede.",
  ].join("\n");
  assert.deepEqual(sentences(beside), [
    "Temperatura massima della giunzione: 150 °C (Pagina 2)",
    "Temperatura massima della giunzione: 125 °C (Pagina 4)",
    "Resistenza termica verso l'aria: 31 °C/W (Pagina 2)",
    "Va chiarito quale fa fede.",
  ]);
  const column = [
    "| Grandezza | Valore | Pag. |",
    "| --- | --- | --- |",
    "| Corrente massima | 2,6 A | 1 |",
    "| Coppia delle viti | 0,6 N·m | 2, 4 |",
    "| Colore della scatola | rosso | - |",
  ].join("\n");
  assert.deepEqual(sentences(column), [
    "Corrente massima | 2,6 A (Pag. 1)",
    "Coppia delle viti | 0,6 N·m (Pag. 2, 4)",
    "Colore della scatola | rosso | -",
  ]);
  const plainTable = "| Nome | Valore |\n|---|---|\n| Portata | 4 l/min |";
  assert.deepEqual(sentences(plainTable), ["Nome | Valore", "--- | ---", "Portata | 4 l/min"]);
});

test("the facts in a list under the line that names their page are checked too, seen live", () => {
  const under = (answer: string[]) =>
    claimsOf([[search(PUMP), said(answer.join("\n"))]]).map(({ text, under, passages }) => [
      text,
      under ?? "",
      passages.length,
    ]);
  const from = "Dal manuale della pompa (Pompa_QA77.pdf, pagina 2):";
  // The line that only introduces says nothing: asked by itself it came back as not found.
  assert.deepEqual(
    under([
      `**Dal manuale della pompa** (*Pompa_QA77.pdf*, **pagina 2**):`,
      "",
      "- La tenuta si cambia ogni **6400 ore**;",
      "- Ai cuscinetti servono 14 g di grasso",
      "  da rinnovare ogni 900 ore di lavoro.",
      "  1. La portata è di 4,2 m3/h.",
      "",
      "Le ore non sono scritte sulla targa della pompa.",
      "- Questo punto non è di nessuna pagina.",
    ]),
    [
      ["La tenuta si cambia ogni 6400 ore;", from, 1],
      ["Ai cuscinetti servono 14 g di grasso", from, 1],
      ["da rinnovare ogni 900 ore di lavoro.", from, 1],
      ["La portata è di 4,2 m3/h.", from, 1],
    ],
  );
  // It is checked when it has a value of its own.
  assert.deepEqual(under(["La pompa gira a 1500 giri/min (p. 2):", "- la portata è di 4,2 m3/h"]), [
    ["La pompa gira a 1500 giri/min (p. 2):", "", 1],
    ["la portata è di 4,2 m3/h", "La pompa gira a 1500 giri/min (p. 2):", 1],
  ]);
  // An item with a page of its own keeps it, for itself and for what is under it only.
  assert.deepEqual(
    under([
      "Ecco che cosa dice il manuale a pagina 2:",
      "- Un dato di un'altra pagina, la pagina 9:",
      "  - la pressione massima è di 6 bar",
      "- la tenuta dura circa 6400 ore",
    ]),
    [
      ["la pressione massima è di 6 bar", "Un dato di un'altra pagina, la pagina 9:", 0],
      ["la tenuta dura circa 6400 ore", "Ecco che cosa dice il manuale a pagina 2:", 1],
    ],
  );
  assert.deepEqual(
    under(["Dal manuale, pagina 2:", "| Che cosa va fatto | Ogni quante ore di lavoro |", "|---|---|", "| Cambio della tenuta | 6400 ore |"]),
    [["Cambio della tenuta | 6400 ore", "Dal manuale, pagina 2:", 1]],
  );
  const [one] = claimsOf([[search(PUMP), said("Dal manuale, pagina 2:\n- la tenuta si cambia ogni 5000 ore")]]);
  assert.match(question(one), /^It is in a list under: Dal manuale, pagina 2:\n\nSentence:\nla tenuta/);
  assert.equal(judge(one, reply("supported", "Sostituire la tenuta ogni 6400 ore")).verdict, "numbers");
});

test("an abbreviation does not end a sentence", () => {
  assert.deepEqual(sentences("Come si vede a pag. 12 e in fig. 3 il valore sale. Poi scende."), [
    "Come si vede a pag. 12 e in fig. 3 il valore sale.",
    "Poi scende.",
  ]);
});

test("the passages are those of the page, and of the file when it is named", () => {
  const other: [string, number, string] = ["Motore.pdf", 2, "Il motore assorbe 2,6 A."];
  const messages = [[search(PUMP, other)], [said("Secondo Motore.pdf, pagina 2, assorbe 2,6 A in tutto.")]];
  assert.deepEqual(claimsOf(messages)[0].passages.map((one) => one.filename), ["Motore.pdf"]);
  const unnamed = claimsOf([[search(PUMP, other), said("A pagina 2 si legge che assorbe 2,6 A.")]])[0];
  assert.equal(unnamed.passages.length, 2);
  assert.match(question(unnamed), /\[Motore\.pdf, page 2\]\nIl motore/);
  const unread = claimsOf([[search(PUMP), said("A pagina 9 si legge che assorbe 2,6 A.")]])[0];
  assert.equal(judge(unread, reply("supported", "Il motore assorbe 2,6 A.")).verdict, "unread");
});

test("a yes counts only with words that are in the page", () => {
  const good = claim("La tenuta si cambia ogni 6400 ore, pagina 2.");
  assert.deepEqual(judge(good, reply("supported", "sostituire la tenuta ogni 6400 ore")), {
    verdict: "supported",
    quote: "sostituire la tenuta ogni 6400 ore",
    page: 2,
  });
  // Broken over two lines in the PDF.
  const broken = claim("Servono 14 g di grasso per i cuscinetti, pagina 2.");
  assert.equal(judge(broken, reply("supported", "ogni 900 ore con 14 g di grasso")).verdict, "supported");
  assert.equal(judge(good, reply("supported", "la tenuta dura 6400 ore di lavoro")).verdict, "unsure");
  assert.equal(judge(good, reply("supported")).verdict, "unsure");
  assert.equal(judge(good, "Yes, it is supported.").verdict, "unsure");
});

test("a yes with a number the page does not have is not a yes", () => {
  const wrong = claim("La tenuta si cambia ogni 4600 ore, pagina 2.");
  assert.deepEqual(judge(wrong, reply("supported", "Sostituire la tenuta ogni 6400 ore")).numbers, ["4600"]);
  assert.equal(judge(wrong, reply("contradicted", "Sostituire la tenuta ogni 6400 ore")).verdict, "contradicted");
  assert.equal(judge(wrong, reply("contradicted", "mai scritto qui dentro")).verdict, "missing");
  assert.equal(judge(wrong, `<think>x</think>${reply("missing")}`).verdict, "missing");
});

test("a number written in another way is the same number", () => {
  assert.deepEqual(numbersNotThere(claim("Il massimo è 1500 giri con 4.2 m3/h, a pagina 2.")), []);
  assert.deepEqual(numbersNotThere(claim("In Pompa_QA77.pdf, pagina 2, ci sono due valori.")), []);
  assert.deepEqual(numbersNotThere(claim("A pagina 2 il massimo è 1.600 giri con 4,3 m³/h.")), ["1.600", "4,3"]);
});

test("a page the model opened is a page it read", () => {
  // Seen live on real notes: "that page was not read in this chat", of a page opened with view_document_page.
  const open = (result: unknown) => [
    [{ type: "tool-call", toolName: "view_document_page", result }],
    [{ type: "text", text: "La portata nominale è di 4 litri al minuto (Dati.pdf, pagina 12)." }],
  ];
  const page =
    "Dati.pdf, page 12. Its text, as far as it could be read (signs, exponents, fractions and roots are lost in it):\n" +
    "Pompa P1\nLa portata nominale è di 4 litri al minuto.\n[Copy formulas from the picture of the page: every sign.]\n";
  for (const result of [page, { text: page, images: [] }]) {
    const [claim] = claimsOf(open(result));
    assert.deepEqual(claim.passages, [
      { filename: "Dati.pdf", page: 12, text: "Pompa P1\nLa portata nominale è di 4 litri al minuto.", opened: true },
    ]);
    assert.equal(
      judge(claim, JSON.stringify({ verdict: "supported", quote: "La portata nominale è di 4 litri al minuto." })).verdict,
      "supported",
    );
  }
  assert.equal(
    claimsOf(open("Dati.pdf, page 12 (text only: this document has no printed pages here)\nPortata: 4 l/min"))[0].passages[0]
      .text,
    "Portata: 4 l/min",
  );
  // The words the server writes, which this reads.
  const server = readFileSync(new URL("../../backend/core/rag/page_view.py", import.meta.url), "utf8");
  assert.ok(server.includes(`head = f"{document['filename']}, page {number}"`));
  for (const words of ["[Copy formulas from", "[Do not give a formula", "[Roots of this page", "[Document version ", "{head} (text only", "{head}. Its text"])
    assert.ok(server.includes(words), words);
  assert.deepEqual(claimsOf(open("Error: Dati.pdf has 4 pages: there is no page 12.")), []);
});

test("the old version of a page confirms nothing", () => {
  // Independent review: 5 A replaced with 9 A, both read in the chat, and "5 A" was confirmed with the old words.
  const found = (chunkId: string, text: string) => ({
    ...search(),
    result: `x__RAG_SOURCES__:${JSON.stringify([{ chunkId, filename: "Dati.pdf", page: 3, text }])}`,
  });
  const opened = (text: string, version: string) => ({
    type: "tool-call",
    toolName: "view_document_page",
    result: `Dati.pdf, page 3 (text only: this document has no printed pages here)\n${text}\n[Document version ${version}.]`,
  });
  const old = "La corrente nominale è 5 A.";
  const now = "La corrente nominale è 9 A.";
  const yes = (quote: string) => JSON.stringify({ verdict: "supported", quote });
  const pairs = [
    [found("a", old), found("b", now)],
    [opened(old, "aaaaaaaa"), opened(now, "bbbbbbbb")],
    [opened(old, "aaaaaaaa"), found("b", now)],
  ];
  for (const read of pairs) {
    const [five] = claimsOf([read, [{ type: "text", text: "Pagina 3: la corrente nominale è 5 A." }]]);
    assert.equal(five.passages.length, 2);
    const held = new Set(passagesOf([five]).filter((one) => one.text === now));
    const [left] = withCurrent([five], held);
    assert.notEqual(judge(left, yes(old)).verdict, "supported");
    assert.equal(judge(left, yes(now)).verdict === "supported", false);
    assert.ok(!question(left).includes(`page 3]\n${old}`));
    const [nine] = claimsOf([read, [{ type: "text", text: "Pagina 3: la corrente nominale è 9 A." }]]);
    const kept = withCurrent([nine], new Set(nine.passages.filter((one) => one.text === now)));
    assert.equal(judge(kept[0], yes(now)).verdict, "supported");
    // Nothing of what was read is there any more: neither a yes nor "it was not read".
    const [gone] = withCurrent([five], new Set());
    assert.equal(judge(gone, yes(old)).verdict, "changed");
  }
  const [same] = claimsOf([pairs[0], [{ type: "text", text: "Pagina 3: la corrente nominale è 5 A." }]]);
  assert.equal(withCurrent([same], new Set(same.passages))[0], same);
});

test("a sentence that moved to another page does not confirm the old one", () => {
  // Independent review: page 3 says 9 A now and the sentence with 5 A is on page 7; "supported, page 3".
  const five = "La corrente nominale è 5 A.";
  const read = {
    ...search(),
    result: `x__RAG_SOURCES__:${JSON.stringify([
      { chunkId: "a", filename: "Dati.pdf", page: 3, text: five },
      { chunkId: "b", filename: "Dati.pdf", page: 7, text: five },
    ])}`,
  };
  const [old, now] = claimsOf([
    [read, said("Pagina 3: la corrente nominale è 5 A.\n\nPagina 7: la corrente nominale è 5 A.")],
  ]);
  // What the server says of each: page 3 does not hold it any more, page 7 does.
  const current = new Set(passagesOf([old, now]).filter((one) => one.page === 7));
  const [gone, kept] = withCurrent([old, now], current);
  assert.equal(judge(gone, reply("supported", five)).verdict, "changed");
  assert.deepEqual(judge(kept, reply("supported", five)), { verdict: "supported", quote: five, page: 7 });
  // A list kept from before is not the list of now.
  assert.notEqual(heldBy([old, now]), heldBy([gone, kept]));
  assert.equal(heldBy([old, now]), heldBy([now, old]));
  // The same words on two pages are two passages.
  assert.notEqual(heldBy([old]), heldBy([now]));
  // The page goes to the server with the passage, whether it was opened or found.
  const api = readFileSync(new URL("../src/features/rag/api/rag-api.ts", import.meta.url), "utf8");
  assert.match(api, /page: one\.page,\s+opened: one\.opened === true,/);
});

const LESSON: [string, number, string] = [
  "Corso/L3-Pompe_e_portate (2026).pdf",
  4,
  "While valves may save 10-50 % of the energy, a slower pump has been reported to save orders of\nmagnitude more. Slower means quieter.",
];

test("a document that is named without a page is read again too", () => {
  const all = claimsOf([
    [
      search(LESSON, PUMP),
      said(
        "Lo dice la lezione L3: una pompa più lenta risparmia molto di più delle valvole. " +
          "Il manuale Pompa_QA77 vuole i cuscinetti ingrassati ogni 900 ore con 14 g di grasso. " +
          "La pompa CL3 è rossa e sta in fondo al corridoio. Una pompa lenta consuma meno di una veloce.",
      ),
    ],
  ]);
  assert.deepEqual(
    all.map((one) => [one.passages.map((passage) => passage.page), one.text.slice(0, 12)]),
    [
      [[4], "Lo dice la l"],
      [[2], "Il manuale P"],
    ],
  );
  const [lesson, manual] = all;
  assert.equal(
    judge(lesson, reply("supported", "a slower pump has been reported to save orders of magnitude more")).verdict,
    "supported",
  );
  assert.equal(
    judge(manual, reply("supported", "Ingrassare i cuscinetti ogni 900 ore con 14 g di grasso")).verdict,
    "supported",
  );
});

test("words between quotation marks have to be the ones of the document, seen live", () => {
  const quote = "a slower pump has been reported to save orders of magnitude more";
  const verdict = (text: string) =>
    judge(claimsOf([[search(LESSON), said(text)]])[0], reply("supported", quote)).verdict;
  assert.equal(
    verdict('Lo dice la L3 ("a slower pump has orders of magnitude more impact than valves").'),
    "misquoted",
  );
  assert.equal(verdict(`La L3 scrive «${quote}», e vale anche qui.`), "supported");
  assert.equal(
    verdict("La L3 scrive “a slower pump has been reported to save […] magnitude more” delle valvole."),
    "supported",
  );
  // Two or three words between marks are a way of saying, not a quotation.
  assert.equal(verdict('La L3 parla di una pompa "più lenta" che risparmia di più.'), "supported");
  // What the model does not find is not found, whatever its marks.
  assert.equal(
    judge(
      claimsOf([[search(LESSON), said('Lo dice la L3 ("the pump is blue and very expensive to buy").')]])[0],
      reply("missing"),
    ).verdict,
    "missing",
  );
});

// Two pages of an invented manual that say different things, and the sentence that says so.
const TWO: [string, number, string][] = [
  ["forno_qa.pdf", 2, "Capitolo 2. Limiti.\nLa temperatura massima della camera e' 240 °C.\nLa portata d'aria e' 31 m3/h."],
  ["forno_qa.pdf", 4, "Capitolo 2. Limiti (revisione).\nLa temperatura massima della camera e' 215 °C.\nLa portata d'aria e' 38 m3/h."],
];
const both = (text: string) => claimsOf([[search(...TWO), said(text)]])[0];
const FIRST_ONLY = "Capitolo 2. Limiti ... La temperatura massima della camera e' 240 °C. ... La portata d'aria e' 31 m3/h.";
const ALL = `${FIRST_ONLY} ... La temperatura massima della camera e' 215 °C. ... La portata d'aria e' 38 m3/h.`;
const DIFFER =
  "Il Capitolo 2 appare a pagina 2 e a pagina 4 con valori diversi per la temperatura massima della camera (240 °C contro 215 °C) e per la portata d'aria (31 m³/h contro 38 m³/h).";

test("two pages that say different things are both quoted before the answer is called unclear, seen live", () => {
  const it = both(DIFFER);
  assert.equal(judge(it, reply("supported", FIRST_ONLY)).verdict, "unsure");
  assert.match(askForTheRest(it, reply("supported", FIRST_ONLY)), /leaves out: 215 °C; 38 m³\/h\./);
  assert.equal(judge(it, reply("supported", ALL)).verdict, "supported");
  assert.equal(askForTheRest(it, reply("supported", ALL)), "");
});

test("two values given to the wrong pages are never a yes", () => {
  for (const wrong of [
    DIFFER.replace("240 °C contro 215 °C", "215 °C contro 240 °C"),
    DIFFER.replace("a pagina 2 e a pagina 4", "a pagina 4 e a pagina 2"),
    DIFFER.replace("31 m³/h contro 38 m³/h", "38 m³/h contro 31 m³/h"),
    "La temperatura massima della camera è 240 °C a pagina 4.",
  ])
    assert.notEqual(judge(both(wrong), reply("supported", ALL)).verdict, "supported", wrong);
});

test("nothing is asked again of a no, of a number no page has, or of words that are nowhere", () => {
  const it = both(DIFFER);
  assert.equal(askForTheRest(it, reply("missing")), "");
  assert.equal(askForTheRest(it, reply("contradicted", FIRST_ONLY)), "");
  assert.equal(askForTheRest(it, reply("supported", "La camera tiene benissimo il calore")), "");
  assert.equal(askForTheRest(it, "not json"), "");
  const invented = both(DIFFER.replace("215 °C", "199 °C"));
  assert.equal(askForTheRest(invented, reply("supported", FIRST_ONLY)), "");
});

const OVEN: [string, number, string] = [
  "forno_qa.pdf",
  2,
  "Il forno non e' impermeabile. La camera e' in acciaio e arriva a 240 °C. The oven is not waterproof.",
];
const sorted = (text: string) => {
  const { claims, unchecked } = sortedOf([[search(OVEN), said(text)]]);
  return { claims: claims.map((one) => one.text), unchecked };
};

// What says "I quoted" in six languages, and what is then said of the oven: false, true, with a number, denied, mixed.
const SPOKEN: Record<string, { before: string[]; facts: string[]; page: string }> = {
  it: {
    before: ["Ho riportato che", "Ho citato il manuale:", "Come ho indicato,", "Il valore che ho citato dice che", "Abbiamo usato la fonte:"],
    facts: ["il forno è impermeabile", "la camera è in acciaio", "la camera arriva a 240 °C", "la camera arriva a 900 °C", "il forno non è impermeabile", "il forno è impermeabile e il valore è quello citato"],
    page: "pagina 2",
  },
  en: {
    before: ["I quoted that", "As I reported,", "The value I gave says that", "We used the manual:", "I used to think that"],
    facts: ["the oven is waterproof", "the chamber is made of steel", "the chamber reaches 240 °C", "the oven is not waterproof", "the oven is waterproof and the value is the one I quoted"],
    page: "page 2",
  },
  de: {
    before: ["Ich habe angegeben, dass", "Wie ich zitiert habe:", "Wir haben das Handbuch verwendet:"],
    facts: ["der Ofen wasserdicht ist", "die Kammer aus Stahl ist", "die Kammer 240 °C erreicht", "der Ofen nicht wasserdicht ist"],
    page: "Seite 2",
  },
  fr: {
    before: ["J'ai indiqué que", "J’ai cité le manuel :", "Comme nous avons donné la source,"],
    facts: ["le four est étanche", "la chambre est en acier", "la chambre atteint 240 °C", "le four n'est pas étanche"],
    page: "page 2",
  },
  es: {
    before: ["He indicado que", "He citado el manual:", "Como hemos dado la fuente,"],
    facts: ["el horno es impermeable", "la cámara es de acero", "la cámara alcanza 240 °C", "el horno no es impermeable"],
    page: "página 2",
  },
  pt: {
    before: ["Eu citei que", "Eu indiquei o manual:", "Como eu usei a fonte,"],
    facts: ["o forno é impermeável", "a câmara é de aço", "a câmara atinge 240 °C", "o forno não é impermeável"],
    page: "página 2",
  },
};

test("a fact told in the first person is checked like any other, in six languages", () => {
  for (const { before, facts, page } of Object.values(SPOKEN))
    for (const start of ["", ...before])
      for (const fact of facts)
        for (const text of [`${start} ${fact} (${page}).`.trim(), `${start} ${fact}, ${page}.`.trim()])
          assert.deepEqual(sorted(text), { claims: [text], unchecked: [] }, text);
  // The thing is ours, not the answer: and languages with no list of their own are always checked.
  for (const text of [
    "The oven we used is waterproof (page 2).",
    "Il forno che ho usato è impermeabile (pagina 2).",
    "Il valore che ho citato non è quello di pagina 2.",
    "Il valore che ho citato > quello di pagina 2, secondo il testo.",
    "Podałem, że piec jest wodoodporny (strona 2).",
    "Я указал, что печь водонепроницаема (страница 2).",
  ])
    assert.deepEqual(sorted(text).claims, [text], text);
});

test("what a first person says wrongly comes out wrong, and what it says rightly right", () => {
  const judged = (text: string, verdict: string, quote: string) =>
    judge(claimsOf([[search(OVEN), said(text)]])[0], reply(verdict, quote)).verdict;
  assert.equal(judged("Ho riportato che il forno è impermeabile (pagina 2).", "contradicted", "Il forno non e' impermeabile"), "contradicted");
  assert.equal(judged("Ho riportato che la camera arriva a 900 °C (pagina 2).", "supported", "arriva a 240 °C"), "numbers");
  assert.equal(judged("Ho riportato che la camera arriva a 240 °C (pagina 2).", "supported", "La camera e' in acciaio e arriva a 240 °C"), "supported");
});

test("a fact in the line that opens a list is checked, the line that only opens it is not", () => {
  for (const fact of ["Il forno è impermeabile, come dice pagina 2:", "The oven is not waterproof (page 2):", "Der Ofen ist wasserdicht (Seite 2):"])
    assert.deepEqual(sorted(`${fact}\n- resiste alla pioggia battente`).claims, [fact, "resiste alla pioggia battente"]);
  for (const opens of ["Dal manuale del forno, pagina 2:", "I limiti della camera sono questi (pagina 2):", "The limits of the oven are the following (page 2):"])
    assert.deepEqual(sorted(`${opens}\n- resiste alla pioggia battente`), {
      claims: ["resiste alla pioggia battente"],
      unchecked: [opens],
    });
});

test("no sentence that names a page disappears without a word", () => {
  const few = ["Forno impermeabile (pagina 2).", "Il forno galleggia (pagina 2).", "Altro a pagina 2.", "Il valore che ho citato è quello di pagina 2."];
  assert.deepEqual(sorted(few.join(" ")), { claims: [], unchecked: few });
  const many = Array.from({ length: 30 }, (_, n) => `La camera numero ${n} del forno è in acciaio (pagina 2).`);
  const { claims, unchecked } = sorted(many.join("\n"));
  assert.deepEqual([...claims, ...unchecked], many);
  // What names no page and no document was never said to be checked.
  assert.deepEqual(sorted("La camera del forno è in acciaio."), { claims: [], unchecked: [] });
});

test("a sentence about the answer is not looked for in the page, one about the thing is", () => {
  const kept = (text: string) => claimsOf([[search(...TWO), said(text)]]).map((one) => one.text);
  for (const own of [
    "Ho usato il numero di pagina 2 e quello di pagina 4.",
    "He indicado el valor de la página 2.",
    "Eu citei o valor da página 2.",
    "Il valore che ho citato è quello di pagina 2.",
    "The value I quoted is the one on page 2.",
    "Der Wert, den ich angegeben habe, steht auf Seite 2.",
    "La valeur que j'ai indiquée est celle de la page 2.",
  ])
    assert.deepEqual(kept(own), [], own);
  for (const fact of [
    "Il valore che ho citato, 240 °C, è quello di pagina 2.",
    "La camera del forno va pulita ogni volta, pagina 2.",
    "Ho usato la pagina 2, dove il manuale dice che la camera del forno va lasciata raffreddare prima di aprire.",
  ])
    assert.deepEqual(kept(fact), [fact], fact);
});

const VALVE_2: [string, number, string] = [
  "Valvola_QA31.pdf",
  2,
  "La temperatura massima del corpo e' 90 °C. La temperatura minima e' -20 °C.\nLa portata nominale e' 12 L/min.",
];
const VALVE_5: [string, number, string] = [
  "Valvola_QA31.pdf",
  5,
  "La temperatura massima del corpo e' 75 °C. La temperatura minima e' -10 °C.\nLa portata nominale e' 9 L/min.",
];
const ofValve = (text: string) => sortedOf([[search(VALVE_2, VALVE_5), said(text)]]);

test("a sentence that gives each page its values is checked page by page", () => {
  // Seen live: asked about it whole, the model copied the words of the first page, and it came out as not clear.
  const { claims, unchecked } = ofValve(
    "Per la temperatura massima del corpo e la portata il manuale ha due pagine in conflitto: " +
      "pagina 2 dà 90 °C e 12 L/min, pagina 5 dà 75 °C e 9 L/min.",
  );
  assert.deepEqual(
    claims.map((one) => [one.text, one.pages, one.passages.map((passage) => passage.page)]),
    [
      ["pagina 2 dà 90 °C e 12 L/min", [2], [2]],
      ["pagina 5 dà 75 °C e 9 L/min.", [5], [5]],
    ],
  );
  // What it says of the two together is not lost.
  assert.deepEqual(unchecked, [
    "Per la temperatura massima del corpo e la portata il manuale ha due pagine in conflitto",
  ]);
  assert.match(question(claims[1]), /the only part to judge here: Per la temperatura/);
  const quotes = [
    "La temperatura massima del corpo e' 90 °C ... La portata nominale e' 12 L/min",
    "La temperatura massima del corpo e' 75 °C ... La portata nominale e' 9 L/min",
  ];
  for (const [at, one] of claims.entries()) {
    assert.equal(judge(one, reply("supported", quotes[at])).verdict, "supported");
    // The words of the other page decide nothing.
    assert.notEqual(judge(one, reply("supported", quotes[1 - at])).verdict, "supported");
  }
});

test("each part keeps what its value is of", () => {
  for (const [text, parts] of [
    ["La temperatura massima del corpo è 90 °C a pagina 2 e 75 °C a pagina 5.", 2],
    ["La temperatura massima del corpo è 90 °C (p. 2), mentre 75 °C (Valvola_QA31.pdf, p. 5).", 2],
    ["A pagina 2 la temperatura massima del corpo è 90 °C, a pagina 5 è 75 °C.", 2],
  ] as const) {
    const { claims } = ofValve(text);
    assert.equal(claims.length, parts, text);
    const quote = "La temperatura massima del corpo e' 75 °C";
    assert.equal(judge(claims[1], reply("supported", quote)).verdict, "supported", text);
  }
  for (const text of [
    "La temperatura massima del corpo è 90 °C a pagina 2 e -10 °C a pagina 5.",
    "A pagina 2 la temperatura massima del corpo è 90 °C, a pagina 5 è -10 °C.",
  ]) {
    // The value is on its page, and it is the lowest one.
    const { claims } = ofValve(text);
    assert.equal(claims.length, 2);
    assert.equal(judge(claims[1], reply("supported", "La temperatura minima e' -10 °C")).verdict, "unsure", text);
  }
  const both = ofValve("Temperatura massima del corpo e portata: pagina 2 dà 90 °C e 12 L/min, pagina 5 dà -10 °C e 9 L/min.");
  const quoted = "La temperatura minima e' -10 °C ... La portata nominale e' 9 L/min";
  assert.equal(judge(both.claims[1], reply("supported", quoted)).verdict, "unsure");
  // Swapped, neither page has the value it is given.
  for (const one of ofValve("Pagina 2 dà 75 °C e pagina 5 dà 90 °C.").claims)
    assert.notEqual(judge(one, reply("supported", "La temperatura massima del corpo")).verdict, "supported");
});

test("a sentence is taken apart in every language an answer is written in", () => {
  for (const text of [
    "Pagina 2 indica 90 °C, mentre pagina 5 indica 75 °C.",
    "Page 2 says 90 °C, while page 5 says 75 °C.",
    "Seite 2 nennt 90 °C, während Seite 5 75 °C nennt.",
    "La page 2 donne 90 °C et la page 5 donne 75 °C.",
    "La página 2 indica 90 °C y la página 5 indica 75 °C.",
    "A página 2 indica 90 °C e a página 5 indica 75 °C.",
  ]) {
    const { claims, unchecked } = ofValve(text);
    assert.deepEqual(claims.map((one) => one.pages), [[2], [5]], text);
    assert.deepEqual(unchecked, [], text);
  }
});

test("a sentence whose parts say something together stays whole", () => {
  for (const text of [
    "Il valore di pagina 2 (90 °C) è più basso di quello di pagina 5 (75 °C).",
    "The value on page 2 (90 °C) is lower than the one on page 5 (75 °C).",
    "Der Wert auf Seite 2 (90 °C) ist kleiner als der auf Seite 5 (75 °C).",
    "Pagina 2 dà 90 °C, il doppio di pagina 5 con 75 °C.",
    "Non è vero che pagina 2 dà 90 °C e pagina 5 dà 75 °C.",
    "No es cierto que la página 2 da 90 °C y la página 5 da 75 °C.",
    "Pagina 2 non dà 90 °C e pagina 5 dà 75 °C.",
    "Pagina 2 dà 90 °C e la valvola esplode, pagina 5 dà 75 °C.",
    "La temperatura massima è 90 °C a pagina 2 e 75 °C a pagina 5, quindi la valvola è impermeabile.",
    "Le pagine 2 e 5 danno 90 °C e 75 °C.",
    "Pagina 2 dà 90 °C, pagina 5 dà un altro valore.",
    "Pagina 2 (90 °C) > pagina 5 (75 °C) per la temperatura massima.",
  ]) {
    const { claims } = ofValve(text);
    assert.deepEqual(claims.map((one) => one.text), [text]);
    assert.equal(claims[0].of, undefined);
  }
});
