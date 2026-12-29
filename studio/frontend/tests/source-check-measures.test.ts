// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import test from "node:test";

import { claimsOf, judge, question } from "../src/features/source-check/claims.ts";
import { findIn, quantitiesIn } from "../src/features/source-check/measures.ts";

/** What comes of a model that says yes to everything and copies the page. */
function yes(page: string, answer: string, quote = page) {
  const search = {
    type: "tool-call",
    toolName: "search_knowledge_base",
    result: `x__RAG_SOURCES__:${JSON.stringify([{ filename: "Dati.pdf", page: 3, text: page, chunkId: "1" }])}`,
  };
  const claim = claimsOf([[search, { type: "text", text: answer }]])[0];
  return judge(claim, JSON.stringify({ verdict: "supported", quote }));
}
const compare = (said: string, page: string) => {
  const [one, ...more] = quantitiesIn(said);
  assert.ok(one && more.length === 0, `one quantity in "${said}"`);
  return findIn(one, quantitiesIn(page));
};

test("the model is told which values are the same in another unit, and no other", () => {
  const asked = (page: string, answer: string) => {
    const result = `x__RAG_SOURCES__:${JSON.stringify([{ filename: "Dati.pdf", page: 3, text: page, chunkId: "1" }])}`;
    return question(
      claimsOf([
        [
          { type: "tool-call", toolName: "search_knowledge_base", result },
          { type: "text", text: answer },
        ],
      ])[0],
    );
  };
  // Seen live: "the page says something else", and quoted the same flow and the same capacitor.
  assert.match(
    asked("La portata nominale è di 2,5 L/min.", "La portata nominale è di 150 L/h (pagina 3)."),
    /The same value: 150 L\/h = 2,5 L\/min\./,
  );
  assert.match(
    asked("Il condensatore di filtro è da 470 nF.", "Il condensatore di filtro è da 0,47 µF (pagina 3)."),
    /The same value: 0,47 µF = 470 nF\./,
  );
  for (const [page, answer] of [
    ["La portata nominale è di 2,5 L/min.", "La portata nominale è di 2,5 L/s (pagina 3)."],
    ["Il condensatore di filtro è da 470 nF.", "Il condensatore di filtro è da 470 pF (pagina 3)."],
    ["La resistenza è da 100 kΩ.", "La resistenza di carico è da 100 kΩ (pagina 3)."],
    ["Lavora da −47 °C.", "La sonda lavora da +47 °C (pagina 3)."],
  ])
    assert.doesNotMatch(asked(page, answer), /The same value/);
});

test("another sign, value or prefix is never supported, whatever the model says", () => {
  for (const [page, answer, number] of [
    [
      "La temperatura minima è di −47 °C.",
      "La temperatura minima è +47 °C (pagina 3).",
      "+47 °C",
    ],
    [
      "La corrente nominale è di 9 A.",
      "La corrente nominale è 5 A (pagina 3).",
      "5",
    ],
    [
      "La resistenza vale 100 kΩ.",
      "La resistenza vale 100 Ω, pagina 3.",
      "100 Ω",
    ],
    [
      "La resistenza vale 100 Ω.",
      "La resistenza vale 100 kΩ, pagina 3.",
      "100 kΩ",
    ],
    [
      "La potenza assorbita è 5 mW.",
      "La potenza assorbita è 5 MW, pagina 3.",
      "5 MW",
    ],
    [
      "Il condensatore vale 10 nF.",
      "Il condensatore vale 10 µF, pagina 3.",
      "10 µF",
    ],
    ["La lunghezza è di 3 mm.", "A pagina 3 la lunghezza è 3 m.", "3 m"],
    [
      "La corrente di perdita è 2×10^-6 A.",
      "La corrente di perdita è 2×10^6 A, pagina 3.",
      "2×10^6",
    ],
  ]) {
    const judged = yes(page, answer);
    assert.deepEqual(
      [judged.verdict, judged.numbers],
      ["numbers", [number]],
      answer,
    );
  }
});

test("a sign the quote changed does not come from the page", () => {
  const page = "La temperatura minima è di −47 °C.";
  assert.equal(
    yes(
      page,
      "La temperatura minima è −47 °C, pagina 3.",
      "La temperatura minima è di +47 °C",
    ).verdict,
    "unsure",
  );
});

test("the number of something else on the page is not enough", () => {
  const page = "La minima è di −47 °C. La massima è di +47 °C.";
  assert.equal(
    yes(
      page,
      "La temperatura minima è +47 °C, pagina 3.",
      "La minima è di −47 °C",
    ).verdict,
    "unsure",
  );
  assert.equal(
    yes(
      page,
      "La temperatura minima è −47 °C, pagina 3.",
      "La minima è di −47 °C",
    ).verdict,
    "supported",
  );
});

test("what converts exactly is the same quantity", () => {
  for (const [said, page] of [
    ["100 kΩ", "100000 Ω"],
    ["0,1 MΩ", "100 kohm"],
    ["1,5 km", "1500 m"],
    ["1500 W", "1,5 kW"],
    ["−47 °C", "-47 °C"],
    ["meno 47 °C", "−47 °C"],
    ["36 km/h", "10 m/s"],
    ["4,2 m³/h", "4.2 m3/h"],
    ["4200 l/h", "4,2 m³/h"],
    ["2,5e-3 A", "2,5 mA"],
    ["2,5×10⁻³ A", "2.5 mA"],
    ["10^-3 A", "1 mA"],
    ["1500 rpm", "1500 giri/min"],
    ["9,81 m/s²", "9.81 m·s^-2"],
    ["5 N·m", "5 Nm"],
    ["1 kWh", "3,6 MJ"],
    ["2 ore", "120 min"],
    ["3 giorni", "72 ore"],
    ["72 h", "3 days"],
    ["2 settimane", "14 giorni"],
    ["1 giorno", "1440 minuti"],
    ["2 anni", "24 mesi"],
    ["6 mesi", "6 months"],
    ["10 microfarad", "10 microfarad"],
    ["5 volt", "5 V"],
    ["50%", "50 %"],
    ["1 bar", "100 kPa"],
  ]) {
    assert.equal(compare(said, page), "there", `${said} = ${page}`);
    assert.equal(compare(page, said), "there", `${page} = ${said}`);
  }
});

test("what only looks alike is not", () => {
  for (const [said, page] of [
    ["5 Nm", "5 J"],
    ["5 VA", "5 W"],
    ["50 Hz", "50 rpm"],
    ["5 °", "5 °C"],
    ["10 m2", "10 m3"],
    ["1 MiB", "1 MB"],
    ["+5 V", "−5 V"],
    ["0,5 mm", "0,05 mm"],
    ["72 giorni", "72 ore"],
    ["3 giorni", "3 settimane"],
    ["2 anni", "2 mesi"],
    ["6 mesi", "72 ore"],
    ["2 anni", "3 anni"],
  ]) {
    assert.equal(compare(said, page), "absent", `${said} / ${page}`);
  }
});

test("what can be read in two ways is left to the reader", () => {
  for (const [said, page] of [
    ["47 °C", "−47 °C"],
    ["1.500 V", "1500 V"],
    ["100 kΩ", "100 k"],
    ["9 A", "9"],
    ["10³ V", "x 103 V"],
    ["±5 V", "5 V"],
    // A month is no number of days, and a day of work is not twenty-four hours.
    ["30 giorni", "1 mese"],
    ["1 anno", "365 giorni"],
    ["52 settimane", "1 anno"],
    ["3 giorni", "3 giorni lavorativi"],
    ["3 giorni lavorativi", "3 giorni"],
    ["5 working days", "5 days"],
  ]) {
    assert.notEqual(compare(said, page), "there", `${said} / ${page}`);
  }
  assert.equal(compare("47 °C", "−47 °C"), "unclear");
  assert.equal(compare("1.500 V", "1500 V"), "unclear");
  assert.equal(compare("1 anno", "365 giorni"), "unclear");
  assert.equal(compare("30 giorni", "1 mese"), "unclear");
  assert.equal(compare("3 giorni", "3 giorni lavorativi"), "unclear");
  assert.equal(
    yes(
      "La temperatura arriva a −47 °C.",
      "La temperatura arriva a 47 °C, pagina 3.",
    ).verdict,
    "unsure",
  );
});

test("days said for the hours of the page are the same, seen live", () => {
  const page = "La batteria tampone mantiene l'orologio per 72 ore.";
  assert.equal(yes(page, "La batteria tampone dura 3 giorni (pagina 3).").verdict, "supported");
  assert.equal(yes(page, "La batteria tampone dura 72 giorni (pagina 3).").verdict, "numbers");
  assert.equal(yes(page, "La batteria tampone dura 2 giorni (pagina 3).").verdict, "numbers");
});

test("a page that writes its numbers in letters has them all the same", () => {
  const page = "La garanzia dura due anni e la batteria tampone va cambiata dopo tre ore di carica.";
  for (const [answer, verdict] of [
    ["La garanzia dura 2 anni (pagina 3).", "supported"],
    ["La garanzia dura 24 mesi (pagina 3).", "supported"],
    ["La batteria tampone va cambiata dopo 3 ore di carica (pagina 3).", "supported"],
    ["La batteria tampone va cambiata dopo 180 minuti di carica (pagina 3).", "supported"],
    ["La garanzia dura 5 anni (pagina 3).", "numbers"],
    ["La garanzia dura 2 mesi (pagina 3).", "numbers"],
    ["La garanzia dura 3 anni (pagina 3).", "numbers"],
  ] as const)
    assert.equal(yes(page, answer).verdict, verdict, answer);
  // "Un giorno" of a story asks nothing of the page.
  assert.equal(
    yes(
      "Il registro si compila dopo ogni intervento di manutenzione.",
      "Se un giorno manca il registro, si compila dopo ogni intervento di manutenzione (pagina 3).",
    ).verdict,
    "supported",
  );
});

test("a hyphen between two numbers is no minus, and the unit goes for both", () => {
  assert.equal(compare("20 °C", "da 10-20 °C"), "there");
  assert.equal(compare("10 °C", "da 10 a 20 °C"), "there");
  assert.equal(compare("-20 °C", "10-20 °C"), "unclear");
  assert.equal(compare("-10 °C", "da -10 a +50 °C"), "there");
  assert.equal(compare("+10 °C", "da -10 a +50 °C"), "absent");
});

test("a page number is one only where it is written as such", () => {
  const page = "La corrente nominale è di 9 A.";
  assert.equal(
    yes(page, "La corrente nominale è 9 A (pagina 3).").verdict,
    "supported",
  );
  assert.equal(
    yes(page, "La corrente nominale è 3 A (pagina 3).").verdict,
    "numbers",
  );
  assert.deepEqual(
    yes(page, "Come dice pagina 3, 4600 ore è la durata prevista.").numbers,
    ["4600"],
  );
  assert.deepEqual(
    yes(page, "Come dice pagina 3, 14 A è la corrente nominale.").numbers,
    ["14"],
  );
});

test("a small number without a unit may be in letters on the page", () => {
  assert.equal(
    yes(
      "Il quadro ha quattro uscite.",
      "Il quadro elettrico ha 4 uscite, pagina 3.",
    ).verdict,
    "supported",
  );
  assert.equal(
    yes(
      "Il quadro ha quattro uscite.",
      "Il quadro elettrico ha 5 uscite, pagina 3.",
    ).verdict,
    "unsure",
  );
});

test("names with digits are no quantities", () => {
  assert.deepEqual(
    quantitiesIn("R1, QA77, IRF540N e l'articolo A4 di C++17").map(
      (one) => one.written,
    ),
    [],
  );
});

test("a minus written apart from its number is a minus, or is left to the reader", () => {
  const page = "La temperatura minima è +47 °C (pagina 3).";
  for (const dash of ["-", "‐", "‑", "‒", "–", "−", "－"]) {
    for (const gap of [" ", "\u00a0", "\u202f"]) {
      const cold = `La temperatura minima è ${dash}${gap}47 °C.`;
      assert.equal(yes(cold, page).verdict, "numbers", JSON.stringify(cold));
      assert.equal(yes(cold, "La temperatura minima è -47 °C (pagina 3).").verdict, "supported", JSON.stringify(cold));
      assert.equal(compare("+47 °C", `Temperatura ${dash}${gap}47 °C`), dash === "−" ? "absent" : "unclear");
    }
  }
  assert.equal(compare("-5 V", "Uscita: - 5 V"), "there");
  assert.equal(compare("5 V", "Uscita: + 5 V"), "there");
  assert.equal(compare("-5 V", "Uscita: + 5 V"), "absent");
  // Between two numbers it is the dash of a range.
  for (const range of ["10 - 20 °C", "10 – 20 °C", "10 °C - 20 °C", "da 10 °C – 20 °C"]) {
    assert.equal(compare("20 °C", range), "there", range);
    assert.equal(compare("10 °C", range), "there", range);
    assert.notEqual(compare("-20 °C", range), "there", range);
  }
  assert.equal(compare("-20 °C", "da - 40 °C a - 20 °C"), "there");
});

test("a rise of temperature is no temperature", () => {
  const verdict = (page: string, answer: string) => yes(page, `${answer} (pagina 3).`).verdict;
  // 5 °C more are 5 K more; the 5 °C of a room are 278.15 K.
  for (const [page, answer] of [
    ["La temperatura aumenta di 5 °C.", "La temperatura aumenta di 5 K"],
    ["La temperatura aumenta di 9 °F.", "La temperatura aumenta di 5 °C"],
    ["Il salto termico è di 20 K.", "Il salto termico è di 20 °C"],
    ["The temperature rises by 10 °C.", "La temperatura aumenta di 10 K"],
    ["The case runs 10 K above ambient.", "Il contenitore sta 10 °C sopra l'ambiente"],
    ["La temperatura ambiente è di 5 °C.", "La temperatura ambiente è di 278,15 K"],
    ["La temperatura aumenta fino a 50 °C.", "La temperatura aumenta fino a 323,15 K"],
    ["L'acqua bolle a 100 °C.", "L'acqua bolle a 212 °F"],
    ["La temperatura minima è di −40 °C.", "La temperatura minima è di −40 °F"],
    ["Il magnete lavora alla temperatura di 4 K.", "Il magnete lavora alla temperatura di 4000 mK"],
  ])
    assert.equal(verdict(page, answer), "supported", `${page} / ${answer}`);
  for (const [page, answer] of [
    ["La temperatura aumenta di 5 °C.", "La temperatura aumenta di 278.15 K"],
    ["La temperatura aumenta di 278.15 K.", "La temperatura aumenta di 5 °C"],
    ["La temperatura aumenta di 5 °C.", "La temperatura aumenta di 41 °F"],
    ["La temperatura ambiente è di 5 °C.", "La temperatura ambiente è di 5 K"],
    ["La temperatura ambiente è di 5 °C.", "La temperatura aumenta di 5 °C"],
    ["La temperatura ambiente è di 5 °C.", "La temperatura aumenta di 5 K"],
  ])
    assert.notEqual(verdict(page, answer), "supported", `${page} / ${answer}`);
  // Nothing says which of the two it is.
  assert.equal(compare("25 °C", "298,15 K"), "unclear");
  assert.equal(compare("5 K", "5 °C"), "unclear");
  assert.equal(compare("25 °C", "26 K"), "absent");
  assert.equal(compare("25 °C", "25 °C"), "there");
});

test("the words that decide must hold every quantity of the sentence", () => {
  const page = "La corrente nominale è 5 A. La corrente massima è 9 A.";
  const said = (answer: string, quote: string, from = page) => yes(from, `${answer} (pagina 3).`, quote).verdict;
  // The 9 A of something else is on the page.
  assert.equal(said("La corrente nominale è 9 A", "La corrente nominale è"), "unsure");
  assert.equal(said("La corrente nominale è 9 A", "La corrente nominale è 5 A"), "unsure");
  // The right number, of another quantity.
  assert.equal(said("La corrente nominale è 9 A", "La corrente massima è 9 A"), "unsure");
  assert.equal(said("La corrente massima è 9 A", "La corrente massima è 9 A"), "supported");
  assert.equal(said("La corrente nominale è 5 A", "La corrente nominale è 5 A"), "supported");
  assert.equal(said("The rated current is 5 A", "La corrente nominale è 5 A"), "supported");
  // Two quantities want both, in one piece or in more.
  const both = "La corrente nominale è 5 A e la massima è 9 A";
  assert.equal(said(both, "La corrente nominale è 5 A."), "unsure");
  assert.equal(said(both, page), "supported");
  assert.equal(said(both, "La corrente nominale è 5 A ... La corrente massima è 9 A"), "supported");
  assert.equal(said("La corrente nominale è 9 A", "La corrente nominale è […] corrente massima è 9 A"), "unsure");
  assert.equal(said("La corrente nominale è 5 A", "La corrente nominale è 5 A … La corrente media è 2 A"), "unsure");
  // The unit cut off, or another one.
  assert.equal(said("La corrente nominale è 5 A", "La corrente nominale è 5"), "unsure");
  // A number in letters stays right, and the quote has to hold it.
  const panel = "Il quadro ha quattro uscite protette. Il quadro ha sei ingressi.";
  assert.equal(said("Il quadro elettrico ha 4 uscite", "Il quadro ha quattro uscite protette", panel), "supported");
  assert.equal(said("Il quadro elettrico ha 4 uscite", "Il quadro ha sei ingressi", panel), "unsure");
});

test("a number too large or too small to be held is never the same as another", () => {
  for (const [said, page] of [
    ["1e999 A", "1 A"],
    ["2e999 A", "3e999 A"],
    ["1e999 A", "1e999 A"],
    ["1e-999 A", "0 A"],
    ["1e-999 A", "2e-999 A"],
    ["1×10^400 V", "5 V"],
    ["1e1000 A", "1 A"],
    ["1e308 km", "2e308 km"],
    ["1e-323 pA", "0 A"],
    ["10^999 A", "10^998 A"],
  ]) {
    assert.equal(compare(said, page), "unclear", `${said} / ${page}`);
    assert.equal(compare(page, said), "unclear", `${page} / ${said}`);
  }
  assert.equal(compare("0 A", "0 mA"), "there");
  assert.equal(compare("0e5 A", "0 A"), "there");
  assert.equal(compare("1e300 A", "1e300 A"), "there");
  assert.equal(yes("La corrente è 3e999 A.", "La corrente di prova è 2e999 A (pagina 3).").verdict, "unsure");
});

test("a no about the same value in another unit is left to the reader", () => {
  const no = (page: string, answer: string) => {
    const result = `x__RAG_SOURCES__:${JSON.stringify([{ filename: "Dati.pdf", page: 3, text: page, chunkId: "1" }])}`;
    const claim = claimsOf([
      [
        { type: "tool-call", toolName: "search_knowledge_base", result },
        { type: "text", text: answer },
      ],
    ])[0];
    return judge(claim, JSON.stringify({ verdict: "contradicted", quote: page })).verdict;
  };
  const page = "Il condensatore di filtro è da 470 nF.";
  assert.equal(no(page, "Il condensatore di filtro è da 0,47 µF (pagina 3)."), "unsure");
  assert.equal(no(page, "Il condensatore di filtro è da 470 pF (pagina 3)."), "contradicted");
  assert.equal(no(page, "Il condensatore di uscita è da 470 nF (pagina 3)."), "contradicted");
});

test("a quote must be on the page as it is, sign, prefix and unit included", () => {
  const said = (page: string, answer: string, quote: string) => yes(page, `${answer} (pagina 3).`, quote).verdict;
  const power = "La potenza nominale è 1 mW. La potenza massima è 1 MW.";
  assert.equal(said(power, "La potenza nominale è 1 MW", "La potenza nominale è 1 MW."), "unsure");
  assert.equal(said(power, "La potenza nominale è 1 mW", "La potenza nominale è 1 mW."), "supported");
  assert.equal(said(power, "La potenza massima è 1 MW", "LA POTENZA  MASSIMA e' 1 MW"), "supported");
  const heat = "La temperatura minima è -47 °C. La massima è +47 °C.";
  assert.equal(said(heat, "La temperatura minima è +47 °C", "La temperatura minima è +47 °C"), "unsure");
  // The sign left out of the quote is still on the page.
  assert.equal(said(heat, "La temperatura minima è 47 °C", "La temperatura minima è 47 °C"), "unsure");
  assert.equal(said(heat, "La temperatura minima è -47 °C", "La temperatura minima è −47 °C."), "supported");
  assert.equal(said("Vale 2,5 V. Vale 25 V in prova.", "Il segnale vale 25 V", "Vale 25 V. "), "unsure");
  // The second time the words come, they are the right ones.
  assert.equal(said("Tensione 5 mV a vuoto. Tensione 5 MV in prova.", "La tensione in prova è 5 MV", "Tensione 5 MV in prova"), "supported");
  // Words broken over two lines, accents and dots between two pieces.
  assert.equal(
    said("La cor-\nrente nominale\nè 5 A. Il peso è 3 kg.", "La corrente nominale è 5 A e il peso 3 kg", "corrente nominale è 5 A … Il peso è 3 kg"),
    "supported",
  );
});

test("the number of a thing that is named beside it is not the number of another", () => {
  const said = (page: string, answer: string, quote: string) => yes(page, `${answer} (pagina 3).`, quote).verdict;
  const page = "La corrente di ingresso è 2 A. La corrente di uscita è 4 A.";
  assert.equal(said(page, "La corrente di ingresso è 4 A", "La corrente di uscita è 4 A."), "unsure");
  assert.equal(said(page, "La corrente di ingresso è 4 A", page), "unsure");
  assert.equal(said(page, "La corrente di uscita è 4 A", "La corrente di uscita è 4 A."), "supported");
  assert.equal(said(page, "La corrente di ingresso è 2 A", page), "supported");
  assert.equal(said(page, "La corrente di ingresso è 4 A e quella di uscita è 2 A", page), "unsure");
  assert.equal(said(page, "La corrente di ingresso è 2 A e quella di uscita è 4 A", page), "supported");
  // In one sentence, in a table, and with the name after the number.
  for (const [text, rightOne, wrongOne] of [
    ["La corrente è 2 A in ingresso e 4 A in uscita.", "La corrente in uscita è 4 A", "La corrente in ingresso è 4 A"],
    ["Corrente ingresso 2 A\nCorrente uscita 4 A", "La corrente in uscita è 4 A", "La corrente in ingresso è 4 A"],
    ["La pompa assorbe 2 A e il ventilatore 4 A.", "Il ventilatore assorbe 4 A", "La pompa assorbe 4 A"],
    ["Fusibile della pompa: 2 A. Fusibile del ventilatore: 4 A.", "Il fusibile del ventilatore è da 4 A", "Il fusibile della pompa è da 4 A"],
  ]) {
    assert.equal(said(text, rightOne, text), "supported", rightOne);
    assert.equal(said(text, wrongOne, text), "unsure", wrongOne);
  }
  // Two values under one name, and nothing to choose by.
  assert.equal(said("La tensione è 5 V. La tensione è 9 V.", "La tensione è 9 V", "La tensione è 9 V."), "unsure");
  // The two ends of a range are not two things.
  assert.equal(said("La sonda lavora da −47 °C a +85 °C.", "La sonda lavora fino a 85 °C", "La sonda lavora da −47 °C a +85 °C."), "supported");
  assert.equal(said("La sonda lavora da −47 °C a +85 °C.", "La temperatura minima è 85 °C", "La sonda lavora da −47 °C a +85 °C."), "unsure");
  // In another language the words do not compare, and the model is left to it.
  assert.equal(said("The input current is 2 A.", "La corrente di ingresso è 2 A", "The input current is 2 A."), "supported");
});

test("values that stand side by side on the page tell a line of a list from the next", () => {
  // Seen live: the right line was quoted and the answer was "not clear". This pump is invented.
  const modes =
    "Regimi della pompa\nP7: Fast Mode - Q=40 L/min, p=0.9 MPa, P~700W\nP7: Slow Mode - Q=12 L/min, p=0.4 MPa, P~300W";
  const slow = "P7: Slow Mode - Q=12 L/min, p=0.4 MPa, P~300W";
  const said = (answer: string, page: string, quote: string) => yes(page, answer, quote).verdict;
  assert.equal(said("Per P7 a regime lento si hanno 12 L/min, 0,4 MPa e circa 300 W (pag. 3).", modes, slow), "supported");
  const losses =
    "Perdite tipiche, tubo da 40 mm\nDp = 900 Pa/m @ v = 1.2 m/s\nDp = 400 Pa/m @ v = 0.8 m/s\nDp = 70 Pa/m @ v = 0.3 m/s";
  const first = "Perdite tipiche, tubo da 40 mm Dp = 900 Pa/m @ v = 1.2 m/s";
  assert.equal(said("Nel tubo da 40 mm Dp vale 900 Pa/m con v = 1,2 m/s (pag. 3).", losses, first), "supported");
  // Which of the three, the sentence does not say; and what is of two lines is of none.
  assert.notEqual(said("Nel tubo da 40 mm Dp vale 900 Pa/m (pag. 3).", losses, first), "supported");
  for (const quote of [losses, first, "Dp = 900 Pa/m @ v = 1.2 m/s ... Dp = 70 Pa/m @ v = 0.3 m/s"]) {
    assert.notEqual(said("Nel tubo da 40 mm Dp vale 900 Pa/m con v = 0,3 m/s (pag. 3).", losses, quote), "supported");
    assert.notEqual(said("Nel tubo da 40 mm Dp vale 400 Pa/m con v = 1,2 m/s (pag. 3).", losses, quote), "supported");
    assert.notEqual(said("Nel tubo da 40 mm Dp vale 400 kPa/m con v = 0,8 m/s (pag. 3).", losses, quote), "supported");
  }
  assert.notEqual(said("Per P7 a regime lento si hanno 12 L/min, 0,9 MPa e circa 300 W (pag. 3).", modes, modes), "supported");
  // The values of another line, with the short name of this one.
  const models = "Modello A: 5 V, assorbe 3 A\nModello B: 6 V, assorbe 4 A";
  for (const quote of [models, "Modello A: 5 V, assorbe 3 A"])
    assert.notEqual(said("Il modello B a 5 V assorbe 3 A (pag. 3).", models, quote), "supported");
  assert.equal(said("Il modello B a 6 V assorbe 4 A (pag. 3).", models, "Modello B: 6 V, assorbe 4 A"), "supported");
});

test("a source written after a sentence belongs to it, and is not checked by itself", () => {
  const search = {
    type: "tool-call",
    toolName: "search_knowledge_base",
    result: `x__RAG_SOURCES__:${JSON.stringify([
      { filename: "Manuali/Quadro.pdf", page: 3, text: "Il fusibile è da 5 A.", chunkId: "1" },
      { filename: "Manuali/Cancello.pdf", page: 3, text: "Il fusibile è da 9 A.", chunkId: "2" },
    ])}`,
  };
  const claims = (text: string) => claimsOf([[search, { type: "text", text }]]);
  for (const answer of [
    "1. Il fusibile è da 5 A (pag. 3). — Fonte: Manuali/Quadro.pdf, pag. 3",
    "- Il fusibile è da 5 A.\n  Fonte: Quadro.pdf, pag. 3",
    "Il fusibile è da 5 A.\n*Source: Quadro, p. 3*",
  ]) {
    const found = claims(answer);
    assert.equal(found.length, 1, answer);
    assert.match(found[0].text, /^Il fusibile è da 5 A/);
    assert.deepEqual(found[0].passages.map((one) => one.filename), ["Manuali/Quadro.pdf"]);
  }
  // A list of sources at the end is of no sentence.
  for (const title of ["Fonti:", "## Fonti"])
    assert.deepEqual(claims(`Ciao.\n\n${title}\n- Quadro.pdf, pag. 3\n- Cancello.pdf, pag. 3`), []);
});
