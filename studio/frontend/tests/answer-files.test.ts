// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import test from "node:test";

import { answerFiles } from "../src/components/assistant-ui/answer-files.ts";

const made = (toolName: string, files: [string, number][], sessionId = "s1") => ({
  type: "tool-call",
  toolName,
  result: { text: "", sessionId, images: [], files: files.map(([name, size]) => ({ name, size })) },
});
const said = (text: string) => ({ type: "text", text });
const names = (parts: Parameters<typeof answerFiles>[0]) =>
  answerFiles(parts).flatMap(({ files }) => files.map(({ name, size }) => `${name} ${size}`));

test("the files an answer says are ready are there to click", () => {
  const parts = [
    made("edit_file", [["registro.html", 10]]),
    said("Ora la guida."),
    made("python", [["guida-stampa.html", 20], ["demo.html", 5]]),
    made("terminal", [["guida-stampa.html", 30]]),
    said("Ecco fatto.\n\n## Il programma — `registro.html`\n\nLa guida è **guida-stampa.html**."),
  ];
  assert.deepEqual(names(parts), ["registro.html 10", "guida-stampa.html 30"]);
});

test("only what the closing words name, by its whole name", () => {
  const files = made("python", [["guida.html", 1], ["conti/voti (1).csv", 2]]);
  assert.deepEqual(names([said("Scrivo guida.html"), files, said("Finito.")]), []);
  assert.deepEqual(names([files, said("In la-guida.html e guida.html.bak non c'è nulla.")]), []);
  assert.deepEqual(names([files, said("I dati sono in voti (1).csv.")]), ["conti/voti (1).csv 2"]);
});

test("a file already linked or shown is not repeated, and other tools offer none", () => {
  const files = made("python", [["grafico.png", 1], ["dati finali.csv", 2]]);
  assert.deepEqual(
    names([files, said("![g](grafico.png) grafico.png e [dati finali.csv](dati%20finali.csv)")]),
    [],
  );
  assert.deepEqual(names([made("web_search", [["a.csv", 1]]), said("a.csv")]), []);
  assert.deepEqual(names([{ type: "tool-call", toolName: "python", result: "a.csv" }, said("a.csv")]), []);
});

test("the drawing of the checked wires is handed over even when nobody names it, once", () => {
  const files = made("check_wiring", [
    ["wiring/a/wiring.json", 1],
    ["wiring/a/a.png", 2],
    ["wiring/a/a.kicad_sch", 3],
    ["wiring/a/parts.csv", 4],
  ]);
  assert.deepEqual(names([files, said("Ecco i collegamenti.")]), ["wiring/a/a.png 2", "wiring/a/a.kicad_sch 3"]);
  assert.deepEqual(names([files, said("![](wiring/a/a.png)")]), ["wiring/a/a.kicad_sch 3"]);
  // The same check reached through the tool every chat has; a plot of a calculation is not such a drawing.
  const through = made("engineering", [["wiring/a/a.png", 2], ["thermal/b/plot.png", 5]]);
  assert.deepEqual(names([through, said("Ecco i collegamenti.")]), ["wiring/a/a.png 2"]);
});

test("the measures to mount a piece are under the answer, those of the last one only", () => {
  // Seen live, twice: the answer said how far apart the screws are, not how high over the arm.
  const first = made("creative_cad", [["cad-hook/hook.stl", 1], ["cad-hook/hook-mm.png", 2], ["cad-hook/preview.png", 3]]);
  const last = made("creative_cad", [["cad-hook-2/hook.stl", 4], ["cad-hook-2/hook-2-mm.png", 5], ["cad-hook-2/preview.png", 6]]);
  assert.deepEqual(names([first, said("Fatto.")]), ["cad-hook/hook.stl 1", "cad-hook/hook-mm.png 2"]);
  assert.deepEqual(names([first, last, said("Fatto.")]), ["cad-hook-2/hook.stl 4", "cad-hook-2/hook-2-mm.png 5"]);
});

test("the piece to print is handed over under the name it has, and not the one of a build before", () => {
  // Seen live: "mensola.stl" in the answer, mensola-cassa.stl in the folder, and nothing to click.
  const first = made("creative_cad", [["cad-shelf/shelf.stl", 1], ["cad-shelf/shelf.step", 2], ["cad-shelf/preview.png", 3]]);
  const last = made("creative_cad", [["cad-shelf/cassa.stl", 4], ["cad-shelf/cassa.step", 5], ["cad-shelf/preview.png", 6]]);
  const failed = made("creative_cad", []);
  const answer = said("Stampa mensola.stl due volte.");
  assert.deepEqual(names([first, last, failed, answer]), ["cad-shelf/cassa.stl 4", "cad-shelf/cassa.step 5"]);
  assert.deepEqual(names([first, last, said("Com'era: shelf.stl.")]), [
    "cad-shelf/shelf.stl 1",
    "cad-shelf/cassa.stl 4",
    "cad-shelf/cassa.step 5",
  ]);
});

test("wires that were checked and then done again otherwise are not handed over", () => {
  // Seen live: the drawing with a relay on 230 V, given up for one at 12 V, stood under the answer beside it.
  const mains = made("engineering", [["wiring/lamp/lamp.png", 1], ["wiring/lamp/lamp.kicad_sch", 2]]);
  const low = made("engineering", [["wiring/led/led.png", 3], ["wiring/led/led.kicad_sch", 4]]);
  const sum = made("engineering", [["thermal/b/plot.png", 5]]);
  assert.deepEqual(names([mains, low, sum, said("Ecco i collegamenti.")]), ["wiring/led/led.png 3", "wiring/led/led.kicad_sch 4"]);
  // Two that the answer names are both its own.
  assert.deepEqual(names([mains, low, said("Con la rete: lamp.png. Senza: led.png.")]), [
    "wiring/lamp/lamp.png 1",
    "wiring/led/led.png 3",
    "wiring/led/led.kicad_sch 4",
  ]);
});

test("a song is there to be played whatever the answer says of it, and the last take of it", () => {
  const song = (name: string) => made("generate_music", [[name, 9]]);
  assert.deepEqual(names([song("auguri.mp3"), said("Ecco la canzone!")]), ["auguri.mp3 9"]);
  assert.deepEqual(names([song("auguri.mp3"), song("auguri-2.mp3"), said("Ecco un'altra versione.")]), ["auguri-2.mp3 9"]);
});
