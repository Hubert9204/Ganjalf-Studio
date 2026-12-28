// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { tintPixels, tinted, toLab } from "../src/features/chat-background/tint.ts";
import { COLOR_THEMES, COLOR_THEME_IDS } from "../src/features/settings/lib/color-themes.ts";

const hueOf = (r: number, g: number, b: number) => {
  const [, a, bb] = toLab(r, g, b);
  return (Math.atan2(bb, a) * 180) / Math.PI;
};
const rgb = (hex: string) => [1, 3, 5].map((at) => Number.parseInt(hex.slice(at, at + 2), 16) / 255) as [number, number, number];
const apart = (x: number, y: number) => Math.abs(((x - y + 540) % 360) - 180);

// The bright blue of the road, the night of the sky, the gold of the lights: colours of the picture.
const ROAD: [number, number, number] = [0.36, 0.66, 0.96];
const NIGHT: [number, number, number] = [0.05, 0.08, 0.17];
const LAMP: [number, number, number] = [0.98, 0.8, 0.45];

test("every colour there is has its picture, with the lights in its accent", () => {
  for (const id of COLOR_THEME_IDS) {
    if (id === "standard") continue;
    const { accent, background } = COLOR_THEMES[id].dark;
    const turn = tinted({ accent, background });
    const road = turn(...ROAD);
    assert.ok(apart(hueOf(...road), hueOf(...rgb(accent))) < 14, `${id}: ${hueOf(...road)}`);
    // As bright as before, so what is written over it reads as before.
    for (const from of [ROAD, NIGHT]) {
      const [to] = toLab(...turn(...from));
      assert.ok(Math.abs(to - toLab(...from)[0]) < 0.02, id);
    }
    // The gold stays gold in every colour.
    for (const [at, value] of turn(...LAMP).entries())
      assert.ok(Math.abs(value - LAMP[at]) < 0.03, id);
  }
});

test("greys stay grey, and a grey theme gives a grey picture", () => {
  const cherry = tinted(COLOR_THEMES.cherry.dark);
  for (const v of [0, 0.2, 0.5, 0.8, 1])
    for (const value of cherry(v, v, v)) assert.ok(Math.abs(value - v) < 0.02);
  const [, a, b] = toLab(...tinted(COLOR_THEMES["earl-grey"].dark)(...ROAD));
  assert.ok(Math.hypot(a, b) < 0.08);
});

test("read from the grid it is the colour that was worked out, and the transparency is not touched", () => {
  const tint = COLOR_THEMES.mint.dark;
  const from = [ROAD, NIGHT, LAMP].flatMap((c) => [...c.map((v) => Math.round(v * 255)), 200]);
  const pixels = tintPixels(new Uint8ClampedArray(from), tint);
  for (const [at, c] of [ROAD, NIGHT, LAMP].entries()) {
    const want = tinted(tint)(...c);
    for (let i = 0; i < 3; i++) assert.ok(Math.abs(pixels[at * 4 + i] - want[i] * 255) < 8, `${at}`);
    assert.equal(pixels[at * 4 + 3], 200);
  }
});

test("the blue one is the file as it is, and one file is all there is", () => {
  const source = readFileSync(new URL("../src/features/chat-background/automatic.ts", import.meta.url), "utf8");
  assert.match(source, /if \(palette === "standard"\) return blob;/);
  assert.equal(source.match(/\.webp/g)?.length, 1);
});

test("the standard swatch is the colour the standard theme really has", () => {
  const css = readFileSync(new URL("../src/ganjalf-theme.css", import.meta.url), "utf8");
  const { light, dark } = COLOR_THEMES.standard;
  const block = (mode: string) => css.split(`html.${mode}:not([data-palette]) {`)[1].split("}")[0];
  for (const [mode, colors] of [["light", light], ["dark", dark]] as const) {
    assert.ok(block(mode).includes(`--primary: ${colors.accent};`));
    assert.ok(block(mode).includes(`--background: ${colors.background};`));
    assert.ok(block(mode).includes(`--foreground: ${colors.foreground};`));
  }
});
