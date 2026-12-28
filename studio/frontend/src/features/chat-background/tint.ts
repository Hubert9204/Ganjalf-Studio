// SPDX-License-Identifier: AGPL-3.0-only

// The picture everyone starts with, in the colour of the theme. One file for every colour: its blues take the hue
// of the theme (the dark parts that of its background, the bright ones that of its accent) and its golden lights
// stay as they are, so it is still the same picture. Done in OKLab, where a colour keeps its brightness when its
// hue turns.

type Triple = [number, number, number];

const linear = (v: number) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
const gamma = (v: number) => (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055);

export function toLab(r: number, g: number, b: number): Triple {
	const [x, y, z] = [linear(r), linear(g), linear(b)];
	const l = Math.cbrt(0.4122214708 * x + 0.5363325363 * y + 0.0514459929 * z);
	const m = Math.cbrt(0.2119034982 * x + 0.6806995451 * y + 0.1073969566 * z);
	const s = Math.cbrt(0.0883024619 * x + 0.2817188376 * y + 0.6299787005 * z);
	return [
		0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
		1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
		0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
	];
}
function fromLab(L: number, a: number, b: number): Triple {
	const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
	const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
	const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
	return [
		4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
		-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
		-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
	];
}
/** Back to a colour a screen has: too vivid for its brightness, it gives up colour and not brightness. */
function shown(L: number, a: number, b: number): Triple {
	for (let keep = 1; keep > 0; keep -= 0.05) {
		const rgb = fromLab(L, a * keep, b * keep);
		if (rgb.every((v) => v >= -0.002 && v <= 1.002))
			return rgb.map((v) => gamma(Math.min(1, Math.max(0, v)))) as Triple;
	}
	return [L ** 3, L ** 3, L ** 3].map(gamma) as Triple;
}
const smooth = (from: number, to: number, v: number) => {
	const t = Math.min(1, Math.max(0, (v - from) / (to - from)));
	return t * t * (3 - 2 * t);
};
const hex = (color: string): Triple =>
	[1, 3, 5].map((at) => Number.parseInt(color.slice(at, at + 2), 16) / 255) as Triple;

// The blue of the picture: its hue in OKLab, and how vivid its lights and its night are.
const BLUE = (252 * Math.PI) / 180;
const GOLD = (75 * Math.PI) / 180;
const VIVID = 0.13;
const NIGHT = 0.03;

export type Tint = { accent: string; background: string };

export function tinted({ accent, background }: Tint): (r: number, g: number, b: number) => Triple {
	const [, lightA, lightB] = toLab(...hex(accent));
	const [, darkA, darkB] = toLab(...hex(background));
	return (r, g, b) => {
		const [L, a, bb] = toLab(r, g, b);
		const chroma = Math.hypot(a, bb);
		// How far from the blue, all the way round: 0 blue, π the gold on the other side.
		const turn = Math.atan2(Math.sin(Math.atan2(bb, a) - BLUE), Math.cos(Math.atan2(bb, a) - BLUE));
		const mine = 1 - smooth(1.35, 2.1, Math.abs(turn));
		// Between the two the picture goes through green or pink; here it goes straight to the gold.
		const gold = smooth(2.1, 2.7, Math.abs(turn));
		if (gold === 1) return [r, g, b];
		const farA = a * gold + chroma * Math.cos(GOLD) * (1 - gold);
		const farB = bb * gold + chroma * Math.sin(GOLD) * (1 - gold);
		const bright = smooth(0.22, 0.55, L);
		// Towards the theme: [hue and strength] of its background in the night, of its accent in the lights.
		const toA = (darkA / NIGHT) * (1 - bright) + (lightA / VIVID) * bright;
		const toB = (darkB / NIGHT) * (1 - bright) + (lightB / VIVID) * bright;
		const strength = Math.min(1.25, Math.hypot(toA, toB));
		// What was teal or violet stays a little to one side or the other.
		const hue = Math.atan2(toB, toA) + turn * 0.45;
		const newA = chroma * strength * Math.cos(hue);
		const newB = chroma * strength * Math.sin(hue);
		return shown(L, farA + (newA - farA) * mine, farB + (newB - farB) * mine);
	};
}

/** Kept pictures made another way are made again. */
export const TINT_VERSION = 1;
const STEPS = 32;

/** The colours of the theme on a grid of STEPS+1 a side, read back between its points. */
export function tintPixels(pixels: Uint8ClampedArray, tint: Tint): Uint8ClampedArray {
	const side = STEPS + 1;
	const grid = new Float32Array(side ** 3 * 3);
	const turn = tinted(tint);
	for (let r = 0, at = 0; r < side; r++)
		for (let g = 0; g < side; g++)
			for (let b = 0; b < side; b++, at += 3) {
				const [x, y, z] = turn(r / STEPS, g / STEPS, b / STEPS);
				grid[at] = x * 255;
				grid[at + 1] = y * 255;
				grid[at + 2] = z * 255;
			}
	const scale = STEPS / 255;
	const [R, G] = [side * side * 3, side * 3];
	for (let i = 0; i < pixels.length; i += 4) {
		const r = pixels[i] * scale;
		const g = pixels[i + 1] * scale;
		const b = pixels[i + 2] * scale;
		const r0 = Math.min(STEPS - 1, r | 0);
		const g0 = Math.min(STEPS - 1, g | 0);
		const b0 = Math.min(STEPS - 1, b | 0);
		const [x, y, z] = [r - r0, g - g0, b - b0];
		const at = r0 * R + g0 * G + b0 * 3;
		for (let c = 0; c < 3; c++) {
			const p = at + c;
			const low =
				(grid[p] * (1 - z) + grid[p + 3] * z) * (1 - y) +
				(grid[p + G] * (1 - z) + grid[p + G + 3] * z) * y;
			const high =
				(grid[p + R] * (1 - z) + grid[p + R + 3] * z) * (1 - y) +
				(grid[p + R + G] * (1 - z) + grid[p + R + G + 3] * z) * y;
			pixels[i + c] = low * (1 - x) + high * x;
		}
	}
	return pixels;
}
