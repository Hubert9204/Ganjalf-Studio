// SPDX-License-Identifier: AGPL-3.0-only

import { COLOR_THEMES, type ColorThemeId } from "@/features/settings/lib/color-themes";
import { canvasBlob, decodeImage } from "./image";
import { tintPixels } from "./tint";

let base: Promise<Blob> | null = null;
/** The one picture that is shipped, as it is for the standard blue. */
function original(): Promise<Blob> {
	base ??= fetch(new URL("../../assets/default-chat-background.webp", import.meta.url))
		.then((response) => {
			if (!response.ok) throw new Error("missing");
			return response.blob();
		})
		.catch((error: unknown) => {
			base = null;
			throw error;
		});
	return base;
}

function tintInWorker(
	pixels: Uint8ClampedArray,
	tint: { accent: string; background: string },
): Promise<Uint8ClampedArray> {
	const here = pixels.slice();
	return new Promise((resolve) => {
		let worker: Worker | undefined;
		// A worker that fails to start (a stale build's 404) runs here instead.
		const onMainThread = () => {
			worker?.terminate();
			resolve(tintPixels(here, tint));
		};
		try {
			worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
		} catch {
			onMainThread();
			return;
		}
		worker.onerror = onMainThread;
		worker.onmessage = ({ data }: MessageEvent<{ pixels?: Uint8ClampedArray }>) => {
			if (!data.pixels) return onMainThread();
			worker?.terminate();
			resolve(data.pixels);
		};
		worker.postMessage({ pixels, tint }, [pixels.buffer]);
	});
}

async function inColour(palette: ColorThemeId): Promise<Blob> {
	const blob = await original();
	if (palette === "standard") return blob;
	// A night scene in the light theme too, so always the colours of the dark one.
	const { accent, background } = COLOR_THEMES[palette].dark;
	const decoded = await decodeImage(blob);
	try {
		const canvas = document.createElement("canvas");
		canvas.width = decoded.width;
		canvas.height = decoded.height;
		const ctx = canvas.getContext("2d", { willReadFrequently: true });
		if (!ctx) throw new Error("decode");
		ctx.drawImage(decoded.source, 0, 0);
		const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
		const pixels = await tintInWorker(data, { accent, background });
		ctx.putImageData(
			new ImageData(new Uint8ClampedArray(pixels), canvas.width, canvas.height),
			0,
			0,
		);
		return await canvasBlob(canvas, "image/webp");
	} finally {
		decoded.close();
	}
}

const MOST_KEPT = 4;
const made = new Map<ColorThemeId, Promise<Blob>>();
/** The starting picture in the colour of a theme, made once. */
export function automaticPicture(palette: ColorThemeId): Promise<Blob> {
	let picture = made.get(palette);
	if (!picture) {
		picture = inColour(palette).catch((error: unknown) => {
			made.delete(palette);
			throw error;
		});
		made.set(palette, picture);
		if (made.size > MOST_KEPT) made.delete(made.keys().next().value!);
	}
	return picture;
}
