// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { translate } from "@/i18n/messages";

/** "2m 4s left", as the Hub writes it, in the language of the interface. */
export function timeLeft(eta: string): string {
  return eta.endsWith(" left")
    ? translate("generationStats.timeLeft", { eta: eta.slice(0, -" left".length) })
    : eta;
}

export interface MediaGeneratePhaseProgress {
  // enhance (FLUX.3 prompt upsampler) | encode | denoise | decode | export (video); absent or null (sd.cpp) reads as
  // denoise.
  phase?: string | null;
  step: number;
  total: number;
  eta_seconds?: number | null;
}

export function generatePhaseLabel(
  p: MediaGeneratePhaseProgress,
  opts: { hasAudio?: boolean; formatEta?: (seconds: number) => string } = {},
): string {
  if (p.phase === "enhance") return translate("mediaPages.enhancing");
  if (p.phase === "encode") return translate("mediaPages.readingPrompt");
  if (p.phase === "decode")
    return translate(opts.hasAudio ? "mediaPages.decodingAudio" : "mediaPages.decoding");
  if (p.phase === "export") return translate("mediaPages.encodingVideo");
  const base = translate("mediaPages.drawing");
  // Step 0 is still running (compile warmup included), so no 0/N is shown.
  if (p.step <= 0 || p.total <= 0) return base;
  const fmt = opts.formatEta ?? ((seconds: number) => `${Math.max(0, Math.round(seconds))}s`);
  const eta = p.eta_seconds != null ? timeLeft(fmt(p.eta_seconds)) : "";
  // Bullet separator matches ModelLoadDescription's line split; one line truncated in the 18rem card.
  return `${base} \u2022 ${translate("mediaPages.stepOf", { step: p.step, total: p.total })}${eta ? ` · ~${eta}` : ""}`;
}

export function sameGenerateProgress(
  a: { step: number; eta_seconds?: number | null; phase?: string | null; preview_seq?: number },
  b: { step: number; eta_seconds?: number | null; phase?: string | null; preview_seq?: number },
): boolean {
  return (
    a.step === b.step &&
    a.eta_seconds === b.eta_seconds &&
    a.phase === b.phase &&
    (a.preview_seq ?? 0) === (b.preview_seq ?? 0)
  );
}
