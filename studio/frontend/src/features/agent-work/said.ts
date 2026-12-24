// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the backend writes its own plans, steps and jobs in English, for the models that read them
// too. Here they are said in the language of the app; what the user or a model wrote stays as it is.

import type { useT } from "@/i18n";

type Translate = ReturnType<typeof useT>;

const GOALS = {
  "The film's pictures, cuts and voice-over": "agentWork.said.filmWork",
  "Pictures for the storyboard's scenes": "agentWork.said.filmWork",
  "Where each video scene starts": "agentWork.said.filmWork",
  "Where the subject is in each picture": "agentWork.said.filmWork",
  "The voice-over lines": "agentWork.said.filmWork",
  "Is it the film the user asked for?": "agentWork.said.filmRequest",
  "Evidence review of the exported film": "agentWork.said.filmLook",
  "Is it the game the user asked for?": "agentWork.said.gameRequest",
  "What does this picture show?": "agentWork.said.gamePicture",
} as const;

const JOB = /^(image|video|voice|music) for (.+)$/s;
const WAITING = /^waiting for the GPU: (.+)$/s;
const FIXES = /^Fixes from quality control, round (\d+)$/;

/** A plan's goal, when Ganjalf wrote it. */
export function saidGoal(text: string, t: Translate): string {
  const key = Object.hasOwn(GOALS, text) ? GOALS[text as keyof typeof GOALS] : undefined;
  if (key) return t(key);
  const round = FIXES.exec(text)?.[1];
  return round ? t("agentWork.said.filmFixes", { round }) : text;
}

/** A job of the GPU's queue: "image for Dolce Nina". */
export function saidJob(label: string, t: Translate): string {
  const found = JOB.exec(label);
  return found
    ? t(`agentWork.said.${found[1] as "image" | "video" | "voice" | "music"}`, { title: found[2] })
    : label;
}

export function waitsForGpu(step: string | null): boolean {
  return step !== null && WAITING.test(step);
}

/** What an agent is doing now. */
export function saidStep(step: string | null, t: Translate): string | null {
  if (step === "thinking") return t("agentWork.said.thinking");
  const job = step === null ? undefined : WAITING.exec(step)?.[1];
  return job ? t("agentWork.said.waitingGpu", { job: saidJob(job, t) }) : step;
}
