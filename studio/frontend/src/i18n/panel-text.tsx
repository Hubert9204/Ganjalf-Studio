// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback } from "react";
import { useT } from "./index";
import type { TranslationKey } from "./messages";

/** The labels of the run settings, by their English text. The panel names, sorts and remembers its rows by that
 *  text, so it stays the identity and only what is shown changes. A text with no entry is shown as it is: names
 *  of llama.cpp options (KV cache, batch size, mmap) are the same in every language. */
const KEYS: Record<string, TranslationKey> = {
  Model: "runSettings.model",
  "Estimated Memory Usage": "runSettings.memoryEstimate",
  Total: "runSettings.total",
  "Expert layers on the CPU are not reflected here. GPU usage may be lower.": "runSettings.expertNote",
  Context: "runSettings.context",
  "Advanced settings": "runSettings.advanced",
  Memory: "runSettings.memory",
  Speed: "runSettings.speed",
  Output: "runSettings.output",
  "GPU Memory": "runSettings.gpuMemory",
  Default: "runSettings.byDefault",
  Manual: "runSettings.manual",
  "VRAM Budget": "runSettings.vramBudget",
  "Below default: may run slower.": "runSettings.belowDefault",
  "Reset to the server default": "runSettings.serverDefault",
  Vision: "runSettings.vision",
  "Speculative Decoding": "runSettings.speculative",
  "Reasoning Budget": "runSettings.thinkBudget",
  "Reasoning Budget Message": "runSettings.thinkMessage",
  "Chat Template": "runSettings.chatTemplate",
  Edit: "runSettings.edit",
  "Extra Arguments": "runSettings.extraArguments",
  "Always load": "runSettings.alwaysLoad",
  "Saved for this model": "runSettings.savedForModel",
  "Unsaved changes": "runSettings.unsaved",
  "Reload model": "runSettings.reload",
  "Load model": "runSettings.load",
  Save: "runSettings.save",
  "Reset all": "runSettings.resetAll",
  Preset: "runSettings.preset",
  Delete: "runSettings.delete",
  "System Prompt": "runSettings.systemPrompt",
  Sampling: "runSettings.sampling",
  Temperature: "runSettings.temperature",
  "Repetition Penalty": "runSettings.repetition",
  "Presence Penalty": "runSettings.presence",
  "Max Tokens": "runSettings.maxTokens",
  "Thinking Budget": "runSettings.thinkingLimit",
  Seed: "runSettings.seed",
  "Remember for this model": "runSettings.remember",
  "Save settings": "runSettings.saveSettings",
  Reset: "runSettings.reset",
  Tools: "runSettings.tools",
  Retrieval: "runSettings.retrieval",
  Information: "runSettings.information",
  License: "runSettings.license",
  Parameters: "runSettings.parameters",
  Task: "runSettings.task",
  Created: "runSettings.created",
  Updated: "runSettings.updated",
  "Max Tool Calls Per Message": "runSettings.maxToolCalls",
  "Max Tool Call Duration": "runSettings.maxToolTime",
  // What a model says of itself while it loads.
  "Saving chat context…": "modelLoad.saving",
  "Saving the chat model's context so it can resume after this load.": "modelLoad.savingNote",
  "Downloading model requirements…": "modelLoad.requirements",
  "Downloading the files required to load this model.": "modelLoad.requirementsNote",
  Downloading: "modelLoad.downloading",
  "Downloading model…": "modelLoad.downloadingModel",
  "Loading to GPU…": "modelLoad.gpu",
  "Starting model…": "modelLoad.starting",
  Starting: "modelLoad.startingShort",
  "Loading the model.": "modelLoad.loadingNote",
  "Loading the model. This may include downloading its base model.": "modelLoad.videoNote",
  "Waiting for the graphics card…": "modelLoad.waiting",
  "It is busy with other work. This model loads by itself as soon as it is free.": "modelLoad.waitingNote",
  "Cancel load": "modelLoad.cancelLoad",
};

export function usePanelText(): (text: string) => string {
  const t = useT();
  return useCallback(
    (text: string) => {
      if (Object.hasOwn(KEYS, text)) return t(KEYS[text]);
      // The short form of "Loading to GPU…".
      const going = `${text}…`;
      return Object.hasOwn(KEYS, going) ? t(KEYS[going]).replace(/…$/, "") : text;
    },
    [t],
  );
}

export function PanelText({ children }: { children: string }) {
  return usePanelText()(children);
}
