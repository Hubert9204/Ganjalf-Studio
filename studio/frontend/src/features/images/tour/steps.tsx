// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TourStep } from "@/features/tour";

export function buildImagesTourSteps(): TourStep[] {
  return [
    {
      id: "model",
      target: "images-model",
      title: "Pick a model",
      body: (
        <>
          Image models you have downloaded, plus anything on Hugging Face. The
          model decides which controls appear below, such as LoRAs and
          ControlNet.
        </>
      ),
    },
    {
      id: "settings",
      target: "images-settings",
      title: "Settings",
      body: (
        <>
          Prompt, aspect ratio, steps, guidance, batch size and seed. Save a
          setup as a preset, and reuse a seed to repeat a result exactly.
        </>
      ),
    },
    {
      id: "preview",
      target: "images-preview",
      title: "Results",
      body: (
        <>
          The selected image fills this pane and everything you make lines up
          below. Save it here, or send it into another workflow like upscale.
        </>
      ),
    },
  ];
}
