// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Same format only (a stale name must not pick a same-stem GGUF), stem before full name (`x.safetensors.safetensors`).
export function matchCatalogId(
  loras: { id: string; format: string }[],
  fileName: string,
): string | undefined {
  const match = /^(.*)\.(safetensors|gguf)$/i.exec(fileName);
  const ids = loras
    .filter((l) => !match || l.format === match[2].toLowerCase())
    .map((l) => l.id);
  const stem = match ? match[1] : fileName;
  return ids.find((id) => id === stem) ?? ids.find((id) => id === fileName);
}
