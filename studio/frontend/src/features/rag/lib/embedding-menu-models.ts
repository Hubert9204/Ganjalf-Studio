// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Ganjalf: the default is trained on English alone, so a question in Italian does not find English notes,
 *  nor the other way round. This one is, and needs no prefix on questions or passages. MIT licence. */
export const MULTILINGUAL_EMBEDDING_MODEL = "gpustack/bge-m3-GGUF";

/** Current, default, the multilingual one, then pinned models, each once. */
export function embeddingMenuModels(
  current: string,
  defaultModel: string,
  pinned: readonly string[],
): string[] {
  const models: string[] = [];
  for (const model of [current, defaultModel, MULTILINGUAL_EMBEDDING_MODEL, ...pinned]) {
    const id = model.trim();
    if (id && !models.includes(id)) models.push(id);
  }
  return models;
}
