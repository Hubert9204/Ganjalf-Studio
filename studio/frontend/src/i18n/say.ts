// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { translate } from "./messages";
import { PHRASES } from "./phrases";

/** An English label of the interface in the reader's language; as it is when it has no translation. For labels of
 *  components that read the language already: they render again when it changes. */
export function say(text: string, values?: Record<string, string | number>): string {
  return Object.hasOwn(PHRASES, text) ? translate(PHRASES[text], values) : text;
}
