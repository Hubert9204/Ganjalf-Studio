// SPDX-License-Identifier: AGPL-3.0-only

import { useT } from "@/i18n";
import { useCallback } from "react";
import type { SayToolRow } from "./tool-arg-text";

/** The rows of the tools in the language in use. */
export function useToolRow(): SayToolRow {
  const t = useT();
  return useCallback((key, values) => t(`toolRows.${key}`, values), [t]);
}
