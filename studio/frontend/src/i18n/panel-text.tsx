// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback } from "react";
import { useT } from "./index";
import { PHRASES } from "./phrases";

export function usePanelText(): (
  text: string,
  values?: Record<string, string | number>,
) => string {
  const t = useT();
  return useCallback(
    (text: string, values?: Record<string, string | number>) => {
      if (Object.hasOwn(PHRASES, text)) return t(PHRASES[text], values);
      // The short form of "Loading to GPU…".
      const going = `${text}…`;
      return Object.hasOwn(PHRASES, going)
        ? t(PHRASES[going]).replace(/…$/, "")
        : text;
    },
    [t],
  );
}

export function PanelText({ children }: { children: string }) {
  return usePanelText()(children);
}
