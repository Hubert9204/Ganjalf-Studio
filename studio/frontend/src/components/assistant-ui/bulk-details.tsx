// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import type { ComponentProps, ReactNode } from "react";
// eslint-disable-next-line no-restricted-imports -- leaf import, like the stores tool-group.tsx reads
import { useBulkOpen } from "@/features/chat/stores/bulk-collapse-store";

/**
 * A native <details> that follows the chat header's Expand all / Collapse all.
 * It starts closed (or where the command already put it), and a toggle by hand sticks until the
 * next press. The element, its classes and its `data-slot` are the caller's, unchanged.
 */
export function BulkDetails({
  summary,
  summaryClassName,
  children,
  ...props
}: Omit<ComponentProps<"details">, "open" | "onToggle"> & {
  summary: ReactNode;
  summaryClassName?: string;
}) {
  const [open, setOpen] = useBulkOpen(false);
  return (
    <details
      {...props}
      open={open}
      // The browser flips `open` itself on a click; this keeps the state in step with it.
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <summary className={summaryClassName}>{summary}</summary>
      {children}
    </details>
  );
}
