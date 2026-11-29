// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import {
  ArrowExpand01Icon,
  ArrowShrink01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef } from "react";
import { useBulkCollapseStore } from "../stores/bulk-collapse-store";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import {
  bulkModeSurvivesThreadChange,
  nextBulkMode,
} from "../utils/bulk-collapse";

/**
 * One control for every collapsible block of the chat on screen: thinking, tool calls and their
 * arguments and results, sources, code blocks and the other details. Expanded, it keeps what streams in
 * open; collapsed, it keeps it closed. A block can still be toggled by hand afterwards.
 * Not persisted: it is dropped when another chat is opened or the chat view goes away.
 */
export function BulkCollapseButton() {
  const mode = useBulkCollapseStore((state) => state.mode);
  const activeThreadId = useChatRuntimeStore((state) => state.activeThreadId);

  // A different chat starts from the stored settings. A new chat getting its first id is the same chat.
  const previousThreadId = useRef(activeThreadId);
  useEffect(() => {
    const previous = previousThreadId.current;
    previousThreadId.current = activeThreadId;
    if (!bulkModeSurvivesThreadChange(previous, activeThreadId)) {
      useBulkCollapseStore.getState().reset();
    }
  }, [activeThreadId]);
  useEffect(() => () => useBulkCollapseStore.getState().reset(), []);

  const expanded = mode === "expanded";
  const label = expanded ? "Collapse all" : "Expand all";
  const onPress = () => {
    const store = useBulkCollapseStore.getState();
    if (nextBulkMode(store.mode) === "expanded") {
      store.expandAll();
    } else {
      store.collapseAll();
    }
  };

  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          onClick={onPress}
          data-slot="bulk-collapse-button"
          className={cn(
            "flex size-[calc(30px*var(--ui-space-scale,1))] cursor-pointer items-center justify-center rounded-[10px] transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
            expanded
              ? "bg-wash-10 text-foreground hover:bg-wash-15"
              : "text-nav-fg hover:bg-nav-surface-hover hover:text-black dark:hover:text-white",
          )}
          aria-label={label}
        >
          <HugeiconsIcon
            icon={expanded ? ArrowShrink01Icon : ArrowExpand01Icon}
            strokeWidth={1.75}
            className="size-icon"
          />
        </button>
      </TooltipTrigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}
