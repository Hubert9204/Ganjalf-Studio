// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: a "show more" line; what it hides is only built when opened.

import { type ReactNode, useState } from "react";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";

export function Disclosure({
  label,
  children,
  defaultOpen = false,
  className,
}: {
  label: ReactNode;
  children: ReactNode;
  defaultOpen?: boolean;
  className?: string;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className={className}>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="flex max-w-full cursor-pointer items-center gap-1 rounded-md text-left text-ui-12 font-medium text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      >
        <HugeiconsIcon
          icon={ChevronDownStandardIcon}
          aria-hidden="true"
          className={cn("size-3.5 shrink-0 transition-transform", !open && "-rotate-90 rtl:rotate-90")}
        />
        <span className="min-w-0 truncate">{label}</span>
      </button>
      {open ? <div className="mt-2">{children}</div> : null}
    </div>
  );
}

/** Text an agent or a command wrote, as it is. */
export function TextBlock({ children, mono = false }: { children: string; mono?: boolean }) {
  return (
    <div
      // Its own scroll area: reachable by keyboard.
      tabIndex={0}
      role="group"
      className={cn(
        "max-h-80 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-muted/60 p-3 text-ui-12 leading-relaxed focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
        mono && "font-mono text-ui-11",
      )}
    >
      {children}
    </div>
  );
}
