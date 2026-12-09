// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: what a view shows while it loads, when that fails and when there is nothing yet.

import { CheckListIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { type TranslationKey, useT } from "@/i18n";
import type { Live } from "./live";

/** Loading, a failure with nothing to show, an empty list, or the content. */
export function Loaded<T>({
  live,
  empty,
  children,
}: {
  live: Live<T>;
  empty?: { when: (data: T) => boolean; title: TranslationKey; text: TranslationKey };
  children: (data: T) => ReactNode;
}) {
  const t = useT();
  if (live.data === null) {
    if (live.error === null) {
      return (
        <div className="space-y-3" aria-busy="true">
          <Skeleton className="h-14 rounded-xl" />
          <Skeleton className="h-14 rounded-xl" />
          <Skeleton className="h-14 rounded-xl" />
        </div>
      );
    }
    return (
      <div className="mt-12 flex flex-col items-center gap-3 text-center">
        <p className="text-sm text-muted-foreground">{t("agentWork.loadFailed")}</p>
        <p className="max-w-md text-ui-13 text-muted-foreground">{live.error}</p>
        <Button variant="outline" onClick={() => void live.refresh()}>
          {t("agentWork.retry")}
        </Button>
      </div>
    );
  }
  if (empty?.when(live.data)) {
    return (
      <div className="mt-12 flex flex-col items-center gap-2 text-center">
        <span className="mb-2 flex size-12 items-center justify-center rounded-2xl bg-muted text-foreground/70">
          <HugeiconsIcon icon={CheckListIcon} strokeWidth={1.75} className="size-6" />
        </span>
        <p className="text-ui-15 font-semibold">{t(empty.title)}</p>
        <p className="max-w-md text-sm text-muted-foreground">{t(empty.text)}</p>
      </div>
    );
  }
  return (
    <>
      {live.error ? (
        <p role="status" className="mb-3 text-ui-12 text-destructive">
          {t("agentWork.stale")}
        </p>
      ) : null}
      {children(live.data)}
    </>
  );
}
