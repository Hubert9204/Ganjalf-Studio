// SPDX-License-Identifier: AGPL-3.0-only

import { Button } from "@/components/ui/button";
import {
  FOLDER_CARD_CLASS,
  FOLDER_ROW_CLASS,
} from "@/features/rag/components/linked-folders-manager";
import { useT } from "@/i18n";
import { FolderAddIcon } from "@/lib/folder-icons";
import { cn } from "@/lib/utils";
import type { WorkingFolder } from "@/lib/working-folder-files";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { pickWorkingFolder } from "../utils/copy-folder";

/** Ganjalf: for a new project, a folder of the device the page is on, whose content becomes the project's. */
export function FolderToCopy({
  value,
  onChange,
  disabled,
}: {
  value: WorkingFolder | null;
  onChange: (folder: WorkingFolder | null) => void;
  disabled?: boolean;
}) {
  const t = useT();
  const icon = (
    <HugeiconsIcon
      icon={FolderAddIcon}
      strokeWidth={1.75}
      className="size-4 shrink-0 text-muted-foreground"
    />
  );
  return (
    <div className="min-w-0 space-y-1.5">
      <div className={FOLDER_CARD_CLASS}>
        {value ? (
          <div className={FOLDER_ROW_CLASS}>
            {icon}
            <span className="min-w-0 flex-1 truncate text-sm" title={value.name}>
              {t("chatUi.folderChosen", { name: value.name, count: value.files.length })}
            </span>
            <Button
              type="button"
              size="icon-sm"
              variant="ghost"
              className="shrink-0 rounded-full"
              disabled={disabled}
              aria-label={t("devices.remove")}
              title={t("devices.remove")}
              onClick={() => onChange(null)}
            >
              <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" />
            </Button>
          </div>
        ) : (
          <button
            type="button"
            disabled={disabled}
            onClick={() => pickWorkingFolder(false, onChange)}
            className={cn(
              FOLDER_ROW_CLASS,
              "w-full cursor-pointer py-3 text-left text-sm transition-colors hover:bg-muted/60 disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:bg-transparent",
            )}
          >
            {icon}
            <span>{t("chatUi.uploadFolder")}</span>
          </button>
        )}
      </div>
      <p className="px-1 text-ui-11 text-muted-foreground">{t("chatUi.uploadFolderHint")}</p>
    </div>
  );
}
