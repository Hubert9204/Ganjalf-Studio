// SPDX-License-Identifier: AGPL-3.0-only

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Spinner } from "@/components/ui/spinner";
import { useProjectFolderAccess } from "@/features/chat/hooks/use-project-folder-access";
import { useT } from "@/i18n";
import { Folder02Icon } from "@/lib/folder-icons";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { HugeiconsIcon } from "@hugeicons/react";
import { Suspense, lazy, useCallback, useEffect, useState } from "react";
import {
  type AccountFolder,
  type StudioAccount,
  fetchAccountFolders,
  grantAccountFolder,
  takeBackAccountFolder,
} from "../api/accounts";

const FolderBrowser = lazy(() =>
  import(
    "@/features/model-picker/components/model-selector/folder-browser"
  ).then((module) => ({ default: module.FolderBrowser })),
);

/** Folders of this computer the owner gives an account to read, each as a knowledge base of its own. */
export function AccountFoldersDialog({
  account,
  onClose,
}: { account: StudioAccount; onClose: () => void }) {
  const t = useT();
  const id = account.account_id;
  const canBrowse = useProjectFolderAccess(true).serverPath;
  const [folders, setFolders] = useState<AccountFolder[] | null>(null);
  const [browsing, setBrowsing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => setFolders(await fetchAccountFolders(id)), [id]);
  const run = useCallback(
    async (action: () => Promise<unknown>) => {
      setBusy(true);
      setError(null);
      try {
        await action();
        await load();
      } catch (reason) {
        setError(reason instanceof Error ? reason.message : t("settings.accounts.failed"));
      } finally {
        setBusy(false);
      }
    },
    [load, t],
  );

  useEffect(() => {
    void run(async () => undefined);
    // Indexing goes on after the dialog opens: the count follows it.
    const timer = setInterval(() => void load().catch(() => undefined), 5000);
    return () => clearInterval(timer);
  }, [run, load]);

  return (
    <Dialog open={true} onOpenChange={(open) => !open && !busy && onClose()}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>
            {t("settings.accounts.foldersTitle", { username: account.username })}
          </DialogTitle>
          <DialogDescription>{t("settings.accounts.foldersDescription")}</DialogDescription>
        </DialogHeader>
        <ul className="flex flex-col gap-2">
          {folders?.map((folder) => (
            <li key={folder.id} className="flex items-center gap-3 rounded-xl border px-3 py-2">
              <HugeiconsIcon
                icon={Folder02Icon}
                strokeWidth={1.75}
                className="size-4 shrink-0 text-muted-foreground"
              />
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm">{folder.name}</p>
                <p className="truncate text-ui-12 text-muted-foreground" title={folder.path}>
                  {folder.error ??
                    t("settings.accounts.foldersCount", { count: folder.documentCount })}
                  {" · "}
                  {folder.path}
                </p>
              </div>
              {folder.status === "syncing" && <Spinner label={t("common.loading")} />}
              <Button
                variant="ghost"
                size="icon-sm"
                disabled={busy}
                aria-label={t("settings.accounts.foldersRemove", { name: folder.name })}
                title={t("settings.accounts.foldersRemove", { name: folder.name })}
                onClick={() => void run(() => takeBackAccountFolder(id, folder.id))}
              >
                <HugeiconsIcon icon={TrashIcon} className="size-4" aria-hidden="true" />
              </Button>
            </li>
          ))}
          {folders?.length === 0 && (
            <li className="text-sm text-muted-foreground">{t("settings.accounts.foldersNone")}</li>
          )}
        </ul>
        {error && (
          <p role="alert" className="text-sm text-destructive">
            {error}
          </p>
        )}
        {!canBrowse && (
          <p className="text-ui-12 text-muted-foreground">{t("settings.accounts.foldersRemote")}</p>
        )}
        <DialogFooter>
          <Button disabled={!canBrowse || busy} onClick={() => setBrowsing(true)}>
            {busy && <Spinner label={t("common.loading")} />}
            {t("settings.accounts.foldersAdd")}
          </Button>
        </DialogFooter>
        {browsing && (
          <Suspense fallback={null}>
            <FolderBrowser
              open={true}
              onOpenChange={setBrowsing}
              onSelect={(path) => void run(() => grantAccountFolder(id, path))}
              title={t("settings.accounts.foldersAdd")}
              description={t("settings.accounts.foldersDescription")}
              confirmLabel={t("settings.accounts.foldersAdd")}
              showModelHints={false}
            />
          </Suspense>
        )}
      </DialogContent>
    </Dialog>
  );
}
