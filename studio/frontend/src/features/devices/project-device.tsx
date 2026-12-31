// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: a project whose files are on a device: where, whether it can be worked on, and what waits
// for the user.

import { type ReactNode, useState } from "react";
import { Alert02Icon, LaptopIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { useLocale, useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { type DeviceProject, decideDeletions, releaseProject, syncProject } from "./api";
import { useOwnFolders } from "./in-browser/state";
import { useDevices } from "./use-devices";

function useStateText(): (project: DeviceProject) => string {
  const t = useT();
  return (project) =>
    t(`devices.state.${project.state}`, {
      device: project.deviceName ?? "",
      count: project.heldDeletions ?? 0,
    });
}

/** The project's place in one line, under its name. */
export function ProjectDeviceChip({
  project,
  onOpen,
}: {
  project: DeviceProject;
  onOpen: () => void;
}) {
  const stateText = useStateText();
  const ready = project.state === "ready";
  return (
    <button
      type="button"
      onClick={onOpen}
      title={ready ? project.path : stateText(project)}
      data-testid="project-device-chip"
      data-device-state={project.state}
      className={cn(
        "inline-flex min-h-7 max-w-full min-w-0 items-center gap-1.5 rounded-full px-2.5 text-left text-ui-13 transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
        ready ? "text-muted-foreground hover:text-foreground" : "text-amber-600 dark:text-amber-400",
      )}
    >
      <HugeiconsIcon
        icon={ready ? LaptopIcon : Alert02Icon}
        strokeWidth={1.75}
        className="size-3.5 shrink-0"
      />
      {ready ? (
        <>
          <span className="shrink-0">{project.deviceName}</span>
          <span className="min-w-0 truncate font-mono text-ui-12">{project.path}</span>
        </>
      ) : (
        <span className="min-w-0">{stateText(project)}</span>
      )}
    </button>
  );
}

export function ProjectDeviceCard({ project }: { project: DeviceProject }) {
  const t = useT();
  const locale = useLocale();
  const stateText = useStateText();
  const { refresh } = useDevices();
  const [busy, setBusy] = useState(false);
  const [asking, setAsking] = useState<"move" | "force" | "delete" | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const ready = project.state === "ready";
  const reachable = ready || project.state === "held" || project.state === "noRoom";
  const here = useOwnFolders((own) => own.deviceId === project.deviceId);
  // Opened from this browser, which after a restart asks its user again.
  const shut = useOwnFolders((own) =>
    here && !reachable ? (own.roots.find((root) => !root.open && root.id === project.rootId) ?? null) : null,
  );
  const synced = project.syncedAt
    ? new Intl.DateTimeFormat(locale, { dateStyle: "short", timeStyle: "short" }).format(project.syncedAt)
    : "—";

  const act = async (action: () => Promise<ReactNode | void>) => {
    setBusy(true);
    setNote(null);
    try {
      const said = await action();
      if (typeof said === "string") setNote(said);
    } catch (error) {
      toast.error(t("devices.failed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setBusy(false);
      setAsking(null);
      void refresh();
    }
  };
  const count = project.heldDeletions ?? 0;
  const confirmations = {
    move: {
      title: t("devices.move.back"),
      text: t("devices.move.backText"),
      run: () => releaseProject(project.projectId).then(() => undefined),
    },
    force: {
      title: t("devices.move.force"),
      text: t("devices.move.forceText", { time: synced }),
      run: () => releaseProject(project.projectId, true).then(() => undefined),
    },
    delete: {
      title: t("devices.held.confirm", { count }),
      text: t("devices.held.confirmText", { count, device: project.deviceName ?? "" }),
      run: () => decideDeletions(project.projectId, count).then(() => undefined),
    },
  };
  const question = asking ? confirmations[asking] : null;

  return (
    <section className="min-w-0 space-y-2" aria-label={t("devices.place.title")}>
      <h3 className="text-ui-15 font-medium text-foreground">{t("devices.place.title")}</h3>
      <div
        data-testid="project-device-card"
        data-device-state={project.state}
        className={cn("rounded-xl border border-border p-3", !ready && "border-amber-500/60")}
      >
        <div className="flex min-w-0 items-start gap-2.5">
          <HugeiconsIcon
            icon={ready ? LaptopIcon : Alert02Icon}
            strokeWidth={1.75}
            className={cn("mt-0.5 size-4 shrink-0", ready ? "text-muted-foreground" : "text-amber-600 dark:text-amber-400")}
          />
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm font-medium">{project.deviceName ?? t("devices.place.device")}</p>
            <p className="font-mono text-ui-12 break-all text-muted-foreground">{project.path}</p>
            <p className={cn("mt-1 text-ui-12", ready ? "text-muted-foreground" : "text-amber-600 dark:text-amber-400")} role="status">
              {stateText(project)}
            </p>
            <p className="text-ui-12 text-muted-foreground">{t("devices.synced", { time: synced })}</p>
            {note ? <p className="mt-1 text-ui-12 break-words">{note}</p> : null}
          </div>
        </div>
        {shut ? <p className="mt-2 text-ui-12 text-muted-foreground">{t("devices.here.againText")}</p> : null}
        <div className="mt-2 flex flex-wrap justify-end gap-2">
          {shut ? (
            <Button
              type="button"
              size="sm"
              variant="primary"
              disabled={busy}
              onClick={() =>
                void act(async () => {
                  await (await import("./in-browser/agent")).reopenFolder(shut.id);
                })
              }
            >
              {t("devices.here.again")}
            </Button>
          ) : null}
          {project.state === "held" ? (
            <>
              <Button type="button" size="sm" variant="primary" disabled={busy} onClick={() => void act(() => decideDeletions(project.projectId, null).then(() => undefined))}>
                {t("devices.held.restore")}
              </Button>
              <Button type="button" size="sm" variant="outline" disabled={busy} onClick={() => setAsking("delete")}>
                {t("devices.held.confirm", { count })}
              </Button>
            </>
          ) : null}
          <Button type="button" size="sm" variant="ghost" disabled={busy} onClick={() => setAsking(reachable ? "move" : "force")}>
            {t(reachable ? "devices.move.back" : "devices.move.force")}
          </Button>
          {ready ? (
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={busy}
              onClick={() =>
                void act(async () => {
                  const { leftOut } = await syncProject(project.projectId);
                  return leftOut.length > 0
                    ? t("devices.leftOut", { files: leftOut.slice(0, 8).join(", ") })
                    : t("devices.same");
                })
              }
            >
              {t("devices.compare")}
            </Button>
          ) : null}
        </div>
      </div>
      <AlertDialog open={question !== null} onOpenChange={(open) => !open && !busy && setAsking(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{question?.title}</AlertDialogTitle>
            <AlertDialogDescription>{question?.text}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={busy}>{t("devices.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              disabled={busy}
              onClick={(event) => {
                event.preventDefault();
                if (question) void act(question.run);
              }}
            >
              {question?.title}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </section>
  );
}
