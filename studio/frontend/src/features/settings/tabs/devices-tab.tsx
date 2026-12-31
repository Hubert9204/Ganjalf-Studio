// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: the computers whose files agents may work on from here.

import { useState } from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import { LaptopIcon, PlusSignIcon } from "@hugeicons/core-free-icons";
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
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import {
  AddDeviceDialog,
  type Device,
  type DeviceProject,
  removeDevice,
  renameDevice,
  useDevices,
  useOwnFolders,
} from "@/features/devices";
import { useLocale, useT } from "@/i18n";
import { apiUrl } from "@/lib/api-base";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { loadLanAccess } from "../api/lan-access";

/** Home routers give 192.168 addresses; the others are often of virtual networks on the computer. */
async function networkAddress(): Promise<string | null> {
  const { urls } = await loadLanAccess();
  return urls.find((url) => url.includes("//192.168.")) ?? urls[0] ?? null;
}

function DeviceCard({
  device,
  projects,
  busy,
  act,
  onRemove,
}: {
  device: Device;
  projects: DeviceProject[];
  busy: boolean;
  act: (action: () => Promise<unknown>) => Promise<void>;
  onRemove: () => void;
}) {
  const t = useT();
  const locale = useLocale();
  const [name, setName] = useState<string | null>(null);
  const own = useOwnFolders((folders) => folders.deviceId === device.id);
  const seen = device.lastSeenAt
    ? new Intl.DateTimeFormat(locale, { dateStyle: "short", timeStyle: "short" }).format(device.lastSeenAt)
    : "—";
  return (
    <li className="rounded-xl border border-border p-4" data-testid="device" data-online={device.online}>
      <div className="flex min-w-0 items-start gap-3">
        <HugeiconsIcon icon={LaptopIcon} strokeWidth={1.75} className="mt-0.5 size-5 shrink-0 text-muted-foreground" />
        <div className="min-w-0 flex-1 space-y-1 text-xs text-muted-foreground">
          {name === null ? (
            <p className="truncate text-sm font-medium text-foreground">{device.name}</p>
          ) : (
            <form
              className="flex gap-2"
              onSubmit={(event) => {
                event.preventDefault();
                void act(() => renameDevice(device.id, name)).then(() => setName(null));
              }}
            >
              <Input
                autoFocus={true}
                value={name}
                maxLength={60}
                aria-label={t("devices.rename")}
                className="h-8 min-w-0 flex-1"
                onChange={(event) => setName(event.target.value)}
              />
              <Button type="submit" size="sm" variant="primary" disabled={busy || !name.trim()}>
                {t("devices.save")}
              </Button>
            </form>
          )}
          <p className="flex items-center gap-1.5">
            <span className={cn("size-2 rounded-full", device.online ? "bg-emerald-500" : "bg-muted-foreground/50")} />
            {device.online ? t("devices.online") : t("devices.offline", { time: seen })}
            {device.platform ? ` · ${device.platform}` : ""}
          </p>
          {device.outdated ? (
            <p role="alert" className="text-foreground" data-testid="device-outdated">
              {t("devices.state.outdated")}{" "}
              <a className="underline" href={apiUrl("/api/devices/ganjalf-device.py")} download="ganjalf-device.py">
                ganjalf-device.py
              </a>
            </p>
          ) : null}
          {device.online ? (
            <div>
              <p>{device.roots.length > 0 ? t("devices.allowed") : t("devices.noFolders")}</p>
              <ul className="font-mono text-foreground">
                {device.roots.map((root) => (
                  <li key={root.id} className="flex items-center gap-2 break-all">
                    {root.path}
                    {own ? (
                      <Button
                        size="xs"
                        variant="ghost"
                        className="font-sans"
                        disabled={busy}
                        onClick={() =>
                          void act(async () => (await import("@/features/devices/in-browser/agent")).closeFolder(root.id))
                        }
                      >
                        {t("devices.here.forget")}
                      </Button>
                    ) : null}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
          {projects.length > 0 ? (
            <div>
              <p>{t("devices.projects")}</p>
              <ul className="font-mono text-foreground">
                {projects.map((project) => (
                  <li key={project.projectId} className="break-all">
                    {project.path}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </div>
      </div>
      <div className="mt-2 flex justify-end gap-2">
        <Button size="sm" variant="ghost" disabled={busy} onClick={() => setName(name === null ? device.name : null)}>
          {t(name === null ? "devices.rename" : "devices.cancel")}
        </Button>
        <Button size="sm" variant="ghost" className="text-destructive" disabled={busy} onClick={onRemove}>
          {t("devices.remove")}
        </Button>
      </div>
    </li>
  );
}

export function DevicesTab() {
  const t = useT();
  const { data, error, refresh } = useDevices();
  const [adding, setAdding] = useState(false);
  const [removing, setRemoving] = useState<Device | null>(null);
  const [busy, setBusy] = useState(false);

  async function act(action: () => Promise<unknown>) {
    setBusy(true);
    try {
      await action();
    } catch (reason) {
      toast.error(t("devices.failed"), {
        description: reason instanceof Error ? reason.message : undefined,
      });
    } finally {
      setBusy(false);
      await refresh();
    }
  }

  return (
    <div className="settings-page">
      <header className="flex min-w-0 flex-col gap-1 pr-6">
        <h1 className="text-xl font-semibold font-heading" data-settings-label={t("devices.title")}>
          {t("devices.title")}
        </h1>
        <p className="text-xs text-muted-foreground" data-settings-label={t("devices.description")}>
          {t("devices.description")}
        </p>
      </header>
      <div>
        <Button variant="dark" size="sm" data-settings-label={t("devices.add.title")} onClick={() => setAdding(true)}>
          <HugeiconsIcon icon={PlusSignIcon} className="size-3.5" aria-hidden="true" />
          {t("devices.add.title")}
        </Button>
      </div>
      {error ? (
        <p role="alert" className="text-xs break-words text-destructive">
          {error}
        </p>
      ) : null}
      {data === null ? (
        error ? null : <Spinner />
      ) : data.devices.length === 0 ? (
        <p className="text-sm text-muted-foreground">{t("devices.emptyText")}</p>
      ) : (
        <ul className="space-y-3">
          {data.devices.map((device) => (
            <DeviceCard
              key={device.id}
              device={device}
              projects={data.projects.filter((project) => project.deviceId === device.id)}
              busy={busy}
              act={act}
              onRemove={() => setRemoving(device)}
            />
          ))}
        </ul>
      )}
      {adding ? <AddDeviceDialog onClose={() => setAdding(false)} loadNetworkAddress={networkAddress} /> : null}
      <AlertDialog open={removing !== null} onOpenChange={(open) => !open && !busy && setRemoving(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t("devices.removeTitle", { name: removing?.name ?? "" })}</AlertDialogTitle>
            <AlertDialogDescription>{t("devices.removeText")}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={busy}>{t("devices.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              disabled={busy}
              onClick={(event) => {
                event.preventDefault();
                if (removing) void act(() => removeDevice(removing.id)).then(() => setRemoving(null));
              }}
            >
              {t("devices.remove")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
