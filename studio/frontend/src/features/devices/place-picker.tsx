// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: a device and a folder on it. Only what the device allows can be opened.

import { useEffect, useState } from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { Folder02Icon } from "@/lib/folder-icons";
import { type DevicePlace, listDeviceFolders } from "./api";
import { useOwnFolders } from "./in-browser/state";
import { OwnFolderChoice } from "./own-folder";
import { useDevices } from "./use-devices";

export interface ChosenPlace extends DevicePlace {
  /** For the screen: the device's own path. */
  path: string;
}

interface Opened {
  rootId: string;
  folder: string;
}

const ROW =
  "flex w-full min-w-0 items-center gap-2 px-3 py-2 text-left text-ui-13 hover:bg-muted focus-visible:bg-muted focus-visible:outline-none";

export function DevicePlacePicker({
  value,
  onChange,
  onAddDevice,
  disabled = false,
}: {
  value: ChosenPlace | null;
  onChange: (place: ChosenPlace | null) => void;
  onAddDevice: () => void;
  disabled?: boolean;
}) {
  const t = useT();
  const { data } = useDevices();
  // This browser's folders are opened with the button: here are the other devices, and what was chosen.
  const ownId = useOwnFolders((own) => own.deviceId);
  const online = data?.devices.filter((device) => device.online && device.id !== ownId) ?? [];
  const [wanted, setWanted] = useState<string | null>(null);
  const device = online.find((item) => item.id === wanted) ?? online[0] ?? null;
  const [at, setAt] = useState<Opened | null>(null);
  const root = device?.roots.find((item) => item.id === at?.rootId) ?? device?.roots[0] ?? null;
  const folder = root && at?.rootId === root.id ? at.folder : "";
  const key = device && root ? `${device.id}\n${root.id}\n${folder}` : null;
  const [listed, setListed] = useState<{ key: string; folders: string[]; error: string | null } | null>(null);
  const [name, setName] = useState("");

  const deviceId = device?.id;
  const rootId = root?.id;
  useEffect(() => {
    if (!key || !deviceId || !rootId) return;
    let left = false;
    listDeviceFolders(deviceId, rootId, folder).then(
      (folders) => !left && setListed({ key, folders, error: null }),
      (reason: unknown) =>
        !left &&
        setListed({ key, folders: [], error: reason instanceof Error ? reason.message : String(reason) }),
    );
    return () => {
      left = true;
    };
  }, [key, deviceId, rootId, folder]);

  if (!data) return <Spinner className="size-4" />;
  const chosen = value ? (
    <div className="flex min-w-0 items-center gap-2 rounded-lg border border-border px-3 py-2">
      <HugeiconsIcon icon={Folder02Icon} strokeWidth={1.75} className="size-4 shrink-0" />
      <span className="min-w-0 flex-1 truncate font-mono text-ui-12" title={value.path}>
        {value.path}
      </span>
      <Button type="button" size="sm" variant="ghost" disabled={disabled} onClick={() => onChange(null)}>
        {t("devices.place.change")}
      </Button>
    </div>
  ) : null;
  if (value && value.deviceId === ownId) return chosen;
  const own = value ? null : <OwnFolderChoice onChange={onChange} disabled={disabled} />;
  if (!device || !root) {
    return (
      <div className="space-y-2 text-ui-13 text-muted-foreground">
        {own}
        <p>{t(device ? "devices.noFolders" : data.devices.length > 0 ? "devices.place.noneOnline" : "devices.emptyText")}</p>
        {device ? null : (
          <Button type="button" size="sm" variant="outline" onClick={onAddDevice}>
            {t("devices.add.title")}
          </Button>
        )}
      </div>
    );
  }

  const separator = root.path.includes("\\") ? "\\" : "/";
  const pathOf = (...parts: string[]) =>
    [root.path.replace(/[\\/]+$/, ""), ...parts.flatMap((part) => part.split("/")).filter(Boolean)].join(separator);
  const current = listed?.key === key ? listed : null;
  const open = (next: Opened) => {
    setAt(next);
    onChange(null);
  };
  const typed = name.trim();
  const choose = (create?: string) =>
    onChange({
      deviceId: device.id,
      rootId: root.id,
      folder,
      ...(create ? { create } : {}),
      path: create ? pathOf(folder, create) : pathOf(folder),
    });

  return (
    <fieldset disabled={disabled} className="min-w-0 space-y-2">
      {own}
      <div className="flex flex-wrap gap-2">
        <Select
          value={device.id}
          disabled={disabled}
          onValueChange={(id) => {
            setWanted(id);
            setAt(null);
            onChange(null);
          }}
        >
          <SelectTrigger size="sm" aria-label={t("devices.place.device")}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {online.map((item) => (
              <SelectItem key={item.id} value={item.id}>
                {item.name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        {device.roots.length > 1 ? (
          <Select value={root.id} disabled={disabled} onValueChange={(id) => open({ rootId: id, folder: "" })}>
            <SelectTrigger size="sm" aria-label={t("devices.allowed")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {device.roots.map((item) => (
                <SelectItem key={item.id} value={item.id}>
                  {item.path}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        ) : null}
      </div>
      {chosen ?? (
        <div className="overflow-hidden rounded-lg border border-border">
          <div className="flex min-w-0 items-center gap-2 border-b border-border px-3 py-2">
            <span className="min-w-0 flex-1 truncate font-mono text-ui-12" title={pathOf(folder)}>
              {pathOf(folder)}
            </span>
            <Button type="button" size="sm" variant="outline" onClick={() => choose()}>
              {t("devices.place.use")}
            </Button>
          </div>
          <ul className="max-h-40 overflow-y-auto" aria-busy={current === null}>
            {folder ? (
              <li>
                <button
                  type="button"
                  className={ROW}
                  onClick={() =>
                    open({ rootId: root.id, folder: folder.split("/").slice(0, -1).join("/") })
                  }
                >
                  ..
                </button>
              </li>
            ) : null}
            {current?.folders.map((item) => (
              <li key={item}>
                <button
                  type="button"
                  className={ROW}
                  onClick={() => open({ rootId: root.id, folder: folder ? `${folder}/${item}` : item })}
                >
                  <HugeiconsIcon
                    icon={Folder02Icon}
                    strokeWidth={1.75}
                    className="size-4 shrink-0 text-muted-foreground"
                  />
                  <span className="truncate">{item}</span>
                </button>
              </li>
            ))}
          </ul>
          {current?.error ? (
            <p role="alert" className="px-3 py-2 text-ui-12 text-destructive">
              {current.error}
            </p>
          ) : null}
          <div className="flex min-w-0 items-center gap-2 border-t border-border px-3 py-2">
            <Input
              value={name}
              maxLength={120}
              className="h-8 min-w-0 flex-1"
              placeholder={t("devices.place.newFolder")}
              aria-label={t("devices.place.newFolder")}
              onChange={(event) => setName(event.target.value)}
              onKeyDown={(event) => {
                if (event.key !== "Enter") return;
                event.preventDefault();
                if (typed) choose(typed);
              }}
            />
            <Button type="button" size="sm" variant="outline" disabled={!typed} onClick={() => choose(typed)}>
              {t("devices.place.create")}
            </Button>
          </div>
        </div>
      )}
    </fieldset>
  );
}
