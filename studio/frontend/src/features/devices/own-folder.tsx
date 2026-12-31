// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: a folder of the computer this page is open on, chosen in the system's own window. It stays where it is.

import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { type Device, getDevices } from "./api";
import { folderSupport, pickFolder } from "./in-browser/support";
import type { ChosenPlace } from "./place-picker";
import { useDevices } from "./use-devices";

const agent = () => import("./in-browser/agent");

/** Until the server has heard from this page; it takes a moment. */
async function untilThere(deviceId: string, rootId: string): Promise<Device | null> {
  for (let tries = 0; tries < 40; tries += 1) {
    const { devices } = await getDevices();
    const device = devices.find((one) => one.id === deviceId);
    if (device?.online && device.roots.some((root) => root.id === rootId)) return device;
    await new Promise((resolve) => window.setTimeout(resolve, 400));
  }
  return null;
}

export function OwnFolderChoice({
  onChange,
  disabled,
}: {
  onChange: (place: ChosenPlace) => void;
  disabled?: boolean;
}) {
  const t = useT();
  const { refresh } = useDevices();
  const [busy, setBusy] = useState(false);
  const support = folderSupport();
  if (support !== "yes")
    return (
      <p className="text-ui-13 text-muted-foreground" data-folder-support={support}>
        {t(`devices.here.${support}`)}
      </p>
    );
  const choose = async () => {
    try {
      const handle = await pickFolder();
      if (!handle) return;
      setBusy(true);
      const { deviceId, rootId, folder } = await (await agent()).openFolder(handle);
      if (!(await untilThere(deviceId, rootId))) throw new Error(t("devices.here.notHeard"));
      await refresh();
      onChange({ deviceId, rootId, folder, path: handle.name });
    } catch (error) {
      toast.error(t("devices.failed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="flex flex-col items-start gap-2">
      <Button
        type="button"
        size="sm"
        variant="primary"
        disabled={disabled || busy}
        data-testid="own-folder"
        onClick={() => void choose()}
      >
        {busy ? <Spinner className="size-3.5" /> : null}
        {t("devices.here.choose")}
      </Button>
      <p className="text-ui-12 text-muted-foreground">{t("devices.here.text")}</p>
    </div>
  );
}
