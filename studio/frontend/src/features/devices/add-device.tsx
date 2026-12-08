// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: connecting a device. The folder Ganjalf may use is chosen on the device, not here.

import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Spinner } from "@/components/ui/spinner";
import { useLocale, useT } from "@/i18n";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { toast } from "@/lib/toast";
import { type Pairing, startPairing } from "./api";
import {
  type DeviceSystem,
  connectCommand,
  isOnlyThisComputer,
  likelySystem,
  serverAddress,
} from "./connect-command";
import { useDevices } from "./use-devices";

const SYSTEMS: { id: DeviceSystem; label: string }[] = [
  { id: "unix", label: "Linux · macOS" },
  { id: "windows", label: "Windows" },
];

type Code = Pairing & { until: number };

export function AddDeviceDialog({
  onClose,
  loadNetworkAddress,
}: {
  onClose: () => void;
  /** Ganjalf's address in the local network, for a page that was opened on its own computer. */
  loadNetworkAddress: () => Promise<string | null>;
}) {
  const t = useT();
  const locale = useLocale();
  const { data } = useDevices();
  const [known] = useState(() => new Set(data?.devices.map((device) => device.id)));
  const added = data?.devices.find((device) => !known.has(device.id)) ?? null;
  const [system, setSystem] = useState(() => likelySystem(navigator.userAgent));
  const [typed, setTyped] = useState(window.location.origin);
  const [code, setCode] = useState<Code | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expired, setExpired] = useState(false);
  const touched = useRef(false);

  const asked = useRef(0);
  const renew = () => {
    // Each code ends the one before: only the last answer is shown.
    const turn = ++asked.current;
    startPairing().then(
      (pairing) => {
        if (turn !== asked.current) return;
        setError(null);
        setExpired(false);
        setCode({ ...pairing, until: Date.now() + pairing.seconds * 1000 });
      },
      (reason: unknown) => setError(reason instanceof Error ? reason.message : String(reason)),
    );
  };
  useEffect(() => renew(), []);
  useEffect(() => {
    if (!code) return;
    const timer = window.setTimeout(() => setExpired(true), code.until - Date.now());
    return () => window.clearTimeout(timer);
  }, [code]);
  useEffect(() => {
    if (!isOnlyThisComputer(window.location.origin)) return;
    let left = false;
    void loadNetworkAddress()
      .catch(() => null)
      .then((address) => {
        if (address && !left && !touched.current) setTyped(address);
      });
    return () => {
      left = true;
    };
  }, [loadNetworkAddress]);

  const address = serverAddress(typed);
  const onlyHere = address !== null && isOnlyThisComputer(address);
  const command = address && code && !expired ? connectCommand(system, address, code.code) : null;

  return (
    <Dialog open={true} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="grid-cols-[minmax(0,1fr)] sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>{added ? t("devices.add.done", { name: added.name }) : t("devices.add.title")}</DialogTitle>
          <DialogDescription>{t(added ? "devices.add.doneText" : "devices.add.text")}</DialogDescription>
        </DialogHeader>
        {added ? (
          <p className="rounded-lg bg-muted/60 p-3 font-mono text-ui-12 break-words">
            {system === "windows" ? "py" : "python3"} ganjalf-device.py autostart on
          </p>
        ) : (
          <div className="space-y-4 text-ui-13">
            <div className="space-y-1.5">
              <Label htmlFor="device-server-address">{t("devices.add.address")}</Label>
              <Input
                id="device-server-address"
                value={typed}
                spellCheck={false}
                aria-invalid={address === null}
                onChange={(event) => {
                  touched.current = true;
                  setTyped(event.target.value);
                }}
              />
              {onlyHere ? (
                <p role="alert" className="text-ui-12 text-amber-600 dark:text-amber-400">
                  {t("devices.add.onlyHere")}
                </p>
              ) : null}
            </div>
            <div className="space-y-2">
              <div className="flex gap-1" role="radiogroup" aria-label={t("devices.add.system")}>
                {SYSTEMS.map(({ id, label }) => (
                  <Button
                    key={id}
                    type="button"
                    size="sm"
                    role="radio"
                    aria-checked={id === system}
                    variant={id === system ? "secondary" : "ghost"}
                    onClick={() => setSystem(id)}
                  >
                    {label}
                  </Button>
                ))}
              </div>
              <p>{t("devices.add.run")}</p>
              {error ? (
                <p role="alert" className="text-destructive">
                  {error}
                </p>
              ) : null}
              <div className="rounded-lg bg-muted/60 p-3">
                <code className="block select-all font-mono text-ui-12 break-all" data-testid="device-command">
                  {command ?? (expired ? t("devices.add.expired") : "…")}
                </code>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  type="button"
                  size="sm"
                  variant="primary"
                  disabled={!command}
                  onClick={() => {
                    if (!command) return;
                    void copyToClipboard(command).then((copied) =>
                      copied ? toast.success(t("devices.add.copied")) : toast.error(t("devices.add.copyFailed")),
                    );
                  }}
                >
                  {t("devices.add.copy")}
                </Button>
                {expired || error ? (
                  <Button type="button" size="sm" variant="outline" onClick={renew}>
                    {t("devices.add.newCode")}
                  </Button>
                ) : null}
                {command && code ? (
                  <span className="flex items-center gap-2 text-ui-12 text-muted-foreground" role="status">
                    <Spinner className="size-3.5" />
                    {t("devices.add.waiting", {
                      time: new Intl.DateTimeFormat(locale, { hour: "2-digit", minute: "2-digit" }).format(code.until),
                    })}
                  </span>
                ) : null}
              </div>
            </div>
            <p className="text-ui-12 text-muted-foreground">{t("devices.add.needs")}</p>
            {code ? (
              <p className="text-ui-11 text-muted-foreground break-all">SHA-256: {code.sha256}</p>
            ) : null}
          </div>
        )}
        <DialogFooter>
          <Button type="button" variant={added ? "primary" : "ghost"} onClick={onClose}>
            {t("devices.close")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
