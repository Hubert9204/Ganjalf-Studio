// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { usePanelText } from "@/i18n/panel-text";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";

import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import {
  loadLanAccess,
  publishLanUrls,
  startLanAccess,
  stopLanAccess,
  updateLanAccessAddresses,
  updateLanAccessAutoStart,
  updateLanAccessPort,
} from "@/features/settings/api/lan-access";
import {
  LAN_ACCESS_POLL_MS,
  type LanAccessStatus,
  defaultLanAccessAddressSelection,
  keylessLanAccessDescription,
  lanAccessAddressChoices,
  lanAccessAddressesReadOnly,
  lanAccessAutoStartReadOnly,
  lanAccessBlockMessage,
  lanAccessErrorMessage,
  lanAccessPortReadOnly,
  lanAccessStopDisconnectsOrigin,
  sameLanAccessAddresses,
  staleLanUrls,
  validLanAccessPort,
} from "@/features/settings/api/lan-access-state";
import { useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { cn } from "@/lib/utils";
import { QrCode01Icon, Wifi01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import QRCode from "react-qr-code";
import { SettingsRow } from "./settings-row";
import { UrlPill } from "./url-pill";

type LanAccessOperation = "start" | "stop" | "auto" | "port" | "addresses";
type PortMode = "automatic" | "custom";
type AddressMode = "automatic" | "chosen";

const STATE_LABEL: Record<LanAccessStatus["state"], string> = {
  off: "Off",
  online: "Online",
  error: "Error",
};

const OWNER_LABEL: Record<
  Exclude<LanAccessStatus["managedBy"], null>,
  string
> = {
  launch: "Launch managed",
  settings: "Settings managed",
};

function stateDotClass(state?: LanAccessStatus["state"]): string {
  if (state === "online") {
    return "bg-emerald-500";
  }
  return state === "error" ? "bg-red-500" : "bg-muted-foreground";
}

function AccessStatus({ status }: { status: LanAccessStatus | null }) {
  const t = useT();
  const shown = usePanelText();
  const owner = status?.managedBy ? OWNER_LABEL[status.managedBy] : null;
  return (
    <output
      className="flex items-center gap-1.5 text-xs text-muted-foreground"
      aria-live="polite"
    >
      <span
        className={cn("size-2 rounded-full", stateDotClass(status?.state))}
      />
      {status?.state === "off"
        ? t("networkAccess.off")
        : status?.state === "online"
          ? t("networkAccess.on")
          : status?.state === "error"
            ? t("networkWords.failed")
            : status
              ? shown(STATE_LABEL[status.state])
              : shown("Unavailable")}
      {owner ? ` · ${shown(owner)}` : ""}
    </output>
  );
}

function KeylessScopeBadge({
  scope,
}: {
  scope?: LanAccessStatus["keylessScope"];
}) {
  const t = useT();
  const on = scope === "inference" || scope === "full";
  return (
    <span
      role="status"
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full bg-muted px-2.5 py-1 text-xs font-medium",
        on ? "text-foreground" : "text-muted-foreground",
      )}
    >
      <span
        className={cn(
          "size-1.5 rounded-full",
          on ? "bg-emerald-500" : "bg-muted-foreground/60",
        )}
      />
      {scope === "inference"
        ? "Inference"
        : scope === "full"
          ? "Local full"
          : t("networkAccess.off")}
    </span>
  );
}

function LanUrlQrButton({ url }: { url: string }) {
  const t = useT();
  return (
    <Dialog>
      <DialogTrigger asChild={true}>
        <Button
          type="button"
          size="sm"
          variant="outline"
          className="gap-1.5"
          aria-label={`Show QR code for ${url}`}
        >
          <HugeiconsIcon icon={QrCode01Icon} className="size-3.5" />
          QR
        </Button>
      </DialogTrigger>
      <DialogContent className="sm:max-w-xs">
        <DialogHeader>
          <DialogTitle>{t("networkAccess.phone")}</DialogTitle>
          <DialogDescription>
            {t("networkAccess.phoneLan")}
          </DialogDescription>
        </DialogHeader>
        <div className="mx-auto mt-2 rounded-lg bg-white p-3">
          <QRCode value={url} size={192} />
        </div>
        <code className="block break-all text-center font-mono text-xs text-muted-foreground">
          {url}
        </code>
      </DialogContent>
    </Dialog>
  );
}

function StatusMessage({
  message,
  destructive,
}: {
  message?: string | null;
  destructive?: boolean;
}) {
  if (!message) {
    return null;
  }
  return (
    <p
      className={cn(
        "border-t border-border/60 px-4 py-2.5 text-xs leading-snug",
        destructive ? "text-destructive" : "text-muted-foreground",
      )}
    >
      {message}
    </p>
  );
}

function LanUrlPanel({ status }: { status: LanAccessStatus | null }) {
  const t = useT();
  if (!status || status.urls.length === 0) {
    return null;
  }
  const single = status.urls.length === 1;
  const stale = new Set(staleLanUrls(status));
  const keylessInference =
    // "full" stays localhost-only, so only "inference" reaches LAN callers.
    status.keylessScope === "inference" && status.keylessLanEligible;
  const keylessNote = keylessInference
    ? "Anyone on this network can use the inference API without a key. "
    : "";
  return (
    <div className="flex flex-col gap-1.5 border-t border-border/60 p-4">
      <div className="flex items-center justify-between gap-3">
        <span className="text-sm font-medium text-foreground">
          {t(single ? "networkAccess.address" : "networkAccess.addresses")}
        </span>
        {single ? <LanUrlQrButton url={status.urls[0]} /> : null}
      </div>
      {status.urls.map((url) => (
        <div key={url} className="flex flex-col gap-1">
          <div className="flex items-center gap-2">
            <UrlPill url={url} className="w-full" />
            {single ? null : <LanUrlQrButton url={url} />}
          </div>
          {stale.has(url) ? (
            <span className="text-xs text-destructive leading-snug">
              This address is no longer on this computer, so nothing reaches it.
              Stop and start LAN access to use the current one.
            </span>
          ) : null}
        </div>
      ))}
      {status.publicUrls.length > 0 ? (
        <span className="text-xs text-destructive leading-snug">
          {keylessNote}
          {t("networkAccess.warnPublic", { address: status.publicUrls[0] })}
        </span>
      ) : (
        <span className="text-xs text-muted-foreground leading-snug">
          {keylessNote}
          {status.servesWebUi
            ? t("networkAccess.warnNetwork")
            : "This launch serves the API only, so devices on the network can call the API but not open the web UI."}
        </span>
      )}
      <span className="text-xs text-muted-foreground leading-snug">
        {t("networkAccess.firewall")}
      </span>
    </div>
  );
}

export function LanAccessSection() {
  const t = useT();
  const shown = usePanelText();
  const portErrorId = useId();
  const addressErrorId = useId();
  const [status, setStatus] = useState<LanAccessStatus | null>(null);
  const [busy, setBusy] = useState<LanAccessOperation | null>(null);

  const [portMode, setPortMode] = useState<PortMode>("automatic");
  const [portDraft, setPortDraft] = useState("8888");
  const [portError, setPortError] = useState<string | null>(null);
  const [addressMode, setAddressMode] = useState<AddressMode>("automatic");
  const [addressDraft, setAddressDraft] = useState<string[]>([]);
  const [addressError, setAddressError] = useState<string | null>(null);
  const [pollRevision, setPollRevision] = useState(0);
  const [pollEnabled, setPollEnabled] = useState(true);
  const mutationEpoch = useRef(0);
  const pollSuppressed = useRef(false);
  const selfStopDisconnectExpected = useRef(false);

  const applyStatus = useCallback((next: LanAccessStatus) => {
    setStatus(next);
    publishLanUrls(next);
  }, []);

  useEffect(() => {
    const configured = status?.configuredPort;
    setPortMode(configured == null ? "automatic" : "custom");
    setPortDraft(String(configured ?? 8888));
    setPortError(null);
  }, [status?.configuredPort]);

  // keyed on the saved value, not the array: every poll returns a fresh one, which would wipe the draft
  const configuredAddressesKey = status?.configuredAddresses?.join(",") ?? null;
  // biome-ignore lint/correctness/useExhaustiveDependencies: configuredAddressesKey stands in for status.configuredAddresses
  useEffect(() => {
    const configured = status?.configuredAddresses ?? null;
    setAddressMode(configured === null ? "automatic" : "chosen");
    setAddressDraft(configured ?? []);
    setAddressError(null);
  }, [configuredAddressesKey]);

  // biome-ignore lint/correctness/useExhaustiveDependencies: pollRevision intentionally restarts polling after a mutation
  useEffect(() => {
    if (!pollEnabled) {
      return;
    }
    let stopped = false;
    let timer: number | null = null;
    const schedule = () => {
      if (!stopped && !pollSuppressed.current) {
        timer = window.setTimeout(poll, LAN_ACCESS_POLL_MS);
      }
    };
    const poll = () => {
      if (pollSuppressed.current) {
        return;
      }
      if (document.hidden) {
        schedule();
        return;
      }
      const epoch = mutationEpoch.current;
      loadLanAccess()
        .then((next) => {
          if (
            !stopped &&
            !pollSuppressed.current &&
            mutationEpoch.current === epoch
          ) {
            selfStopDisconnectExpected.current = false;
            applyStatus(next);
          }
          schedule();
        })
        .catch(() => {
          if (mutationEpoch.current !== epoch) {
            return;
          }
          // a stop from a LAN address kills this page's own origin
          if (selfStopDisconnectExpected.current) {
            setPollEnabled(false);
            return;
          }
          schedule();
        });
    };
    poll();
    return () => {
      stopped = true;
      if (timer !== null) {
        window.clearTimeout(timer);
      }
    };
  }, [applyStatus, pollEnabled, pollRevision]);

  const perform = async (
    operation: LanAccessOperation,
    request: () => Promise<LanAccessStatus>,
    pausePollingAfterSuccess = false,
  ) => {
    mutationEpoch.current += 1;
    pollSuppressed.current = true;
    setBusy(operation);
    try {
      applyStatus(await request());
      if (pausePollingAfterSuccess) {
        selfStopDisconnectExpected.current = true;
      }
    } catch {
      if (operation === "port") {
        setPortError(t("networkWords.portNotSaved"));
      }
      if (operation === "addresses") {
        setAddressError(t("networkWords.addressesNotSaved"));
      }
      // polling resumes below and reconciles the visible state
    } finally {
      setBusy(null);
      pollSuppressed.current = false;
      setPollEnabled(true);
      setPollRevision((revision) => revision + 1);
    }
  };

  const start = () => perform("start", startLanAccess);
  const stop = () =>
    perform(
      "stop",
      stopLanAccess,
      lanAccessStopDisconnectsOrigin(
        status?.urls ?? [],
        typeof window === "undefined" ? "" : window.location.origin,
      ),
    );
  const setAutoStart = (enabled: boolean) =>
    perform("auto", () => updateLanAccessAutoStart(enabled));

  const portInvalid = portMode === "custom" && !validLanAccessPort(portDraft);
  const portErrorVisible = portInvalid || portError !== null;
  const selectedPort =
    portMode === "custom" && !portInvalid ? Number(portDraft) : null;
  const portDirty = status !== null && selectedPort !== status.configuredPort;
  const savePort = () => {
    if (portInvalid || !portDirty) return;
    setPortError(null);
    void perform("port", () => updateLanAccessPort(selectedPort));
  };

  const addressesReadOnly = busy !== null || lanAccessAddressesReadOnly(status);
  const addressChoices = lanAccessAddressChoices(status, addressDraft);
  const addressesEmpty = addressMode === "chosen" && addressDraft.length === 0;
  const addressErrorVisible = addressesEmpty || addressError !== null;
  const selectedAddresses = addressMode === "chosen" ? addressDraft : null;
  const addressesDirty =
    status !== null &&
    !sameLanAccessAddresses(selectedAddresses, status.configuredAddresses);
  const toggleAddress = (address: string, checked: boolean) => {
    setAddressDraft((draft) =>
      checked
        ? [...draft.filter((entry) => entry !== address), address]
        : draft.filter((entry) => entry !== address),
    );
    setAddressError(null);
  };
  const saveAddresses = () => {
    if (addressesEmpty || !addressesDirty) return;
    setAddressError(null);
    void perform("addresses", () =>
      updateLanAccessAddresses(selectedAddresses),
    );
  };

  const blockMessage = lanAccessBlockMessage(status, isTauri);
  const errorMessage = lanAccessErrorMessage(
    status?.error ?? null,
    status?.configuredPort ?? null,
  );
  const stopAction = status?.state === "online";
  // Start and auto-start bind the saved choice, never an unsaved one
  const actionDisabled =
    busy !== null ||
    (stopAction ? !status?.canStop : !status?.canStart || addressesDirty);
  const actionLabel =
    busy === "start"
      ? t("networkWords.starting")
      : busy === "stop"
        ? t("networkWords.stopping")
        : stopAction
          ? t("networkAccess.stop")
          : t("networkAccess.start");

  return (
    <section
      data-settings-label="LAN access"
      className="overflow-hidden rounded-xl border border-border/70"
    >
      <div className="flex items-start justify-between gap-4 bg-muted/30 p-4">
        <div className="flex min-w-0 items-start gap-3">
          <div className="flex size-8 shrink-0 items-center justify-center icon-disc">
            <HugeiconsIcon
              icon={Wifi01Icon}
              className="size-4 text-foreground"
            />
          </div>
          <div className="flex min-w-0 flex-col gap-0.5">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="settings-heading text-base font-semibold font-heading">
                {t("networkAccess.lan")}
              </h2>
              <AccessStatus status={status} />
            </div>
            <p className="text-xs text-muted-foreground leading-relaxed">
              {t("networkAccess.lanText")}
            </p>
          </div>
        </div>
        <Button
          type="button"
          size="sm"
          variant={stopAction ? "outline" : "dark"}
          // Top edge on the h2's cap top (text-base at leading 1.5; Hellix: 0.372em).
          className="mt-[calc(var(--text-base)*0.372)] shrink-0"
          onClick={stopAction ? stop : start}
          disabled={actionDisabled}
        >
          {actionLabel}
        </Button>
      </div>

      <StatusMessage
        message={blockMessage ?? errorMessage}
        destructive={!blockMessage}
      />
      <LanUrlPanel status={status} />

      <div className="border-t border-border/60 px-4 py-1">
        {status?.portConfigurationSupported ? (
          <SettingsRow
            label={t("networkAccess.port")}
            description={t("networkAccess.portText")}
            // Always mounted, even when empty: a live region has to exist before its
            // text changes for the change to be announced.
            below={
              <span
                id={portErrorId}
                role="status"
                aria-live="polite"
                className="text-xs text-destructive"
              >
                {portErrorVisible
                  ? portInvalid
                    ? t("networkWords.badPort")
                    : portError
                  : null}
              </span>
            }
          >
            <div className="flex items-center gap-2">
              <Select
                value={portMode}
                disabled={busy !== null || lanAccessPortReadOnly(status)}
                onValueChange={(value) => {
                  setPortMode(value as PortMode);
                  setPortError(null);
                }}
              >
                <SelectTrigger
                  className="w-32 data-[size=default]:h-control"
                  aria-label="LAN port mode"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="automatic">{t("networkAccess.automatic")}</SelectItem>
                  <SelectItem value="custom">{t("networkAccess.custom")}</SelectItem>
                </SelectContent>
              </Select>
              {portMode === "custom" ? (
                <Input
                  type="number"
                  min={1}
                  max={65535}
                  value={portDraft}
                  disabled={busy !== null || lanAccessPortReadOnly(status)}
                  aria-label="Custom LAN port"
                  aria-invalid={portInvalid}
                  aria-describedby={portErrorVisible ? portErrorId : undefined}
                  className="h-control w-24"
                  onChange={(event) => {
                    setPortDraft(event.target.value);
                    setPortError(null);
                  }}
                />
              ) : null}
              <Button
                type="button"
                size="sm"
                onClick={savePort}
                disabled={
                  busy !== null ||
                  lanAccessPortReadOnly(status) ||
                  portInvalid ||
                  !portDirty
                }
              >
                {t("runSettings.save")}
              </Button>
            </div>
          </SettingsRow>
        ) : null}
        {status?.addressConfigurationSupported ? (
          <>
            <SettingsRow
              label={t("networkAccess.addresses")}
              description={t("networkAccess.addressesText")}
              below={
                <span
                  id={addressErrorId}
                  role="status"
                  aria-live="polite"
                  className="text-xs text-destructive"
                >
                  {addressErrorVisible
                    ? addressesEmpty
                      ? t("networkWords.tickOne")
                      : addressError
                    : null}
                </span>
              }
            >
              <div className="flex items-center gap-2">
                <Select
                  value={addressMode}
                  disabled={addressesReadOnly}
                  onValueChange={(value) => {
                    const mode = value as AddressMode;
                    setAddressMode(mode);
                    if (mode === "chosen" && addressDraft.length === 0) {
                      setAddressDraft(defaultLanAccessAddressSelection(status));
                    }
                    setAddressError(null);
                  }}
                >
                  <SelectTrigger
                    className="w-32 data-[size=default]:h-control"
                    aria-label="LAN address mode"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="automatic">{t("networkAccess.automatic")}</SelectItem>
                    <SelectItem value="chosen">{t("networkAccess.choose")}</SelectItem>
                  </SelectContent>
                </Select>
                <Button
                  type="button"
                  size="sm"
                  onClick={saveAddresses}
                  disabled={
                    addressesReadOnly || addressesEmpty || !addressesDirty
                  }
                >
                  {t("runSettings.save")}
                </Button>
              </div>
            </SettingsRow>
            {addressMode === "chosen" ? (
              <fieldset
                className="flex flex-col gap-2 pb-3"
                aria-describedby={
                  addressErrorVisible ? addressErrorId : undefined
                }
              >
                <legend className="sr-only">LAN addresses to use</legend>
                {addressChoices.length === 0 ? (
                  <span className="text-xs text-muted-foreground">
                    {t("networkWords.noAddress")}
                  </span>
                ) : null}
                {addressChoices.map((choice) => (
                  <div
                    key={choice.address}
                    className="flex items-center gap-2.5"
                  >
                    <Checkbox
                      id={`${addressErrorId}-${choice.address}`}
                      checked={addressDraft.includes(choice.address)}
                      disabled={addressesReadOnly}
                      onCheckedChange={(checked) =>
                        toggleAddress(choice.address, checked === true)
                      }
                    />
                    <label
                      htmlFor={`${addressErrorId}-${choice.address}`}
                      className="flex cursor-pointer flex-wrap items-center gap-x-2.5 text-sm"
                    >
                      <code className="font-mono text-xs text-foreground">
                        {choice.address}
                      </code>
                      {choice.public ? (
                        <span className="text-xs text-destructive">
                          {t("networkWords.publicAddress")}
                        </span>
                      ) : null}
                      {choice.hostOnly ? (
                        <span className="text-xs text-muted-foreground">
                          {t("networkWords.virtualNetwork")}
                        </span>
                      ) : null}
                      {choice.detected ? null : (
                        <span className="text-xs text-muted-foreground">
                          {t("networkWords.notHere")}
                        </span>
                      )}
                    </label>
                  </div>
                ))}
              </fieldset>
            ) : null}
          </>
        ) : null}
        <SettingsRow
          label={t("networkWords.keyless")}
          description={shown(keylessLanAccessDescription(status))}
        >
          <KeylessScopeBadge scope={status?.keylessScope} />
        </SettingsRow>
        <SettingsRow
          label={t("networkAccess.autoStart")}
          description={t("networkAccess.lanAutoText")}
        >
          <Switch
            checked={status?.autoStart ?? false}
            disabled={
              busy !== null ||
              lanAccessAutoStartReadOnly(status) ||
              (addressesDirty && !status?.autoStart)
            }
            onCheckedChange={setAutoStart}
            aria-label={t("networkAccess.autoStart")}
          />
        </SettingsRow>
      </div>
    </section>
  );
}
