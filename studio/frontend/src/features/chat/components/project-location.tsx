// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: where a project's files are: on the Ganjalf computer, or on a device of the user.

import { type KeyboardEvent, useState } from "react";
import { ComputerDesk01Icon, LaptopIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Button } from "@/components/ui/button";
import { type ChosenPlace, DevicePlacePicker, placeProject, useDevices } from "@/features/devices";
// Not from the index: this dialog is loaded at startup, the settings are not.
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

export type ProjectLocation = "server" | "device";

const CHOICES = [
  { id: "server", icon: ComputerDesk01Icon, title: "devices.place.server", text: "devices.place.serverText" },
  { id: "device", icon: LaptopIcon, title: "devices.place.onDevice", text: "devices.place.onDeviceText" },
] as const;

export function ProjectLocationChoice({
  value,
  onChange,
  place,
  onPlace,
  disabled,
  onLeave,
  onCopyInstead,
}: {
  value: ProjectLocation;
  onChange: (value: ProjectLocation) => void;
  place: ChosenPlace | null;
  onPlace: (place: ChosenPlace | null) => void;
  disabled: boolean;
  /** Closes the dialog this is in, to add a device. */
  onLeave: () => void;
  /** Where the page can choose a folder of the device it is on, to copy it. */
  onCopyInstead?: () => void;
}) {
  const t = useT();
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) return;
    if ((event.target as HTMLElement).getAttribute("role") !== "radio") return;
    event.preventDefault();
    const next = value === "server" ? "device" : "server";
    onChange(next);
    event.currentTarget.querySelector<HTMLElement>(`[data-location="${next}"]`)?.focus();
  };
  return (
    <section className="min-w-0 space-y-2">
      <h3 id="project-location" className="text-ui-15 font-medium text-foreground">
        {t("devices.place.title")}
      </h3>
      <div
        role="radiogroup"
        aria-labelledby="project-location"
        className="grid gap-2 sm:grid-cols-2"
        onKeyDown={onKeyDown}
      >
        {CHOICES.map(({ id, icon, title, text }) => (
          <button
            key={id}
            type="button"
            role="radio"
            data-location={id}
            aria-checked={id === value}
            tabIndex={id === value ? 0 : -1}
            disabled={disabled}
            onClick={() => onChange(id)}
            className={cn(
              "flex min-w-0 items-start gap-2.5 rounded-xl border p-3 text-left transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:opacity-60",
              id === value ? "border-ring bg-muted/60" : "border-border hover:bg-muted/40",
            )}
          >
            <HugeiconsIcon icon={icon} strokeWidth={1.75} className="mt-0.5 size-4 shrink-0" />
            <span className="min-w-0">
              <span className="block text-ui-13 font-medium">{t(title)}</span>
              <span className="block text-ui-12 text-muted-foreground">{t(text)}</span>
            </span>
          </button>
        ))}
      </div>
      {value === "device" && !place && onCopyInstead ? (
        // Seen with a real user: "on a device of yours" chosen to bring a folder in, and a Create that could not be
        // pressed, with no word on why.
        <div className="flex flex-col items-start gap-2 rounded-xl border border-border p-3">
          <p className="text-ui-13 text-muted-foreground">{t("devices.place.copyInstead")}</p>
          <Button type="button" size="sm" variant="outline" disabled={disabled} onClick={onCopyInstead}>
            {t("chatUi.uploadFolder")}
          </Button>
        </div>
      ) : null}
      {value === "device" ? (
        <DevicePlacePicker
          value={place}
          onChange={onPlace}
          disabled={disabled}
          onAddDevice={() => {
            onLeave();
            useSettingsDialogStore.getState().openDialog("devices");
          }}
        />
      ) : null}
    </section>
  );
}

/** For a project that exists: its files go to a device, and agents work on them there. */
export function MoveToDevice({
  projectId,
  disabled,
  place,
  onPlace: setPlace,
}: {
  projectId: string;
  disabled: boolean;
  /** Kept by the dialog: its own Save moves the project too, a folder just chosen is not to be lost there. */
  place: ChosenPlace | null;
  onPlace: (place: ChosenPlace | null) => void;
}) {
  const t = useT();
  const { refresh } = useDevices();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  if (!open) {
    return (
      <div className="flex justify-end">
        <Button type="button" size="sm" variant="ghost" disabled={disabled} onClick={() => setOpen(true)}>
          {t("devices.move.to")}
        </Button>
      </div>
    );
  }
  const move = async () => {
    if (!place) return;
    setBusy(true);
    try {
      await placeProject(projectId, place);
      setPlace(null);
    } catch (error) {
      toast.error(t("devices.failed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setBusy(false);
      await refresh();
    }
  };
  return (
    <section className="min-w-0 space-y-2">
      <h3 className="text-ui-15 font-medium text-foreground">{t("devices.move.to")}</h3>
      <p className="text-ui-13 text-muted-foreground">{t("devices.place.onDeviceText")}</p>
      <DevicePlacePicker
        value={place}
        onChange={setPlace}
        disabled={disabled || busy}
        onAddDevice={() => useSettingsDialogStore.getState().openDialog("devices")}
      />
      <div className="flex justify-end gap-2">
        <Button
          type="button"
          size="sm"
          variant="ghost"
          disabled={busy}
          onClick={() => {
            setPlace(null);
            setOpen(false);
          }}
        >
          {t("devices.cancel")}
        </Button>
        <Button type="button" size="sm" variant="primary" disabled={disabled || busy || !place} onClick={() => void move()}>
          {t("devices.move.to")}
        </Button>
      </div>
    </section>
  );
}
