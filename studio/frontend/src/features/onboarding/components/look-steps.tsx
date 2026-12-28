// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Badge } from "@/components/ui/badge";
import {
  ChatBackground,
  resetChatBackground,
  restoreAutomaticBackground,
  useBackgroundStore,
  useMaterialStore,
} from "@/features/chat-background";
import { DEFAULT_ADJUSTMENTS } from "@/features/chat-background/model";
import {
  setBackgroundCanvas,
  uploadBackgroundImage,
} from "@/features/chat-background/upload";
import {
  COLOR_THEMES,
  COLOR_THEME_IDS,
  type ColorThemeId,
  type ThemeModeColors,
} from "@/features/settings/lib/color-themes";
import {
  type Theme,
  usePalette,
  useTheme,
} from "@/features/settings/stores/theme-store";
import { type TranslationKey, useT } from "@/i18n";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import {
  LaptopIcon,
  Moon02Icon,
  PaintBoardIcon,
  Sun03Icon,
  UnavailableIcon,
  Upload01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { motion, useReducedMotion } from "motion/react";
import { RadioGroup } from "radix-ui";
import { type ReactNode, useMemo, useRef, useState } from "react";
import {
  WALLPAPER_PRESETS,
  type WallpaperPreset,
  paintWallpaper,
} from "../lib/wallpapers";
import { ChosenRing, Group, Row, StepHeader } from "./onboarding-ui";

export const MODES: {
  value: Theme;
  label: TranslationKey;
  icon: IconSvgElement;
}[] = [
  {
    value: "system",
    label: "settings.appearance.theme.system",
    icon: LaptopIcon,
  },
  { value: "light", label: "settings.appearance.theme.light", icon: Sun03Icon },
  { value: "dark", label: "settings.appearance.theme.dark", icon: Moon02Icon },
];

export function paletteName(id: ColorThemeId, standard: string): string {
  return COLOR_THEMES[id].name ?? standard;
}

function Miniature({ colors }: { colors: ThemeModeColors }) {
  const line = `color-mix(in oklab, ${colors.foreground} 22%, transparent)`;
  return (
    <div
      className="flex h-full w-full"
      style={{ backgroundColor: colors.background }}
    >
      <div
        className="flex h-full w-[30%] flex-col gap-1.5 p-2"
        style={{
          backgroundColor:
            colors.surface ??
            `color-mix(in oklab, ${colors.foreground} 5%, ${colors.background})`,
        }}
      >
        {[72, 52, 62].map((w, i) => (
          <div
            key={w}
            className="h-1 rounded-full"
            style={{
              width: `${w}%`,
              backgroundColor: i === 0 ? colors.foreground : line,
              opacity: i === 0 ? 0.35 : 1,
            }}
          />
        ))}
      </div>
      <div className="flex flex-1 flex-col gap-1.5 p-2.5">
        <div
          className="h-1 w-3/4 rounded-full"
          style={{ backgroundColor: line }}
        />
        <div
          className="h-1 w-1/2 rounded-full"
          style={{ backgroundColor: line }}
        />
        <div
          className="mt-auto flex h-3.5 items-center justify-end rounded-full p-0.5"
          style={{
            backgroundColor: `color-mix(in oklab, ${colors.foreground} 8%, transparent)`,
          }}
        >
          <span
            className="h-full w-2.5 rounded-full"
            style={{ backgroundColor: colors.accent }}
          />
        </div>
      </div>
    </div>
  );
}

function ModeCard({
  mode,
  active,
  onPick,
  colors,
}: {
  mode: (typeof MODES)[number];
  active: boolean;
  onPick: () => void;
  colors: { light: ThemeModeColors; dark: ThemeModeColors };
}) {
  const t = useT();
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onPick}
      className="bg-muted/50 hover:bg-muted relative flex flex-col rounded-xl p-1.5 text-left transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring"
    >
      <span className="block aspect-[16/9] overflow-hidden rounded-md">
        {mode.value === "system" ? (
          <span className="flex h-full">
            <span className="h-full w-1/2 overflow-hidden">
              <span className="block h-full w-[200%]">
                <Miniature colors={colors.dark} />
              </span>
            </span>
            <span className="h-full w-1/2 overflow-hidden">
              <span className="-ml-[100%] block h-full w-[200%]">
                <Miniature colors={colors.light} />
              </span>
            </span>
          </span>
        ) : (
          <Miniature colors={colors[mode.value]} />
        )}
      </span>
      <span
        className={cn(
          "flex items-center justify-center gap-1.5 py-2 text-xs font-medium",
          active ? "text-foreground" : "text-muted-foreground",
        )}
      >
        <HugeiconsIcon icon={mode.icon} className="size-3.5" />
        {t(mode.label)}
      </span>
      <ChosenRing on={active} />
    </button>
  );
}

const THUMB_W = 160;
const THUMB_H = 100;
const WALLPAPER_W = 2400;
const WALLPAPER_H = 1500;

function paintTo(
  width: number,
  height: number,
  preset: WallpaperPreset,
): HTMLCanvasElement | null {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  paintWallpaper(ctx, width, height, preset);
  return canvas;
}

function useThumbnails(): Record<string, string> {
  return useMemo(() => {
    const out: Record<string, string> = {};
    for (const preset of WALLPAPER_PRESETS) {
      const canvas = paintTo(THUMB_W, THUMB_H, preset);
      if (canvas) out[preset.id] = canvas.toDataURL("image/png");
    }
    return out;
  }, []);
}

type Backdrop = "automatic" | "none" | "upload" | string;

function WallpaperTile({
  active,
  label,
  onPick,
  children,
  busy,
}: {
  active: boolean;
  label: string;
  onPick: () => void;
  children: ReactNode;
  busy?: boolean;
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      aria-label={label}
      title={label}
      onClick={onPick}
      className="group relative flex aspect-square items-center justify-center overflow-hidden rounded-full outline-none focus-visible:ring-2 focus-visible:ring-ring"
    >
      {children}
      {busy ? (
        <span className="bg-background/60 absolute inset-0 flex items-center justify-center">
          <span className="border-muted-foreground/30 border-t-foreground size-4 animate-spin rounded-full border-2" />
        </span>
      ) : null}
      <ChosenRing on={active} className="ring-foreground ring-inset" />
    </button>
  );
}

/** Every colour there is. One tab stop, then the arrows; the chosen one has a tick and is named beside. */
function Swatches() {
  const t = useT();
  const { resolved } = useTheme();
  const { palette, setPalette } = usePalette();
  const standard = t("settings.appearance.palette.standard");
  return (
    <RadioGroup.Root
      value={palette}
      onValueChange={(id) => setPalette(id as ColorThemeId)}
      aria-label={t("onboarding.look.color")}
      className="grid grid-cols-8 justify-items-center gap-y-1.5 sm:grid-cols-12"
    >
      {COLOR_THEME_IDS.map((id) => {
        const colors = COLOR_THEMES[id][resolved];
        return (
          <RadioGroup.Item
            key={id}
            value={id}
            aria-label={paletteName(id, standard)}
            title={paletteName(id, standard)}
            data-palette-value={id}
            className="relative flex size-9 items-center justify-center rounded-full outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            <span
              className="flex size-7 items-center justify-center rounded-full border border-border"
              style={{
                backgroundColor: colors.accent,
                color: colors.background,
              }}
            >
              {palette === id ? (
                <HugeiconsIcon
                  icon={Tick02Icon}
                  className="size-4"
                  strokeWidth={2.5}
                />
              ) : null}
            </span>
            <ChosenRing
              on={palette === id}
              className="ring-foreground ring-2"
            />
          </RadioGroup.Item>
        );
      })}
    </RadioGroup.Root>
  );
}

function WallpaperSource() {
  const t = useT();
  const automatic = useBackgroundStore((s) => s.value?.automatic === true);
  return automatic ? t("chatBackground.automatic") : null;
}

function ChosenColor() {
  const t = useT();
  const { palette } = usePalette();
  return (
    <span className="text-muted-foreground text-xs">
      {paletteName(palette, t("settings.appearance.palette.standard"))}
    </span>
  );
}

/** The background as it will be behind a chat. */
function WallpaperPreview() {
  const t = useT();
  return (
    <div className="wallpaper-preview relative mt-4 h-28 overflow-hidden rounded-xl border border-border bg-background sm:h-32">
      <ChatBackground />
      <div className="wallpaper-preview-content absolute inset-x-4 bottom-3 text-xs">
        <div className="wallpaper-preview-composer rounded-xl p-2.5">
          <span>{t("chatBackground.prompt")}</span>
        </div>
      </div>
    </div>
  );
}

function Wallpapers() {
  const t = useT();
  const thumbs = useThumbnails();
  const hasImage = useBackgroundStore((s) => s.value !== null);
  const automatic = useBackgroundStore((s) => s.value?.automatic === true);
  const { palette } = usePalette();
  const colors = COLOR_THEMES[palette].dark;
  const busy = useBackgroundStore((s) => s.busy);
  const [picked, setPicked] = useState<Backdrop>(hasImage ? "upload" : "none");
  const input = useRef<HTMLInputElement>(null);
  const current: Backdrop =
    automatic && !busy ? "automatic" : hasImage || busy ? picked : "none";

  const pickPreset = (preset: WallpaperPreset) => {
    setPicked(preset.id);
    const canvas = paintTo(WALLPAPER_W, WALLPAPER_H, preset);
    if (canvas) void setBackgroundCanvas(canvas);
  };

  return (
    <div className="grid grid-cols-5 gap-2 sm:grid-cols-9">
      <WallpaperTile
        active={current === "automatic"}
        label={t("chatBackground.automatic")}
        onPick={() => void restoreAutomaticBackground()}
      >
        <span
          className="absolute inset-0"
          style={{
            background: `linear-gradient(135deg, ${colors.background} 35%, ${colors.accent})`,
          }}
        />
        <HugeiconsIcon
          icon={PaintBoardIcon}
          className="relative size-4 text-white"
          strokeWidth={1.75}
        />
      </WallpaperTile>
      <WallpaperTile
        active={current === "none"}
        label={t("onboarding.scene.none")}
        onPick={() => {
          setPicked("none");
          void resetChatBackground();
        }}
      >
        <span className="bg-muted absolute inset-0" />
        <HugeiconsIcon
          icon={UnavailableIcon}
          className="text-muted-foreground relative size-4"
          strokeWidth={1.75}
        />
      </WallpaperTile>
      {WALLPAPER_PRESETS.map((preset) => (
        <WallpaperTile
          key={preset.id}
          active={current === preset.id}
          label={t(`onboarding.scene.${preset.id}`)}
          busy={busy && picked === preset.id}
          onPick={() => pickPreset(preset)}
        >
          {thumbs[preset.id] ? (
            <img
              alt=""
              src={thumbs[preset.id]}
              className="absolute inset-0 size-full object-cover"
            />
          ) : (
            <span
              className="absolute inset-0"
              style={{ backgroundColor: preset.base }}
            />
          )}
        </WallpaperTile>
      ))}
      <WallpaperTile
        active={current === "upload"}
        label={t("onboarding.scene.upload")}
        busy={busy && picked === "upload"}
        onPick={() => input.current?.click()}
      >
        <span className="bg-muted absolute inset-0" />
        <HugeiconsIcon
          icon={Upload01Icon}
          className="text-muted-foreground relative size-4"
          strokeWidth={1.75}
        />
      </WallpaperTile>
      <input
        ref={input}
        className="sr-only"
        tabIndex={-1}
        aria-hidden="true"
        type="file"
        accept="image/jpeg,image/png,image/webp"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (!file) return;
          setPicked("upload");
          void uploadBackgroundImage(file, DEFAULT_ADJUSTMENTS);
        }}
      />
    </div>
  );
}

function GlassSegmented({
  glass,
  onChange,
}: { glass: boolean; onChange: (glass: boolean) => void }) {
  const t = useT();
  const reduced = useReducedMotion();
  const options = [
    {
      value: false,
      label: t("onboarding.scene.solid"),
    },
    { value: true, label: t("onboarding.scene.glassOn") },
  ];
  return (
    <div className="hub-tab-toggle inline-flex h-8 shrink-0 items-center rounded-full [--hub-tab-track:color-mix(in_srgb,var(--foreground)_calc(6.5%*var(--contrast-wash-gain,1)),transparent)]">
      {options.map((opt) => {
        const active = glass === opt.value;
        return (
          <button
            key={opt.label}
            type="button"
            onClick={() => onChange(opt.value)}
            aria-pressed={active}
            className={cn(
              "relative flex h-8 items-center rounded-full px-3.5 text-xs font-medium transition-colors",
              active
                ? "text-foreground"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            {active ? (
              <motion.span
                layoutId="onboarding-glass-pill"
                className="hub-tab-toggle-pill absolute inset-0 rounded-full"
                transition={
                  reduced
                    ? { duration: 0 }
                    : { type: "spring", stiffness: 500, damping: 35, mass: 0.5 }
                }
              />
            ) : null}
            <span className="relative z-10">{opt.label}</span>
          </button>
        );
      })}
    </div>
  );
}

export function LookStep() {
  const t = useT();
  const { theme, setTheme } = useTheme();
  const { palette } = usePalette();
  const error = useBackgroundStore((s) => s.error);
  const material = useMaterialStore((s) => s.material);
  const setEnabled = useMaterialStore((s) => s.setEnabled);
  return (
    <div>
      <StepHeader
        title={t("onboarding.look.title")}
        body={t("onboarding.look.body")}
      />
      <div className="grid grid-cols-3 gap-4">
        {MODES.map((mode) => (
          <ModeCard
            key={mode.value}
            mode={mode}
            active={theme === mode.value}
            onPick={() => setTheme(mode.value)}
            colors={COLOR_THEMES[palette]}
          />
        ))}
      </div>
      <Group className="mt-8 space-y-6">
        <Row
          label={t("onboarding.look.color")}
          trailing={<ChosenColor />}
          below={<Swatches />}
        />
        <Row
          label={t("onboarding.scene.wallpaper")}
          description={
            error ? (
              <span className="text-destructive">
                {t("onboarding.scene.error")}
              </span>
            ) : (
              <WallpaperSource />
            )
          }
          below={
            <>
              <Wallpapers />
              <WallpaperPreview />
            </>
          }
        />
        <Row
          label={
            <span className="flex items-center gap-2">
              {t("chatBackground.glassTheme")}
              <Badge variant="accent">{t("shell.beta")}</Badge>
            </span>
          }
          trailing={
            <GlassSegmented
              glass={material !== "solid"}
              onChange={setEnabled}
            />
          }
        />
      </Group>
    </div>
  );
}
