// SPDX-License-Identifier: AGPL-3.0-only

import { MONITOR_REFRESH_OPTIONS_MS } from "@/components/monitor-refresh";
import {
  loadPercentOf,
  memoryMovedLikeAModel,
  sidebarStatusView,
} from "@/components/sidebar-status-view";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import {
  getInferenceStatus,
  getLoadProgress,
} from "@/features/chat/api/chat-api";
import { parseExternalModelId } from "@/features/chat/external-providers";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { modelDisplayName } from "@/features/hub/lib/model-identity";
import {
  describeInferenceStatus,
  type LoadedModelEntry,
} from "@/features/loaded-models/loaded-models-sources";
import { subscribeModelLifecycle } from "@/lib/model-lifecycle-events";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { gpuMemoryDisplay } from "@/hooks/gpu-memory-display";
import {
  aggregateGpuMemoryTotalGb,
  resolveGpuVramUsedGb,
} from "@/hooks/gpu-vram";
import { useSystemInfo } from "@/hooks/use-system";
import { type TranslationKey, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { useCallback, useEffect, useRef, useState } from "react";

// The slowest rate the resource monitor offers: this box is always on screen.
const POLL_MS =
  MONITOR_REFRESH_OPTIONS_MS[MONITOR_REFRESH_OPTIONS_MS.length - 1];
const LOAD_POLL_MS = 1500;
const LOAD_REREAD_MS = 3000;

const STATE_LABEL = {
  offline: "shell.statusBox.offline",
  connecting: "shell.statusBox.connecting",
  loading: "shell.statusBox.loading",
  generating: "shell.statusBox.generating",
  ready: "shell.statusBox.ready",
  setAside: "shell.statusBox.setAside",
  taken: "shell.statusBox.taken",
  noModel: "shell.statusBox.noModel",
} as const satisfies Record<string, TranslationKey>;

const DOT = {
  off: "bg-destructive",
  idle: "bg-muted-foreground/60",
  ready: "bg-emerald-500",
  busy: "ganjalf-status-busy bg-primary",
};

/** What the chat runtime holds. Read on events only: an idle page asks nothing more of the server. */
function useChatModels(readKey: number) {
  const [entries, setEntries] = useState<LoadedModelEntry[]>([]);
  const [setAside, setSetAside] = useState<string | null>(null);
  const [taken, setTaken] = useState(false);
  // Images, video and audio announce their loads too; those runtimes are not asked.
  const [incoming, setIncoming] = useState<string | null>(null);
  const latest = useRef(0);
  const read = useCallback(() => {
    latest.current += 1;
    const mine = latest.current;
    void getInferenceStatus()
      .then((status) => {
        if (mine === latest.current) {
          setEntries(describeInferenceStatus(status));
          setSetAside(status.chat_set_aside ?? null);
          setTaken(Boolean(status.chat_taken_for));
        }
      })
      .catch(() => undefined);
  }, []);
  useEffect(() => {
    read();
    const onWake = () => {
      if (!document.hidden) read();
    };
    document.addEventListener("visibilitychange", onWake);
    const unsubscribe = subscribeModelLifecycle((change) => {
      setIncoming(change.loading ? change.model : null);
      if (!change.loading && change.runtime === "chat") read();
    });
    return () => {
      latest.current += 1;
      document.removeEventListener("visibilitychange", onWake);
      unsubscribe();
    };
  }, [read]);
  useEffect(() => {
    if (readKey > 0) read();
  }, [readKey, read]);
  // A load started elsewhere ends without an event here.
  const waiting =
    setAside !== null || entries.some((entry) => entry.loading);
  useEffect(() => {
    if (!waiting) return;
    const timer = window.setInterval(read, LOAD_REREAD_MS);
    return () => window.clearInterval(timer);
  }, [waiting, read]);
  return { entries, incoming, waiting, setAside, taken };
}

function useLoadPercent(loading: boolean): number | null {
  const [percent, setPercent] = useState<number | null>(null);
  useEffect(() => {
    if (!loading) return;
    let stopped = false;
    let timer: number | null = null;
    const read = () => {
      void getLoadProgress()
        .then((progress) => {
          if (!stopped) setPercent(loadPercentOf(progress));
        })
        .catch(() => undefined)
        .finally(() => {
          if (!stopped) timer = window.setTimeout(read, LOAD_POLL_MS);
        });
    };
    read();
    return () => {
      stopped = true;
      if (timer !== null) window.clearTimeout(timer);
      setPercent(null);
    };
  }, [loading]);
  return loading ? percent : null;
}

/** Counts the jumps in held memory. The models are read again on each, not on a timer. */
function useMemoryStep(vramGb: number | null, serverGb: number | null): number {
  const last = useRef<(number | null)[]>([null, null]);
  const [step, setStep] = useState(0);
  useEffect(() => {
    const now = [vramGb, serverGb];
    if (!memoryMovedLikeAModel(last.current, now)) return;
    // The first reading is where counting starts, not a jump.
    const first = last.current.every((value) => value === null);
    last.current = now;
    if (!first) setStep((value) => value + 1);
  }, [vramGb, serverGb]);
  return step;
}

function Meter({
  label,
  percent,
  detail,
}: {
  label: string;
  percent: number | null;
  detail: string;
}) {
  return (
    <span className="flex min-w-0 flex-1 flex-col gap-1" title={detail}>
      <span className="flex items-baseline justify-between gap-1 text-ui-10 leading-none text-muted-foreground">
        <span>{label}</span>
        <span className="tabular-nums">
          {percent === null ? "--" : `${Math.round(percent)}%`}
        </span>
      </span>
      <span className="block h-1 overflow-hidden rounded-full bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)]">
        <span
          className={cn(
            "block h-full rounded-full transition-[width] duration-500 motion-reduce:transition-none",
            percent !== null && percent >= 90 ? "bg-amber-500" : "bg-primary",
          )}
          style={{ width: `${percent ?? 0}%` }}
        />
      </span>
    </span>
  );
}

const share = (used: number, total: number) =>
  total > 0 ? Math.min(100, Math.max(0, (used / total) * 100)) : null;
const amount = (used: number, total: number) =>
  `${used.toFixed(1)} / ${total.toFixed(1)} GB`;

/** Always in the sidebar's foot: the model in use, what the server is doing, and what it takes. */
export function SidebarStatus({
  generating,
  onOpen,
}: {
  generating: boolean;
  onOpen?: () => void;
}) {
  const t = useT();
  const system = useSystemInfo({ pollMs: POLL_MS });
  const known = system.status === "ready";
  const gpu = system.gpu?.available
    ? system.gpu
    : (system.inference_gpu ?? system.gpu);
  const display = gpuMemoryDisplay(gpu);
  const vramTotal = gpu?.available
    ? aggregateGpuMemoryTotalGb(display.usageDevices)
    : 0;
  const vramUsed = resolveGpuVramUsedGb(display.usageGpu);
  const treeMb = system.memory?.process_tree_used_mb;
  const readKey = useMemoryStep(
    known ? vramUsed : null,
    known && treeMb !== undefined ? treeMb / 1024 : null,
  );
  const { entries, incoming, waiting, setAside, taken } = useChatModels(readKey);
  const modelLoading = useChatRuntimeStore((s) => s.modelLoading);
  const pick = useChatRuntimeStore((s) => s.loadingModelPick?.id ?? "");
  const checkpoint = useChatRuntimeStore((s) => s.params.checkpoint);
  const loadPercent = useLoadPercent(modelLoading || waiting);
  const remote = parseExternalModelId(checkpoint);

  const arriving = modelLoading
    ? pick
    : (entries.find((entry) => entry.loading)?.name ?? incoming);
  const loading = arriving === null ? null : modelDisplayName(arriving);
  const view = sidebarStatusView({
    // Not answered yet is a server starting up; only one that answered before can be lost.
    offline: system.stale === true,
    connecting: system.status !== "ready",
    loadingModel: loading,
    loadPercent,
    generating,
    loadedModels: entries
      .filter((entry) => !entry.loading && !entry.inactive)
      .map((entry) => entry.label ?? modelDisplayName(entry.name)),
    remoteModel: remote ? modelDisplayName(remote.modelId) : null,
    setAside: setAside === null ? null : modelDisplayName(setAside),
    taken,
  });

  const ramTotal = system.memory?.total_gb ?? 0;
  const ramUsed = Math.max(0, ramTotal - (system.memory?.available_gb ?? 0));

  const stateLabel = t(STATE_LABEL[view.state]);
  const stateLine =
    view.percent === null ? stateLabel : `${stateLabel} · ${view.percent}%`;
  // Until the server answers, whether a model is loaded is not known.
  const title =
    view.model ??
    (view.state === "offline" || view.state === "connecting"
      ? stateLabel
      : t("shell.statusBox.noModel"));
  const summary = [
    view.model ? `${view.model}: ${stateLine}` : stateLine,
    vramTotal > 0 && vramUsed !== null
      ? `VRAM ${amount(vramUsed, vramTotal)}`
      : null,
    known ? `RAM ${amount(ramUsed, ramTotal)}` : null,
  ].filter((line): line is string => line !== null);

  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          data-testid="sidebar-status"
          data-state-name={view.state}
          aria-label={`${t("shell.statusBox.label")}. ${summary.join(". ")}`}
          onClick={() => {
            useSettingsDialogStore.getState().openDialog("resources");
            onOpen?.();
          }}
          className="flex w-full flex-col gap-2 rounded-[14px] border border-border/60 bg-[color-mix(in_oklab,var(--foreground)_calc(3%*var(--contrast-wash-gain,1)),transparent)] px-2.5 py-2 text-left transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(7%*var(--contrast-wash-gain,1)),transparent)] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring group-data-[collapsible=icon]:mx-auto group-data-[collapsible=icon]:size-7 group-data-[collapsible=icon]:items-center group-data-[collapsible=icon]:justify-center group-data-[collapsible=icon]:rounded-full group-data-[collapsible=icon]:p-0"
        >
          <span className="flex min-w-0 items-center gap-2">
            <span
              aria-hidden="true"
              className={cn("size-2 shrink-0 rounded-full", DOT[view.tone])}
            />
            <span className="flex min-w-0 flex-1 flex-col gap-0.5 leading-tight group-data-[collapsible=icon]:hidden">
              <span className="flex min-w-0 items-center gap-1">
                <span className="truncate text-ui-12 font-medium text-nav-fg">
                  {title}
                </span>
                {view.others > 0 && (
                  <span className="shrink-0 text-ui-10 text-muted-foreground">
                    +{view.others}
                  </span>
                )}
              </span>
              {title !== stateLabel && (
                <span className="truncate text-ui-11 text-muted-foreground">
                  {stateLine}
                </span>
              )}
            </span>
          </span>
          {view.state === "loading" && (
            <span
              aria-hidden="true"
              data-indeterminate={view.percent === null ? "true" : undefined}
              className="ganjalf-load-bar block h-1 overflow-hidden rounded-full bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)] group-data-[collapsible=icon]:hidden"
            >
              <span
                className="block h-full rounded-full bg-primary"
                style={
                  view.percent === null
                    ? undefined
                    : { width: `${view.percent}%` }
                }
              />
            </span>
          )}
          <span
            aria-hidden="true"
            className="flex min-w-0 gap-3 group-data-[collapsible=icon]:hidden"
          >
            {vramTotal > 0 && (
              <Meter
                label="VRAM"
                percent={vramUsed === null ? null : share(vramUsed, vramTotal)}
                detail={
                  vramUsed === null ? "VRAM" : amount(vramUsed, vramTotal)
                }
              />
            )}
            <Meter
              label="RAM"
              percent={known ? share(ramUsed, ramTotal) : null}
              detail={known ? amount(ramUsed, ramTotal) : "RAM"}
            />
            <Meter
              label="CPU"
              percent={known ? (system.cpu?.usage_percent ?? null) : null}
              detail="CPU"
            />
          </span>
        </button>
      </TooltipTrigger>
      <TooltipContent
        side="right"
        sideOffset={8}
        className="tooltip-compact flex flex-col items-start gap-0.5"
      >
        {summary.map((line) => (
          <span key={line}>{line}</span>
        ))}
        <span className="opacity-70">{t("shell.statusBox.open")}</span>
      </TooltipContent>
    </Tooltip>
  );
}
