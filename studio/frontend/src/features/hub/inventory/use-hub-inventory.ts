// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type ManagedDownload,
  clearCompletedInventoryHint,
  downloadInventoryHintKind,
  useDownloadManagerStore,
} from "@/features/hub/download-manager";
import { useHfTokenStore } from "@/features/hub/stores/hf-token-store";
import { useCallback, useEffect, useMemo, useRef } from "react";
import type { LocalModelInfo } from "./api";
import {
  activeDownloadRepoKeys,
  dedupeSameSourceHubCacheRows,
  markDownloadingRows,
  partialSetFromRows,
} from "./inventory-dedupe";
import {
  type PendingHintReconciliationCommit,
  pendingHintReconciliationNeedsCommit,
  pendingInventoryHintsEqual,
  pendingWithInventoryHints,
  reconcileInventoryHints,
  useInventoryHintStore,
} from "./inventory-hint-store";
import {
  type PendingInventoryHints,
  inventoryHintKey,
  nextInventoryHintExpiryDelay,
  repoKey,
} from "./inventory-hints";
import { resolveInventorySettlement } from "./inventory-settlement";
import type {
  CachedInventoryRow,
  InventoryHint,
  LocalInventoryRow,
} from "./types";
import {
  type DeviceInventorySource,
  useDeviceInventorySources,
} from "./use-device-inventory";
import {
  buildCachedInventoryRow,
  buildLocalInventoryRows,
  cachedInventoryId,
  withUmbrellaFolderRows,
} from "./view-models";
import {
  INVENTORY_FRESHNESS_WINDOW_MS,
  isInventoryStampFresh,
} from "./inventory-freshness";

export interface HubInventory {
  cachedRows: CachedInventoryRow[];
  localRows: LocalInventoryRow[];
  /** Complete hf_cache GGUF load ids from before dedupe, which can drop a snapshot's GGUF row. */
  hfCacheGgufLoadIds: ReadonlySet<string>;
  availableSet: Set<string>;
  partialSet: Set<string>;
  downloadingSet: Set<string>;
  downloadedReady: boolean;
  inventorySettled: boolean;
  inventoryError: boolean;
  inventoryWarning: boolean;
  /** When the oldest of the latest confirmed Hub cache fetches was sent; null until each has one. */
  hubCacheRefreshStartedAt: number | null;
  refreshInventory: () => Promise<void>;
  refreshInventoryIfOlderThan: (maxAgeMs: number) => Promise<void>;
}

type HubInventoryOptions = {
  enabled?: boolean;
  includeLocal?: boolean;
  /** Also list Studio's own fine-tunes and exports (the Hub's On Device list). */
  includeUnslothModels?: boolean;
  includeUmbrellaFolders?: boolean;
};

const MODEL_HUB_CACHE_SOURCES = [
  "cachedGguf",
  "cachedModels",
] as const satisfies readonly DeviceInventorySource[];

const LOCAL_MODEL_INVENTORY_SOURCE = [
  "localModels",
] as const satisfies readonly DeviceInventorySource[];

const EMPTY_UNSLOTH_ROWS: LocalModelInfo[] = [];

const UNSLOTH_MODEL_INVENTORY_SOURCE = [
  "unslothModels",
] as const satisfies readonly DeviceInventorySource[];

type LiveInventoryJob = Pick<
  ManagedDownload,
  | "kind"
  | "repoId"
  | "variant"
  | "inventoryKind"
  | "state"
  | "startedAt"
> & {
  displayBytes: number;
};

function compareCachedRows(
  a: CachedInventoryRow,
  b: CachedInventoryRow,
): number {
  if (Boolean(a.partial) !== Boolean(b.partial)) return a.partial ? 1 : -1;
  return a.repoId.localeCompare(b.repoId);
}

function isReadyForDisplay(source: {
  error: string | null;
  loading: boolean;
  ready: boolean;
  rows: readonly unknown[];
}): boolean {
  if (source.error !== null) return true;
  if (!source.ready) return false;
  return !(source.loading && source.rows.length === 0);
}

function hasUnreadyFailure(source: {
  error: string | null;
  ready: boolean;
}): boolean {
  return source.error !== null && !source.ready;
}

function liveInventoryRank(job: ManagedDownload): number {
  if (job.state === "running" || job.state === "cancelling") return 2;
  if (job.state === "cancelled" || job.state === "error") return 1;
  return 0;
}

export function liveInventorySelectionKey(
  job: Pick<ManagedDownload, "kind" | "repoId" | "variant" | "inventoryKind">,
): string {
  return inventoryHintKey(
    downloadInventoryHintKind(job.variant, job.inventoryKind),
    job.repoId,
  );
}

export function observedKeyProtections(
  jobs: Record<string, ManagedDownload>,
): Record<InventoryHint["kind"], Set<string>> {
  const keys: Record<InventoryHint["kind"], Set<string>> = {
    model: new Set(),
    gguf: new Set(),
  };
  for (const job of Object.values(jobs)) {
    if (
      job.external ||
      (job.state !== "running" &&
        job.state !== "cancelling" &&
        job.state !== "complete")
    ) {
      continue;
    }
    keys[
      downloadInventoryHintKind(job.variant, job.inventoryKind)
    ].add(repoKey(job.repoId));
  }
  return keys;
}

function shouldSurfaceLiveJob(job: ManagedDownload): boolean {
  if (job.state === "running" || job.state === "cancelling") return true;
  if (job.state !== "cancelled" && job.state !== "error") return false;
  if (job.retained) return false;
  return Math.max(job.downloadedBytes, job.completedBytes) > 0;
}

function liveJobDisplayBytes(job: ManagedDownload): number {
  if (job.expectedBytes > 0) return job.expectedBytes;
  if (job.state === "running" || job.state === "cancelling") return 0;
  return Math.max(job.downloadedBytes, job.completedBytes, 0);
}

export function createLiveInventoryJobsSelector(): (state: {
  jobs: Record<string, ManagedDownload>;
}) => LiveInventoryJob[] {
  let cache: { signature: string; jobs: LiveInventoryJob[] } = {
    signature: "",
    jobs: [],
  };
  return (state) => {
    const selectedByRepoAndKind = new Map<string, ManagedDownload>();
    for (const job of Object.values(state.jobs)) {
      if (!shouldSurfaceLiveJob(job)) continue;
      if (!repoKey(job.repoId)) continue;
      const selectionKey = liveInventorySelectionKey(job);
      const current = selectedByRepoAndKind.get(selectionKey);
      if (
        !current ||
        liveInventoryRank(job) > liveInventoryRank(current) ||
        (liveInventoryRank(job) === liveInventoryRank(current) &&
          job.startedAt > current.startedAt)
      ) {
        selectedByRepoAndKind.set(selectionKey, job);
      }
    }
    const jobs = [...selectedByRepoAndKind.values()]
      .map((job) => ({
        kind: job.kind,
        repoId: job.repoId,
        variant: job.variant,
        inventoryKind: job.inventoryKind,
        state: job.state,
        startedAt: job.startedAt,
        displayBytes: liveJobDisplayBytes(job),
      }))
      .sort(
        (a, b) =>
          repoKey(a.repoId).localeCompare(repoKey(b.repoId)) ||
          liveInventorySelectionKey(a).localeCompare(
            liveInventorySelectionKey(b),
          ),
      );
    const signature = jobs
      .map(
        (job) =>
          `${job.kind}\u0001${job.repoId.toLowerCase()}\u0001${job.variant ?? ""}\u0001${job.inventoryKind ?? ""}\u0001${job.state}\u0001${job.startedAt}\u0001${job.displayBytes}`,
      )
      .join("\u0002");
    if (signature === cache.signature) return cache.jobs;
    cache = { signature, jobs };
    return jobs;
  };
}

function liveDownloadInventoryRows(
  jobs: readonly LiveInventoryJob[],
): CachedInventoryRow[] {
  return jobs.map((job) => {
    const inventoryKind = downloadInventoryHintKind(job.variant, job.inventoryKind);
    const modelFormat = inventoryKind === "gguf" ? "gguf" : "safetensors";
    return {
      ...buildCachedInventoryRow(
        {
          repo_id: job.repoId,
          inventory_id: cachedInventoryId(modelFormat, job.repoId),
          load_id: job.repoId,
          model_format: modelFormat,
          size_bytes: job.displayBytes,
          last_modified: job.startedAt,
          partial: true,
          partial_transport: null,
          optimistic: true,
        },
        modelFormat,
      ),
      liveDownload: true,
    };
  });
}

export function useHubInventory(
  options: HubInventoryOptions = {},
): HubInventory {
  const hfToken = useHfTokenStore((state) => state.token) || undefined;
  const enabled = options.enabled ?? true;
  const includeLocal = options.includeLocal ?? true;
  const includeUmbrellaFolders = options.includeUmbrellaFolders ?? false;
  const modelInventory = useDeviceInventorySources(MODEL_HUB_CACHE_SOURCES, {
    hfToken,
    enabled,
  });
  const localModelInventory = useDeviceInventorySources(
    LOCAL_MODEL_INVENTORY_SOURCE,
    {
      hfToken,
      enabled: enabled && includeLocal,
    },
  );
  const includeUnslothModels = options.includeUnslothModels ?? false;
  // Best effort: a failed scan of Studio's outputs never holds back or fails the rest.
  const unslothModelInventory = useDeviceInventorySources(
    UNSLOTH_MODEL_INVENTORY_SOURCE,
    {
      hfToken,
      enabled: enabled && includeLocal && includeUnslothModels,
    },
  );
  const cachedGgufSource = modelInventory.cachedGguf;
  const cachedModelsSource = modelInventory.cachedModels;
  const localModelsSource = localModelInventory.localModels;
  const refreshModelInventory = modelInventory.refresh;
  const refreshLocalModelInventory = localModelInventory.refresh;
  const refreshUnslothModelInventory = unslothModelInventory.refresh;
  // Training and export finish elsewhere without bumping the inventory version, so each visit rescans.
  const unslothModelsEnabled = enabled && includeLocal && includeUnslothModels;
  useEffect(() => {
    if (unslothModelsEnabled) {
      refreshUnslothModelInventory().catch(() => undefined);
    }
  }, [unslothModelsEnabled, refreshUnslothModelInventory]);
  const refreshModelInventoryIfOlderThan = modelInventory.refreshIfOlderThan;
  const refreshLocalModelInventoryIfOlderThan =
    localModelInventory.refreshIfOlderThan;
  const pendingHints = useInventoryHintStore((state) => state.pending);
  const observedInventoryKeys = useInventoryHintStore(
    (state) => state.observedKeys,
  );
  const pruneExpiredPendingHints = useInventoryHintStore(
    (state) => state.pruneExpiredHints,
  );
  const commitPendingHintReconciliations = useInventoryHintStore(
    (state) => state.commitReconciliations,
  );
  const completedHints = useDownloadManagerStore(
    (state) => state.completedInventoryHints,
  );
  const selectLiveInventoryJobs = useMemo(
    () => createLiveInventoryJobsSelector(),
    [],
  );
  const liveInventoryJobs = useDownloadManagerStore(selectLiveInventoryJobs);
  const pendingForRenderRef = useRef<PendingInventoryHints | null>(null);

  const pendingForRenderNext = useMemo(
    () => pendingWithInventoryHints(pendingHints, completedHints),
    [completedHints, pendingHints],
  );
  const pendingForRender = useMemo(() => {
    const current = pendingForRenderRef.current;
    if (current && pendingInventoryHintsEqual(current, pendingForRenderNext)) {
      return current;
    }
    return pendingForRenderNext;
  }, [pendingForRenderNext]);

  useEffect(() => {
    const current = pendingForRenderRef.current;
    if (!current || !pendingInventoryHintsEqual(current, pendingForRender)) {
      pendingForRenderRef.current = pendingForRender;
    }
  }, [pendingForRender]);

  useEffect(() => {
    const delay = nextInventoryHintExpiryDelay(pendingHints);
    if (delay === null) {
      return;
    }
    if (typeof window === "undefined") {
      pruneExpiredPendingHints();
      return;
    }
    const timer = window.setTimeout(pruneExpiredPendingHints, delay + 1);
    return () => window.clearTimeout(timer);
  }, [pendingHints, pruneExpiredPendingHints]);

  const cachedGgufReconciliation = useMemo(
    () =>
      reconcileInventoryHints({
        pending: pendingForRender,
        kind: "gguf",
        rows: cachedGgufSource.rows,
        previouslyObserved: observedInventoryKeys.gguf,
        refreshStartedAt: cachedGgufSource.refreshStartedAt,
      }),
    [
      cachedGgufSource.rows,
      cachedGgufSource.refreshStartedAt,
      observedInventoryKeys.gguf,
      pendingForRender,
    ],
  );
  const cachedModelsReconciliation = useMemo(
    () =>
      reconcileInventoryHints({
        pending: pendingForRender,
        kind: "model",
        rows: cachedModelsSource.rows,
        previouslyObserved: observedInventoryKeys.model,
        refreshStartedAt: cachedModelsSource.refreshStartedAt,
      }),
    [
      cachedModelsSource.rows,
      cachedModelsSource.refreshStartedAt,
      observedInventoryKeys.model,
      pendingForRender,
    ],
  );

  useEffect(() => {
    const protectedObservedKeys = observedKeyProtections(
      useDownloadManagerStore.getState().jobs,
    );
    const reconciliations: PendingHintReconciliationCommit[] = [
      {
        kind: "gguf",
        protectedObservedKeys: protectedObservedKeys.gguf,
        reconciliation: cachedGgufReconciliation,
      },
      {
        kind: "model",
        protectedObservedKeys: protectedObservedKeys.model,
        reconciliation: cachedModelsReconciliation,
      },
    ];
    if (
      completedHints.length === 0 &&
      !reconciliations.some((commit) =>
        pendingHintReconciliationNeedsCommit(
          pendingForRender,
          observedInventoryKeys,
          commit,
        ),
      )
    ) {
      return;
    }
    const completedHintsToSuppress = commitPendingHintReconciliations(
      completedHints,
      pendingForRender,
      reconciliations,
    );
    for (const hint of completedHintsToSuppress) {
      clearCompletedInventoryHint(hint);
    }
  }, [
    completedHints,
    commitPendingHintReconciliations,
    pendingForRender,
    observedInventoryKeys,
    cachedGgufReconciliation,
    cachedModelsReconciliation,
  ]);

  const cachedGguf = cachedGgufReconciliation.rows;
  const cachedModels = cachedModelsReconciliation.rows;
  const liveDownloadRows = useMemo(
    () => liveDownloadInventoryRows(liveInventoryJobs),
    [liveInventoryJobs],
  );

  const cachedModelRows = useMemo<CachedInventoryRow[]>(
    () =>
      [
        ...liveDownloadRows,
        ...withUmbrellaFolderRows(
          cachedGguf.map((row) => buildCachedInventoryRow(row, "gguf")),
          includeUmbrellaFolders,
        ),
        ...cachedModels.map((row) =>
          buildCachedInventoryRow(row, "safetensors"),
        ),
      ].sort(compareCachedRows),
    [
      cachedGguf,
      cachedModels,
      includeUmbrellaFolders,
      liveDownloadRows,
    ],
  );

  const unslothModelRows = includeUnslothModels
    ? unslothModelInventory.unslothModels.rows
    : EMPTY_UNSLOTH_ROWS;
  const localRows = useMemo(
    () =>
      buildLocalInventoryRows(
        unslothModelRows.length > 0
          ? [...localModelsSource.rows, ...unslothModelRows]
          : localModelsSource.rows,
      ),
    [localModelsSource.rows, unslothModelRows],
  );

  const hfCacheGgufLoadIds = useMemo(
    () =>
      new Set(
        localRows
          .filter((row) => row.source === "hf_cache" && row.modelFormat === "gguf" && !row.partial)
          .map((row) => row.loadId),
      ),
    [localRows],
  );

  const dedupedModelInventory = useMemo(
    () =>
      dedupeSameSourceHubCacheRows({
        cachedRows: cachedModelRows,
        localRows,
      }),
    [cachedModelRows, localRows],
  );

  const downloadingSet = useMemo(
    () => activeDownloadRepoKeys(liveInventoryJobs),
    [liveInventoryJobs],
  );
  const cachedRows = useMemo(
    () =>
      markDownloadingRows(
        dedupedModelInventory.cachedRows,
        (row) => row.repoId,
        downloadingSet,
      ),
    [dedupedModelInventory.cachedRows, downloadingSet],
  );
  const effectiveLocalRows = useMemo(
    () =>
      markDownloadingRows(
        dedupedModelInventory.localRows,
        (row) => row.repoId,
        downloadingSet,
      ),
    [dedupedModelInventory.localRows, downloadingSet],
  );

  const availableSet = useMemo(() => {
    const set = new Set<string>();
    for (const row of cachedRows) {
      if (!row.companionPrefetch) set.add(row.repoId.toLowerCase());
    }
    for (const row of effectiveLocalRows) {
      if (row.repoId && !row.companionPrefetch) set.add(row.repoId.toLowerCase());
    }
    return set;
  }, [cachedRows, effectiveLocalRows]);

  const partialSet = useMemo(() => {
    return partialSetFromRows(
      [
        ...cachedRows.filter((row) => !row.companionPrefetch),
        ...effectiveLocalRows.filter((row) => !row.companionPrefetch),
      ],
      (row) => row.repoId,
    );
  }, [cachedRows, effectiveLocalRows]);

  const modelReady =
    isReadyForDisplay(cachedGgufSource) &&
    isReadyForDisplay(cachedModelsSource) &&
    (!includeLocal || isReadyForDisplay(localModelsSource));
  const inventoryFailed = Boolean(
    cachedGgufSource.error ||
      cachedModelsSource.error ||
      (includeLocal && localModelsSource.error),
  );
  const hasUnreadyInventoryFailure =
    hasUnreadyFailure(cachedGgufSource) ||
    hasUnreadyFailure(cachedModelsSource) ||
    (includeLocal && hasUnreadyFailure(localModelsSource));
  const inventoryWarning =
    inventoryFailed && (cachedRows.length > 0 || effectiveLocalRows.length > 0);

  const refreshDeviceInventory = useCallback(async () => {
    await Promise.all([
      refreshModelInventory(),
      ...(includeLocal ? [refreshLocalModelInventory()] : []),
      ...(includeLocal && includeUnslothModels
        ? [refreshUnslothModelInventory().catch(() => undefined)]
        : []),
    ]);
  }, [
    includeLocal,
    includeUnslothModels,
    refreshUnslothModelInventory,
    refreshLocalModelInventory,
    refreshModelInventory,
  ]);
  const refreshInventory = useCallback(async () => {
    await refreshDeviceInventory();
  }, [refreshDeviceInventory]);
  const refreshInventoryIfOlderThan = useCallback(
    async (maxAgeMs: number) => {
      await Promise.all([
        refreshModelInventoryIfOlderThan(maxAgeMs),
        ...(includeLocal
          ? [refreshLocalModelInventoryIfOlderThan(maxAgeMs)]
          : []),
      ]);
    },
    [
      includeLocal,
      refreshLocalModelInventoryIfOlderThan,
      refreshModelInventoryIfOlderThan,
    ],
  );
  const downloadedReady = modelReady;
  const hasInventoryRows =
    cachedRows.length > 0 || effectiveLocalRows.length > 0;
  const hasActiveEmptyRefresh =
    cachedGgufSource.loading ||
    cachedModelsSource.loading ||
    (includeLocal && localModelsSource.loading);
  const relevantInventorySources = [
    cachedGgufSource,
    cachedModelsSource,
    ...(includeLocal ? [localModelsSource] : []),
  ];
  const now = Date.now();
  const emptyRevalidationFresh = relevantInventorySources.every(
    (source) =>
      source.error === null &&
      isInventoryStampFresh(
        source.revalidatedAt,
        now,
        INVENTORY_FRESHNESS_WINDOW_MS,
      ),
  );
  const hubCacheStarts = [
    cachedGgufSource.refreshStartedAt,
    cachedModelsSource.refreshStartedAt,
  ];
  const hubCacheRefreshStartedAt = hubCacheStarts.some((start) => start === null)
    ? null
    : Math.min(...(hubCacheStarts as number[]));
  const { emptyRevalidationRequired, inventorySettled } =
    resolveInventorySettlement({
      downloadedReady,
      emptyRevalidationFresh,
      hasActiveEmptyRefresh,
      hasInventoryRows,
      hasUnreadyInventoryFailure,
      inventoryFailed,
    });

  useEffect(() => {
    if (!(enabled && emptyRevalidationRequired)) {
      return;
    }
    const timer = window.setTimeout(() => {
      void refreshDeviceInventory();
    }, 500);
    return () => window.clearTimeout(timer);
  }, [emptyRevalidationRequired, enabled, refreshDeviceInventory]);

  return {
    cachedRows,
    localRows: effectiveLocalRows,
    hfCacheGgufLoadIds,
    availableSet,
    partialSet,
    downloadingSet,
    downloadedReady,
    inventorySettled,
    inventoryError: inventoryFailed,
    inventoryWarning,
    hubCacheRefreshStartedAt,
    refreshInventory,
    refreshInventoryIfOlderThan,
  };
}
