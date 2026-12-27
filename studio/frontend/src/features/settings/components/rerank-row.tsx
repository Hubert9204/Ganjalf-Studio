// SPDX-License-Identifier: AGPL-3.0-only

import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { formatBytes } from "@/features/hub";
import {
  DOWNLOAD_KIND,
  downloadManager,
  jobKeyOf,
  scopedVariant,
  useDownloadManagerStore,
} from "@/features/hub/download-manager";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { type ReactElement, useCallback, useEffect, useState } from "react";
import {
  type RerankSettings,
  loadRerankSettings,
  updateRerankSettings,
} from "../api/rerank";
import { SettingsRow } from "./settings-row";

const SCOPE = "rag-rerank";
const POLL_MS = 5000;

/** Ganjalf: turns on the model that puts search results in order, and offers its download: nothing fetches it
 *  unasked. */
export function RerankRow(): ReactElement | null {
  const t = useT();
  const [settings, setSettings] = useState<RerankSettings | null>(null);
  const [saving, setSaving] = useState(false);

  const load = useCallback(() => {
    loadRerankSettings()
      .then(setSettings)
      .catch(() => undefined);
  }, []);
  useEffect(() => {
    load();
    const timer = window.setInterval(() => {
      if (!document.hidden) load();
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [load]);

  const repo = settings?.repo ?? null;
  const job = useDownloadManagerStore((state) =>
    repo
      ? (state.jobs[jobKeyOf(DOWNLOAD_KIND.MODEL, repo, scopedVariant(SCOPE))]?.state ?? null)
      : null,
  );
  const downloading = job === "running" || job === "cancelling";
  useEffect(() => {
    if (job === "complete") load();
  }, [job, load]);

  if (!settings) return null;

  const change = async (enabled: boolean) => {
    setSaving(true);
    try {
      setSettings(await updateRerankSettings(enabled));
    } catch (error) {
      toast.error(t("common.error"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setSaving(false);
    }
  };

  const download = async () => {
    if (!repo) return;
    try {
      const outcome = await downloadManager.requestStart({
        kind: DOWNLOAD_KIND.MODEL,
        repoId: repo,
        variant: scopedVariant(SCOPE),
        scopeId: SCOPE,
        files: [settings.file],
        inventoryKind: "gguf",
        expectedBytes: settings.downloadBytes ?? 0,
      });
      if (outcome === "started") {
        toast.success(t("settings.general.rag.downloading", { model: settings.file }));
      } else if (outcome === "conflict") {
        toast.info(t("settings.general.rag.downloadConflict"));
      } else if (outcome === "busy") {
        toast.info(t("settings.general.rag.downloadBusy"));
      } else {
        toast.error(t("settings.general.rag.downloadFailed"));
      }
    } catch (error) {
      toast.error(t("settings.general.rag.downloadFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    }
  };

  const status = downloading
    ? t("settings.general.rag.downloadingStatus")
    : settings.onDisk
      ? t(settings.loaded ? "settings.general.rag.loaded" : "settings.general.rag.onDevice")
      : settings.downloadBytes
        ? t("settings.general.rag.notDownloadedSized", {
            size: formatBytes(settings.downloadBytes),
          })
        : t("settings.general.rag.notDownloaded");
  const last = settings.last;

  return (
    <SettingsRow
      label={t("settings.general.rag.rerank.label")}
      description={
        <span className="flex flex-col gap-1">
          <span>
            {settings.locked
              ? t("settings.general.rag.deviceLocked", { name: "RAG_RERANK" })
              : t("settings.general.rag.rerank.description")}
          </span>
          <span>{status}</span>
          {last ? (
            <span>
              {last.why
                ? t("settings.general.rag.rerank.lastFailed", { why: last.why })
                : t("settings.general.rag.rerank.last", {
                    count: last.asked > last.read ? `${last.read}/${last.asked}` : last.read,
                    seconds: last.seconds,
                    device: (last.device ?? "").toUpperCase(),
                  })}
            </span>
          ) : null}
        </span>
      }
    >
      <div className="flex items-center gap-2">
        {settings.onDisk || !repo ? null : (
          <Button
            variant="outline"
            size="sm"
            disabled={downloading}
            onClick={() => void download()}
          >
            {downloading ? <Spinner /> : null}
            {t("settings.general.rag.download")}
          </Button>
        )}
        <Switch
          checked={settings.enabled && !settings.locked}
          disabled={saving || settings.locked}
          onCheckedChange={(on) => void change(on)}
          aria-label={t("settings.general.rag.rerank.label")}
        />
      </div>
    </SettingsRow>
  );
}
