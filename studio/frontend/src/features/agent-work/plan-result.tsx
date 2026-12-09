// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: what a plan came to: whether something shows that it works, which files it changed and the way
// back to how they were.

import { type ReactNode, useState } from "react";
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
import { Checkbox } from "@/components/ui/checkbox";
import { useT } from "@/i18n";
import { DownloadCancelledError } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { downloadRunReport, getRunDiff, getRunFiles, restoreRun } from "./api";
import { Disclosure, TextBlock } from "./disclosure";
import { useLive } from "./live";
import type { StepState } from "./plan-steps";
import { StepIcon } from "./step-status";
import type { AgentRun, PlanFile, Proof, RestoreReport } from "./types";

const PROOF_STATE: Record<Proof["state"], StepState> = {
  verified: "done",
  unverified: "verify",
  failed: "failed",
};

/** Finished and shown to work are two things, so this stands beside the plan's state. */
export function PlanProof({ run }: { run: AgentRun }) {
  const t = useT();
  const proof = run.checks?.verification;
  if (!proof || (run.status !== "completed" && run.status !== "failed")) return null;
  const comparison = run.checks?.comparison;
  return (
    <section className="flex gap-2.5 rounded-xl border border-border/60 p-3.5 text-ui-13" data-proof={proof.state}>
      <StepIcon state={PROOF_STATE[proof.state]} className="mt-px" />
      <div className="min-w-0 flex-1 space-y-2">
        <p className="font-medium">{t(`agentWork.proof.${proof.state}`)}</p>
        {(["regressions", "fixed", "preexisting"] as const).map((name) =>
          comparison?.[name]?.length ? (
            <div key={name}>
              <p className="text-ui-12 font-medium text-muted-foreground">{t(`agentWork.proof.${name}`)}</p>
              <ul className="text-ui-12">
                {comparison[name].map((test) => (
                  <li key={test}>
                    <code className="break-all">{test}</code>
                  </li>
                ))}
              </ul>
            </div>
          ) : null,
        )}
        {proof.reasons.length > 0 ? (
          <Disclosure label={t("agentWork.details")}>
            <TextBlock>{proof.reasons.join("\n")}</TextBlock>
          </Disclosure>
        ) : null}
      </div>
    </section>
  );
}

export function ReportDownload({ id }: { id: string }) {
  const t = useT();
  const get = (format: "markdown" | "json") =>
    downloadRunReport(id, format).catch((error: unknown) => {
      if (error instanceof DownloadCancelledError) return;
      toast.error(t("agentWork.actionFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    });
  return (
    <p className="flex flex-wrap items-center gap-2 text-ui-13">
      {t("agentWork.export")}
      <Button size="sm" variant="outline" onClick={() => void get("markdown")}>
        Markdown
      </Button>
      <Button size="sm" variant="outline" onClick={() => void get("json")}>
        JSON
      </Button>
    </p>
  );
}

function Diff({ id, path }: { id: string; path: string }) {
  const { data, error } = useLive(`diff:${id}:${path}`, () => getRunDiff(id, path), () => null, false);
  if (data === null) return error ? <p className="text-ui-12 text-destructive">{error}</p> : null;
  return <TextBlock mono>{data}</TextBlock>;
}

function Paths({ paths }: { paths: string[] }) {
  return (
    <ul className="max-h-40 overflow-y-auto text-ui-12">
      {paths.map((path) => (
        <li key={path}>
          <code className="break-all">{path}</code>
        </li>
      ))}
    </ul>
  );
}

interface Asking {
  paths?: string[];
  seen: RestoreReport;
}

function FileRow({
  run,
  file,
  outside,
  onRestore,
}: {
  run: AgentRun;
  file: PlanFile;
  outside: boolean;
  onRestore: () => void;
}) {
  const t = useT();
  const tasks = file.tasks.map((task) => task || t("agentWork.files.someone"));
  return (
    <li className="space-y-1 py-2">
      <div className="flex items-start gap-3 text-ui-13">
        <div className="min-w-0 flex-1">
          <code className="break-all">{file.path}</code>
          <p className="text-ui-12 text-muted-foreground">
            {[t(`agentWork.review.${file.change}`), ...tasks].join(" · ")}
            {outside ? (
              <span className="text-amber-700 dark:text-amber-300">{` · ${t("agentWork.files.outside")}`}</span>
            ) : null}
          </p>
        </div>
        {run.status === "running" ? null : (
          <Button size="sm" variant="ghost" onClick={onRestore}>
            {t("agentWork.files.restore")}
          </Button>
        )}
      </div>
      <Disclosure label={t("agentWork.details")}>
        <Diff id={run.id} path={file.path} />
      </Disclosure>
    </li>
  );
}

/** The files as they are now against how the plan found them. Putting them back is asked first, shows
 * what it would do, and can be undone. */
export function PlanFilesSection({ run }: { run: AgentRun }) {
  const t = useT();
  // The server looks through the whole folder for this, so a running plan is not asked every 2 seconds.
  const { data, refresh } = useLive(
    run.tasks.length > 0 ? `files:${run.id}:${run.status}` : null,
    () => getRunFiles(run.id),
    () => (run.status === "running" ? 15_000 : null),
    false,
  );
  const [asking, setAsking] = useState<Asking | null>(null);
  const [force, setForce] = useState(false);
  const [busy, setBusy] = useState(false);
  if (!data) return null;
  const { files } = data;
  if (files === null || files.length === 0) {
    // A plan that only read has nothing to say here.
    if (!run.checks?.verification) return null;
    return (
      <p className="text-ui-13 text-muted-foreground">
        {t(files === null ? "agentWork.files.unknown" : "agentWork.files.none")}
      </p>
    );
  }
  const outside = new Set(data.outsideScope?.map((item) => item.path) ?? []);

  async function act(work: () => Promise<void>) {
    setBusy(true);
    try {
      await work();
    } catch (error) {
      toast.error(t("agentWork.actionFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setBusy(false);
    }
  }
  const ask = (paths?: string[]) =>
    act(async () => {
      const seen = await restoreRun(run.id, { paths, dry_run: true });
      setForce(false);
      if (touched(seen).length + seen.conflicts.length === 0) toast(t("agentWork.files.nothing"));
      else setAsking({ paths, seen });
    });
  const restore = ({ paths }: Asking) =>
    act(async () => {
      const done = await restoreRun(run.id, { paths, force });
      setAsking(null);
      void refresh();
      const undo = done.undo_turn_id;
      const text = t("agentWork.files.done", { count: touched(done).length });
      if (done.errors.length > 0) toast.error(text, { description: done.errors.join("\n") });
      else if (undo === null) toast(t("agentWork.files.nothing"));
      else {
        toast.success(text, {
          action: {
            label: t("agentWork.files.undo"),
            onClick: () =>
              void act(async () => {
                await restoreRun(run.id, { undo });
                void refresh();
              }),
          },
        });
      }
    });

  let details: ReactNode = null;
  if (asking) {
    const goes = touched(asking.seen);
    details = (
      <div className="space-y-3 text-start">
        {goes.length > 0 ? (
          <div>
            <p>{t("agentWork.files.back", { count: goes.length })}</p>
            <Paths paths={goes} />
          </div>
        ) : null}
        {asking.seen.conflicts.length > 0 ? (
          <div className="space-y-2">
            <p>{t("agentWork.files.conflicts")}</p>
            <Paths paths={asking.seen.conflicts} />
            <label className="flex items-center gap-2">
              <Checkbox checked={force} onCheckedChange={(value) => setForce(value === true)} />
              {t("agentWork.files.force")}
            </label>
          </div>
        ) : null}
      </div>
    );
  }
  return (
    <section className="space-y-1">
      <div className="flex items-center justify-between gap-4">
        <h2 className="text-ui-14 font-semibold">{t("agentWork.files.title")}</h2>
        {run.status === "running" ? null : (
          <Button size="sm" variant="outline" disabled={busy} onClick={() => void ask()}>
            {t("agentWork.files.restoreAll")}
          </Button>
        )}
      </div>
      <ul className="divide-y divide-border/60">
        {files.map((file) => (
          <FileRow
            key={file.path}
            run={run}
            file={file}
            outside={outside.has(file.path)}
            onRestore={() => void ask([file.path])}
          />
        ))}
      </ul>
      <AlertDialog open={asking !== null} onOpenChange={(open) => !open && !busy && setAsking(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t("agentWork.files.confirm")}</AlertDialogTitle>
            <AlertDialogDescription asChild={true}>{details ?? <div />}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={busy}>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              disabled={busy || (asking !== null && touched(asking.seen).length === 0 && !force)}
              onClick={(event) => {
                event.preventDefault();
                if (asking) void restore(asking);
              }}
            >
              {t("agentWork.files.restore")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </section>
  );
}

function touched(report: RestoreReport): string[] {
  return [...report.restored, ...report.recreated, ...report.deleted].sort();
}
