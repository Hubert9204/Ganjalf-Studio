// SPDX-License-Identifier: AGPL-3.0-only

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { startBenchmark } from "@/features/agent-work/api";
import { useT } from "@/i18n";
import { DownloadCancelledError, downloadFile } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { useEffect, useId, useState } from "react";
import { type ReportCase, fetchReportCase, saveReportCase } from "./api";

const lines = (text: string) =>
  text
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);

/** Right, wrong, or for a person to tell: nothing is surely wrong and the rules could not decide. */
const outcome = ({ passed, missing, unwanted, undetermined }: ReportCase["runs"][number]) => {
  if (passed) return "answerReports.casePassed";
  return undetermined.length > 0 && missing.length + unwanted.length === 0
    ? "answerReports.caseUnsure"
    : "answerReports.caseFailed";
};

/** A reported answer as a question that can be asked again, and whether the answer is right this time. */
export function ReportCasePanel({ reportId }: { reportId: string }) {
  const t = useT();
  const id = useId();
  const [found, setFound] = useState<ReportCase | null>(null);
  const [question, setQuestion] = useState("");
  const [must, setMust] = useState("");
  const [mustNot, setMustNot] = useState("");
  const [busy, setBusy] = useState(false);
  // How many answers there were when the question was asked again: one more ends the wait.
  const [waiting, setWaiting] = useState<number | null>(null);

  const failed = (reason: unknown) => {
    if (!(reason instanceof DownloadCancelledError)) {
      toast.error(reason instanceof Error ? reason.message : String(reason));
    }
  };
  const show = (next: ReportCase) => {
    setFound(next);
    setQuestion(next.case.question);
    setMust(next.case.must.join("\n"));
    setMustNot(next.case.mustNot.join("\n"));
  };
  // biome-ignore lint/correctness/useExhaustiveDependencies: loaded once for each report
  useEffect(() => {
    let gone = false;
    fetchReportCase(reportId)
      .then((next) => !gone && show(next))
      .catch((reason) => !gone && failed(reason));
    return () => {
      gone = true;
    };
  }, [reportId]);
  useEffect(() => {
    if (waiting === null) return;
    const timer = setInterval(() => {
      fetchReportCase(reportId)
        .then((next) => {
          if (next.runs.length <= waiting) return;
          setFound(next);
          setWaiting(null);
        })
        .catch(() => undefined);
    }, 4000);
    return () => clearInterval(timer);
  }, [reportId, waiting]);

  if (!found) return null;
  const changed =
    !found.saved ||
    question !== found.case.question ||
    must !== found.case.must.join("\n") ||
    mustNot !== found.case.mustNot.join("\n");
  const run = async (action: () => Promise<unknown>) => {
    setBusy(true);
    try {
      await action();
    } catch (reason) {
      failed(reason);
    } finally {
      setBusy(false);
    }
  };
  const fields = [
    ["question", "answerReports.question", question, setQuestion],
    ["must", "answerReports.caseMust", must, setMust],
    ["must-not", "answerReports.caseMustNot", mustNot, setMustNot],
  ] as const;
  return (
    <div className="flex flex-col gap-2 rounded-xl border border-border/60 p-3">
      <p className="text-ui-12 text-muted-foreground">
        {t("answerReports.caseHint")}
        {found.taken > 0 && ` ${t("answerReports.caseTaken", { count: found.taken })}`}
      </p>
      {fields.map(([name, label, value, change]) => (
        <div key={name} className="flex flex-col gap-1">
          <label htmlFor={`${id}-${name}`}>{t(label)}</label>
          <Textarea
            id={`${id}-${name}`}
            value={value}
            onChange={(event) => change(event.target.value)}
          />
        </div>
      ))}
      <p className="text-ui-12 text-muted-foreground">{t("answerReports.caseLines")}</p>
      <div className="flex flex-wrap gap-2">
        <Button
          variant="outline"
          size="sm"
          disabled={busy || !changed || !question.trim() || lines(must + "\n" + mustNot).length === 0}
          onClick={() =>
            void run(async () =>
              show(
                await saveReportCase(reportId, {
                  question: question.trim(),
                  must: lines(must),
                  mustNot: lines(mustNot),
                }),
              ),
            )
          }
        >
          {t("answerReports.caseSave")}
        </Button>
        {found.saved && !changed && (
          <>
            <Button
              variant="outline"
              size="sm"
              disabled={busy || waiting !== null}
              onClick={() =>
                void run(async () => {
                  await startBenchmark([found.case.id]);
                  setWaiting(found.runs.length);
                })
              }
            >
              {t(waiting === null ? "answerReports.caseRun" : "answerReports.caseRunning")}
            </Button>
            <Button
              variant="ghost"
              size="sm"
              onClick={() =>
                void run(() =>
                  downloadFile(
                    JSON.stringify(found.case, null, 1),
                    `${found.case.id}.json`,
                    "application/json",
                  ),
                )
              }
            >
              {t("answerReports.caseDownload")}
            </Button>
          </>
        )}
      </div>
      {found.runs.map((result) => (
        <details key={result.createdAt} className="rounded-lg border border-border/60 px-3 py-2">
          <summary className="cursor-pointer">
            {t(outcome(result))} ·{" "}
            {new Date(result.createdAt).toLocaleString()} · {result.model}
            {result.version ? ` · ${result.version}` : ""}
          </summary>
          {result.missing.length > 0 && (
            <p className="pt-1">{t("answerReports.caseMissing", { lines: result.missing.join("; ") })}</p>
          )}
          {result.unwanted.length > 0 && (
            <p className="pt-1">{t("answerReports.caseUnwanted", { lines: result.unwanted.join("; ") })}</p>
          )}
          {result.undetermined.length > 0 && (
            <p className="pt-1">
              {t("answerReports.caseUndetermined", { lines: result.undetermined.join("; ") })}
            </p>
          )}
          <p className="max-h-60 overflow-auto whitespace-pre-wrap break-words pt-1 text-muted-foreground">
            {result.said}
          </p>
        </details>
      ))}
    </div>
  );
}
