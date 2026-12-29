// SPDX-License-Identifier: AGPL-3.0-only

import { Button } from "@/components/ui/button";
import { useT } from "@/i18n";
import { DownloadCancelledError, downloadFile } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { useCallback, useEffect, useState } from "react";
import {
  type AnswerReport,
  REPORT_KINDS,
  deleteAnswerReport,
  fetchAnswerReports,
  setAnswerReportState,
} from "./api";
import { ReportCasePanel } from "./report-case";

/** The answers reported by every account, for the owner. Nothing is shown while there are none. */
export function AnswerReportsList() {
  const t = useT();
  const [reports, setReports] = useState<AnswerReport[]>([]);
  const [shown, setShown] = useState<string | null>(null);
  const load = useCallback(async () => setReports(await fetchAnswerReports()), []);
  useEffect(() => {
    void load().catch(() => undefined);
  }, [load]);
  const run = (action: () => Promise<unknown>) =>
    void action()
      .then(load)
      .catch((reason) => {
        if (!(reason instanceof DownloadCancelledError)) toast.error(String(reason?.message ?? reason));
      });

  if (reports.length === 0) return null;
  const parts = (report: AnswerReport) =>
    [
      ["answerReports.question", report.question],
      ["answerReports.answer", report.answer],
      ["answerReports.note", report.note],
      ["answerReports.expected", report.expected],
    ] as const;
  return (
    <section className="flex flex-col gap-2">
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-sm font-medium">{t("answerReports.listTitle")}</h2>
        <Button
          variant="ghost"
          size="sm"
          onClick={() =>
            run(() =>
              downloadFile(
                JSON.stringify(reports, null, 1),
                "ganjalf-answer-reports.json",
                "application/json",
              ),
            )
          }
        >
          {t("answerReports.download")}
        </Button>
      </div>
      {reports.map((report) => (
        <details key={report.id} className="rounded-xl border px-3 py-2 text-sm">
          <summary className="cursor-pointer truncate">
            {report.state === "fixed" ? `${t("answerReports.fixed")} · ` : ""}
            {report.username} ·{" "}
            {t(REPORT_KINDS.find(([kind]) => kind === report.kind)?.[1] ?? "answerReports.kindOther")} ·{" "}
            {report.note || report.question}
          </summary>
          <div className="flex flex-col gap-2 pt-2">
            <p className="text-ui-12 text-muted-foreground">
              {new Date(report.created_at * 1000).toLocaleString()} · {report.model} · {report.version}
            </p>
            {parts(report).map(
              ([label, text]) =>
                text && (
                  <div key={label}>
                    <p className="text-ui-12 text-muted-foreground">{t(label)}</p>
                    <p className="max-h-60 overflow-auto whitespace-pre-wrap break-words">{text}</p>
                  </div>
                ),
            )}
            <div className="flex gap-2">
              <Button
                variant="outline"
                size="sm"
                onClick={() =>
                  run(() =>
                    setAnswerReportState(report.id, report.state === "fixed" ? "open" : "fixed"),
                  )
                }
              >
                {t(report.state === "fixed" ? "answerReports.reopen" : "answerReports.markFixed")}
              </Button>
              <Button
                variant="outline"
                size="sm"
                aria-expanded={shown === report.id}
                onClick={() => setShown(shown === report.id ? null : report.id)}
              >
                {t("answerReports.caseTitle")}
              </Button>
              <Button variant="ghost" size="sm" onClick={() => run(() => deleteAnswerReport(report.id))}>
                {t("answerReports.remove")}
              </Button>
            </div>
            {shown === report.id && <ReportCasePanel reportId={report.id} />}
          </div>
        </details>
      ))}
    </section>
  );
}
