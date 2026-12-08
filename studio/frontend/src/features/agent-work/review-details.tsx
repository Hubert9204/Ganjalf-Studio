// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: what a review checked, what it found and what that means for the work.

import type { TranslationKey } from "@/i18n";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { Disclosure, TextBlock } from "./disclosure";
import { StepIcon } from "./step-status";
import type { AgentReview, ChangedFiles, ReviewFinding, ReviewTest, Severity } from "./types";

const SEVERITY_TONE: Record<Severity, string> = {
  critical: "bg-destructive/10 text-destructive",
  high: "bg-destructive/10 text-destructive",
  medium: "bg-amber-500/10 text-amber-700 dark:text-amber-300",
  low: "bg-muted text-muted-foreground",
};

/** The outcome in one sentence, for someone who will not open the details. */
export function reviewOutcome(review: AgentReview): TranslationKey {
  if (review.status === "running") return "agentWork.review.running";
  if (review.status === "stopped") return "agentWork.review.stopped";
  if (review.verdict === "APPROVED") return "agentWork.review.approved";
  if (review.verdict === "APPROVED_WITH_WARNINGS") return "agentWork.review.warnings";
  if (review.verdict === "REJECTED") {
    return review.fix ? "agentWork.review.rejectedFix" : "agentWork.review.rejected";
  }
  return "agentWork.review.none";
}

function ChangedList({ changed }: { changed: ChangedFiles }) {
  const t = useT();
  const groups = (["created", "modified", "deleted"] as const).filter((key) => changed[key].length > 0);
  if (groups.length === 0) {
    return <p className="text-ui-12 text-muted-foreground">{t("agentWork.review.noFileList")}</p>;
  }
  return (
    <ul className="space-y-1 text-ui-12">
      {groups.flatMap((key) =>
        changed[key].map((path) => (
          <li key={`${key}:${path}`} className="flex gap-2">
            <span className="w-20 shrink-0 text-muted-foreground">{t(`agentWork.review.${key}`)}</span>
            <code className="min-w-0 break-all">{path}</code>
          </li>
        )),
      )}
    </ul>
  );
}

function Finding({ finding }: { finding: ReviewFinding }) {
  const t = useT();
  const place = finding.file && `${finding.file}${finding.line ? `:${finding.line}` : ""}`;
  return (
    <li className="space-y-1 rounded-lg border border-border/60 p-3 text-ui-13">
      <div className="flex flex-wrap items-center gap-2">
        <span
          className={cn("rounded-full px-2 py-0.5 text-ui-11 font-medium", SEVERITY_TONE[finding.severity])}
        >
          {t(`agentWork.severity.${finding.severity}`)}
        </span>
        {place ? <code className="break-all text-ui-12">{place}</code> : null}
        {place && !finding.locationExists ? (
          <span className="text-ui-11 text-muted-foreground">{t("agentWork.review.noSuchPlace")}</span>
        ) : null}
      </div>
      <p className="break-words">{finding.explanation}</p>
      {finding.suggestion ? (
        <p className="break-words text-muted-foreground">{finding.suggestion}</p>
      ) : null}
    </li>
  );
}

function TestRow({ test }: { test: ReviewTest }) {
  const t = useT();
  const state = test.passed === null ? "warning" : test.passed ? "done" : "failed";
  const label =
    test.passed === null
      ? "agentWork.review.testUnclear"
      : test.passed
        ? "agentWork.review.testPassed"
        : "agentWork.review.testFailed";
  return (
    <li className="space-y-1 text-ui-12">
      <div className="flex items-start gap-2">
        <StepIcon state={state} className="mt-px size-4" />
        <code className="min-w-0 flex-1 break-all">{test.command}</code>
        <span className="shrink-0 text-muted-foreground">{t(label)}</span>
      </div>
      {test.output ? (
        <Disclosure label={t("agentWork.output")} className="ps-6">
          <TextBlock mono>{test.output}</TextBlock>
        </Disclosure>
      ) : null}
    </li>
  );
}

function Heading({ children }: { children: string }) {
  return <h4 className="text-ui-12 font-semibold">{children}</h4>;
}

export function ReviewDetails({ review }: { review: AgentReview }) {
  const t = useT();
  const findings = review.findings ?? [];
  const open = [...(review.unmetRequirements ?? []), ...(review.missingTests ?? [])];
  const tests = review.tests ?? [];
  const notes = review.notes ?? [];
  return (
    <div className="space-y-3">
      {review.summary ? (
        <p className="break-words text-ui-13 text-muted-foreground">{review.summary}</p>
      ) : null}
      {notes.length > 0 ? (
        <ul className="list-disc space-y-1 ps-4 text-ui-12 text-muted-foreground">
          {notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      ) : null}
      {findings.length > 0 ? (
        <section className="space-y-2">
          <Heading>{t("agentWork.review.problems")}</Heading>
          <ul className="space-y-2">
            {findings.map((finding, index) => (
              <Finding key={`${index}:${finding.explanation}`} finding={finding} />
            ))}
          </ul>
        </section>
      ) : null}
      {open.length > 0 ? (
        <section className="space-y-1">
          <Heading>{t("agentWork.review.missing")}</Heading>
          <ul className="list-disc space-y-1 ps-4 text-ui-13">
            {open.map((text) => (
              <li key={text}>{text}</li>
            ))}
          </ul>
        </section>
      ) : null}
      {review.status === "done" ? (
        <section className="space-y-1.5">
          <Heading>{t("agentWork.review.tests")}</Heading>
          {tests.length > 0 ? (
            <ul className="space-y-1.5">
              {tests.map((test) => (
                <TestRow key={test.command} test={test} />
              ))}
            </ul>
          ) : (
            <p className="text-ui-12 text-muted-foreground">{t("agentWork.review.noTests")}</p>
          )}
        </section>
      ) : null}
      {review.changed ? (
        <section className="space-y-1.5">
          <Heading>{t("agentWork.review.changed")}</Heading>
          <ChangedList changed={review.changed} />
        </section>
      ) : null}
    </div>
  );
}
