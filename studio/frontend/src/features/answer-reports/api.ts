// SPDX-License-Identifier: AGPL-3.0-only

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

export const REPORT_KINDS = [
  ["wrong", "answerReports.kindWrong"],
  ["source", "answerReports.kindSource"],
  ["formula", "answerReports.kindFormula"],
  ["unit", "answerReports.kindUnit"],
  ["tool", "answerReports.kindTool"],
  ["language", "answerReports.kindLanguage"],
  ["other", "answerReports.kindOther"],
] as const;
export type ReportKind = (typeof REPORT_KINDS)[number][0];

export interface NewAnswerReport {
  kind: ReportKind;
  note: string;
  expected: string;
  question: string;
  answer: string;
  model: string;
}
export interface AnswerReport extends NewAnswerReport {
  id: string;
  username: string;
  created_at: number;
  version: string;
  state: "open" | "fixed";
}

async function request(path: string, init?: RequestInit): Promise<Response> {
  const response = await authFetch(`/api/answer-reports${path}`, init);
  if (!response.ok) {
    throw new Error(await readFastApiError(response, "Report request failed"));
  }
  return response;
}
const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export async function sendAnswerReport(report: NewAnswerReport): Promise<void> {
  await request("", json("POST", report));
}
export async function fetchAnswerReports(): Promise<AnswerReport[]> {
  const data = (await (await request("")).json()) as { reports: AnswerReport[] };
  return data.reports;
}
export async function setAnswerReportState(id: string, state: AnswerReport["state"]): Promise<void> {
  await request(`/${encodeURIComponent(id)}`, json("PATCH", { state }));
}
export async function deleteAnswerReport(id: string): Promise<void> {
  await request(`/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export interface ReportCase {
  saved: boolean;
  /** How many personal things were taken out of the draft. */
  taken: number;
  case: { id: string; question: string; must: string[]; mustNot: string[] };
  /** Each time the question was asked again, newest first. */
  runs: {
    passed: boolean;
    model: string;
    createdAt: number;
    version: string | null;
    missing: string[];
    unwanted: string[];
    /** What the rules could not tell: a person looks at the answer. */
    undetermined: string[];
    said: string;
  }[];
}

const casePath = (id: string) => `/${encodeURIComponent(id)}/case`;

export async function fetchReportCase(id: string): Promise<ReportCase> {
  return (await request(casePath(id))).json();
}
export async function saveReportCase(
  id: string,
  given: Pick<ReportCase["case"], "question" | "must" | "mustNot">,
): Promise<ReportCase> {
  return (await request(casePath(id), json("PUT", given))).json();
}
