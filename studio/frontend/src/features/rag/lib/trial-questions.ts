// SPDX-License-Identifier: AGPL-3.0-only

export interface TrialQuestion {
  query: string;
  translation?: string;
  /** The page known to answer: with it, the trial counts. */
  expected?: { filename: string; page: number | null };
}

const EXPECTED = /\s=>\s*((?:(?!\s=>\s).)+?)(?:\s+p\.\s*(\d+))?\s*$/;

/** One question for each line; after " | ", the same in the other language of the documents; after " => ",
 *  the page that answers it, as "file.pdf p. 12". */
export function trialQuestions(text: string): TrialQuestion[] {
  return text
    .split("\n")
    .map((line) => {
      const end = EXPECTED.exec(line);
      const [query, ...rest] = (end ? line.slice(0, end.index) : line).split(" | ");
      const translation = rest.join(" | ").trim();
      return {
        query: query.trim(),
        ...(translation ? { translation } : {}),
        ...(end
          ? { expected: { filename: end[1], page: end[2] ? Number(end[2]) : null } }
          : {}),
      };
    })
    .filter((one) => one.query);
}

interface Found {
  filename: string | null;
  page: number | null;
  placeBefore?: number | null;
}

/** The place of the expected page among the results, from 1, and the best it had before they were put in
 *  order; null when it is not there. A file of a linked folder is named with the folder: its own name is enough. */
export function expectedPlaces(
  expected: NonNullable<TrialQuestion["expected"]>,
  results: Found[],
): { now: number | null; before: number | null } {
  const right = (one: Found) =>
    (one.filename === expected.filename || !!one.filename?.endsWith(`/${expected.filename}`)) &&
    (expected.page === null || one.page === expected.page);
  const now = results.findIndex(right);
  const before = results.flatMap((one, n) => (right(one) ? [one.placeBefore ?? n + 1] : []));
  return {
    now: now < 0 ? null : now + 1,
    before: before.length ? Math.min(...before) : null,
  };
}

/** The value that a share of the others does not pass. */
export function quantile(values: number[], share: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(share * sorted.length))] ?? 0;
}
