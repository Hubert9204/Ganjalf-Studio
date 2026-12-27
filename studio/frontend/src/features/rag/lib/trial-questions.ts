// SPDX-License-Identifier: AGPL-3.0-only

export interface TrialQuestion {
  query: string;
  translation?: string;
}

/** One question for each line; after " | ", the same in the other language of the documents. */
export function trialQuestions(text: string): TrialQuestion[] {
  return text
    .split("\n")
    .map((line) => {
      const [query, ...rest] = line.split(" | ");
      const translation = rest.join(" | ").trim();
      return { query: query.trim(), ...(translation ? { translation } : {}) };
    })
    .filter((one) => one.query);
}
