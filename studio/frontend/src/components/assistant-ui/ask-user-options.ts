// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: parsing for the ask_user card (tool-ui-ask.tsx).

export type AskOption = { label: string; description?: string };

/** The options the model sent, tolerating a JSON string, bare strings and duplicates. */
export function askOptions(raw: unknown): AskOption[] {
  let value = raw;
  if (typeof value === "string") {
    try {
      value = JSON.parse(value);
    } catch {
      return [];
    }
  }
  if (!Array.isArray(value)) return [];
  const seen = new Set<string>();
  return value.flatMap((item) => {
    const record: Record<string, unknown> =
      item && typeof item === "object" ? (item as Record<string, unknown>) : { label: item };
    const label = typeof record.label === "string" ? record.label.trim() : "";
    if (!label || seen.has(label)) return [];
    seen.add(label);
    const description =
      typeof record.description === "string" && record.description.trim()
        ? record.description.trim()
        : undefined;
    return [{ label, description }];
  }).slice(0, 4);
}

/** The reply the card sends: the picked labels, in the order the model listed them. */
export function askAnswerText(options: AskOption[], picked: ReadonlySet<string>): string {
  return options
    .filter((option) => picked.has(option.label))
    .map((option) => option.label)
    .join(", ");
}

type MaybeMessage = { role?: unknown; content?: unknown; status?: { type?: unknown } } | undefined;

/** Whether the chat stops on a question with choices the user has not answered: the last message asks it. A
 *  message queued before the question is not an answer to it. */
export function endsOnQuestion(messages: readonly unknown[]): boolean {
  const last = messages.at(-1) as MaybeMessage;
  if (last?.role !== "assistant" || last.status?.type === "running" || !Array.isArray(last.content)) {
    return false;
  }
  return last.content.some(
    (part: { type?: unknown; toolName?: unknown; args?: { question?: unknown; options?: unknown } }) =>
      part?.type === "tool-call" &&
      part.toolName === "ask_user" &&
      typeof part.args?.question === "string" &&
      part.args.question.trim() !== "" &&
      askOptions(part.args.options).length > 0,
  );
}
