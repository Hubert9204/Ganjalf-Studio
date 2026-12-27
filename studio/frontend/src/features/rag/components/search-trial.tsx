// SPDX-License-Identifier: AGPL-3.0-only

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { useT } from "@/i18n";
import { type ReactElement, useEffect, useRef, useState } from "react";
import { type TrialSearch, trySearch } from "../api/rag-api";
import {
  type TrialQuestion,
  expectedPlaces,
  quantile,
  trialQuestions,
} from "../lib/trial-questions";

/** "40", or "30/100" when the time or the room was over first and the others kept their order. */
const outOf = (order: { read: number; asked?: number }) =>
  order.asked && order.asked > order.read ? `${order.read}/${order.asked}` : order.read;

type Answer = { question: TrialQuestion; found?: TrialSearch; error?: string };

const MOST = 100;
/** What a chat's model is given at the least. */
const FIRST = 5;

/** The questions stay with the tab: written once, they are asked again after each change. */
const DRAFT = "ganjalf-search-trial";

function draft(next?: string): string {
  try {
    if (next !== undefined) sessionStorage.setItem(DRAFT, next);
    return sessionStorage.getItem(DRAFT) ?? "";
  } catch {
    return next ?? "";
  }
}

/** Ganjalf: what the search finds for a question, page by page, before any model reads it. A wrong answer in a
 *  chat is either a page not found or a page misread, and only here can one tell which. */
export function SearchTrial({ kbId }: { kbId: string }): ReactElement {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [text, setText] = useState(() => draft());
  const [inOrder, setInOrder] = useState(true);
  const [topK, setTopK] = useState(5);
  const [answers, setAnswers] = useState<Answer[]>([]);
  const [left, setLeft] = useState(0);
  const running = useRef<AbortController | null>(null);

  useEffect(() => () => running.current?.abort(), []);

  const run = async () => {
    const questions = trialQuestions(text);
    if (!questions.length) return;
    const control = new AbortController();
    running.current = control;
    setAnswers([]);
    setLeft(questions.length);
    for (const question of questions) {
      let answer: Answer;
      try {
        const found = await trySearch(kbId, question.query, {
          translation: question.translation,
          topK,
          inOrder,
          signal: control.signal,
        });
        answer = { question, found };
      } catch (error) {
        if (control.signal.aborted) break;
        answer = { question, error: error instanceof Error ? error.message : String(error) };
      }
      if (control.signal.aborted) break;
      setAnswers((before) => [...before, answer]);
      setLeft((n) => n - 1);
    }
    if (running.current === control) {
      running.current = null;
      setLeft(0);
    }
  };

  if (!open) {
    return (
      <Button variant="ghost" size="sm" className="self-start" onClick={() => setOpen(true)}>
        {t("chatRag.trial.open")}
      </Button>
    );
  }
  const summary = (found: TrialSearch) =>
    found.order && !found.order.why
      ? t("chatRag.trial.ordered", {
          count: outOf(found.order),
          seconds: found.order.seconds,
          device: `${(found.order.device ?? "").toUpperCase()}${
            found.order.noRoom ? `; GPU ${found.order.noRoom.join("/")} MiB` : ""
          }`,
        })
      : t("chatRag.trial.notOrdered", { why: found.order?.why ?? "" });

  const place = (n: number | null) => (n === null ? "-" : String(n));
  const known = answers.filter((one) => one.question.expected);
  const times = answers.flatMap((one) => (one.found ? [one.found.seconds] : []));
  const among = (when: "now" | "before") =>
    known.filter((one) => {
      const at =
        one.question.expected && one.found
          ? expectedPlaces(one.question.expected, one.found.results)[when]
          : null;
      return at !== null && at <= FIRST;
    }).length;

  return (
    <div className="flex min-w-0 flex-col gap-2">
      <p className="text-xs text-muted-foreground">{t("chatRag.trial.hint")}</p>
      <Textarea
        value={text}
        onChange={(event) => setText(draft(event.target.value) || event.target.value)}
        rows={3}
        aria-label={t("chatRag.trial.open")}
        className="max-h-40"
      />
      <div className="flex flex-wrap items-center gap-3 text-xs">
        <label className="flex items-center gap-1.5">
          <Switch checked={inOrder} onCheckedChange={setInOrder} />
          {t("settings.general.rag.rerank.label")}
        </label>
        <label className="flex items-center gap-1.5">
          {t("chatRag.trial.results")}
          <Input
            type="number"
            min={1}
            max={MOST}
            value={topK}
            onChange={(event) =>
              setTopK(Math.min(MOST, Math.max(1, Math.round(Number(event.target.value)) || 1)))
            }
            className="h-7 w-16"
          />
        </label>
        <Button
          size="sm"
          className="ml-auto"
          disabled={!left && !text.trim()}
          onClick={() => (left ? running.current?.abort() : void run())}
        >
          {left ? <Spinner /> : null}
          {left ? `${t("settings.general.rag.reembed.stop")} (${left})` : t("chatRag.trial.run")}
        </Button>
      </div>
      {known.length ? (
        <p className="text-xs font-medium">
          {t("chatRag.trial.counted", {
            count: FIRST,
            found: among("now"),
            before: among("before"),
            total: known.length,
          })}{" "}
          · 50%: {quantile(times, 0.5)} s · 95%: {quantile(times, 0.95)} s
        </p>
      ) : null}
      {answers.length ? (
        <ol className="flex max-h-[45dvh] flex-col gap-3 overflow-y-auto scroll-rounded rounded-xl border p-3 text-xs">
          {answers.map((answer, number) => (
            // biome-ignore lint/suspicious/noArrayIndexKey: appended only, and a question may be asked twice
            <li key={number} className="flex min-w-0 flex-col gap-1">
              <span className="font-medium">
                {number + 1}. {answer.question.query}
              </span>
              {answer.found ? (
                <>
                  {answer.question.expected ? (
                    <span>
                      {t("chatRag.trial.expected", {
                        place: place(
                          expectedPlaces(answer.question.expected, answer.found.results).now,
                        ),
                        before: place(
                          expectedPlaces(answer.question.expected, answer.found.results).before,
                        ),
                      })}
                    </span>
                  ) : null}
                  <span className="text-muted-foreground">
                    {summary(answer.found)} · {answer.found.seconds} s
                  </span>
                  <ol className="flex flex-col gap-0.5">
                    {(answer.question.expected ? [] : answer.found.results).map((one, place) => (
                      <li key={one.chunkId} title={one.text} className="break-words">
                        {place + 1}) {one.filename}
                        {one.page ? ` · p. ${one.page}` : ""}
                        {one.placeBefore && one.placeBefore !== place + 1
                          ? ` · ${t("chatRag.trial.before", { place: one.placeBefore })}`
                          : ""}
                      </li>
                    ))}
                  </ol>
                </>
              ) : (
                <span className="text-destructive">{answer.error}</span>
              )}
            </li>
          ))}
        </ol>
      ) : null}
    </div>
  );
}
