// SPDX-License-Identifier: AGPL-3.0-only

import { useT } from "@/i18n";
import type { TranslationKey } from "@/i18n";
import { useAui, useAuiState } from "@assistant-ui/react";
import { type FC, useEffect, useMemo, useRef, useState } from "react";
import { checkClaims } from "./ask";
import { type Judgement, type Verdict, claimsOf } from "./claims";

const LABEL: Record<Verdict, TranslationKey> = {
  supported: "sourceCheck.supported",
  contradicted: "sourceCheck.contradicted",
  missing: "sourceCheck.missing",
  numbers: "sourceCheck.numbers",
  unsure: "sourceCheck.unsure",
  unread: "sourceCheck.unread",
};
const MARK: Record<Verdict, string> = {
  supported: "✓",
  contradicted: "✕",
  missing: "?",
  numbers: "?",
  unsure: "?",
  unread: "?",
};
const LONGEST = 160;
// Kept while the page is open: the list survives a scroll that unmounts the message.
const done = new Map<string, Judgement[]>();

/** Under an answer that names pages: on request, the model reads them again and says if they say so. */
export const SourceCheck: FC = () => {
  const t = useT();
  const aui = useAui();
  const id = useAuiState(({ message }) => message.id);
  const content = useAuiState(({ message }) => message.content);
  const running = useAuiState(({ message }) => message.status?.type === "running");
  const claims = useMemo(() => {
    if (running) return [];
    const messages = aui.thread().getState().messages;
    const at = messages.findIndex((message) => message.id === id);
    return claimsOf([...messages.slice(0, at).map((message) => message.content), content]);
  }, [aui, id, content, running]);
  const key = `${id}\n${claims.map((claim) => claim.text).join("\n")}`;
  const [found, setFound] = useState<Judgement[] | null>(() => done.get(key) ?? null);
  const [work, setWork] = useState<AbortController | null>(null);
  const [failed, setFailed] = useState(false);
  const leaving = useRef<AbortController | null>(null);
  leaving.current = work;
  useEffect(() => () => leaving.current?.abort(), []);
  // An answer that was edited is another one.
  useEffect(() => setFound(done.get(key) ?? null), [key]);
  if (claims.length === 0) return null;

  const start = async () => {
    const stop = new AbortController();
    const judged: Judgement[] = [];
    setWork(stop);
    setFailed(false);
    setFound([]);
    try {
      await checkClaims(
        claims,
        (at, judgement) => {
          judged[at] = judgement;
          if (!stop.signal.aborted) setFound([...judged]);
        },
        stop.signal,
      );
      done.set(key, judged);
    } catch {
      if (!stop.signal.aborted) setFailed(true);
    } finally {
      setWork(null);
    }
  };

  const good = (found ?? []).filter((one) => one.verdict === "supported").length;
  return (
    <section className="mt-2 text-ui-12 text-muted-foreground" aria-label={t("sourceCheck.start")}>
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          className="btn-fill rounded-full px-2.5 py-1 font-medium"
          onClick={() => (work ? work.abort() : void start())}
        >
          {work ? t("sourceCheck.stop") : t("sourceCheck.start")}
        </button>
        <span role="status">
          {work
            ? t("sourceCheck.running", { done: found?.length ?? 0, total: claims.length })
            : failed
              ? t("sourceCheck.failed")
              : found
                ? t("sourceCheck.result", { good, total: found.length })
                : null}
        </span>
      </div>
      {found && found.length > 0 && (
        <>
          <ul className="mt-2 space-y-1.5">
            {found.map((one, at) => (
              <li
                key={`${at}-${claims[at]?.text ?? ""}`}
                className="grid grid-cols-[1rem_minmax(0,1fr)] gap-x-1.5"
              >
                <span
                  aria-hidden={true}
                  className={
                    one.verdict === "supported"
                      ? "text-emerald-600 dark:text-emerald-400"
                      : one.verdict === "contradicted"
                        ? "text-destructive"
                        : "text-amber-600 dark:text-amber-400"
                  }
                >
                  {MARK[one.verdict]}
                </span>
                <div className="min-w-0 break-words">
                  <span className="text-foreground">{shorter(claims[at]?.text ?? "")}</span>
                  <br />
                  {t(LABEL[one.verdict], { numbers: one.numbers?.slice(0, 5).join(" · ") ?? "" })}
                  {one.quote && (
                    <q className="ml-1 italic">
                      {shorter(one.quote)}
                    </q>
                  )}
                  {one.quote && one.page != null && (
                    <span className="ml-1">{t("sourceCheck.page", { page: one.page })}</span>
                  )}
                </div>
              </li>
            ))}
          </ul>
          <p className="mt-1.5">{t("sourceCheck.caution")}</p>
        </>
      )}
    </section>
  );
};

function shorter(text: string): string {
  return text.length > LONGEST ? `${text.slice(0, LONGEST).trimEnd()}…` : text;
}
