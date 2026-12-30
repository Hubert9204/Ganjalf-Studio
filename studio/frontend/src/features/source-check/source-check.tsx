// SPDX-License-Identifier: AGPL-3.0-only

import { useT } from "@/i18n";
import type { TranslationKey } from "@/i18n";
import { useAui, useAuiState } from "@assistant-ui/react";
import { type FC, useEffect, useMemo, useRef, useState } from "react";
import { PROJECT_SOURCES_CHANGED_EVENT } from "@/features/rag/api/rag-api";
import { checkClaims, currentClaims } from "./ask";
import { type Judgement, type Verdict, heldBy, sortedOf } from "./claims";

const LABEL: Record<Verdict, TranslationKey> = {
  supported: "sourceCheck.supported",
  contradicted: "sourceCheck.contradicted",
  missing: "sourceCheck.missing",
  numbers: "sourceCheck.numbers",
  unsure: "sourceCheck.unsure",
  unread: "sourceCheck.unread",
  changed: "sourceCheck.changed",
  misquoted: "sourceCheck.misquoted",
};
const MARK: Record<Verdict, string> = {
  supported: "✓",
  contradicted: "✕",
  missing: "?",
  numbers: "?",
  unsure: "?",
  unread: "?",
  changed: "?",
  misquoted: "?",
};
const LONGEST = 160;
interface Done {
  judged: Judgement[];
  /** Which passages the documents held then: with others, what was judged of them is not true any more. */
  held: string;
}
// Kept while the page is open: the list survives a scroll that unmounts the message.
const done = new Map<string, Done>();

/** Under an answer that names pages: on request, the model reads them again and says if they say so. */
export const SourceCheck: FC = () => {
  const t = useT();
  const aui = useAui();
  const id = useAuiState(({ message }) => message.id);
  const content = useAuiState(({ message }) => message.content);
  const thread = useAuiState(({ threadListItem }) => threadListItem.remoteId ?? threadListItem.id);
  const length = useAuiState(({ thread: shown }) => shown.messages.length);
  const running = useAuiState(({ message }) => message.status?.type === "running");
  const { claims, unchecked } = useMemo(() => {
    if (running) return { claims: [], unchecked: [] };
    const messages = aui.thread().getState().messages;
    const at = messages.findIndex((message) => message.id === id);
    return sortedOf([...messages.slice(0, at).map((message) => message.content), content]);
  }, [aui, id, content, running]);
  const key = `${id}\n${claims.map((claim) => claim.text).join("\n")}`;
  const [found, setFound] = useState<Judgement[] | null>(null);
  const [work, setWork] = useState<AbortController | null>(null);
  const [failed, setFailed] = useState(false);
  const leaving = useRef<AbortController | null>(null);
  leaving.current = work;
  useEffect(() => () => leaving.current?.abort(), []);
  // An answer that was edited is another one, and a list made before a document changed is not shown again:
  // asked at every message, and when the page or its documents come back.
  useEffect(() => {
    let asked = 0;
    const look = async () => {
      const mine = ++asked;
      const kept = done.get(key);
      if (!kept) return;
      let same = false;
      try {
        same = heldBy(await currentClaims(claims, thread)) === kept.held;
      } catch {
        // Not known is not the same: it can be asked again with the button.
      }
      if (mine !== asked || done.get(key) !== kept) return;
      if (!same) done.delete(key);
      setFound(same ? kept.judged : null);
    };
    if (!leaving.current) setFound(null);
    void look();
    window.addEventListener("focus", look);
    window.addEventListener(PROJECT_SOURCES_CHANGED_EVENT, look);
    return () => {
      asked = -1;
      window.removeEventListener("focus", look);
      window.removeEventListener(PROJECT_SOURCES_CHANGED_EVENT, look);
    };
  }, [key, claims, thread, length]);
  if (claims.length === 0) return null;

  const start = async () => {
    const stop = new AbortController();
    const judged: Judgement[] = [];
    setWork(stop);
    setFailed(false);
    setFound([]);
    done.delete(key);
    try {
      const current = await currentClaims(claims, thread, stop.signal);
      await checkClaims(
        current,
        (at, judgement) => {
          judged[at] = judgement;
          if (!stop.signal.aborted) setFound([...judged]);
        },
        stop.signal,
      );
      // A document replaced while the model was reading: what it said is of the old one.
      const held = heldBy(current);
      if (heldBy(await currentClaims(claims, thread, stop.signal)) !== held) {
        throw new Error("changed meanwhile");
      }
      done.set(key, { judged, held });
    } catch {
      if (!stop.signal.aborted) {
        setFailed(true);
        setFound(null);
      }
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
          {unchecked.length > 0 && (
            <details className="mt-1.5">
              <summary className="cursor-pointer">
                {t("sourceCheck.unchecked", { count: unchecked.length })}
              </summary>
              <ul className="mt-1 list-disc space-y-0.5 pl-5">
                {unchecked.map((one, at) => (
                  <li key={`${at}-${one}`} className="break-words">
                    {shorter(one)}
                  </li>
                ))}
              </ul>
            </details>
          )}
          <p className="mt-1.5">{t("sourceCheck.caution")}</p>
        </>
      )}
    </section>
  );
};

function shorter(text: string): string {
  return text.length > LONGEST ? `${text.slice(0, LONGEST).trimEnd()}…` : text;
}
