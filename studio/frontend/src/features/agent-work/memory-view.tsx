// SPDX-License-Identifier: AGPL-3.0-only
// Ganjalf: what is known about a project, how sure it is, and the user's word on it.

import { useState } from "react";
import { Link } from "@tanstack/react-router";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { useChatProjects } from "@/features/chat";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { addFact, changeFact, deleteFact, listFacts } from "./api";
import { Disclosure } from "./disclosure";
import { useWorkAction } from "./interrupted-notice";
import { useLive } from "./live";
import { Loaded } from "./loaded";
import { FACT_DETAILS, FACT_KINDS, type FactKind, type FactState, type ProjectFact } from "./types";

const TONE: Record<FactState, string> = {
  confirmed: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  deduced: "bg-sky-500/10 text-sky-700 dark:text-sky-300",
  provisional: "bg-amber-500/10 text-amber-700 dark:text-amber-300",
  unverified: "bg-amber-500/10 text-amber-700 dark:text-amber-300",
  superseded: "bg-muted text-muted-foreground",
};

function Fact({
  fact,
  onChanged,
  conflicts = [],
}: {
  fact: ProjectFact;
  onChanged: () => void;
  conflicts?: ProjectFact[];
}) {
  const t = useT();
  const { busy, act } = useWorkAction(onChanged);
  const [draft, setDraft] = useState<string | null>(null);
  const details = FACT_DETAILS.filter((name) => fact.details[name]);
  const old = fact.state === "superseded";
  return (
    <li className="space-y-2 py-3 text-ui-13" data-fact-state={fact.state}>
      <p className="flex flex-wrap items-center gap-2 text-ui-11">
        <span className={cn("rounded-full px-2 py-0.5 font-medium", TONE[fact.state])}>
          {t(`agentWork.memory.state.${fact.state}`)}
        </span>
        <span className="text-muted-foreground">{t(`agentWork.memory.kind.${fact.kind}`)}</span>
        {fact.runIds.slice(-1).map((id) => (
          <Link
            key={id}
            to="/agent-work"
            search={{ plan: id }}
            className="text-muted-foreground underline-offset-2 hover:underline"
          >
            {t("agentWork.kind.plan")}
          </Link>
        ))}
      </p>
      {draft === null ? (
        <p className={cn("whitespace-pre-wrap break-words", old && "text-muted-foreground line-through")}>
          {fact.text}
        </p>
      ) : (
        <Textarea
          aria-label={t("agentWork.memory.edit")}
          value={draft}
          maxLength={1200}
          autoFocus={true}
          onChange={(event) => setDraft(event.target.value)}
        />
      )}
      {conflicts.map((other) => (
        <p
          key={other.id}
          role="note"
          data-fact-conflict={other.id}
          className="text-amber-700 text-ui-12 dark:text-amber-300"
        >
          {t("agentWork.memory.conflict", { text: other.text })}
        </p>
      ))}
      {details.length > 0 ? (
        <Disclosure label={t("agentWork.details")}>
          <dl className="space-y-1.5 text-ui-12">
            {details.map((name) => (
              <div key={name}>
                <dt className="text-muted-foreground">{t(`agentWork.memory.detail.${name}`)}</dt>
                <dd className="whitespace-pre-wrap break-words">{fact.details[name]}</dd>
              </div>
            ))}
          </dl>
        </Disclosure>
      ) : null}
      <div className="flex flex-wrap gap-1">
        {draft !== null ? (
          <>
            <Button
              size="sm"
              disabled={busy || !draft.trim()}
              onClick={() =>
                void act(() => changeFact(fact.id, { text: draft })).then((ok) => ok && setDraft(null))
              }
            >
              {t("common.save")}
            </Button>
            <Button size="sm" variant="ghost" onClick={() => setDraft(null)}>
              {t("common.cancel")}
            </Button>
          </>
        ) : (
          <>
            {fact.state === "confirmed" ? null : (
              <Button
                size="sm"
                variant="outline"
                disabled={busy}
                onClick={() => void act(() => changeFact(fact.id, { state: "confirmed" }))}
              >
                {t("agentWork.memory.confirm")}
              </Button>
            )}
            {old ? null : (
              <Button
                size="sm"
                variant="ghost"
                disabled={busy}
                onClick={() => void act(() => changeFact(fact.id, { state: "superseded" }))}
              >
                {t("agentWork.memory.retire")}
              </Button>
            )}
            <Button size="sm" variant="ghost" onClick={() => setDraft(fact.text)}>
              {t("agentWork.memory.edit")}
            </Button>
            <Button size="sm" variant="ghost" disabled={busy} onClick={() => void act(() => deleteFact(fact.id))}>
              {t("common.delete")}
            </Button>
          </>
        )}
      </div>
    </li>
  );
}

function Facts({ projectId }: { projectId: string }) {
  const t = useT();
  const live = useLive(`facts:${projectId}`, () => listFacts(projectId), () => 15_000);
  const changed = () => void live.refresh();
  const { busy, act } = useWorkAction(changed);
  const [kind, setKind] = useState<FactKind>("decision");
  const [text, setText] = useState("");
  return (
    <div className="space-y-4">
      <form
        className="flex flex-wrap gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          void act(() => addFact(projectId, kind, text)).then((ok) => ok && setText(""));
        }}
      >
        <Select value={kind} onValueChange={(value) => setKind(value as FactKind)}>
          <SelectTrigger className="w-44" aria-label={t("agentWork.memory.add")}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {FACT_KINDS.map((name) => (
              <SelectItem key={name} value={name}>
                {t(`agentWork.memory.kind.${name}`)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Input
          className="min-w-0 flex-1 basis-60"
          aria-label={t("agentWork.memory.placeholder")}
          placeholder={t("agentWork.memory.placeholder")}
          value={text}
          maxLength={1200}
          onChange={(event) => setText(event.target.value)}
        />
        <Button type="submit" disabled={busy || !text.trim()}>
          {t("agentWork.memory.add")}
        </Button>
      </form>
      <Loaded live={live}>
        {(facts) =>
          facts.length === 0 ? (
            <p className="text-ui-13 text-muted-foreground">{t("agentWork.memory.empty")}</p>
          ) : (
            <ul className="divide-y divide-border/60">
              {[...facts]
                .sort((a, b) => Number(a.state === "superseded") - Number(b.state === "superseded"))
                .map((fact) => (
                  <Fact
                    key={fact.id}
                    fact={fact}
                    onChanged={changed}
                    conflicts={facts.filter((other) => fact.conflictsWith?.includes(other.id))}
                  />
                ))}
            </ul>
          )
        }
      </Loaded>
    </div>
  );
}

export default function MemoryView() {
  const t = useT();
  const { projects, hasLoaded } = useChatProjects();
  const [chosen, setChosen] = useState<string | null>(null);
  const project = projects.find((item) => item.id === chosen) ?? projects[0];
  return (
    <div className="space-y-4">
      <p className="max-w-2xl text-ui-13 text-muted-foreground">{t("agentWork.memory.text")}</p>
      {project ? (
        <>
          <Select value={project.id} onValueChange={setChosen}>
            <SelectTrigger className="w-72 max-w-full" aria-label={t("agentWork.filter.project")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {projects.map((item) => (
                <SelectItem key={item.id} value={item.id}>
                  {item.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Facts key={project.id} projectId={project.id} />
        </>
      ) : hasLoaded ? (
        <p className="text-ui-13 text-muted-foreground">{t("agentWork.memory.noProject")}</p>
      ) : null}
    </div>
  );
}
