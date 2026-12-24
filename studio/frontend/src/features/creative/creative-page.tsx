// SPDX-License-Identifier: AGPL-3.0-only
import { Link, useParams } from "@tanstack/react-router";
import { useCallback, useEffect, useRef, useState } from "react";
import { authFetch, useIsAccountOwner } from "@/features/auth";
import { useChatProjects } from "@/features/chat";
import { useLocale } from "@/i18n";
import { Button } from "@/components/ui/button";
import {
  creative, CreativeHttpError, errorText, projectPath,
  type Asset, type Confirmation, type Originals, type Pipeline, type ProjectState, type Quality, type ReviewRequest, type VoiceConsentRequest, type VariantDraft, type Translate,
} from "./api";
import { Action, Field, inputClass, Notice, Panel } from "./ui";
import { GenerationPanel, ApplicationsPanel } from "./settings-panels";

type Tab = "storyboard" | "assets" | "generation" | "apps" | "variants" | "quality";
const PREVIEW_LIMIT = 128 * 1024 * 1024;

function Media({ asset, path, tr, endpoint }: { asset: Asset; path: string; tr: Translate; endpoint?: string }) {
  const [open, setOpen] = useState(false);
  const [url, setUrl] = useState("");
  const [error, setError] = useState("");
  const [type, setType] = useState("");
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    let objectUrl = "";
    async function read() {
      try {
        const response = await authFetch("/api/creative" + path + (endpoint ?? "/assets/" + encodeURIComponent(asset.id) + "/file"), { signal: controller.signal });
        if (!response.ok) throw new Error(tr("Media unavailable", "Media non disponibile") + " (" + response.status + ")");
        const size = Number(response.headers.get("content-length"));
        if (!size || size > PREVIEW_LIMIT) {
          await response.body?.cancel();
          throw new Error(tr("File too large for browser preview; open the project folder.", "File troppo grande per l’anteprima; apri la cartella del progetto."));
        }
        const blob = await response.blob();
        if (controller.signal.aborted) return;
        objectUrl = URL.createObjectURL(blob);
        setType(blob.type);
        setUrl(objectUrl);
      } catch (e) {
        if (!controller.signal.aborted) setError(errorText(e));
      }
    }
    void read();
    return () => { controller.abort(); if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [open, asset.id, path, tr, endpoint]);
  if (!["image", "video", "audio"].includes(asset.kind)) return null;
  if (!open) return <Action disabled={(asset.bytes ?? 0) > PREVIEW_LIMIT} onClick={() => setOpen(true)}>{tr("Preview / download", "Anteprima / scarica")}</Action>;
  return <div className="space-y-2">
    {error ? <Notice error>{error}</Notice> : !url ? <p className="text-sm text-muted-foreground">{tr("Loading media…", "Caricamento media…")}</p> :
      <>
        {type.startsWith("image/") && <img src={url} alt={asset.path} className="max-h-64 w-full rounded-md object-contain bg-muted" />}
        {type.startsWith("video/") && <video src={url} controls playsInline className="max-h-64 w-full rounded-md bg-black" />}
        {type.startsWith("audio/") && <audio src={url} controls className="w-full" />}
        <a className="text-sm underline" href={url} download={asset.path.split("/").pop()}>{tr("Download", "Scarica")}</a>
      </>}
    <Action onClick={() => { setOpen(false); setUrl(""); setError(""); }}>{tr("Close preview", "Chiudi anteprima")}</Action>
  </div>;
}

export function AssetCard({ asset, path, tr }: { asset: Asset; path: string; tr: Translate }) {
  const processing = asset.processing;
  const hasProcessing = processing && [processing.app, processing.version, processing.capability, processing.editable].every(value => typeof value === "string");
  return <article className="min-w-0 space-y-2 rounded-lg border p-3">
    <div className="font-medium break-all text-sm">{asset.path.split("/").pop()}</div>
    <p className="text-xs text-muted-foreground break-all">{asset.path}</p>
    <p className="text-xs text-muted-foreground">{asset.origin} · {asset.kind}{asset.bytes !== undefined && " · " + (asset.bytes / 1024 / 1024).toFixed(2) + " MB"}</p>
    {asset.generation && <p className="text-xs break-all">{asset.generation.route} {asset.generation.model} {asset.generation.usd != null && "· $" + asset.generation.usd}</p>}
    {hasProcessing && <div className="space-y-1 text-xs break-all">
      <p>{tr("Processed with", "Elaborato con")} {processing.app} {processing.version} · {processing.capability}</p>
      <p className="text-muted-foreground">{tr("Editable project", "Progetto modificabile")}: {processing.editable}</p>
      <p className="text-muted-foreground">{tr("Asset ID", "ID risorsa")}: {asset.id}</p>
    </div>}
    <Media key={asset.sha256 ?? asset.path} asset={asset} path={path} tr={tr} />
  </article>;
}

/** The rules Ganjalf adds by itself, in the reader's language; the project's own stay as written. */
function ruleText(rule: string, tr: Translate): string {
  if (rule.startsWith("All titles are legible")) return tr("The titles can be read against what is behind them", "I titoli si leggono bene su quello che hanno dietro");
  if (rule.startsWith("The film was cut to another shape")) return tr("The subject of every scene stays inside the frame", "Il soggetto di ogni scena resta dentro il quadro");
  return rule;
}

function draftQuality(draft: VariantDraft, tr: Translate): string {
  if (draft.qc === "passed") return tr("Its own quality control passed; delivered in deliver/variants", "Controllo qualità superato; consegnato in deliver/variants");
  if (draft.qc === "failed") return tr("Draft: its own quality control did not pass", "Bozza: il suo controllo qualità non è superato");
  if (draft.qc === "incomplete") return tr("Draft: its review was not finished", "Bozza: la revisione non è stata completata");
  return tr("Draft: quality not checked yet", "Bozza: qualità non ancora controllata");
}

export function VariantsPanel({ drafts, path, tr }: { drafts: VariantDraft[]; path: string; tr: Translate }) {
  return <Panel title={tr("The film in other shapes", "Il film in altri formati")}>
    {!drafts.length && <p className="text-sm text-muted-foreground">{tr("None yet. Ask in the project chat, for example: make a vertical one too.", "Ancora nessuno. Chiedilo nella chat del progetto, per esempio: fanne anche uno verticale.")}</p>}
    <div className="grid gap-3 md:grid-cols-2">{drafts.map(draft => <article key={draft.sequence} className="min-w-0 space-y-2 rounded-lg border p-3">
      <h3 className="font-medium break-all">{draft.sequence}</h3>
      <p className="text-sm">{draft.size} · {draft.app === "filmcraft" ? "FilmCraft" : "FFmpeg"} · {draft.framing === "cover" ? tr("Fills the frame, following the subject", "Riempie il quadro seguendo il soggetto") : tr("Whole picture", "Immagine intera")}</p>
      <p className="text-sm text-muted-foreground">{draft.status === "draft" ? draftQuality(draft, tr) : draft.status === "building" ? tr("Rendering or interrupted", "In esportazione o interrotta") : tr("Render failed", "Esportazione non riuscita")}</p>
      {draft.stale && <Notice>{tr("From earlier production settings.", "Creata con impostazioni di produzione precedenti.")}</Notice>}
      {draft.error && <Notice error>{draft.error}</Notice>}
      {draft.preview && draft.film ? <Media key={draft.sha256 ?? draft.sequence} path={path} tr={tr} endpoint={"/variants/" + encodeURIComponent(draft.sequence) + "/file"} asset={{ id: draft.sequence, path: draft.film, kind: "video", origin: "render", bytes: draft.bytes, sha256: draft.sha256 }} /> : draft.status === "draft" && <Notice error>{tr("Draft movie unavailable.", "File della bozza non disponibile.")}</Notice>}
    </article>)}</div>
  </Panel>;
}

export function VoiceConsent({ request, tr, busy, submit }: { request: VoiceConsentRequest; tr: Translate; busy: boolean; submit: () => void }) {
  return <Panel title={tr("Saved voice authorization", "Autorizzazione voce salvata")}>
    <p className="text-sm">{request.selections.map(selection => selection.replace(/^saved:/, "")).join(", ")} · {request.takes} {tr("recorded takes", "take registrati")}</p>
    {request.answered ? <Notice>{tr("Authorization recorded for these takes. Resume quality control if it is waiting.", "Autorizzazione registrata per questi take. Riprendi il controllo qualità se è in attesa.")}</Notice> : <>
      <p className="text-sm">{tr("Confirm that you own these voice recordings or have permission to use them for this project. This authorization is not approval of any quality check.", "Conferma di essere titolare di queste registrazioni vocali o di avere il permesso di utilizzarle per questo progetto. L’autorizzazione non approva alcun controllo qualità.")}</p>
      <Action variant="default" disabled={busy} onClick={submit}>{tr("I authorize these voice takes for this project", "Autorizzo questi take vocali per questo progetto")}</Action>
    </>}
  </Panel>;
}

export function HumanReview({ request, path, tr, busy, submit }: { request: ReviewRequest; path: string; tr: Translate; busy: boolean; submit: (evidence: Record<number, string>) => void }) {
  const [evidence, setEvidence] = useState<Record<number, string>>({});
  return <Panel title={tr("Owner – missing evidence", "Proprietario – evidenze mancanti")}>
    <p className="text-sm">{tr("Review this exact draft. Provide specific evidence for each unverified rule. Failed checks cannot be approved here.", "Verifica esattamente questo draft. Inserisci evidenze specifiche per ciascuna regola non verificata. I controlli falliti non possono essere approvati qui.")}</p>
    <Media path={path} tr={tr} endpoint={"/qc/draft?token=" + encodeURIComponent(request.token)} asset={{ id: "draft", path: "renders/draft.mp4", origin: "render", kind: "video", sha256: request.draft_sha }} />
    {request.answered ? <Notice>{tr("Evidence recorded. Resume the pipeline to deliver the checked draft.", "Evidenze registrate. Riprendi la produzione per consegnare il draft verificato.")}</Notice> : <>
      {request.pending.map(item => <label key={item.id} className="block space-y-1">
        <span className="block text-sm font-medium">{item.rule}</span>
        <span className="block text-sm text-muted-foreground">{item.reason}</span>
        <textarea className={inputClass} rows={3} maxLength={2000} value={evidence[item.id] ?? ""} onChange={event => setEvidence(previous => ({ ...previous, [item.id]: event.target.value }))} placeholder={tr("What did you verify, and how?", "Che cosa hai verificato, e come?")} />
      </label>)}
      <Action variant="default" disabled={busy || request.pending.some(item => !evidence[item.id]?.trim())} onClick={() => submit(evidence)}>{tr("Confirm my evidence for this draft", "Conferma le mie evidenze per questo draft")}</Action>
    </>}
  </Panel>;
}

/** What the person does next. The server's own `next` is written for the model. */
export function nextStep(
  pipeline: { phases: { phase: string; status: string }[]; storyboard_changed_since_approval?: boolean },
  tr: Translate,
): string {
  const at = (phase: string) => pipeline.phases.find(p => p.phase === phase)?.status;
  if (at("brief") !== "done") return tr("Describe the film in the project chat.", "Racconta il film nella chat del progetto.");
  if (at("storyboard") === "waiting_approval") return tr("Read the storyboard and approve it, or say in the chat what to change.", "Leggi lo storyboard e approvalo, oppure scrivi nella chat che cosa cambiare.");
  if (at("storyboard") !== "done") return tr("The director is writing the storyboard, in the project chat.", "Il direttore sta scrivendo lo storyboard, nella chat del progetto.");
  if (pipeline.storyboard_changed_since_approval) return tr("The storyboard changed after your approval: ask in the chat to see it again.", "Lo storyboard è cambiato dopo la tua approvazione: chiedi nella chat di rivederlo.");
  if (["qc", "delivery"].some(phase => at(phase) === "waiting_approval")) return tr("Something is needed from you in Quality & delivery.", "Serve qualcosa da te in Qualità e consegna.");
  const left = ["build", "sound", "qc", "delivery"].find(phase => !["done", "skipped"].includes(at(phase) ?? ""));
  if (left) return tr("To go on, ask in the project chat to continue the film.", "Per proseguire, chiedi nella chat del progetto di continuare il film.");
  return tr("The film is delivered: you find it in Quality & delivery.", "Il film è consegnato: lo trovi in Qualità e consegna.");
}

const phaseNames: Record<string, [string, string]> = {
  brief: ["Brief", "Brief"], storyboard: ["Storyboard", "Storyboard"],
  build: ["Build", "Montaggio"], sound: ["Sound", "Audio"], qc: ["Quality", "Qualità"], delivery: ["Delivery", "Consegna"],
};
const statusNames: Record<string, [string, string]> = {
  done: ["Done", "Completato"], waiting_approval: ["Awaiting approval", "In attesa di approvazione"],
  pending: ["Pending", "Da fare"], failed: ["Failed", "Non riuscito"], in_progress: ["In progress", "In corso"],
};

function Workspace({ id, title, tr }: { id: string; title: string; tr: Translate }) {
  const path = projectPath(id);
  const [state, setState] = useState<ProjectState | null>(null);
  const [notRegistered, setNotRegistered] = useState(false);
  const [pipeline, setPipeline] = useState<Pipeline | null>(null);
  const [confirmations, setConfirmations] = useState<Confirmation[]>([]);
  const [quality, setQuality] = useState<Quality | null>(null);
  const [reviewRequest, setReviewRequest] = useState<ReviewRequest | null>(null);
  const [voiceConsent, setVoiceConsent] = useState<VoiceConsentRequest | null>(null);
  const [tab, setTab] = useState<Tab>("storyboard");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [paths, setPaths] = useState("");
  const [verified, setVerified] = useState<{ sha: string | null; originals: Originals } | null>(null);
  const mutation = useRef(false);
  const active = useRef<AbortController | null>(null);

  const refresh = useCallback(async () => {
    if (active.current || mutation.current) return;
    const controller = new AbortController();
    active.current = controller;
    try {
      const current = await creative<ProjectState>(path, "GET", undefined, controller.signal);
      if (controller.signal.aborted) return;
      setState(current);
      setNotRegistered(false);
      if (!current.document || current.problems.length) {
        setPipeline(null); setConfirmations([]); setQuality(null); setReviewRequest(null); setVoiceConsent(null); return;
      }
      const result = await Promise.allSettled([
        creative<Pipeline>(path + "/pipeline", "GET", undefined, controller.signal),
        creative<{ confirmations: Confirmation[] }>(path + "/generation/confirmations?state=pending", "GET", undefined, controller.signal),
        creative<{ report: Quality | null; review_request?: ReviewRequest; voice_consent?: VoiceConsentRequest }>(path + "/qc", "GET", undefined, controller.signal),
      ]);
      if (controller.signal.aborted) return;
      setPipeline(result[0].status === "fulfilled" ? result[0].value : null);
      setConfirmations(result[1].status === "fulfilled" ? result[1].value.confirmations : []);
      setQuality(result[2].status === "fulfilled" ? result[2].value.report : null);
      setReviewRequest(result[2].status === "fulfilled" ? result[2].value.review_request ?? null : null);
      setVoiceConsent(result[2].status === "fulfilled" ? result[2].value.voice_consent ?? null : null);
      setError(result.filter(r => r.status === "rejected").map(r => errorText(r.reason)).join(" · "));
    } catch (e) {
      if (controller.signal.aborted) return;
      if (e instanceof CreativeHttpError && e.status === 404) {
        setNotRegistered(true); setState(null); setPipeline(null); setConfirmations([]); setQuality(null); setReviewRequest(null); setVoiceConsent(null); setError("");
      } else setError(errorText(e));
    } finally { if (active.current === controller) active.current = null; }
  }, [path]);
  useEffect(() => {
    const initial = window.setTimeout(() => void refresh(), 0);
    const interval = window.setInterval(() => { if (!document.hidden) void refresh(); }, 5000);
    return () => { window.clearTimeout(initial); window.clearInterval(interval); active.current?.abort(); active.current = null; };
  }, [refresh]);

  async function change(operation: () => Promise<unknown>, message: string) {
    if (mutation.current) return;
    mutation.current = true;
    active.current?.abort(); active.current = null;
    setBusy(true); setError(""); setNotice("");
    try { await operation(); setNotice(message); }
    catch (e) { setNotice(tr("Operation failed: ", "Operazione non riuscita: ") + errorText(e)); }
    finally { mutation.current = false; setBusy(false); await refresh(); }
  }

  const doc = state?.document;
  const board = doc?.phases.find(p => p.id === "storyboard");
  const originals = verified && verified.sha === state?.sha256 ? verified.originals : state?.originals;
  const tabs: [Tab, string][] = [
    ["storyboard", "Storyboard"], ["assets", tr("Assets", "Risorse")],
    ["generation", tr("Generation", "Generazione") + (confirmations.length ? " (" + confirmations.length + ")" : "")],
    ["apps", tr("Applications", "Applicazioni")], ["variants", tr("Variants", "Varianti") + ((state?.variants?.length ?? 0) ? " (" + state?.variants?.length + ")" : "")], ["quality", tr("Quality & delivery", "Qualità e consegna")],
  ];
  return <main className="mx-auto w-full max-w-6xl space-y-5 px-4 py-6 sm:px-7">
    <header className="flex flex-wrap items-start justify-between gap-3">
      <div className="min-w-0"><p className="text-sm text-muted-foreground">Creative Studio</p><h1 className="text-2xl font-semibold break-words">{doc?.title ?? title}</h1>
      {state && <p className="text-xs text-muted-foreground break-all">{state.folder}</p>}</div>
      <div className="flex flex-wrap gap-2"><Action onClick={() => void refresh()} disabled={busy}>{tr("Refresh", "Aggiorna")}</Action>
      <Button size="sm" asChild><Link to="/chat" search={{ project: id }}>{tr("Project chat", "Chat del progetto")}</Link></Button></div>
    </header>
    {error && <Notice error>{error}</Notice>}
    {notice && <Notice>{notice}</Notice>}
    {notRegistered && <Panel title={tr("Activate Creative Studio", "Attiva Creative Studio")}>
      <p className="text-sm">{tr("Add the creative project structure to this existing project on the server. Existing files are not overwritten.", "Aggiungi la struttura creativa a questo progetto sul server. I file esistenti non vengono sovrascritti.")}</p>
      <Action variant="default" disabled={busy} onClick={() => void change(() => creative(path, "POST", { title }), tr("Creative project enabled.", "Progetto creativo attivato."))}>{tr("Activate", "Attiva")}</Action>
    </Panel>}
    {notRegistered && <ApplicationsPanel path={path} tr={tr} desktopBridge={false} />}
    {!state && !notRegistered && !error && <Notice>{tr("Loading project…", "Caricamento progetto…")}</Notice>}
    {state?.problems.length ? <Notice error>{state.problems.join(" · ")}</Notice> : null}
    {state && !doc && <Action disabled={busy} onClick={() => void change(() => creative(path, "POST", { title }), tr("Project checked.", "Progetto verificato."))}>{tr("Repair missing project structure", "Ripristina struttura mancante")}</Action>}
    {doc && !state?.problems.length && <>
      {confirmations.length > 0 && tab !== "generation" && <Notice><div className="flex flex-wrap items-center justify-between gap-2">{tr("Remote generation needs your cost approval.", "Una generazione remota richiede la tua conferma di spesa.")}<Action onClick={() => setTab("generation")}>{tr("Review", "Esamina")}</Action></div></Notice>}
      <nav aria-label="Creative Studio" className="flex flex-wrap gap-1 border-b pb-2">
        {tabs.map(([key, label]) => <Button key={key} size="sm" variant={tab === key ? "secondary" : "ghost"} aria-pressed={tab === key} onClick={() => setTab(key)}>{label}</Button>)}
      </nav>
      {tab === "storyboard" && <>
        <Panel title={tr("Production progress", "Avanzamento produzione")}>
          <div className="grid gap-2 grid-cols-2 sm:grid-cols-3 lg:grid-cols-6">
            {(pipeline?.phases ?? doc.phases.map(p => ({ phase: p.id, status: p.status }))).map(p => <div key={p.phase} className="rounded-lg border p-3">
              <div className="text-sm font-medium">{phaseNames[p.phase] ? tr(...phaseNames[p.phase]) : p.phase}</div>
              <p className={p.status === "done" ? "text-sm text-emerald-600 dark:text-emerald-400" : "text-sm text-muted-foreground"}>{statusNames[p.status] ? tr(...statusNames[p.status]) : p.status}</p>
            </div>)}
          </div>
          {pipeline?.next && <p className="text-sm text-muted-foreground">{nextStep(pipeline, tr)}</p>}
        </Panel>
        <Panel title="Brief">
          <div className="whitespace-pre-wrap text-sm">{doc.brief.goal || tr("Describe the brief in the project chat to start the director.", "Descrivi il brief nella chat del progetto per avviare il direttore.")}</div>
          <div className="flex flex-wrap gap-4 text-sm text-muted-foreground">{doc.brief.audience && <span>{tr("Audience:", "Pubblico:")} {doc.brief.audience}</span>}{doc.brief.duration_seconds != null && <span>{doc.brief.duration_seconds} s</span>}{doc.style.tone && <span>{doc.style.tone}</span>}</div>
          {doc.brief.notes && <p className="text-sm whitespace-pre-wrap">{doc.brief.notes}</p>}
          {doc.style.rules?.map((rule, index) => <p key={index} className="text-sm">{rule}</p>)}
        </Panel>
        <Panel title="Storyboard">
          {doc.scenes.length === 0 && <p className="text-sm text-muted-foreground">{tr("No scenes yet. Ask the director in chat to prepare the storyboard.", "Nessuna scena. Chiedi al direttore in chat di preparare lo storyboard.")}</p>}
          {doc.scenes.length > 0 && <div className="flex h-9 gap-1 overflow-hidden rounded-md" aria-label={tr("Storyboard duration", "Durata storyboard")}>{doc.scenes.map(s => <div key={s.id} style={{ flex: Math.max(s.duration_seconds ?? 1, 0.1) }} title={s.title + " · " + s.duration_seconds + " s"} className="min-w-0 truncate bg-muted px-2 py-2 text-xs">{s.title ?? s.id}</div>)}</div>}
          <div className="grid gap-3 md:grid-cols-2">{doc.scenes.map((scene, index) => <article key={scene.id} className="space-y-2 rounded-lg border p-3">
            <div className="flex items-start justify-between gap-3"><h3 className="font-medium text-sm">{index + 1}. {scene.title ?? scene.id}</h3><span className="shrink-0 text-xs tabular-nums text-muted-foreground">{scene.duration_seconds} s</span></div>
            {scene.description && <p className="whitespace-pre-wrap text-sm">{scene.description}</p>}
            {scene.prompt && <p className="whitespace-pre-wrap text-sm text-muted-foreground">{tr("Visual:", "Visuale:")} {scene.prompt}</p>}
            {scene.card && <p className="text-sm">{tr("Animated card:", "Scheda animata:")} {[scene.card.title, scene.card.line].filter(Boolean).join(" · ") || scene.card.logo}</p>}
            {scene.title_text && <p className="text-sm">{tr("Title:", "Titolo:")} {scene.title_text}</p>}
            {scene.voice_text && <p className="text-sm">{tr("Voice:", "Voce:")} {scene.voice_text}</p>}
            {doc.assets.filter(a => a.id === scene.asset || a.id === scene.voice_asset).map(a => <AssetCard key={a.id} asset={a} path={path} tr={tr} />)}
          </article>)}</div>
          {doc.timeline.music && <div className="space-y-2 rounded-lg border p-3">
            <h3 className="font-medium text-sm">{tr("Soundtrack", "Colonna sonora")}</h3>
            <p className="text-sm">{tr("Source offset", "Inizio nel brano")}: {doc.timeline.music.start} s · {tr("Timeline offset", "Inizio nel montaggio")}: {doc.timeline.music.at} s · {doc.timeline.music.duration_seconds} s · {tr("Gain", "Volume")}: {Math.round(doc.timeline.music.volume * 100)}%</p>
            {doc.assets.filter(a => a.id === doc.timeline.music?.asset).map(a => <AssetCard key={a.id} asset={a} path={path} tr={tr} />)}
          </div>}
          {board?.status === "waiting_approval" && board.approval_request && <Notice>
            <p className="mb-2">{tr("Review all scenes above. Approval applies only to this exact storyboard and does not authorize remote costs. Resume production in the project chat afterwards.", "Esamina tutte le scene. L’approvazione vale solo per questo storyboard e non autorizza spese remote. Riprendi poi la produzione nella chat del progetto.")}</p>
            <Action variant="default" disabled={busy || !state?.sha256} onClick={() => void change(() => creative(path + "/pipeline/approve", "POST", { request_token: board.approval_request?.code_sha, expect: state?.sha256 }), tr("Storyboard approved.", "Storyboard approvato."))}>{tr("Approve storyboard", "Approva storyboard")}</Action>
          </Notice>}
          {pipeline?.storyboard_changed_since_approval && <Notice error>{tr("Storyboard changed since approval. Ask the director to submit it again.", "Storyboard modificato dopo l’approvazione. Chiedi al direttore di ripresentarlo.")}</Notice>}
          {board?.approved && !pipeline?.storyboard_changed_since_approval && <p className="text-sm text-muted-foreground">{tr("Approved by", "Approvato da")} {board.approved.by} · {board.approved.at}</p>}
        </Panel>
      </>}
      {tab === "assets" && <>
        <Panel title={tr("Import originals", "Importa originali")}>
          <Field label={tr("File paths on the server (one per line)", "Percorsi file sul server (uno per riga)")}><textarea rows={3} className={inputClass} value={paths} onChange={e => setPaths(e.target.value)} /></Field>
          <Action disabled={busy || !paths.trim() || !state?.sha256} onClick={() => void change(async () => {
            await creative(path + "/originals", "POST", { expect: state?.sha256, paths: paths.split(/\r?\n/).map(x => x.trim()).filter(Boolean) }); setPaths("");
          }, tr("Originals imported.", "Originali importati."))}>{tr("Import copies", "Importa copie")}</Action>
        </Panel>
        <Panel title={tr("Original integrity", "Integrità originali")} action={<Action disabled={busy} onClick={() => void change(async () => {
          const report = await creative<Originals>(path + "/originals/verify", "POST", { full: true });
          setVerified({ sha: state?.sha256 ?? null, originals: report });
        }, tr("SHA-256 verification complete.", "Verifica SHA-256 completata."))}>{tr("Verify checksums", "Verifica checksum")}</Action>}>
          {originals && <div className="grid gap-2 text-sm">{(["ok", "missing", "changed", "unknown", "problems"] as const).map(k => <div key={k}><span className="font-medium">{k}: {originals[k]?.length ?? 0}</span>{k !== "ok" && originals[k]?.map((entry, i) => <p key={i} className="break-all text-muted-foreground">{entry}</p>)}</div>)}</div>}
        </Panel>
        <Panel title={tr("Project assets", "Risorse del progetto")}><div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">{doc.assets.map(a => <AssetCard key={a.id} asset={a} path={path} tr={tr} />)}</div>{!doc.assets.length && <p className="text-sm text-muted-foreground">{tr("No assets yet.", "Nessuna risorsa.")}</p>}</Panel>
      </>}
      {tab === "generation" && <GenerationPanel path={path} confirmations={confirmations} refresh={refresh} tr={tr} />}
      {tab === "apps" && <ApplicationsPanel path={path} tr={tr} engine={doc.extra?.apps?.engine ?? "auto"} preferenceBusy={busy || !state?.sha256} onEngineChange={engine => void change(
        () => creative(path, "PATCH", { expect: state?.sha256, changes: { extra: { ...doc.extra, apps: { ...doc.extra?.apps, engine } } } }),
        tr("Timeline engine saved.", "Motore di montaggio salvato."),
      )} />}
      {tab === "variants" && <VariantsPanel drafts={state?.variants ?? []} path={path} tr={tr} />}
      {tab === "quality" && <>
        <Panel title={tr("Quality report", "Rapporto qualità")}>
          {!quality ? <p className="text-sm text-muted-foreground">{tr("No quality report available yet.", "Nessun rapporto qualità disponibile.")}</p> : <>
            <Notice error={!(quality.technical_passed ?? quality.passed)}>{(quality.technical_passed ?? quality.passed) ? tr("Technical checks passed", "Controlli tecnici superati") : tr("Technical checks failed", "Controlli tecnici non superati")} · {quality.defects} {tr("defects", "difetti")} · {quality.warnings} {tr("warnings", "avvisi")}</Notice>
            {quality.visual_review && quality.visual_review.status !== "not_required" && <Notice error={quality.visual_review.status !== "passed"}>
              {quality.visual_review.status === "passed" ? tr("Evidence review passed", "Revisione delle evidenze superata") : quality.visual_review.status === "failed" ? tr("Evidence review failed — delivery blocked", "Revisione delle evidenze non superata — consegna bloccata") : tr("Evidence review incomplete — delivery blocked", "Revisione delle evidenze incompleta — consegna bloccata")}
              {quality.visual_review.reason && <p className="mt-1 text-sm">{quality.visual_review.reason}</p>}
              {quality.visual_review.checks?.map(check => <p key={check.id} className="mt-1 text-sm">{ruleText(quality.rules_to_check_by_eye?.[check.id - 1] ?? String(check.id), tr)}: {check.status === "passed" ? tr("Passed", "Superato") : check.status === "failed" ? tr("Failed", "Non superato") : tr("Unverified", "Non verificato")} {check.review_source === "human" && tr("(Owner evidence)", "(Evidenza del proprietario)")} · {check.reason}</p>)}
            </Notice>}
            {quality.look && <Notice error={quality.look.status === "failed"}>
              {quality.look.status === "passed" ? tr("The film's frames were looked at and match the storyboard", "I fotogrammi del film sono stati guardati e corrispondono allo storyboard") : quality.look.status === "failed" ? tr("Looking at the film, something is not as it should be", "Guardando il film, qualcosa non è come dovrebbe") : tr("The film's frames were not looked at", "I fotogrammi del film non sono stati guardati")}
              {quality.look.checks?.filter(check => check.status === "failed").map(check => <p key={check.id} className="mt-1 text-sm">{check.reason}</p>)}
            </Notice>}
            {!quality.visual_review && Boolean(quality.rules_to_check_by_eye?.length) && <Notice>{tr("Evidence review not completed yet.", "Revisione delle evidenze non ancora completata.")}</Notice>}
            <p className="text-sm break-all">{quality.film} · {quality.checked_at}</p>
            {quality.findings?.map((f, index) => <p key={index} className="text-sm">{f.severity}: {f.message ?? f.rule ?? JSON.stringify(f)} {f.owner && "· " + f.owner}</p>)}
            {quality.facts && <details className="text-sm"><summary>{tr("Measured facts", "Misurazioni")}</summary><pre className="mt-2 overflow-auto text-xs">{JSON.stringify(quality.facts, null, 2)}</pre></details>}
            {quality.rules_to_check_by_eye != null && <details className="text-sm"><summary>{tr("Rules requiring review", "Regole da verificare")}</summary><pre className="mt-2 whitespace-pre-wrap text-xs">{JSON.stringify(quality.rules_to_check_by_eye, null, 2)}</pre></details>}
          </>}
        </Panel>
        {voiceConsent && <VoiceConsent key={voiceConsent.scope} request={voiceConsent} tr={tr} busy={busy} submit={() => void change(() => creative(path + "/qc/voice-consent", "POST", { scope: voiceConsent.scope, authorize: true }), tr("Voice authorization recorded.", "Autorizzazione vocale registrata."))} />}
        {reviewRequest && <HumanReview key={reviewRequest.token} request={reviewRequest} path={path} tr={tr} busy={busy} submit={evidence => void change(() => creative(path + "/qc/evidence", "POST", { token: reviewRequest.token, evidence }), tr("Evidence recorded.", "Evidenze registrate."))} />}
        <Panel title={tr("Delivered versions", "Versioni consegnate")}>
          {doc.versions.map(v => <div key={v.id} className="space-y-2 border-b pb-3 last:border-0"><p className="text-sm font-medium">{v.id} · {v.at}</p>{v.note && <p className="text-sm">{v.note === "delivered by the pipeline" ? tr("Delivered after its quality control", "Consegnato dopo il controllo qualità") : v.note}</p>}{Boolean(v.changed_after_approval?.length) && <details className="text-sm"><summary>{tr("Changes after approval", "Modifiche dopo l’approvazione")}</summary><pre className="mt-2 whitespace-pre-wrap text-xs">{JSON.stringify(v.changed_after_approval, null, 2)}</pre></details>}{doc.assets.filter(a => a.path in (v.files ?? {})).map(a => <AssetCard key={a.id} asset={a} path={path} tr={tr} />)}</div>)}
          {!doc.versions.length && <p className="text-sm text-muted-foreground">{tr("Nothing delivered yet.", "Nessuna consegna.")}</p>}
        </Panel>
      </>}
    </>}
  </main>;
}

export function CreativePage() {
  const { projectId } = useParams({ from: "/creative/$projectId" });
  const locale = useLocale();
  const tr = useCallback<Translate>((english, italian) => locale === "it" ? italian : english, [locale]);
  const owner = useIsAccountOwner();
  const { projects, hasLoaded, loadFailed } = useChatProjects();
  const project = projects.find(p => p.id === projectId);
  if (!owner) return <div className="p-6"><Notice error>{tr("Creative Studio is available to the owner account.", "Creative Studio è disponibile per l’account proprietario.")}</Notice></div>;
  if (!project) return <div className="p-6"><Notice error={hasLoaded || loadFailed}>{loadFailed ? tr("Could not load projects.", "Impossibile caricare i progetti.") : hasLoaded ? tr("Project not found.", "Progetto non trovato.") : tr("Loading projects…", "Caricamento progetti…")}</Notice></div>;
  return <Workspace key={projectId} id={projectId} title={project.name} tr={tr} />;
}
