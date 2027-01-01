// SPDX-License-Identifier: AGPL-3.0-only
import { useEffect, useRef, useState } from "react";
import { useDevices } from "@/features/devices";
import { listProviderConfigs, type ProviderConfig } from "@/features/chat";
import { creative, errorText, kinds, type Confirmation, type Kind, type KindSettings, type Settings, type TimelineEngine, type Translate } from "./api";
import { Action, Field, inputClass, Notice, Panel } from "./ui";
import { canInstall, chosen, toInstall, type Installs } from "./app-installs";

type Scope = "account" | "project";
type SettingsResponse = { settings: Settings; stored: Partial<Settings> };
const kindLabels: Record<Kind, [string, string]> = { image: ["Image", "Immagine"], video: ["Video", "Video"], voice: ["Voice", "Voce"], music: ["Music", "Musica"] };

export function GenerationPanel({ path, confirmations, refresh, tr }: {
  path: string; confirmations: Confirmation[]; refresh: () => Promise<void>; tr: Translate;
}) {
  const [scope, setScope] = useState<Scope>("project");
  const [kind, setKind] = useState<Kind>("image");
  const [generation, setGeneration] = useState<SettingsResponse | null>(null);
  const [providers, setProviders] = useState<ProviderConfig[]>([]);
  const [providerError, setProviderError] = useState("");
  const [spending, setSpending] = useState<{ month: string; spent_month_usd: number } | null>(null);
  const [edited, setDraft] = useState<KindSettings | null>(null);
  const draft = edited ?? generation?.settings.kinds[kind] ?? null;
  const [limits, setLimits] = useState({ project_usd: "", month_usd: "" });
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const lock = useRef(false);
  const base = (scope === "project" ? path : "") + "/generation/settings";

  useEffect(() => {
    const controller = new AbortController();
    void creative<SettingsResponse>(base, "GET", undefined, controller.signal).then(result => {
      if (!controller.signal.aborted) {
        setGeneration(result);
        setLimits({ project_usd: String(result.settings.limits.project_usd), month_usd: String(result.settings.limits.month_usd) });
      }
    }).catch(e => { if (!controller.signal.aborted) setError(errorText(e)); });
    return () => controller.abort();
  }, [base]);
  useEffect(() => {
    let alive = true;
    void listProviderConfigs().then(p => { if (alive) setProviders(p); }).catch(e => { if (alive) setProviderError(errorText(e)); });
    void creative<{ month: string; spent_month_usd: number }>("/generation/spending").then(s => { if (alive) setSpending(s); }).catch(e => { if (alive) setError(errorText(e)); });
    return () => { alive = false; };
  }, []);

  async function mutate(fn: () => Promise<void>, success: string) {
    if (lock.current) return;
    lock.current = true; setBusy(true); setError(""); setMessage("");
    try { await fn(); setMessage(success); }
    catch (e) { setError(errorText(e)); }
    finally { lock.current = false; setBusy(false); }
  }
  async function save(values: unknown) {
    await creative(base, "PUT", values);
    const r = await creative<SettingsResponse>(base);
    setGeneration(r);
    setDraft(null);
    setLimits({ project_usd: String(r.settings.limits.project_usd), month_usd: String(r.settings.limits.month_usd) });
  }
  function updateRemote(update: Partial<NonNullable<KindSettings["remote"]>>) {
    if (draft) setDraft({ ...draft, remote: { provider_id: "", model: "", price: null, ...draft.remote, ...update } });
  }
  return <div className="space-y-4">
    <Panel title={tr("Cost approvals", "Conferme di spesa")}>
      {confirmations.length === 0 && <p className="text-sm text-muted-foreground">{tr("No requests awaiting approval.", "Nessuna richiesta in attesa.")}</p>}
      {confirmations.map(c => <div key={c.id} className="space-y-2 rounded-lg border p-3">
        <p className="font-medium text-sm break-all">{c.kind} · {c.model} · {c.provider}</p>
        <p className="text-sm">{c.reason}</p>
        {c.request != null && <details className="text-sm"><summary>{tr("Exact request", "Richiesta esatta")}</summary><pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap break-all text-xs">{JSON.stringify(c.request, null, 2)}</pre></details>}
        <p className="text-sm">{tr("Estimated cost:", "Costo stimato:")} {c.estimate_usd == null ? tr("Unknown", "Sconosciuto") : "$" + c.estimate_usd}</p>
        <p className="text-xs text-muted-foreground">{tr("Approval authorizes only this request. Return to the chat to resume generation.", "La conferma autorizza solo questa richiesta. Torna nella chat per riprendere la generazione.")}</p>
        <div className="flex flex-wrap gap-2">{([true, false] as const).map(approve => <Action key={String(approve)} disabled={busy} variant={approve ? "default" : "outline"} onClick={() => void mutate(async () => {
          await creative(path + "/generation/confirmations/" + encodeURIComponent(c.id), "POST", { approve }); await refresh();
        }, approve ? tr("Cost approved.", "Spesa approvata.") : tr("Request declined.", "Richiesta rifiutata."))}>{approve ? tr("Approve cost", "Approva spesa") : tr("Decline", "Rifiuta")}</Action>)}</div>
      </div>)}
    </Panel>
    {error && <Notice error>{error}</Notice>}
    {message && <Notice>{message}</Notice>}
    <Panel title={tr("Generation settings", "Impostazioni generazione")} action={<select aria-label={tr("Settings scope", "Ambito impostazioni")} className={inputClass + " max-w-48"} value={scope} disabled={busy} onChange={e => { setGeneration(null); setDraft(null); setError(""); setMessage(""); setScope(e.target.value as Scope); }}><option value="project">{tr("This project", "Questo progetto")}</option><option value="account">{tr("Account defaults", "Predefinite account")}</option></select>}>
      <div className="flex flex-wrap gap-2">{kinds.map(k => <Action key={k} disabled={busy} variant={kind === k ? "default" : "outline"} onClick={() => { setDraft(null); setKind(k); }}>{tr(...kindLabels[k])}</Action>)}</div>
      {!draft ? <p className="text-sm text-muted-foreground">{tr("Loading settings…", "Caricamento impostazioni…")}</p> : <>
        {scope === "project" && <p className="text-xs text-muted-foreground">{generation?.stored.kinds?.[kind] ? tr("Project override", "Personalizzazione progetto") : tr("Inherited from account. Saving creates a project override.", "Ereditata dall’account. Salvando crei una personalizzazione.")}</p>}
        <div className="grid gap-3 md:grid-cols-2">
          <Field label={tr("Routing mode", "Modalità di routing")}><select className={inputClass} value={draft.mode} disabled={busy} onChange={e => setDraft({ ...draft, mode: e.target.value as KindSettings["mode"] })}>
            <option value="local_only">{tr("Local only", "Solo locale")}</option><option value="local_then_remote">{tr("Local, then remote", "Locale, poi remoto")}</option><option value="remote_first">{tr("Remote first", "Remoto preferito")}</option>
          </select></Field>
          <Field label={tr("Local model ID (optional)", "ID modello locale (facoltativo)")}><input className={inputClass} value={draft.local_model ?? ""} disabled={busy} onChange={e => setDraft({ ...draft, local_model: e.target.value || null })} /></Field>
        </div>
        <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={draft.remote !== null} disabled={busy} onChange={e => setDraft({ ...draft, remote: e.target.checked ? { provider_id: "", model: "", price: null } : null })} />{tr("Configure remote provider", "Configura provider remoto")}</label>
        {draft.remote && <>
          {providerError && <Notice error>{providerError}</Notice>}
          <div className="grid gap-3 md:grid-cols-2">
            <Field label={tr("Saved connection", "Connessione salvata")}><select className={inputClass} value={draft.remote.provider_id} disabled={busy} onChange={e => updateRemote({ provider_id: e.target.value })}>
              <option value="">{tr("Select connection", "Seleziona connessione")}</option>
              {draft.remote.provider_id && !providers.some(p => p.id === draft.remote?.provider_id) && <option value={draft.remote.provider_id}>{draft.remote.provider_id}</option>}
              {providers.map(p => <option key={p.id} value={p.id}>{p.display_name}{!p.is_enabled ? " (" + tr("disabled", "disattivata") + ")" : ""}</option>)}
            </select></Field>
            <Field label={tr("Remote model ID", "ID modello remoto")}><input className={inputClass} value={draft.remote.model} disabled={busy} onChange={e => updateRemote({ model: e.target.value })} /></Field>
          </div>
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={draft.remote.price !== null} disabled={busy} onChange={e => updateRemote({ price: e.target.checked ? { usd: Number.NaN, per: "image" } : null })} />{tr("Price is known", "Prezzo noto")}</label>
          {draft.remote.price && <div className="grid gap-3 md:grid-cols-2">
            <Field label={tr("Price (USD)", "Prezzo (USD)")}><input type="number" min="0" step="any" className={inputClass} value={Number.isFinite(draft.remote.price.usd) ? draft.remote.price.usd : ""} disabled={busy} onChange={e => updateRemote({ price: { per: draft.remote!.price!.per, usd: e.target.valueAsNumber } })} /></Field>
            <Field label={tr("Billing unit", "Unità fatturazione")}><select className={inputClass} value={draft.remote.price.per} disabled={busy} onChange={e => updateRemote({ price: { usd: draft.remote!.price!.usd, per: e.target.value as "image" | "second" | "1k_chars" } })}><option value="image">{tr("Image", "Immagine")}</option><option value="second">{tr("Second", "Secondo")}</option><option value="1k_chars">{tr("1,000 characters", "1.000 caratteri")}</option></select></Field>
          </div>}
          <p className="text-xs text-muted-foreground">{tr("Use the provider’s published price. An unknown price always requires approval.", "Usa il prezzo pubblicato dal provider. Un prezzo sconosciuto richiede sempre conferma.")}</p>
        </>}
        <Action variant="default" disabled={busy || Boolean(draft.remote && (!draft.remote.provider_id || !draft.remote.model.trim() || (draft.remote.price && (!Number.isFinite(draft.remote.price.usd) || draft.remote.price.usd < 0))))} onClick={() => void mutate(() => save({ kinds: { [kind]: draft } }), tr("Generation settings saved.", "Impostazioni generazione salvate."))}>{tr("Save model settings", "Salva impostazioni modello")}</Action>
      </>}
    </Panel>
    <Panel title={tr("Spending limits", "Limiti di spesa")}>
      {spending && <p className="text-sm">{tr("Account spending", "Spesa account")} ({spending.month}): <strong>${spending.spent_month_usd.toFixed(4)} USD</strong></p>}
      <div className="grid gap-3 md:grid-cols-2">
        <Field label={tr("Per project (USD)", "Per progetto (USD)")}><input className={inputClass} type="number" min="0" step="any" value={limits.project_usd} disabled={busy || !generation} onChange={e => setLimits({ ...limits, project_usd: e.target.value })} /></Field>
        <Field label={tr("Monthly account limit (USD)", "Limite mensile account (USD)")}><input className={inputClass} type="number" min="0" step="any" value={limits.month_usd} disabled={busy || !generation || scope === "project"} onChange={e => setLimits({ ...limits, month_usd: e.target.value })} /></Field>
      </div>
      <p className="text-xs text-muted-foreground">{tr("Above these limits the server asks for confirmation. Zero is the default; no automatic paid generations.", "Oltre questi limiti il server chiede conferma. Zero è il valore predefinito; nessuna generazione a pagamento automatica.")}</p>
      <Action variant="default" disabled={busy || !generation || !limits.project_usd.trim() || !Number.isFinite(Number(limits.project_usd)) || Number(limits.project_usd) < 0 || (scope === "account" && (!limits.month_usd.trim() || !Number.isFinite(Number(limits.month_usd)) || Number(limits.month_usd) < 0))} onClick={() => void mutate(() => save({ limits: { project_usd: Number(limits.project_usd), ...(scope === "account" ? { month_usd: Number(limits.month_usd) } : {}) } }), tr("Limits saved.", "Limiti salvati."))}>{tr("Save limits", "Salva limiti")}</Action>
    </Panel>
  </div>;
}

interface AppInfo {
  app: string; available: boolean; installed?: boolean; installable?: boolean; restricted?: boolean; path?: string; version?: string; source?: string;
  grants?: { gpu: boolean; outsideProject: string[] }; problems: string[];
  installing?: { stage: string; step: number; steps: number };
  /** Still being asked: what is shown is the last answer, or nothing yet. */
  checking?: boolean;
  capabilities: Record<string, { ok: boolean; reason?: string }>;
}
interface AppList { apps: Record<string, AppInfo>; installs?: Installs }
interface Desktop {
  linked: boolean; online?: boolean; ready?: boolean; device?: string; root?: string; folder?: string;
}
const APP_NAMES: Record<string, [string, string]> = { filmcraft: ["FilmCraft", "FilmCraft"], ffmpeg: ["FFmpeg", "FFmpeg"], soundcraft: ["SoundCraft", "SoundCraft"], photocraft: ["PhotoCraft", "PhotoCraft"], effectcraft: ["EffectCraft", "EffectCraft"], vectorcraft: ["VectorCraft", "VectorCraft"], designcraft: ["DesignCraft", "DesignCraft"], lightcraft: ["LightCraft", "LightCraft"], build123d: ["build123d (3D / CAD)", "build123d (3D / CAD)"], platformio: ["Firmware for Arduino (PlatformIO)", "Firmware per Arduino (PlatformIO)"], gamekit: ["Games (Godot + Blender)", "Giochi (Godot + Blender)"], "gamekit-real": ["Games: realistic models", "Giochi: modelli realistici"] };
const appName = (app: string, tr: Translate) => APP_NAMES[app] ? tr(...APP_NAMES[app]) : app;

/** Everything that is missing, or only what is ticked: one after the other, on the server. */
function InstallPanel({ possible, selected, select, installs, busy, install, stop, tr }: {
  possible: string[]; selected: ReadonlySet<string>; select: (apps: string[]) => void; installs: Installs | null;
  busy: boolean; install: (apps: string[]) => void; stop: () => void; tr: Translate;
}) {
  const ticked = chosen(possible, selected);
  const failed = Object.entries(installs?.failed ?? {});
  if (!possible.length && !installs?.running && !failed.length) return null;
  const total = installs ? installs.done.length + Object.keys(installs.failed).length + installs.waiting.length + (installs.now ? 1 : 0) : 0;
  return <Panel title={tr("Install applications", "Installa applicazioni")} action={possible.length > 0 && <div className="flex flex-wrap gap-2">
    <Action variant="default" disabled={busy} onClick={() => install(possible)}>{tr("Install all", "Installa tutto")} ({possible.length})</Action>
    <Action disabled={busy || !ticked.length} onClick={() => install(ticked)}>{tr("Install selected", "Installa selezionati")} ({ticked.length})</Action>
  </div>}>
    {possible.length > 0 && <>
      <p className="text-xs text-muted-foreground">{tr("They are installed one at a time on this computer, and go on if you close the page.", "Vengono installate una alla volta su questo computer, e continuano anche se chiudi la pagina.")}{possible.includes("gamekit") && " " + tr("The game tools alone are about 900 MB to download and need 6 GB free.", "I soli strumenti per i giochi sono circa 900 MB da scaricare e richiedono 6 GB liberi.")}</p>
      <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">{possible.map(app => <label key={app} className="flex items-center gap-2 text-sm">
        <input type="checkbox" checked={selected.has(app)} disabled={busy} onChange={e => select(e.target.checked ? [...selected, app] : [...selected].filter(one => one !== app))} />{appName(app, tr)}
      </label>)}</div>
      <div className="flex flex-wrap gap-2">
        <Action disabled={busy || ticked.length === possible.length} onClick={() => select(possible)}>{tr("Select all", "Seleziona tutto")}</Action>
        <Action disabled={busy || !ticked.length} onClick={() => select([])}>{tr("Select none", "Deseleziona tutto")}</Action>
      </div>
    </>}
    {installs?.running && <Notice><div className="flex flex-wrap items-center justify-between gap-2">
      <span>{tr("Installing", "Installazione in corso")}: {installs.now ? appName(installs.now, tr) : "…"} ({Math.min(total, installs.done.length + failed.length + 1)}/{total}){installs.waiting.length > 0 && <> · {tr("then", "poi")} {installs.waiting.map(app => appName(app, tr)).join(", ")}</>}</span>
      {installs.waiting.length > 0 && <Action disabled={busy} onClick={stop}>{tr("Stop after this one", "Fermati dopo questa")}</Action>}
    </div></Notice>}
    {failed.map(([app, why]) => <Notice key={app} error>{appName(app, tr)}: {why}</Notice>)}
  </Panel>;
}

function AppCard({ app, update, busy, queued, tr }: { app: AppInfo; update: (path: string, method: string, data?: unknown) => void; busy: boolean; queued: boolean; tr: Translate }) {
  const [folders, setFolders] = useState((app.grants?.outsideProject ?? []).join("\n"));
  const [gpu, setGpu] = useState(app.grants?.gpu ?? false);
  return <Panel title={appName(app.app, tr)} action={queued ? <span className="text-sm text-muted-foreground">{tr("In the queue", "In coda")}</span> : canInstall(app) ? <Action disabled={busy} onClick={() => update("/apps/" + app.app + "/install", "POST")}>{tr("Install pinned version", "Installa versione verificata")}</Action> : undefined}>
    <p className="text-sm">{app.checking ? tr("Checking…", "Verifica in corso…") : app.available ? tr("Available", "Disponibile") : tr("Unavailable", "Non disponibile")} {app.version}</p>
    {app.path && <p className="text-xs text-muted-foreground break-all">{app.path}</p>}
    {app.installing && <Notice>{tr("Installing", "Installazione in corso")}: {app.installing.stage} ({app.installing.step}/{app.installing.steps})</Notice>}
    {app.problems?.map((p, i) => <Notice key={i}>{p}</Notice>)}
    <div className="space-y-1 text-sm">{Object.entries(app.capabilities ?? {}).map(([cap, c]) => <div key={cap} className="flex flex-wrap gap-2 justify-between"><code className="break-all">{cap}</code><span className="text-muted-foreground">{c.ok ? tr("Ready", "Pronto") : c.reason ?? tr("Unavailable", "Non disponibile")}</span></div>)}</div>
    {app.checking && !app.grants ? null : app.restricted ? <p className="text-xs text-muted-foreground">{tr("Headless CPU operation, project media only; no external folders or GPU.", "Operazioni headless su CPU, solo risorse del progetto; niente cartelle esterne o GPU.")}</p> : app.grants ? <>
    <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={gpu} disabled={busy} onChange={e => setGpu(e.target.checked)} />{tr("Allow GPU for this app", "Consenti GPU a questa applicazione")}</label>
    <Field label={tr("Additional server folders, read-only (one per line)", "Cartelle aggiuntive server, sola lettura (una per riga)")}><textarea rows={2} className={inputClass} value={folders} disabled={busy} onChange={e => setFolders(e.target.value)} /></Field>
    <Action disabled={busy} onClick={() => update("/apps/" + app.app + "/grants", "PUT", { gpu, outsideProject: folders.split(/\r?\n/).map(x => x.trim()).filter(Boolean) })}>{tr("Save permissions", "Salva permessi")}</Action>
    </> : <Notice>{tr("Permissions unavailable. Refresh the application list before editing permissions.", "Permessi non disponibili. Aggiorna la lista delle applicazioni prima di modificarli.")}</Notice>}
  </Panel>;
}

/** ``desktopBridge`` off: a project without Creative Studio, where only the apps of the whole server matter. */
export function ApplicationsPanel({ path, tr, engine = "auto", onEngineChange, preferenceBusy, desktopBridge = true }: { path: string; desktopBridge?: boolean; tr: Translate; engine?: TimelineEngine; onEngineChange?: (engine: TimelineEngine) => void; preferenceBusy?: boolean }) {
  const [apps, setApps] = useState<AppInfo[]>([]);
  const { data: devices, error: deviceError } = useDevices();
  const [desktop, setDesktop] = useState<Desktop | null>(null);
  const [device, setDevice] = useState("");
  const [root, setRoot] = useState("");
  const selectedDevice = devices?.devices.find(d => d.id === device);
  const [folder, setFolder] = useState("");
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(true);
  const [loaded, setLoaded] = useState(false);
  const [installs, setInstalls] = useState<Installs | null>(null);
  const [selected, setSelected] = useState<ReadonlySet<string>>(new Set());
  const listed = (answer: AppList) => { setApps(Object.values(answer.apps)); setInstalls(answer.installs ?? null); };
  async function refresh(fresh = false, signal?: AbortSignal) {
    const result = await Promise.allSettled([
      creative<AppList>("/apps" + (fresh ? "?fresh=true" : ""), "GET", undefined, signal),
      desktopBridge ? creative<Desktop>(path + "/desktop", "GET", undefined, signal) : null,
    ]);
    if (signal?.aborted) return;
    if (result[0].status === "fulfilled") { listed(result[0].value); setLoaded(true); }
    if (result[1].status === "fulfilled" && result[1].value) {
      const d = result[1].value; setDesktop(d); setDevice(d.device ?? ""); setRoot(d.root ?? ""); setFolder(d.folder ?? "");
    }
    const errors = result.filter(r => r.status === "rejected").map(r => errorText(r.reason));
    setError(errors.join(" · "));
  }
  useEffect(() => {
    const controller = new AbortController();
    const initial = window.setTimeout(() => {
      void refresh(false, controller.signal).finally(() => { if (!controller.signal.aborted) setBusy(false); });
    }, 0);
    return () => { window.clearTimeout(initial); controller.abort(); };
    // The parent keys this panel by project.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path]);
  // Checks and installs go on in the server: ask how far they are until they end.
  const checking = apps.some(app => app.checking);
  const installing = checking || Boolean(installs?.running) || apps.some(app => app.installing);
  useEffect(() => {
    if (!installing) return;
    const timer = window.setInterval(() => {
      creative<AppList>("/apps", "GET").then(listed, () => undefined);
    }, checking ? 1500 : 3000);
    return () => window.clearInterval(timer);
  }, [installing, checking]);
  async function update(url: string, method: string, data?: unknown) {
    if (busy) return;
    setBusy(true); setError(""); setMessage("");
    try {
      await creative(url, method, data);
      await refresh();
      setMessage(tr("Operation completed.", "Operazione completata."));
    } catch (e) { setError(errorText(e)); }
    finally { setBusy(false); }
  }
  async function queue(method: "POST" | "DELETE", names?: string[]) {
    if (busy) return;
    setBusy(true); setError(""); setMessage("");
    try {
      setInstalls(await creative<Installs>("/apps/install", method, names && { apps: names }));
      if (names) setSelected(new Set([...selected].filter(app => !names.includes(app))));
    } catch (e) { setError(errorText(e)); }
    finally { setBusy(false); }
  }
  return <div className="space-y-4">
    {error && <Notice error>{error}</Notice>}{message && <Notice>{message}</Notice>}
    {loaded && <InstallPanel possible={toInstall(apps, installs)} selected={selected} select={names => setSelected(new Set(names))} installs={installs} busy={busy} install={names => void queue("POST", names)} stop={() => void queue("DELETE")} tr={tr} />}
    <div className="flex justify-end"><Action disabled={busy} onClick={() => { setBusy(true); void refresh(true).finally(() => setBusy(false)); }}>{tr("Check apps and desktop", "Verifica app e desktop")}</Action></div>
    {onEngineChange && <Panel title={tr("Timeline engine", "Motore di montaggio")}>
      <Field label={tr("Project preference", "Preferenza del progetto")}><select className={inputClass} value={engine} disabled={preferenceBusy} onChange={e => onEngineChange(e.target.value as TimelineEngine)}>
        <option value="auto">{tr("Automatic (complete pipeline)", "Automatico (pipeline completa)")}</option>
        <option value="filmcraft">FilmCraft</option><option value="ffmpeg">FFmpeg</option>
      </select></Field>
      <p className="text-xs text-muted-foreground">{tr("Applies to the next draft. A selected engine must be available; there is no silent fallback. Reviewed drafts keep their original engine.", "Si applica alla prossima bozza. Il motore selezionato deve essere disponibile: non viene sostituito automaticamente. Le bozze già revisionate mantengono il loro motore.")}</p>
    </Panel>}
    {!loaded && busy && <Notice>{tr("Checking installed applications…", "Verifica applicazioni installate…")}</Notice>}
    {apps.map(app => <AppCard key={app.app + JSON.stringify(app.grants)} app={app} tr={tr} busy={busy} queued={Boolean(installs && (installs.now === app.app || installs.waiting.includes(app.app)))} update={(url, method, data) => void update(url, method, data)} />)}
    {desktopBridge && <Panel title={tr("Desktop bridge", "Ponte desktop")}>
      {deviceError && <Notice error>{deviceError}</Notice>}
      <p className="text-sm">{desktop?.linked ? desktop.ready ? tr("Desktop connected, bridge ready.", "Desktop connesso, ponte pronto.") : desktop.online ? tr("Device online, bridge unavailable.", "Dispositivo online, ponte non disponibile.") : tr("Linked device offline.", "Dispositivo associato offline.") : tr("No linked desktop.", "Nessun desktop associato.")}</p>
      <p className="text-xs text-muted-foreground">{tr("Choose a connected device and an allowed folder containing this same project. No additional network ports are opened.", "Seleziona un dispositivo connesso e una cartella autorizzata che contiene questo stesso progetto. Non vengono aperte porte aggiuntive.")}</p>
      <div className="grid gap-3 md:grid-cols-3">
        <Field label={tr("Device", "Dispositivo")}><select className={inputClass} value={device} disabled={busy} onChange={e => { setDevice(e.target.value); setRoot(""); setFolder(""); }}>
          <option value="">{tr("Choose a device", "Scegli un dispositivo")}</option>
          {device && !selectedDevice && <option value={device}>{device}</option>}
          {devices?.devices.map(d => <option key={d.id} value={d.id} disabled={!d.online}>{d.name}{!d.online && " (offline)"}</option>)}
        </select></Field>
        <Field label={tr("Allowed folder", "Cartella autorizzata")}><select className={inputClass} value={root} disabled={busy || !selectedDevice?.online} onChange={e => { setRoot(e.target.value); setFolder(""); }}>
          <option value="">{tr("Choose a folder", "Scegli una cartella")}</option>
          {root && !selectedDevice?.roots.some(r => r.id === root) && <option value={root}>{root}</option>}
          {selectedDevice?.roots.map(r => <option key={r.id} value={r.id}>{r.name} · {r.path}</option>)}
        </select></Field>
        <Field label={tr("Relative folder", "Cartella relativa")}><input className={inputClass} value={folder} disabled={busy} onChange={e => setFolder(e.target.value)} /></Field>
      </div>
      <div className="flex flex-wrap gap-2">
        <Action disabled={busy || !selectedDevice?.online || !selectedDevice.roots.some(r => r.id === root)} onClick={() => void update(path + "/desktop", "PUT", { device: device.trim(), root: root.trim(), folder: folder.trim() })}>{tr("Link desktop", "Associa desktop")}</Action>
        <Action disabled={busy || !desktop?.linked} onClick={() => void update(path + "/desktop", "PUT", { device: null })}>{tr("Unlink", "Disassocia")}</Action>
        <Action disabled={busy || !desktop?.ready} onClick={() => void update(path + "/desktop/start", "POST", {})}>{tr("Open FilmCraft", "Apri FilmCraft")}</Action>
        <Action disabled={busy || !desktop?.ready} onClick={() => void update(path + "/desktop/stop", "POST")}>{tr("Stop bridge session", "Termina sessione ponte")}</Action>
      </div>
    </Panel>}
  </div>;
}
