<p align="center">
  <img alt="Ganjalf Studio" src="images/ganjalf-banner.svg" width="100%" />
</p>

<h3 align="center">Una piattaforma per far lavorare i modelli locali come agenti, sul tuo computer.</h3>

<p align="center">
  <a href="#-cosa-fa">Cosa fa</a> •
  <a href="#-come-lavora">Come lavora</a> •
  <a href="#-provato-con-un-modello-vero">Provato</a> •
  <a href="#-avvio-e-aggiornamento">Avvio</a> •
  <a href="#-impostazioni-consigliate">Impostazioni</a> •
  <a href="#-le-skill">Skill</a> •
  <a href="#-documentazione">Documentazione</a> •
  <a href="#-licenza-e-crediti">Licenza</a>
</p>

Dai a Ganjalf un lavoro e una cartella: il modello legge il progetto, scrive i file, esegue i comandi e controlla il risultato. Un lavoro grande lo divide in attività per più agenti, e un revisore separato lo verifica alla fine. Tu segui tutto dall'interfaccia e decidi che cosa può fare senza chiedere.

I modelli girano in locale con llama.cpp. Puoi anche collegare provider remoti, ma Ganjalf non ci passa mai da solo.

> **Progetto non ufficiale.** Ganjalf Studio nasce come fork di [Unsloth Studio](https://github.com/unslothai/unsloth) e non è affiliato a Unsloth AI. L'addestramento dei modelli è stato tolto: qui si fa solo inferenza e lavoro da agente.

<p align="center">
  <img alt="Un piano vero nella pagina Lavori: l'attività, la revisione 1 respinta, due correzioni e la revisione 3 superata" src="images/ganjalf/piano-revisioni.png" width="100%" />
  <br />
  <sub>Un piano vero, eseguito da Qwen4-35B-A3B su una RTX 4060 da 8 GB: il revisore respinge il lavoro, l'agente lo corregge e la terza revisione lo approva.</sub>
</p>

## ✨ Cosa fa

| | |
|---|---|
| **Lavora nella cartella del progetto** | legge, cerca e modifica i file, usa il terminale, lascia accesi i server che servono. I comandi girano con limiti e controlli, in una sandbox dove il sistema la offre |
| **Pianifica e divide** | `run_plan` crea attività con dipendenze, le affida agli agenti, ritenta quelle fallite e cerca un'altra strada per ciò che resta. La modalità **Plan** invece ti mostra il piano e aspetta la tua approvazione |
| **Fa controllare il risultato** | il revisore riceve la richiesta e i file cambiati, non il racconto di chi li ha scritti, ed esegue i test. Se trova problemi gravi, il lavoro torna indietro; la revisione successiva deve dire se ciò che mancava ora c'è |
| **Chiede quando deve decidere tu** | un agente che dovrebbe indovinare si ferma con una domanda: il piano va in pausa, la domanda compare in chat e in *Lavori*, e con la tua risposta il lavoro riparte da dov'era. La risposta resta nella memoria del progetto come decisione tua |
| **Dice che cosa non si può fare** | un requisito che dipende da qualcosa che non c'è (dati, un servizio, un pacchetto) non viene inventato né "corretto" all'infinito: il piano finisce e risulta non verificato, con il motivo in testa |
| **Distingue finito da verificato** | esegue i test del progetto prima e dopo: un test già rotto non conta contro il lavoro, uno rotto dal lavoro sì. Se niente dimostra che funziona, lo dice |
| **Si può tornare indietro** | ogni piano sa com'erano i file e quale attività li ha cambiati; si ripristina un file, o tutto, senza perdere le modifiche fatte da te |
| **Ricorda il progetto** | decisioni, insidie e soluzioni con il loro grado di certezza; solo tu o un test confermate una voce, e ogni agente riceve quelle che riguardano il suo compito |
| **Non perde il lavoro** | attività, piani e processi sono salvati. Dopo un riavvio ciò che era in corso risulta interrotto, mai completato, e va verificato prima di riprendere |
| **Mostra che cosa ha fatto** | linea del tempo, cronologia delle esecuzioni in parole semplici, dettagli tecnici a richiesta |
| **Un modello per ruolo** | con più modelli caricati scegli chi pianifica, chi programma, chi cerca e chi revisiona; volendo, anche un modello di un altro computer o di un provider |
| **Vede le pagine che crea** | `check_page` le apre in un browser, le usa (clic, campi, attese) e restituisce errori, testo e screenshot |
| **Monta filmati e audio** | con FFmpeg, da un progetto con le sue versioni; il file esportato viene letto fino alla fine prima di dirlo pronto |
| **Si usa da ogni dispositivo di casa** | stesse funzioni da PC, portatile, telefono e tablet, aggiornate in tempo reale; una vista semplice per la TV. I file di un progetto possono restare [su un altro tuo computer](docs/GANJALF_DEVICES.md) |
| **Chiede il permesso** | regole per progetto, e conferma per `git push`, pubblicazioni e altre azioni che vedono altre persone |
| **Skill e plugin** | skill `SKILL.md`, anche scritte dal modello, e plugin di Claude Code |
| **API** | compatibile con OpenAI e con l'API Messages di Anthropic: `unsloth start claude` avvia Claude Code sul modello locale |

Restano da Unsloth Studio la chat, gli altri formati (safetensors, MLX), immagini, video e audio, la ricerca nei documenti e l'export in GGUF.

**Tutte le funzioni, con i dettagli e le variabili:** [docs/GANJALF_FEATURES.md](docs/GANJALF_FEATURES.md).

## 🧭 Come lavora

```
richiesta ─► il modello della chat ─► strumenti: file, terminale, web, check_page
                    │
                    └─► run_plan ─► attività 1 ─► attività 2 ─► … ─► revisione ─► resoconto
                                     (agenti, con nuovi tentativi)       │
                                              ▲                          │ respinto
                                              └──────── correzione ◄─────┘
```

- **In chat** il piano è una scheda che si aggiorna mentre gli agenti lavorano.
- **In Lavori**, nella barra laterale, trovi tutti i piani, le esecuzioni e i processi in background.
- **Se il server si ferma**, il piano resta lì con quello che era finito e quello che non lo era. Nella sua chat scegli *Verifica e riprendi* oppure *Abbandona*. Nessun comando viene rieseguito da solo.

<p align="center">
  <img alt="La pagina Lavori con tre piani interrotti da un riavvio, ognuno con Apri la chat, Era già fatta e Abbandona" src="images/ganjalf/lavori-interrotti.png" width="85%" />
  <br />
  <sub>Piani interrotti da un riavvio del server: nessuno risulta completato, e sei tu a decidere come continuare.</sub>
</p>

### In pratica

Schermate dal PC su cui Ganjalf è stato provato, con lavori veri del modello locale.

<table>
  <tr>
    <td width="50%" valign="top">
      <img alt="Dettagli della prima revisione: rilievo critico su tariffe.py riga 15, con la prova ottenuta eseguendo il codice" src="images/ganjalf/revisione-respinta.png" width="100%" />
      <sub><b>Il revisore trova l'errore.</b> Confronta il risultato con la specifica, esegue il codice e indica file, riga e prova: qui una formula che ignorava "ora o frazione".</sub>
    </td>
    <td width="50%" valign="top">
      <img alt="Il piano si ferma con una domanda sull'arrotondamento dell'IVA, con tre risposte proposte" src="images/ganjalf/domanda.png" width="100%" />
      <sub><b>Il piano chiede invece di indovinare.</b> L'agente ha trovato nel codice una nota che lasciava al cliente la scelta dell'arrotondamento: il piano si è fermato con la domanda ed è ripartito con la risposta.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img alt="Un piano con quattro moduli indipendenti eseguiti due alla volta e un quinto che parte dopo tutti" src="images/ganjalf/piano-parallelo.png" width="100%" />
      <sub><b>Più agenti insieme.</b> Quattro moduli indipendenti, due alla volta come gli slot del modello, e il quinto solo quando gli altri sono finiti. Revisione superata senza rilievi.</sub>
    </td>
    <td width="50%" valign="top">
      <img alt="La memoria del progetto: voci non verificate, confermate e una sostituita" src="images/ganjalf/memoria.png" width="100%" />
      <sub><b>La memoria del progetto.</b> Le note degli agenti restano "non verificate" finché tu non le confermi; una voce sostituita non viene più detta a nessuno. La convenzione confermata è stata seguita dall'agente senza che il prompt la nominasse.</sub>
    </td>
  </tr>
</table>

Piani e sotto-agenti funzionano con i modelli GGUF in llama.cpp, e i piani chiedono almeno 32.768 token di contesto. Guida completa: [docs/GANJALF_AGENT_ENGINE.md](docs/GANJALF_AGENT_ENGINE.md).

## 🧪 Provato con un modello vero

Il 10 dicembre 2026 Ganjalf è stato messo alla prova su un PC normale (i7-12700K, 64 GB di RAM, RTX 4060 da 8 GB) con **Qwen4-35B-A3B** (GGUF Q4, 128k di contesto, 2 slot): 14 piani e diverse prove in chat, ognuno in un progetto separato, con il risultato controllato da un verificatore che il modello non vedeva.

- **Ha funzionato:** revisioni che respingono il lavoro sbagliato e approvano quello giusto, correzioni dopo un rifiuto, domande all'utente con pausa e ripresa, dipendenze e agenti in parallelo, coda tra due piani contemporanei, test già rotti riconosciuti come tali, memoria confermata rispettata, file grandi, vuoti e con nomi particolari, processi in background. Nessun dato inventato quando qualcosa era impossibile.
- **Ha trovato problemi, poi corretti:** cicli di revisione in più per regole troppo rigide, un piano dichiarato "verificato" senza il file richiesto, un controllo che scartava le attività di revisione, la memoria che non salvava la tua risposta come decisione. I dettagli sono nella [guida del motore](docs/GANJALF_AGENT_ENGINE.md).
- **Resta da sapere:** quanto spesso un modello locale dichiara "fatto" un lavoro diverso da quello chiesto. La revisione serve proprio a questo: tienila attiva (`review: true`) per i lavori che contano.

## 🚀 Avvio e aggiornamento

Piattaforme: Linux e Windows x86_64, Mac con Apple Silicon. I Mac Intel non sono supportati: l'installer si ferma con un messaggio.

Da utente normale (non root):

```bash
git clone https://github.com/Hubert9204/Ganjalf-Studio
cd Ganjalf-Studio
bash scripts/ganjalf-launch.sh
```

Per aggiornare e riavviare, sempre:

```bash
cd ~/Ganjalf-Studio && git pull && bash scripts/ganjalf-launch.sh
```

Lo script tiene dati e ambiente in `~/.ganjalf-studio` (separati da un eventuale Unsloth Studio), installa da questo repository, sceglie la prima porta libera da `8888` e apre il browser. Dagli altri dispositivi si usa la stessa porta: con **Impostazioni → Accesso LAN** attivo, l'indirizzo di rete è `http://<IP del PC>:<stessa porta>` (lo stesso server, non un secondo). La cartella di lavoro di un progetto (*Modifica progetto → Cartella di lavoro → Scegli cartella*) la sceglie il proprietario da questo computer e dalla rete locale, non dall'accesso remoto via Internet. L'installazione scarica diversi GB; la GPU NVIDIA viene riconosciuta da sola.

- **Primo avvio dopo un aggiornamento**: se il `git pull` ha cambiato l'interfaccia o le dipendenze, lo script reinstalla e ricompila il frontend da solo, quindi ci mette qualche minuto in più. Il backend e le skill invece non richiedono reinstallazione.
- **`check_page`**: alla prima esecuzione lo script installa Playwright nell'ambiente di Studio e usa il Chrome/Chromium del sistema, o ne scarica uno (circa 150 MB). Ci prova una volta sola; se Chromium non parte per librerie mancanti: `GANJALF_PAGE_CHECK_DEPS=1 bash scripts/ganjalf-install-page-check.sh`. `GANJALF_PAGE_CHECK=0` lo disattiva.
- **Solo provider remoti**: `GANJALF_PROFILE=remote bash scripts/ganjalf-launch.sh` installa Studio per usare solo modelli remoti (OpenAI, Anthropic, OpenRouter, un server su un'altra macchina…), senza PyTorch, llama.cpp, whisper.cpp e audio.cpp: circa 1,8 GB invece di diversi GB, ma i modelli non girano su questo computer. Lo script se lo ricorda: i lanci successivi restano remoti finché non si lancia con `GANJALF_PROFILE=local`, che installa il resto sopra. Per l'installazione più piccola si parte da una cartella nuova (`GANJALF_HOME`).
- **Variabili utili**: `GANJALF_HOME`, `GANJALF_PORT`, `GANJALF_NO_BROWSER=1`, `GANJALF_AUTO_SKILLS=0`, `GANJALF_PAGE_CHECK=0`, `ROLLING_INSTRUCTION_PIN_GROUPS=0` (spegne le istruzioni fissate) e `UNSLOTH_NO_TORCH=1` (solo GGUF, installazione molto più piccola).

**Docker**: `docker/Dockerfile.studio` clona Studio da questo fork (argomento di build `UNSLOTH_STUDIO_REPO`) e include Playwright e Chromium per `check_page` (`--build-arg GANJALF_PAGE_CHECK=0` per toglierli, circa 400 MB). Con una GPU NVIDIA serve il NVIDIA Container Toolkit e l'opzione `--gpus all`.

```bash
docker buildx build -f docker/Dockerfile.studio -t ganjalf-studio docker/
docker run --rm --gpus all -p 8000:8000 -v ganjalf-data:/opt/unsloth-studio ganjalf-studio
```

In Docker lo script di avvio non gira: le skill di serie vengono copiate nel volume a ogni avvio del container, le variabili vanno impostate a mano. Per aggiornare: `docker exec <container> unsloth-studio-update` (segue `main` di questo fork; `--pypi` installa invece la release di Unsloth, sostituendo Ganjalf). Per avere `check_page` in un'immagine costruita prima, va ricostruita.

**Limite di memoria dei tool (Linux)**: il limite di *Impostazioni > Sicurezza > Limite di memoria* vale sulla memoria usata davvero (un controllo ogni secondo ferma il comando che lo supera). Lo spazio di indirizzi riservabile ha 48 GB in più, perché Node riserva circa 10 GB per ogni modulo WebAssembly e con un tetto stretto `vite build` non parte; si cambia con `GANJALF_SANDBOX_AS_HEADROOM_GB` (`0` torna al tetto rigido di Unsloth).

**Aggiornamenti**: Ganjalf si aggiorna solo da questo repository, mai dal pacchetto PyPI di Unsloth senza chiederlo. Quando `main` ha commit nuovi l'interfaccia mostra un avviso con il comando. Variabili e procedura di allineamento con Unsloth in [studio/GANJALF_UPDATES.md](studio/GANJALF_UPDATES.md).

Per le altre opzioni di installazione (HTTPS, accesso da rete locale, solo GGUF) valgono le [istruzioni di Unsloth](https://unsloth.ai/docs/new/studio/).

> **Attenzione:** gli strumenti lato server sono attivi per impostazione predefinita. Se esponi Studio fuori da `localhost`, proteggi la password o avvia con `--disable-tools`. Con i permessi "Full access" il modello può scrivere ovunque l'utente possa scrivere. Hook, server MCP locali e `run_agent` dei plugin eseguono comandi con i tuoi permessi: guarda l'anteprima prima di installare.

## 🔧 Impostazioni consigliate

Per un modello locale che lavora da agente (es. Qwen4-35B-A3B o Qwen3.6-35B-A3B con thinking), nel pannello delle impostazioni della chat:

| Impostazione | Valore | Perché |
|---|---|---|
| **Presence Penalty** | `0` (1.0 se va in loop) | predefinito con thinking per i Qwen 3.5/3.6/3.8 (1.5 resta senza thinking); durante le tool call un valore alto penalizza proprio tag, parametri e percorsi. Un 1.5 salvato in passato per un modello resta: rimettilo a 0 o usa il ripristino del valore consigliato |
| **Max Tool Calls Per Message** | `Max` | predefinito in Ganjalf; un valore salvato in passato resta finché non lo cambi |
| **Thinking Budget** | `Auto`, o ~4096 per i lavori lunghi | ragionamenti più brevi tra un passo e l'altro |
| Temperature / Top P / Top K / Min P | Qwen 3.6: 0.6 / 0.95 / 20 / 0. Qwen4: 1.0 / 0.95 / 20 / 0 (già predefinito) | campionamento consigliato per thinking e codice |
| Contesto | almeno 65.536 | sotto 32.768 `run_plan` non viene offerto |
| Thinking | acceso per i lavori agentici | |

Tabella completa per Qwen, Nemotron e Gemma in [studio/ganjalf_prompts/README.md](studio/ganjalf_prompts/README.md).

## 📜 Le skill

Una skill è una cartella con un file `SKILL.md`: un blocco YAML iniziale con `name` e `description`, poi le istruzioni in Markdown.

```markdown
---
name: revisore-codice
description: Rivede una modifica e segnala bug, test mancanti e problemi di stile.
---
Quando l'utente chiede una revisione, leggi prima il diff e poi…
```

- **Dove vivono**: di default in `~/.agents/skills`; la cartella si cambia con la variabile `UNSLOTH_STUDIO_SKILLS_HOME`. Studio legge anche `~/.claude/skills`, le skill dei plugin installati e alcune skill incluse.
- **Come le conosce il modello**: nel prompt entra un catalogo con nome e descrizione delle skill attive. Il testo completo si carica quando scrivi `@nome-skill` (o `/nome` all'inizio del messaggio, per i comandi dei plugin), quando il modello lo richiede, oppure quando il motore riconosce che la richiesta corrisponde a una skill.
- **Scelta automatica**: il motore confronta la richiesta con nome e descrizione di ogni skill attiva (sovrapposizione di termini, senza modelli né rete) e carica una sola skill, solo se batte nettamente le altre e condivide almeno tre termini con la richiesta. Scrivi la descrizione con le parole che userebbe chi ha bisogno di quella skill, anche in italiano. Si spegne con `GANJALF_AUTO_SKILLS=0`; una skill può escludersi con `metadata: {auto-load: "false"}` nel blocco YAML. Se la modalità dei permessi chiede conferma, il caricamento passa dalla stessa approvazione di un `@`.
- **Creare skill**: la skill inclusa `skill-creator` insegna al modello a scriverne di nuove ed è attiva di serie con lo script di avvio.
- **Importare**: pulsante *Import* (anche più file insieme) oppure trascina file e cartelle sulla lista. Limiti: 20 MB e 500 file per importazione. I file e le cartelle nascosti (che iniziano con `.`) nelle cartelle trascinate vengono ignorati.
- **Skill di serie aggiornate da sole**: lo script di avvio aggiorna `coding-agent`, `web-research` e `data-analysis` alla versione del repository, a meno che tu non le abbia modificate.
- **Nome duplicato**: una skill importata con lo stesso nome di una inclusa finisce in `~/.agents/skills` e la nasconde.

## 📚 Documentazione

| Documento | Contenuto |
|---|---|
| [docs/GANJALF_FEATURES.md](docs/GANJALF_FEATURES.md) | tutte le funzioni di Ganjalf, con i dettagli e le variabili |
| [docs/GANJALF_DEVICES.md](docs/GANJALF_DEVICES.md) | rete locale, più dispositivi, TV, progetti con i file su un altro computer, sicurezza e test |
| [docs/GANJALF_AGENT_ENGINE.md](docs/GANJALF_AGENT_ENGINE.md) | piani, revisione, lavoro interrotto, tracce, benchmark, modelli per ruolo, API |
| [studio/PLUGINS.md](studio/PLUGINS.md) | plugin di Claude Code: installazione, hook, agenti, dove stanno i file |
| [studio/PAGE_CHECK.md](studio/PAGE_CHECK.md) | `check_page` e gli errori/screenshot del pannello browser |
| [studio/CLAUDE_API.md](studio/CLAUDE_API.md) | compatibilità con l'API Messages di Anthropic, Stop, timeout, context window, limiti |
| [studio/ganjalf_prompts/README.md](studio/ganjalf_prompts/README.md) | protocollo agentico e campionamento consigliato |
| [studio/ganjalf_skills/README.md](studio/ganjalf_skills/README.md) | skill di serie e come scriverne |
| [studio/GANJALF_UPDATES.md](studio/GANJALF_UPDATES.md) | aggiornamenti, avviso nell'interfaccia, allineamento con Unsloth |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | come è fatto Ganjalf Studio: launcher e installer, backend (e le parti di `routes/inference.py`), giri degli strumenti, frontend, CI |
| [docs/CODEBASE_CLEANUP_REPORT.md](docs/CODEBASE_CLEANUP_REPORT.md) | rapporto finale della pulizia: cosa è cambiato, cosa è stato provato e cosa no |
| [docs/GANJALF_ENGINE_V2.md](docs/GANJALF_ENGINE_V2.md) | evoluzione del motore: audit, cosa è verificato e cosa no |
| [docs/GANJALF_ENGINE_AUDIT.md](docs/GANJALF_ENGINE_AUDIT.md) | audit del motore per agenti: cosa c'era, cosa mancava, cosa resta aperto |
| [docs/GANJALF_CODE_ANALYSIS.md](docs/GANJALF_CODE_ANALYSIS.md) | analisi del codice duplicato, obsoleto, ridondante e non ottimizzato, con un piano di intervento |
| [docs/GANJALF_CLEANUP_AUDIT.md](docs/GANJALF_CLEANUP_AUDIT.md) | audit e piano del cleanup (training, Mac Intel, dipendenze) |
| [studio/SKILL_MENTIONS.md](studio/SKILL_MENTIONS.md) | come funzionano le menzioni `@skill` |
| [studio/MCP.md](studio/MCP.md) | server MCP e il server MCP di Studio |

### Sviluppo

Il codice sta in `studio/frontend` (React, TypeScript, Tailwind) e in `studio/backend` (FastAPI).

| Cosa | Dove |
| --- | --- |
| Tema, logo in barra laterale | `studio/frontend/src/ganjalf-theme.css` |
| Mascotte | `studio/frontend/src/components/mascot-img.tsx` |
| Animazione di lavoro (libro e pipa) | `studio/frontend/src/components/ganjalf-working-mark.tsx` |
| Titolo della scheda | `studio/frontend/public/ganjalf-boot.js` |
| Nomi nei testi tradotti | `rebrand()` e `translate()` in `studio/frontend/src/i18n/messages.ts` |
| Protocollo agentico | `studio/ganjalf_prompts/`, `studio/backend/core/inference/agentic_protocol.py` |
| Skill: import e scelta automatica | `studio/backend/core/inference/skill_md_import.py`, `skill_relevance.py`, `skill_mentions.py` |
| Skill di serie | `studio/ganjalf_skills/` |
| Attività, piani, tracce | `studio/backend/storage/agent_work_db.py`, `core/plugins/supervisor.py`, `core/plugins/reviewer.py`, `core/inference/agent_trace.py`, `routes/agent_work.py` |
| Pagina Lavori, scheda del piano, avvisi | `studio/frontend/src/features/agent-work/` |
| Plugin | `studio/backend/core/plugins/`, `studio/backend/routes/plugins.py`, `studio/frontend/src/features/chat/components/plugins-dialog.tsx` |
| `check_page` | `studio/backend/core/inference/page_check.py`, `scripts/ganjalf-install-page-check.sh` |
| API Messages (Claude) | `studio/backend/core/inference/anthropic_compat.py`, `/v1/messages` in `studio/backend/routes/inference.py` |
| Thinking Budget | `studio/frontend/src/features/chat/stores/thinking-budget-store.ts` |
| Aggiornamenti | `studio/backend/utils/ganjalf_update.py`, `docker/unsloth_studio_update.sh` |

```bash
cd studio/frontend && npm install && npm run build
cd ../backend && python -m pytest tests/test_ganjalf_*.py tests/test_skill_md_import.py tests/test_skill_relevance.py
```

## 📄 Licenza e crediti

Le parti di Studio (`studio/`) sono sotto **AGPL-3.0**; il pacchetto Unsloth di base è sotto **Apache 2.0**, come nel progetto originale (vedi i file `LICENSE` e `COPYING`). Le modifiche a questo fork restano sotto le stesse licenze e, se offri Studio come servizio in rete, la AGPL richiede di mettere a disposizione degli utenti il sorgente della versione modificata.

I nomi e i loghi Unsloth sono marchi dei rispettivi titolari: questo fork usa un nome e una grafica propri. Le righe di credito e gli avvisi legali del progetto originale restano com'è (nelle traduzioni, "Unsloth AI", "Unsloth team" e i messaggi sotto chiavi *about*, *license*, *attribution* e *credits* non vengono rinominati).

Ganjalf Studio esiste grazie a [Unsloth](https://github.com/unslothai/unsloth) e al lavoro del suo team. Grazie anche a [llama.cpp](https://github.com/ggml-org/llama.cpp), Hugging Face ([transformers](https://github.com/huggingface/transformers), [TRL](https://github.com/huggingface/trl)), PyTorch e NVIDIA, che il progetto originale ringrazia a sua volta.
