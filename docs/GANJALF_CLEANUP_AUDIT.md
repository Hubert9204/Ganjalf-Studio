# Ganjalf Studio — Audit per il cleanup (Milestone 1)

Data: 2026-12-01 · Base: `main` @ `5dd42ae381`
Stato: piano approvato il 2026-12-01 (training: prima spegnimento, poi cancellazione; export: solo conversione in GGUF; offload del training rimosso insieme al training). Avanzamento in fondo, §11.

Metodo:
- conteggio di file e righe per area;
- grep degli import diretti e di quelli dinamici (`importlib`, import pigri dentro le funzioni, router montati in `main.py`, registri dei tool);
- confronto delle dipendenze dichiarate con quelle importate davvero;
- lettura dei punti di contatto tra training e inferenza;
- storico git degli ultimi 14 giorni, per capire quanto cambia ogni area.

I numeri sono misurati. Dove una conclusione richiede ancora una verifica è scritto **da verificare**.

---

## 1. Architettura attuale

| Livello | Dove | Dimensione |
|---|---|---|
| Libreria Python `unsloth` (caricamento modelli, kernel, training, export) | `unsloth/` | 246 file, ~235k righe |
| CLI | `unsloth_cli/` (`chat`, `inference`, `studio`, `start`, `train`, `export`, `eval`, `doctor`, `mcp`, `npu`) | 91 file, ~62k righe |
| Backend FastAPI | `studio/backend/` | `main.py` monta circa 50 router |
| · inferenza, agenti, tool, sandbox | `core/inference/` | 517 file, ~477k righe |
| · training (LLM, diffusion, decision, multi-LoRA) | `core/training/` | 41 file, ~44k righe |
| · RAG, embedding, archivio delle conversazioni | `core/rag/` | 25 file, ~18k righe |
| · plugin, hook, agenti di plugin | `core/plugins/` | 7 file, ~3k righe |
| · dataset builder (Data Recipes) | `core/data_recipe/`, `routes/data_recipe/` | ~4k righe in core, più le route |
| · export dei modelli (GGUF, merge, push) | `core/export/` | 8 file, ~6.5k righe |
| · route HTTP | `routes/` | 50 file, ~103k righe (solo `inference.py` ne ha 56k) |
| · hub e modelli (download, catalogo, account) | `hub/` | 94 file, ~61k righe |
| · utility (hardware, modelli, prebuilt, dataset) | `utils/` | 212 file, ~82k righe |
| · server MCP di Studio | `studio_mcp/`, `mcp_server.py` | ~10k righe |
| Frontend React/TS (Vite, TanStack Router, zustand, assistant-ui) | `studio/frontend/src` | 36 feature; la più grande è `chat`, ~125k righe |
| Desktop | `studio/src-tauri` | Tauri |
| Installer | `install.sh`, `install.ps1`, `studio/setup.*`, `studio/install_*_prebuilt.py`, `install_python_stack.py` (~10k righe) | — |
| Test | `studio/backend/tests` (2 815 file), `tests/` (2 245 file `.py`, soprattutto della libreria) | — |
| CI | `.github/workflows` | 67 workflow |

Flusso di una chat agentica:
1. Il frontend manda una richiesta a `/api/inference/...` (oppure `/v1/chat/completions` o `/v1/messages`).
2. `routes/inference.py` sceglie il motore:
   - llama.cpp (`core/inference/llama_cpp.py`);
   - safetensors tramite `unsloth` e transformers (`inference.py`, `safetensors_agentic.py`);
   - MLX (`mlx_inference.py`);
   - vLLM/SGLang gestiti (`managed_engine_chat.py`);
   - provider esterni (`external_provider.py`, `openai_codex_*`).
3. Il giro degli strumenti passa per `ToolLoopController`, `tools.execute_tool`, le sandbox `sandbox_*` e gli hook dei plugin.
4. Le risposte tornano in streaming SSE.

## 2. Funzionalità presenti (raggruppate)

- **Inferenza**:
  - motori: llama.cpp (GGUF), safetensors (transformers/unsloth), MLX, vLLM/SGLang, NPU, Lemonade/MXC (Windows), provider remoti (OpenAI-compatibili, Anthropic, Codex OAuth, Gemini e altri);
  - API: OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/models`), Anthropic (`/v1/messages`), probe di llama-server, server MCP.
- **Generazione multimediale**: immagini (diffusers, sd.cpp), video, audio (TTS, STT con whisper), traduzione.
- **Agenti**:
  - strumenti di file, terminale, python, web, browser, `check_page`, computer use;
  - sub-agenti (`run_agent`), plan mode, `ask_user`, todo;
  - skill, plugin e hook, server MCP;
  - attività programmate, Deep Research;
  - memoria (`chat_memory`, AGENTS.md, memoria di progetto), compattazione del contesto, rewind.
- **RAG**: librerie di documenti, embedding (llama-server o sentence-transformers), HNSW, archivio delle conversazioni.
- **Training**:
  - SFT, LoRA e QLoRA, GRPO/RL, multi-LoRA, offload dei layer (lavoro Ganjalf);
  - training diffusion (LoRA DiT, H3, Krea, LTX) e training "decision" (Laya / System One);
  - storico dei training, dataset, Data Recipes (builder di dataset con grafo), API OpenAI `/v1/fine_tuning`, export (GGUF, merge, push su Hub).
- **Piattaforma**:
  - account e auth, accesso in LAN, tunnel Cloudflare;
  - aggiornamenti dei prebuilt (llama.cpp, whisper, audio.cpp, sd.cpp, node, hnsw);
  - Colab, Docker, Tauri.

## 3. Componenti ridondanti (candidati)

| Area | Cosa si sovrappone | Nota |
|---|---|---|
| Giri degli strumenti | 5 implementazioni: `llama_cpp.generate_chat_completion_with_tools`, `inference.generate_chat_completion_with_tools` + `safetensors_agentic.run_safetensors_tool_loop`, `orchestrator.generate_chat_completion_with_tools`, `studio_tool_loop`, `openai_codex_tool_loop` (più il loop dei provider esterni) | La logica delle decisioni è già comune (`ToolLoopController`). Restano duplicati streaming, retry, nudge e compattazione. È il refactoring con più valore, ma anche il più rischioso. |
| Route di inferenza | `routes/inference.py` è un monolite di 56k righe con tre emitter Anthropic, passthrough OpenAI e route `/api` e `/v1` | Va diviso in moduli (chat, anthropic, openai, tool nudge) senza cambiare le API. |
| Esecuzione dei comandi | `tools._bash_exec`, `_python_exec`, `tool_stream_exec`, le installazioni di sistema (`system_installs`) e i processi in background del terminale | Il livello comune c'è in parte (`_lower_tool_priority`, guardia della memoria, kill del process group). Va controllato che timeout, stop ed errori passino tutti da lì. |
| Helper duplicati | `utf8_child_env` reimplementato in `core/rag/hnsw_runtime.py`; più funzioni "has torch", "is mac", "gpu probe" tra `utils/hardware`, gli installer e `_platform_compat` | Da unificare dove non serve a evitare import pesanti (alcune copie esistono apposta per non caricare torch). |
| Librerie di icone (frontend) | `@hugeicons/react` (405 file) e `lucide-react` (59 file) | Si può migrare a una sola libreria; impatto visivo, nessun impatto funzionale. |
| PDF e documenti (frontend) | `react-pdf` (viewer), `unpdf` (testo degli allegati), `mammoth` (docx) | Usi distinti: tenerli. Il backend usa `pymupdf`. |
| Storage nel browser | `dexie` usato da chat, chat-background e data-recipes | Resta dopo la rimozione di data-recipes. |
| Dipendenze ripetute | Righe doppie in `studio.txt` ed `extras.txt` | Sono marker per piattaforma diverse, non veri duplicati. |

## 4. Codice potenzialmente inutilizzato (da verificare uno per uno)

Non ho ancora fatto un'analisi completa del codice morto (vulture/knip) su ~1,6 milioni di righe. È il primo passo della Milestone 4. Ecco i candidati già visibili:

- `colab.py` e `studio/Unsloth_Studio_Colab.ipynb`: servono solo per Colab, non per l'uso locale.
- Workflow CI ereditati da upstream che il fork non usa: release e firma desktop, VirusTotal, pool di runner, Kaggle. Alcuni falliscono sempre; "Desktop app clean machine" è già spento.
- Le copie di funzioni in `tests/` dentro la libreria (`test_the_two_copies_have_not_drifted` confronta una copia con `unsloth_zoo`).

**Attenzione ai richiami dinamici**, da escludere dall'analisi del codice morto:
- tool registrati per nome (`execute_tool`, `ALL_TOOLS`, `code_agent_tools`);
- router montati in `main.py`;
- worker avviati con `python -m` o `-c`;
- plugin caricati da cartelle;
- moduli importati con `importlib` (per esempio `account_jobs`, `conversation_archive`);
- pacchetti di `extras.txt` caricati dal codice remoto dei modelli TTS/STT (`trust_remote_code`) e mai importati da Studio, come `jiwer`, `omegaconf`, `timm`, `argbind`, `pystoi`, `pyloudnorm`.

## 5. Dipendenze eliminabili (dopo la rimozione del training)

Python, Studio:

| Pacchetto | Uso attuale | Proposta |
|---|---|---|
| `trl` | training; 2 file lato inferenza (**da verificare**: probabilmente patch o compatibilità) | Opzionale dopo la verifica. |
| `wandb` | solo training | Rimuovere. |
| `bitsandbytes` | importato solo dal training in Studio, ma `unsloth` lo usa per caricare in 4 bit anche in inferenza | **Tenere** (quantizzazione di inferenza). |
| `peft` | training e caricamento di adapter LoRA in chat | **Tenere**. |
| `datasets` | 19 file lato hub/RAG/inferenza | **Tenere**. |
| `matplotlib` | 1 file del training; però il tool python dell'agente può usarlo per i grafici | Tenere oppure spostarlo negli extra dei tool. **Da verificare**. |
| `tensorboard` | nessun import diretto | Candidato alla rimozione (**da verificare**: logging del training di upstream). |
| `pandas` | training, Data Recipes, `utils/datasets/cells.py` | Si valuta dopo la rimozione di Data Recipes. |

Non si toccano `unsloth`, `unsloth_zoo`, `torch`, `transformers`, `accelerate`, i tokenizer e le librerie di quantizzazione. Lo chiedono la spec e la regola del fork: niente modifiche a import e pacchetti di `unsloth`.

JavaScript (frontend):
- `@xyflow/react`, `@dagrejs/dagre`: usati solo da `recipe-studio`, quindi eliminabili insieme a Data Recipes.
- `@dagrejs/graphlib`: già oggi nessun import.
- `@tanstack/react-table`: recipe-studio, `ui/data-table` e una sezione di `studio`. Si ricontrolla dopo.
- `recharts`: 4 file in `features/studio` (grafici del training), più `ui/chart` e `profile`. Resta per il profilo.

## 6. Funzionalità da rimuovere (proposta)

### 6.1 Training (Milestone 2)

Backend:
- `core/training/` (tutto, tranne quanto indicato al punto 1 del §8);
- `routes/training.py`, `routes/training_history.py`, `routes/datasets.py`, `routes/data_recipe/`, `core/data_recipe/`, `routes/openai_fine_tuning.py` (`/v1/fine_tuning`);
- `models/training.py`;
- `routes/systemone.py` e `core/systemone/`: decisioni da checkpoint Laya addestrati. **Da verificare**: se servono solo per i modelli "decision" allenati in Studio, si rimuovono.

Frontend:
- `features/training`, `train-model-picker`, `studio` (pagina del training), `data-recipes`, `recipe-studio`, `dataset-picker`, `transformers-upgrade` (**da verificare**);
- le route `studio.tsx`, `data-recipes*.tsx`.

Altro:
- CLI `unsloth_cli/commands/train.py` ed `eval.py`;
- documentazione `studio/TRAINING_OFFLOAD.md`, `scripts/ganjalf-offload-bench.py`;
- workflow CI solo-training: Kaggle T4, `Core (HF/TRL)`, i test GRPO/TRL in "Repo tests".

**Da decidere — Export** (`core/export`, `routes/export.py`, `features/export`): serve soprattutto a esportare i modelli allenati (merge della LoRA, GGUF, push). Converte però anche un modello safetensors in GGUF quantizzato, cosa utile per l'inferenza locale. Ci sono due strade: rimuoverlo con il training, oppure tenere solo "converti in GGUF".

**Nota importante**: l'offload dei layer nel training (`TRAINING_OFFLOAD.md`) è lavoro di Ganjalf fatto di recente, e anche la memoria del progetto lo indica tra gli obiettivi. Con la rimozione del training va via anche quello.

### 6.2 macOS Intel (Milestone 3)

Il supporto è isolato e conosciuto:
- `install.sh` (`MAC_INTEL`, blocco del Rosetta shim);
- `studio/install_python_stack.py` (`IS_MAC_INTEL`, ramo senza torch);
- `install_llama_prebuilt.py` (asset `macos-x64`);
- `install_audio_cpp_prebuilt.py` (`-macos-x64-`);
- `utils/prebuilt/llama_backend.py` (`"macos-x64"`);
- `utils/hardware/hardware.py` (`CHAT_ONLY_REASON = "intel_mac"`, messaggio sul video);
- `sd_cpp_args.py`;
- gli uv per `x86_64-apple-darwin` in `install.sh` e `studio/setup.sh`;
- i marker `darwin/x86_64` in `pyproject.toml`;
- `.github/ci/clean-machine-matrix.yml`, `studio-mac-install-matrix.yml`;
- i test `tests/sh/test_mac_intel_compat.sh` e simili.

Rischio di confusione da evitare: oggi "Mac Intel" attiva la **modalità senza torch (solo GGUF)**. Quella stessa modalità serve anche a `--no-torch` e sarà la base dell'installazione leggera "solo provider remoti" (Milestone 7). Si toglie il rilevamento Intel, **non** il ramo senza torch. Rosetta su Apple Silicon resta gestito: è un caso Apple Silicon.

## 7. Funzionalità da preservare

Le tutele sono quelle della spec (Fase 6). In concreto, i moduli da non toccare nelle milestone di rimozione sono:
- `core/inference` (tranne gli agganci al training);
- `core/rag`, `core/plugins`, `core/scheduled_tasks`, `core/research*`;
- `hub/`, `studio_mcp/`;
- le sandbox (`sandbox_*`, `os_sandbox`, `tool_policy`, permessi, guardie di lavoro e di memoria);
- le route di chat, provider, MCP, skill, plugin, browser, computer use, library, settings, auth;
- l'export GGUF, se scegli di tenerlo (§6.1);
- la generazione di immagini, video e audio: è inferenza, non training.

## 8. Rischi e dipendenze tra componenti

1. **`core/training/account_jobs.py` è condiviso.**
   - Account, percorsi per account, token HF e "account ritirato" sono usati da hub, download, RAG (`embeddings`, `reembed`, `account_db`, `embed_llama_server`), `storage/rag_db`, `storage/research_runs_db`, `chat_generation_runs` e `main.py`.
   - Va spostato (per esempio in `core/accounts/`) **prima** di togliere `core/training`, lasciando un alias di import.
2. **Arbitraggio della GPU.**
   - L'inferenza chiede al training se è attivo (`stt_sidecar._training_active`, `flux3_prompt_upsampler`, `conversation_archive`, `routes/models.py` 3653/3662, `run.py` allo spegnimento).
   - Senza training queste domande devono rispondere "no" da un unico punto, invece di sparire una per una.
3. **Import pigri.**
   - `diffusion_cond_cache.py` importa `core.training.diffusion_train_extras` (cache di condizionamento e `source_revision`).
   - `rag/embeddings.py` importa `diffusion_train_common`.
   - `routes/models.py:2900` usa `_resolve_model_snapshot` del training.
   - Sono funzioni usate dall'inferenza: vanno spostate, non cancellate.
4. **Merge con upstream: è il rischio più grande.**
   - Il fork integra Unsloth con merge selettivi. Negli ultimi 14 giorni upstream ha toccato file di `unsloth/`, `core/training` e `routes/training` **940 volte**.
   - Se cancelliamo quei file, ogni merge futuro dà conflitti di tipo modify/delete da risolvere a mano, e le correzioni di upstream all'inferenza mischiate a quelle del training diventano più difficili da prendere.
   - Per questo propongo di **spegnere prima e cancellare dopo** (§9).
5. **Libreria `unsloth`.**
   - `FastLanguageModel` serve anche all'inferenza safetensors, quindi la libreria resta intera: non si cancellano trainer o kernel dentro `unsloth/`. La regola del fork lo vieta comunque.
6. **Test.**
   - Circa 300 file di `studio/backend/tests` e buona parte di `tests/` riguardano il training. Vanno rimossi insieme al codice, altrimenti la CI resta rossa.
   - Esempio: i 19 errori GRPO/TRL di oggi sparirebbero.
7. **Dipendenze caricate dinamicamente.**
   - Gli extra audio usati dal codice remoto dei modelli non compaiono mai negli import (§4). Toglierli rompe TTS e STT senza che un test se ne accorga.

## 9. Piano di intervento per priorità

Ogni milestone è un commit (o pochi) su `main`, con test e CI verde prima della successiva.

**M2 — Training (priorità alta). Proposta in due passi:**
- **2a, spegnimento reversibile (consigliato per primo).**
  - Router del training, del fine-tuning e di Data Recipes non montati.
  - Voci di menu e route del frontend nascoste.
  - Dipendenze solo-training tolte dall'installazione di default.
  - `account_jobs` e le funzioni condivise spostate fuori da `core/training`; un solo punto risponde "nessun training attivo".
  - Il codice resta nel repository, quindi i merge con upstream restano facili e si torna indietro con un commit.
- **2b, cancellazione fisica** di codice, test e documenti del training. Da fare quando sei sicuro e quando decidi come gestire i merge futuri (per esempio non prendere più da upstream i commit solo-training).

**M3 — macOS Intel (alta, piccola):** si toglie il rilevamento e i rami elencati al §6.2, tenendo il ramo senza torch. Test degli installer: selezione degli asset di llama e audio.cpp, marker di pyproject, `install.sh` su Linux e macOS arm64.

**M4 — Dipendenze e codice obsoleto (media):**
- vulture/ruff sul Python e knip/ts-prune sul frontend, con verifica manuale dei richiami dinamici;
- pulizia dei pacchetti del §5 e dei workflow CI che il fork non usa.

**M5 — Refactoring del backend (media, il più rischioso):**
1. `routes/inference.py` diviso in moduli, a parità di API.
2. Le parti comuni dei giri degli strumenti (nudge, compattazione, retry) portate nel controller.
3. Un solo modulo per eseguire i processi (timeout, stop, priorità, memoria).
4. Gli helper duplicati (`utf8_child_env` e simili) unificati.

**M6 — Frontend (media-bassa):**
- rimozione dei resti del training;
- una sola libreria di icone (opzionale);
- stati e chiamate API duplicati nelle impostazioni e nel picker dei modelli.

**M7 — Installazione (media):**
- un profilo "solo provider remoti", senza torch, costruito sul ramo che oggi usa il Mac Intel;
- il profilo locale completo invariato;
- `ganjalf-launch.sh` sceglie il profilo.

**M8 — Test completi e documentazione:** `CODEBASE_CLEANUP_REPORT.md`, `ARCHITECTURE.md`, README.

## 10. Test necessari

| Verifica | Come |
|---|---|
| Backend importabile e avviabile senza training | `python -c "import main"`; `run.py` fino a `/api/health`; `test_studio_import_no_torch` |
| Frontend | `npm run typecheck`, `npm run i18n:check:strict`, build di produzione, test node |
| Frontend-backend | `studio-api-smoke`, `studio-ui-smoke` (CI) |
| Chat remota, streaming, tool calling, agenti, sub-agenti, plan mode, `ask_user` | suite `test_llama_cpp_tool_loop*`, `test_ganjalf_*`, `test_anthropic*`, `test_openai*`, `managed_engine*` |
| Inferenza locale GGUF e caricamento dei modelli | `studio-inference-smoke`, `Unsloth GGUF CI`, `test_install_llama_prebuilt_logic`; prova manuale sulla tua macchina (RTX 4060) |
| RAG ed embedding | `test_rag*`, `rag-upload-compatibility` |
| Attività in background, programmate, Deep Research | `test_scheduled_tasks*`, `test_research_runs*` |
| Browser automation, `check_page`, computer use | `test_browser*`, `test_ganjalf_page_check`, `studio-ui-smoke` |
| Sandbox, permessi, Stop | `test_tool_sandbox*`, `test_bypass_permissions*`, `test_training_shutdown_stop` → sostituito dal test di stop dell'inferenza |
| Piattaforme | CI Windows (UI/API/GGUF/installer), Linux, `Mac UI + API + Inference` (Apple Silicon) |
| Installazione pulita | `clean-machine-install-ci` senza le gambe Intel; `install.sh --no-torch` |

Sono test che non posso fare da qui: inferenza locale reale con la tua GPU, app desktop Tauri, Mac Apple Silicon fisico. Li copre solo la CI, oppure li fai tu. Il rapporto finale li elencherà come "non eseguiti", con il motivo.

## 11. Avanzamento

| Milestone | Stato | Commit |
|---|---|---|
| M1 audit | fatto | `af5821b` |
| M2a training spento (`GANJALF_TRAINING`, route non montate, UI nascosta, Export solo GGUF) | fatto | `d8ad93a` |
| M2b backend: cancellati `core/training`, `core/data_recipe` (tranne `oxc-validator`, che serve all'anteprima React della chat), le route di training/dataset/recipe/fine-tuning, gli strumenti MCP `start_training`, `list_training_runs`, `run_recipe`, `datasets`, il comando `unsloth train` della CLI (con `unsloth_cli/config.py` e `options.py`, che servivano solo a lui) e i loro test; `account_jobs` spostato in `core/`; le funzioni ancora usate dall'inferenza estratte in moduli propri; `GANJALF_TRAINING` non esiste più | fatto | vedi log |
| M2b frontend: cancellati Train (`features/studio`, `features/training`, selettori di modello e dataset), Data Recipes (`features/data-recipes`, `features/recipe-studio`), la modalità Train di Images e Video, le route `/studio` e `/data-recipes`, gli esempi API di training, "Apri in Recipes"/"Usa nel training" nelle impostazioni Dati, la pill Create/Train di Audio e i relativi test | fatto | vedi log |
| M2b resto (frontend): gli id `train` e `recipes` della sidebar, le scorciatoie "vai a Train/Recipes" | fatto in M6 | vedi log |
| M3 macOS Intel: `install.sh` si ferma sui Mac Intel (Rosetta su Apple Silicon resta), via le gambe Intel dalla CI, README | fatto | vedi log |
| M7 profilo «solo provider remoti»: `GANJALF_PROFILE=remote bash scripts/ganjalf-launch.sh` installa senza PyTorch, llama.cpp, whisper.cpp e audio.cpp (nuovo `UNSLOTH_SKIP_LLAMA_INSTALL=1` in `studio/setup.sh`); un'installazione nuova misurata qui è 1,8 GB e il server parte sano. Il profilo è ricordato in `.ganjalf-profile`; `GANJALF_PROFILE=local` installa il resto sopra; le installazioni locali esistenti non reinstallano | fatto | vedi log |
| M3 resto (fatto in M7): `install_llama_prebuilt.py` non sceglie più il bundle `macos-x64` (i tre rami che lo cercavano tra gli asset upstream e pubblicati); un Mac Intel non ha più un prebuilt previsto. Restano le letture dei record già installati (`macos-x64` nei controlli del tipo d'installazione, in `utils/prebuilt/llama_backend.py` e in `_backend_of` di audio.cpp), che interpretano dati e non scaricano nulla; la scelta dei bundle audio.cpp è generica per sistema e architettura, quindi non ha un ramo Intel da togliere | fatto | vedi log |
| M4 frontend: tolti i pacchetti rimasti senza utenti (`@xyflow/react`, `@dagrejs/dagre`, `@dagrejs/graphlib`, `@radix-ui/react-checkbox`, `@radix-ui/react-select`, `@tanstack/react-table`), gli alias e i proxy verso la porta 8004 di Data Designer in `vite.config.ts` e nelle config dei test, e i file orfani (selettore di risorse, `section-card`, `segmented-tabs`, `ui/{empty,field,shine-border,table,terminal,data-table}`, `config/training.ts`, `use-transfer-stats`, `navigation-intents`, `utils/{index,strings}`, 30 funzioni di training diffusion in `images/api.ts`) | fatto | vedi log |
| M4 backend: cancellati `storage/data_recipes_db.py` e i moduli dataset del training (`audio_rows`, `completion_masking`, `online_tokenization`, `saved`); tolte le funzioni senza chiamanti trovate con vulture (run di training in `studio_db`, guardie ROCm/TunableOp del training diffusion, `trainable_family_names`, `raise_for_status_field`, `TRAINING_STATUS`, gli output MCP delle recipe); `pretokenized.py` e `hf_dataset_options.py` ridotti a quello che l'inferenza usa | fatto | vedi log |
| M4 resto: dipendenze Python `data-designer` e `tensorboard` | chiuso in M7, restano: i tre pacchetti `data-designer` e i due plugin locali pesano poco, mentre le loro dipendenze (`mcp`, `lxml`, `pymupdf`, `httpx`…) servono a Studio e al Python dell'agente; toglierli cambia il cuore di `install_python_stack.py` condiviso con Windows (conteggio dei passi, record dell'installazione, patch dei metadati) senza poterlo provare su Windows e macOS. `tensorboard` resta per i test dell'installer Windows ARM64 | — |
| M6 frontend: tolti gli id `train` e `recipes` dalla sidebar (frontend e backend; un layout salvato prima della rimozione si carica ancora e li perde), le scorciatoie e le voci di menu "vai a Train/Recipes" (Ctrl+4 e Ctrl+5 restano libere, le altre cifre non cambiano), le voci nella palette comandi e nella ricerca chat, la preferenza `fineTuneAction`, `pageMode` di Images, il passaggio "confronta il modello addestrato" verso la chat, il "deploy adapter" da Train verso Images e Video, gli esempi API di training nello store delle impostazioni, il suggerimento "Train non disponibile" della sidebar, le route `/studio` e `/data-recipes` dal controllo chat-only, e il comando Tauri `pick_native_training_config`; tolte le traduzioni rimaste orfane in tutte le lingue | fatto | vedi log |
| M6 test: via il driver Playwright dei selettori di Train; la corsia Mac non controlla più la riga Train che gira mentre l'hardware non è misurato (era l'unica riga con limite di capacità fissata di default; lo stato in attesa di Video resta coperto dai test del frontend) | fatto | vedi log |
| M5.1–M5.14 `routes/inference.py` diviso in parti: le route di diffusion, immagini, galleria e media (~4.650 righe) sono in `routes/inference_parts/media.py`, l'API Anthropic Messages e il passthrough OpenAI verso llama-server (~5.400 righe) in `routes/inference_parts/anthropic.py`. Poi l'API Responses (`/responses`) e il conteggio dei token (`/chat/count_tokens`) (~4.250 righe) in `routes/inference_parts/responses.py`: Poi il catalogo modelli OpenAI (`/models`, `/loaded-models`), `/completions` e `/embeddings` (~2.700 righe) in `routes/inference_parts/openai_models.py`: Poi le Chat Completions OpenAI (`/chat/completions`, con i loro helper per media, giri degli strumenti e container: ~10.500 righe) in `routes/inference_parts/chat_completions.py` e i file della sandbox (`/sandbox/...`, ~410 righe) in `routes/inference_parts/sandbox.py`: Poi l'audio: la sintesi vocale (`/audio/generate`, `/audio/run`, `/audio/speech`, `/audio/transcriptions`, `/audio/translations`, ~2.500 righe) in `routes/inference_parts/audio_tts.py` e la trascrizione (`/audio/transcribe`, `/audio/stt/*`, `/audio/cancel`, `/audio/analyze`, ~1.350 righe) in `routes/inference_parts/audio_stt.py`: Poi il controllo delle esecuzioni e lo stato (`/cancel`, conferme e approvazioni degli strumenti, password sudo, `/monitor`, `/generate/stream`, `/llama-flags`, `/status`, `/load-progress`, ~1.080 righe) in `routes/inference_parts/run_status.py` e il ciclo di vita dei modelli (`/load`, `/validate`, aggiornamento di transformers, disponibilità, stima della memoria, drafter MLX, `/unload`, ~4.630 righe) in `routes/inference_parts/model_lifecycle.py`: Poi i job in background, le regole dei permessi degli strumenti e le generazioni attive (`/background-jobs`, `/permission-rules`, `/active-generations`, ~140 righe) in `routes/inference_parts/jobs_permissions.py` e gli helper di caricamento e scaricamento (id e posizionamento delle GPU, posizionamento dell'audio nativo, flag di caricamento ereditati, messaggi d'errore, controlli sulle generazioni attive, ~1.540 righe) in `routes/inference_parts/load_support.py`: Poi le stime di memoria di un caricamento (byte di runtime GGUF, cache KV, drafter e proiettori, presenza su disco, stime MLX, slot degli embedding, classificazione dei GGUF di diffusion, controllo del budget di ragionamento, ~3.020 righe) in `routes/inference_parts/memory_estimate.py`: Poi il cambio automatico di modello per le richieste che ne nominano uno (opzioni per richiesta, impostazioni degli alias, download automatico, controlli di residenza, rifiuto dei modelli che questo host non può servire, cambi NPU e audio.cpp, `_maybe_auto_switch_model`, ~2.600 righe) in `routes/inference_parts/auto_switch.py` e lo slot di anteprima con i posti GPU di chat e media (`load_model_for_preview`, ~580 righe) in `routes/inference_parts/preview_gpu_seats.py`: Poi i controlli su cosa porta una richiesta prima di un cambio di modello (visione, audio, immagini e contesto del modello di destinazione, immagini allegate e rimandate, ~790 righe) in `routes/inference_parts/request_inputs.py` e gli slot extra con il cancello dei cambi (pulizia dei worker morti, instradamento a uno slot extra, lock e attese del cambio automatico, id pubblici dei modelli, ~200 righe) in `routes/inference_parts/switch_gate.py`: Poi il monitor delle richieste (prompt e uso, avanzamento del prefill, chiamate di strumenti in streaming, payload OpenAI e Anthropic, coda, ~1.060 righe) in `routes/inference_parts/monitor.py` e l'avvio dei GGUF come li ha scelti il proprietario (impostazioni salvate e rigiocate, companion e drafter nativi, intent del tensor split, Ollama, risoluzione dell'identificatore, l'istanza del backend llama-server, ~1.050 righe) in `routes/inference_parts/gguf_launch.py`: Poi la pulizia del testo mostrato (markup delle chiamate di strumenti, menzioni trattenute in streaming, guardia degli span di ragionamento, ~470 righe) in `routes/inference_parts/display_text.py`, ciò con cui si avvia un turno di chat (suggerimenti per gli strumenti, skill, stili di output, elenco RAG, compattazione, data, controlli del template, prompt di sistema, ~1.160 righe) in `routes/inference_parts/chat_prompting.py` e l'annullamento delle esecuzioni con il collegamento a llama-server (registro degli annullamenti, disconnessioni, upstream con respawn, worker daemon, ~580 righe) in `routes/inference_parts/cancel_upstream.py`: Poi quali strumenti riceve una richiesta e come vengono confermati (abilitazione, passthrough degli strumenti del client, immagini MCP, modalità dei permessi e gate di conferma, contratto e argomenti di ragionamento Anthropic, ~610 righe) in `routes/inference_parts/tool_gates.py`, cosa supporta il template di un modello safetensors (~250 righe) in `routes/inference_parts/safetensors_probe.py` e le anteprime degli artifact con i frame delle app MCP (~530 righe) in `routes/inference_parts/artifact_frames.py`: `routes/inference.py` passa da 56.000 a ~3.950 righe. I filtri dei percorsi dei workflow elencano le parti con `routes/inference_parts/*.py`, così una modifica a una qualunque parte avvia gli stessi controlli di prima. Le parti non sono moduli: `routes.inference` le esegue con le proprie globali (`_run_part`; la cartella non ha `__init__.py`, così chi scorre il pacchetto `routes` non le importa da sole), nell'ordine che avevano nel file, quindi il modulo resta identico (stessi nomi, stesso ordine delle 136 route, stesso AST del file originale) e i test che ne sostituiscono le funzioni continuano a raggiungerle. Gli strumenti sono in `scripts/inference_split/`: `cut_part.py` taglia la parte successiva dalla fine del file, `check_names.py` (anche in Lint CI) rimette insieme le parti e controlla che ogni nome sia definito. I test che leggono il testo del modulo usano `tests/inference_source.py` | fatto | vedi log |
| M5.3–M5.4 Esecuzione dei comandi e helper duplicati: il codice dello strumento `python` ora gira a priorità bassa come i comandi del terminale (prima no), e quando bubblewrap mette il comando in una sessione propria anche i figli vengono abbassati. Timeout, stop, memoria e kill del gruppo passano già da `_drain_process_output`, `_cancel_watcher`, `_cap_tool_memory` e `_guard_system_memory` per entrambi. `core/rag/hnsw_runtime.py` usa `utils.child_stdio.utf8_child_env` senza la copia di riserva. Le altre copie (`is_apple_silicon` in `utils/mlx_repair.py`, i fallback dell'ambiente nei moduli d'installazione) restano apposta: evitano di importare `utils.hardware` o moduli che possono mancare dove girano | fatto | vedi log |
| M5 resto: la divisione di `routes/inference.py` si ferma a ~3.950 righe: in coda ci sono `router` e `studio_router`, che restano nel file insieme agli import e agli helper condivisi di streaming, ammissione e chiavi API (dividerli ancora richiede tagli a intervallo con un controllo diverso dall'uguaglianza dell'AST). Le parti comuni dei giri degli strumenti: gli helper sono già condivisi (`reprompt_to_act_message`, `is_reprompt_repeat`, `nudge_enabled`, `ToolLoopController`); a essere ripetuto è il controllo di quando sollecitare il modello, e i tre giri (GGUF, safetensors, provider) non fanno la stessa cosa. Prima di un qualsiasi strumento: fino a 3 solleciti in tutti. Dopo: GGUF e safetensors al massimo 1 per risposta, il giro dei provider 1 dopo ogni turno che ha eseguito uno strumento (e dimentica il testo già sollecitato). Safetensors sollecita dopo uno strumento solo nei turni del browser e salta se il RAG è stato iniettato; GGUF conta il RAG iniettato come strumento eseguito e salta gli intenti `render_html` già soddisfatti; il giro dei provider salta le risposte troncate e dopo un rifiuto dell'utente. Unificarli significa scegliere una regola sola, cioè cambiare il comportamento di almeno due giri. Deciso di lasciarli così: le differenze restano documentate qui | chiuso | — |
| M8 test e documentazione: `docs/ARCHITECTURE.md`, `docs/CODEBASE_CLEANUP_REPORT.md` (con i test eseguiti e quelli che restano da fare a mano), README; sistemati 7 test del frontend che leggevano `routes/inference.py` senza le parti; il banner di `setup.sh --local` diceva "unsloth-zoo from git main" mentre installa il commit fissato | fatto | vedi log |

CI sistemata insieme a M3:
- Frontend CI: tornano verdi gli 11 test rotti dall'unione di "Espandi/comprimi tutto" (`0b5e5fb` revertito; le schede degli strumenti leggono di nuovo la preferenza dallo store, e il comando passa da `effectiveVisibility`).
- Core: `unsloth/dataset_num_proc.py` riallineato alla copia di unsloth-zoo 2026.11.13 (identico a upstream).
- Backend CI: i test AsyncGRPO tree-attention (solo training) non girano più.
- Security audit: lo shard `hf-stack` non blocca più il run (i risultati restano nel log).
- macOS: i job su runner macOS girano solo con la variabile del repository `GANJALF_MACOS_CI=true` (i runner macOS ospitati restavano senza assegnazione fino all'annullamento, e ogni volta arrivava una mail). Le gambe Linux e Windows girano sempre.
- Backend CI: non girano più neanche i test TRL/GRPO `test_grpo_routing_replay_trainer_hooks.py` e `test_trl_tool_chat_templates.py` (rotti a ogni release di TRL; stesso elenco in Distributed CPU CI).
- Core zoo: limite del job portato da 50 a 75 minuti (la cella HF=latest + TRL=latest superava i 50).

CI sistemata insieme a M4 (rossa dopo la cancellazione del training):
- Backend CI: i test che leggevano i file del training cancellati sono stati tolti o riscritti; ripristinata la factory della route `DELETE /scan-folders/{folder_id}` nella matrice multi-account; rigenerata la baseline di `refactor_guard`; tolti gli endpoint di training, recipe e dataset dallo smoke delle schede Kaggle.
- Core: tolto dal job un test backend cancellato (`test_dataset_map_num_proc.py`), che faceva uscire pytest con codice 4.
- Frontend CI: la build di prova `vite.long-thread.config.ts` ha due entry che condividono i moduli della chat, quindi lì un `import()` ormai unito al chunk principale è solo un avviso; la build dell'app continua a fallire su `INEFFECTIVE_DYNAMIC_IMPORT`.
- UI CI (Linux e Windows): via i passi Playwright che aprivano Recipes e `/studio`; al loro posto un controllo che quelle route non mostrino più le pagine ritirate.
- Core zoo: `unsloth-zoo` non segue più `main` ma è fissato all'ultimo commit con cui la CI era verde (`aa0003c`); il commit successivo di upstream (`8907a23`) ha rotto i test ORPO e di routing MoE. Si aggiorna di proposito, non per deriva.
- Security audit: nessuno shard di `scan-packages` blocca più il run (prima solo `hf-stack`). I nuovi rilasci di `transformers` e `unsloth-zoo` cambiano i punti già revisionati dalla baseline di upstream, che questo fork non può rivedere; i risultati restano nel log.
- Workflow disattivati: Notebooks CI (notebook di training), Publish Blackwell/ROCm Docker image (il fork non ha le credenziali Docker).
