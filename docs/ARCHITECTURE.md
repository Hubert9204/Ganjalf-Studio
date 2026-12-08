# Architettura di Ganjalf Studio

Ganjalf Studio è un fork di Unsloth Studio che punta su inferenza, agenti e strumenti. L'addestramento è stato tolto (milestone M2 di [`GANJALF_CLEANUP_AUDIT.md`](GANJALF_CLEANUP_AUDIT.md)). Gli import Python `unsloth`, i nomi dei pacchetti, i repository Hugging Face `unsloth/...` e i percorsi di cache restano quelli di Unsloth: cambiarli romperebbe i download dei modelli e le installazioni esistenti.

## Come gira

```
scripts/ganjalf-launch.sh ──► install.sh ──► studio/setup.sh ──► studio/install_python_stack.py
        │                                     (Node, frontend, llama.cpp, whisper.cpp, audio.cpp)
        └──► unsloth studio (unsloth_cli/commands/studio.py)
                 └──► studio/backend/run.py ──► studio/backend/main.py (FastAPI)
                                                   ├── /api/...  interfaccia web e app desktop
                                                   ├── /v1/...   API compatibili OpenAI e Anthropic
                                                   └── /         frontend già compilato (studio/frontend/dist)
```

- **Launcher** (`scripts/ganjalf-launch.sh`): tiene dati e ambiente in `~/.ganjalf-studio`, reinstalla quando cambiano frontend o dipendenze, copia le skill di `studio/ganjalf_skills`, sceglie la porta e apre il browser.
  - Con `GANJALF_PROFILE=remote` installa senza PyTorch, llama.cpp, whisper.cpp e audio.cpp.
- **Installer**: `install.sh` (Linux, macOS Apple Silicon, WSL) e `install.ps1` (Windows) preparano Python e chiamano `studio/setup.sh` / `studio/setup.ps1`.
  - Quegli script installano Node, compilano il frontend e scaricano i motori nativi (llama.cpp, whisper.cpp, audio.cpp, stable-diffusion.cpp) dai prebuilt (`studio/install_*_prebuilt.py`, `studio/prebuilt_core.py`).
  - I pacchetti Python li installa `studio/install_python_stack.py`, con i requisiti in `studio/backend/requirements/`.
  - I Mac Intel non sono supportati.
- **App desktop**: `studio/src-tauri` (Tauri) avvia lo stesso backend e mostra lo stesso frontend.

## Backend (`studio/backend`)

| Cartella | Contenuto |
|---|---|
| `main.py`, `run.py` | App FastAPI, montaggio dei router, avvio, banner, arresto |
| `routes/` | Le API, una per area: chat, inferenza, provider, impostazioni, MCP, skill, plugin, RAG, attività programmate, browser, computer use, export GGUF, hub… |
| `routes/inference.py` + `routes/inference_parts/` | Le route di inferenza (vedi sotto) |
| `core/inference/` | Motori e loop: `llama_cpp.py` (llama-server), `inference.py` e `orchestrator.py` (worker transformers/safetensors), `mlx_inference.py` (Apple Silicon), `external_provider.py` (provider remoti), `diffusion*.py` e `video.py` (immagini e video), `audio_cpp_*.py` (voce e musica), `tools.py` (strumenti dell'agente: terminale, Python, file), giri degli strumenti (`tool_loop_controller.py`, `studio_tool_loop.py`, `safetensors_agentic.py`) |
| `core/rag/` | Ingestione dei documenti, embedding, ricerca (HNSW su richiesta) |
| `core/scheduled_tasks/`, `core/research/` | Attività programmate e Deep Research |
| `core/export/` | Export GGUF (l'unico export rimasto) |
| `storage/` | Database SQLite (`studio.db` e affini): chat, provider, MCP, RAG, attività |
| `auth/`, `utils/`, `hub/`, `models/`, `state/` | Autenticazione, utilità (hardware, percorsi, processi), Hugging Face Hub, modelli Pydantic delle API, stato condiviso |
| `mcp_server.py`, `studio_mcp/` | Studio come server MCP |
| `tests/` | Test del backend (pytest); altri test d'integrazione e degli installer sono in `tests/` alla radice |

### `routes/inference.py` diviso in parti

Il file era un monolite di 56.000 righe. Ora ne ha ~3.950, cioè gli import, gli helper condivisi di streaming, ammissione e chiavi API, e i router `router` (`/v1`) e `studio_router` (`/api/inference`). Il resto vive in `routes/inference_parts/<parte>.py`: media, anthropic, responses, openai_models, chat_completions, sandbox, audio, run_status, model_lifecycle, load_support, memory_estimate, auto_switch, gguf_launch, monitor, tool_gates, artifact_frames e altre.

- **Non sono moduli.** La cartella non ha `__init__.py`, e alla fine di `inference.py` la funzione `_run_part("<parte>")` le esegue una dopo l'altra con le globali del modulo, nell'ordine che avevano nel file. Il modulo resta quindi identico all'originale: stessi nomi, stesso ordine delle 136 route, stesso AST del file intero. Un test che sostituisce `routes.inference.X` raggiunge anche le parti.
- **Non vanno importate da sole.** `scripts/inference_split/check_names.py` (anche nella Lint CI) rimette insieme il testo e controlla che ogni nome usato in una parte sia definito.
- **Se un test legge il codice sorgente invece di importarlo**, deve leggere anche le parti:
  - nel backend con `tests/inference_source.py` (`inference_source()`);
  - nel frontend con `studio/frontend/tests/helpers/inference-source.ts`;
  - nei test in `tests/studio` inline, sostituendo le righe `_run_part(...)`.

### Agenti e strumenti

- Il modello chiama gli strumenti attraverso uno dei giri:
  - GGUF in `llama_cpp.generate_chat_completion_with_tools`;
  - safetensors in `safetensors_agentic.py`;
  - provider remoti in `studio_tool_loop.py`.
- `ToolLoopController` è il registro comune dei tre giri: decide quali chiamate eseguire, deduplica e rileva gli stalli. I solleciti al modello che annuncia uno strumento senza chiamarlo seguono regole diverse in ciascun giro; è una scelta voluta, documentata nell'audit.
- Gli strumenti locali (`tools._bash_exec`, `tools._python_exec`) girano:
  - in sandbox, con i profili di `core/inference/os_sandbox.py` (bubblewrap su Linux);
  - a priorità bassa (`GANJALF_TOOL_NICE`, 10 di default; anche i figli che bubblewrap sposta in una sessione propria);
  - con limiti di memoria e kill del process group.

- Sopra i sotto-agenti (`core/plugins/agents.py`) c'è il supervisore (`supervisor.py`, strumento `run_plan`), con il revisore (`reviewer.py`) e i modelli per ruolo (`model_router.py`).
- Attività, processi in background, piani, tracce e risultati del benchmark (`core/agent_eval`) stanno nello `studio.db` dell'account, gestiti da `storage/agent_work_db.py`. Le API sono in `routes/agent_work.py`. All'avvio ciò che un server spento aveva in corso viene segnato come interrotto.
- La guida completa è [`GANJALF_AGENT_ENGINE.md`](GANJALF_AGENT_ENGINE.md), l'analisi [`GANJALF_ENGINE_AUDIT.md`](GANJALF_ENGINE_AUDIT.md).

## Frontend (`studio/frontend`)

React 19, TypeScript, Vite, TanStack Router, Zustand, assistant-ui e Tailwind.

- **Codice:**
  - `src/features/<area>` per le aree (chat, settings, model-picker, images, video, audio, rag, scheduled-tasks, browser, computer-use…);
  - `src/components` per i componenti condivisi;
  - `src/stores` per gli store;
  - `src/i18n` per le traduzioni (controllo di parità con `npm run i18n:check:strict`).
- **Test:** `npm test` lancia i test node in `tests/`. Alcuni leggono anche il codice del backend.
- **Controlli:** `npm run typecheck` controlla i tipi, `npm run build` compila in `dist/`, che il backend serve.

## Skill, prompt, plugin

- `studio/ganjalf_skills/`: skill fornite con Ganjalf (coding-agent, data-analysis, git-workflow, init, web-research), copiate dal launcher nella cartella delle skill dell'utente.
- `studio/ganjalf_prompts/`: prompt di sistema per gli agenti, per famiglia di modelli (`build.py` li compone).
- `studio/backend/plugins/`, `routes/plugins.py`: plugin; `studio/PLUGINS.md`.

## Aggiornamenti

Ganjalf va per la sua strada: niente aggiornamenti automatici da Unsloth o da llama.cpp (`studio/GANJALF_UPDATES.md`). `unsloth-zoo` è fissato a un commit nella CI e nell'installer, e il launcher tiene il llama.cpp installato (`UNSLOTH_LLAMA_KEEP_PREBUILT=1`).

## CI

`.github/workflows/`:
- Lint CI: ruff, controlli sui caricamenti rischiosi e su `exec`, nomi delle parti di `inference.py`.
- Backend CI: test del backend e di `tests/` alla radice.
- Core: unsloth e unsloth-zoo fissato. I test di zoo falliti per stato condiviso tra worker vengono rilanciati una volta, da soli.
- Frontend e UI.
- Installatori su Linux, Windows e macOS Apple Silicon.
- GGUF e API.
- Security audit.
