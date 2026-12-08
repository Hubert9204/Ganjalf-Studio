# Rapporto finale della pulizia (M1–M8)

La pulizia ha portato Ganjalf Studio, fork di Unsloth Studio, a fare solo inferenza, agenti e strumenti: niente addestramento, un backend più leggibile e un'installazione leggera per chi usa solo provider remoti. Il piano e lo stato voce per voce sono in [`GANJALF_CLEANUP_AUDIT.md`](GANJALF_CLEANUP_AUDIT.md); la struttura del codice in [`ARCHITECTURE.md`](ARCHITECTURE.md).

Vincoli rispettati per tutto il lavoro: nessun import Python, pacchetto, repository Hugging Face `unsloth/...`, nome interno o percorso di cache rinominato; nessun ritorno al branding Unsloth; niente aggiornamenti automatici da Unsloth o llama.cpp; lavoro solo su `main`.

## Cosa è cambiato

| Milestone | Risultato |
|---|---|
| M1 Audit | Inventario di training, duplicati, dipendenze, CI e rischi, con un piano a milestone |
| M2 Training | Tolti il training e le Data Recipes: backend (`core/training`, route di training, dataset e recipe, strumenti MCP, `unsloth train`) e frontend (Train, Data Recipes, modalità Train di Images e Video). Export solo GGUF |
| M3 macOS Intel | `install.sh` si ferma sui Mac Intel (Rosetta su Apple Silicon resta); via le gambe Intel dalla CI |
| M4 Codice e dipendenze morte | Tolti pacchetti frontend senza utenti, file orfani, moduli e funzioni del training trovati con vulture |
| M5 Backend | `routes/inference.py` passa da 56.000 a ~3.950 righe: il resto è in 25 parti in `routes/inference_parts/`, eseguite nel namespace del modulo, che resta identico (stesso AST, stesse 136 route nello stesso ordine). Il codice dello strumento `python` ora gira a priorità bassa come i comandi del terminale, e i figli che bubblewrap sposta in una sessione propria vengono abbassati anche loro (prima a volte restavano alla priorità del desktop). Tolta una copia di riserva di `utf8_child_env` |
| M6 Frontend | Tolti gli ultimi resti di Train e Recipes (sidebar, scorciatoie, palette, preferenze) |
| M7 Installazione | Profilo «solo provider remoti» (`GANJALF_PROFILE=remote`): niente PyTorch, llama.cpp, whisper.cpp e audio.cpp; 1,8 GB misurati su un'installazione nuova, server sano. Tolta la scelta del bundle llama.cpp `macos-x64` |
| M8 Test e documentazione | Questo rapporto, `ARCHITECTURE.md`, README; sistemati i test del frontend che leggevano `routes/inference.py` senza le parti |
| Dopo M8: dataset | Tolti i dataset ovunque servissero solo al training: tutti gli endpoint `/api/hub/datasets/*` con servizi, schemi, registri e cache; i moduli di formattazione di `utils/datasets`; l'Helper LLM e la sua impostazione. Nell'Hub restano solo i modelli (niente scheda, ricerca, filtri, card o download dei dataset); download manager e inventario conoscono solo i modelli. Restano, per l'inferenza e la calibrazione REAP: `remote_images`, `model_mappings`, `get_tokenizer_chat_template`, `dataset_media`, la cache `hf_datasets`. Ancora da togliere: il proxy del datasets-server e i percorsi nativi dei dataset dell'app desktop |

Lungo la strada la CI è stata rimessa in verde: test del training tolti o riscritti, `unsloth-zoo` fissato a un commit verde, workflow senza credenziali o senza senso nel fork disattivati, job macOS dietro la variabile `GANJALF_MACOS_CI`. Alcuni test fallivano a caso, e ognuno è stato sistemato:
- il conteggio dei file aperti ora confronta gli insiemi;
- la priorità dei figli in bubblewrap viene abbassata anche quando bubblewrap li sposta in una sessione propria;
- in Core i test di zoo falliti per stato condiviso tra worker vengono rilanciati una volta, da soli.

## Decisioni prese insieme: cose lasciate così di proposito

- **I giri degli strumenti** (GGUF, safetensors, provider remoti) decidono ciascuno a modo suo quando sollecitare un modello che annuncia uno strumento senza chiamarlo. Unificarli avrebbe cambiato il comportamento di almeno due giri. Le differenze sono descritte nell'audit.
- **`data-designer` e `tensorboard` restano.**
  - I pacchetti `data-designer` pesano poco, mentre le loro dipendenze servono ancora a Studio e al Python dell'agente.
  - Toglierli avrebbe toccato il cuore dell'installer condiviso con Windows, senza poterlo provare lì.
  - `tensorboard` serve ai test dell'installer Windows ARM64.
- **`routes/inference.py` non scende sotto le ~3.950 righe.** In coda ci sono i router; dividerlo ancora richiede tagli a metà file e un controllo diverso dall'uguaglianza dell'AST.
- **Le copie volute di piccoli helper restano.** Esempi: `is_apple_silicon` in `utils/mlx_repair.py` e i fallback dell'ambiente negli installer. Evitano import pesanti dove girano.

## Test eseguiti qui

Su un container Linux x86_64 a 2 CPU, senza GPU, all'ultimo commit:

| Verifica | Risultato |
|---|---|
| `python -c "import main"` nel backend | ok |
| Installazione reale con `GANJALF_PROFILE=remote` fino a `/api/health` | sana, `chat_only: true`, 1,8 GB, llama.cpp saltato |
| Frontend: `npm run typecheck`, `npm run i18n:check:strict` | nessun errore |
| Frontend: `npm test` | 16.623 test, 0 falliti (prima di questa milestone 7 fallivano, vedi sopra) |
| Backend, suite della tabella dei test dell'audit (giri degli strumenti, `test_ganjalf_*`, Anthropic, OpenAI, motori gestiti, RAG, attività programmate, Deep Research, browser, sandbox, permessi): 183 file | 7.714 passati, 6 falliti già prima e solo qui (`test_tool_sandbox_wiring` ×4, `test_bypass_permissions::test_proc_env_unreadable_after_hardening`, `test_managed_engine_readiness_poll::test_port_accepts_ipv6_loopback`), verdi in CI |
| Backend, tutti i ~300 file che leggono `routes/inference.py`, dopo ogni taglio di M5 | solo fallimenti preesistenti (`test_diffusion_segment`, `test_llama_admission_*`, `test_safetensors_reasoning_stream`) |
| Test degli installer: prebuilt llama.cpp (7 file, ~3.000 test), test shell di `setup.sh` | ok, salvo 2 test shell che qui dipendono dalla versione locale di Node e npm (falliscono identici senza le modifiche) |
| Lint: ruff 0.15.12, `lint_exec_literals`, `lint_risky_loaders`, `check_names` delle parti, `lint_workflow_triggers` | ok |

Le suite complete di backend, installer e UI girano in CI ad ogni push su `main`.

## Test non eseguiti

Non li posso fare da qui: li copre solo la CI, oppure vanno fatti a mano.

- **Inferenza locale reale con GPU** (la tua RTX 4060), cioè caricamento dei modelli GGUF e safetensors, immagini, video e audio. In CI ci sono i job GGUF su CPU e la scheda Kaggle T4.
- **App desktop Tauri**: compilazione e installer sono in CI (`Unsloth Tauri CI`), l'uso reale no.
- **Mac Apple Silicon fisico**: i job macOS girano solo con `GANJALF_MACOS_CI=true`.
- **Installer Windows reali**: solo i job Windows della CI.
- **Profilo remoto con provider veri** (chiavi API OpenAI, Anthropic, OpenRouter): qui il server parte, ma nessuna chat con un provider reale.
- **Passaggio da un'installazione remota a una locale** (`GANJALF_PROFILE=local` sopra una remota): la logica del launcher è testata, l'installazione completa sopra no.

## Fallimenti noti, fuori da questo lavoro

- Locali, per l'ambiente del container: `TestProxyOnlyEgress`, `test_tunnel_safe_long_post`, `test_native_audio`, `test_sandbox_linux` / `macos` / `setup_plan`, `test_tool_sandbox_wiring`, `test_video_h3_te_quant`, `test_video_offline_load`.
- In CI, occasionali: il download dello scanner npm nel Security audit; il test Playwright `tool_activity`.
