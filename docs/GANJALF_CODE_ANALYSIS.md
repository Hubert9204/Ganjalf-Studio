# Analisi del codice: duplicati, obsoleto, ridondante, non ottimizzato

Analisi fatta il 3 dicembre 2026 su `main` (`0913fcc`). Copre `studio/` (backend, installer, frontend) e `unsloth_cli/`. La libreria `unsloth/` è considerata a parte, perché i vincoli del fork escludono di toccarne i pacchetti. Nessun file è stato modificato: qui ci sono solo i risultati e le priorità.

## Come è stata fatta

- **Codice morto Python**: `vulture` (confidenza ≥ 60%) sui ~1.100 file di produzione, ~857.000 righe. Ogni nome segnalato è stato poi cercato in tutto il repository con `git grep -w`, frontend e test compresi, e diviso in tre gruppi: nessun riferimento, usato solo dai test, referenziato altrove.
- **Moduli irraggiungibili**: un grafo degli import, con anche le stringhe con nomi di moduli, a partire da `main.py`, `run.py` e `mcp_server.py`.
- **Duplicati Python**: confronto dell'AST di tutte le funzioni da 8 righe in su, uguali anche a meno del nome delle variabili; più `jscpd` a blocchi. `jscpd` salta i file sopra i 100 KB, quindi il dato utile è quello per funzione.
- **Frontend**: `knip` (file, export e dipendenze inutilizzati), `jscpd` su `src/`, e una verifica a mano di ogni file segnalato.
- **Ottimizzazione e stile**: `ruff` con le regole PERF, ASYNC, SIM, UP, B e FURB; dimensione dei file; volume dei test.

I numeri qui sotto sono quelli verificati. Le liste complete stanno in fondo o si rigenerano con gli stessi comandi.

## Sintesi

| Area | Cosa | Quanto | Priorità |
|---|---|---|---|
| Resti del training | Tabelle `training_runs`/`training_metrics` e relative funzioni, `utils/datasets` (in gran parte), endpoint dei dataset per l'addestramento, Helper LLM, raccomandazioni di training, download "training" | ~8.000 righe di produzione e ~60 file di test | **alta** |
| Codice morto | Funzioni e metodi senza alcun riferimento | 65 funzioni, ~600 righe | **alta** (rischio basso) |
| Codice tenuto in vita solo dai test | Funzioni che nessun codice di produzione chiama | 215 funzioni, ~2.060 righe | media |
| Frontend morto | 14 componenti UI mai importati, 5 file di `features/`, un hook esportato e mai usato | ~2.000 righe | media |
| Duplicati veri nel backend | Due livelli di storage per le cartelle di scansione, helper GGUF copiati tra `model_config` e `hub/utils/gguf`, 11 copie di `_coerce_bool` nelle impostazioni, logica di cancel/unload ripetuta nei sidecar STT e nei backend di diffusion | ~1.150 righe | media |
| Duplicati voluti | Copie tra installer, CLI e backend (gli installer girano prima che il backend esista, la CLI non lo importa) | ~400 righe | da lasciare |
| Dipendenze fragili | Il frontend importa `shiki` e `pdfjs-dist` senza dichiararli in `package.json` (arrivano come dipendenze di altri) | 2 pacchetti | media |
| Non ottimizzato | Accessi bloccanti al disco in route `async` (34), `except: pass` silenziosi (1.165), file giganti (`llama_cpp.py` 46.000 righe, `tools.py` 25.600) | — | bassa/media |
| Test ridondanti | 4.849 file di test, ~2,06 milioni di righe (più del doppio del codice di produzione); circa 1.500 file leggono il testo del sorgente invece di provarne il comportamento | — | bassa (costo di manutenzione) |

La duplicazione copiata e incollata è poca: lo 0,09% nel frontend e circa 1.500 righe di funzioni duplicate nel Python. Il grosso del lavoro possibile sta nei resti del training e nel codice morto.

## 1. Resti del training (obsoleto)

Le milestone M2 e M4 hanno tolto le route e l'interfaccia del training, ma sono rimasti i livelli sotto. Ogni voce è stata verificata con `git grep` sul codice di produzione.

| Cosa | Dove | Stato |
|---|---|---|
| Tabelle `training_runs` e `training_metrics`, con `create_run`, `update_run_progress`, `finish_run`, `update_run_config_json`, `mark_run_cancel_requested`, `get_run`, `delete_run` | `storage/studio_db.py` | Nessun chiamante in produzione: le tabelle si creano ancora a ogni avvio. Resta in uso solo `cleanup_orphaned_runs()` all'avvio, che serve proprio a queste tabelle |
| `utils/training_runs.py` | usato da `studio_db`, `utils/models/checkpoints.py`, `model_config.py`, `transformers_version.py` | Da verificare caso per caso: serve a elencare gli output di addestramenti vecchi, che Export può ancora convertire |
| `utils/datasets/`: `data_collators`, `vlm_processing`, `format_conversion`, `raw_text`, `dataset_utils`, `tokenizer_fingerprint`, `dataset_none_detect` e gli altri moduli di formattazione | | **Tolti** (dicembre 2026), con `core.format_and_template_dataset` e i loro test |
| Parti di `utils/datasets` ancora vive | `remote_images` (guardie su URL e percorsi di rete), `model_mappings` (`MODEL_TO_TEMPLATE_MAPPER`, `is_gpt_oss_model_name`), `chat_templates.get_tokenizer_chat_template`, `dataset_media` | Restano: le usano l'inferenza e la calibrazione REAP (che legge un dataset Hugging Face con la libreria `datasets`). Andrebbero spostate fuori da `utils/datasets`, che ora suona come training |
| Helper LLM (`utils/datasets/llm_assist.py`, `hub/utils/llm_assist.py`, `utils/helper_precache_settings.py`, la voce in Impostazioni → Generale, `frontend/.../helper-precache.ts`) | | **Tolto** (dicembre 2026), con le stringhe in tutte le lingue |
| Tutti gli endpoint `/api/hub/datasets/*` (formato, AI assist, upload, opzioni, download, progresso, cache, locali) | `hub/routes/datasets.py`, `hub/services/datasets/`, schemi e registri | **Tolti** (dicembre 2026). L'Hub elenca solo modelli: niente interruttore «Solo dataset», scheda, ricerca, filtri, card locale o download dei dataset; il download manager e l'inventario conoscono solo i modelli |
| Proxy del datasets-server (`/api/hub/datasets-server-proxy`, `HF_DATASETS_SERVER`, l'opzione «il datasets-server segue l'endpoint») | `hub/endpoint_proxy.py`, `main.py`, `utils/hub_settings.py`, `utils/hf_endpoint.py`, CSP, `frontend/src/lib/hf-endpoint.ts`, Impostazioni → Hub | Ancora lì, ma nessuno lo chiama più. Va tolto insieme a CSP, impostazioni salvate e test |
| Percorsi nativi dei dataset dell'app desktop (`register_native_dataset_path`, `DatasetPreview`/`DatasetImport`) | `src-tauri/src/native_intents.rs`, `native_backend_lease.rs`, `native_path_policy.rs`, `frontend/src/features/native-intents` | Ancora lì: va tolto insieme al codice Rust, da verificare con la build Tauri in CI |
| `utils/models/training_defaults.py` (`model_training_recommendations`) | chiamato da `routes/models.py` su `/api/models/config` | Aggiunge al config del modello raccomandazioni di training che il frontend non legge |
| `hub/services/training_downloads.py` | `hub/services/models/downloads.py` | Annulla i download con owner "training", che non esistono più |
| `studio_mcp/trained_models.py` | `studio_mcp/tools/models.py` | Memoria dei modelli addestrati per gli strumenti MCP: va controllato se serve ancora agli export |
| `requirements/extras.txt` | `jiwer` (benchmark OCR del save-merge), `tensorboard` e altre | Molte voci servono al training o a famiglie di modelli specifiche; nessuna è importata dal backend. Vanno verificate modello per modello: alcune servono al codice remoto dei modelli audio. `tensorboard` resta per scelta (M7) |

## 2. Codice morto (nessun riferimento nel repository)

Ci sono 65 funzioni e metodi, per circa 600 righe, che compaiono solo nella propria definizione: nessuna chiamata, nessun uso in stringa, nessun test. Sono già esclusi i falsi positivi noti: metodi chiamati dalle librerie come `handle_charref` (HTMLParser), `visit_withitem` (NodeVisitor), `model_post_init` (Pydantic), `persistent_load` (pickle), e i plugin di data-designer. Si possono togliere con rischio basso; la lista completa è in fondo. Alcuni esempi:

- `storage/studio_db.py`: `update_run_progress`, `update_run_config_json` (training), `delete_chat_project_workspace`, `delete_chat_project_with_active_research_runs`
- `auth/authentication.py`: `bearer_names_a_session`; `core/account_jobs.py`: `job_pump`
- `utils/models/model_config.py`: `download_gguf_file`; `utils/models/unsloth_mirror.py`: `mirror_lookup_available` (il modulo intero non è raggiungibile dal grafo degli import)
- `utils/hardware/hardware.py`: `chat_only_mac_install` (resto del Mac Intel)
- `install_llama_prebuilt.py`: `latest_published_linux_cuda_tag`, `iter_upstream_releases`, `discover_installed_executable`, `_host_has_windows_hip_prebuilt_gfx`
- `routes/inference_parts/memory_estimate.py`: `_gguf_layer_count`
- una ventina di contatori e helper di debug nei moduli `diffusion_*` (`*_call_count`, `flush_retired_pools`, `forget_placement_decision`…)

Moduli interi non raggiungibili da `main.py` né da altro codice di produzione:
- `utils/datasets/dataset_none_detect.py` (749 righe);
- `utils/models/unsloth_mirror.py` (129);
- `utils/downsample.py` (16);
- `core/inference/flm_host.py` (556): da controllare se è lanciato come script.

Gli altri moduli segnalati sono script lanciati come processi a parte (`sitecustomize`, server vLLM/SGLang, sonda Vulkan, integrazioni Blender e Unreal) e restano.

## 3. Codice tenuto in vita solo dai test

Sono 215 funzioni, ~2.060 righe, che nessun codice di produzione chiama: le usano solo i test. Le più numerose stanno in:
- `auth/storage.py` (6: `count_active_accounts`, `delete_user`, `consume_refresh_token`, `validate_api_key`…);
- `llama_cpp.py` (5);
- `studio_db.py` (4: `mark_run_cancel_requested`, `delete_run`…);
- `safetensors_agentic.py`, `tools.py` e `install_llama_prebuilt.py` (4 ciascuno);
- vari moduli `diffusion_*`.

Alcune sono API pubbliche tenute apposta (ad esempio `validate_api_key`). Le altre sono residui di refactoring che i test tengono in vita. Toglierle significa togliere anche i loro test: va fatto modulo per modulo.

## 4. Duplicati

**Da unificare** (backend):
- **Cartelle di scansione dei modelli**: due implementazioni in produzione, `storage/studio_db.py` (`list_scan_folders`, `add_scan_folder_with_status`, `remove_scan_folder`, `_denied_path_prefixes`, usate da `routes/models.py`, `routes/export.py`, `diffusion_lora.py`, `local_model_resolver.py`) e `hub/storage/scan_folders.py` (usata dall'Hub). Il commento in `studio_db` dice "Mirrors scan_folders.py". Il rischio è che le due copie divergano su permessi e percorsi negati.
- **Helper GGUF**: `_quant_token_with_bpw`, `_locate_quant_match`, `_resolve_gguf_dir` e `_snapshot_selection_key` sono copiati tra `utils/models/model_config.py` e `hub/utils/gguf.py` / `hub/utils/hf_cache_state.py`.
- **Impostazioni**: 29 moduli `utils/*_settings.py`, di cui 11 con la propria copia di `_coerce_bool` e con getter quasi uguali (`get_*_enabled`, `get_*_auto_start`, `_cached_setting`). Un piccolo helper comune toglierebbe ~200 righe.
- **Sidecar STT** (`stt_sidecar`, `stt_ggml_sidecar`, `stt_mtmd_sidecar`, `stt_audiocpp_sidecar`, ~6.000 righe in tutto): `cancel`, `unload`, `cancel_pending_load` e `_holds_expected_model` sono uguali in 2–3 file. Una classe base li raccoglierebbe.
- **Backend di immagini** `sd_cpp_backend` e `mlx_diffusion_backend`: `generate_progress`, `cancel_generate` e `_progress` sono identici.
- **Gallerie**: `_listed_meta` è identico in `audio_gallery` e `video_gallery`, e lo è anche `_file_metadata`/`_lora_metadata` tra `video_lora` e `diffusion_minimax_h3_image`.
- **Prompt enhancer** `flux3_prompt_upsampler` e `h3_image_prompt_enhancer`: `_cached_download_paths`, `_pair_at` e `mmproj_path` sono uguali.
- **Kernel**: `_gn_partials` e `_gn_combine` (Triton) sono copiati tra `diffusion_vae_fused` e `video_minimax_h3_vae`; `_triton_version_ok` e `_toolchain_ok` stanno in 3 moduli.
- **Freschezza dei prebuilt**: `latest_published_release` è uguale in `audio_cpp_freshness` e `llama_cpp_freshness`.

**Da lasciare**:
- le copie tra installer (`studio/install_*.py`, `prebuilt_core.py`) e backend, perché gli installer girano prima che il backend sia installato;
- quelle tra `unsloth_cli/` e backend (`host_policy` / `_tool_policy`, `_password_prompt`), perché la CLI non importa il backend.

**Frontend**: lo 0,09% duplicato (368 righe in 14 cloni). I casi più grandi sono:
- `tool-fallback.tsx` e `tool-group.tsx`;
- gli hook `use-clone/convert/edit-generation`;
- `mask-from-text-panel` e `prompt-enhance-panel`;
- `blender-mcp-setup` e `editor-mcp-setup`.

## 5. Frontend: file e dipendenze

Verificati uno per uno, perché `knip` senza configurazione dà molti falsi positivi: script di avvio in `public/`, pagine `smoke-*` usate dalle build Playwright, file `.d.ts` ambientali, alias in `vite.config.ts`.

- **Mai importati**:
  - 14 componenti UI: `accordion`, `animated-shiny-text`, `aspect-ratio`, `avatar`, `breadcrumb`, `confetti`, `menubar`, `navigation-menu`, `pagination`, `scroll-area`, `shimmer-button`, `sparkles-text`, `toggle-group`, `toggle`;
  - `components/example.tsx`, `components/markdown/mermaid-error.tsx`;
  - `features/chat/hooks/use-pill-activation-order.ts`, `features/chat/utils/download-json.ts`, `features/model-picker/.../source-tabs.ts`;
  - `features/chat/thread-sidebar.tsx`: lo legge solo un test, come testo.

  Le dipendenze restano tutte necessarie: `radix-ui`, `canvas-confetti` e `motion` sono usati anche altrove.
- **Hook morto**: `useHfDatasetSplits`, che chiama gli endpoint dei dataset del training.
- **Dipendenze non dichiarate**: `shiki`, `@shikijs/themes` e `pdfjs-dist` sono importati da `src/` ma non stanno in `package.json`. Arrivano come dipendenze di altri pacchetti, quindi un aggiornamento di quei pacchetti può romperli.
- **Dipendenza inutilizzata**: `@tailwindcss/browser`.
- **Export**: 310 export e 402 tipi esportati non usati fuori dal proprio file. Si tolgono dove si tocca il codice, non in blocco.

## 6. Non ottimizzato

- **Disco bloccante in funzioni `async`** (`ruff` ASYNC): 32 chiamate `os.path`/`pathlib` e 2 `open`, in `routes/models.py` (10), `hub/services/models/local_inventory.py` (7), `routes/export.py`, `main.py`, `audio_inputs.py` e `hub/services/datasets/local.py`. Sono quasi tutte `stat`/`exists`, brevi; diventano un problema solo su dischi di rete lenti. Si sistemano con `asyncio.to_thread`. Ci sono anche 9 attese attive (ASYNC110, `while …: await sleep`) da trasformare in eventi dove possibile.
- **Errori ingoiati**: 1.165 `try/except: pass` e 847 `try/except` che `contextlib.suppress` renderebbe più chiari. Molti sono voluti ("mai fallire per questo"), ma nascondono anche guasti veri. Andrebbero almeno registrati a livello debug nei percorsi caldi.
- **Chiusure nei loop** (B023, 205 casi): funzioni definite in un loop che leggono la variabile del loop. Spesso è innocuo (la funzione gira subito), ma è la forma classica di bug "usa l'ultimo valore". Da rivedere a campione.
- **Micro-ottimizzazioni** (PERF401, PERF203, C4, FURB): circa 600 casi, nessuno in un percorso caldo noto. Non vale la pena di farli in blocco.
- **File giganti**:
  - `core/inference/llama_cpp.py` (46.000 righe), `tools.py` (25.600), `diffusion.py` (18.500) e `video.py` (17.000) sono i candidati naturali per una divisione come quella di `routes/inference.py`;
  - `routes/inference_parts/chat_completions.py` ha 10.500 righe;
  - nel frontend, `thread.tsx` (9.700), `chat-adapter.ts` (9.500) e `pickers.tsx` (9.400).
- **Ammodernamento**: 12.766 annotazioni `Optional[X]` e 789 `List[...]`. Il pavimento dichiarato è Python 3.9, che non accetta `X | None` senza `from __future__ import annotations`. Ruff le segnala, ma vanno lasciate finché il pavimento non sale.

## 7. Test

- Ci sono 4.849 file di test Python, ~2,06 milioni di righe, contro ~1 milione di righe di produzione; il frontend ha altre 335.000 righe di test.
- Circa 1.160 file leggono il testo di file `.py` e 384 usano `inspect.getsource`: controllano la forma del codice invece del comportamento.
- Sono fragili a ogni refactoring (la divisione di `routes/inference.py` ne ha dovuti adattare decine) e allungano la CI.
- Quando si tocca un modulo, i test sulla forma andrebbero sostituiti con test sul comportamento.
- I test dei moduli del training rimasti (vedi §1) se ne andrebbero con quei moduli.

## Piano proposto

1. **Resti del training** (§1): tabelle e funzioni dei run, i moduli morti di `utils/datasets` con i loro test, l'Helper LLM con la sua impostazione, gli endpoint dataset non chiamati, `training_defaults`, `training_downloads`. Le parti vive di `utils/datasets` vanno spostate in un modulo con un nome giusto. Prima va deciso se i dataset restano nell'Hub.
2. **Codice morto** (§2): le 65 funzioni senza riferimenti e i 3 moduli irraggiungibili.
3. **Frontend** (§5): i file mai importati, `shiki` e `pdfjs-dist` dichiarati in `package.json`, via `@tailwindcss/browser`.
4. **Duplicati del backend** (§4): prima le cartelle di scansione (c'è un rischio di divergenza), poi gli helper GGUF, le impostazioni, i sidecar STT e i backend di immagini.
5. **Ottimizzazioni** (§6): le chiamate bloccanti nelle route `async` e le attese attive.
6. **Più avanti**: la divisione di `llama_cpp.py` e `tools.py` con lo stesso metodo delle parti, e la sostituzione progressiva dei test sulla forma.

## Funzioni senza riferimenti (§2, lista completa)

```
auth/authentication.py:80 bearer_names_a_session
core/account_jobs.py:357 job_pump
core/export/orchestrator.py:155 was_cancelled
core/inference/anthropic_contract.py:53 _blocks_with_cache
core/inference/audio_cpp_backend.py:313 edit_options
core/inference/audio_cpp_server.py:781 post_multipart
core/inference/computer_use/policy.py:391 apps_used
core/inference/context_window.py:154 estimate_messages_tokens_without_unpriced_media
core/inference/diffusion_adaln_precompute.py:650 offload_reason
core/inference/diffusion_autoopt/apply.py:170 register_family_hook
core/inference/diffusion_autoopt/patches.py:337 uninstall_stage
core/inference/diffusion_autoopt/targets.py:142 runner_for
core/inference/diffusion_cond_persist.py:299 latent_key
core/inference/diffusion_convrot_quant.py:2368 situ_call_count
core/inference/diffusion_convrot_quant.py:2556 producer_call_count
core/inference/diffusion_cuda_graph.py:523 flush_retired_pools
core/inference/diffusion_embeddings.py:471 embedding_state
core/inference/diffusion_families.py:306 deploy_base_for
core/inference/diffusion_grouped_int8.py:112 grouped_in_features
core/inference/diffusion_grouped_int8_gemm.py:82 fused_call_count
core/inference/diffusion_grouped_int8_gemm.py:482 grouped_mm_op
core/inference/diffusion_int8_attention_cuda.py:2278 int_bits
core/inference/diffusion_int8_cutlass.py:601 sustained_enabled
core/inference/diffusion_int8_gemm.py:1268 cutlass_call_count
core/inference/diffusion_krea2_text_trim.py:45 rows_skipped
core/inference/diffusion_multigpu.py:762 forget_placement_decision
core/inference/diffusion_native_w8a8_cuda.py:948 _unconvert
core/inference/diffusion_native_w8a8_cuda.py:955 _is_f32_of
core/inference/diffusion_nvfp4_route.py:303 _all_bases
core/inference/diffusion_nvfp4_weight_quant.py:223 fake_quantize_nvfp4_activation
core/inference/diffusion_small_host.py:1071 module_dtype_ok
core/inference/diffusion_te_prequant.py:852 hosted_int8_convrot_te_runs_on
core/inference/diffusion_te_prequant.py:924 te_prequant_repo_filename
core/inference/diffusion_upscalers.py:578 iter_catalog
core/inference/diffusion_vae_oom.py:313 detach_hook
core/inference/gpu_arbiter.py:261 release_mask_segmenter
core/inference/gpu_residency.py:152 summarize_resident_media
core/inference/inference.py:1709 revert_to_base_model
core/inference/llama_keepwarm.py:276 other_preview_inflight_count
core/inference/llama_keepwarm.py:291 other_non_preview_pending_count
core/inference/sd_cpp_cudnn.py:235 installed_library
core/inference/video_restyle.py:285 control_frames_b64
hub/utils/gguf_plan.py:268 preferred_dflash_sibling
hub/utils/hf_cache_state.py:423 cached_repo_id_for_path
routes/inference_parts/memory_estimate.py:2370 _gguf_layer_count
startup_banner.py:38 print_port_in_use_notice
storage/studio_db.py:290 delete_chat_project_workspace
storage/studio_db.py:1650 update_run_progress
storage/studio_db.py:1734 update_run_config_json
storage/studio_db.py:3512 delete_chat_project_with_active_research_runs
utils/datasets/dataset_none_detect.py:573 show_row
utils/hardware/hardware.py:1520 chat_only_mac_install
utils/host_policy.py:211 self_request_host
utils/models/model_config.py:3658 download_gguf_file
utils/models/unsloth_mirror.py:94 mirror_lookup_available
utils/transformers_version.py:2434 _venv_t5_is_valid
utils/transformers_version.py:3158 _ensure_venv_t5_exists
utils/update_status.py:56 reset_update_status_cache
utils/upload_limits.py:108 get_upload_limit_label
studio/install_llama_prebuilt.py:2276 latest_published_linux_cuda_tag
studio/install_llama_prebuilt.py:2283 iter_upstream_releases
studio/install_llama_prebuilt.py:4626 discover_installed_executable
studio/install_llama_prebuilt.py:9901 _host_has_windows_hip_prebuilt_gfx
studio/install_python_stack.py:10165 patch_package_file
unsloth_cli/_system_dir_guard.py:15 windows_root
```
