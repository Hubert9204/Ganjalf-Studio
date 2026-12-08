# Audit del motore per agenti

Audit fatto l'8 dicembre 2026 su `main` (`d7b24e5`), leggendo il codice di `studio/backend`. Descrive lo stato **prima** delle modifiche. Ogni problema riporta alla fine com'è stato risolto, oppure perché è rimasto aperto. La guida al sistema nuovo è [`GANJALF_AGENT_ENGINE.md`](GANJALF_AGENT_ENGINE.md).

Le righe citate sono quelle di `d7b24e5`. I percorsi partono da `studio/backend`.

## Sintesi

| # | Componente | Stato prima | Priorità | Esito |
|---|---|---|---|---|
| 1 | Elenco attività (`todo_write`) | parziale: solo in memoria | P0 | fatto (M1) |
| 2 | Isolamento degli elenchi tra chat e account | **difetto** | P0 | corretto (M1) |
| 3 | Processi in background | parziale: solo in memoria | P0 | fatto (M2) |
| 4 | Arresto dei processi allo spegnimento | **difetto**: funzione mai chiamata | P0 | corretto (M2) |
| 5 | Esito dei processi scaduti per timeout | **difetto** | P0 | corretto (M2) |
| 6 | Sotto-agenti (`run_agent`) | presente, senza esito strutturato | P1 | esteso (M3) |
| 7 | Supervisore e grafo di attività | mancante | P1 | fatto (M3) |
| 8 | Revisore indipendente | mancante | P1 | fatto (M4) |
| 9 | Traccia delle esecuzioni | mancante | P1 | fatto (M5), senza interfaccia |
| 10 | Benchmark degli agenti | mancante | P1 | fatto (M5), da lanciare su modelli veri |
| 11 | Campionamento consigliato nei sotto-agenti | **difetto** | P1 | corretto (M6) |
| 12 | Modelli per ruolo | mancante | P2 | fatto per i modelli locali già caricati (M6) |
| 13 | Sotto-agenti su provider remoti o altri motori | mancante | P2 | aperto |
| 14 | Sotto-agenti e coda di ammissione di llama-server | da verificare | P2 | aperto |

## Già implementato: riusato, non rifatto

| Area | Dove | Cosa fa già |
|---|---|---|
| Giri degli strumenti | `core/inference/llama_cpp.py`, `safetensors_agentic.py`, `studio_tool_loop.py` | Tre giri (GGUF, safetensors, provider remoti). Tutti passano da `tools.execute_tool` |
| Controllo del giro | `tool_loop_controller.py` (`ToolLoopController`), `stall_guards.py`, `work_guards.py` | Deduplica, riparazione degli argomenti, serie di errori, frasi e ricerche ripetute, promemoria per provare il codice |
| Parser delle chiamate | `tool_call_parser.py`, `relaxed_json.py`, `grammar_constraint.py` | Formati nativi e testuali, JSON imperfetto |
| Contesto | `context_window.py`, `checkpoint.py`, `work_state.py`, `compaction_transcript.py` | Finestra mobile con margine, reset a checkpoint, registro del lavoro fatto dopo la compattazione |
| Memoria della conversazione | `core/rag/conversation_archive.py`, `project_memory.py`, `core/chat_memory.py` | Ricerca nei turni usciti dal contesto, note di progetto in `.ganjalf/memory` |
| Generazioni durevoli | `chat_generation_runs.py`, `storage/chat_generation_runs_db.py` | Le risposte sopravvivono alla scheda chiusa. Dopo un riavvio quelle in corso risultano fallite (`reconcile_orphaned_runs`) |
| Deep Research, attività programmate | `core/research_runs.py`, `core/scheduled_tasks/` | Code su SQLite con lease e heartbeat |
| Orfani tra i processi | `utils/process_lifetime.py` (`reap_recorded_children`, chiamata da `run.py`) | All'avvio termina i figli di un server morto, riconosciuti da pid e ora di avvio |
| Permessi | `tools.is_high_risk_tool_call`, `permission_rules.py`, `tool_path_approval.py` | Approvazione per rischio, regole "consenti sempre" per progetto. Gli strumenti sconosciuti chiedono |
| Sandbox | `os_sandbox.py`, `sandbox_linux.py`, `sandbox_landlock.py`, `tool_confinement.py` | bubblewrap, Landlock, limiti di memoria, ambiente ripulito dai segreti |
| Account | `utils/account_context.py`, `storage_roots.account_path` | Un `studio.db` per account: la separazione è del file, non di una colonna |
| Più modelli caricati | `core/inference/model_slots.py` | Altri llama-server accanto al principale, scelti da `routed_slot` |
| Test e CI | `tests/` (circa 2.480 file), `.github/workflows/studio-backend-ci.yml` | Cinque gruppi di test. La matrice `tests/multi_account` controlla ogni rotta con un id nel percorso |

## Problemi trovati

### 1. Elenco attività solo in memoria — implementato parzialmente
- **Implementazione:** `agent_tools.todo_write` tiene l'elenco nel dizionario di modulo `_todos` (righe 53-56) con tre stati.
- **Limite:** un riavvio cancella l'elenco. Mancano id, date, dipendenze, errori e gli stati `blocked` e `cancelled`. Il modello vede ancora le sue vecchie chiamate nella chat, ma nessuno gli dice che il lavoro è stato interrotto.
- **Soluzione:** tabella `agent_tasks` nello `studio.db` dell'account. `todo_write` resta l'interfaccia. Ciò che era `in_progress` su un server morto diventa `blocked` e interrotto, mai completato.
- **Dipendenze:** `storage/studio_db.py`, `process_lifetime`.
- **Test:** `test_ganjalf_agent_tasks.py`, anche con un processo ucciso davvero.

### 2. Elenchi mescolati tra chat e tra account — difetto
- **Implementazione:** la chiave di `_todos` era il solo `session_id`.
- **Limite:** le chat di un progetto hanno lo stesso `session_id` (`project-<id>`, `sandbox-files.ts:139`). Due chat dello stesso progetto si sovrascrivevano l'elenco, e la seconda poteva ricevere "No change". La chiave non comprendeva l'account.
- **Soluzione:** la chiave è account più chat (`thread_id`).
- **Test:** `test_two_chats_of_one_project_have_a_list_each`, `test_accounts_never_see_each_others_lists`.

### 3. Processi in background solo in memoria — implementato parzialmente
- **Implementazione:** `background_jobs.py` tiene i job in `_jobs`. Sandbox, timeout, annullamento e separazione per account c'erano già.
- **Limite:** dopo un riavvio non resta niente. Inoltre il contatore ripartiva da 1: il `bg1` scritto in un vecchio messaggio indicava un comando diverso.
- **Soluzione:** tabella `agent_jobs` con stato, codice di uscita, fine dell'output (64.000 caratteri, credenziali mascherate), pid e proprietario. I numeri non si riusano. Nessun comando salvato viene rieseguito.
- **Test:** `test_ganjalf_background_registry.py`.

### 4. `stop_all` non era chiamata — difetto
- **Prova:** `grep stop_all` trovava solo la definizione (`background_jobs.py:303`).
- **Limite:** allo spegnimento i job finivano solo perché il processo padre moriva, senza che nessuno lo registrasse.
- **Soluzione:** il `lifespan` di `main.py` li ferma e li registra come interrotti finché il database è aperto.

### 5. Un timeout dopo dell'output risultava riuscito — difetto
- **Prova:** `_ended` cercava "timed out" nei primi 300 caratteri, ma `tools._timed_out_result` lo scrive **dopo** l'output. Un job che aveva stampato qualcosa e poi era scaduto diventava "exit code 0".
- **Soluzione:** la riga si cerca dove viene scritta.
- **Test:** `test_a_timeout_after_output_is_not_reported_as_success`.

### 6. `run_agent` restituisce solo testo — implementato parzialmente
- **Implementazione:** `core/plugins/agents.py`: agenti integrati e dei plugin, conversazione propria, fino a 4 in parallelo, resoconto anche a limite raggiunto.
- **Limite:** chi lo chiama non può distinguere un lavoro finito da uno a metà. Token e chiamate non si contano.
- **Soluzione:** `AgentRecord`, riempito durante l'esecuzione. Firma e testo di `run_agent` restano quelli di prima.

### 7. Nessun supervisore — mancante
- **Limite:** `tasks` di `run_agent` avvia compiti indipendenti: niente dipendenze, nuovi tentativi o ripresa. Più agenti che scrivono insieme nella stessa cartella possono rovinarsi il lavoro a vicenda.
- **Soluzione:** `core/plugins/supervisor.py` e lo strumento `run_plan`.
- **Vincolo hardware:** gli agenti insieme non superano gli slot di llama-server (`effective_parallel_slots`). Con uno slot lavorano a turno.
- **Test:** `test_ganjalf_supervisor.py`.

### 8. Nessun revisore indipendente — mancante
- **Limite:** `work_guards.py` ricorda di provare il codice, ma nessuno controlla il risultato.
- **Soluzione:** `core/plugins/reviewer.py`. Il verdetto deve reggere alle prove: un test è superato solo se il comando del revisore è finito con codice 0.
- **Test:** `test_ganjalf_reviewer.py`.

### 9. Nessuna traccia — mancante
- **Implementazione:** `api_monitor.py` registra le richieste API in memoria, `api_usage_db.py` solo i conteggi.
- **Limite:** non si può ricostruire cosa ha fatto un agente.
- **Soluzione:** `core/inference/agent_trace.py`, agganciato a `tools.execute_tool`. Il mascheramento è quello dei log (`utils/log_redaction.py`).
- **Test:** `test_ganjalf_agent_trace.py`.

### 10. Nessun benchmark degli agenti — mancante
- **Implementazione:** `tests/studio/studiobench` misura interfaccia e API, non gli agenti.
- **Soluzione:** `core/agent_eval`.
- **Test:** `test_ganjalf_agent_eval.py` prova ogni compito con una soluzione giusta e con il progetto intatto.

### 11. Il campionamento consigliato non arrivava ai sotto-agenti — difetto
- **Prova:** `agents.py` leggeva `backend.active_model_name`, che `LlamaCppBackend` non ha: il nome era sempre `None` e `agent_sampling` usava i valori fissi. Qwen3-Coder-Next, per esempio, girava a temperatura 0,6 invece di 1,0.
- **Soluzione:** si legge `model_identifier`.
- **Test:** `test_the_loaded_models_recommended_sampling_reaches_the_sub_agent`.

### 12. Nessuna scelta del modello per ruolo — mancante
- **Soluzione:** `core/plugins/model_router.py`, solo tra i modelli già caricati in llama.cpp e solo per scelta dell'utente.
- **Conflitto con l'architettura:** caricare un modello su una sola GPU espelle quello della chat a metà turno. Per questo il router non carica e non scarica niente.

### 13. Sotto-agenti solo su llama.cpp — mancante, aperto
- **Prova:** `agents._post` parla solo con llama-server. `_plugin_agent_tool` offre `run_agent` solo con un GGUF caricato.
- **Perché è aperto:** i provider remoti passano da `studio_tool_loop.py`, con chiavi cifrate per richiesta e regole proprie su costi e strumenti. Serve un trasporto per i sotto-agenti con il consenso esplicito dell'utente per i modelli a pagamento.
- **Proposta:** far usare a `run_agent` un `ToolLoopTransport` esistente.
- **Test necessari:** nessuna richiesta remota senza scelta esplicita, chiamate a strumenti su almeno due provider, annullamento.

### 14. Sotto-agenti fuori dalla coda di ammissione — da verificare
- **Prova:** `agents._post` chiama llama-server direttamente. Le chat passano invece da `get_llama_admission_queue` (`routes/inference.py:2420`).
- **Limite possibile:** con più chat attive, i sotto-agenti non rispettano l'ordine della coda di Studio. llama-server li accoda comunque.
- **Da fare:** misurarlo con più utenti insieme prima di cambiare.

## Baseline dei test

Ambiente: Python 3.13, torch 2.10, niente GPU, niente bubblewrap (i tool girano con le protezioni software).

| Suite | Prima (`d7b24e5`) | Dopo |
|---|---|---|
| Quella del README, con le attività programmate (dopo, anche `test_desktop_auth.py`) | 581 superati, 0 falliti | 810 superati, 0 falliti |
| 287 file di test su agenti, strumenti, database, plugin e avvio, più `multi_account` | 20.972 superati, 11 falliti | 21.174 superati, 11 falliti |
| Altri 113 file su giri degli strumenti e sandbox | 67 falliti e 1 errore, tutti in 3 file | gli stessi |
| Frontend: controllo dei tipi, traduzioni, build e i test che leggono ciò che è cambiato | — | 508 superati, 0 falliti |

- I 67 fallimenti dell'ultimo gruppo sono quasi tutti `No module named pip`: il virtualenv di prova non ha pip.
- Degli 11 del secondo gruppo, 10 falliscono allo stesso modo prima e dopo. Alcuni dipendono dal proxy di rete della macchina di prova o dall'esecuzione come root. Per gli altri la causa non è stata cercata, perché il comportamento non cambia. `test_chat_load_retirement.py` è fallito solo prima.
- L'unico fallimento nuovo era l'elenco dei router in `test_desktop_auth.py`, che doveva conoscere `routes/agent_work.py`. È stato aggiornato e ora passa.
- La suite completa del backend (circa 2.480 file) non è stata eseguita qui: la esegue la CI.

## Piano seguito

M1 attività, M2 processi, M3 supervisore, M4 revisore, M5 traccia e benchmark, M6 modelli per ruolo: un commit per gruppo, ciascuno con i suoi test. Le scelte comuni:
- un solo posto per i dati: tabelle nuove nello `studio.db` esistente, senza toccare quelle vecchie (una versione precedente le ignora);
- nessuna dipendenza nuova;
- ogni scrittura su disco è facoltativa per il lavoro: se il database non risponde, agente e processi continuano dalla memoria;
- le chat temporanee non lasciano niente su disco.
