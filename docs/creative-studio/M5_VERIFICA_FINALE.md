# M5 — Verifica finale

Stato al 16/12/2026, sera. Questo documento chiude le verifiche di M5 e completa `M5_RAPPORTO.md`.

In questo documento un test o un workflow conta solo se è stato eseguito davvero. Ogni voce è marcata così:
- **verificato**: provato sul tuo PC o da un test che usa il codice reale;
- **simulato**: provato da test automatici con sostituti, cioè provider, GPU o modelli finti;
- **predisposto**: il codice c'è, ma non è stato eseguito né dal vivo né con un sostituto;
- **non verificato**.

## 1. Commit definitivi

| Commit | Contenuto |
| --- | --- |
| `e29b21c` | Generazione con impostazioni, stime, limiti di spesa, conferme, registro, strumento `creative_generate` e API |
| `dc50f96` | Lo strumento dell'agente non resta più bloccato dal proprio turno di chat. Registrato il picco di memoria GPU |
| `63c39df` | Import corretti nei generatori di voce e di immagini remote. Un errore imprevisto di un generatore ora è riportato senza 500 |
| `beb711b` | Dopo una voce locale il modello voce viene scaricato e Qwen ricaricato |
| `88bebc6` | Lo strumento dell'agente aspetta che Qwen sia davvero tornato prima di restituire il risultato |
| `f5bdc8c` | Rapporto M5 |
| `7bd72c5` | Correzione per la CI: le nuove route sono nella matrice multi-account, con un test che controlla il 403 per gli altri account |
| (questo documento) | Verifica finale |

## 2. Stato della CI

**Su `88bebc6`:**
- Riusciti: Lint, Security audit, Unsloth API, Unsloth GGUF, Unsloth UI, Windows Unsloth UI, Windows API + Update, Windows GGUF, Wheel, studiobench, Studio VAE seam guard, Workflow trigger lint, Kaggle T4 GPU.
- **Backend CI fallito in un job**, `(Python 3.13, rest)`, con 1 test fallito e 21.635 passati: `tests/multi_account/test_alice_bob_matrix.py::test_object_route_factory_completeness`. **È una regressione di M5.** Le sei nuove route di generazione legate a un progetto non erano nella matrice multi-account. Corretto in `7bd72c5`.
- Core annullato da GitHub perché è arrivato un commit più recente: su `88bebc6` non ha un risultato.

**Su `7bd72c5`, ultimo commit di codice e test:** tutti i workflow riusciti. Dettagli nella sezione 9.

## 3. Test automatici eseguiti

| Test | Risultato | Tipo |
| --- | --- | --- |
| `test_ganjalf_creative_generation.py`, rieseguito su `f5bdc8c` | **27/27 passati** | Regole e registro su codice reale. Provider, GPU e modelli simulati |
| Lo stesso file più la matrice multi-account e `test_ganjalf_creative.py`, su `7bd72c5` | **1181 passati**, 4 saltati | Verificato. Comprende il nuovo test sul 403 delle route di generazione |
| Coda GPU e progetti creativi (file che citano `gpu_coordinator` o `creative`) | **178 passati**, 5 saltati | Coda reale, GPU simulata |
| Arbitro, scambio chat/immagine, audio e progetti creativi (71 file) | **5666 passati**, 25 saltati, 2 falliti | I 2 falliti (`test_decision_serving::test_mlx_sources_are_fetched_at_their_pinned_revisions` e `test_video_routes::test_video_download_plan_of_a_gated_repo_uses_a_managed_accounts_token`) falliscono uguali sul codice prima di M5 (`c92b8a3`). **Ambientali**: qui mancano modelli scaricati e non c'è rete |
| Test che controllano tutto il codice | Passati, tranne 3 di `test_gguf_header_delta` | I 3 falliscono anche senza M5. **Ambientali**: richiedono la rete |
| Strumenti, permessi e agenti (`test_ganjalf_agent_toolset`, `test_tool_policy_*`, `test_agents_md`, `test_coding_agents`) | Passati su `e29b21c` | Verificato |

## 4. Protezioni economiche

| Protezione | Come è controllata | Stato |
| --- | --- | --- |
| Limite predefinito 0 € | Test `test_the_defaults_are_local_only_and_zero_limits`. Sul tuo PC le impostazioni lette ora: `project_usd: 0`, `month_usd: 0`, tutte le modalità "solo locale", nessun provider | **Verificato** |
| Generazioni locali a costo 0 | Sul tuo PC il registro delle spese ha **7 righe, tutte locali, tutte a costo 0** e con fonte "local". Spesa del mese: 0. Anche il test sull'immagine locale lo controlla | **Verificato** |
| Oltre il limite si chiede conferma | Test `over_the_limit...`, `local_then_remote...` e `remote_first...` | **Simulato** (provider finto) |
| Solo l'app può approvare o rifiutare | Test `settings_and_approvals_come_from_the_app_only`: con una chiave API rispondono 403 approvazione, impostazioni di progetto, impostazioni dell'account e generazione. Test `generation_routes_are_the_owners_alone`: gli altri account ricevono 403 su tutte e 9 le route. Lo strumento dell'agente non ha alcun parametro per approvare | **Verificato**, sul codice delle route |
| Conferma valida per una sola richiesta e una sola volta | Test `over_the_limit...`: una richiesta diversa viene rifiutata, il secondo uso pure, una conferma non ancora approvata non parte. Test `declined_cost...`: un costo rifiutato non viene mai speso | **Verificato** per la logica, con provider simulato |
| Agenti e chiavi API non toccano limiti né spese | Impostazioni e conferme stanno nel database di Ganjalf, non in `creative.json`. Nessuno strumento le modifica. Le route di modifica rifiutano le chiavi API (test sopra) | **Verificato** |
| Nessun costo inventato senza prezzo | Test `a_cost_ganjalf_cannot_work_out_always_asks`: senza prezzo il costo è "unknown" e si chiede sempre conferma, anche con limiti alti. La stima mostra `usd: null` con il motivo | **Verificato** per la logica |

Le tue impostazioni non sono state modificate: le ho solo lette.

## 5. Integrazione locale

| Funzione | Prove | Stato |
| --- | --- | --- |
| FLUX.2-klein-4B | 5 immagini dal vivo: 2 dall'API, 2 in parallelo, 1 dall'agente. 90,3 s a freddo, 8–10 s con il modello già nella cache del disco. Un'immagine controllata a vista | **Verificato** |
| Chatterbox multilingue con la tua voce | 2 frasi: 5,96 s di audio in 9,3 s e 4,32 s in 14,0 s. Ascoltata da te: ti somiglia | **Verificato** |
| Coda GPU di M4 | Due richieste insieme: la seconda ha aspettato 8,3 s in coda e Qwen è stato ricaricato una sola volta. L'agente non resta bloccato dal proprio turno | **Verificato** |
| Scaricamento e ripristino di Qwen | Dopo le immagini: 6,0 / 5,4 / 5,1 / 5,0 s. Dopo la voce, a correzione fatta: Qwen ricaricato | **Verificato** |
| `creative_generate` dall'agente | Terzo tentativo: generata, Qwen tornato, risposta continuata con dati corretti. Domanda successiva su un dettaglio vecchio della chat: risposta corretta | **Verificato** |
| File, metadati e costi | Sul tuo PC 7 file in `assets/generated/` (5 immagini, 2 voci), tutti con il blocco `generation` e il numero di riga del registro. Nessun file fuori da `assets/generated/` | **Verificato** |
| Originali | Controllo degli originali di QA-CREATIVE-1: `clip_a.mp4`, `logo.png` e `system.txt` intatti. Nessun originale mancante o cambiato, nessun problema in `creative.json` | **Verificato** |

Le prove lunghe non le ho ripetute: bastano i risultati già documentati e la lettura dello stato attuale.

## 6. Funzionalità remote

Configurazione mantenuta come l'hai scelta: limite 0 €, nessun provider attivo, tutte le modalità "solo locale". Non ho attivato Gemini né altri provider e non ho fatto nessuna chiamata a pagamento.

| Funzione | Stato |
| --- | --- |
| Generazione remota di immagini e voce | **Simulata.** La generazione remota reale **non è stata provata** |
| Costo registrato uguale all'addebito effettivo | **Non verificato.** Ganjalf registra il costo calcolato dal prezzo che indichi tu e dice che viene da lì. I provider non restituiscono quanto hanno addebitato. Il confronto con la fattura **non è stato fatto** |
| Ripiego in locale con provider davvero irraggiungibile | **Simulato** con un provider finto irraggiungibile. Il riconoscimento tra "irraggiungibile" e "errore del provider" è provato su errori `httpx` reali. **Non provato dal vivo** |
| Approvazione delle spese dall'interfaccia | **Predisposta** solo come API. L'interfaccia è prevista in M7 e non è stata anticipata |

Queste verifiche si potranno fare in futuro solo con la tua autorizzazione.

## 7. Limiti hardware e di piattaforma

- **RTX 4060, 8 GB:** FLUX.2-klein-4B e Qwen4-35B-A3B Q6_K_XL non stanno insieme sulla GPU. Ogni generazione scarica e ricarica Qwen, circa 5–6 s, e Qwen rielabora una parte del prompt (8192 token su 14.922 nella prova). È il limite di llama-server con i modelli ibridi, già documentato in M4.
- **Prima immagine dopo un avvio:** circa 90 s, per leggere FLUX dal disco.
- **Chatterbox multilingue** parla solo clonando una voce: serve una voce salvata.
- **Windows, Docker e WSL:** non provati. Le prove Windows restano da fare.
- **Misura della memoria GPU:** solo con `nvidia-smi` (NVIDIA). Senza misura la coda fa girare un lavoro alla volta, come in M4.

## 8. Problemi residui

1. Interfaccia per impostazioni e conferme: in M7. Per ora con limiti a 0 € e nessun provider non viene mai chiesta una conferma.
2. Video e musica non sono nello strumento `creative_generate`. Le impostazioni li prevedono già.
3. Generazioni locali in fila: ognuna ricarica il proprio modello, perché il modello non resta caricato tra una e l'altra. È più lento ma corretto. Ottimizzazione possibile in futuro.
4. Caduta intermittente di un processo di test nella CI (`test_orchestrator_unload_cancel.py`): già presente prima di M5, da indagare a parte (sezione 9).
5. Il tempo registrato per l'agente comprende l'attesa del ritorno di Qwen. Il picco di memoria è quello dell'intera scheda.

## 9. CI finale su `7bd72c5`

| Workflow | Risultato |
| --- | --- |
| Backend CI | **Riuscito al 3° tentativo**. Il job `(Python 3.13, rest)`, dove su `88bebc6` c'era la regressione di M5, è riuscito già al 1° tentativo |
| Core | Riuscito |
| Lint CI, Security audit, Wheel CI, Windows Unsloth API + Update CI, Workflow trigger lint, Clean machine install, Interrupted install recovery | Riusciti |
| Unsloth UI CI, Windows Unsloth UI CI | Non avviati su `7bd72c5`, che cambia solo i test del backend. **Riusciti su `88bebc6`**, che contiene tutto il codice di M5 |

**I primi due tentativi del Backend sono falliti.** In entrambi è caduto il job `(Python 3.13, m-r)`: un processo di test (worker `xdist`) si è chiuso all'improvviso mentre eseguiva `tests/test_orchestrator_unload_cancel.py`. Gli altri test di quel job, 23.335, sono passati. La causa non è stata trovata, e non la considero una regressione di M5 per questi motivi:
- il test che stava girando cambia ogni volta, ed è un test che legge solo il codice sorgente: non può far cadere il processo da solo;
- quel file non usa il codice di M5 e M5 non lo ha cambiato. `7bd72c5` cambia solo due file di test;
- lo stesso tipo di caduta, nello stesso file, c'era già su `c92b8a3`, prima di M5, ed era passata rilanciando;
- qui il file passa intero (121/121). Ho anche eseguito due volte insieme i file che terminano processi e il gruppo `orchestrator`, e la caduta non si è ripetuta. I 4 test di `test_orphaned_children` che falliscono in quell'esecuzione falliscono uguali sul codice prima di M5, solo in questo ambiente.

**Problema residuo:** il job `(Python 3.13, m-r)` della CI ogni tanto cade in `test_orchestrator_unload_cancel.py`, e dopo M4 è successo più spesso: 1 volta su `c92b8a3`, 2 su `7bd72c5`. La causa va indagata a parte. M5 non la tocca e non l'ho cambiata.

## 10. Conclusione

M5 è **stabile nell'ambito provato**:
- generazione locale di immagini con FLUX.2-klein-4B e di voce con Chatterbox, dall'app e dall'agente;
- coordinamento con la coda GPU di M4, con Qwen scaricato e ricaricato;
- registrazione di file, metadati e costi;
- protezioni economiche con limiti a 0 € e nessun provider.

**Non è completa secondo il piano**, che chiede anche una prova con un provider remoto compatibile. Generazione remota, corrispondenza tra costo e addebito e ripiego in locale senza rete sono provati solo con sostituti. Si potranno provare solo con la tua autorizzazione.

M6 non è iniziata.
