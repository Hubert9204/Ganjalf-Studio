# Evoluzione del motore per agenti

Audit fatto il 9 dicembre 2026 su `main` (`5475c4a`), leggendo il codice. La guida all'uso resta [`GANJALF_AGENT_ENGINE.md`](GANJALF_AGENT_ENGINE.md); l'audit della prima versione è in [`GANJALF_ENGINE_AUDIT.md`](GANJALF_ENGINE_AUDIT.md). I percorsi partono da `studio/backend`.

## Cosa c'è già e funziona (non si rifà)

| Area | Dove | Verificato con |
|---|---|---|
| Piani con dipendenze, tentativi, ripresa, tempi | `core/plugins/supervisor.py` | test con processi uccisi davvero; prove dell'utente con Qwen4-35B-A3B |
| Revisore separato, verdetto tenuto alle prove | `core/plugins/reviewer.py` | test con git e pytest veri |
| Attività, processi, piani, tracce su disco | `storage/agent_work_db.py` | test di riavvio |
| Versioni dei file per messaggio della chat | `core/inference/file_history.py` | test esistenti; usato solo da *Torna indietro* |
| Modelli locali per ruolo | `core/plugins/model_router.py` | test; due modelli insieme mai provati su GPU |
| Note di progetto e memoria dell'utente | `project_memory.py`, `core/chat_memory.py` | test |
| Pagine aperte in un browser vero | `core/inference/page_check.py` | test con Chromium |
| Server MCP, skill, plugin, hook nella chat | `mcp_client.py`, `skills.py`, `core/plugins/` | test |

## Matrice

Stato: **A** assente, **I** incompleta, **N** implementata ma non verificata con un modello vero, **V** implementata e verificata.

| # | Funzionalità | Stato | Problema rilevato | Intervento | File | Dipende da | È completa quando | Test |
|---|---|---|---|---|---|---|---|---|
| 1.1 | Test prima e dopo | A | un test già rotto fa respingere un lavoro valido | i test del progetto si eseguono prima e dopo; si confrontano i singoli test falliti | `project_checks.py`, `supervisor.py` | — | un fallimento vecchio non respinge, uno nuovo sì | pytest, unittest e node veri |
| 1.2 | Esiti del revisore | I | tre verdetti; non distingue "da correggere" e "non verificabile" | cinque esiti, aspetti controllati, requisiti non verificati | `reviewer.py` | 1.1 | ogni esito ha un caso che lo produce e un motivo | tabella di casi |
| 1.3 | File di un piano | I | l'elenco si perde con la ripresa; il diff è contro l'ultimo commit; non si sa chi ha cambiato cosa | stato iniziale salvato nella cronologia dei file, modifiche per attività, diff del solo piano | `file_history.py` | — | dopo riavvio e ripresa elenco e diff sono completi, anche senza git | riavvio vero |
| 1.4 | File fuori ambito e conflitti | I | `files` è solo una richiesta al modello | `edit_file` rifiuta i file di altri; ciò che fanno i comandi si rileva e si segnala | `work_scope.py`, `tools.py` | 1.3 | una modifica non autorizzata non passa in silenzio | due agenti insieme |
| 1.5 | "Fatto" dimostrato | I | vale la parola dell'agente | per ogni attività: dichiarata, eseguita, verificata; senza effetti non è finita | `supervisor.py` | 1.1, 1.3 | un "fatto" senza modifiche né prove viene ritentato | caso apposta |
| 2.1 | Risorse | I | l'interfaccia le mostra, il supervisore guarda solo gli slot | lettura unica di RAM, VRAM, CPU, slot e agenti, usata per decidere | `resources.py` | — | con poca memoria gli agenti calano o aspettano | valori forzati e veri |
| 2.2 | Piano che si adatta | A | un'attività fallita blocca tutto ciò che ne dipende | il pianificatore rivede solo la parte non fatta, al massimo due volte | `supervisor.py` | 1.5 | il lavoro finito resta e il resto riparte | guasto recuperabile |
| 2.3 | Stalli e domande | I | un agente in ciclo finisce solo al limite dei giri | ciclo e inattività interrotti prima; `RESULT: question` porta la domanda all'utente | `agents.py`, `supervisor.py` | — | nessuna ripetizione senza limite | ciclo e silenzio |
| 2.4 | Provider esterni nei ruoli | A | i sotto-agenti parlano solo con llama-server | un ruolo può usare una connessione salvata, solo per scelta esplicita e mai come ripiego | `model_router.py`, `agents.py` | — | funziona senza provider; nessuna chiamata remota non scelta | server compatibile vero |
| 3.1 | Memoria verificata | I | note libere, senza stato né provenienza | voci di progetto con tipo, stato e prova; recupero per attività e ruolo | `agent_memory.py` | 1.5 | un'ipotesi non diventa certezza da sola; niente doppioni | sì |
| 3.2 | Traccia utilizzabile | I | niente filtri né rapporto | filtri, linea del tempo parallela, esportazione | `agent-work/` | 1.x | si ricostruisce un piano dall'esportazione | sì |
| 4.1 | Benchmark | N | un compito per categoria, configurazione non salvata, nessuna pagina | più compiti, parametri salvati, pagina dei risultati | `core/agent_eval/` | 1.x | ogni compito ha soluzione giusta e sbagliata | sì; con un modello vero solo l'utente |
| 4.2 | Verifica visiva | I | i sotto-agenti non hanno `check_page`; la pagina si apre ma non si usa | clic, campi e attese; il revisore dice quali verifiche ha fatto davvero | `page_check.py`, `reviewer.py` | 1.2 | aprire una pagina non vale come averla provata | Chromium vero |
| 5.1 | Ripristino di un piano | A | si torna indietro per messaggio, non per piano o file | ripristino di un file, un'attività o tutto; le modifiche dell'utente restano | `file_history.py` | 1.3 | una modifica dell'utente non si perde mai | sì |
| 5.2 | Progetti grandi | I | il pianificatore non vede il progetto | mappa breve del progetto per pianificatore ed esploratore | `project_outline.py` | — | la mappa sta in un limite fisso | repository grande |
| 6.1 | Strumenti per attività | I | strumenti fissi per agente, niente MCP | `tools` nel piano, strumenti MCP solo se assegnati | `agents.py`, `supervisor.py` | — | un ricercatore non scrive, un MCP spento si vede prima | sì |
| 6.2 | Skill scritte dal modello | I | valide appena scritte | controllo prima di renderle disponibili da sole | `skills.py` | — | una skill non provata non si carica da sola | sì |
| 7.1 | Lavori multimediali | A | nessuna base | progetto condiviso, montaggio e controlli con FFmpeg; nient'altro che non funzioni | `core/media/` | 1.4, 6.1 | un file esportato è controllato, non solo creato | FFmpeg vero |
| 8.1 | Debito tecnico | I | parti di `routes/inference.py` eseguite nel suo spazio dei nomi; eccezioni ignorate | solo dove tocca affidabilità | vari | tutto | i test esistenti passano | CI |

## Ordine

Quello chiesto, con una variazione: la base del ripristino (5.1) si costruisce nella prima fase, perché il revisore ha bisogno dello stesso stato iniziale dei file.

## Cosa non si può verificare da qui

Su questa macchina non ci sono GPU né modelli, e i siti da cui scaricarli non sono raggiungibili. Agenti, strumenti, sandbox, browser e FFmpeg sono veri; le risposte del modello nei test sono scritte a mano. Nessun risultato del benchmark può essere prodotto qui.
