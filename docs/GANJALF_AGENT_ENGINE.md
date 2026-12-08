# Il motore per agenti

Come funzionano attività, processi, piani, revisione, traccia, benchmark e modelli per ruolo. L'analisi da cui è nato è in [`GANJALF_ENGINE_AUDIT.md`](GANJALF_ENGINE_AUDIT.md).

```
chat ─► giro degli strumenti ─► tools.execute_tool ──────────► traccia
                                  ├── todo_write ────────────► attività
                                  ├── terminal in background ► processi
                                  ├── run_agent ─► un sotto-agente
                                  └── run_plan ──► supervisore ─► sotto-agenti ─► revisore
                                                                 └► model_router: quale modello
```

Tutto sta nello `studio.db` dell'account (`storage/agent_work_db.py`). Le tabelle si creano da sole al primo avvio. Cancellare una chat o un progetto cancella anche i suoi dati.

## Nell'interfaccia

| Dove | Cosa |
|---|---|
| **Lavori** nella barra laterale (`/agent-work`) | piani con linea del tempo, compiti, dipendenze, tentativi e revisioni; esecuzioni; processi in background. La voce gira mentre un piano lavora e ha un punto se c'è del lavoro interrotto |
| Scheda del piano in chat | lo stesso piano, dal vivo, al posto della chiamata a `run_plan` |
| Avviso sopra la casella della chat | il lavoro interrotto, con *Verifica e riprendi*, *Era già fatta* (solo per le attività) e *Abbandona*. Nella pagina c'è lo stesso avviso, che porta alla chat |
| Impostazioni → Chat → **Modelli per ruolo** | il modello di ogni ruolo e quale lavora adesso |

Tutto viene dalle rotte `/api/agent-work`: la pagina non calcola risultati suoi. Si aggiorna rileggendo, ogni 2 secondi mentre qualcosa lavora.

*Verifica e riprendi* prepara il messaggio nella chat del lavoro e non lo invia: il lavoro riparte quando lo manda l'utente. Nessun comando salvato viene rieseguito.

## Attività

Il modello usa `todo_write` come prima, con due stati in più: `blocked` e `cancelled`. Ogni voce ha un id che resta lo stesso anche se il modello la riscrive o la sposta.

Dopo un riavvio:
- la voce in corso diventa `blocked` e "interrotta", mai completata;
- alla richiesta successiva il modello legge che il lavoro si è interrotto, che deve controllare cosa c'è già e che non deve ripetere alla cieca comandi con effetti esterni;
- l'utente può decidere, dalla chat o dalla pagina: riprendere, annullare o considerarla fatta. Anche se sceglie di riprendere, l'agente riceve l'istruzione di controllare prima cosa c'è già.

## Processi in background

`terminal_output` e `terminal_kill` funzionano come prima. In più ogni processo ha una scheda salvata con stato (`queued`, `running`, `completed`, `failed`, `cancelled`, `interrupted`, `timed_out`), codice di uscita e fine dell'output. Dopo un riavvio un processo del server precedente risulta `interrupted`: si può ancora leggere, ma non viene mai riavviato da solo.

## Piani: `run_plan`

Per un lavoro in più parti il modello chiama `run_plan` con un obiettivo. Può elencare i compiti o lasciare che sia una chiamata al modello a dividerlo. Ogni compito ha id, agente, testo e, se serve, `depends_on` e `files`.

- **Ordine:** un compito parte quando sono finiti quelli da cui dipende, e riceve i loro resoconti.
- **In parallelo:** non più agenti degli slot di llama-server, e con uno slot si lavora a turno. Gli agenti che possono scrivere vanno uno alla volta, salvo che dichiarino file diversi in `files`.
- **Nuovi tentativi:** due per compito. Un agente di un plugin che non ce la fa passa l'ultimo tentativo a `general-purpose`. Un compito in sola lettura non passa mai a un agente che può scrivere. Due fallimenti uguali chiudono i tentativi.
- **Risposte lunghe:** un turno di un agente può arrivare a un quarto del contesto, tra 4.096 e 16.384 token, ragionamento compreso. Se una chiamata viene tagliata dal limite non viene eseguita, e l'agente sa che deve scrivere il file a parti.
- **Errori del server del modello:** la stessa richiesta viene ripetuta due volte prima di considerare fallito il tentativo, così il lavoro già fatto dall'agente non si perde.
- **Limite di passaggi:** un agente che lavora ne ha 50 (40 minuti), uno in sola lettura 25 (20 minuti). Se arriva al limite ma dichiara di aver finito, il compito è completato e non si rifà.
- **Fine:** un resoconto unico, che dice quali compiti non sono stati completati.
- **Ripresa:** un piano fermato o interrotto riparte con `resume` dai compiti non finiti. Passando in `tasks` un compito non finito con lo stesso id se ne cambia il testo, non l'agente. Il piano è salvato da quando comincia a dividere l'obiettivo, quindi si riprende anche se si ferma lì. Se la divisione fallisce non resta niente.
- **Permessi:** approvare `run_plan` approva il lavoro dei suoi agenti, come per `run_agent`. Solo un piano fatto tutto di `explore` parte senza chiedere.

## Revisione

Con `review: true`, a compiti finiti, un agente separato controlla il risultato. Non legge il resoconto di chi ha sviluppato: riceve la richiesta, i file cambiati sul disco e il diff di git, poi legge il codice ed esegue i test.

| Verdetto | Quando |
|---|---|
| `APPROVED` | nessun problema e, se è cambiato del codice, almeno un test finito con codice 0 |
| `APPROVED_WITH_WARNINGS` | problemi lievi, test mancanti, o nessun test eseguito con successo |
| `REJECTED` | un test fallisce, un problema è grave (`critical`, `high`) o un requisito non è soddisfatto, anche se il modello ha scritto "approvato" |

`pytest | tail` o `pytest || true` non dimostrano niente, perché nascondono il codice di uscita. `pytest; echo "EXIT=$?"` invece vale, perché lo mostra. Se il verdetto non si legge, il lavoro risulta "non revisionato" e il piano non è completato.

Un risultato respinto viene corretto e revisionato di nuovo, al massimo due volte. Se la revisione ritrova gli stessi problemi, ci si ferma prima. Se il revisore ha lasciato o cambiato dei file nel progetto, il verdetto lo dice.

Ogni revisione è salvata nel piano da quando comincia: file controllati, modello, verdetto, problemi, test eseguiti e l'eventuale compito di correzione. Se il server si ferma a metà, risulta fermata e il lavoro non revisionato.

**Attenzione:** un test che falliva già prima del lavoro fa respingere lo stesso il risultato.

## Traccia

Ogni turno di chat che usa strumenti e ogni piano ha una traccia: richiesta, pianificazione, assegnazione, modello usato, chiamate agli strumenti con argomenti ed esito, nuovi tentativi, revisione, fine. Le credenziali sono mascherate. Testo e ragionamento del modello non vengono salvati. Restano le ultime 200 tracce per account.

I token si contano per i sotto-agenti, non per il turno della chat principale.

## Benchmark

Dieci compiti, uno per categoria, controllati eseguendo codice che l'agente non ha visto. Girano con agenti, strumenti e sandbox veri.

```bash
cd studio/backend
python -m core.agent_eval list
python -m core.agent_eval run --server http://127.0.0.1:8080 --model qwen3-coder-next
python -m core.agent_eval run --server http://127.0.0.1:8080 --model qwen3-coder-next --category bug-fix --repeats 3
python -m core.agent_eval compare
```

`--server` è un llama-server già acceso. Se vuole una chiave, va in `GANJALF_EVAL_API_KEY`. Per il modello caricato in Studio si usa `POST /api/agent-work/evals`, che parte come processo in background.

Il confronto conta solo i compiti che tutti i modelli hanno svolto. Se il modello non risponde, non viene salvato nessun risultato. Un compito per categoria dà un'indicazione, non una statistica: per confrontare due modelli vicini serve `--repeats`.

**Non c'è ancora nessun risultato:** i compiti sono stati provati con soluzioni scritte a mano, non con un modello.

## Modelli per ruolo

Con più modelli caricati in llama.cpp si può dare a ciascun ruolo il suo: `planner` (divide l'obiettivo), `coder`, `researcher` (agenti in sola lettura), `reviewer`.

Senza una scelta lavora il modello della chat. Lo stesso accade se quello scelto non è caricato, non sa usare gli strumenti o ha meno di 8.192 token di contesto, e la traccia dice perché. Non vengono mai caricati modelli, né usati provider remoti.

## API

Tutte sotto `/api/agent-work`, sui dati dell'account che chiama.

| Rotta | Cosa |
|---|---|
| `GET /overview` | piani in corso e quanto lavoro interrotto aspetta una decisione |
| `GET /tasks` | attività; filtri `thread_id`, `project_id`, `unfinished`, `interrupted` |
| `POST /tasks/{id}/decide` | `{"decision": "resume" \| "cancel" \| "complete"}` su un'attività interrotta |
| `GET /jobs`, `GET /jobs/{id}` | processi in background, il secondo con l'output |
| `GET /runs`, `GET /runs/{id}` | piani, il secondo con compiti, tentativi e revisioni |
| `POST /runs/{id}/close` | abbandona un piano interrotto, che risulta annullato |
| `GET /traces`, `GET /traces/{id}` | tracce, il secondo con gli eventi |
| `GET /evals`, `POST /evals` | risultati del benchmark; avvio sul modello caricato (solo il proprietario, dall'app) |
| `GET /model-roles`, `PUT /model-roles` | modelli per ruolo, quelli caricati e perché uno scelto non lavora |

## Variabili d'ambiente

| Variabile | Predefinito | Cosa fa |
|---|---|---|
| `GANJALF_AGENT_PERSISTENCE` | acceso | `0`: attività, processi, piani e tracce restano solo in memoria |
| `GANJALF_AGENT_TRACE` | acceso | `0`: nessuna traccia |
| `GANJALF_SUPERVISOR` | acceso | `0`: `run_plan` non viene offerto |
| `GANJALF_SUPERVISOR_MIN_CONTEXT` | 32768 | contesto minimo del modello per offrire `run_plan` |
| `GANJALF_SUPERVISOR_PARALLEL` | 4 | tetto agli agenti insieme; può solo abbassare il limite degli slot |
| `GANJALF_SUPERVISOR_ATTEMPTS` | 2 | tentativi per compito, il primo compreso (1-4) |
| `GANJALF_SUPERVISOR_MAX_SECONDS` | 10800 | durata massima di un piano |
| `GANJALF_REVIEW_CYCLES` | 2 | correzioni e nuove revisioni dopo un rifiuto (0-5) |
| `GANJALF_EVAL_API_KEY` | — | chiave del server per il benchmark da riga di comando |

## Limiti noti

- **Testi in inglese:** resoconti, errori e osservazioni del revisore li scrivono il modello e il motore. L'interfaccia li mostra come sono.
- **Un piano in corso si ferma dalla chat**, non dalla pagina.
- **Solo modelli GGUF in llama.cpp** per sotto-agenti e piani, come già per `run_agent`.
- **Il diff della revisione è contro l'ultimo commit:** comprende modifiche non ancora salvate in git prima del piano. L'elenco dei file cambiati, invece, è solo del piano. Riprendendo un piano con `resume` quell'elenco manca.
- **Due container sulla stessa cartella dati** non si vedono i processi a vicenda: all'avvio il secondo segna come interrotto il lavoro del primo.
