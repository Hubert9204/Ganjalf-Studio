# Il motore per agenti

Come funzionano attività, processi, piani, revisione, traccia, benchmark e modelli per ruolo. L'analisi da cui è nato è in [`GANJALF_ENGINE_AUDIT.md`](GANJALF_ENGINE_AUDIT.md), l'evoluzione di dicembre 2026 in [`GANJALF_ENGINE_V2.md`](GANJALF_ENGINE_V2.md).

```
chat ─► giro degli strumenti ─► tools.execute_tool ──────────► traccia
                                  ├── todo_write ────────────► attività
                                  ├── terminal in background ► processi
                                  ├── run_agent ─► un sotto-agente
                                  └── run_plan ──► supervisore ─► sotto-agenti ─► test ─► revisore
                                                    │              └► model_router: quale modello
                                                    ├► resources: quanti agenti insieme
                                                    ├► plan_files: file prima, dopo e di chi
                                                    └► project_facts: cosa si sa del progetto
```

Tutto sta nello `studio.db` dell'account (`storage/agent_work_db.py`). Le tabelle si creano da sole al primo avvio. Cancellare una chat o un progetto cancella anche i suoi dati.

## Nell'interfaccia

| Dove | Cosa |
|---|---|
| **Lavori** nella barra laterale (`/agent-work`) | piani con linea del tempo, compiti, dipendenze, tentativi, revisioni, verifica, file cambiati e ripristino; risorse del computer e agenti al lavoro; esecuzioni con filtri; processi in background; memoria del progetto; benchmark. La voce gira mentre un piano lavora e ha un punto se c'è del lavoro interrotto |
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
- **In parallelo:** non più agenti degli slot di llama-server, contando anche quelli di altri piani, e con uno slot si lavora a turno. Con poca RAM libera ne partono meno; con meno di 0,75 GB il piano aspetta, e dopo 10 minuti si ferma dicendo perché (vedi *Risorse*). Gli agenti che possono scrivere vanno uno alla volta, salvo che dichiarino file diversi in `files`.
- **Nuovi tentativi:** due per compito. Un agente di un plugin che non ce la fa passa l'ultimo tentativo a `general-purpose`; gli agenti di serie (`explore`, `reviewer`) ritentano da sé. Il pianificatore non assegna compiti al `reviewer`: la revisione del piano è già prevista. Un compito in sola lettura non passa mai a un agente che può scrivere. Due fallimenti uguali chiudono i tentativi.
- **Risposte lunghe:** un turno di un agente può arrivare a un quarto del contesto, tra 4.096 e 16.384 token, ragionamento compreso. Se una chiamata viene tagliata dal limite non viene eseguita, e l'agente sa che deve scrivere il file a parti.
- **Errori del server del modello:** la stessa richiesta viene ripetuta due volte prima di considerare fallito il tentativo, così il lavoro già fatto dall'agente non si perde.
- **Limite di passaggi:** un agente che lavora ne ha 50 (40 minuti), uno in sola lettura 25 (20 minuti). Se arriva al limite ma dichiara di aver finito, il compito è completato e non si rifà.
- **Un'altra strada:** se un compito non si può fare, il pianificatore divide di nuovo solo quello che manca, una volta. Ciò che è finito resta. I compiti sostituiti si vedono ancora, ma non contano. Un piano in sola lettura non può ricevere compiti che scrivono.
- **Agente che gira a vuoto:** alla quarta risposta identica alla stessa chiamata riceve un avviso; dopo quattro ripetizioni di fila e cinque in tutto deve chiudere con il resoconto.
- **Domanda all'utente:** un agente che dovrebbe indovinare chiude con `RESULT: question`. Il piano si ferma, la domanda compare in chat e in *Lavori*, e riparte con la risposta (`resume` e `answer`). La risposta entra nella memoria del progetto come decisione confermata dall'utente.
- **"Fatto" non basta:** un compito che si dichiara finito senza aver usato strumenti, o senza toccare i file che gli erano stati dati, viene ritentato. Ogni tentativo dice se c'è solo la parola dell'agente, se ha fatto qualcosa o se un suo test è passato.
- **Fine:** un resoconto unico, che dice quali compiti non sono stati completati.
- **Ripresa:** un piano fermato o interrotto riparte con `resume` dai compiti non finiti. Passando in `tasks` un compito non finito con lo stesso id se ne cambia il testo, non l'agente. Il piano è salvato da quando comincia a dividere l'obiettivo, quindi si riprende anche se si ferma lì. Se la divisione fallisce non resta niente.
- **Permessi:** approvare `run_plan` approva il lavoro dei suoi agenti, come per `run_agent`. Solo un piano fatto tutto di `explore` parte senza chiedere.

## Finito e verificato

Sono due cose diverse, e il piano le dice separate. Prima di un piano che scrive, il motore esegue i test del progetto (pytest, unittest, `npm test`, `cargo test`, `go test`, `make test`, oppure i comandi in `.ganjalf/checks.txt`), e li rifà alla fine, confrontando i singoli test:

| Stato | Quando |
|---|---|
| **Verificato** | i test girano e il lavoro non ne ha rotto nessuno, oppure il revisore ha usato davvero il risultato (browser, richiesta al programma) |
| **Non verificato** | finito, ma non c'è niente che si possa eseguire per dimostrarlo |
| **Non regge** | il lavoro ha rotto dei test, o la revisione lo ha respinto: il piano risulta non riuscito |

Un test che falliva già prima non conta contro il lavoro, e viene detto. Un test che fallisce solo a volte viene ripetuto prima di accusare il lavoro. Senza revisione, i test rotti danno luogo a un solo compito di riparazione.

## File di un piano

Lo stato dei file prima del piano è conservato (gli ultimi 40 piani), anche attraverso un riavvio e anche senza git. Da lì vengono l'elenco delle modifiche con il compito che le ha fatte, il diff del solo piano e il ripristino:

- di un file, di un compito o di tutto, dalla pagina del piano o da `POST /runs/{id}/restore`;
- prima mostra che cosa cambierebbe; un file che qualcun altro ha modificato dopo resta com'è, salvo conferma esplicita;
- si può annullare.

Se un compito dichiara i suoi `files`, `edit_file` rifiuta sempre quelli su cui sta lavorando un altro agente e, una prima volta, gli altri fuori dai suoi. Le modifiche fatte da un comando non si possono impedire allo stesso modo: si rilevano e si segnalano.

## Revisione

Con `review: true`, a compiti finiti, un agente separato controlla il risultato. Non legge il resoconto di chi ha sviluppato: riceve la richiesta, i file cambiati dal piano con il loro diff e i test prima e dopo, poi legge il codice ed esegue i test. Se il progetto ha pagine, può usarle in un browser.

| Verdetto | Quando |
|---|---|
| `APPROVED` | nessun problema e, se è cambiato del codice, almeno un test finito con codice 0 |
| `APPROVED_WITH_WARNINGS` | problemi lievi, test mancanti, requisiti non verificati, test che fallivano già prima |
| `UNVERIFIABLE` | non si è potuto eseguire niente che dimostri che funziona |
| `CHANGES_REQUESTED` | il lavoro ha rotto un test, un problema è grave (`critical`, `high`) o un requisito non è soddisfatto, anche se il modello ha scritto "approvato" |
| `REJECTED` | non è quello che era stato chiesto, o fa danni |

Il verdetto elenca come il lavoro è stato verificato: test, richiesta al programma, pagina **usata** nel browser, pagina **solo aperta**, file multimediale. Aprire una pagina non conta come prova; conta averla usata (`steps` di `check_page`) e aver trovato ciò che ci si aspettava.

`pytest | tail` o `pytest || true` non dimostrano niente, perché nascondono il codice di uscita. `pytest; echo "EXIT=$?"` invece vale, perché lo mostra. Se il verdetto non si legge, il lavoro risulta "non revisionato" e il piano non è completato.

Un risultato respinto viene corretto e revisionato di nuovo, al massimo due volte. Se la revisione ritrova gli stessi problemi, o se la correzione non ha cambiato nessun file, ci si ferma prima. La revisione successiva riceve i requisiti che la precedente ha trovato non soddisfatti e deve dire, per ciascuno, se ora lo sono. Un requisito che non si può soddisfare per un motivo esterno al lavoro (dati, servizio, pacchetto o permesso che non ci sono) non rimanda il lavoro alla correzione: resta segnato in tutte le revisioni successive e il piano risulta finito ma **non verificato**, con quel motivo per primo. Le copie che il revisore crea con `mktemp -d` in `unsloth-tmp/` vengono tolte alla fine della revisione; se ha lasciato o cambiato altri file nel progetto, il verdetto lo dice. Un comando del revisore il cui codice di uscita è di un altro comando (`pytest | tail`, `...; grep -c x`) non conta né come test passato né come fallito.

Ogni revisione è salvata nel piano da quando comincia: file controllati, modello, verdetto, problemi, test eseguiti e l'eventuale compito di correzione. Se il server si ferma a metà, risulta fermata e il lavoro non revisionato.

## Risorse

`core/plugins/resources.py` legge RAM, CPU, GPU, modelli caricati con slot e coda, e gli agenti al lavoro con la loro ultima azione. La stessa lettura decide quanti agenti partono, va al pianificatore e si vede in *Lavori*. Non carica e non scarica modelli: su una GPU sola toglierebbe quello della chat.

## Memoria del progetto

Accanto a `MEMORY.md`, che resta l'insieme di appunti liberi della chat, ogni progetto ha voci con tipo, provenienza e grado di certezza:

| Stato | Chi lo dà |
|---|---|
| confermato | l'utente, o un test che prima falliva e ora passa |
| trovato più volte | due piani diversi sono arrivati alla stessa cosa |
| ha funzionato una volta | la strada riuscita dopo che un'altra non aveva funzionato |
| non verificato | l'ha detto un agente (`LEARNED …` nel resoconto) |
| sostituito | superato; resta visibile e non viene più detto a nessuno |

Il modello non può alzare il grado di una voce. Una soluzione nasce da sola quando il piano ripara un test, con problema, procedura, verifica e file. Ogni agente riceve al massimo 8 voci, scelte per parole e file in comune con il suo compito e per il suo ruolo; preferenze e decisioni confermate vanno a tutti. La chat principale vede solo quelle confermate. Si vedono e si correggono in *Lavori → Memoria del progetto*. `GANJALF_AUTO_MEMORY=0` spegne anche questa.

## Strumenti di un agente

- Un agente ha i suoi strumenti e nient'altro. `check_page` si aggiunge a chi costruisce e a chi controlla, solo se il progetto ha pagine e Chromium è installato; gli strumenti per i filmati solo se il lavoro riguarda quelli.
- Gli strumenti MCP si prestano per nome (`tools` nel compito o in `run_agent`). Che ci siano si controlla prima di partire: se un server è spento, il piano non comincia e dice quale manca.
- Con uno strumento MCP un agente può solo leggere. Una chiamata che in chat chiederebbe conferma viene rifiutata, e l'agente la lascia scritta nel resoconto.
- Pianificatore ed esploratore ricevono una mappa del progetto (linguaggi, cartelle, file da cui partire, test) di lunghezza fissa, anche per progetti di migliaia di file.

## Filmati e audio

Base della parte creativa, in `core/media/`. Con FFmpeg installato e una richiesta che riguarda filmati o suoni, la chat e gli agenti hanno:

- `edit_media`: un progetto in un file JSON (clip, immagini, audio sotto, titoli, dissolvenza, dimensione) che diventa un file `.mp4`, `.mov`, `.mkv`, `.webm`, `.wav`, `.flac`, `.mp3` o `.ogg`. Ogni esportazione è una versione, a cui si può tornare;
- `check_media`: legge un file fino alla fine e dice durata, dimensione, codec, se è nero o muto.

Il file esportato sostituisce il precedente solo se si decodifica per intero ed è lungo, grande e sonoro come dice il progetto. Non c'è ancora un editor nell'interfaccia.

## Traccia

Ogni turno di chat che usa strumenti e ogni piano ha una traccia: richiesta, pianificazione, assegnazione, modello usato, chiamate agli strumenti con argomenti ed esito, nuovi tentativi, revisione, fine. Le credenziali sono mascherate. Testo e ragionamento del modello non vengono salvati. Restano le ultime 200 tracce per account.

In *Lavori → Esecuzioni* si filtra per progetto, modello e stato; dentro un'esecuzione per agente, strumento e soli problemi. Dalla pagina di un piano si scarica tutto (compiti, tentativi, file, test, revisioni, eventi) in Markdown o JSON, con le credenziali mascherate.

I token si contano per i sotto-agenti, non per il turno della chat principale.

## Benchmark

Diciassette compiti in 14 categorie e 5 livelli di difficoltà, controllati eseguendo codice che l'agente non ha visto, usando la pagina in un browser o cercando un fatto nel resoconto. Girano con agenti, strumenti e sandbox veri. Di ogni misura si salvano contesto, slot, quantizzazione, campionamento e macchina. Un compito che questa macchina non può eseguire (per esempio senza browser) risulta *non eseguito*, mai fallito o superato. I risultati si vedono e si avviano anche da *Lavori → Benchmark*.

```bash
cd studio/backend
python -m core.agent_eval list
python -m core.agent_eval run --server http://127.0.0.1:8080 --model qwen3-coder-next
python -m core.agent_eval run --server http://127.0.0.1:8080 --model qwen3-coder-next --category bug-fix --repeats 3
python -m core.agent_eval compare
```

`--server` è un llama-server già acceso. Se vuole una chiave, va in `GANJALF_EVAL_API_KEY`. Per il modello caricato in Studio si usa `POST /api/agent-work/evals`, che parte come processo in background.

Il confronto conta solo i compiti che tutti i modelli hanno svolto. Se il modello non risponde, non viene salvato nessun risultato. Pochi compiti per categoria danno un'indicazione, non una statistica: per confrontare due modelli vicini serve `--repeats`.

I compiti sono stati provati con soluzioni scritte a mano e, il 10 dicembre 2026, due di essi con Qwen4-35B-A3B su una RTX 4060 (entrambi superati): un'indicazione, non una misura.

## Modelli per ruolo

Con più modelli caricati in llama.cpp si può dare a ciascun ruolo il suo: `planner` (divide l'obiettivo), `coder`, `researcher` (agenti in sola lettura), `reviewer`.

Senza una scelta lavora il modello della chat. Lo stesso accade se quello scelto non è caricato, non sa usare gli strumenti o ha meno di 8.192 token di contesto, e la traccia dice perché. Non vengono mai caricati modelli.

Un ruolo si può dare anche a un modello di una connessione salvata (un altro computer, o un provider), purché parli l'API di OpenAI. Succede solo se l'utente lo sceglie per quel ruolo, e l'interfaccia avverte che compito e file escono dal computer e che il provider può farli pagare. Una connessione non è mai un ripiego: se manca, lavora il modello della chat. Con una connessione in tutti e quattro i ruoli gli agenti lavorano anche senza un modello locale caricato. Accanto a ogni ruolo si vede come è andato finora quel modello nei piani.

## API

Tutte sotto `/api/agent-work`, sui dati dell'account che chiama.

| Rotta | Cosa |
|---|---|
| `GET /overview` | piani in corso e quanto lavoro interrotto aspetta una decisione |
| `GET /tasks` | attività; filtri `thread_id`, `project_id`, `unfinished`, `interrupted` |
| `POST /tasks/{id}/decide` | `{"decision": "resume" \| "cancel" \| "complete"}` su un'attività interrotta |
| `GET /jobs`, `GET /jobs/{id}` | processi in background, il secondo con l'output |
| `GET /runs`, `GET /runs/{id}` | piani, il secondo con compiti, tentativi e revisioni |
| `GET /runs/{id}/files`, `GET /runs/{id}/diff?path=` | file cambiati dal piano e da quale compito; il diff di uno |
| `POST /runs/{id}/restore` | ripristina `paths`, `tasks` o tutto; `dry_run`, `force`, `undo` |
| `GET /runs/{id}/report?format=markdown\|json` | tutto ciò che è registrato sul piano |
| `GET /resources` | il computer come lo vede il supervisore, e gli agenti al lavoro |
| `GET /memory?project_id=`, `POST /memory`, `PATCH`/`DELETE /memory/{id}` | memoria del progetto |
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
| `GANJALF_SUPERVISOR_REPLANS` | 1 | quante volte si divide di nuovo ciò che resta dopo un compito impossibile (0-3) |
| `GANJALF_RESOURCE_WAIT_SECONDS` | 600 | quanto un piano aspetta la memoria libera prima di fermarsi |
| `GANJALF_PLAN_CHECKS` | acceso | `0`: i test del progetto non si eseguono prima e dopo i piani |
| `GANJALF_CHECK_SECONDS` | 300 | durata massima di ciascun comando di test |
| `GANJALF_AUTO_MEMORY` | acceso | `0`: niente appunti né memoria del progetto |
| `GANJALF_EVAL_API_KEY` | — | chiave del server per il benchmark da riga di comando |

## Limiti noti

- **Testi in inglese:** resoconti, errori e osservazioni del revisore li scrivono il modello e il motore. L'interfaccia li mostra come sono.
- **Un piano in corso si ferma dalla chat**, non dalla pagina.
- **`run_agent` e `run_plan` si offrono nelle chat con un modello locale.** Una chat che usa essa stessa una connessione non li ha.
- **Provato con un modello vero, poche volte:** `RESULT: question` (pausa e ripresa riuscite 2 volte su 2 con Qwen4-35B-A3B), `LEARNED` e la divisione del piano. La campagna di prova del 10 dicembre 2026 ha mostrato che un agente può ancora dichiarare `done` con un risultato diverso da quello chiesto: la revisione resta necessaria.
- **Le risorse sono lette prima di far partire un agente,** non mentre lavora: un suo comando può comunque riempire la memoria, e lì valgono i limiti della sandbox.
- **Due container sulla stessa cartella dati** non si vedono i processi a vicenda: all'avvio il secondo segna come interrotto il lavoro del primo.
