# Passaggio di consegne per Opus — 2 gennaio 2027

Base di lavoro: `8939fde268018b24a90c800dbeddf97b75064210`.
Intervento di ChatGPT sul test reale di una seconda iterazione ingegneristica, senza cambiare
la rete, i permessi o il comportamento predefinito della sandbox.

## Evidenze osservate

- Il modello locale ha copiato ricevute di compattazione degli argomenti negli argomenti di
  nuovi `edit_file`; il guard esistente le ha rifiutate. Non erano contenuti effettivi dei file.
- Una chiamata `run_agent` con solo il nome dell'agente e `run_in_background: true`, senza
  `task`, ha creato un job terminato con exit code 0, pur riportando un errore. In un loop
  di strumenti questo falso successo può anche alimentare la soppressione dei duplicati.
- `creative_cad` non consentiva una destinazione esplicita nella sottocartella della nuova
  iterazione; anche lo stato dell'app veniva collocato nella radice di lavoro. Il modello
  non ha eseguito il CAD per rispettare il vincolo di isolamento.

## Correzioni

1. `core/plugins/agents.py`: validazione agent/task prima di avviare qualsiasi job, compresi
   i batch; gli esiti reali dell'AgentRecord determinano l'esito del lavoro, anche in
   background. Un batch incompleto conserva i report individuali ma non dichiara successo.
2. `core/inference/background_jobs.py`: un job già terminato con errore/annullamento
   restituisce una risposta iniziale riconoscibile come errore del tool.
3. `core/inference/context_window.py`: ricevute contrassegnate come storico da non copiare
   in nuove chiamate; compatibilità con ricevute delle chat precedenti; nessuna
   ricompattazione delle ricevute; l'esito di un vecchio call_id non prova una nuova scrittura.
4. `core/creative/cad/service.py`: parametro opzionale `output_dir` relativo al progetto.
   Esempio: `V2/cad` produce `V2/cad/cad-piece/piece.py` e gli export nello stesso
   contenitore, con avvio della sandbox e cache applicative lì. Per un progetto Creative
   Studio usare `assets/generated/V2/cad`. Anche reference può essere confinato.
   La ricostruzione richiede lo stesso output_dir. Le chiamate senza parametro mantengono
   il layout precedente. I percorsi attraversanti, assoluti, riservati o collegati sono
   rifiutati; i file di output preesistenti non possono essere hard link o file speciali.
   Il processo CAD continua a usare il launcher sandboxato e offline, senza GPU.
   Le importazioni relative di uno script con output_dir partono dalla cartella CAD.

## Verifiche e limiti

- Aggiunti test in `studio/backend/tests/test_ganjalf_unit_v2_regressions.py`: validazione,
  esiti agenti singoli/paralleli, job fallito subito, ricevute nuove/legacy, call_id
  riutilizzato, destinazione CAD, rebuild, percorsi vietati e collegamenti.
- Esecuzione locale su overlay dei sorgenti aggiornati e dipendenze del checkout
  precedente: 99 test mirati superati; nel controllo esteso 112 passati, 27 saltati e
  uno escluso (route inference precedente nell'overlay). Il test CAD usa un runner
  simulato; non equivale a una build build123d reale. Ruff verde sui file modificati.
- Prima CI su GitHub: 36 controlli riusciti, 3 saltati, 1 fallito unicamente per
  `test_every_tracked_python_file_is_already_formatted`. Applicato il formatter
  canonico `scripts/run_ruff_format.py` ai quattro file segnalati; secondo passaggio
  invariato e test locali ripetuti (112 passati). La CI del nuovo commit è da verificare.
- Non è stata modificata la soglia globale dei tool, né disabilitato il guard delle
  ricevute. Non è stato dimostrato che tutti i casi di chiusura del loop dipendano da
  questo difetto. Non promettere il successo del modello con il solo cambio di testo.

## Da verificare nella prossima sessione reale

- Ripetere una nuova iterazione con lo stesso modello locale e contesto lungo; verificare
  che il genitore legga i file reali, non tenti di riscriverli con ricevute, e corregga un
  run_agent invalido senza creare job o saturare i tentativi. Controllare timeline, status
  del job, trace e conclusione del revisore.
- Eseguire build123d reale (reference, build, rebuild, preview ed export), controllando
  anche le cache e confrontando hash dei file preesistenti prima/dopo.
- Firmware e wiring hanno ancora directory predefinite; progettare un meccanismo
  analogo di isolamento delle destinazioni, senza estendere indiscriminatamente
  i permessi. Verificare anche la visibilità UI degli artefatti CAD in cartelle annidate.
- Se il loop forza ancora una risposta finale, raccogliere il motivo preciso nei trace,
  distinguendo budget, ripetizioni, compattazione ed errori del modello. Non alzare
  indiscriminatamente i limiti e non rimuovere i guard.

Nessun file dell'utente o dato del progetto reale è stato aggiunto al repository.

### Seconda CI — compatibilità Pillow

Dopo la correzione della formattazione due shard backend hanno fallito su immagini
PNG indicizzate con trasparenza (Pillow 13.1.0): il pixel trasparente arrivava nero
invece che bianco, sia nella diffusione sia nella route multimodale OpenAI. Il
codice `flattened_rgb` è condiviso dai due percorsi. Ora riconosce anche l'alpha
interno alla palette senza chiave `transparency` in `image.info`, mantenendo
invariato il compositing e l'euristica per l'inchiostro chiaro.

Aggiunti cinque test mirati con palette in memoria e round-trip PNG. Prima della
correzione il caso con palette RGBA in memoria falliva anche con Pillow 13.0.0;
dopo la correzione 5/5 passano. Eseguiti anche 8 test delle due suite trasparenza
nell'overlay locale (8/8). Formatter canonico ripetuto e invariato, Ruff verde.
La prova con Pillow 13.1.0 resta alla nuova CI GitHub; nessun test fallito è stato
disabilitato o modificato.
