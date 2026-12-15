# Rapporto M3 — Ponte desktop

Stato al 16/12/2026, notte. Commit: `b6aec2f`, più `1f77196` con le due correzioni nate dalla prova sul tuo PC.
In questo rapporto un test conta solo se è stato eseguito davvero; dove dico "non provato" non è stato eseguito.

## Cosa è stato fatto

| Parte | File | Cosa fa |
| --- | --- | --- |
| Ponte nel programma del dispositivo | `core/devices/ganjalf_device.py` | Comando `bridge on/off filmcraft`. È spento all'inizio e si accende per singola app. Sul desktop non si apre nessuna porta in ascolto: gli ordini arrivano sul collegamento già esistente, firmato e numerato. Il programma avvia FilmCraft con `--control` e `--no-recover` e una chiave di controllo nuova a ogni avvio, che resta sul desktop. FilmCraft lo cerca dove lo installa Ganjalf (`~/.local/share/ganjalf/apps`, `%LOCALAPPDATA%\Ganjalf\apps` su Windows); in alternativa si indica con `--program` |
| Controlli sul desktop | stesso file | Passano solo questi metodi: `app.start`, `app.status`, `app.stop`, `engine.execute`, `engine.commands`, `ui.inspect`, `ui.screenshot`. Click, tasti e trascinamenti no, perché aprirebbero menu e finestre senza controllo. Ogni comando viene controllato per id **e per ogni argomento**, anche annidato. I percorsi devono essere relativi al progetto; vengono rifiutati quelli che escono dal progetto, anche tramite link, e le scritture in `assets/source`. I comandi distruttivi passano solo con conferma, quelli sconosciuti mai. Un ordine già eseguito non viene rieseguito |
| Tabelle condivise | `core/creative/apps/commands.py` | Il classificatore del server usa le stesse tabelle del programma del dispositivo: una sola lista di comandi |
| Adattatore | `core/creative/apps/desktop.py` | `filmcraft-desktop` offre le stesse cinque capacità di FilmCraft headless, più `app.screenshot` e `app.state`. Prima di inviare un ordine, il server classifica il comando sui propri percorsi. Poi controlla che la cartella del desktop contenga lo stesso progetto: `creative.json` deve avere lo stesso SHA-256. Valgono lo stesso lucchetto e le stesse protezioni dei salvataggi di M2 |
| Posizione sul desktop | `storage/creative_db.py`, `routes/creative.py` | Il progetto si collega a una cartella di un dispositivo connesso. La cartella deve essere tra quelle che il dispositivo permette. API: `GET` e `PUT /projects/{id}/desktop`, poi `POST .../desktop/start` e `POST .../desktop/stop`. Tutte sono solo per il proprietario; quelle che cambiano qualcosa non accettano chiavi API |
| Collegamento | `core/devices/links.py` | Il server sa quali app hanno il ponte acceso su ogni dispositivo: il dato arriva all'avvio del collegamento e a ogni cambiamento |

Non toccati: LAN, accesso remoto, provider. Sui dispositivi collegati il ponte è un tipo di ordine in più; gli altri ordini restano uguali.

**Scorciatoia loopback tolta dal piano.** Il piano prevedeva anche una via diretta in loopback quando Ganjalf e FilmCraft sono sullo stesso computer. L'ho tolta: un'app con finestra avviata dal server girerebbe fuori dalla sandbox e senza i controlli del programma del dispositivo. Anche sullo stesso PC si passa quindi dal programma del dispositivo.

**Limite di questa versione.** Ganjalf e il desktop devono vedere la stessa cartella del progetto: o sono lo stesso computer, o la cartella è montata (Docker Desktop, WSL). Il controllo su `creative.json` lo verifica. Un progetto creativo copiato su un altro computer con la sincronizzazione dei dispositivi resta escluso, come già in M1.

**FilmCraft sul desktop è fuori dalla sandbox di Ganjalf.** È l'app dell'utente, avviata come la avvierebbe lui. Gli originali lì sono protetti da tre cose:
- i controlli del ponte;
- i permessi in sola lettura dei file;
- il confronto degli hash di Ganjalf dopo ogni lavoro.

## Test di accettazione del piano

| Test | Esito | Come |
| --- | --- | --- |
| 1. Un agente mette una clip nella finestra aperta e lo screenshot la mostra — Linux | **Superato** qui e sul tuo PC | Qui con FilmCraft 0.21.1 vero in un display virtuale: nello screenshot si vedono la clip `a.mp4` e il titolo "Hello". Sul tuo PC: Ganjalf ha importato la timeline di QA-CREATIVE-1 nella finestra aperta tramite il ponte e ha fatto lo screenshot. L'hai aperto tu: in V1 `clip_a.mp4`, `logo.png`, `clip_a.mp4`, in V2 i tre titoli, nel visore "QA Creative" |
| 1. Lo stesso su Windows e su Windows con Docker Desktop | **Non provato** | Non ho una macchina Windows |
| 2. Con il ponte spento, o per un'app non autorizzata, ogni comando viene rifiutato | **Superato** (test automatici, programma del dispositivo vero; sul tuo PC dal lato di Ganjalf) | Sul tuo PC, dopo `bridge off filmcraft`, sono stati rifiutati avvio, stato, screenshot, export e stop, con il motivo e il comando per riaccenderlo. Nei test automatici: rifiuto prima dal server e poi, con il controllo del server saltato, dal dispositivo stesso. Rifiutati anche: app sconosciuta, metodi non ammessi (click, tasti), comandi sconosciuti, distruttivi senza conferma, `..`, percorsi assoluti, scritture negli originali, percorsi nascosti negli argomenti. In nessuno di questi casi FilmCraft riceve il comando |
| 3. Un ordine non firmato o ripetuto viene rifiutato | **Superato** (test automatici) | Firma e numerazione sono quelle del collegamento: tutti i suoi test passano. In più, lo stesso id d'ordine non viene eseguito due volte dal ponte |
| 4. LAN, dispositivi collegati e provider remoti come prima | **Superato** (regressione) | Vedi sotto |
| Criterio: la stessa sessione passa da headless a desktop riaprendo il file salvato | **Superato** qui e sul tuo PC | Sul tuo PC: titolo "Dal desktop" nella finestra → finestra chiusa → titolo "Headless" ed export con FilmCraft headless → la finestra riapre `desktop.fcproj` senza modifiche in sospeso → export di nuovo riuscito. Originali intatti (3 su 3). Qui: import nella finestra → stop → titolo aggiunto da FilmCraft headless sullo stesso `.fcproj` → la finestra riapre il file → export del film (2,0 s, 640×360) con i due titoli. Originali intatti |

## Altri test

- **Test nuovi:** `tests/test_ganjalf_creative_desktop.py`, 7 test, tutti eseguiti qui senza salti. Usano il server e il programma del dispositivo veri, su una connessione vera. L'app sul desktop è:
  - in sei test, una controfigura che parla il protocollo di controllo di FilmCraft e controlla la chiave;
  - in uno, FilmCraft vero.

  In CI il test con FilmCraft vero viene saltato.
- **Regressione:** ho eseguito i 453 file che toccano i moduli cambiati. Risultato: 33.263 passati, 116 falliti, 2 errori.
  - I fallimenti si ripetono uguali sul codice di prima di M3, oppure dipendono da questo ambiente (root, bubblewrap, `peft` mancante, poca RAM durante l'esecuzione in parallelo).
  - I tre test di `test_sd_cpp_cudnn.py` falliscono solo in parallelo per la RAM libera; da soli passano, con e senza M3.
- **Test mirati:** creativi, dispositivi, matrice degli account e autenticazione desktop: 1.271 passati, 4 saltati.

## Prova sul tuo PC

Con il programma del dispositivo vero, sullo stesso PC di Ganjalf, nella cartella del progetto QA-CREATIVE-1:

- **Abbinamento e ponte:** abbinato come "Workstation-HUB", `bridge on filmcraft`. Ganjalf vede il ponte acceso. Il progetto è collegato alla cartella `sandbox`.
- **Avvio:** FilmCraft si apre sul tuo schermo in circa 0,6 s. FilmCraft è stato trovato da solo, dove l'aveva installato Ganjalf in M2.
- **Le cinque capacità nella finestra:**
  - import della timeline, aggiunta di un titolo ed export del film: riusciti al primo tentativo;
  - screenshot ed export di un fotogramma: falliti al primo tentativo per i due errori qui sotto, riusciti dopo la correzione e il riavvio.
- **Stato della finestra:** dice quale file è aperto e che non ha modifiche in sospeso.
- **Rifiuti:** export verso `assets/source/x.mp4`, `../escape.mp4` e `/home/hubert/escape.mp4`.
- **Ponte spento:** ogni comando viene rifiutato.
- **Originali:** tutti e tre intatti.

**Due errori trovati dalla prova e corretti in `1f77196`:**

1. **Screenshot troppo grande.** Sul tuo schermo il PNG pesa 29,9 MB e il ponte lo rifiutava perché supera i 20 MB che invia. Ora lo screenshot resta salvato nel progetto, che Ganjalf vede, e i byte viaggiano solo quando sono pochi. Ho aggiunto un test con uno screenshot da 21 MB.
2. **Export di un fotogramma.** L'argomento `target` di `file.exportFrame` vale "source" o "program", ma il ponte lo trattava come un percorso e FilmCraft rifiutava il comando. Ora queste due parole passano così come sono, solo per questo comando, sia in Ganjalf sia nel programma del dispositivo. Il test con FilmCraft vero ora esporta anche un fotogramma.

## Problemi rimasti

1. **Il rifiuto del dispositivo stesso con il ponte spento non è stato provato sul tuo PC.** Dal browser non si può scavalcare il controllo di Ganjalf. È coperto dai test automatici con il programma vero.
2. **Windows, Docker Desktop, WSL: non provati.** Il programma cerca `FilmCraft.exe` nella cartella delle app di Ganjalf e i percorsi viaggiano relativi, ma niente di questo è stato eseguito su Windows.
3. **NVENC nella sandbox** (da M2): resta per M4.
4. **Titoli sovrapposti.** Due titoli sulla stessa clip finiscono nella stessa posizione. È un limite dell'operazione `title` del contratto e si sistema con la regia (M6).
5. **Decisione aperta:** l'accesso completo nei progetti *non* creativi.
6. **Alcuni messaggi del programma del dispositivo sono ancora in inglese**, per esempio "the code is unknown or has expired".
7. **Spegnere il ponte non chiude FilmCraft.** Se il ponte si spegne con FilmCraft aperto, la finestra resta aperta e va chiusa a mano: Ganjalf non può più comandarla.

## CI

- `b6aec2f`: tutto verde tranne i lavori ancora in corso (Core, Backend, Windows UI e GGUF, audit di sicurezza) al momento di scrivere.
- `1f77196`: in corso.
