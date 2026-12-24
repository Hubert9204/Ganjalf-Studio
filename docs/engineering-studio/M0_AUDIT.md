# M0: analisi di partenza

24 dicembre 2026, codice `9f238c4`. Le prove indicate come «qui» sono state fatte in un ambiente Linux isolato con 2 processori,
senza scheda video. Quelle sul computer di riferimento (i7-12700K, 64 GB, RTX 4060 8 GB) sono indicate come «da fare sul PC».

## 1. In breve

1. Account separati, codici di invito, revoca e isolamento dei dati **ci sono già** e reggono: 1.133 prove automatiche superate, più
   30 tentativi d'accesso con gli strumenti veri da un account ospite. Nessun file altrui è stato letto.
2. **Due falle da chiudere prima di dare l'accesso a chiunque** (sezione 3): da un account ospite un programma compilato nel terminale,
   e lo strumento che apre le pagine web, raggiungono i servizi del computer ospitante e della rete di casa.
3. La knowledge base è già buona come base, ma **oggi non è adatta a un archivio universitario italiano** (sezione 4): modello di ricerca
   per l'inglese, parole italiane non ricondotte alla radice, libri scansionati letti solo per 20 pagine, formule rovinate, e nessun
   modo di collegare una cartella dal browser.
4. ngspice, Icarus, Verilator, GHDL e KiCad **funzionano davvero** nelle prove, anche senza permessi di amministratore i primi tre.
5. Creative Studio e il gestore delle applicazioni sono riservati al proprietario: Engineering Studio deve nascere **utilizzabile da un ospite**.

## 2. Account e isolamento

| Aspetto | Che cosa c'è | Stato |
|---|---|---|
| Account individuali, codice di primo accesso, cambio nome, disattivazione, eliminazione | `routes/accounts.py`, `auth/` | verificato automaticamente |
| Ruoli | proprietario e utente; niente ruoli intermedi | implementato |
| Chat, progetti, memoria, knowledge base, file | un archivio per account in `accounts/<id>/` | verificato automaticamente |
| Rotte con un identificativo | 210: 164 provate con cinque casi ciascuna (proprietario, titolare, altro utente, senza accesso, account disattivato), 46 escluse con motivo scritto | verificato automaticamente |
| Modelli utilizzabili per account | elenco consentito dal proprietario | verificato automaticamente |
| Sessioni | gettone di 60 minuti, rinnovo revocabile, tentativi di accesso limitati per indirizzo | verificato automaticamente |
| Creative Studio, plugin, schermo del computer, impostazioni | solo proprietario | verificato automaticamente |
| Condivisione di una knowledge base tra account | - | non implementato |
| Collaudo con due browser veri | - | non verificato |

### Tentativi fatti da un account ospite con gli strumenti veri

Script eseguito come utente senza privilegi, con file segreti del proprietario, di un altro ospite, della cartella personale e delle chiavi SSH.

| Tentativo | Esito |
|---|---|
| Terminale e Python: file del proprietario, di un altro ospite, cartella personale, chiavi, `/tmp`, percorsi `../..` | rifiutato |
| Lettura, modifica, ricerca e immagini fuori dalla propria cartella | rifiutato |
| Schermo grafico, servizi di sistema, Docker (socket locali), anche da un programma compilato | rifiutato |
| Variabili d'ambiente dei processi del server | rifiutato |
| Controllo dello schermo | rifiutato (spento, e solo per il proprietario) |
| Lettura di una pagina web su `127.0.0.1` o `192.168.1.1` | rifiutato |
| **Programma in C compilato nel terminale: `127.0.0.1` e rete di casa** | **raggiunti** |
| **`check_page` su `http://127.0.0.1:…`** | **aperto, contenuto letto** |

Limiti della prova: qui la protezione attiva era Landlock, sul PC è bubblewrap. Va ripetuta sul PC. Il limite di rete è dichiarato in entrambe
(`unrestricted_network`), quindi la prima falla c'è anche lì.

## 3. Falle e rischi, in ordine

| # | Rischio | Gravità | Rimedio (milestone 1) |
|---|---|---|---|
| 1 | Un ospite, o un documento che inganna il modello, raggiunge router, stampanti, NAS e servizi locali | alta | per gli account ospiti la sandbox usa la rete solo tramite il proxy già esistente, che rifiuta gli indirizzi locali; se la protezione non è disponibile, il comando non parte |
| 2 | `check_page` apre servizi locali per un ospite | alta | stesso rifiuto, anche per le richieste della pagina e i WebSocket |
| 3 | Il proxy oggi rifiuta loopback e indirizzi di configurazione ma non le reti private | media | rifiutarle per gli ospiti |
| 4 | L'indirizzo pubblico del tunnel rapido cambia a ogni avvio e il traffico è decifrato dal fornitore del tunnel | media | spiegarlo nella guida; alternativa stabile da decidere (PIANO, decisioni) |
| 5 | Un solo motore: un lavoro lungo dell'ospite rallenta il proprietario, e viceversa | media | la coda c'è; mancano priorità al proprietario e limite di spazio per account |
| 6 | Un documento può contenere istruzioni per il modello | media | il testo recuperato va segnato come dati, come già accade per le pagine web |

## 4. Knowledge base attuale

Codice in `core/rag` (circa 18.000 righe): SQLite, ricerca per parole FTS5, vettori con sqlite-vec e indice HNSW oltre 100.000 brani, fusione dei due
risultati, cartelle collegate con sincronizzazione, ripresa, riconoscimento dei doppioni, pausa mentre la chat genera.

| Richiesta | Oggi | Prova |
|---|---|---|
| PDF, Office, testo, codice, EPUB, HTML | implementato, oltre 100 estensioni | test esistenti |
| Tabelle nei PDF | diventano tabelle Markdown | qui: corretta |
| **Formule nei PDF** | **rovinate** | qui: `f = GBW / (1 + R2/R1)` diventa sei righe sparse; `H(s)` è illeggibile; «Offset» diventa «Ofset» |
| **Ricerca in italiano** | **debole**: radici delle parole solo inglesi | qui: «resistenza» non trova «resistenze», «transistore» non trova «transistori» |
| **Modello per il significato** | `bge-small-en-v1.5`, addestrato sull'inglese; si può cambiare dalle impostazioni | confronto da fare sul PC |
| **Scansioni** | OCR con il modello visivo o Tesseract, **massimo 20 pagine per documento**, lingua predefinita inglese | dal codice |
| Dimensione del file | 200 MB per documento, 10.000 file per cartella, entrambi configurabili | dal codice |
| **Copia dei file collegati** | ogni file viene copiato e la copia resta | dal codice |
| **Collegare una cartella** | solo dall'applicazione desktop, non dal browser, e non per conto di un ospite | dal codice |
| Caricamento da remoto | un file alla volta, non riprendibile | dal codice |
| Pagina nella citazione | sì; apertura del documento alla pagina ed evidenziazione | test esistenti |
| Sezione, estratto verificato, identificativo stabile | solo identificativo | dal codice |
| Materia, anno, tipo, filtri | - | non implementato |
| Più knowledge base insieme | una, più quella del progetto | dal codice |
| Immagine della pagina al modello | - | non implementato |
| LOCAL / WEB / HYBRID / INSUFFICIENT | il modello sceglie da solo, senza dichiararlo | non implementato |

### Prova di carico (qui, vettori finti da 384 numeri, brani da circa 180 parole)

| Brani | Inserimento | Ricerca ibrida (mediana) | Disco | RAM massima |
|---:|---:|---:|---:|---:|
| 10.000 | 6.299/s | 0,03 s | 69 MB | 119 MB |
| 50.000 | 5.106/s | 0,07 s | 321 MB | 316 MB |
| 150.000 | 4.598/s | 0,38 s | 960 MB | 693 MB |
| 400.000 | 4.683/s | 1,5-1,7 s | 3.712 MB | 693 MB |

L'indice veloce non è entrato in funzione durante la prova, quindi 400.000 brani sono stati cercati per intero. Sono misure dell'archivio, **non**
della lettura dei PDF né del calcolo dei vettori, che peseranno molto di più. Un archivio reale da 50-100 GB **non è stato collaudato**.

### Stima, da confermare con misure

Ipotesi: 100 GB di PDF misti, 200-400 KB a pagina, quindi 250.000-500.000 pagine e circa altrettanti brani.
Indice: 3-6 GB con vettori da 384 numeri, 5-9 GB con 1.024. Attenzione: oggi una cartella collegata viene **copiata per intero** negli archivi di Ganjalf, quindi 100 GB ne occupano altri 100.
Tempi di lettura, OCR e calcolo dei vettori: da misurare sul PC con 1, 5 e 20 GB prima di promettere qualcosa.

## 5. Strumenti di ingegneria: prove di fattibilità

| Strumento | Versione | Prova | Esito |
|---|---|---|---|
| ngspice | 41, conda-forge | filtro RC: teoria 1.591,549 Hz | 1.591,549 Hz; costante di tempo 0,1005 ms contro 0,1 |
| ngspice | 41 | amplificatore invertente 10x, GBW 1 MHz: teoria 90,9 kHz | 90,904 kHz |
| Icarus Verilog | 13 | contatore con testbench | superato, forme d'onda scritte |
| Verilator | 5.054 | controllo del codice | superato |
| GHDL | 4.1 (pacchetto Ubuntu) | contatore VHDL con testbench | superato |
| KiCad | 7.0.11 (pacchetto Ubuntu) | circuito stampato creato da script, DRC, Gerber, foratura, SVG | la pista mancante viene segnalata, aggiunta sparisce |
| KiCad, ERC e DRC da riga di comando | servono le versioni 8 o successive | - | da provare sul PC |
| PlatformIO | 6.2.0 (pip) | installazione | si avvia; compilazione non provata: il suo registro non è raggiungibile da qui |
| NumPy, SciPy, SymPy, Matplotlib | già in Ganjalf | - | presenti |

Osservazioni che decidono come fare gli adattatori:

- **ngspice esce con codice 0 anche quando fallisce**: matrice singolare e misure impossibili danno 0. L'esito va letto dal registro.
- **Una netlist può eseguire comandi di sistema** (`shell` dentro `.control`): provato, li esegue. Va lanciata solo nella sandbox, senza rete, e la parte
  `.control` la scrive l'adattatore.
- Anche i controlli di KiCad escono con 0 se non si chiede `--exit-code-violations` (con quello, 5 se ci sono violazioni).
- conda-forge permette di installare ngspice e Icarus (196 MB) o Verilator (1,3 GB) in una cartella di Ganjalf, senza amministratore, anche su macOS e
  Windows. KiCad e GHDL lì non ci sono: KiCad da pacchetto di sistema o Flatpak, GHDL dai suoi rilasci.

## 6. CAD, Ollama, documenti

- **CAD:** `core/creative/cad` produce solidi con CadQuery (STEP e STL) nella sandbox. È un ottimo modello per gli adattatori: ambiente separato, versioni
  bloccate, nessuna rete. È riservato al proprietario.
- **Gestore delle applicazioni:** contratto con capacità dichiarate, installazioni con impronta verificata, permesso esplicito per la scheda video, lancio
  sempre in sandbox. Riutilizzabile, ma legato ai progetti creativi del proprietario.
- **Ollama:** già supportato come fornitore di modelli, e i modelli scaricati da Ollama compaiono nell'elenco. Niente da aggiungere ora.
- **Documenti:** il modello può già creare file con Python nella sandbox. Mancano modelli di relazione, controllo dei file prima della consegna e
  scaricamento dell'intero progetto da parte dell'ospite (da verificare).

## 7. Componenti valutati

| Componente | Licenza | Decisione |
|---|---|---|
| SQLite, FTS5, sqlite-vec, usearch | libere | **si tengono**: reggono 400.000 brani |
| Qdrant | Apache 2.0 | no: un altro servizio da gestire, senza un bisogno dimostrato |
| PyMuPDF | AGPL-3.0 | si tiene (Ganjalf è AGPL-3.0) |
| Docling | MIT | rimandato: pesante; prima l'immagine della pagina al modello visivo |
| Tesseract | Apache 2.0 | si tiene, con italiano e inglese insieme |
| Modelli multilingue per la ricerca | MIT o Apache 2.0 per i candidati principali | confronto sul PC prima di scegliere |
| Docker Compose | - | no: non serve per l'uso normale |
| ngspice (BSD), Icarus (GPL-2), Verilator (LGPL-3/Artistic-2), GHDL (GPL-2), KiCad (GPL-3), PlatformIO Core (Apache 2.0) | libere | programmi separati, installati a richiesta, mai inclusi nel codice |

## 8. Matrice delle funzionalità

| Area | Esiste | Parziale | Manca |
|---|---|---|---|
| Accesso | account, inviti, revoca, sessioni, LAN, tunnel cifrato | priorità, spazio per account, rete dell'ospite | indirizzo stabile, collaudo con due browser |
| Knowledge base | formati, cartelle incrementali, doppioni, ibrida, ripresa | OCR, lingua italiana, formule | cartelle dal browser, caricamento riprendibile, metadati, filtri, condivisione |
| Fonti | pagina, apertura del documento | citazioni | sezione, verifica, scelta della fonte, «prove insufficienti», immagine della pagina |
| Strumenti | calcolo scientifico, CAD meccanico | - | ngspice, KiCad, Verilog, VHDL, firmware |
| Orchestrazione | piani, specialisti, revisione indipendente | - | ruoli e controlli di ingegneria |
| Documenti | file dal modello | relazioni | modelli, verifica, progetto intero |
| Interfaccia | progetti, lavori, anteprime | - | pagina Engineering Studio |
| Riscontri | - | - | segnalazione dell'errore, benchmark dello specialista |
