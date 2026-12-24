# 24 dicembre 2026, giorno: stato dei lavori

Seguito di `docs/notte-2026-12-24/RAPPORTO.md`. Versioni installate sul PC durante le prove: `cf97dc4`
fino alle 15:55, poi `4113f39`.
Ultimo commit pubblicato: vedi `git log`; il rapporto conclusivo sostituirà questo file.

## Verificato dal vivo (attraverso Ganjalf)

| Cosa | Prima | Adesso |
|---|---|---|
| Agenti di Creative Studio | fermi 13 minuti | circa 5 minuti, `creative.json` valido |
| Pagina delle applicazioni | vuota | circa 1 secondo |
| Contesto riletto dopo un'immagine | circa 40.000 token | 111 token |
| Contesto riletto dopo un gruppo di immagini e voci | non misurato | 1.582 token |
| Piano creativo rimasto appeso | «in esecuzione» | «Piano interrotto» |
| Film senza voce (QA-M9-LIBRERIA) e con voce in verticale (QA-M9-LIBRERIA-2) | - | consegnati, controllo qualità superato |

## Caratteri cinesi e parole storpiate

Stessa richiesta (40 schede in italiano, circa 10.000 token), stesso modello UD-Q6_K_XL, top p 0,95, top k 20.

| Prova | Temperatura | Min p | Cache KV | Correttivo | Inserti cinesi | Altro |
|---|---|---|---|---|---|---|
| A | 1 | 0 | q8_0 | no | 3 | circa 15 parole storpiate o incollate |
| B | 1 | 0,05 | q8_0 | no | 2 | circa 20 parole straniere o storpiate |
| C | 0,6 | 0 | q8_0 | no | 1 | circa 12, coda in inglese |
| D | 1 | 0 | f16 | no | circa 20 | una parola ripetuta 34 volte |
| E | 1 | 0 | q8_0 | sì | 0 | «coloriverde» e simili, a catena dalla scheda 13 |
| F | 0,7 | 0 | q8_0 | sì | 0 | autocorrezioni a voce alta dalla scheda 9 |

Una prova per riga: bastano per il cinese (4 su 4 contro 0 su 2), non per scegliere una temperatura. I conteggi
delle parole storpiate sono fatti leggendo, quindi approssimativi. La causa è nei pesi del modello
(QwenLM/Qwen4#15); la cache compressa non c'entra. Il correttivo è di LPFchan (Apache 2.0, 18 MB).

## Da verificare dopo il prossimo aggiornamento

Revisione delle varianti e inquadratura che segue il soggetto; didascalie a capo; sfondo sfocato al posto delle
bande nere; storyboard rimandato indietro se cambia le parole dell'utente; un solo ricaricamento del modello per
gruppo di generazioni; messaggio successivo senza rilettura; prenotazione dinamica del contesto; revisore dei
giochi; correttivo linguistico caricato da solo.

## Test falliti, classificati

| Gruppo | Causa dimostrata | Tipo |
|---|---|---|
| 62 dei 68 | manca `pip` nell'ambiente di prova | dipendenza mancante |
| 4 dei 68 | il Python della macchina ha un proprio `sitecustomize` | difetto del test, corretto |
| 2 dei 68 e `kv_budget` | servono più di 2 processori | difetto del test, corretto |
| 3 immagini MCP e visione lato client | mancavano `peft` e `accelerate` | dipendenza mancante |
| `no_proxy`, cache GGUF | nomi dei proxy in minuscolo | difetto del test, corretto |
| Permessi AMD, `/proc`, svuotamento della cache | prove eseguite come root (come utente normale passano le ultime due) | ambiente |
| `mlx` a revisione fissa, credenziali per ambito, Hub | le mie prove forzavano `HF_HUB_OFFLINE=1` | ambiente (mio) |
| Schede degli strumenti nel browser | clic perso mentre la scheda vicina si apre | intermittente, difetto del test, corretto |
| Anteprima «occupata» | richiesta lasciata aperta da un altro test | difetto del test, corretto |

## Separazione di `routes/inference.py`

`memory_estimate` è un modulo vero (`routes/memory_estimate.py`): importazioni esplicite, sei richieste a
`routes.inference` dichiarate in testa. I test hanno trovato un'importazione persa durante il taglio, corretta.

## Due specialisti che generano a turno (14:15, corretto in 4113f39)

Prova "prima" su cf97dc4, progetto QA-SPECIALISTI-PRIMA (film di 25 s, 6 scene). Grafica e montaggio hanno
lavorato insieme circa 72 s su 2 posti di 2; poi è partita la voce mentre la grafica generava. Dopo 267 s il piano
si è fermato con 1 attività su 3. Sequenza dal registro:

| Ora (UTC) | Evento |
|---|---|
| 13:14:27 – 13:16:28 | tre immagini, chat ricaricata dopo ognuna (6,4–6,9 s) |
| 13:17:08 – 13:17:27 | quarta immagine |
| 13:17:27 | parte la voce, subito dopo, con la chat ancora fuori |
| 13:17:35 | la voce finisce e resta al posto della chat; il ricaricamento della chat trova un modello e non carica niente |
| 13:17:35 | il turno chiede a un indirizzo senza porta: "An internal error occurred" |

Correzioni: il posto della chat viene liberato e il caricamento ritentato; un turno aspetta la chat messa da parte;
l'ultima chiamata di un messaggio aspetta la chat caricata, non l'inizio del caricamento (corsa trovata da un test
intermittente). Prove automatiche: `tests/test_ganjalf_gpu_coordinator.py`.

## Prove del pomeriggio sul PC (versione 4113f39)

| Prova | Risultato |
|---|---|
| Piano interrotto della pasticceria, ripreso | completato 3 su 3, film di 25 s consegnato |
| Stesso film in un progetto nuovo (QA-SPECIALISTI-DOPO) | consegnato, 25 s, controlli tecnici superati |
| Un caricamento per gruppo di generazioni | 1 clip, 4 immagini e 1 musica, poi una sola ricarica della chat |
| Sei voci di un agente | 9,4 s in tutto, una sola ricarica (7,2 s), Qwen torna |
| Riquadro «In pausa: la scheda video sta generando» | visto; nessun avviso falso |
| Risposta in inglese a metà lavoro | riportata in italiano dal promemoria, dopo un messaggio |
| Le quattro immagini | circa 28 s la prima (con il caricamento), circa 8 s le altre |

Le quattro immagini erano state fatte dal regista in un solo messaggio e non dall'agente della grafica: il tempo
non è confrontabile con quello di QA-SPECIALISTI-PRIMA. La prova di **tre** specialisti davvero sovrapposti resta
da fare: con 2 posti ne lavorano due per volta.

Difetti trovati e corretti (da riprovare dopo l'aggiornamento):

| Difetto | Correzione |
|---|---|
| Un film chiesto in un progetto normale: il modello dice di non saper fare immagini e installa un sintetizzatore vocale | Creative Studio si attiva da solo al primo strumento usato, solo nelle cartelle create da Ganjalf |
| Il modello della musica resta al posto della chat | viene scaricato anche durante il turno che l'ha chiesto |
| Dopo una clip la chat rilegge circa 16.000 token | il contesto viene salvato anche su quel percorso |
| Uno storyboard giusto rimandato indietro: la clip era descritta al revisore come «immagine» (2 minuti, poi 3 e mezzo) | nome giusto, solo i punti sbagliati, ragionamento limitato |
| I film senza regole proprie consegnati senza che nessuno li guardasse | fotogrammi confrontati con lo storyboard, come consiglio |
| Revisione di un gioco persa: risposta tagliata a 2048 token e motivo falso («serve un modello che vede») | risposta più corta, limite più alto, motivo vero |
| Nei messaggi successivi al primo una foto fa rileggere 31.750 token (88 s) | il ragionamento del turno resta; quello dei turni vecchi rimane nascosto |
| Un suono `.wav` del gioco mai riprodotto, senza dirlo | `.ogg`, `.wav`, `.mp3`; un suono mancante compare nei controlli |
| Le prove dei giochi non conoscono `JSON` e tacciono sulle righe multiple | corretto, provato nel motore vero |

**L'Isola delle Tre Campane**, richiesta «è tutto come te l'avevo chiesto?». Ganjalf ha trovato e corretto da solo due
difetti veri (l'abbaio muto, il lupetto che non tornava più se moriva), ma ha scritto «Ragazza con la spada ✅:
cavaliere con spada e scudo». Chi ha fatto il gioco non vede il proprio errore: serve il revisore separato, il cui
giudizio è andato perso due volte per il difetto qui sopra. Da ripetere dopo l'aggiornamento.

Installer Windows settimanale: rilanciato a mano su 4113f39, verde (conferma la correzione della prova).
Due test intermittenti corretti: usavano l'orologio e il motore video dell'intero processo.

## Tre specialisti insieme (18:04, versione 323aeb0, Qwen con 3 posti)

Progetto QA-TRE-SPECIALISTI, richiesta in parole semplici di chi ha una pasticceria (film di 25 s, 5 scene). Dopo
l'approvazione un solo piano, tre agenti diversi, nessuna dipendenza:

| Agente | Lavoro | Inizio | Fine | Durata |
|---|---|---|---|---|
| creative-editor | da dove parte la clip | 18:04:18 | 18:11:03 | 6 min 45 s |
| creative-voice | 5 frasi di voce, assegnate alle scene | 18:04:18 | 18:12:14 | 7 min 56 s |
| creative-graphics | 4 immagini, assegnate e riguardate | 18:04:18 | 18:12:15 | 7 min 57 s |

- Sovrapposti tutti e tre per 6 min 45 s, di cui circa 2 min 25 s a ragionare nello stesso momento («3 su 3 al
  lavoro, 0 in attesa»). Un solo modello per tutti: Qwen4-35B-A3B Q6_K_XL, contesto 128.000 condiviso.
- Chat scaricata una volta e ricaricata una volta (7,2 s). RAM libera 43–54 GB, scheda video fino a 7,4 GB su 8.
- Film consegnato alle 18:13:07: durata giusta, controlli tecnici superati, clip, immagini, voce, musica e nome finale.
- Prima dell'approvazione: la clip e la musica non hanno fatto rileggere la chat (1 token riletto; prima 16.000).

Con 3 posti Qwen tiene sulla scheda 32 livelli su 42 invece di 39: ogni agente è più lento. Non c'è una prova dello
stesso film con 2 posti nelle stesse condizioni, quindi **non è dimostrato che tre insieme siano più veloci**.

Difetti trovati in questa prova, tutti corretti:

| Difetto | Correzione |
|---|---|
| Immagini e voci si alternavano e ogni volta si ricaricava il modello: 130 s per 4 immagini e 5 voci | le generazioni di uno stesso messaggio vanno in fila |
| La prima risposta dopo «approvo» rileggeva 21.000 token (55 s): l'elenco degli agenti cambiava quando il progetto diventava creativo | elenco uguale dal primo messaggio |
| Finito il piano, altri 21.600 token riletti: il contesto della chat andava perso con il motore | salvato prima, rimesso dopo |
| L'«occhiata» al film finito non era mai avvenuta dal vivo: mancavano i fogli di fotogrammi, e la consegna cancellava l'esito. Il mio test usava un foglio finto | fogli sempre, esito conservato, test con fotogrammi veri |
| Il revisore correggeva l'ortografia delle istruzioni alle immagini, che nessuno legge: due storyboard riscritti | non le giudica più |
| Una versione verticale chiesta dopo obbligava a riscrivere il brief, quindi a riapprovare tutto | basta la misura; l'approvazione resta |
| Il promemoria sulla lingua ha portato il modello a scrivere in inglese a un italiano | dice quali parole riguarda, e non scatta se l'utente usa quella lingua |
| «nessun segno da 2 min» su un agente che aspettava la scheda; testi inglesi nella pagina Lavori | corretti, 25 lingue |
| Dopo una voce Qwen era tornato con 23 livelli sulla scheda invece di 30 (con un'immagine per ultima, 30): la causa più probabile è la memoria della voce non ancora liberata | il ricaricamento aspetta che la memoria sia ferma, al massimo 3 s. Da confermare dal vivo |

### Versione verticale dello stesso film

Chiesta dopo la consegna («per le storie di Instagram»). Il controllo di qualità della variante ha funzionato: ha
rifiutato due volte la bozza, perché la bambina e poi i pasticciotti erano tagliati al bordo. Il difetto era nostro:
sui fogli a due colonne il modello leggeva il posto nel foglio e non nel riquadro.

| Riquadri della farina (vera posizione: circa 6 su 10) | Letti |
|---|---|
| due colonne (com'era) | 5,0 · 7,2 · 2,5 · 6,5 |
| una colonna, tre per foglio (com'è ora) | 5,3 · 6,1 · 6,0 · 6,2 |

Per rimediare, il regista ha rigenerato immagini usate anche dal film principale: ora gli viene detto di mostrare
l'immagine intera su sfondo sfocato, o di chiedere.

## Verifica della sera (versione 977f781, stesso film in QA-FILM-SERA, 3 posti)

| Correzione | Prima | Adesso |
|---|---|---|
| 5 voci e 4 immagini chieste da due agenti insieme | 130 s, un modello ricaricato ogni volta | 69 s, prima tutte le voci e poi tutte le immagini |
| Risposta dopo «approvo» | circa 55 s di rilettura | meno di 3 s |
| Ripresa della chat finito il piano | 21.600 token, 55 s | 478 token, 2,4 s |
| Storyboard | tre versioni | una, con una sola revisione |
| Risposta in inglese a metà lavoro | il promemoria la confermava | un messaggio, poi di nuovo italiano |
| Sguardo ai fotogrammi del film | mai avvenuto | avvenuto, esito nella pagina e nella risposta |

Difetto nuovo: quello sguardo ha segnalato tre scene «sbagliate» che erano giuste. Guardava il fotogramma subito dopo
il taglio, quando la dissolvenza mostra ancora la scena prima. Il modello se n'è accorto da solo controllando a metà
scena, in circa tre minuti. Corretto: ora si guarda ogni scena quando è già in scena (c5d2fbb, da riprovare).

## Giochi (versione 977f781, dalla chat, con parole da utente qualsiasi)

La revisione ora comincia da un agente che guarda le immagini senza sapere che cosa era stato chiesto.

| Gioco | Che cosa ha trovato la revisione | Com'è finita |
|---|---|---|
| L'Isola delle Tre Campane | La protagonista chiesta era una ragazza, in gioco c'è un cavaliere | Non corretta: il kit non sapeva dare un'arma a una donna. Kit corretto (4927f56, 259d976), da riprovare |
| Trenino sulla Montagna | La montagna sembrava un muro grigio, la neve quasi non si vedeva | Corretta da Qwen: vetta a punta e fiocchi più grandi. Seconda revisione superata, file di Windows e Linux rifatti, versione Linux avviata e guardata |

Nella chat del Trenino il contesto è arrivato a 113.500 token, si è compattato da solo a 13.300 e il lavoro è andato avanti.
Dopo la compattazione però Qwen ha scritto in inglese per una decina di messaggi, senza promemoria: il riassunto figurava
come messaggio dell'utente, e la sua intestazione è in inglese. Corretto (a6c8547, da riprovare dal vivo).

Archibald Story: Qwen ha corretto nel codice i due pulsanti del prezzo («+20%», e il prezzo cambia davvero del 20 %), ma non
ha potuto provarli. La cartella si chiama `Valdane---Cronache-Hardcore`, e lo strumento dei giochi, dopo una modifica
della notte, univa i tre trattini e non la trovava più: difetto nostro, non del modello. Corretto, da riprendere dopo
l'aggiornamento (prova, revisione, file nuovi).

Super Sun Tos (ripreso alle 21:00 con «Verifica e riprendi»): Qwen ha riconosciuto da solo che cosa era già fatto e ha scritto
il file principale. Un pezzo di codice si è fermato a metà riga: dentro `edits` il testo viaggia come JSON, e una virgoletta
senza la sua barra lo chiude. L'avviso già esistente ha funzionato e Qwen ha ripreso dal punto giusto. Tolta la causa: una
sostituzione lunga ora si manda come testo semplice (`old_string` e `new_string` fuori da `edits`), da riprovare dal vivo.

Alle 22:31, a gioco già avviato senza errori, il turno si è chiuso con «The model stopped before completing its tool calls».
Una chiamata era arrivata al limite di 8.192 token. Ganjalf la richiede, ma una volta sola per turno, e quella volta era già
stata spesa all'inizio, un'ora e mezza e una quarantina di chiamate riuscite prima. Ora il tentativo torna disponibile dopo ogni passo riuscito, e
la chiamata tagliata non compare più come «Completata». Perché quella chiamata fosse così lunga non si sa: il testo non resta.
