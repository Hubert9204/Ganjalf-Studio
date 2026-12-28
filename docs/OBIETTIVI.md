# Registro degli obiettivi

Un solo elenco per tutto Ganjalf: che cosa è rimasto aperto, che cosa serve per chiuderlo e chi deve farlo. Raccoglie i piani, i rapporti e i registri dei difetti del repository fino al 28 dicembre 2026. Lo stato dei lavori in corso è in [RAPPORTO_GENERALE.md](RAPPORTO_GENERALE.md).

**Stati.** `aperto`: niente è stato fatto. `in parte`: una parte c'è, il resto è scritto. `da provare`: il codice c'è, manca la prova vera. `chiuso`: provato, con il commit. Un codice con test automatici ma senza prova dal vivo resta `da provare`.

**Priorità.** 1 prima di tutto, 2 subito dopo, 3 quando le prime due sono ferme. **Gravità.** alta: perde dati, apre un accesso o dà un risultato sbagliato senza dirlo; media: blocca una funzione o costringe a rifare; bassa: disturba.

**Prove.** `test` automatico, `modello` con un modello vero, `remoto` da un utente collegato con il tunnel, `specialista` riletto da chi conosce la materia.

## A. Rete, accesso, sicurezza

| ID | Obiettivo | Pri. | Grav. | Stato | Dipende da | Si chiude quando | Prove | Commit | Proprietario |
|---|---|---|---|---|---|---|---|---|---|
| A1 | Collaudo generale attraverso Cloudflare | 1 | media | in parte | l'accesso dell'account di prova | ogni voce della tabella nel rapporto ha un esito | remoto | | entrare con l'account di prova a ogni nuovo indirizzo |
| A2 | Indirizzo stabile da fuori: il tunnel rapido lo cambia a ogni avvio e fa perdere l'accesso | 2 | media | aperto | A1 | lo stesso indirizzo dopo un riavvio, sessione ancora valida | remoto | | scegliere fra Tailscale e un dominio proprio |
| A3 | File oltre 105 MB attraverso il tunnel (105 MB arrivano) e caricamento che riprende. Ora i file oltre 16 MB viaggiano a pezzi da 8 MB e ripartono dall'ultimo arrivato. In laboratorio: 500 MB con la linea tagliata a metà, impronta uguale | 2 | media | da provare | l'accesso dell'account di prova | un file da 500 MB interrotto a metà arriva intero, impronta uguale | test (14), remoto | `a5070e5` | |
| A4 | Un ospite non satura il PC degli altri. Chat: provato dal vivo, il proprietario passa davanti. Chi aspetta la scheda grafica e chi si vede togliere il modello ora ne legge la ragione; da vedere con due account | 1 | alta | in parte | | con l'ospite che chiede a raffica il proprietario aspetta al massimo un turno | test, remoto | `ac5efd0` | |
| A5 | Limiti dei socket del computer per gli ospiti. Docker: rifiuto visto dal vivo da un ospite. D-Bus: solo nel test | 1 | alta | da provare | | rifiuto visto sul PC, non solo nel test | test (3 su 3), remoto | | |
| A6 | «Scegli cartella» è spento con l'accesso remoto acceso e il messaggio non lo spiega bene | 3 | bassa | aperto | | il messaggio dice perché e che cosa fare | test | | |
| A7 | Accesso completo nei progetti non creativi: può scrivere ovunque | 3 | media | decisione | | | | | decidere |
| A8 | I programmi MCP locali girano fuori dalla sandbox. Li può aggiungere solo il proprietario, da una sessione della pagina, con un interruttore del server, e sono spenti quando l'accesso remoto è acceso. Chiuderli del tutto romperebbe quelli che servono a comandare altri programmi (Blender): da fare come scelta per singolo programma | 3 | alta | aperto | | un server MCP di prova non legge fuori dal progetto | test | | |
| A9 | Più dispositivi insieme sullo stesso account: due schede dello stesso browser provate, due dispositivi veri no | 2 | media | in parte | A1 | due schede, stessa chat: niente doppioni né parole perse | remoto | | |
| A10 | Richiesta oltre 100 secondi attraverso Cloudflare: si perdeva | 1 | alta | da provare | l'accesso dell'account di prova | un'immagine chiesta a GPU occupata arriva dopo più di due minuti | test (11), remoto | `2524201` | |
| A11 | Messaggi d'errore con i percorsi del computer del proprietario, visti da un ospite. Su localhost il messaggio è pulito | 1 | media | in parte | l'accesso dell'account di prova | file rovinato: una frase, nessun percorso | test, remoto | `1514fe0` | |

## B. Modelli, memoria, prestazioni

| ID | Obiettivo | Pri. | Grav. | Stato | Dipende da | Si chiude quando | Prove | Commit | Proprietario |
|---|---|---|---|---|---|---|---|---|---|
| B1 | Qwen caricato a 8.192 token invece di 128.000. Provato da un browser senza impostazioni: parte a 128.000. Manca il cambio di account vero | 1 | alta | in parte | un cambio di account | cambio di account, primo caricamento a 128.000 | test (5), modello | `77efc6a` | |
| B2 | Chi non ha impostazioni sue carica Qwen in automatico a 8.192 token: ora prende quelle del proprietario; se non ne ha nemmeno lui, resta il valore automatico | 1 | alta | da provare | B1 | un account nuovo che carica per primo ottiene almeno 32.000 token, o viene avvisato | test, remoto | `77efc6a` | |
| B3 | La memoria video sale con l'uso (dall'87 al 94%). Misurato: non è Ganjalf. In più di un'ora di lavoro continuo Ganjalf resta a 5,45 GiB; a crescere sono lo schermo e il browser (da 1,51 a 1,63 GiB). Manca la misura di due ore | 2 | bassa | in parte | | causa scritta con le misure; dopo due ore resta entro 100 MB | modello | | |
| B4 | Riordino dei risultati sulla GPU senza scaricare Qwen, anche con più utenti | 2 | media | in parte | B3 | 95% delle ricerche sotto 2 secondi con due utenti | modello, remoto | | |
| B5 | A ogni messaggio una parte della conversazione viene riletta (fino a 47.727 token) | 2 | media | in parte | | un secondo messaggio rilegge meno del 10% | modello | `4e5d02e` in parte | |
| B6 | Una chat con strumenti prenota mezzo contesto e la seconda aspetta | 2 | media | da provare | | due lavori insieme procedono tutti e due | modello, remoto | | |
| B7 | Memoria trattenuta da Wan dopo lo scaricamento: recuperata, causa ignota | 2 | media | in parte | | l'oggetto che la trattiene è indicato e liberato | modello | | |
| B8 | Modelli per immagini e video tenuti caricati fra lavori uguali in coda | 3 | bassa | da provare | | due immagini di fila, un solo caricamento | modello | | |
| B9 | GPU usata dagli export (NVENC) dentro la sandbox e contata nella coda | 3 | bassa | in parte | | un export da 60 s più veloce della CPU, visibile nella coda | modello | | |
| B10 | Più schede, AMD, Mac nella coda della GPU | 3 | media | aperto | hardware diverso | prova su una macchina vera | modello | | mancano le macchine |
| B11 | NemoChonk ignora la richiesta di non ragionare | 3 | bassa | aperto | | risposta senza ragionamento quando è spento | modello | | |
| B12 | Avviso «memoria insufficiente» per modelli che girano bene con gli esperti in RAM | 3 | bassa | aperto | | con Qwen a 128.000 nessun avviso rosso | test | | |

## C. Documenti e ricerca

| ID | Obiettivo | Pri. | Grav. | Stato | Dipende da | Si chiude quando | Prove | Commit | Proprietario |
|---|---|---|---|---|---|---|---|---|---|
| C1 | «Pagina 4 del file X»: Ganjalf rispondeva che il file non esiste. Su localhost trova la pagina giusta fra 12 file | 1 | alta | in parte | l'accesso dell'account di prova | la stessa domanda apre la pagina giusta | test, remoto | `e6e7e20` | |
| C2 | Una pagina con centinaia di migliaia di segni rallenta tutti mentre si indicizza (16,5 s) | 1 | alta | chiuso | | con la stessa pagina una chat risponde entro 1 secondo: l'attesa più lunga è 0,01 secondi | test, modello: 424 richieste durante l'indicizzazione, la più lenta 0,012 secondi | `32e6d8c` | |
| C3 | Una pagina citata esiste, ma sostiene davvero la frase? «Controlla le fonti» sotto la risposta: 30 su 30 su un documento inventato e facile; da rifare su dispense vere (C7) | 1 | alta | chiuso | | su 30 affermazioni preparate, almeno 27 giudicate bene e nessuna falsa dichiarata sostenuta | test, modello | `505759c` | |
| C4 | Ricerca web senza senso («none») e fonti estranee sotto la risposta | 1 | media | da provare | | la parola vuota non parte; test con i casi visti | test | `b727d0c` | |
| C5 | Fonti distinte: documenti, web, tutte e due, prove insufficienti | 2 | media | aperto | C3 | la risposta lo dice e il test lo legge | test, modello | | |
| C6 | Materie, metadati, filtri; condivisione controllata di una knowledge base | 2 | media | aperto | | | test, remoto | | |
| C7 | Ricerca della pagina giusta: 34 su 40, sulla soglia | 2 | media | in parte | | nuovo campione mai visto, 85% con margine | modello | `7393117` | |
| C8 | File tolti che non devono più comparire; aggiornamenti senza rifare tutto | 2 | media | da provare | | togli, cambia, sposta: verificato dal vivo | test, remoto | | |
| C9 | Pagine lette in parte e valori diversi fra immagine e testo | 2 | alta | in parte | | 0 valori cambiati senza avviso su 40 pagine | specialista | | rileggere un campione |

## D. Agenti

| ID | Obiettivo | Pri. | Grav. | Stato | Dipende da | Si chiude quando | Prove | Commit | Proprietario |
|---|---|---|---|---|---|---|---|---|---|
| D1 | Prove degli agenti con modelli veri, fino al livello 5, con Qwen4 Q6: 15 su 17, poi 17 su 17 con i due correttivi. Un giro ciascuno. La pagina ora dice perché un compito non è riuscito | 1 | media | chiuso | | risultati pubblicati, anche se brutti | modello | `1a45d55` | |
| D2 | Revisore: giudizi diversi sugli stessi file (B-014, B-017, B-018, B-020, B-021) | 2 | alta | da provare | | 5 revisioni uguali su 5 | modello | `f63b1fc` | |
| D3 | Un compito impossibile non deve risultare fatto (B-019). Due su due nelle prove degli agenti | 1 | alta | in parte | | 5 casi su 5 dichiarati non riusciti | modello | `f63b1fc` | |
| D4 | Sotto-agenti anche con i provider esterni | 3 | media | aperto | spesa a zero | nessuna richiesta senza scelta esplicita | test | | |
| D5 | «Interrotta» resta visibile anche se il lavoro è stato finito dopo | 3 | bassa | aperto | | il riquadro sparisce | test | | |
| D6 | Contesto pieno: il risultato di uno strumento si perdeva e la chat dava la colpa a un riavvio. Il motore da allora è cambiato e il messaggio c'è; non è stato riprovato | 1 | alta | da provare | | il messaggio dice la causa vera, il codice di approvazione non si perde | test, modello | | |
| D7 | Tre specialisti insieme, coordinati | 2 | media | aperto | B6 | tre compiti si sovrappongono nel tempo, nessun file perso | modello | | |
| D8 | Uso del browser di Ganjalf in casi veri | 2 | media | in parte | | 10 compiti, esito verificato | modello, remoto | | |
| D9 | Parole straniere o storpiate nelle risposte in italiano: è nei pesi di Qwen4. Con i due correttivi 3 in 6.876 parole, contro circa 24 in 7.201 con uno solo. Una guida sola, chiesta due volte per parte | 1 | media | chiuso | | meno di una ogni 2.000 parole | modello | `001fbc7`, `0af2bec` | |
| D10 | Risposta lunga che si rompe su una parola e si ripete. Riprende da prima della parola, due volte al massimo; poi si ferma e lo dice. Dentro un blocco di codice non riprende: visto dal vivo, un programma fermato dopo un'ottantina di righe uguali | 2 | media | da provare | | la pagina non mostra più di due ripetizioni, su 20 richieste lunghe | test, modello | `505759c`, `832b47e` | |
| D12 | Codice sbagliato mostrato senza dirlo. Quando Qwen4 scrive un programma con i nomi in italiano e non lo esegue, circa uno su tre ha una riga rotta (`codice` definito, `code` usato). Ora Ganjalf rilegge il codice Python e JavaScript prima di finire e lo fa correggere, una volta | 1 | alta | da provare | | su 8 programmi, nessuna riga rotta resta senza correzione | test (16), modello | `2fca537` | |
| D11 | Troppe conferme in un lavoro solo: cinque per un conto con un grafico. Nel lavoro della mensola (conto, 3D, relazione) nessuna | 3 | bassa | aperto | | una conferma, o nessuna, per ciò che gira nella sandbox | modello, remoto | | |

## E. Engineering Studio

| ID | Obiettivo | Pri. | Grav. | Stato | Dipende da | Si chiude quando | Prove | Commit | Proprietario |
|---|---|---|---|---|---|---|---|---|---|
| E1 | Rimedi inventati a mente sopra un calcolo giusto (mensola) | 1 | alta | chiuso | aggiornamento del PC | stessa domanda, numeri dei rimedi presi dallo strumento | test, remoto | `592d1c2` | |
| E2 | M4: KiCad | 2 | media | aperto | KiCad installato | schema noto: ERC, DRC, Gerber e foratura riaperti da un altro programma | test, modello | | installare KiCad |
| E3 | M4: firmware per schede Arduino con PlatformIO, senza caricarlo. Strumento scritto e provato in laboratorio con un compilatore vero dentro la sandbox, che non vede porte seriali. L'installazione dal registro di PlatformIO non è stata provata: da qui non è raggiungibile. ESP32 e altre schede no | 2 | media | da provare | aggiornamento del PC | un esempio compila, uno sbagliato no; nessun caricamento possibile | test (19), modello | `596a2cf` | |
| E4 | M4: tolleranze, Monte Carlo, casi peggiori dal vivo. Filtro RC chiesto con parole comuni: 1.000 circuiti simulati, caso peggiore 861,2 e 1.163,3 Hz contro 861,2 e 1.163,4 calcolati a mano | 2 | media | chiuso | | un filtro noto entro l'1% | modello | | |
| E5 | M5: amplificatore dalla dispensa alla relazione | 2 | media | aperto | E6 | scarto fra teoria e simulazione dichiarato | modello, remoto | | |
| E6 | M5: il revisore trova 5 errori su 6 | 2 | alta | aperto | D2 | 5 su 6, errori scritti prima della prova | modello | | |
| E7 | M6: progetto intero scaricato, riaperto e rifatto. Il pulsante che scarica tutto in un file ZIP parte su localhost; il file non è stato riaperto. Da rifare i conti su un'altra macchina | 2 | media | in parte | E5 | gli stessi numeri da un'altra macchina | test (6), remoto | `15964e6` | |
| E8 | M7: chi non conosce i comandi arriva a un grafico. Sei domande su sei da remoto; il disegno 3D ora è fatto con il CAD. Resta il caso con più discipline, da remoto | 1 | media | in parte | | le sei domande del mandato, da remoto | remoto | | |
| E9 | M8: i 20 scenari originali. Diciassette provati dal vivo, tre no (KiCad due volte, firmware): [tabella](engineering-studio/COLLAUDO_M8.md) | 2 | media | in parte | E2, E3 | 20 esiti scritti | modello, remoto | | |
| E10 | M9: una segnalazione diventa un caso riproducibile e un test | 2 | media | in parte | | dalla segnalazione al test senza copiare a mano, senza dati personali | test | | |
| E11 | Casa ed energia, batterie, pannelli | 3 | media | aperto | E8 | bilancio annuale contro un caso pubblicato | test, modello | | |
| E12 | Controllo e regolazione (python-control) | 3 | media | aperto | | contro ngspice sullo stesso anello | test | | |
| E13 | Telai; pezzo 3D sotto carico (Gmsh, CalculiX) | 3 | alta | aperto | E12 | mensola a L entro il 5% | test | | |
| E14 | Confronto con misure vere | 3 | alta | aperto | | 5 misure su 5 dentro la forbice | specialista | | fare le misure |

## F. Creative Studio

| ID | Obiettivo | Pri. | Grav. | Stato | Dipende da | Si chiude quando | Prove | Commit | Proprietario |
|---|---|---|---|---|---|---|---|---|---|
| F1 | M9: varianti `contain` e `cover` con FilmCraft e FFmpeg | 2 | media | in parte | | 4 file per formato, titoli leggibili, confronto con le immagini | modello | | |
| F2 | Materiali di PhotoCraft, SoundCraft ed EffectCraft riusati in scene nuove, con la provenienza | 2 | media | in parte | | un film di prova che li usa tutti | modello | | |
| F3 | Consenso della voce legato al server, non a un file che un agente può cambiare | 1 | alta | chiuso | | manomettere `creative.json` non basta: il consenso segue il registro del server | test | `7e56a9e` | |
| F4 | Controllo e certificato per ogni variante; bozze riprese dopo un arresto | 2 | media | in parte | | arresto a metà, ripresa, un certificato per file | test, modello | | |
| F5 | Trailer da 90 secondi in 16:9, 9:16, 1:1 | 2 | media | in parte | F1 | tre file rivisti, nessuna scena nera o ripetuta | modello | | giudizio finale |
| F6 | Revisione visiva che scade su film lunghi o su CPU | 2 | media | in parte | | un verdetto anche con 90 secondi di film | modello | | |
| F7 | Effetti e scritte animati, soggetto seguito, titoli a capo | 2 | bassa | da provare | | visti in un film di prova | modello | | |
| F8 | Che cosa sa fare davvero SoundCraft con la musica | 2 | media | aperto | | scritto con una prova; altrimenti un generatore originale valutato | modello | | |
| F9 | Generazione di video e musica dagli agenti | 2 | media | in parte | F8 | un piano la usa da solo | modello | | |
| F10 | Costi stimati contro addebiti veri | 3 | media | aperto | una spesa | | | | decidere se fare una prova a pagamento |

## G. Collaborazione fra le suite

| ID | Obiettivo | Pri. | Grav. | Stato | Dipende da | Si chiude quando | Prove | Commit | Proprietario |
|---|---|---|---|---|---|---|---|---|---|
| G1 | Quali collegamenti esistono già fra catalogo, piani, revisore, memoria, file | 1 | media | aperto | A1 | elenco con prove, prima di scrivere codice | test | | |
| G2 | Dal calcolo al modello 3D alla relazione: provato tre volte su localhost con una frase sola, in circa 9, 14 e 17 minuti. Le ultime due il verso di stampa è giusto. Resta lento: ragiona a lungo sulla geometria. Da rifare da remoto | 2 | media | in parte | G1, E8 | una richiesta sola, senza nominare strumenti | modello, remoto | `7957f7f`, `0863387`, `2b3e909`, `6b37bb6` | |
| G3 | Dal circuito alla documentazione e al video | 3 | media | aperto | G2, E2 | come sopra | modello, remoto | | |
| G4 | Ricerca, storyboard, immagini, voce, montaggio | 2 | media | in parte | F2 | come sopra | modello, remoto | | |
| G5 | Programma, prova nel browser, documentazione, tutorial | 3 | media | aperto | D8 | come sopra | modello, remoto | | |

## H. Qualità generale

| ID | Obiettivo | Pri. | Grav. | Stato | Dipende da | Si chiude quando | Prove | Commit | Proprietario |
|---|---|---|---|---|---|---|---|---|---|
| H1 | Testi ancora in inglese: suggerimenti e avvisi delle pagine Immagini e Video, pannello delle impostazioni di esecuzione, avviso di caricamento, finestra di modifica del progetto, alcuni pulsanti di Remoto e LAN | 2 | bassa | in parte | | 0 nelle schermate comuni, 25 lingue pari | test | `15964e6`, `2ed76e2` in parte | |
| H2 | Test che falliscono a caso (`find-in-page` su Windows, `test_orchestrator_unload_cancel`). Quello della velocità con le formule ora si ripete quando la macchina è occupata | 2 | media | aperto | | causa trovata, 50 giri verdi | test | | |
| H3 | Controlli mai verdi: le immagini Docker (ROCm, Blackwell), `Notebooks CI` e `Desktop app clean machine`. Sono stati spenti a mano, non girano più: pubblicano su account che questo progetto non ha | 2 | media | decisione | | tolti, o riaccesi con le credenziali giuste | test | | |
| H4 | Windows, WSL, Docker, Mac con un utente vero | 3 | media | aperto | le macchine | | | | mancano le macchine |
| H5 | Aggiornamento interrotto a metà e installazione pulita | 2 | alta | in parte | | interrotto in tre punti, sempre recuperato | test | | |
| H6 | Prova di un aggiornamento con pacchetti nuovi, di un avvio non riuscito e della porta occupata, sul PC | 3 | media | da provare | | | modello | | |
| H7 | Giochi generati: avvio su Windows, fluidità sulla RTX 4060 | 3 | bassa | da provare | | | modello | | |

## Decisioni e interventi che aspettano il proprietario

1. A2: Tailscale oppure un dominio proprio per avere un indirizzo stabile.
2. E2: installare KiCad.
3. A7: lasciare o limitare l'accesso completo nei progetti non creativi.
4. E14, C9: qualche misura vera e la rilettura di alcune pagine.
5. F10: solo se vuole, una prova a pagamento.

## Chiusi di recente

| ID | Che cosa | Commit |
|---|---|---|
| | Start, Stop e Update su `main`, provati sul PC il 28 dicembre | `0f2f88a` |
| | Il modo Ask senza pulsanti per le letture (B-026), piani fermati cambiando pagina (B-025), segreti nelle tracce, push senza conferma (SEC-04) | `7fa62dc`, `ee964bd` |
| | Pagine rimaste da leggere ferme a un numero fisso | `5a2eef7` |
