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
| A3 | File oltre 105 MB attraverso il tunnel e caricamento che riprende: a pezzi da 8 MB. Dal vivo dall'account di prova: 480 MB in meno di 30 secondi; un secondo file con la linea tagliata a metà, 61 pezzi e 4 tentativi falliti, nessuno rifatto | 2 | media | chiuso |  | un file da circa 500 MB interrotto a metà arriva intero, impronta uguale | test (20), remoto: riscaricato, impronta uguale | `a5070e5` | cancellare i due file di prova dalla Libreria dell'account di prova, se non servono |
| A4 | Un ospite non satura il PC degli altri. In chat il proprietario passa davanti. Con la scheda occupata da un altro, però, caricare un modello veniva rifiutato subito, in inglese, sia all'ospite sia al proprietario. Dal tunnel, in Immagini, funziona: l'ospite aspetta, lo legge, e il modello parte da solo. In chat invece il proprietario veniva ancora rifiutato: il server scriveva il rifiuto in una forma che la pagina non leggeva, e la prova ne usava una inventata. Corretto e rivisto con due account: il proprietario aspetta, può annullare, e il suo modello si carica da solo | 1 | alta | chiuso | | con l'ospite che chiede a raffica il proprietario aspetta al massimo un turno | test (8), remoto | `ac5efd0`, `0581eed`, `fa3357f` | |
| A5 | Limiti dei socket del computer per gli ospiti: Docker e D-Bus. Il programma di un ospite non può nemmeno creare il socket. Di conseguenza LibreOffice, che ne apre uno per sé, restava fermo quattro minuti: agli ospiti ora converte i documenti per un'altra strada, senza socket | 1 | alta | chiuso | | rifiuto visto sul PC, non solo nel test | test (3 su 3), remoto: «Permission denied» sui tre percorsi, dall'account di prova | | |
| A6 | «Scegli cartella» è spento con l'accesso remoto acceso: il messaggio dice perché e che cosa fare, in 25 lingue | 3 | bassa | chiuso |  | il messaggio dice perché e che cosa fare | test, visto dal vivo con l'accesso remoto acceso | `68c307c` |  |
| A7 | Accesso completo nei progetti non creativi: può scrivere ovunque | 3 | media | decisione | | | | | decidere |
| A8 | I programmi MCP locali girano fuori dalla sandbox. Li può aggiungere solo il proprietario, da una sessione della pagina, con un interruttore del server, e sono spenti quando l'accesso remoto è acceso. Chiuderli del tutto romperebbe quelli che servono a comandare altri programmi (Blender): da fare come scelta per singolo programma | 3 | alta | aperto | | un server MCP di prova non legge fuori dal progetto | test | | |
| A9 | Più dispositivi insieme sullo stesso account: due schede dello stesso browser provate, due dispositivi veri no | 2 | media | in parte | A1 | due schede, stessa chat: niente doppioni né parole perse | remoto | | |
| A10 | Richiesta oltre 100 secondi attraverso Cloudflare: si perdeva. Ora due immagini da 1536×1536 in 50 passi, una richiesta sola di oltre due minuti, arrivano all'ospite. Con la scheda occupata da due chat del proprietario: il modello aspetta e si carica da solo, poi due immagini in 47 passi arrivano dopo quasi quattro minuti | 1 | alta | chiuso |  | un'immagine chiesta a GPU occupata arriva dopo più di due minuti | test (11), remoto | `2524201` | |
| A11 | Messaggi d'errore con i percorsi del computer del proprietario, visti da un ospite | 1 | media | chiuso |  | file rovinato: una frase, nessun percorso | test, remoto: PDF rovinato dall'account di prova, una frase chiara | `1514fe0` | |
| A12 | Un caricamento a pezzi si completava senza ricontrollare di chi fosse. L'identificativo è casuale, quindi per approfittarne bisognava conoscerlo; ora la fine passa dallo stesso controllo dell'accesso di ogni altra richiesta e guarda anche la destinazione. In caso di dubbio rifiuta e non tocca niente. Rilievo di una revisione indipendente | 1 | alta | chiuso |  | un altro account riceve un rifiuto e il caricamento resta intatto per il suo proprietario | test sul server intero con tre account e file inventati; falliscono con il codice di prima | `55c9558` | |
| A13 | Due caricamenti iniziati nello stesso istante potevano superare insieme il limite di sei o lo spazio riservato. Rilievo di una revisione indipendente | 2 | media | chiuso |  | uno ammesso, uno respinto con 429, nessuna riserva rimasta | test con richieste contemporanee | `55c9558` | |

## B. Modelli, memoria, prestazioni

| ID | Obiettivo | Pri. | Grav. | Stato | Dipende da | Si chiude quando | Prove | Commit | Proprietario |
|---|---|---|---|---|---|---|---|---|---|
| B1 | Qwen caricato a 8.192 token invece di 128.000 | 1 | alta | chiuso |  | cambio di account, primo caricamento a 128.000 | test (5), modello, remoto: dall'account di prova, a memoria vuota, parte a 128.000 | `77efc6a` | |
| B2 | Chi non ha impostazioni sue carica Qwen in automatico a 8.192 token: ora prende quelle del proprietario; se non ne ha nemmeno lui, resta il valore automatico. L'account di prova lo aveva già usato a 128.000, quindi non vale come account nuovo | 1 | alta | da provare: serve un account appena creato | | un account nuovo che carica per primo ottiene almeno 32.000 token, o viene avvisato | test, remoto | `77efc6a` | |
| B3 | La memoria video sale con l'uso (dall'87 al 94%). Misurato: non è Ganjalf. In più di un'ora di lavoro continuo Ganjalf resta a 5,45 GiB; a crescere sono lo schermo e il browser (da 1,51 a 1,63 GiB). Manca la misura di due ore | 2 | bassa | in parte | | causa scritta con le misure; dopo due ore resta entro 100 MB | modello | | |
| B4 | Riordino dei risultati sulla GPU senza scaricare Qwen, anche con più utenti | 2 | media | in parte | B3 | 95% delle ricerche sotto 2 secondi con due utenti | modello, remoto | | |
| B5 | A ogni messaggio una parte della conversazione veniva riletta. Causa: basta una parola tagliata in due punti diversi perché un modello ibrido riparta dall'ultimo punto salvato (9.523 token su 16.377 per una domanda di una riga, 22 secondi). Ora la risposta lunga viene riletta subito, mentre l'utente la legge: 3.117 token in 6,4 secondi in sottofondo, poi 17 su 10.741 al messaggio. Una misura sola | 2 | media | chiuso |  | un secondo messaggio rilegge meno del 10% | test (8), modello | `4e5d02e`, `608bcbf` |  |
| B6 | Una chat con strumenti prenotava mezzo contesto e la seconda aspettava. Due lavori con strumenti lanciati insieme dallo stesso account avanzano tutti e due, circa 23,5 token al secondo ciascuno | 2 | media | chiuso |  | due lavori insieme procedono tutti e due | modello su localhost; da remoto no |  |  |
| B7 | Memoria trattenuta da Wan dopo lo scaricamento: recuperata, causa ignota | 2 | media | in parte | | l'oggetto che la trattiene è indicato e liberato | modello | | |
| B8 | Modelli per immagini e video tenuti caricati fra lavori uguali in coda | 3 | bassa | da provare | | due immagini di fila, un solo caricamento | modello | | |
| B9 | GPU usata dagli export (NVENC) dentro la sandbox e contata nella coda | 3 | bassa | in parte | | un export da 60 s più veloce della CPU, visibile nella coda | modello | | |
| B10 | Più schede, AMD, Mac nella coda della GPU | 3 | media | aperto | hardware diverso | prova su una macchina vera | modello | | mancano le macchine |
| B11 | NemoChonk ignora la richiesta di non ragionare | 3 | bassa | aperto | | risposta senza ragionamento quando è spento | modello | | |
| B12 | Avviso «memoria insufficiente» per modelli che girano bene con gli esperti in RAM | 3 | bassa | chiuso |  | con Qwen a 128.000 nessun avviso rosso | test, modello: con 42 livelli su 42 sulla GPU una riga grigia spiega che cosa sta in RAM | `3644119` |  |
| B13 | La prima risposta di una chat nuova parte in circa un secondo se gli strumenti sono quelli della chat precedente; se il messaggio ne fa aggiungere altri (ingegneria, CAD) si rileggono tutte le istruzioni, circa 7.500 token in 19 secondi | 3 | bassa | aperto |  | una chat nuova rilegge meno di 2.000 token anche quando gli strumenti cambiano | test, modello |  |  |

## C. Documenti e ricerca

| ID | Obiettivo | Pri. | Grav. | Stato | Dipende da | Si chiude quando | Prove | Commit | Proprietario |
|---|---|---|---|---|---|---|---|---|---|
| C1 | «Pagina 4 del file X»: Ganjalf rispondeva che il file non esiste | 1 | alta | chiuso |  | la stessa domanda apre la pagina giusta | test, su localhost fra 12 file, remoto dall'account di prova | `e6e7e20` | |
| C2 | Una pagina con centinaia di migliaia di segni rallenta tutti mentre si indicizza (16,5 s) | 1 | alta | chiuso | | con la stessa pagina una chat risponde entro 1 secondo: l'attesa più lunga è 0,01 secondi | test, modello: 424 richieste durante l'indicizzazione, la più lenta 0,012 secondi | `32e6d8c` | |
| C3 | Una pagina citata esiste, ma sostiene davvero la frase? «Controlla le fonti» sotto la risposta: 30 su 30 su un documento inventato e facile; da rifare su dispense vere (C7) | 1 | alta | chiuso | | su 30 affermazioni preparate, almeno 27 giudicate bene e nessuna falsa dichiarata sostenuta | test, modello | `505759c` | |
| C4 | Ricerca web senza senso («none») e fonti estranee sotto la risposta | 1 | media | chiuso |  | la parola vuota non parte; test con i casi visti | test (17 casi) | `b727d0c` |  |
| C5 | Fonti distinte. Sotto ogni risposta che ha cercato qualcosa c'è scritto che cosa è stato letto: i documenti, il web, tutti e due, oppure che la ricerca non ha dato niente e la risposta viene dal modello. Dice dove ha guardato, non che ogni frase venga da lì: per quello c'è «Controlla le fonti». Visto dal vivo su localhost e dal tunnel. Trovato un avviso sbagliato: aprire un file appena creato contava come ricerca a vuoto; corretto | 2 | media | chiuso | C3 | la risposta lo dice e il test lo legge | test (4), modello | `1789350`, `a99eb67` | |
| C6 | Materie, metadati, filtri; condivisione controllata di una knowledge base | 2 | media | aperto | | | test, remoto | | |
| C7 | Ricerca della pagina giusta: 34 su 40, sulla soglia | 2 | media | in parte | | nuovo campione mai visto, 85% con margine | modello | `7393117` | |
| C8 | File tolti che non devono più comparire; aggiornamenti senza rifare tutto. Dal tunnel: tolto un documento, una chat nuova non lo trova più; sostituito con una versione nuova, la ricerca dà subito i valori nuovi. Ma nella chat di prima il modello rispondeva con i valori vecchi, senza cercare di nuovo: dirglielo nelle istruzioni non è bastato, provato dal tunnel: lo sapeva e ha risposto lo stesso con i valori vecchi. Ora i passaggi superati non gli vengono più dati, e l'avviso sta accanto alla domanda. Rivisto su localhost: valori nuovi, e dice da solo che cosa è cambiato. Rivisto anche dal tunnel, nella stessa chat e con lo stesso ragionamento breve della prova fallita: giusto. Riaperto da una terza revisione: una ricerca che trovava la parte non cambiata nascondeva il passaggio vecchio, e le pagine aperte non erano guardate. Ora ogni passaggio e ogni pagina è confrontato da solo, anche per «Controlla le fonti» e i suoi esiti salvati. Rivisto con Qwen su localhost: 9 A e 24 V giusti, vecchio 5 A non più confermato. Da rivedere dal tunnel; limiti nel rapporto | 2 | alta | da provare | | togli, cambia, sposta: verificato dal vivo | test (19), modello su localhost | `a8855ce`, `e0853b9`, `b8b10cd` | |
| C9 | Pagine lette in parte e valori diversi fra immagine e testo | 2 | alta | in parte | | 0 valori cambiati senza avviso su 40 pagine | specialista | | rileggere un campione |
| C10 | «Controlla le fonti» perdeva segni, unità e prefissi: con un sì sbagliato del modello passavano +47 °C per −47 °C, 5 A per 9 A, 100 Ω per 100 kΩ. Ora due numeri sono uguali solo se si convertono esattamente l'uno nell'altro; quello che si può leggere in due modi è «non chiaro», mai «sostenuto». Rilievo di una revisione indipendente. Una seconda revisione ha trovato altri quattro sì sbagliati: il meno staccato dal numero, un aumento di 5 °C preso per 278,15 K, una citazione senza il numero, 1e999 uguale a qualunque cosa. Corretti. Con Qwen vero, su una scheda inventata: 18 frasi, nessun sì sbagliato, una conversione giusta detta «un'altra cosa»; rifatta, ora dice «non è chiaro». Su dispense vere: tre frasi, nessun sì sbagliato, ma di due diceva «pagina non letta» quando il modello l'aveva aperta. Corretto e rivisto: ora le legge, e resta su «non trovato» o «non è chiaro» perché la formula nel PDF è un'immagine. Limite noto: le formule non le controlla. Riaperto da una terza revisione: la citazione valeva anche con segni, prefissi o unità presi da un altro punto della pagina, e con il numero di un'altra grandezza. Corretto: vale solo il frammento esatto, e nel dubbio «non è chiaro». Con Qwen, dopo la correzione, tre frasi su un documento inventato, nessun sì sbagliato: poche. Le 18 di prima vanno rifatte con il modello | 1 | alta | da provare | | i tre casi non passano, le conversioni giuste sì; rifatto con Qwen vero | test (26), modello su documento inventato; su dispense vere tre frasi sole | `0aab3d9`, `c278dd4`, `a99eb67`, `136f305`, `014ea87`, `a86bfb9`, `b8b10cd` | |

## D. Agenti

| ID | Obiettivo | Pri. | Grav. | Stato | Dipende da | Si chiude quando | Prove | Commit | Proprietario |
|---|---|---|---|---|---|---|---|---|---|
| D1 | Prove degli agenti con modelli veri, fino al livello 5, con Qwen4 Q6: 15 su 17, poi 17 su 17 con i due correttivi. Un giro ciascuno. La pagina ora dice perché un compito non è riuscito | 1 | media | chiuso | | risultati pubblicati, anche se brutti | modello | `1a45d55` | |
| D2 | Revisore: giudizi diversi sugli stessi file (B-014, B-017, B-018, B-020, B-021). Una relazione data cinque volte: quattro volte gli stessi sei errori, la quinta uno in meno, perché il calcolo sembrava confermarlo. Con [una relazione diversa](engineering-studio/PROVA_REVISORE_2.md): 6, 6, 6, 5, 5, nessun falso allarme; le ultime due manca lo stesso, ore scambiate per giorni | 2 | alta | in parte | | 5 revisioni uguali su 5 | modello | `f63b1fc`, `301fd25`, `50b11f0` | |
| D3 | Un compito impossibile non deve risultare fatto (B-019). Prove degli agenti due su due; dal vivo tre su tre: un allegato che non c'è, un ordinamento lineare a confronti, un multimetro che non può leggere | 1 | alta | chiuso |  | 5 casi su 5 dichiarati non riusciti | modello: 5 su 5 | `f63b1fc` |  |
| D4 | Sotto-agenti anche con i provider esterni | 3 | media | aperto | spesa a zero | nessuna richiesta senza scelta esplicita | test | | |
| D5 | «Interrotta» restava visibile anche se il lavoro era stato finito dopo. A fine lavoro Ganjalf chiede al modello, una volta, di aggiornare l'elenco; non lo cambia al posto suo | 3 | bassa | da provare |  | il riquadro sparisce | test (3) | `fbacce1` |  |
| D6 | Contesto pieno: il risultato di uno strumento si perdeva e la chat dava la colpa a un riavvio. Riprovato a 16.000 token: il messaggio dice la causa vera, ma due risultati su quattro andavano persi mentre uno vecchio, già letto, occupava lo spazio. Ora si accorciano prima i vecchi: quattro su quattro arrivati. Il codice di approvazione non è stato provato da solo | 1 | alta | chiuso |  | il messaggio dice la causa vera, il codice di approvazione non si perde | test (3), modello | `020a025` |  |
| D7 | Tre specialisti insieme, coordinati. Su localhost: un programma con i test, un partitore calcolato e simulato, una pagina web; poi un revisore. Ventuno minuti, tutti i file al loro posto, un difetto vero trovato dal revisore e corretto. Con un modello solo sulla scheda ne avanzano due per volta: il terzo parte appena uno finisce | 2 | media | chiuso | B6 | tre compiti si sovrappongono nel tempo, nessun file perso | modello | | |
| D8 | Uso del browser di Ganjalf in casi veri | 2 | media | in parte | | 10 compiti, esito verificato | modello, remoto | | |
| D9 | Parole straniere o storpiate nelle risposte in italiano: è nei pesi di Qwen4. Con i due correttivi 3 in 6.876 parole, contro circa 24 in 7.201 con uno solo. Una guida sola, chiesta due volte per parte | 1 | media | chiuso | | meno di una ogni 2.000 parole | modello | `001fbc7`, `0af2bec` | |
| D10 | Risposta lunga che si rompe su una parola e si ripete. Riprende da prima della parola, due volte al massimo; poi si ferma e lo dice. Dentro un programma ora lo chiude e lo riscrive: visto fermarsi due volte prima della correzione, mai dopo, in due programmi lunghi | 2 | media | da provare |  | la pagina non mostra più di due ripetizioni, su 20 richieste lunghe | test, modello | `505759c`, `832b47e`, `5022f58` |  |
| D12 | Codice sbagliato mostrato senza dirlo. Ganjalf rilegge il codice Python e JavaScript prima di finire e lo fa correggere, una volta. Dal vivo, dieci programmi: cinque con una riga rotta, tutti e cinque corretti; quattro giusti; uno fermato perché si ripeteva (D10). Gli errori di ragionamento non li vede: li ha trovati il modello quando ha eseguito il programma | 1 | alta | chiuso |  | su 8 programmi, nessuna riga rotta resta senza correzione | test (16), modello | `2fca537` |  |
| D11 | Troppe conferme in un lavoro solo: cinque per un conto con un grafico. Nel lavoro della mensola (conto, 3D, relazione) nessuna. Una relazione Word con il PDF, dal tunnel: due, una per guardare la pagina e una per contarla | 3 | bassa | aperto | | una conferma, o nessuna, per ciò che gira nella sandbox | modello, remoto | | |

## E. Engineering Studio

| ID | Obiettivo | Pri. | Grav. | Stato | Dipende da | Si chiude quando | Prove | Commit | Proprietario |
|---|---|---|---|---|---|---|---|---|---|
| E1 | Rimedi inventati a mente sopra un calcolo giusto (mensola) | 1 | alta | chiuso | aggiornamento del PC | stessa domanda, numeri dei rimedi presi dallo strumento | test, remoto | `592d1c2` | |
| E2 | M4: KiCad | 2 | media | aperto | KiCad installato | schema noto: ERC, DRC, Gerber e foratura riaperti da un altro programma | test, modello | | installare KiCad |
| E3 | M4: firmware per schede Arduino con PlatformIO, senza caricarlo. Sul PC: installato dal registro vero, un esempio compila (memoria 14,8%, RAM 11%), con un punto e virgola in meno dice l'errore, alla richiesta di caricarlo risponde che non può e spiega come fare. ESP32 e altre schede no | 2 | media | chiuso |  | un esempio compila, uno sbagliato no; nessun caricamento possibile | test (19), modello | `596a2cf` |  |
| E4 | M4: tolleranze, Monte Carlo, casi peggiori dal vivo. Filtro RC chiesto con parole comuni: 1.000 circuiti simulati, caso peggiore 861,2 e 1.163,3 Hz contro 861,2 e 1.163,4 calcolati a mano | 2 | media | chiuso | | un filtro noto entro l'1% | modello | | |
| E5 | M5: amplificatore dalla dispensa alla relazione. Su localhost l'amplificatore, con una dispensa inventata: scostamento 0,01%, spiegato. Da remoto un filtro, con dispense vere: pagina giusta, scostamento 0,003%. Tutte e due le relazioni in Word, da una frase sola | 2 | media | chiuso | E6 | scarto fra teoria e simulazione dichiarato | modello, remoto | `01b0257`, `fe61986` | |
| E6 | M5: il revisore trova 5 errori su 6. Cinque prove: 6, 6, 6, 6, 5; nessun falso allarme: [esiti](engineering-studio/PROVA_REVISORE.md) | 2 | alta | chiuso | D2 | 5 su 6, errori scritti prima della prova | modello | `852b054` | |
| E7 | M6: progetto intero scaricato, riaperto e rifatto. Un circuito nell'archivio dà gli stessi numeri in un'altra cartella, con Ganjalf e con ngspice lanciato a mano. Il pulsante parte su localhost; l'archivio scaricato dal PC non è stato aperto su un altro computer vero | 2 | media | in parte | E5 | gli stessi numeri da un'altra macchina | test (7), remoto | `15964e6`, `3e10082` | |
| E8 | M7: chi non conosce i comandi arriva a un grafico. Sei domande su sei da remoto; il disegno 3D ora è fatto con il CAD. Il caso con più discipline, da remoto: un orto annaffiato da solo, con pompa, tubo, pannello, batteria, cavo, schema e programma Arduino compilato, in una risposta. Quattro difetti nella risposta, scritti nel rapporto; due corretti negli strumenti | 1 | media | chiuso | | le sei domande del mandato, da remoto | remoto | `244352a`, `31a58b6` | |
| E9 | M8: i 20 scenari originali. Diciotto provati dal vivo, due no (KiCad): [tabella](engineering-studio/COLLAUDO_M8.md) | 2 | media | in parte | E2 | 20 esiti scritti | modello, remoto |  |  |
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
| G1 | Quali collegamenti esistono già fra catalogo, piani, revisore, memoria, file: [elenco](COLLEGAMENTI.md). Ne mancava uno: gli agenti di un piano non avevano calcolo, simulatori e CAD. Ora li hanno. Dal vivo: un filtro simulato, un partitore calcolato, il revisore ha rifatto i conti e trovato due resistenze migliori | 1 | media | chiuso |  | elenco con prove, prima di scrivere codice | test (9), modello | `0de4a29` |  |
| G2 | Dal calcolo al modello 3D alla relazione: provato tre volte su localhost con una frase sola, in circa 9, 14 e 17 minuti. Le ultime due il verso di stampa è giusto. Da remoto, il 28 dicembre: riuscito, conti giusti, circa 13 minuti più le attese dei permessi, quasi tutti spesi a disegnare a mente. Ora mensola, gancio, scatola, piastra e anello sono già disegnati e si danno solo le misure. Rifatta con un gancio da zaino: non più rifiutato, conto, STL, Word e PDF di una pagina in circa 11 minuti; ma due chiamate al calcolo perse per una parola e il pezzo disegnato ancora a mano. Corretta la prima. Rifatta: niente chiamate perse per quelle parole, ma ha disegnato ancora a mano, perché credeva che il gancio pronto avesse una vite sola; interrotta da me. Ora la guida dice che sono due | 2 | media | in parte | G1, E8 | una richiesta sola, senza nominare strumenti | modello, remoto | `7957f7f`, `0863387`, `2b3e909`, `6b37bb6`, `08dd9ff`, `81cb5d1`, `8522042` | |
| G3 | Dal circuito alla documentazione e al video | 3 | media | aperto | G2, E2 | come sopra | modello, remoto | | |
| G4 | Ricerca, storyboard, immagini, voce, montaggio | 2 | media | in parte | F2 | come sopra | modello, remoto | | |
| G5 | Programma, prova nel browser, documentazione, tutorial | 3 | media | aperto | D8 | come sopra | modello, remoto | | |

## H. Qualità generale

| ID | Obiettivo | Pri. | Grav. | Stato | Dipende da | Si chiude quando | Prove | Commit | Proprietario |
|---|---|---|---|---|---|---|---|---|---|
| H1 | Testi ancora in inglese: spiegazioni lunghe del pannello delle impostazioni di esecuzione, suggerimenti e avvisi delle pagine Immagini e Video, finestra di modifica del progetto, l'elenco dei modelli per immagini e l'avvio della generazione («Denoising please wait», «Queue», «Add LoRA», «Model loaded»), «Load a model first». Gli avvisi più comuni della chat, le fonti di un progetto, il nome di una chat senza titolo e le etichette del pannello ora sono tradotte; i nomi delle opzioni di llama.cpp restano come sono | 2 | bassa | in parte |  | 0 nelle schermate comuni, 25 lingue pari | test | `15964e6`, `2ed76e2`, `617bc8c`, `63f3e1d`, `b1c63b6`, `b5e52c9` in parte |  |
| H2 | Test che falliscono a caso. `test_orchestrator_unload_cancel`: causa corretta a monte, 50 giri su 50 verdi (121 test ciascuno). `find-in-page` su Windows: misurava il tempo vero, ora ha un orologio suo; otto giri su otto a macchina carica. `test_openai_passthrough_respawn`: caduto in CI il 28 dicembre, aspettava una risposta entro 0,1 secondi; riprodotto e corretto. `test_gguf_load_cache_reuse`: contava le richieste al disco di un altro test, riprodotto e corretto (`86f2043`). Quello della velocità con le formule si ripete quando la macchina è occupata | 2 | media | in parte |  | causa trovata, 50 giri verdi | test | `572a527`, `a24b374` |  |
| H3 | Controlli mai verdi: le immagini Docker (ROCm, Blackwell), `Notebooks CI` e `Desktop app clean machine`. Sono stati spenti a mano, non girano più: pubblicano su account che questo progetto non ha | 2 | media | decisione | | tolti, o riaccesi con le credenziali giuste | test | | |
| H4 | Windows, WSL, Docker, Mac con un utente vero | 3 | media | aperto | le macchine | | | | mancano le macchine |
| H5 | Aggiornamento interrotto a metà. Provati quattro casi con lo script vero e un installatore finto: a server spento e codice ancora vecchio, a codice nuovo e niente installato, a metà installazione, a installazione fallita. Trovato e corretto un quinto: interrotta a metà e riportata alla versione di prima, partiva con metà della nuova. Sul PC nessuna interruzione vera è stata provocata | 2 | alta | chiuso | | interrotto in tre punti, sempre recuperato | test (5) | `cce1125` | |
| H6 | Prova di un aggiornamento con pacchetti nuovi, di un avvio non riuscito e della porta occupata, sul PC | 3 | media | da provare | | | modello | | |
| H7 | Giochi generati: avvio su Windows, fluidità sulla RTX 4060 | 3 | bassa | da provare | | | modello | | |

Visti il 28 dicembre e lasciati per dopo, perché sono funzioni nuove: il calcolo non conosce l'euro (tre chiamate perse per «€/kWh»), e un PDF appena creato non si può guardare con «view_document_page».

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
