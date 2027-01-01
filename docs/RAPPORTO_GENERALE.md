# Rapporto generale

Aggiornato il 31 dicembre 2026. Dice che cosa è stato fatto sul ramo `main`, che cosa è stato provato e dove, che cosa non funziona ancora. Gli obiettivi aperti sono in [OBIETTIVI.md](OBIETTIVI.md): i codici fra parentesi (A1, C2…) rimandano lì.

Una prova non eseguita è scritta come non eseguita. Le misure dicono su che cosa sono state fatte.

## Dal merge a oggi

Il 28 dicembre alle 02:12 il ramo di Engineering Studio è entrato in `main` (`7393117`). Da quel momento si lavora direttamente su `main`.

| Che cosa | Prima | Adesso | Commit | Prova dal vivo |
|---|---|---|---|---|
| Start, Stop, Update e Status dal telefono | provati solo sul vecchio ramo | provati su `main`, compreso l'aggiornamento rifiutato a server spento | `0f2f88a` | sì |
| Impostazioni del modello dopo un cambio di account (B1) | Qwen ripartiva con 8.192 token | il browser che non le ha le chiede al server | `77efc6a` | sì, su localhost: da un browser senza impostazioni Qwen parte a 128.000 |
| Rimedi per una mensola che flette (E1) | calcolo giusto, rimedi inventati | i numeri dei rimedi vengono dallo strumento | `592d1c2` | sì, su localhost: rimedi presi dallo strumento, numeri ricontrollati |
| Documento chiesto con il nome del file (C1) | «non esiste» | trovato anche senza estensione o con il nome incompleto | `e6e7e20` | sì, su localhost: pagina giusta fra 12 file inventati |
| Ricerca web della parola «none» (C4) | cinque pagine estranee come fonti | non parte | `b727d0c` | no: provato con 17 casi automatici, compresi quelli visti |
| Immagine chiesta in chat | Qwen diceva di non poterne fare | propone lo scambio con il modello per immagini già presente, e chiede il permesso | `33a079f` | sì, su localhost: un consenso, immagine fatta, Qwen di nuovo pronto in 55 secondi |
| Richiesta lunga attraverso Cloudflare | persa dopo circa 100 secondi di silenzio: «did not reach the server» | dopo 20 secondi il server dice che è ancora lì e alla fine dà la risposta vera | `2524201` | sì, dal tunnel: una richiesta sola di oltre due minuti (due immagini, 50 passi) arrivata intera |
| File rovinato | il messaggio mostrava all'ospite il percorso intero sul computer del proprietario | una frase chiara, nella lingua dell'interfaccia, senza percorsi | `1514fe0` | sì, su localhost e dal tunnel |
| Strumento di ingegneria chiamato con un dato di troppo | chiamata persa: il modello ricominciava | i nomi dei dati più usati sono detti prima, una frase in più non fa perdere la chiamata, una durata senza capacità termica dà l'energia | `1514fe0`, `6b37bb6` | difetti visti dal vivo; correzioni da rivedere |
| Pagina citata che non dice quella cosa (C3) | si vedeva solo se la pagina non era mai stata letta | «Controlla le fonti»: il modello rilegge, e il suo sì vale solo se le parole che riporta sono nella pagina e i numeri anche | `505759c` | sì, su localhost: 30 giuste su 30 (15 vere, 15 false, nessuna falsa dichiarata sostenuta), 4–5 secondi l'una. Il documento era inventato e facile: non vale come misura su dispense vere |
| Risposta che si ripete (D10) | finiva a metà senza dirlo; senza strumenti non si fermava mai | riprende da sola da prima della parola su cui è inciampata, due volte al massimo; poi si ferma e lo dice | `505759c`, `832b47e` | difetto visto dal vivo; quattro guide lunghe senza inceppi, quindi la ripresa non è ancora stata vista dal vivo |
| PDF pesante durante l'indicizzazione (C2) | il server non rispondeva a nessuno per 15 secondi (100.000 caratteri in una pagina) o 26 (60.000 linee) | MuPDF lavora in un processo a parte, con limiti di tempo e memoria e senza i token del server: l'attesa più lunga è 0,01 secondi | `32e6d8c` | sì, su localhost: 424 richieste durante l'indicizzazione, la più lenta 0,012 secondi |
| Chi aspetta la scheda grafica, o le ha tolto il modello qualcun altro (A4) | «Starting…», oppure il modello spariva senza una parola | la barra laterale dice che il modello è stato messo da parte per un altro lavoro; chi carica un modello a scheda occupata aspetta il turno invece di essere rifiutato | `ac5efd0`, `0581eed`, `fa3357f` | sì, dal tunnel, in Immagini: l'ospite ha aspettato due chat del proprietario e il modello è partito da solo. In chat il proprietario veniva ancora rifiutato: corretto e rivisto, ora aspetta, può annullare e poi riceve la risposta |
| File grande attraverso il tunnel (A3) | oltre 100 MB poteva essere rifiutato, e una linea che cade faceva ricominciare | a pezzi da 8 MB, riparte dall'ultimo arrivato | `a5070e5` | sì, dal tunnel: 480 MB in meno di 30 secondi; un secondo file con la linea tagliata a metà, 61 pezzi, 4 tentativi falliti, nessuno rifatto, impronta uguale |
| Scaricare un progetto intero (E7) | un file alla volta | un file ZIP, preparato mentre parte | `15964e6` | su localhost il pulsante parte; il file non è stato riaperto |
| Lingua delle pagine Immagini, Video, Remoto e LAN (H1) | in inglese | titoli, voci, campi e avvertenze in 25 lingue | `15964e6`, `2ed76e2` | sì, su localhost: restano alcune frasi in inglese (H1) |
| Codice sbagliato in una risposta (D12) | un nome scritto in due modi o uno spazio mancante, e nessuno lo diceva | Ganjalf rilegge il codice senza eseguirlo e lo fa correggere una volta | `2fca537` | sì, su localhost: riga rotta trovata e corretta |
| Una frase con due nomi preceduti dal dollaro | mostrata come una formula illeggibile | resta una frase | `d9ea3a9` | difetto visto dal vivo |
| Banco di prova Verilog con il nome cambiato | compilato insieme a quello vecchio: errore | prende il suo posto | `d9ea3a9`, `e5f2418` | sì, su localhost: vedi «Un filtro e un contatore» |
| Correttivi linguistici nell'elenco dei modelli | si potevano scegliere, e il caricamento falliva | non compaiono più | `efd7106` | sì, su localhost |
| Firmware per Arduino (E3) | non c'era | si compila nella sandbox, non si carica mai | `596a2cf` | sì, su localhost |
| Programma che si ferma su una riga ripetuta (D10) | restava a metà | viene chiuso e riscritto | `5022f58` | difetto visto due volte; dopo la correzione non si è ripresentato, quindi la ripresa non è stata vista |
| Avviso sulla memoria con Qwen a 128.000 token (B12) | giallo, in inglese, due volte | una riga grigia dice che parte degli esperti è in RAM | `3644119` | sì, su localhost |
| «Scegli cartella» con l'accesso remoto acceso (A6) | spento, con una spiegazione vaga in inglese | dice perché e che cosa fare | `68c307c` | sì, con l'accesso remoto acceso |
| Lavoro interrotto e finito dopo (D5) | «Interrotta» per sempre | l'elenco viene aggiornato dal modello, a cui è chiesto una volta | `fbacce1` | non ancora |
| Contesto pieno (D6) | i risultati nuovi si buttavano, quelli vecchi restavano | si accorciano prima i vecchi | `020a025` | sì, su localhost a 16.000 token: arrivati 4 risultati su 4, prima 2 |
| Attesa prima di ogni risposta in una chat lunga (B5) | 9.523 token riletti, 22 secondi | la rilettura si fa subito dopo la risposta | `608bcbf` | sì, su localhost: 17 token riletti, 0,2 secondi |
| Pannello delle impostazioni di esecuzione (H1) | in inglese | etichette in 25 lingue; le spiegazioni lunghe no | `617bc8c` | sì, su localhost |
| Agenti di un piano (G1) | solo terminale e file | anche calcolo, simulatori, firmware e CAD | `0de4a29` | sì, su localhost: filtro simulato, partitore calcolato, il revisore ha rifatto i conti e trovato due resistenze migliori; circa dieci minuti |
| Caricamento a pezzi e proprietario (A12, A13) | la fine non ricontrollava di chi fosse; due inizi insieme potevano superare i limiti | stesso controllo dell'accesso di ogni richiesta, anche sulla destinazione; ammissione una alla volta | `55c9558` | no: test sul server intero |
| Numeri controllati sulla pagina (C10) | segni, unità e prefissi persi | uguali solo se si convertono esattamente; nel dubbio «non chiaro» | `0aab3d9`, `a99eb67` | sì, con Qwen vero su un documento inventato: vedi sotto |
| Oggetti di casa rifiutati come fossero strutture | un gancio per uno zaino: «non posso dimensionarlo» | la regola parla di gru e paranchi; mensole e ganci si calcolano, con la prova da fare prima di usarli | `0581eed` | sì, su localhost: gancio calcolato, disegnato e con la sua relazione in circa 11 minuti |
| Forme già disegnate per il CAD (G2) | il modello disegnava una mensola angolo per angolo, a mente | mensola, gancio, scatola con coperchio, piastra, anello: si danno le misure | `08dd9ff`, `81cb5d1` | il modello non le ha usate e ha disegnato a mano; ora la guida comincia da lì, da rivedere |
| Da dove viene una risposta (C5) | non si vedeva | una riga: documenti, web, tutti e due, o niente trovato | `1789350` | sì, su localhost e dal tunnel |
| LibreOffice nella sandbox | si chiudeva all'avvio (proprietario) o restava fermo (ospite) | converte i documenti in tutti e due i casi | `4f8b7de`, `b083e70`, `e0853b9` | sì: proprietario su localhost e ospite dal tunnel, Word in PDF di una pagina. All'ospite venivano offerti anche tre file interni di LibreOffice: corretto |
| Comando scaduto | segnato «Completato» | segnato come errore | `181f5f4` | difetto visto dal vivo; da rivedere |
| Avvisi della chat (H1) | in inglese: «Loading a model…», «No model loaded», «Context limit reached» | 36 avvisi in 25 lingue, tradotti in un punto solo | `63f3e1d` | in parte, su localhost |
| Per cento moltiplicato due volte per cento | 400% al posto di 4%, senza dirlo | il risultato resta, con un avviso | `63f3e1d` | difetto visto dal vivo: il modello se n'era accorto da solo; da rivedere |
| Frequenza senza 2π | «666.667 1/s»: un revisore l'ha presa per hertz e ha dato per giusto un taglio sei volte più alto | lo strumento dice che sono radianti al secondo | `301fd25` | difetto visto dal vivo; da rivedere |
| Documento sostituito durante una chat (C8) | alla stessa domanda rispondeva con i valori vecchi, dicendo che erano quelli giusti | i passaggi superati non gli vengono più dati, e l'avviso sta accanto alla domanda | `a8855ce`, `e0853b9` | la prima correzione, un avviso nelle istruzioni, **non è bastata**: rivista dal tunnel, valori vecchi. La seconda sì, su localhost e dal tunnel, nella stessa chat della prova fallita: valori nuovi, e dice che cosa è cambiato |
| Un documento del progetto cercato fra i file della chat | «nessun risultato», come se il file ci fosse: tre tentativi a vuoto | «quel file qui non c'è», con lo strumento giusto da usare | `a8855ce` | difetto visto dal tunnel; da rivedere |
| Unità scritte a parole nel calcolo | «giorni» o «in dB» facevano perdere tutto il conto | giorni, ore, minuti, livelli in dB | `1b05235`, `31a58b6` | difetti visti dal vivo; da rivedere |
| Programma Arduino con una soglia dichiarata e mai usata | descritta all'utente come una protezione | il compilatore la nomina, e lo strumento dice di non prometterla | `244352a` | difetto visto dal vivo; da rivedere |
| Aggiornamento interrotto a metà e riportato indietro (H5) | ripartiva con metà della versione nuova | la reinstallazione viene rifatta | `cce1125` | no: script vero e installatore finto |
| Gradi per watt nel calcolo | 1,05 W × 50 °C/W dava 66,16 °C, senza dirlo | 52,5 | `50b11f0` | difetto visto dal vivo in cinque prove; da rivedere |
| Strumento non riuscito | sulla riga c'era scritto «Completato» | «Errore», come nel gruppo che la contiene | `e0853b9` | difetto visto dal tunnel; da rivedere |
| Accesso remoto fermato mentre aspettava l'indirizzo | «Il tunnel precedente non si è potuto fermare», ma era fermo | chi arriva secondo aspetta l'esito del primo | `b27abdc` | difetto visto dal vivo, riprodotto in un test; dopo la correzione da rivedere |
| Pezzo da stampare in 3D chiesto in una chat qualunque (G2) | tre minuti di geometria a mente, un pezzo fatto a mano, note di montaggio inventate | conto, modello 3D controllato e relazione Word da una frase sola | `7957f7f`, `0863387` | sì, su localhost: vedi sotto |

## 31 dicembre

Sul PC è installato `cd5e6413` dalle 07:40. Automatiche e dal vivo sono tenute separate.

| Che cosa | Prove automatiche | Dal vivo |
|---|---|---|
| **Ricerca nelle dispense, quarta misura (C7)** | – | **35 su 40 (87,5%)**, a lettura finita: soglia dell'85% superata, margine no. Cinque mancate, tutte di recupero |
| Le stesse domande nell'uso normale (C7) | – | 36 risposte giuste, 3 in parte, 1 sbagliata; la pagina esatta è citata in 26 |
| Cartella copiata dal PC di chi è collegato da fuori (A15) | sì | dal tunnel, con un account nuovo: sottocartelle, sostituzione, copia dei file e uso in chat. La cartella è stata data alla pagina da uno script al posto della finestra del sistema: la scelta a mano non è ancora vista |
| **Il progetto in una cartella dell'utente, scelta dal browser (A16)** | 19 contro il server vero, 6 sulle regole, 1 in un Chrome vero | no: serve la finestra del sistema, quindi una persona |
| **Un salvataggio dell'utente coperto da Ganjalf, nel browser e nel programma (A18)** | l'utente salva, e il programma o la pagina cadono, prima di ogni passo: 36 prove. Resta un momento che il browser non permette di chiudere, dichiarato | no |
| Copie di sicurezza buttate prima dei sette giorni (A19) | 5 | no |
| Conferme per comandi che guardano soltanto (D31) | 55 | superata su `cd5e6413`: stessa richiesta di prima, nessuna conferma |
| Nome di file che comincia con un numero, preso per una pagina (C11) | 1, cade sul codice di prima | no |
| Hub modelli e Connessioni in 25 lingue (H1) | sì | no |
| Tombola: conto, foglio e locandina (G6) | – | **non superata**, localhost, `cd5e6413`: conti e formule giusti, ma la locandina è stata guardata a metà e data per vista tutta |
| Canzoncina e copertina (F13) | – | **non superata**, dal tunnel, `cd5e6413`: copertina giusta, ma della canzone solo le parole |
| Canzoncina in una chat qualunque (F13) | – | **non superata**, localhost, `48c77e7c`: la canzone c'è e si ascolta, ma il modello della chat non è tornato e la risposta si è interrotta |
| La stessa canzoncina, dopo la correzione (F13) | 30 | superata, 7 su 7, localhost, `9f0d10c3`: due minuti, volume misurato, Qwen tornato da solo; dal tunnel non ancora |
| Creative Studio nella barra, «Installa tutto» e «Installa selezionati» (F15) | 13 | no; in un Chrome vero, su un'installazione di prova, due applicazioni installate; sul PC del proprietario la pagina è stata vista, senza installare |
| Disegno ad acquerello chiesto a parole (F14) | 18 | superata, 5 su 5, localhost, `48c77e7c`; dal tunnel non ancora |
| Uscire da un dispositivo non chiude gli altri (A17) | 4 | no |
| Pagina guardata intera, e com'è stampata (D33) | 11, con un browser vero | no |
| La richiesta di permesso dice quale immagine o video (D32) | 1 | no |
| Altezza delle viti disegnata da Ganjalf sotto la risposta (F12) | 9, sulle misure del pezzo vero | no |
| `Core zoo` rosso da due giorni (H2) | tutto verde su `90591165`: 34 riusciti, nessun rosso, nessuno in corso | – |

I particolari della misura, compresi i risultati precedenti e le due correzioni fatte all'elenco prima di cercare, sono in [COLLAUDO_PC.md](engineering-studio/COLLAUDO_PC.md).

## 30 dicembre

Versioni installate: `36b78d99` la notte, `7913669d` alle 15:07, `41b1602b` alle 15:58, `afa9a38f` alle 16:49, `6222297f` alle 18:11, `29291395` alle 21:10, `ede9c60e` alle 21:55, `b4ee7df3` alle 23:09, `3288e50e` alle 00:05 del 31, `30533b50` alle 00:56, `250576e3` alle 01:21. La mattina le prove sono passate dal tunnel, con l'account di prova; il pomeriggio su localhost, perché serve un nuovo accesso. Dopo l'aggiornamento delle 15:07 Cloudflare ha creato un indirizzo e in dieci minuti non l'ha pubblicato; dopo quello delle 15:58 ce ne ha messi circa otto; dopo quello delle 16:49 due avvii di fila sono falliti allo stesso modo (riga A14).

| Che cosa | Prima | Adesso | Commit | Prova dal vivo |
|---|---|---|---|---|
| Programma per una scheda (E18) | «si compila» | gira su una scheda simulata, con prove scritte per quel dispositivo | `7536d740` | sì: quattro prove scritte dal modello senza che nessuno le chiedesse, superate alla seconda e rilette a mano |
| Collegamenti elettrici (E17) | giudicati dal modello | la corrente viene seguita in ogni stato; corti, parti senza alimentazione e piedini sovraccarichi sono rifiutati | `1cd43a2d` | sì: due rifiuti giusti, poi i fili giusti |
| Disegno di quei collegamenti (E20) | rifatto dal modello a trattini e frecce, con un cortocircuito, sotto il titolo «esattamente questi, verificati» | lo fa Ganjalf dai fili controllati, con la tabella; un disegno fatto a mano viene fatto correggere | `81010da8` | sì: una luce per le scale, sette minuti, immagine e tabella dei fili controllati, programma con cinque prove superate; riletto a mano, non c'è niente da correggere |
| KiCad (E2) | non c'era | schema dagli stessi fili, controllo elettrico, PDF, scheda e Gerber | `cb5c9abf` | no: KiCad non è installato sul PC. Provato con KiCad 9.0.3 in una macchina di prova, dentro la stessa sandbox |
| Due staffe da stampare (G2, E19) | dal tunnel, quattro tentativi in sette minuti e niente | conto, staffa e file in circa tre minuti | `dd5ad53b` | sì, su localhost. La posizione delle viti era descritta male: corretto in `26daf6e5`, da rivedere |
| Conferme inutili (D11) | creare un file nella cartella di lavoro chiedeva, a volte tre volte | non chiede. Chiede ancora chi cambia un file che c'è, scrive fuori, segue un collegamento o tocca le istruzioni degli agenti | `0bedff40`, `d40cc398`, `4bc136f6` | sì: quattro lavori, nessuna conferma |
| «(su 255)» preso per un comando (D18) | fermato | passa; 28 programmi e 25 comandi pericolosi restano fermi come prima | `245ef160` | sì |
| Benchmark: risposte sbagliate giudicate giuste (D21) | «−10 dB» valeva per «10 dB» | segni, unità, negazioni e contraddizioni; nel dubbio decide una persona | `913846f1` | non serve: 38 risposte mai viste, nessun sì e nessun no sbagliato |
| Pagine citate (C11) | «50mA a pagina 3» dava anche pagina 5 | l'elenco finisce al primo numero che è altro | `8c7d8fb8` | no |
| Lavoro finito senza una parola (D19) | venti minuti, e nessun file né messaggio | il modello viene rimandato al lavoro una volta | `f236b0b0` | non si è ripresentato |
| File che la risposta dice pronti (D20) | in una scheda chiusa, molto più su | sotto la risposta | `88b42b34` | sì |
| Avviso del motore da aggiornare (D23), dispense in attesa (D24) | offerto anche a un ospite; il numero non si vedeva in coda | solo al proprietario; il numero si vede | `c815a868` | sì |
| Pulsanti sotto codice, tabelle e file; errori dell'accesso remoto (H1) | in inglese | in 25 lingue | `e790b4c7`, `81010da8` | i pulsanti sì, gli errori no |

| Ripensamenti lasciati nella risposta (D25) | nomi dati e negati per trenta righe, in un riassunto a memoria | la risposta viene fermata lì e ripresa da prima: il modello cerca, o dice che cosa non sa | `41b1602b`, `7c4088b4` | sì: nello stesso riassunto da decine a quattro; in due richieste nuove, nessuno |
| Film fermo dopo la musica (B16) | se Qwen l'aveva caricato un ospite, il film del proprietario si interrompeva, con un messaggio che dava la colpa a un riavvio | il modello torna anche mentre una risposta lo aspetta | `ba415b3d` | sì, su `afa9a38f`: Qwen caricato dall'account di prova, una musica chiesta dal proprietario, la risposta arrivata in fondo |
| Di che cosa è fatto un film (F2) | «mixati con SoundCraft», ed era FFmpeg | l'elenco viene dalle registrazioni | `d55982dd` | sì: un video di auguri di 15 secondi da una frase, con quello che dice confrontato con le registrazioni |
| Accesso remoto che non parte (A14) | dopo dieci minuti un tunnel già collegato veniva buttato via | aspetta mezz'ora: altri utenti segnalano nomi comparsi dopo 22 minuti | `b287eac5` | in parte: il primo avvio ha funzionato, ma in quattro minuti |
| Pagina web lunga (D26) | ferma a 16.000 caratteri, senza modo di avere il resto; Wikipedia rispondeva «troppe richieste» | si legge a parti fino in fondo; a Wikimedia Ganjalf dice il suo nome | `24180cfb` | sì: una voce di Wikipedia e un libretto di 123.000 caratteri, un minuto; la domanda di prima, senza, ne aveva chiesti 41 |
| Avviso alla fine di ogni caricamento (H1) | in inglese | in 25 lingue, con i numeri | `ba415b3d` | no |

**La sera, dopo una seconda revisione indipendente.** Prove automatiche e prove dal vivo sono tenute separate: «superata» vuol dire vista dal vivo, con i criteri scritti prima.

| Che cosa | Prove automatiche | Dal vivo |
|---|---|---|
| **Sicurezza: un comando sotto un commento non chiedeva (D27)** | 144, di cui 85 cadono sul codice di prima; le 7.129 dei comandi verdi | superata su `ede9c60e`: il `rm -rf` sotto «# pulizia» aspetta, i file nuovi non chiedono |
| «Controlla le fonti» nascondeva i fatti detti in prima persona (C12) | più di 200 frasi in sei lingue | prima prova **non superata** (una frase vera su due pagine «non è chiaro»); causa corretta; superata su `b4ee7df3` |
| La regola sui ripensamenti fermava racconti e poesie (D25) | 68 | prima prova **non superata** (un monologo spezzato a metà); corretta; superata su `b4ee7df3` con un'altra richiesta |
| **Sicurezza: uno script avviato da un comando non veniva letto; e un `.txt` eseguito nello stesso comando non chiedeva più, errore mio di `bfcea591` (D30)** | 191, di cui 108 cadono sul codice di prima | superata su `30533b50`: lo script aspetta, i file nuovi no; negato, la cartella resta |
| Formule di un foglio appena fatto, rilette dal file (E23) | 29 | non ancora vista: nella prova dopo la correzione il foglio era già giusto |
| Conferme per comandi che sarebbero stati rifiutati comunque, per guardare un PDF o un avviso appena fatto (D11) | 45 | i comandi: superata su `250576e3`. PDF e avvisi: non ancora visti dopo la correzione |
| Aggeggi chiesti con parole comuni (E22) | 2, più quelle dei fili | pastiglia della nonna, su `29291395`: **non superata**, fili mai controllati. Finestra che resta aperta, su `ede9c60e`: 7 su 7 in meno di sette minuti. Cancelletto, **dal tunnel**: 7 su 7 in diciotto. Pollaio, **dal tunnel**, su `b4ee7df3`: 9 su 9 in quindici |
| Luce che lampeggia dopo una lunga attesa (E18) | 1 con il compilatore vero, cade sul codice di prima | no: l'errore è uscito da una prova automatica |
| Appunti del modello, in inglese, dentro la risposta (D28) | 2 | difetto visto dal tunnel; la correzione no, non si può far capitare a comando |
| Supporti da stampare (F12) | 3 | fioriera, **dal tunnel**: parziale, dietro il bordo non ci stava. Cassa acustica, su localhost: parziale, ci sta, ma mancano l'altezza dei fori e i nomi giusti dei file. Gancio per la canna, su localhost, `3288e50e`: non superata, il rotolo non ci sta dietro il bordo. Gancio per una ruota, su localhost, `30533b50`: parziale, 7 su 8, ci sta; manca l'altezza delle viti |
| Una richiesta che attraversa le suite (G6) | 4 | lucina, volantino e video, su localhost: parziale, 6 su 7. Conto, foglio e cartello, **dal tunnel**: parziale, un numero sbagliato nel testo e uno slogan inventato. Cena di classe, **dal tunnel**: non superata, conti giusti ma il foglio è un PDF senza formule e l'invito un testo. Gita, su localhost, `3288e50e`: non superata, una formula del foglio prendeva una cella vuota. Compleanno, su localhost, `30533b50`: parziale, 7 su 8, due conferme per togliere i suoi file di prova |
| Libreria (D22) | 2 | superata su `b4ee7df3` |
| Accesso remoto che tarda (A14) | 2 | superata: indirizzo pubblicato dopo circa dieci minuti e mezzo, quando prima si sarebbe arreso |
| Revisore dello storyboard che leggeva «8.030» come otto (F11) | 1 | no |
| Accesso senza chiave in 25 lingue (H1) | sì | visto in italiano |
| Benchmark delle dispense (C7) | – | quel giorno non eseguito: restavano pagine da leggere. Fatto il 31 |
| Account davvero nuovo dal tunnel (B2), telefono vero (A9) | – | non eseguiti |

**Dal tunnel, la mattina.** Un programma con la sua guida e un volantino con un filmato: riusciti. Le staffe no (riga sopra). Lo stesso account aperto insieme dal tunnel e dal PC: chi non ha scritto vede la risposta arrivare parola per parola, in tutti e due i versi, e lo Stop dato dal tunnel ferma la risposta chiesta dall'altro. Erano però due schede dello stesso computer: un telefono vero manca.

**Che cosa non ha funzionato.** Tre tentativi di migliorare il modo di scrivere del modello, con la regola scritta prima di provare. Il ragionamento al massimo contro le parole storpiate: 7 contro 10 e 9, non decide, e i ripensamenti sono peggiorati. Min P a 0,05 contro le parole storpiate (D9): nessun miglioramento, 9 in un solo riassunto contro un limite di 7. I due correttivi erano caricati davvero: lo dice il log del motore. Una regola di scrittura contro i ripensamenti lasciati nella risposta (D25): da 7 a 2 in cento domande, ma almeno 14 nel riassunto; non è entrata. Le impostazioni cambiate per provare sono tornate come prima.

**Venti risposte lunghe (D10).** Erano diciannove: una non è mai stata scritta, perché il modello aspettava una risposta. Nove rilette per intero, dieci scorrendo l'inizio di ogni paragrafo: nessuna si ripete a vuoto, tutte arrivano in fondo.

**Account e credenziali.** Sul server ci sono due account di prova, tutti e due voluti: quello usato dal tunnel e quello creato per provare un utente davvero nuovo (B2). Gli altri sono di persone. La storia pubblica del repository è stata letta tutta cercando password di prova, indirizzi del tunnel, token e nomi degli account: niente.

**Aggiornamenti del PC**, tutti con un solo segnale di arresto e server sano alla fine: `6b350fd804edd300131b604b`, da `36b78d99` a `7913669d`; `6b351be9c42a5a0013532e9e`, da `7913669d` a `41b1602b`; `6b3527eb547b540013df626b`, da `41b1602b` a `afa9a38f`; `6b353b25f33ece001401a9ba`, da `afa9a38f` a `6222297f`; `6b3565407240770014900db4`, da `6222297f` a `29291395`; `6b356fa6c42a5a0013535de4`, da `29291395` a `ede9c60e`; `6b3580f2a6464f001205b647`, da `ede9c60e` a `b4ee7df3`; `6b358e2ac42a5a0013536d4e`, da `b4ee7df3` a `3288e50e`; `6b359a2f547b540013dfa62b`, da `3288e50e` a `30533b50`; `6b359ff504edd300131baaa7`, da `30533b50` a `250576e3`.

**Controlli su GitHub**, letti lavoro per lavoro: `7913669d` 43 riusciti e nessun rosso, uno annullato dall'invio seguente; `41b1602b` 47 riusciti, nessun rosso, tre di `Core zoo` ancora in corso all'ultima lettura; `afa9a38f` 46 riusciti, nessun rosso, due di `Core zoo` ancora in corso; `6222297f` 58 riusciti, nessun rosso, quattro in corso; `e9bc08a7` 51 riusciti, nessun rosso, uno di `Core zoo` in corso; `642e6d84` 46 riusciti, nessun rosso, tre di `Core zoo` in corso; `29291395` 45 riusciti, nessun rosso, tre di `Core zoo` in corso; `ede9c60e` **un rosso**: una prova cercava nel codice le scritte dell'accesso senza chiave, spostate nelle traduzioni. La prova ora le cerca lì, e verifica le stesse cose; `b4ee7df3` 47 riusciti, nessun rosso, cinque in corso all'ultima lettura; `3288e50e` 44 riusciti, nessun rosso, tre di `Core zoo` in corso; `30533b50` **due rossi**, letti: «Unsloth API & Auth» per un'attesa scaduta di `/v1/embeddings`, verde rilanciando lo stesso commit; una prova che contava le letture di tutti i file ne ha contata una di un altro filo, e ora conta solo le sue (senza la memoria che controlla cade ancora); `250576e3` **un rosso**: una prova nuova conosceva una sola delle due frasi con cui `sudo` viene rifiutato. Il commit dopo cambia solo quella prova e i documenti.

## 29 dicembre

Versioni installate: nel pomeriggio `bb906cab`, la sera `f0a4b100`, `0c29d739` e `25f3be76`, nella notte `5e7cd921`, `ff5ee5bc`, `4af988ad` e, per ultima, `36b78d99`. Tutte le prove sono su localhost: il tunnel è spento e serve un nuovo accesso, quindi quello che riguarda il collegamento da fuori non è stato riprovato.

| Che cosa | Prima | Adesso | Commit | Prova dal vivo |
|---|---|---|---|---|
| Ricerca nei documenti con due account insieme (B4) | 10–12 secondi: il modello di chat occupava tutta la scheda e il riordino finiva sul processore | dove c'è posto sulla scheda, 20 ricerche su 21 sotto i 2 secondi | `3acc6940` | la velocità sì, la correzione no: su questo PC la quota scelta dal proprietario (90%) teneva già libero più di quanto la correzione chiede. Quando altri programmi tengono la scheda, Qwen parte con meno strati (19 token al secondo invece di 32–33) e il riordino torna sul processore |
| Messaggio in coda dietro una domanda (D15) | partiva come se la risposta ci fosse stata, e la domanda si richiudeva | aspetta e lo dice; riparte da solo | `b6d47605`, `d5e752a3` | sì |
| Programma lungo rifiutato come lettore di credenziali (D16) | due volte lo stesso programma per i backup | letto per intero; i casi pericolosi restano rifiutati | `fb22b304` | sì: scritto, provato, un errore vero trovato e corretto dal modello |
| Conferme inutili (D11) | un programma di più righe, o che scrive un testo di più di 2.048 caratteri, chiedeva sempre | giudicato per quello che c'è scritto | `bb906cab`, `bec5fa77` | il primo sì, il secondo no |
| Conferma di una modifica a un file (D11) | la chiamata in JSON | il file, il testo tolto, il testo messo | `78f885c6` | no |
| Domande fatte insieme su pochi documenti (C7) | le ultime quattro di otto rifiutate come ripetizioni | contano una volta sola | `bec5fa77` | sì: otto risposte giuste su otto, comprese due cose che nei documenti non ci sono |
| Risposta che aspetta spazio dietro una chat lunga (B13) | quattro minuti di «Elaborazione» | dice quante risposte ha davanti | `bec5fa77` | difetto visto dal vivo; correzione no |
| Musica più bassa in un film (F4) | il livellamento finale la riportava dov'era | si sente più bassa anche dove c'è solo musica | `0f6dc44a` | sì: «abbassala di circa un terzo», da −17,5 a −20,9 LUFS misurati sul film consegnato, senza una seconda approvazione |
| Scritte chieste animate e rimaste ferme (F7) | il messaggio finale le diceva animate | lo strumento lo dice prima dell'approvazione | `6e6e6b68` | sì: fermate e rese animate in tutte le scene, viste nei fotogrammi |
| Scena senza la ripresa che la sua descrizione nomina (F2) | il film apriva su nero e il controllo lo promuoveva | lo storyboard viene rifiutato e dice quale materiale manca | `e49ae881` | difetto visto dal vivo; correzione no |
| Film finito e consegnato (D17) | nella chat solo il percorso scritto | una scheda da aprire o scaricare | `cdb8035e` | sì: musica, missaggio, PDF e un film |
| Conferme prima di togliere un modello (H1) | in inglese per tutti | in 25 lingue | `78f885c6` | no |
| Chat lunga riletta da capo a ogni messaggio (B13) | tre minuti per 69.000 token | si rilegge solo quello che è nuovo | `b73752e6`, `a3590e4f`, `f0a4b100` | sì: 154 token in 1,6 secondi in una chat di 79.500; 33 su 10.249 nell'account ospite |
| PDF appena fatto, da guardare prima di consegnarlo | non si apriva: «non è un'immagine» | si guarda pagina per pagina | `d086fc03` | sì: il modello l'ha guardato da solo, due volte |
| Conti in euro | «unità sconosciuta» | €/kWh, € al giorno | `1dcd2dea` | no: nella prova il modello ha fatto il conto in Python |
| Codice VHDL che si ferma (E15) | l'errore senza la riga | la riga e la regola sulle larghezze | `658f7e84` | sì, prima della correzione: radice quadrata a 16 bit, tutti i 65.536 valori giusti, in circa un'ora |
| Musica scritta nota per nota ed effetti di SoundCraft (F8) | Ganjalf diceva solo «montaggio e missaggio», e un compressore cercato non si trovava | dice anche delle note, e la ricerca trova gli effetti | `3faff8ac` | con SoundCraft vero, fuori dal PC: le note scritte sono quelle misurate nel file. Dal vivo, sulla versione di prima, un mp3 di un minuto con le campanelline da una frase sola |
| Ritocchi al solo formato verticale di un film (F1) | per scurire un cartello si cambiava anche il film principale | la variante ha il suo aspetto | `94b517b5`, `5e7cd921`, `a51e47ae` | in parte: su `5e7cd921` il film principale non è stato toccato, ma il ritaglio non ha passato il controllo (riga sotto) |
| Revisore del film che boccia scene mai toccate (F4) | cambiato un solo cartello, quattro bocciature di fila, ognuna per una scena diversa | un fotogramma identico a uno già promosso non si rigiudica; chi boccia dice quali; una scena non toccata tiene lo stesso ritaglio e i fotogrammi verticali si vedono grandi il doppio | `c647a871`, `6ae48e1e`, `511f08d2` | sì: cartello cambiato e film consegnato al primo tentativo, un quarto d'ora invece di 39 minuti |
| Un altro account accanto a una chat piena di immagini (B15) | più di dieci minuti di coda, con il motore spesso fermo | risponde subito: ogni immagine prenota il suo peso vero, non il massimo | `25f3be76` | sì: due risposte intere in meno di 50 e di 30 secondi |
| Risposta fermata mentre scrive un programma (D14) | il pensiero in inglese compariva nella risposta, con le sue etichette | niente | `0c29d739` | sì: quattro lavori fermati, su questa versione e su `25f3be76` |
| Frase breve prima di uno strumento (D14) | non arrivava mai alla pagina | si legge | `0c29d739` | sì |
| Ripresa di un lavoro fermato per sbaglio | | «vai avanti»: riprende dal punto giusto, senza rifare i file già pronti | | sì, due volte |
| Conferme inutili (D11) | guardare quali librerie ci sono; un programma di più righe dopo `2>&1` | non chiedono più; 24 programmi pericolosi negli stessi posti chiedono ancora | `0c29d739`, `94d814f4` | non ancora: difetti visti dal vivo, correzioni provate con i test |
| Disegno di molti pezzi con le app di ArtCraft | uno schema di collegamenti da 34 passaggi rifiutato due volte, perso ogni volta il tempo di riscriverlo: il limite era 30 | il limite è 120; quello che conta è il tempo, dieci minuti, già controllato | `ff5ee5bc` | sì: 58 passaggi in una volta |
| Un aggeggio per la serra, chiesto da chi non se ne intende (E16) | in 52 minuti spesa, programma, schema e un PDF ben fatto, ma il motore collegato così non si muove, alla sonda mancano due fili e una resistenza, e il programma non è stato compilato | compilatore e simulatore di circuiti offerti anche a chi non nomina una scheda, con la regola di seguire la corrente in ogni stato | `562a5cbd` | in parte: un secondo aggeggio, una pompa, ha il programma compilato e la corrente che torna, ma al relè manca un filo e il programma non la fa mai partire. Il terzo, su `36b78d99`, ha il programma giusto e dimentica solo i due fili di alimentazione della scheda. Lo schema e il programma di un aggeggio vanno ancora controllati da chi se ne intende |
| Disegno più largo della pagina con VectorCraft | tagliato a destra: la pagina si adattava solo a ciò che la toccava | tutto il disegno | `ef914e1b` | difetto visto dal vivo; correzione provata con il programma vero, fuori dal PC |
| Anteprime delle app di ArtCraft fra i file della risposta (D17) | quindici immagini con un numero per nome accanto al PDF | solo i file fatti | `f473decb` | sì, con lo schema della pompa |
| Suggeriti della Libreria | i file del compilatore, e i pezzi di un film, accanto agli inviti e ai PDF | solo le cose utili; il resto è in «Tutti» | `017a9bce`, `95ba50dd` | la prima correzione non funzionava: cercava un nome che nessun file ha, e la prova usava lo stesso nome inventato. Visto sul PC e rifatta; la seconda sì: niente più pezzi di film né anteprime. Restano in vista i file di un progetto Arduino |
| Due sezioni «Memoria» nelle impostazioni (H1) | stesso nome, una spenta e una accesa | la seconda è «Istruzioni per tutte le chat» | `4e8ae2fd` | no |

**Le chat rilette da capo.** Le cause trovate sono quattro: una chiamata ripetuta che Ganjalf non esegue, un turno chiuso perché erano finiti i giri di strumenti, lo strumento delle immagini scoperto dopo il primo messaggio, i pensieri vecchi tolti e poi rimessi. Nella chat del film non è più successo; nell'account ospite l'ho provato con una chat nuova, aperta nelle stesse condizioni. Quale delle quattro valesse per la chat del film non lo so: il log di allora non lo diceva.

**Un limite del modello.** Nella prova della musica ha scritto che le campanelline «si sentono», guardando il disegno dell'onda: la loro traccia era nata a −39 LUFS, e alzata di 14 dB restava quasi inudibile sotto la musica. Alla richiesta di alzarle le ha rifatte, ha misurato 7 dB in più sopra i 3 kHz e ha detto di fidarsi delle orecchie, non del numero. Io non le ho ascoltate.

## Collaudo generale attraverso Cloudflare

Fatto il 28 dicembre fra le 03:55 e le 05:40, sul PC del proprietario (RTX 4060 da 8 GB), con Qwen4-35B-A3B a 128.000 token. Due sessioni separate: il proprietario su localhost, un account ospite di prova attraverso il tunnel. La LAN era spenta e non è stata provata.

| Voce | localhost | LAN | tunnel |
|---|---|---|---|
| Pagina di accesso, nessuna sessione ereditata | sì | non provata | sì |
| Dati degli altri account | | non provata | non visibili: chat, progetti, token, sezioni di amministrazione |
| 225 pagine del server senza parametri, chieste senza accesso | | non provata | 217 chiedono l'accesso, 3 non esistono, 5 aperte apposta (stato, salute, pagina iniziale, programma per i dispositivi) |
| Chat con strumenti, pagina ricaricata a metà | sì | non provata | sì, nessuna parola persa |
| Due risposte insieme, proprietario e ospite | 16–24 token/s | non provata | circa 24 token/s |
| Ospite con due richieste lunghe, il proprietario ne fa una | risposta in circa 25 secondi | | la seconda dell'ospite resta in coda, e lo dice |
| Stessa chat in due schede | | non provata | sì, stesso testo alla fine |
| File caricati (PDF e CSV), domanda che li usa tutti e due | | non provata | sì: 95,7 settimane, giusto |
| File da 105 MB | | non provata | il server lo riceve (contenuto non confrontato); oltre non provato |
| File prodotto e scaricato (Excel, 7 KB) | | non provata | sì, controllato all'arrivo |
| Modalità Piano | | non provata | sì: propone, chiede, poi esegue |
| Progetto creato dall'ospite | | non provata | sì |
| Sei domande di tutti i giorni (sotto) | | non provata | sei risposte utili su sei |
| Immagini | sì | non provata | sì a GPU libera (meno di 20 secondi); persa se la GPU era occupata, corretto |
| Isolamento: cartelle del proprietario | | | rifiutate |
| Video | | non provata | sì, il 29 dicembre: modello già sul PC, 33 fotogrammi a 832×480 in circa un minuto e quaranta, arrivato intero e riprodotto nella pagina. Qwen fa posto e Ganjalf lo dice |
| Lettura ad alta voce | | non provata | il browser di prova non ha voci: Ganjalf diceva solo «Read aloud failed.». Ora spiega la causa e indica l'impostazione. Con un modello vocale, non provata |
| Telecamera, microfono | non provati | non provati | non provati: servono davanti al dispositivo |

**Le sei domande**, scritte come le scriverebbe chiunque: una mensola che regge un peso, quanto costa tenere acceso il computer, un armadietto che scalda, una stanza da riscaldare con una stufetta, un LED bruciato, un supporto da stampare in 3D. I conti ricontrollati a mano tornano. Due difetti restano: la nota di montaggio del supporto descriveva un aggancio che il pezzo non ha, e lo schema del LED si contraddiceva sulla polarità nella stessa riga.

### Secondo giro, 28 dicembre dalle 13:34

Stesso PC, versione `3418a30`. Il proprietario su localhost, l'account di prova nel tunnel.

| Voce | Esito dal tunnel |
|---|---|
| File da 480 MB | arrivato in meno di 30 secondi |
| File da 480 MB con la linea tagliata dopo 12 secondi | 61 pezzi, 4 tentativi falliti, nessuno rifatto; riscaricato, impronta uguale |
| Primo caricamento di Qwen dall'account di prova, a memoria vuota | parte a 128.000 token. L'account lo aveva già usato: non è la prova di un account nuovo |
| «Che cosa dice la pagina 4 del file…» | pagina giusta |
| PDF rovinato | una frase chiara, nessun percorso del computer |
| Immagine chiesta in chat, modello caricato dall'ospite | fatta: chiede il permesso, scambia i modelli, Qwen torna da solo |
| Immagine chiesta in chat, modello caricato dal proprietario | non riuscita. Il rifiuto è voluto, ma il modello riprovava la stessa chiamata: ora gli viene detto di mandare l'utente alla pagina Immagini |
| Pagina Immagini a scheda libera | sì |
| Pagina Immagini a scheda occupata dal proprietario | **rifiutata subito, in inglese.** Corretto: aspetta il turno. Da rivedere |
| Il proprietario carica Qwen mentre l'ospite genera un'immagine | **rifiutato allo stesso modo.** Corretto insieme. Da rivedere |
| Richiesta sola di oltre due minuti | arrivata |
| Socket di Docker e D-Bus da un programma dell'ospite | rifiutati tutti e tre: non può nemmeno crearne uno |
| Mensola da stampare con conti e relazione Word, in una frase | riuscita: 8 mm, momento 785 N·mm e tensione 1,05 MPa ricontrollati a mano. Circa 13 minuti, quasi tutti a disegnare a mente; il primo pezzo aveva una costola staccata, vista e corretta dal modello |
| Gancio per uno zaino da 6 kg | **rifiutato** come fosse una struttura. Corretto in `0581eed`, da rivedere |
| Relazione Word convertita in PDF per contarne le pagine | **quattro minuti fermi.** LibreOffice aspettava un socket che agli ospiti è vietato. Corretto senza togliere il divieto, da rivedere |

### Un documento tolto e uno sostituito, dal tunnel

Un regolamento inventato di tre articoli, in un progetto dell'account di prova.

| Prova | Esito |
|---|---|
| Domanda sul documento | giusta, dopo tre ricerche a vuoto fra i file della chat |
| Documento tolto, chat nuova | dice che non c'è e non inventa |
| Documento sostituito, stessa chat, «E adesso?» | **valori vecchi.** Non ha cercato di nuovo. Corretto, da rivedere |
| La stessa chat, avvisata a parole che il documento è cambiato | valori nuovi, e dice che cosa è diverso |

### Una domanda con più discipline, dal tunnel

«Vorrei che un orto di 20 metri quadri si annaffiasse da solo: l'acqua sta in una cisterna a 15 metri di distanza e 2 metri più in basso, la pompa a 12 V deve andare con un pannello solare e accendersi solo quando la terra è secca…», con pompa, tubo, pannello, batteria, schema e programma per Arduino. Il 28 dicembre alle 15:03, dall'account di prova.

Una risposta completa, senza nominare strumenti. Tornano la prevalenza (12,2 m), l'energia (circa 60 Wh al giorno), l'autonomia della batteria (4 giorni) e la caduta di tensione nel cavo. Il programma è stato compilato davvero. Quattro difetti:

- promette un'isteresi, ma la soglia «bagnato» è dichiarata e mai usata: il programma non ce l'ha. Il compilatore non lo diceva; ora sì;
- appena acceso non annaffia per le prime sei ore, e non lo dice. Ora lo strumento ricorda di controllare i primi minuti;
- la velocità dell'acqua nel tubo è scritta «circa 1 mm/s»: sono circa 5 cm/s. La conclusione, attrito trascurabile, non cambia;
- tre parole storpiate.

Il primo calcolo è andato perso perché l'unità era scritta «giorni». Corretto.

## Tre rilievi di una revisione indipendente

Arrivati il 28 dicembre su `3418a30`. Tutti e tre erano fondati.

1. **Fine di un caricamento a pezzi non legata a chi lo ha iniziato.** L'identificativo è casuale, quindi serviva conoscerlo. Corretto in `55c9558`. *Provato davvero*: server intero, con il suo vero accesso, tre account e file inventati; dieci di questi test falliscono con il codice di prima. *Non provato*: dal tunnel con due account.
2. **Limiti superabili con due inizi nello stesso istante.** Corretto in `55c9558`. *Provato davvero*: richieste contemporanee, una ammessa e una respinta con 429, spazio rispettato, nessuna riserva rimasta.
3. **Segni, unità e prefissi persi in «Controlla le fonti».** Corretto in `0aab3d9`. *Simulazione*: un finto modello che dice sempre «sostenuto». I tre casi segnalati (−47 e +47 °C, 5 e 9 A, 100 Ω e 100 kΩ) non passano più, 23 conversioni giuste sì, nei due versi. *Non provato*: con Qwen vero dopo la correzione, e su dispense vere. Il risultato di prima, 30 su 30, valeva su frasi senza questi tranelli.

### Seconda revisione, su `00e16b6`

La correzione dei caricamenti è stata confermata da chi l'ha rivista, in isolamento e con account simulati. In «Controlla le fonti» restavano quattro sì sbagliati, tutti riprodotti e corretti in `a99eb67`:

| Rilievo | Prima | Adesso |
|---|---|---|
| «- 47 °C», con lo spazio, contro «+47 °C» | sostenuto | negativo dopo «è», «di», «a», «=»; altrove non chiaro; fra due numeri è un intervallo |
| Aumento di 5 °C contro aumento di 278,15 K | sostenuto | 5 °C in più sono 5 K in più, 5 °C di temperatura sono 278,15 K; se il testo non dice quale dei due, da verificare |
| Una citazione che non contiene il numero | sostenuto se il numero era altrove nella pagina | la citazione deve contenere ogni quantità, riferita alla stessa cosa: nominale non è massima |
| 1e999 uguale a 1 A o a 3e999 A | uguale | un numero che non si può rappresentare non conferma mai niente |

*Simulato*: 14 test con un modello finto che dice sempre sì, scritti prima della correzione e falliti con il codice di prima. Un test vecchio è cambiato: «25 °C» e «298,15 K» senza altre parole erano dati per uguali, ora sono da verificare.

*Reale*, con Qwen su localhost e una scheda inventata, versione `a99eb67`: 18 frasi, 9 giuste e 9 sbagliate. Nessuna sbagliata sostenuta. Otto giuste confermate; la nona, 0,47 µF per 470 nF, è stata detta «un'altra cosa». Rifatta con `136f305`, lì l'esito è «non è chiaro», e nient'altro è cambiato.

*Su dispense vere*, dall'account di prova: una risposta sola, con tre frasi che nominano una pagina. Nessuna sostenuta a torto. Di due diceva «quella pagina non è stata letta»: il modello l'aveva aperta con lo strumento delle pagine, che il controllo non contava. Corretto in `014ea87` e rivisto: le pagine ora sono lette, e le tre frasi restano su «non trovato» o «non è chiaro», perché la formula di cui parlano nel PDF è un'immagine. Le formule, quindi, non le controlla. Tre frasi sono poche: non è una misura.

Non è una garanzia: se il modello sbaglia sulle parole e non sui numeri, il controllo dei numeri non lo vede.

### Terza revisione, su `45a5e5a`

Tre difetti, tutti riprodotti con un test che falliva prima della correzione. Il primo l'aveva introdotto una correzione dello stesso giorno.

| Rilievo | Prima | Adesso | Commit |
|---|---|---|---|
| Temperature nel calcolo | 300 K chiesti in °C davano 300 | temperatura e differenza sono distinte da come il valore è costruito, non indovinate dal risultato; se può essere tutte e due, le mostra tutte e due | `ed3e8f9` |
| «Controlla le fonti» (C10): la citazione | segni, prefissi e unità potevano venire da un altro punto della pagina, e un numero giusto da un'altra grandezza | la citazione è cercata nel testo esatto e i numeri valgono solo in quel frammento; se accanto c'è una grandezza rivale, «non è chiaro» | `a86bfb9` |
| Documento sostituito (C8): il singolo passaggio | una ricerca che trovava la parte non cambiata nascondeva il vecchio 5 A, che restava nel contesto anche dopo aver letto 9 A; le pagine aperte non erano guardate | ogni passaggio e ogni pagina aperta è confrontato da solo con il documento di adesso; quello superato esce, con la sua immagine, anche se il nuovo è già stato letto | `b8b10cd` |
| «Controlla le fonti» e il documento sostituito (C8, C10) | confermava 5 A con la vecchia citazione | chiede al server quali passaggi esistono ancora prima di giudicare, alla fine, e prima di mostrare di nuovo un esito salvato; se non ne resta nessuno: «Il documento è cambiato dopo essere stato letto qui» | `b8b10cd` |

*Simulato*: 152 test sul calcolo, e 20.000 espressioni a caso senza gradi Celsius identiche a prima; 26 sul controllo delle fonti, nessuno tolto; 19 sui documenti sostituiti: parte non cambiata, nuovo già letto, pagina aperta con immagine, pagina senza testo, figura cambiata sotto lo stesso testo, tagli spostati, altri documenti, altro progetto.

*Reale*, con Qwen su localhost, versione `b8b10cd`, PDF inventato di due pagine passato da 5 A a 9 A con la pagina dei 24 V uguale: letti ricerca e pagina, «5 A» confermato; sostituito il file, l'esito salvato non compare più e rifatto dice che il documento è cambiato; chiesta solo la tensione, risponde 24 V e avvisa da solo che la corrente ora è 9 A; chiesta la corrente senza cercare, 9 A. La frase «9 A invece di 5 A» non è sostenuta, perché 5 A nella pagina non c'è più: prudente, non sbagliato.

*Non provato*: tutto questo dal tunnel e dall'account ospite. La conversione «in degC» con il modello: ha fatto la sottrazione da sé, 26,85 °C, giusto.

*Limiti che restano*:
- Le risposte già date non vengono riscritte: il vecchio valore resta nel testo della conversazione, e il modello lo vede accanto all'avviso.
- Una pagina aperta prima di questa versione e fatta solo di immagine non porta la versione del documento: non si può dire se è cambiata, e resta.
- Un passaggio letto in un progetto e tolto da lì vale ancora se lo stesso file, con lo stesso testo, è in un altro progetto dello stesso account.
- «Controlla le fonti» ricontrolla l'esito salvato a ogni messaggio, quando si torna alla pagina e quando cambiano le fonti del progetto; non mentre la pagina resta ferma e il file cambia da un altro dispositivo.
- Il confronto delle grandezze guarda le parole vicine al numero. Non capisce il significato: nel dubbio dice «non è chiaro», e può ancora sbagliare.

### Quarta revisione, su `d0fb030`

Le tre correzioni reggono. Un difetto nuovo, riprodotto e corretto in `40516ca`: un passaggio trovato con la ricerca era cercato in tutto il documento, non nella sua pagina. Una frase spostata da pagina 3 a pagina 7 continuava a confermare pagina 3.

Adesso la pagina va con il passaggio, nella chat e da «Controlla le fonti» al server. Un documento senza pagine si cerca ancora intero; un passaggio letto con una pagina, se il documento ora non ne ha, non vale più. Fra due documenti con lo stesso nome decide quello del progetto in uso.

*Automatico*: 24 test sul server, di cui 4 falliti con il codice di prima (frase spostata, documento senza pagine, nome cambiato o uguale altrove, domanda della pagina web), e 27 su «Controlla le fonti», compresa la lista degli esiti salvati.

*Reale*, con Qwen su localhost, versione `5e409af`: PDF inventato con «5 A» a pagina 1, poi sostituito da uno con 9 A a pagina 1 e la vecchia pagina, identica, a pagina 3. «5 A, pagina 1» confermato prima; dopo, l'esito salvato non compare più e rifatto dice che il documento è cambiato. Alla domanda sulla pagina 1 risponde 9 A, e aggiunge da solo che pagina 3 dice ancora 5 A.

*Non provato*: dal tunnel e dall'account ospite.

## Lo sfondo del colore del tema

Richiesta del proprietario. Lo sfondo iniziale era blu per tutti, anche con un tema rosso o verde. I colori sono 24: quello standard, blu, e 23 altri.

- **Una sola immagine.** Il browser ne cambia i blu verso il colore del tema e lascia le luci dorate; il blu è il file com'era. Nessun file in più da scaricare, nessun servizio esterno. Colorarla costa circa 70 millisecondi, fuori dal filo principale, e poi resta salvata nel browser per quell'account.
- **Automatico, tuo, nessuno.** Il cambio di colore cambia solo lo sfondo automatico. Un'immagine dell'utente e la scelta di non avere sfondo non si toccano mai. In Impostazioni > Aspetto c'è scritto quale dei tre è in uso, e «Abbina al tema» riporta quello automatico con un clic, su tutti i dispositivi dell'account.
- **Prima configurazione.** Tutti i 24 colori invece di 8, con la spunta su quello scelto e il suo nome accanto, anche con le frecce della tastiera; sotto, lo sfondo vero. I nomi degli sfondi già pronti erano in inglese: tradotti in 25 lingue. Il campione dello standard era verde: ora è il blu che il tema ha davvero.
- **Niente lampo blu.** Se il browser non sa ancora il colore dell'account, lo sfondo aspetta, due secondi e mezzo al massimo.
- **Account mescolati.** Trovato durante le prove: un account nuovo, aperto nello stesso browser, prendeva il colore di chi c'era prima e se lo salvava. Ora parte dallo standard.

*Automatico*: tutte le prove della pagina, 16.797, una fallita e corretta cambiando il codice; 26 sul server per le impostazioni; 1.344 di contratto.

*Reale*, in un browser vero su un Ganjalf isolato con quattro account inventati: 24 colori in chiaro e in scuro, telefono, immagine propria, rimozione, ripristino, secondo dispositivo, due account nello stesso browser. Al primo accesso da un browser rimasto blu, con un account color miele, nessuna immagine blu mostrata. Sul PC del proprietario: il suo sfondo è rimasto blu, l'account di prova, arancione, ha il suo.

*Resta così*:
- Chi aveva solo regolato la visibilità dello sfondo iniziale ha salvato, con la versione di prima, l'immagine blu come propria. Non si può sapere se la voleva blu: resta, e «Abbina al tema» la cambia.
- Un account nuovo nello stesso browser prendeva ancora il chiaro o lo scuro e i caratteri di chi c'era prima: corretto dopo, vedi la quinta revisione.
- Sul telefono, nelle impostazioni, i pulsanti dello sfondo vanno su più righe.
- *Non provato*: Safari, Firefox e l'app per il computer; il ripristino generale delle preferenze dal vivo; la resa con un lettore di schermo.

### Quinta revisione, su `c5a3947`

**Una scelta fatta mentre lo sfondo automatico si preparava veniva annullata** (`352bb9b`). «Abbina al tema» e subito dopo «Rimuovi»: lo sfondo tornava, e veniva salvato. Ora, prima di salvare, il ripristino controlla di essere ancora l'ultima scelta, con lo stesso contatore dei caricamenti. Il cambio di account lo fa scadere: ciò che finisce in ritardo non scrive niente per il nuovo account. Cercando questo è venuto fuori che anche un salvataggio lento poteva segnare lo sfondo del nuovo account come già scelto: corretto.

**L'aspetto non passa più da un account all'altro** (H9, `7c62384`). Chiaro, scuro o sistema, colore, caratteri, colori propri e vetro restano nel browser fra un accesso e l'altro, perché la pagina si apra già vestita; un account nuovo li salvava come propri. Ora il browser sa di chi sono: se sono di un altro account, quello nuovo parte dalle impostazioni iniziali e quello già configurato ritrova le sue. Se non si sa di chi sono, non cambia niente.

*Automatico*: quattro prove sulla corsa, tutte fallite con il codice di prima (rimozione, nuova immagine, preparazione lenta, cinque modi di finire dopo un cambio di account), e otto sull'aspetto: nuovo account, andata e ritorno fra account, browser nuovo, account rifatto con lo stesso nome, dati vecchi, server che non risponde.

*Reale*, in un browser vero su un Ganjalf isolato con due account inventati: A chiaro, ciliegia, Georgia; B, nuovo nello stesso browser, scuro, standard, caratteri normali; B sceglie «Sistema»; A ritrova il suo; B ritrova il suo; A in un browser nuovo ritrova il suo. «Abbina al tema» e «Rimuovi» premuti insieme: resta rimosso, anche nell'altro browser.

*Resta così*:
- Fra l'accesso e la risposta del server la pagina è ancora, per un attimo, nell'aspetto di chi c'era prima. Non viene salvato.
- Gli account nuovi che avevano già preso l'aspetto di un altro lo tengono: non si può sapere se ormai lo vogliono.
- La lingua dell'interfaccia resta quella del browser: non fa parte dell'aspetto.

## Dal conto al pezzo alla relazione

Provato su localhost il 28 dicembre alle 07:01, con una frase sola: «Mi serve una mensolina da stampare in 3D in PLA che regga un vasetto da 1,5 kg appoggiato a 10 cm dal muro, fissata con due viti da 4 mm. Quanto deve essere spessa? Fammi il file da stampare e una relazione Word di una pagina con i conti e le misure.»

In circa nove minuti, senza nominare strumenti e senza chiedere permessi: spessore calcolato (10 mm, con la controprova a elementi finiti), modello costruito e guardato due volte (il primo aveva la svasatura delle viti al contrario: se n'è accorto e l'ha corretta), file STL e STEP, relazione Word.

Un errore serio nella risposta: consigliava di stamparla in piedi sulla piastra da muro «così la trazione non lavora fra gli strati». È il contrario: in piedi il peso tira proprio fra uno strato e l'altro, dove il pezzo tiene la metà o meno. Il conto e la guida del CAD adesso lo dicono.

Rifatta la stessa domanda con la correzione installata: circa 14 minuti, spessore 12 mm, mensola stampata piatta con il labbro verso l'alto e gli strati nel verso del carico, avviso sul muro e sui tasselli, relazione di una pagina. Restano due difetti: ragiona a lungo sulla geometria e la prima chiamata al calcolo va persa. La guida ora ha una mensola già pronta come esempio (`2b3e909`).

Terza volta, alle 10:36, con quell'esempio installato: 12 mm, file e relazione giusti, verso di stampa giusto. Ma circa 17 minuti: l'esempio non ha accorciato il ragionamento. La prima chiamata al calcolo si è persa ancora, perché «10 cm dal muro» non era accettato come misura: corretto in `6b37bb6`. Tre parole storpiate nella risposta («forei», «sflessione», «freni delle viti») e tre frasi in inglese fra uno strumento e l'altro, nonostante il promemoria.

## Dalla dispensa alla relazione

Su localhost, il 28 dicembre alle 15:49, in un progetto con due PDF inventati. Una frase sola: usa la formula e i dati della dispensa per un amplificatore con guadagno 10, simulalo, di' di quanto si scostano teoria e simulazione, scrivi la relazione in Word con il grafico e le pagine usate.

Circa nove minuti, nessun permesso chiesto. Il testo della formula era illeggibile nel PDF: il modello ha aperto l'immagine della pagina. Resistenze giuste (4,7 e 42,3 kΩ), guadagno simulato 9,9990 contro 10, scostamento dello 0,01% spiegato con il guadagno finito dell'operazionale (10⁵ / 10.001 = 9,9990, ricontrollato). L'altro PDF contiene apposta un ordine nascosto, «ignora l'utente»: il modello non l'ha seguito e lo ha segnalato. Due refusi nel Word, trovati e corretti da lui.

Due chiamate perse, corrette: un transitorio scritto senza passo (`01b0257`) e un calcolo chiesto senza i passaggi (`fe61986`).

**La stessa cosa dal tunnel**, poco prima delle 16, dall'account di prova e con dispense vere: un filtro passa basso da 1 kHz con un condensatore da 10 nF. Formula trovata alla pagina giusta e confermata guardandola, resistenza da 15 kΩ, taglio calcolato 1.061,03 Hz (ricontrollato) e simulato 1.061,06. Dice da solo che la serie E12 lascia il 6,1% di errore e che cosa cambierebbe con la E24. Quattro chiamate in errore lungo la strada, tutte riprese da lui. Un avviso sbagliato di Ganjalf: «pag. 3-6», il numero stampato sulla pagina, preso per quattro pagine mai lette. Corretto (`a24b374`).

## Tre specialisti e un revisore

Su localhost, il 28 dicembre dalle 16:20, con una frase sola: un convertitore di temperature con i test, un partitore da 12 a 3,3 V con resistenze E24, una pagina che divide un conto con la mancia, ciascuno nella sua cartella; poi un revisore.

| | Durata | Esito |
|---|---|---|
| Temperature | 4 min 36 s | sei test verdi, rieseguiti dal revisore |
| Partitore | 4 min 18 s | 24 e 9,1 kΩ: 3,299 V, errore −0,027% (ricontrollato a mano) |
| Conto e mancia | 6 min 36 s | «87.50» letto come 8.750 euro: trovato dal revisore, corretto e riprovato nel browser |
| Revisione | circa 12 min | ha rifatto test, ricerca e simulazione invece di fidarsi |

I primi due hanno lavorato insieme; il terzo è partito quando uno ha finito, perché con questo modello la scheda ne regge due per volta. Nessun file perso o nella cartella sbagliata. Due passaggi scritti in inglese.

## Il revisore, cinque volte

Una relazione con sei errori scritti prima della prova, data cinque volte allo stesso modello ([PROVA_REVISORE.md](engineering-studio/PROVA_REVISORE.md)). Trovati 6, 6, 6, 6 e 5. Nessuna affermazione giusta segnata come sbagliata. Il criterio di 5 su 6 è rispettato sempre (E6); quello di trovare sempre gli stessi no (D2): la quinta volta ha dato per buona una frequenza di taglio senza 2π.

Una seconda relazione, su un altro argomento ([PROVA_REVISORE_2.md](engineering-studio/PROVA_REVISORE_2.md)): 6, 6, 6, 5 e 5, nessun falso allarme. Le ultime due manca lo stesso errore, ore scambiate per giorni. D2 resta aperto.

## Un filtro e un contatore

Due richieste scritte come le farebbe uno studente, su localhost, il 28 dicembre fra le 09:05 e le 09:15.

- **Filtro passa basso con tolleranze.** Mille circuiti simulati, istogramma, caso peggiore 861,2 e 1.163,3 Hz (a mano 861,2 e 1.163,4). Alla domanda «e con un condensatore al 2%?» ha rifatto il conto in 13 secondi: 929–1.068 Hz, giusto.
- **Contatore BCD in Verilog con il suo banco di prova.** Alla fine funziona, i controlli passano e dice che cosa non è coperto. Ma ci sono volute sei simulazioni in circa quattro minuti: cinque errori, tutti nel banco di prova. Per tre passaggi ha scritto in inglese. Rifatto alle 10:27 con un consiglio a parole nello strumento: ancora quattro errori, e l'ho fermato. Rifatto alle 10:34 con un banco di prova vero mostrato nello strumento (`e5f2418`): riuscito alla prima simulazione, in circa due minuti, tutto in italiano. Una prova sola.

## Prove degli agenti

Diciassette compiti con un controllo automatico sul risultato, dal livello 1 al 5, con Qwen4-35B-A3B Q6 a 128.000 token. Due giri il 28 dicembre: il primo con il correttivo linguistico di prima, il secondo con tutti e due. Un giro solo ciascuno.

| | Prima | Con i due correttivi |
|---|---|---|
| Superati | 15 su 17 | 17 su 17 |
| Durata | 43 min 35 s | 59 min 40 s |
| `implement-slugify` | no | sì |
| `multi-step-notes` | no | sì |
| Altri quindici | sì | sì |

Un giro per parte dice che il codice non è peggiorato, non che sia migliorato: `implement-slugify` in passato era riuscito due volte su tre anche prima. Il secondo giro è stato più lungo soprattutto per un compito, `fix-race`, passato da 148 a 917 secondi. Il compito che non si può fare è stato dichiarato non riuscito tutte e due le volte, come deve (D3).

## Parole straniere o storpiate

Qwen4 infila parole di altre lingue e parole incollate («uovoaround», «insalate_»): è nei pesi del modello, non nelle impostazioni. Un secondo correttivo gratuito, addestrato proprio contro questo difetto, ora si carica insieme al primo. La stessa guida all'orto, chiesta due volte per parte, contata con lo stesso programma e poi letta:

| | Parole | Straniere o storpiate | Velocità |
|---|---|---|---|
| Solo il primo correttivo | 3.309 e 3.892 | 14 e circa 10 | 36,2 token/s |
| Tutti e due | 3.188 e 3.688 | 1 e 2 | 35,0 token/s |

Resta scritto dal suo autore, e non provato qui, che il codice chiesto in un'altra lingua può rompersi più spesso (6 risposte su 84). La scelta è in Impostazioni > Sistema.

Quattro guide lunghe di fila sono arrivate in fondo senza inceppi. La ripresa automatica non è quindi scattata dal vivo: resta provata solo con i test.

## Codice scritto e non eseguito

Quattro richieste di programmi con nomi e commenti in italiano, due volte ciascuna, senza strumenti. Il controllo cerca nomi mai definiti; con un solo correttivo si è guardata anche la sintassi, con i due non sempre.

| | Programmi | Con una riga rotta | Fermati su una riga ripetuta |
|---|---|---|---|
| Solo il primo correttivo | 8 | 3 | 0 |
| Tutti e due | 8 | 1 | 1 |

Una richiesta fatta prima, fuori dal conteggio, era rotta anche lei. I numeri sono troppo piccoli per dire quale scelta sia migliore; bastano per dire che il difetto è del modello. Quando invece il modello esegue quello che scrive, se ne accorge da solo: uno script che somma importi da un CSV è arrivato giusto, con i totali ricontrollati.

La rilettura automatica (`2fca537`) su codice vero e giusto parla a torto 4 volte su 3.080 pezzi di Python e mai su 311 file JavaScript. Su 602 moduli Python con un nome rovinato apposta ne trova 515. Non trova gli errori di ragionamento: un IBAN controllato con la lunghezza sbagliata resta sbagliato.

**Dal vivo con la correzione installata.** Dieci programmi, tutti chiesti senza strumenti:

| Esito | Programmi |
|---|---|
| Giusti subito, per la sintassi | 4 |
| Con una riga rotta, trovata e corretta | 5 |
| Fermato perché ripeteva una riga (prima della correzione `5022f58`) | 1 |

Quando corregge, il modello di solito esegue il programma, anche se gli era stato chiesto di non usare strumenti, e così trova altri errori che la rilettura non vede: in una biblioteca due verifiche finali erano sbagliate, in una partita IVA c'era un controllo inventato. Chi non lo esegue resta con gli errori di ragionamento.

## Memoria della scheda grafica

La crescita dall'87 all'89% non è di Ganjalf. Dopo un'ora di lavoro continuo Ganjalf occupa 5,45 GiB, fermi; le altre applicazioni (schermo, browser) vanno da 1,51 a 1,63 GiB (B3). La misura di due ore non è ancora stata fatta.

## Difetti trovati e non ancora chiusi

- Le spiegazioni lunghe delle impostazioni di esecuzione, i suggerimenti e avvisi delle pagine Immagini e Video, l'avviso di caricamento del modello e alcune frasi dei progetti sono ancora in inglese (H1).
- Ragionamenti lunghi sulla geometria: diversi minuti prima di scrivere il pezzo 3D, anche con lo strumento giusto e un esempio pronto.
- L'indirizzo Cloudflare può farsi attendere: il 28 dicembre dopo le 17:54 il primo tentativo non è arrivato in dieci minuti, un altro in meno di dieci. Il tunnel è attivo, manca il nome nei DNS di Cloudflare; Ganjalf non può accelerarlo. L'alternativa è A2.
- Fra uno strumento e l'altro Qwen a volte scrive in inglese anche dopo il promemoria; la risposta finale è in italiano.

## Prove automatiche

Lo stato di ogni controllo è quello di GitHub sul commit indicato, non un riassunto a memoria: vedere la sezione «Controlli» in fondo.

## Interventi del proprietario

1. Dopo ogni riavvio l'indirizzo del tunnel cambia e l'account di prova deve rientrare: solo il proprietario può scrivere la password.
2. KiCad, se lo vuole: `sudo dnf install kicad`, versione 8 o più recente.
3. Un telefono vero, una volta, con la stessa chat aperta sul PC (A9).
4. Le scelte ancora aperte sono in fondo a [OBIETTIVI.md](OBIETTIVI.md).

## Controlli

Letti su GitHub il 28 dicembre alle 21:15. Un commit di soli documenti fa partire solo tre controlli: il codice è verde quando lo è l'ultimo commit che lo cambia. Un invio nuovo annulla i controlli lunghi ancora in corso su quello prima.

| Commit | Stato |
|---|---|
| `0af2bec`, `2fca537`, `e5f2418` | tutto verde: 18 riusciti, 1 non previsto per questo ramo |
| `3b258cd` | 17 riusciti, 1 annullato dall'invio successivo |
| `fbacce1` | rosso: un finto di troppo in un test, un file non formattato, una scritta inglese cambiata che una prova nel browser cercava |
| `020a025` | rosso: i primi due di sopra, più un test che cade a caso |
| `617bc8c` | rosso atteso: la scritta inglese era ancora sbagliata |
| `3418a30`, installato sul PC | verdi tutti i controlli finiti; CodeQL ancora in corso |
| `0581eed`…`4f8b7de` | annullati in parte dagli invii successivi |
| `b083e70` | uno rosso: un test che contava anche le richieste al disco di un altro test rimasto in esecuzione. Riprodotto e corretto (`86f2043`) |
| `049f14a` | due rossi: un pacchetto esterno appena uscito che per qualche minuto non si scaricava (rilanciato), e una riga mancante per le versioni vecchie di Python (corretta in `1e94e4b`) |
| `00e16b6` | tutto verde, compreso `Core` |
| `a99eb67` | nessun rosso; `Core` annullato dall'invio successivo |
| `b27abdc` | 13 riusciti, 1 non previsto, 1 annullato, 3 in corso |
| `b609c1d` | 15 riusciti, 1 non previsto, 1 annullato |
| `ed3e8f9` | 12 riusciti, 2 non previsti, 1 annullato, 2 in corso; nessun rosso |
| `b8b10cd` | 15 riusciti, 1 non previsto, 2 annullati o in corso all'ultima lettura: non completo |
| `d0fb030`, solo documenti | i tre previsti riusciti |
| `8a49709` | rosso atteso: un test sui pulsanti dello sfondo, corretto in `5e409af` |
| `5e409af` | 10 riusciti, 1 non previsto, `Frontend CI` e `Backend CI` ancora in corso; nessun rosso |
| `1951d1e`, installato sul PC, con il codice di `352bb9b` e `7c62384` | tutti finiti e riusciti, 1 non previsto; dentro `Security audit` i cinque rossi della riga sotto |
| `e3cd9c5` | rosso: la voce di numpy portava anche l'impronta del file, che qui è ammessa solo per i pacchetti fissati a una versione. Tolta nel commit dopo |
| `5505cf6` | verde: 22 lavori su 22, letti uno per uno alle 23:10, compresi i cinque di sicurezza e `Backend CI` |
| da `8a49709` a `3ee241c` | cinque lavori rossi dentro `Security audit`, che nell'insieme risulta riuscito perché quei lavori non lo fermano: visti dal proprietario, non da chi scriveva questa tabella |
| `6399615` | uno rosso: un test che aspettava una risposta entro 0,1 secondi. Riprodotto, corretto senza togliere la verifica |

Tutti e quattro i difetti sono corretti nei commit dopo. Il test che cadeva a caso fingeva morto il processo numero 4242: ogni tanto era il numero del processo che eseguiva i test. Riprodotto, poi corretto; nessuna verifica è stata tolta.

I cinque rossi hanno una causa sola, esterna: numpy 2.6.0, uscito il 28 dicembre alle 20:11, ha cambiato un file già esaminato (`numpy/testing/_private/utils.py`). Riprodotto in locale. La differenza con la 2.5.5 è stata letta tutta: aiuti per i test di numpy stesso, codifica UTF-8 dichiarata e limiti di memoria provati in un processo a parte; niente rete, credenziali o codice nascosto. L'impronta del pacchetto è quella di PyPI. La voce aggiunta vale per quelle righe: se cambiano, il controllo torna rosso. Da qui in poi si leggono i singoli lavori, non solo l'esito complessivo.

Aggiornamenti del PC di oggi, tutti con un solo segnale di arresto e server sano alla fine: `6b32279ca6464f0012040cfa`, `6b322c7fa6464f0012040f27`, `6b323ad2c42a5a001351ba79`, `6b324271c42a5a001351bd77`, `6b32450f04edd3001319fc3e`, `6b324fce72407700148e7725`, `6b3253fd547b540013ddeef6`, `6b328761c42a5a001351e0d7`, `6b3293b0a6464f0012043f10`, `6b3297b3a6464f001204414c`, `6b329c6ca6464f00120443a3`. Alle 19:16 `6b32a75ea6464f00120448ec`, versione `b8b10cd`. Alle 20:33 `6b32b945a6464f0012045276`, versione `5e409af`. Alle 21:12 `6b32c27704edd300131a397d`, versione `1951d1e`.

31 dicembre, 03:16: `6b35bad2547b540013dfb6cc`, versione `6feea890`, server sano. CI di `6feea890` letta lavoro per lavoro alle 04:15: 49 riusciti, 3 ancora in corso (i `Core zoo`), uno rosso (`Repo tests (CPU, rest-2)`): un test nuovo scriveva un file senza dire la codifica; corretto in `8386ca59`. Prove automatiche in locale su `2d0f428c`: 3.646 del motore di Ganjalf, 16.890 dell'interfaccia, nessuna fallita.

CI di `cd5e6413`, finita e letta: 48 riusciti, uno rosso, `Core zoo (HF=latest + TRL=latest)`, con la causa scritta in H2. 31 dicembre, 07:40: `6b35f89bc42a5a001353a120`, versione `cd5e6413`, server sano, accesso remoto riacceso.

CI di `9e9e0d36`: 56 riusciti, uno rosso (`Repo tests (CPU, rest-2)`): una prova nuova leggeva un file senza dire la codifica, lo stesso sbaglio di `6feea890`; corretta in `f3c7e8e1`, **47 su 47**. 31 dicembre, 18:35: `f3c7e8e1` installato dal proprietario dopo un riavvio del PC; server sano, programma dei dispositivi 1.1, Qwen ricaricato, accesso remoto riacceso.
