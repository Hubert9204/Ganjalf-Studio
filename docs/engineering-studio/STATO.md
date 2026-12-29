# Stato

| Milestone | Stato |
|---|---|
| M0 analisi | completata il 24/12/2026; restano le misure sul PC |
| M1 primo utente esterno | falle di rete chiuse, confermato sul PC del proprietario con un modello vero; rete persa durante una risposta provata in laboratorio; manca l'uso da fuori |
| M2 knowledge base | prima parte fatta (sotto); la ricerca trova la pagina giusta in 34 domande su 40, l'85% richiesto, senza margine |
| M3 fonti | prima parte provata con un modello vero e dispense vere: formule, domande senza risposta, istruzioni nascoste (COLLAUDO_PC.md); nessuna pagina inesistente su 40 risposte |
| M4 strumenti | conti con le unità, simulazione analogica e digitale collegate (sotto); provate con un modello vero; firmware per Arduino compilato sul PC (PlatformIO); manca KiCad |
| M5 orchestrazione | non iniziata |
| M6 documenti | in parte: file riaperti prima della consegna, progetto intero scaricabile in ZIP |
| M7 interfaccia | in parte: sei richieste di tutti i giorni su sei utili, da remoto |
| M8 collaudo | in parte: diciotto scenari su venti provati ([COLLAUDO_M8.md](COLLAUDO_M8.md)) |
| M9 riscontri | segnalazioni raccolte; il proprietario ne fa casi di prova, da rifare dopo un aggiornamento o con un altro modello |
| Multidisciplinare | registro delle capacità, termica, travi e tubi: verificati automaticamente; mobile e mensola provati dal vivo con Qwen, il resto solo su carta; nessun confronto con misure vere ([MULTIDISCIPLINARE.md](MULTIDISCIPLINARE.md)) |

## Criteri per il primo rilascio, 28 dicembre 2026

Sono quelli scritti in [PIANO.md](PIANO.md) prima di cominciare. Non sono stati cambiati.

| Criterio | Esito |
|---|---|
| M1: 0 accessi riusciti dagli attacchi, ripetuti sul PC | **sì**, 0 su 13 collegamenti e 0 su 11 cartelle |
| M1: due account con un modello vero | **sì**, nessuna risposta persa |
| M1: un lavoro sopravvive alla perdita di rete | **sì**, in laboratorio: 20, 90 e 220 secondi, nessuna parola persa |
| M1: il proprietario ferma i lavori altrui; guida scritta | **sì** |
| M2: originali intatti, ripresa, file cambiati riletti | **sì**, test automatici e server vero |
| M2: pagina giusta fra le prime cinque nell'85% di almeno 40 domande | **non confermato**: 34 su 40 (85%) il 28 dicembre, ma 24 su 40 il 29 su un altro campione nuovo, in un account con 1.447 pagine disegnate non ancora lette: da rifare a lettura finita. Il primo tentativo, il 27, era 26 su 40. Nell'uso normale la risposta cita la pagina giusta in 35 su 40 ([COLLAUDO_PC.md](COLLAUDO_PC.md)) |
| M2: 1, 5 e 20 GB indicizzati e misurati | **sì**, sul PC del proprietario: 20 GB in 49 minuti, 2,3 GB di RAM, 1 GB di memoria video ([COLLAUDO_PC.md](COLLAUDO_PC.md)) |
| M3: 10 formule su 10 | **sì**, al terzo giro |
| M3: domande senza risposta dichiarate; istruzioni nascoste ignorate | **sì**, 10 su 10; una prova |
| M3: 0 pagine inesistenti citate su 40 risposte | **sì**, 0 su 40 |
| «Segnala un errore» | **sì** |

Undici su undici. Il proprietario ha approvato il merge il 28 dicembre 2026 alle 02:12: `main` è passato da `4357686` a `7393117`, 110 commit, senza riscriverne nessuno.

## Fatto nella notte del 24/12

| Che cosa | Prima | Adesso | Verifica |
|---|---|---|---|
| Programma compilato da un ospite | raggiungeva router e servizi del computer | solo internet, tramite un proxy che rifiuta gli indirizzi locali | attacco vero ripetuto qui; test automatici |
| Collegamenti senza controllo (UDP, raw, MPTCP, vsock, fast open) | possibili | rifiutati dal sistema | test automatici sul kernel |
| `check_page` di un ospite | apriva servizi locali | rifiutati, anche dalle richieste della pagina | test automatici con Chromium |
| Fermare i lavori di un ospite | solo disattivando l'account, e i programmi lasciati in sottofondo continuavano | «Ferma i suoi lavori» nel menu dell'account; anche la disattivazione ora li chiude | test automatici |
| Disco riempito da un ospite | possibile | gli ultimi 10 GB (o un decimo di un disco piccolo) sono del proprietario: sotto quella soglia un ospite non carica, non esegue programmi, e ciò che ha in corso viene fermato | programma vero in sandbox, su un disco di prova di 1,5 GB: fermato alla soglia, in primo piano e in sottofondo; test automatici |
| Precedenza sul modello | nessuna: contava solo chi arrivava prima | il proprietario passa davanti in coda; con due o più posti, gli altri account insieme ne lasciano sempre uno libero per lui; lo stesso ordine vale per immagini e video | test automatici; due account con un modello vero ancora da provare |
| Parole italiane | «resistenza» non trovava «resistenze» | trovate in ogni forma | test automatici e ricerca dal vivo |
| Tabelle dei PDF in LaTeX | «Coefciente», «Efcienza», «Ofset» | parole intere | test automatici e file vero |
| Libro scansionato oltre 20 pagine | documento rifiutato per intero | letto tutto; una pagina rovinata viene segnalata e non ferma le altre | test automatici |
| Lingua dell'OCR | solo inglese | lingua del computer più inglese | OCR vero in italiano: 0,6 s a pagina su un processore |
| Cartella del computer per un ospite | impossibile dal browser | Impostazioni, Account, «Cartelle da consultare» | due browser, server vero, vettori finti |
| Cartella del computer per il proprietario, dal browser | solo con l'app desktop | progetto, Fonti, «Aggiungi cartella» | browser e server veri, vettori finti |
| Cartella intera dal proprio computer, anche da fuori | solo nelle fonti di un progetto; nella chat e negli archivi un file o più file alla volta | «Aggiungi cartella» anche nella chat e negli archivi: prende i documenti di tutte le sottocartelle, fino a 2000; dei file resta il nome, non quello della sottocartella | browser e server veri, vettori finti; test automatici |
| Scritte della chat | in inglese per file, permessi, conferme e pulsanti sotto le risposte | nella lingua dell'utente, in 25 lingue | browser vero in italiano; test automatici |
| Copia dell'archivio | raddoppiava lo spazio | copia senza peso dove il disco la permette; altrimenti, oltre 1 GB, nessuna copia | test automatici e server vero (0 copie, originali identici) |
| Formule rovinate nel testo dei PDF | citate come se fossero giuste | la ricerca segnala i passaggi sospetti; `view_document_page` mostra la pagina stampata | test automatici; con un modello vero, in tre giri di formule nuove, 8, 9 e 10 su 10: la pagina gli arrivava rimpicciolita e la lunghezza delle radici si perdeva (corretti, `COLLAUDO_PC.md`) |
| Documento scritto per ingannare | poteva chiudere il proprio riquadro, fingersi un'altra fonte, o far sparire le citazioni della risposta | il testo resta nel suo riquadro col suo nome; al modello è detto che è informazione, non un ordine | test automatici; un modello vero ha ignorato e segnalato l'istruzione nascosta |
| Ricerca senza riscontro | passaggi vicini presentati come risposta | avviso quando nessuna parola cercata compare | test automatici |
| Conti con le unità di misura (`calculate`) | a mente del modello, o in Python senza unità | sommare volt e ampere o l'esponenziale di una tensione è un errore; valori standard E12, E24, E96; casi peggiori con le tolleranze | 24 risultati noti e 16 rifiuti nei test automatici |
| Circuiti analogici (`simulate_circuit`, ngspice) | un errore usciva come riuscito (codice 0); la potenza in un componente restava ferma a un valore sbagliato | l'esito si legge dai numeri prodotti; -3 dB, picco, media ed efficace calcolati; confronto con il conto a mano | programma vero in sandbox: filtro RC 1591,47 Hz contro 1591,55; operazionale 90885 Hz contro 90909; potenza media 141,48 uW contro 141,53 |
| Circuiti digitali (`simulate_digital`, Icarus e GHDL) | non c'era | compila, esegue, legge le verifiche, disegna le forme d'onda; un testbench senza verifiche non conta come riuscito | programmi veri in sandbox: contatore giusto, contatore sbagliato, errore di sintassi, simulazione senza fine |
| Cercare in una materia sola | si cercava sempre in tutto l'archivio | il modello può limitare la ricerca alle cartelle o ai libri che contengono certe parole; di un archivio grande conosce le cartelle | test automatici; 200.000 brani su due processori: 1,4 s per una materia, 3,1 s per un solo libro, contro 0,4 s su tutto |
| Pagina citata ma mai letta | non si notava | una riga sotto la risposta la nomina | test automatici in più lingue e browser vero, risposta scritta a mano |
| Segnalare una risposta sbagliata | non c'era | «Segnala un errore» sotto ogni risposta; il proprietario le legge in Account | due browser e server vero, risposta scritta a mano (nessun modello); matrice tra account: 1034 prove |
| Chat aperta su due dispositivi | la pagina restava sul tentativo interrotto mentre quello nuovo scriveva | mostra il tentativo nuovo | difetto visto dal vivo; correzione coperta da test automatici, da rivedere dal vivo |
| File caricati in una chat poi spostata in un progetto | le altre chat del progetto non li vedevano, e il modello rispondeva senza le dispense | «Dai a tutto il progetto» nel pannello dei file: passano al progetto senza rileggerli, e le citazioni già scritte restano valide | difetto visto dal vivo; browser e server veri, vettori finti; test automatici |
| Amplificatore ideale scritto con un nodo in meno | «not enough parameters»: il modello dava la colpa a ngspice e cambiava componente | l'errore dice che manca un nodo e mostra la forma giusta; un commento `*` in fondo alla riga è accettato | difetto visto dal vivo; test automatici |
| «Aggiungi cartella» dopo aver spento l'accesso remoto | restava spento finché non si ricaricava la pagina | si riaccende da solo | difetto visto dal vivo; test automatici, da rivedere dal vivo |
| Chat senza file, con una cartella assegnata all'account | cercava solo tra i file della chat, cioè in niente, finché non si sceglieva la knowledge base dal menu | cerca da sola nelle knowledge base dell'account, e il pannello lo dice; con un file suo, o una scelta dal menu, resta su quello | difetto visto dal vivo; test automatici; l'avviso in un browser vero |
| Tolleranze dei componenti | un circuito alla volta; dal terminale ngspice non parte, quindi mille prove non si potevano simulare | `simulate_circuit` accetta le tolleranze: Monte Carlo (fino a 5000 circuiti, seme fisso), casi peggiori, sensibilità, percentuale entro i limiti, CSV e istogramma | ngspice vero: 1000 filtri uno per uno contro la funzione di trasferimento, entro lo 0,1 %; con un modello vero ancora da provare |
| Frequenza a -3 dB di un filtro con risonanza | contata dal picco | contata dal guadagno in banda passante | test automatici contro la formula |
| `pip install` di un ospite | falliva sempre, con un messaggio che finiva in righe vuote | installa nella cartella della chat, come per il proprietario | difetto visto dal vivo; installazione vera da un account isolato |
| «Esegui automaticamente» con sandbox bassa, per un ospite | chiedeva ciò che sembrava rischioso, anche se il sistema glielo impedisce comunque | non chiede, come con la sandbox alta; il proprietario, che con la bassa non è isolato, riceve ancora la domanda; prima di un push si chiede sempre | difetto visto dal vivo; test automatici |
| Comando rifiutato dall'utente | risultava «Completato» | «Annullato» | test automatici |
| Finestra delle knowledge base | in inglese | tradotta in 25 lingue | test automatici |
| Netlist scritta dal terminale | un prodotto come `*R*C` in un commento veniva preso per il comando `rsync` e rifiutato | accettata; i comandi vietati scritti con caratteri jolly restano vietati | difetto visto dal vivo; test automatici, compresi quattro tentativi di aggiramento |
| Formule con due divisioni in uno script Python | `a / b / c` veniva preso per un percorso di file e in «Approva per me» chiedeva conferma | parte da solo; i percorsi costruiti a pezzi chiedono ancora | difetto visto dal vivo; test automatici, compresi sei percorsi veri |
| Simulazioni in «Approva per me» | chiedevano conferma ogni volta | partono da sole: girano sempre isolate e senza rete; chiede ancora il Verilog o VHDL che chiama programmi o librerie esterne | test automatici |
| `ngspice` lanciato a mano dal modello | falliva nella sandbox e il modello perdeva minuti a capire perché | l'errore rimanda a `simulate_circuit`, che ora accetta anche `vdb(out)` e simili | difetto visto dal vivo; segnali provati con ngspice vero, il rimando da rivedere dal vivo |
| Ricerca nelle dispense con «Chat con i file» spento | lo strumento non veniva offerto: un account nuovo con le dispense collegate rispondeva di non poterle consultare | con una knowledge base le chat nuove partono con la ricerca accesa; chi la spegne la ritrova spenta | difetto visto dal vivo, e la prima correzione non funzionava; la seconda in un browser vero e nei test automatici |
| Numero di ricerche in una risposta | tre in tutto: una relazione su dieci argomenti ne copriva tre | si ferma dopo tre ricerche di fila che non portano passi nuovi, e comunque a 30 | difetto visto dal vivo; test automatici |
| Copie dello stesso documento | cinque copie di una diapositiva occupavano tutti i risultati | contano una volta | difetto visto dal vivo; test automatici |
| Modello di ricerca per altre lingue | nessuna indicazione; di un modello senza il file voluto si apriva il più piccolo, anche a 2 bit | Impostazioni spiega quando cambiarlo e propone `bge-m3` (MIT); si apre il file a 8 bit | test automatici |
| Documenti degli ospiti dopo un cambio di modello | restavano fuori dalla ricerca per significato finché l'ospite non premeva un pulsante; la prima correzione partiva e si fermava subito | vengono ricalcolati da soli alla prima ricerca, anche dopo più cambi; ciò che lo stesso modello ha scritto con l'altro motore non si tocca | difetto visto dal vivo e in una revisione indipendente; test con il lavoro vero e tre account; dal vivo il lavoro è partito da solo alla prima domanda, su 206 documenti |
| File delle simulazioni | il server controllava la cartella una volta sola: un programma dell'ospite poteva scambiarla con un link e far scrivere o cancellare file fuori dalla chat | ogni file si apre dalla cartella tenuta aperta, senza seguire link in nessun punto del percorso, e sostituisce il vecchio in un colpo solo | revisione indipendente; confermato con file sentinella (8 prove fallivano prima), compresa una sostituzione continua durante 150 simulazioni; ngspice vero |
| Modello di ricerca scelto dal proprietario | valeva solo per lui: gli ospiti, che non possono sceglierlo, restavano per sempre su quello inglese | vale per tutti gli account | difetto visto dal vivo (risultati identici prima e dopo il cambio); test automatici |
| Cartella collegata dopo un riavvio del computer | Linux può dare al disco un altro numero, e Ganjalf non la riconosceva più: smetteva di aggiornarla per sempre | la riconosce dai file che aveva già letto e continua, senza rileggerli; un disco non montato o scambiato resta fermo e non cancella nulla | difetto visto dal vivo dopo un riavvio; test automatici, da rivedere dal vivo |
| Chat chiusa durante la prima risposta | restava «New Chat» per sempre | alla riapertura prende il titolo dalla prima richiesta | test automatici |
| Problemi tecnici raccontati a parole | il modello faceva i conti a mente: per un PC in un mobile «100 °C sopra la stanza» e «50-70 °C» nella stessa frase | lo strumento `engineering` è in ogni chat con strumenti: dice che dati servono, calcola in due modi, rifiuta se non coincidono | test automatici; ngspice vero; 2.000 problemi a caso; dal vivo mobile e mensola |
| Gradi sotto zero nei conti | `-5 degC` valeva -278 K | vale 268,15 K | test automatici |
| Pagina con molti disegni aperta dal modello | disegnata nel processo del server: 200.000 tratti, 88 secondi, e in 86 di questi nessuno riceveva risposta | disegnata in un processo a parte, con limite di tempo e di memoria; gli altri aspettano al massimo 10 ms | revisione indipendente, riprodotto e misurato; su Windows il limite di memoria è messo dal server con un job object, **mai provato su Windows**; macOS ha solo il limite di tempo |
| Radici non misurabili nella stessa pagina di altre misurate | il rimando «vedi sotto» finiva su tutte | si dice quali sono misurate e quali vanno lette nell'immagine | revisione indipendente, riprodotto; test automatici |
| Sei o più chat che scrivono insieme in una finestra | il browser finiva i collegamenti: «server non raggiungibile», nemmeno ricaricando | due flussi aperti, le altre a turno, senza perdere un evento | difetto visto dal vivo; test automatici; rivisto dal vivo con dodici chat |
| Appunti scritti a mano e slide salvate come disegni | nell'indice c'era ciò che Tesseract crede di leggere («Paorory», «Prowuerior») o solo la riga stampata in fondo, e il documento risultava letto | li legge il modello visivo caricato, una pagina alla volta e solo quando nessuna chat lavora; accanto al documento c'è scritto quali pagine mancano, in Lavori quante | difetto visto dal vivo; test automatici con un modello simulato; dal vivo lette 28 lezioni, nessuna pagina fallita, e le quattro domande che vi cadevano trovano la pagina |
| Lettura di una pagina interrotta | tempo scaduto, risposta troncata o pagina non disegnata contavano come pagina letta | è letta solo una risposta conclusa dal modello; una parte si tiene, si segna come parte e si riprova fino a tre volte, anche dopo un riavvio; poi il documento dice che cosa non è stato letto | revisione indipendente, riprodotto; test automatici |
| Domanda in italiano su dispense in inglese | vincevano le pagine italiane di qualunque materia, perché dicono «quale», «quando», «si usa» | le parole contano per quanto della domanda coprono; la preferenza del modello di ricerca per la lingua della domanda viene compensata; il modello di chat aggiunge la stessa domanda in inglese | difetto visto dal vivo su 20 domande di studio; test automatici; prima misura finale 26 su 40 |
| Brani giusti trovati, ma in fondo ai risultati | contavano solo i primi cinque, e il quinto posto era spesso di una pagina che parlava d'altro | un secondo modello, sul computer del proprietario, legge ogni brano accanto alla domanda e mette per primi quelli che rispondono; si può spegnere, e senza posto sulla scheda video lavora il processore ([RAPPORTO_2026-12-27.md](RAPPORTO_2026-12-27.md)) | test automatici; motore vero in laboratorio; sul PC seconda misura finale 34 su 40 |

Prova con due browser e un server vero: il proprietario assegna `Dispense`, l'ospite la trova, cerca e apre i documenti; un secondo ospite riceve
404 su ricerca e documenti; l'ospite che prova a collegare una cartella da solo riceve 403.

## Limiti noti

- Quando la scheda video è quasi piena, com'è dopo ore di lavoro con Qwen, il riordino passa al processore e ogni ricerca dura circa 10 secondi invece di uno. Ricaricare il modello lo risolve.
- Gli appunti a mano sono letti da un modello: può sbagliare. Il passaggio lo dice, e la pagina si può aprire.
- Un programma dell'ospite non può aprire porte né collegarsi a un proprio server locale: non può provare un sito nel terminale.
- Le cartelle non si scelgono mentre l'accesso remoto è acceso, nemmeno dal computer stesso (visto sul PC del proprietario): si spegne, o si usa l'indirizzo di rete locale.
- La ricerca per significato parte con un modello addestrato sull'inglese. Con quello multilingue, da scegliere in Impostazioni, Generali, il documento atteso è fra i primi cinque in 20 domande su 25 invece di 9 (`COLLAUDO_PC.md`); l'obiettivo era l'85%.
- L'interfaccia è tradotta nelle schermate di tutti i giorni. Circa 2.100 testi scritti nel codice, in immagini, video, esportazione e finestre secondarie, sono ancora in inglese.
- Le formule restano rovinate nel testo indicizzato: il modello deve aprire la pagina, e di solito lo fa da solo; due volte ha detto di averla aperta e aveva solo cercato.
- Le simulazioni sono provate su Nobara con una richiesta per tipo. Su Windows non sono collegate.
- Primo esercizio di un utente esterno, sui suoi documenti (25 dicembre): filtro del secondo ordine a 10 kHz, valori, formule e file giusti. La netlist
  ricopiata nella risposta aveva un commento che ngspice rifiuta (il file no). Due frasi di commento sbagliate: una differenza tra due numeri attribuita alla simulazione (veniva dall'aver misurato a -3 dB tondi invece di -3,0103) e una
  tolleranza dichiarata sempre entro il 5%, che con condensatori comuni non è garantita. I numeri dei programmi sono affidabili, i commenti del modello vanno letti.
- Il controllo delle citazioni guarda i numeri di pagina, non se la pagina dice davvero quello che la risposta le attribuisce.
