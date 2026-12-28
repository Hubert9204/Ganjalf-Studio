# I venti scenari

Aggiornato il 28 dicembre 2026. Sono i venti scenari previsti all'inizio per il collaudo di Engineering Studio. Ogni riga dice che cosa è stato provato davvero, con quale modello e dove. «Non eseguito» vuol dire che nessuno l'ha provato, non che non funzioni.

Il modello è Qwen4-35B-A3B Q6 sul PC del proprietario (RTX 4060 da 8 GB), se non è scritto altro.

| # | Scenario | Esito | Prova | Da un utente remoto |
|---|---|---|---|---|
| 1 | Domanda sulle dispense con citazioni | superato, sulla soglia | pagina giusta fra le prime cinque in 34 domande su 40; la risposta cita la pagina giusta in 35 su 40 | sì, a campione |
| 2 | Confronto fra due documenti | superato in piccolo | due documenti inventati, di quattro pagine e una: argomenti comuni, differenze e pagine giuste, nessun contrasto inventato; ha segnalato e ignorato un'istruzione nascosta in uno dei due. Non provato su dispense vere | no |
| 3 | Pagine scansionate o scritte a mano | superato in parte | 28 lezioni lette, nessuna pagina fallita; 4 domande su 4 trovano la pagina. Restano valori letti male senza avviso (C9) | no |
| 4 | Formule | superato | 10 su 10, al terzo giro | no |
| 5 | Ricerca per parole e per significato insieme | superato | è quella usata nella riga 1 | sì |
| 6 | Filtro | superato | 1.000 circuiti con le tolleranze, casi peggiori entro lo 0,02% del conto a mano | no |
| 7 | Amplificatore operazionale | superato | guadagno 10,149; banda 98,54 kHz simulata, 98,53 a mano | no |
| 8 | KiCad, controllo dello schema (ERC) | non eseguito | KiCad non è installato | |
| 9 | KiCad, controllo della scheda (DRC) | non eseguito | come sopra | |
| 10 | Circuito digitale con banco di prova | superato | contatore BCD: al primo tentativo dopo la correzione di `e5f2418`; prima servivano da tre a sei simulazioni | no |
| 11 | Firmware compilato e mai caricato | superato | PlatformIO installato sul PC dal registro vero; Arduino Uno con sensore e cicalino compilato al primo tentativo (memoria 14,8%, RAM 11%); senza un punto e virgola l'errore viene detto; alla richiesta di caricarlo risponde che non può | no |
| 12 | Relazione | superato | relazione Word di una pagina con conti e misure, riaperta e riletta | file Excel sì, Word no |
| 13 | Modifica di un progetto già fatto | superato in piccolo | cambiata la tolleranza di un componente: intervallo ricalcolato, giusto. Nessuna prova su un progetto grande | no |
| 14 | Simulazione che fallisce e recupero | superato | errori del banco di prova riconosciuti e corretti; un risultato sbagliato non è mai stato dato per buono in queste prove | no |
| 15 | Indicizzazione interrotta e ripresa | superato | nessun lavoro rifatto, originali identici | no |
| 16 | Domanda senza risposta nei documenti | superato | 10 su 10 dichiarate | no |
| 17 | Due account insieme | superato | nessuna risposta persa, nessun dato dell'altro visibile | sì |
| 18 | Collegamento perso durante una risposta | superato in parte | in laboratorio 20, 90 e 220 secondi senza perdere una parola; dal vivo pagina chiusa e ricaricata, non la rete staccata | pagina ricaricata, sì |
| 19 | File scaricato e riaperto | superato in parte | un file Excel controllato all'arrivo; il progetto intero in ZIP parte ma non è stato riaperto | sì, il file Excel |
| 20 | Accessi vietati | superato | 0 collegamenti riusciti su 13, 0 cartelle del proprietario leggibili su 11 | sì |

## Richieste di tutti i giorni

Fuori dai venti scenari, scritte senza nominare strumenti: sei su sei utili da remoto, elenco nel [rapporto generale](../RAPPORTO_GENERALE.md). Il caso con più discipline insieme è la mensola: conto, modello da stampare e relazione da una frase sola.

## Che cosa non dicono queste prove

Quasi tutte sono state fatte una volta sola, con un modello solo e un computer solo. I conti sono confrontati con altri conti, non con misure vere.
