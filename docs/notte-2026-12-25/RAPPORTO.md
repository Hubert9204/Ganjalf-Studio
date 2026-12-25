# Notte tra il 24 e il 25 dicembre 2026

Chiude il consolidamento iniziato il 24 mattina (`docs/giorno-2026-12-24/STATO.md`). Sul PC girava la versione `9f238c4`.
Engineering Studio ha un ramo e documenti propri: ramo `engineering-studio`, cartella `docs/engineering-studio`.

## Provato dal vivo, attraverso Ganjalf

| Che cosa | Esito |
|---|---|
| **Super Sun Tos** (Veglia) | finito: classi giocabili, mondo di fantascienza, ondate, boss, bottino; file per Windows e Linux; la versione Linux si avvia. Esportato **contro il parere del revisore**, che dava per mancanti cose presenti (vedi sotto) |
| **Archibald Story** (Valdane) | la cartella con i tre trattini si ritrova; pulsanti del prezzo provati da Qwen; il revisore ha trovato una mancanza vera (armi di grado D, C, A, S), aggiunte; file rifatti, versione Linux avviata |
| **L'Isola delle Tre Campane** | la protagonista è ora una ragazza con la spada. Ci sono voluti due messaggi miei per indicare il modello giusto; file rifatti |
| Film nuovo (candele, 25 s) | storyboard in circa 4 minuti, film consegnato, nessun falso allarme sulle scene. Il nome finale era al centro invece che in basso |
| Versione verticale dello stesso film | fatta senza una seconda approvazione, controllo superato |
| Messaggio dopo la consegna | **difetto**: 49.896 token riletti, circa due minuti e mezzo |

## Difetti trovati e corretti (da riprovare dopo l'aggiornamento)

| Difetto | Causa | Correzione |
|---|---|---|
| Il revisore dei giochi dà per mancanti classi, bottino e abilità che ci sono | vedeva solo alcune voci di `game.json`, non i dati in altri file | vede tutti i dati che le regole del gioco leggono |
| Il revisore vede un arco in mano a chi ha la spada | fotografava il personaggio con addosso tutte le sue armi | lo fotografa come nel gioco |
| Chiesta una ragazza, arriva il cavaliere | la ragazza dipinta della libreria si chiama «Rogue» e nessuno lo diceva | la ricerca conosce l'aspetto dei personaggi; la guida la indica |
| Dietro il menu iniziale, un bidone in primo piano | si vedeva dagli occhi del giocatore | una vista aperta, scelta tra quelle libere |
| Otto modifiche rifiutate per un rientro sbagliato, dieci minuti persi | `edit_file` voleva il testo identico | se tutto il blocco è spostato della stessa misura e il posto è uno solo, la modifica viene messa col rientro del file |
| Il cartello di chiusura non si può mettere in basso | il campo non esisteva | `place`: in alto, al centro, in basso |
| Un film cambiato dopo la consegna non viene rifatto | la produzione risultava finita; il modello ha azzerato le fasi a mano | una modifica dopo la consegna fa una nuova versione, rifacendo solo ciò che è cambiato |
| Chat intera riletta a ogni messaggio che cambia parole | gli strumenti offerti dipendevano solo dall'ultimo messaggio, e l'elenco sta in testa al contesto | uno strumento offerto resta per tutta la chat; lo stesso per le guide automatiche |

## GitHub Actions

| Commit | Esito |
|---|---|
| `9f238c4` | tutto verde: 53 riusciti, 5 non necessari |
| `e0988bf` | tutto verde: 44 riusciti, 2 non necessari |
| `d13f293` | due prove fallite, entrambe per un difetto della prova e non del programma |
| `4357686` | tutto verde: 33 riusciti, 1 non necessario |

I due difetti c'erano già prima, e facevano fallire il controllo ogni tanto:

- una prova fingeva un processo numero 4242, e il codice cercava davvero di chiuderlo: questa volta quel numero era quasi certamente il processo delle
  prove stesse. Ora i processi finti hanno numeri che il sistema non può assegnare (corrette tutte le prove con lo stesso difetto trovate);
- un'altra divideva per un numero casuale che circa una volta su 1.700 è zero. Ora confronta tutti i valori, senza dividere. Errore riprodotto con
  la prova vecchia, assente con la nuova.

## Ancora aperto

- Le correzioni qui sopra sono verificate con test automatici; per la vista del menu, il personaggio con la spada e la nuova versione del film anche con il
  motore vero, ma non sul PC.
- I giochi per Windows non sono mai stati avviati su Windows.
- M9 di Creative Studio: **non è dichiarata completa**. Restano da rivedere dal vivo il cartello in basso e la nuova versione dopo una modifica.
- Il riquadro «Interrotta: esportare» resta visibile anche quando il lavoro è stato finito in un turno successivo.
- «Scegli cartella» è spento mentre l'accesso remoto è acceso, anche da questo computer: voluto per sicurezza, ma il messaggio non lo spiega bene.
- Alcuni testi sono ancora in inglese (finestra «Crea progetto», impostazioni di esecuzione, menu delle risposte).

Qwen è tornato a 2 posti in parallelo, com'era prima della prova con 3.
