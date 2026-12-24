# Stato

| Milestone | Stato |
|---|---|
| M0 analisi | completata il 24/12/2026; restano le misure sul PC |
| M1 primo utente esterno | falle di rete chiuse, da ripetere sul PC; manca il collaudo con un modello vero |
| M2 knowledge base | prima parte fatta (sotto) |
| M3 fonti | prima parte scritta e provata con test automatici; nessuna prova con un modello vero |
| M4-M9 | non iniziate |

## Fatto nella notte del 24/12

| Che cosa | Prima | Adesso | Verifica |
|---|---|---|---|
| Programma compilato da un ospite | raggiungeva router e servizi del computer | solo internet, tramite un proxy che rifiuta gli indirizzi locali | attacco vero ripetuto qui; test automatici |
| Collegamenti senza controllo (UDP, raw, MPTCP, vsock, fast open) | possibili | rifiutati dal sistema | test automatici sul kernel |
| `check_page` di un ospite | apriva servizi locali | rifiutati, anche dalle richieste della pagina | test automatici con Chromium |
| Parole italiane | «resistenza» non trovava «resistenze» | trovate in ogni forma | test automatici e ricerca dal vivo |
| Tabelle dei PDF in LaTeX | «Coefciente», «Efcienza», «Ofset» | parole intere | test automatici e file vero |
| Libro scansionato oltre 20 pagine | documento rifiutato per intero | letto tutto; una pagina rovinata viene segnalata e non ferma le altre | test automatici |
| Lingua dell'OCR | solo inglese | lingua del computer più inglese | OCR vero in italiano: 0,6 s a pagina su un processore |
| Cartella del computer per un ospite | impossibile dal browser | Impostazioni, Account, «Cartelle da consultare» | due browser, server vero, vettori finti |
| Copia dell'archivio | raddoppiava lo spazio | copia senza peso dove il disco la permette; altrimenti, oltre 1 GB, nessuna copia | test automatici e server vero (0 copie, originali identici) |
| Formule rovinate nel testo dei PDF | citate come se fossero giuste | la ricerca segnala i passaggi sospetti; `view_document_page` mostra la pagina stampata | test automatici; manca la prova con un modello vero |
| Ricerca senza riscontro | passaggi vicini presentati come risposta | avviso quando nessuna parola cercata compare | test automatici |

Prova con due browser e un server vero: il proprietario assegna `Dispense`, l'ospite la trova, cerca e apre i documenti; un secondo ospite riceve
404 su ricerca e documenti; l'ospite che prova a collegare una cartella da solo riceve 403.

## Limiti noti

- Un programma dell'ospite non può aprire porte né collegarsi a un proprio server locale: non può provare un sito nel terminale.
- Le cartelle si scelgono dal computer o dalla sua rete, non con l'accesso remoto.
- La ricerca per significato usa ancora il modello inglese: il confronto con quelli multilingue va fatto sul PC.
- Le formule restano rovinate nel testo indicizzato: il modello può aprire la pagina, ma se lo faccia davvero va visto sul PC.
- Le citazioni non sono ancora controllate una per una dopo la risposta.
