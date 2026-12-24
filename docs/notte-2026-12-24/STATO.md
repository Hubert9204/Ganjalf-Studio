# Notte del 24/12/2026: stato del lavoro (checkpoint)

Aggiornato alle 05:35. Commit di riferimento all'inizio: `b933199` (CI verde).

| | |
|---|---|
| Prima ondata su GitHub | `fe631c0` … `397290d` (8 commit), CI verde |
| Seconda ondata | da `eaf0e4f` in poi, un solo push alle 05:35 |
| Milestone in corso | M4 (il gioco esportato parte davvero?), poi difetti di M1, M5 e M7 |
| Versione installata sul PC | `b933199`: le correzioni di stanotte non sono provabili lì finché l'utente non aggiorna |

## Prove vere sul PC (Qwen4-35B-A3B)

1. QA-NOTTE-FIORI, programma da terminale con un file mancante apposta: conclusa bene.
2. QA-CREATIVE-1, tre attività insieme: **bloccata 13 minuti**, causa trovata e corretta (`397290d`).
3. Coda con due posti e tre richieste: la terza aspetta e risponde, nessuna persa.
4. QA-NOTTE-GIOCO-1 ("giochino" della lumaca): finito, ma come pagina HTML perché lo strumento dei giochi non è stato offerto: corretto (`eaf0e4f`).
5. QA-NOTTE-GIOCO-2 (isola con le tre campane): finito ed esportato in 33 minuti.
6. Modifica successiva dello stesso gioco (cucciolo che segue, orso più debole): finita ed esportata in 29 minuti.
7. Immagini e ragionamento: 174 token riletti dopo ogni immagine contro 40.131 (`0984218`).

## Prossime azioni

- Far partire il file esportato, non il progetto.
- Rapporto finale: `docs/notte-2026-12-24/RAPPORTO.md`.
