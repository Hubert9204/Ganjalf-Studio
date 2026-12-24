# Notte del 24/12/2026: stato del lavoro (checkpoint)

Aggiornato alle 04:33. Commit di riferimento all'inizio: `b933199` (CI verde).

| | |
|---|---|
| Milestone in corso | M4 (Game Studio, prove vere) e M1/M2 (difetti trovati usando Ganjalf) |
| Prima ondata su GitHub | `fe631c0` … `397290d` (8 commit), CI in corso |
| Commit solo locali | `eaf0e4f`, `b2cf461` |
| Versione installata sul PC | `b933199`: le correzioni di stanotte non sono provabili lì finché l'utente non aggiorna |

## Prove vere sul PC (Qwen4-35B-A3B)

1. QA-NOTTE-FIORI, programma da terminale con un file mancante apposta: conclusa bene.
2. QA-CREATIVE-1, tre attività insieme: **bloccata 13 minuti**, causa trovata e corretta (`397290d`).
3. Coda con due posti e tre richieste: la terza aspetta e risponde, nessuna persa.
4. QA-NOTTE-GIOCO-1 ("giochino" della lumaca): in corso. Lo strumento dei giochi non è stato offerto: corretto (`eaf0e4f`).
5. QA-NOTTE-GIOCO-2 (isola con le tre campane): in corso.

## Prossime azioni

- Leggere l'esito dei due giochi, chiedere una modifica successiva, provare l'esportazione.
- Seconda ondata di commit quando la prima è verde.
- Rapporto finale: `docs/notte-2026-12-24/RAPPORTO.md`.
