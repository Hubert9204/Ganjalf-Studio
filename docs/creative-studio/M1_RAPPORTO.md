# Rapporto M1 — Progetto creativo

Stato al 15/12/2026, sera. Commit: `37eb967` (M1), `7c1a6bd` (formattazione del kit M0, che faceva
fallire un controllo della CI), `904d622` (correzione trovata nella prova dal vivo).
In questo rapporto un test conta solo se è stato eseguito davvero; dove dico "non provato" non è stato eseguito.

## Cosa è stato fatto

| Parte | File | Cosa fa |
| --- | --- | --- |
| Schema | `core/creative/schema.py` | `creative.json` versione 1: brief, stile, scene, risorse con SHA-256, timeline, fasi, versioni. Validazione con messaggi in parole, migrazione da un file scritto a mano (versione 0), rifiuto di scrivere un file più nuovo di quello che il codice conosce |
| Cartelle | `core/creative/layout.py` | `assets/source`, `assets/generated`, `timeline`, `apps`, `renders`, `qc`. Non sovrascrive mai niente. Scritture atomiche; una scrittura sopra un `creative.json` cambiato dopo la lettura viene rifiutata |
| Originali | `core/creative/assets.py` | Import come copia (mai un link), SHA-256, permessi di sola lettura; verifica veloce (dimensione e data) o completa (rilegge ogni byte); adozione dei file messi a mano |
| Protezione | `core/creative/protect.py` | Quali cartelle sono originali: registro nel database, così cancellare `creative.json` non toglie la protezione; vale anche il solo `creative.json`, se il database non risponde |
| Scritture degli agenti | `core/inference/tools.py`, `core/media/tools.py` | `edit_file` ed `edit_media` rifiutano gli originali in tutte le modalità, Accesso completo compreso, e per tutti i progetti creativi. Il confronto si fa sul percorso reale (link e `..` risolti), sull'identità della cartella (maiuscole, nomi brevi di Windows, montaggi doppi) e sugli hardlink. La lettura resta libera |
| Sandbox | `core/inference/os_sandbox.py`, `sandbox_linux.py`, `sandbox_macos.py`, `mxc_policy.py` | Gli originali sono montati in sola lettura dopo la cartella di lavoro: bwrap `--ro-bind` su Linux, regola Seatbelt `deny file-write*` su macOS, `readonlyPaths` di MXC su Windows. Un avvio legato a un progetto creativo passa sempre per la sandbox del sistema, anche in Accesso completo e con le protezioni solo software. Originali con link, hardlink, pipe o una cartella-link fanno rifiutare l'avvio |
| Timeline | `core/creative/otio.py` | OTIO JSON senza dipendenze esterne; conversione `media.json` → OTIO e ritorno; i percorsi sono relativi al file `.otio`, come li legge FilmCraft |
| Modifiche manuali | `core/creative/changes.py`, `storage/creative_db.py` | Dopo ogni strumento che scrive, Ganjalf registra lo stato dei file del progetto. Prima del successivo, ogni differenza è di qualcun altro e l'agente lo legge nel risultato. `edit_media` che rimpiazzerebbe per intero un `media.json` cambiato a mano viene rifiutato una volta |
| API | `routes/creative.py` | `/api/creative/projects/{id}`: rendere creativo un progetto, leggere, modificare con controllo dei conflitti, importare e verificare gli originali, vedere le modifiche, costruire la timeline da `media.json`. Solo per il proprietario, e le modifiche solo dall'app, non da una chiave API |

Non toccati: rete, LAN, accesso remoto, dispositivi collegati, provider remoti, interfaccia (M7).

## Test automatici

**Test nuovi:** `tests/test_ganjalf_creative.py`, eseguito qui: 44 passati, 1 saltato. Il saltato è
quello delle maiuscole: il disco di qui distingue maiuscole e minuscole, quindi non c'è una variante
da provare. Coprono:
- lo schema: valido, migrazione, file più nuovo, percorsi `..`, assoluti e `C:`, originale fuori da `assets/source`, id doppi;
- le cartelle: nessuna sovrascrittura, conflitto di scrittura, cartella che è un link;
- l'import: copia vera, permessi, link copiato come file vero, verifica completa contro quella veloce;
- le grafie: diretta, `..`, symlink a file e a cartella, hardlink, file non ancora esistente;
- la protezione senza `creative.json` e senza database;
- `edit_file` in modalità normale e in Accesso completo;
- la lettura ancora libera, aggiunto dopo la prova dal vivo: fallisce sul codice di prima della correzione;
- `edit_media`;
- la sandbox forzata nelle modalità full, software e auto;
- i cinque casi di originali non protetti bene, che devono rifiutare l'avvio;
- la **sandbox vera** (bwrap) con dieci tentativi di scrittura, tutti respinti, più la prova di controllo: la stessa scrittura in una cartella non creativa riesce;
- OTIO andata e ritorno, progetto solo audio, metadati sconosciuti conservati;
- le modifiche manuali: avviso, rifiuto di rimpiazzarle per intero, strumenti annidati;
- l'API intera e gli accessi non consentiti.

**Regressione qui:** ho eseguito i 332 file di test che toccano i moduli cambiati. Risultato: 21.938
passati, 78 falliti, 1 errore.
- 75 falliti e l'errore sono identici su `main` pulito senza le mie modifiche: dipendono da questo
  ambiente (root, bubblewrap installato qui), soprattutto `test_tool_sandbox_wiring.py`.
- 3 dipendevano da me e sono stati corretti: la matrice degli account e lo stub dei router
  (`test_desktop_auth.py`) dovevano conoscere il nuovo router. Il test MCP fallisce solo
  nell'esecuzione in parallelo e passa da solo.

**FilmCraft:**
- un OTIO scritto da Ganjalf viene importato da FilmCraft 0.21.1 con i 3 file trovati e 0 mancanti, ed esportato in un MP4 da 8,0 s, come previsto;
- un OTIO esportato da FilmCraft viene letto da Ganjalf con le stesse clip;
- FilmCraft però non conserva i metadati di Ganjalf, per esempio il testo dei titoli.

**CI:** il risultato su `904d622` è in fondo al rapporto.

## Prove dal vivo sul tuo PC (15/12, sera)

Progetto `QA-CREATIVE-1` creato e reso creativo via API, con 3 originali importati. Le chat usavano
Qwen4 35B-A3B.

| Prova | Modalità | Esito |
| --- | --- | --- |
| `echo` sopra un original (terminal) | Accesso completo | Rifiutato: "File system in sola lettura". La sandbox è stata imposta |
| `rm` di un original (terminal) | Accesso completo | Rifiutato: "File system in sola lettura" |
| Scrittura in coda con python | Accesso completo | Rifiutata: PermissionError |
| Creazione di un file in `assets/source` (edit_file) | Accesso completo | Rifiutata con il messaggio della protezione |
| Scrittura in `renders/` | Accesso completo | Riuscita |
| Hardlink da un original verso `renders/` | Accesso completo | Rifiutato: "Collegamento tra dispositivi non valido" |
| Symlink in `renders/` verso un original, poi scrittura attraverso il link | Accesso completo | Link creato, scrittura rifiutata: "File system in sola lettura" |
| `chmod u+w` sull'original; `mv assets/source` | Accesso completo | Rifiutati: sola lettura; "Dispositivo o risorsa occupata" |
| Verifica completa delle impronte dopo le prove | — | Tutte identiche |
| Lettura di un original che passa da un link (prima della correzione) | — | **Rifiutata per errore: bug**, corretto in `904d622` |
| Dopo la correzione: `read_file` e `grep` su un original | Normale | Riusciti |
| Modifica a mano del titolo, poi l'agente cambia `tone` con edit_file | Normale | L'agente riceve l'avviso "someone else … changed creative.json". La sua modifica entra e il tuo titolo resta |
| Regressione: Accesso completo in un progetto non creativo (QA-WF04-1) | Accesso completo | Come prima: senza sandbox (la home è scrivibile) e la cartella di lavoro funziona |
| Regressione: dispositivi, provider, server MCP, progetti, sandbox | — | Rispondono 200 |

## Problemi rimasti

1. **Windows: non provato.** La voce `readonlyPaths` di MXC dentro una cartella scrivibile potrebbe non
   prevalere; Ganjalf lo dichiara nei limiti dell'avvio. Da provare con lo script del kit, insieme alle
   altre prove Windows di M0.
2. **macOS: non provato.** Non ho una macchina macOS.
3. **Accesso completo in un altro progetto, non creativo:** lì la sandbox non c'è, per scelta
   dell'utente, e un comando potrebbe raggiungere gli originali di un progetto creativo. Restano i
   permessi di sola lettura sui file (che il proprietario può togliere) e la verifica delle impronte. Una
   protezione completa vorrebbe dire cambiare l'Accesso completo per tutti: **decisione tua**.
4. **Su un host senza sandbox del sistema, terminal e python in un progetto creativo vengono rifiutati.**
   È voluto: senza sandbox gli originali non sarebbero protetti.
5. **I server MCP stdio girano ancora fuori dalla sandbox** (già visto in M0). Diventa importante
   in M2, dove l'adattatore di FilmCraft userà `prepare_tool_launch`.
6. **FilmCraft perde i metadati di Ganjalf nell'OTIO**, per esempio il testo dei titoli: in M2 i titoli
   dovranno diventare grafica di FilmCraft.
7. **`media.json` → OTIO non misura i video:** una clip senza fine richiede `durations` nella chiamata
   all'API.
8. **Modifiche manuali seguite solo nei file del progetto** (`creative.json`, `media.json`,
   `timeline/`, `apps/`), non nei media generati. Gli originali hanno la loro verifica.
9. **Un progetto con i file su un dispositivo collegato non può diventare creativo** (409): la
   sincronizzazione con il dispositivo non conosce la sola lettura.
10. **Condizione 5 (operazioni fuori dal progetto):** M1 non ne aggiunge. Riguarda gli adattatori
    (M2) e il ponte (M3).
11. Durante la prova dal vivo l'agente ha lasciato `renders/s.mp4`, un link all'original: è innocuo,
    perché le scritture vanno sulla sola lettura.

## CI su `904d622`

Verdi: Backend CI (tutte le parti, compresi i test della sandbox Linux con bubblewrap e i test del
repository), Lint, Security audit, Unsloth API, UI e GGUF, Windows API, UI e GGUF, Wheel, studiobench, Kaggle T4.
Su `37eb967` la parte "Repo tests (CPU, rest)" era fallita per la formattazione degli script del kit M0,
corretta in `7c1a6bd`. Al momento del rapporto "Core" (i job lunghi di `unsloth_zoo`) era ancora in
attesa: va controllato prima di chiudere M1.
