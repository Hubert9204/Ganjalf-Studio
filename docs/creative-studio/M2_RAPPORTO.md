# Rapporto M2 — Livello app e primi adattatori

Stato al 15/12/2026, notte. Commit: `990f24c`.
In questo rapporto un test conta solo se è stato eseguito davvero; dove dico "non provato" non è stato eseguito.

## Cosa è stato fatto

| Parte | File | Cosa fa |
| --- | --- | --- |
| Contratto | `core/creative/apps/contract.py` | Versione 1 con cinque capacità: `timeline.import_otio`, `timeline.export_otio`, `timeline.edit` (titoli sulle clip), `frame.render`, `media.export` (H.264, con codifica hardware facoltativa). Parametri controllati e un unico formato di risultato per tutte le app |
| Classificatore | `core/creative/apps/commands.py`, `paths.py` | Ogni comando di FilmCraft passa per id **e per ogni argomento**, anche annidato: lettura, modifica, scrittura, export, distruttivo, sconosciuto. Le scritture vanno solo dentro il progetto e mai negli originali. Le letture fuori dal progetto valgono solo per cartelle concesse a quell'app, montate in sola lettura. I comandi distruttivi servono solo con conferma, quelli non classificati mai. Il testo dei titoli non viene scambiato per un percorso |
| Sandbox | `os_sandbox.py`, `sandbox_linux.py`, `sandbox_macos.py`, `mxc_policy.py` | Il piano di avvio riceve due campi nuovi: le cartelle in sola lettura (l'installazione dell'app) e `gpu`. Su Linux: `--ro-bind` per le cartelle, con quelle sotto `/tmp` montate dopo il suo tmpfs, e `--dev-bind-try` solo per i device della GPU, se concessa. Su macOS e Windows le cartelle vengono lette e l'avvio segnala che la GPU non è stata concessa |
| Permessi per app | `storage/creative_db.py`, `routes/creative.py` | GPU e cartelle esterne: tutto spento all'inizio, revocabile, con ogni modifica registrata nello storico. Cartelle troppo ampie (`/`, la home, lo stato di Ganjalf) rifiutate |
| Installazione | `core/creative/apps/install.py` | FilmCraft 0.21.1 fissato con lo SHA-256 di ogni piattaforma, preso da `SHA256SUMS.txt` della release. Lo scompattamento rifiuta le voci che escono dalla cartella e i file installati sono in sola lettura. Si installa in `~/.local/share/ganjalf/apps`, fuori dai progetti e dallo stato di Ganjalf. Una verifica rilegge il programma |
| Registro | `core/creative/apps/registry.py` | Chiede a FilmCraft stesso, nella sandbox, la versione, i 748 comandi e gli strumenti MCP. Una capacità si spegne, con il motivo, se le manca un comando o se la versione è fuori dall'intervallo collaudato (`>=0.21.0,<0.22.0`) |
| Adattatori | `core/creative/apps/filmcraft.py`, `ffmpeg.py` | FilmCraft headless via MCP; FFmpeg su `media.json` con il render di Ganjalf. All'import FilmCraft riceve la risoluzione e il frame rate della timeline, le clip adattate al formato e i titoli come grafica, perché l'OTIO non li porta |
| Avvio | `core/creative/apps/launch.py`, `mcp.py` | Ogni processo delle app parte con `prepare_tool_launch` in modalità `required`, mai dal percorso MCP stdio non isolato |
| Lucchetto e salvataggi | `core/creative/apps/locks.py` | Due compiti sullo stesso file di progetto si mettono in fila. Un salvataggio sopra un file cambiato nel frattempo viene rifiutato e non scrive niente |
| Strumento per gli agenti | `core/creative/apps/service.py` e collegamenti | `creative_app` è offerto nelle chat e agli agenti che costruiscono, solo nei progetti creativi. Ask chiede prima di ogni chiamata. È conteggiato tra gli strumenti che scrivono per il rilevamento delle modifiche manuali |
| API | `routes/creative.py` | Elenco delle app, installazione, permessi (lettura e modifica), esecuzione di una capacità |

Non toccati: rete, LAN, accesso remoto, dispositivi, provider. Il ponte desktop è M3.

## Test di accettazione del piano

| Test | Esito | Come |
| --- | --- | --- |
| 1. Lo stesso montaggio, chiesto come capacità, riesce con FilmCraft e con FFmpeg senza cambiare chi lo chiede | **Superato** qui e sul tuo PC | Le stesse cinque chiamate con le due app. Qui due film da 8,0 s con stesse clip, stesso ordine e stessi titoli. Sul tuo PC 10 chiamate su 10 riuscite e due film da 5,5 s, 1280×720 |
| 2. Un comando tolto dall'elenco spegne la capacità che lo usa, con il motivo nel registro | **Superato** (test automatico) | "FilmCraft 0.21.1 lacks file.exportMedia"; lo stesso per uno strumento MCP mancante e per una versione fuori intervallo; Ganjalf ripiega su FFmpeg |
| 3a. In Ask un export chiede l'approvazione | **Superato** sul tuo PC | Qwen chiama `creative_app` `media.export`: compare "Waiting for approval". L'ho rifiutato: nessun file creato |
| 3b. Una scrittura fuori dal progetto viene rifiutata dalla sandbox | **Superato** | Il classificatore la rifiuta per primo (sul tuo PC: `../escape.mp4`, `/home/hubert/escape.mp4`, `assets/source/...` con tutte e due le app). Test automatico con il classificatore saltato: il file non arriva sul disco, né in `/tmp` né nella home |
| 4. Due task sullo stesso progetto si mettono in fila | **Superato** (test automatici) | I due compiti non si sovrappongono mai. Due titoli aggiunti insieme finiscono entrambi nel file. Ho verificato che senza lucchetto i due test falliscono |
| Criterio: registro con versione e capacità di FilmCraft | **Superato** sul tuo PC | Installato da Ganjalf in 1,8 s, integro; provenienza "ganjalf"; 5 capacità su 5 attive |
| Criterio: prove su Windows | **Non provato** | Il codice c'è (zip fissato, `readonlyPaths` di MXC), ma non ho una macchina Windows |

## Altri test

- **Test nuovi:** `tests/test_ganjalf_creative_apps.py`, 23 test, tutti eseguiti qui senza salti, compresi quelli con FilmCraft vero (`GANJALF_TEST_FILMCRAFT_ARCHIVE`). Coprono:
  - il contratto;
  - il classificatore: originali, `..`, assoluti, percorsi nascosti negli argomenti, comandi distruttivi e sconosciuti, cartelle concesse in sola lettura;
  - le cartelle in sola lettura non sicure;
  - nella sandbox vera: la cartella dell'app resta intatta e la GPU c'è solo se concessa;
  - il permesso GPU: spento, revocabile, registrato;
  - un archivio con l'hash sbagliato e un tar che esce dalla cartella;
  - il registro;
  - il lucchetto;
  - i salvataggi sopra modifiche manuali, con FilmCraft e con FFmpeg;
  - l'export negli originali;
  - l'API.

  In CI i test con FilmCraft vengono saltati (la CI non ha l'archivio), e anche quelli con FFmpeg se FFmpeg manca.
- **Regressione qui:** ho eseguito i 371 file che toccano i moduli cambiati. Risultato: 24.646 passati, 82 falliti, 2 errori.
  - Tutti i fallimenti si ripetono uguali sul codice di prima di M2, oppure passano da soli e falliscono solo nell'esecuzione in parallelo. Le cause sono questo ambiente (root, bubblewrap, `peft` mancante).
  - L'unico fallimento mio era nella matrice degli account: le rotte `/apps/{app}` non sono rotte di oggetti, ed è corretto.
- **CI su `990f24c`:** il risultato è in fondo al rapporto.

## Problemi rimasti

1. **La GPU nella sandbox non viene usata da FilmCraft.** Con il permesso concesso, i device NVIDIA ci sono (`gpu_devices_granted`), ma l'export con codifica hardware esce identico byte per byte a quello senza GPU (6.978.272 byte). In M0, fuori dalla sandbox, NVENC funzionava. Probabilmente mancano `/sys` o `/proc/driver/nvidia`. Da risolvere in M4 (coordinatore della GPU). Il permesso in sé (spento, concesso, revocato, registrato) funziona.
2. **Windows e macOS: non provati.** Su Windows la lettura delle pipe di MCP non ha il timeout che ha su Linux.
3. **Stile dei titoli diverso tra le app:** FilmCraft li mette a sinistra con il suo carattere, FFmpeg centrati. È lo stesso montaggio, ma l'aspetto non è identico.
4. **`timeline.edit` sa fare solo i titoli.** Tagli e spostamenti passano dalla timeline OTIO (import); altre operazioni si aggiungeranno al contratto, che è versionato.
5. **Accesso completo nei progetti non creativi:** resta com'era (decisione aperta di M1).
6. **Comandi distruttivi:** il classificatore li ferma, ma la conferma dell'utente dall'interfaccia non esiste ancora (M3 per il ponte, M7 per l'interfaccia). Per ora nessun comando distruttivo viene eseguito.

## CI

- Su `990f24c` sono verdi: Backend CI (tutte le parti, compresi i test della sandbox Linux), Lint, Security audit, Unsloth API, UI e GGUF, Windows API, UI e GGUF, Wheel, studiobench, Kaggle T4, Local Agent Guides.
- "Core" di `990f24c` era ancora in corso al momento del rapporto.
- "Core" di M1 (`37eb967`, `904d622`) è finito con successo: con questo M1 è chiuso anche in CI.
