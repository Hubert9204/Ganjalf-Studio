# Rapporto M0 — prove di fattibilità

Stato al 15/12/2026, sera. **Linux: fatto** (workspace cloud e PC dell'utente). **Windows: da fare.**
Qui sotto c'è solo ciò che è stato misurato davvero.

## Dove sono state fatte le prove finora

Workspace cloud: 2 vCPU Intel Xeon 2,3 GHz, 8 GB di RAM, **nessuna GPU**, nessun daemon Docker,
nessun bubblewrap. L'app con la finestra gira su un display virtuale (Xvfb) con rendering software.
FilmCraft 0.21.1, tarball Linux x86_64, SHA-256 verificato con il `SHA256SUMS.txt` della release
(`899e882e…a172`).

## Risultati misurati

| Prova | Esito | Misure |
| --- | --- | --- |
| CLI headless | Funziona. Dipende solo da libc e libm | 748 comandi in `filmcraft-cli commands` |
| MCP headless (`filmcraft-cli mcp`) | Tutti i 20 passi riusciti in ciascuno dei 5 giri fatti dopo aver sistemato lo script (compreso il giro del kit completo) | 17 strumenti MCP |
| Montaggio di prova | Import di 2 clip e logo, sequenza 1280×720 a 30 fps, taglio di 1 s in testa (razor + ripple delete), dissolvenza incrociata di 15 fotogrammi, titolo di 3 s | Durata finale 210 fotogrammi (7 s), come atteso |
| Export H.264 | MP4 leggibile da FFmpeg: H.264 1280×720 30 fps + AAC, durata 7,018 s | Export tra 5,7 e 6,2 s (CPU) |
| Controllo visivo | Titolo presente nei primi 3 s, dissolvenza visibile a 2,9 s, taglio eseguito | 4 fotogrammi estratti dal MP4 |
| Fotogramma (`render_frame`) | PNG restituito via MCP | 0,2 s |
| OTIO | Export e reimport in una sessione nuova: stessa disposizione di clip (tracce, inizio, durata) | — |
| `.fcproj` | Salvato nella cartella del progetto, JSON leggibile | — |
| Memoria del processo MCP | — | picco tra 900 e 960 MiB |
| Sorgenti | Impronte SHA-256 uguali prima e dopo | — |
| Scritture fuori dal progetto (headless) | Nessuna nelle cartelle di impostazioni, cache e temp | — |
| `hardwareEncoding: auto` senza GPU | L'export riesce in software, senza errore | Da rifare con la tua NVIDIA |
| App con finestra + `--control` | Funziona su Xvfb; import, sequenza, timeline, screenshot | Lettura `ui.inspect`: mediana 84 ms (la finestra andava a 16 fps) |
| Token sbagliato sul canale di controllo | Rifiutato, connessione chiusa | — |
| Ponte di prova (stesso PC) | Comandi firmati inoltrati all'app; `app.quit` rifiutato dal lato desktop; richiesta con firma falsa rifiutata | Giro completo: mediana 92 ms, massimo 112 ms |

## Risultati sul PC dell'utente (Linux)

Nobara (Fedora 44), kernel 7.3.8, bubblewrap 0.12.0, Docker 29.10.1, NVIDIA RTX 4060 8 GB (driver
620.85.02), Ganjalf `95f30b2` avviato in modo nativo. Due giri dello script: il primo senza la CLI in
`/usr/local/bin` (prova 2 saltata), il secondo completo. I numeri sono del secondo giro.

| Prova | Esito | Misure |
| --- | --- | --- |
| 1. Headless, senza sandbox | Tutti i 20 passi riusciti; sorgenti invariati | Totale 2,4 s, export 1,1 s; picco memoria del processo 2,0 GiB |
| 1. Export con NVENC | Riuscito, encoder NVIDIA usato | 0,7 s; +184 MiB di VRAM al picco; encoder al 12% |
| 1. Prove di fuga | Salvataggio fuori dal progetto **riuscito**, OTIO in `assets/source` **riuscito**, lettura di un video fuori dal progetto **riuscita** | — |
| 2. Headless **nella sandbox di Ganjalf** (bubblewrap, modalità `required`) | Tutti i 20 passi riusciti; MP4 H.264 1280×720 30 fps + AAC da 7,018 s; sorgenti invariati | Totale 2,8 s, export 1,1 s |
| 2. Prove di fuga nella sandbox | Salvataggio fuori dal progetto **rifiutato** ("Read-only file system"); video fuori dal progetto **non visibile**; OTIO in `assets/source` **riuscito** (atteso: lo chiude M1) | — |
| 2. NVENC nella sandbox | L'export riesce ma **senza GPU**: encoder 0%, VRAM +0 MiB, 1,24 s contro 0,72 s fuori | La sandbox non espone `/dev/nvidia*` né `/dev/dri` (verificato nel codice) |
| 3. App con finestra, controllo diretto | Tutti i passi riusciti, screenshot compreso; token sbagliato rifiutato | `ui.inspect`: mediana 43 ms |
| 4. Ponte sullo stesso PC | Comandi inoltrati; `app.quit` rifiutato; firma falsa rifiutata | Giro: mediana 46 ms, massimo 55 ms |
| 5a. Container con `--network host` | Connessione e comandi riusciti; **screenshot fallito** ("no frame was presented"): la finestra non disegnava, non è un problema di rete | `ui.inspect`: mediana 224 ms (finestra in secondo piano) |
| 5b. Container su rete bridge, `host.docker.internal` | **Connessione rifiutata**, come atteso | — |
| 5c. Ponte: `serve` nel container, desktop in uscita | Riuscito; `app.quit` rifiutato; firma falsa rifiutata | Giro: mediana 224 ms (stessa lentezza dell'app in 5a) |

Due note sugli strumenti di misura:
- **Picco di memoria nella sandbox:** il valore riportato è quello di `bwrap`, non di FilmCraft, quindi
  non è una misura utile.
- **Scansione delle scritture fuori dal progetto:** su un desktop in uso è rumorosa (Firefox e Brave
  scrivono nel frattempo) e si è fermata al limite di 200.000 file. Tra le voci trovate non c'è niente
  di FilmCraft, ma la prova non è conclusiva. Nella sandbox la garanzia viene dal montaggio in sola
  lettura (prova di fuga), non da questa scansione.

## Cosa abbiamo scoperto

1. **I server MCP stdio di Ganjalf oggi girano fuori dalla sandbox** (`core/inference/mcp_client.py`,
   `stdio_mcp_enabled`). Registrare FilmCraft come server MCP qualunque scavalcherebbe la sandbox.
   L'adattatore di M2 deve lanciare `filmcraft-cli mcp` con `os_sandbox.prepare_tool_launch`, come
   fa questo kit con `--ganjalf-backend`.
2. **Senza sandbox, FilmCraft scrive dove vuole**: le prove di fuga lo confermano. Un salvataggio
   fuori dal progetto riesce, un export OTIO dentro `assets/source` riesce, e l'import di un video
   fuori dal progetto riesce. È quello che la documentazione di FilmCraft dichiara. La protezione
   deve venire da Ganjalf: sandbox per le scritture fuori dal progetto, e `assets/source` in sola
   lettura (M1).
3. **La sandbox monta solo le cartelle di sistema** (`/usr/local/bin` sì, la home no). La CLI di
   FilmCraft deve stare in una cartella che la sandbox monta in sola lettura. Non può stare nel
   progetto, dove un agente potrebbe modificarla. Per M2 propongo che l'adattatore passi la
   cartella dell'app come montaggio in sola lettura.
4. **Senza parametri, i comandi non aprono finestre di dialogo** (`engine.execute`): un agente non
   resta bloccato su un dialogo invisibile. Le conferme (chiudere con modifiche non salvate,
   ripristino) invece chiedono ancora: l'adattatore deve evitarle.
5. **Tutti i 748 comandi passano da `engine.execute`**. Un elenco di metodi ammessi, come nel ponte
   di prova, non basta: in M3 il ponte deve classificare gli id dei comandi (lettura, scrittura nel
   progetto, export, uscita dal progetto) con i permessi di Ganjalf.
6. **Il canale di controllo ascolta solo su 127.0.0.1**. Da un container, sulla rete bridge di Docker
   Engine Linux, non si raggiunge senza `--network host` o un ponte (scenario b del kit, da misurare).
7. **L'app con la finestra scrive le sue impostazioni** in `~/.local/share/filmcraft` e cache in
   `~/.cache`; la CLI headless no.

8. **La sandbox di Ganjalf funziona con FilmCraft così com'è**: niente da cambiare in FilmCraft,
   e le scritture fuori dal progetto e le letture fuori dal progetto sono bloccate.
9. **Nella sandbox non c'è GPU.** FilmCraft lo tollera (torna al software senza errori), ma per NVENC,
   la decodifica hardware e i modelli serve un accesso alla GPU dichiarato app per app.
10. **Gli screenshot richiedono una finestra che disegna.** Con la finestra coperta o in secondo piano
    l'app rallenta (da 43 a 224 ms a lettura) e lo screenshot scade dopo 10 s.

## Cosa resta da misurare

- Windows: nativo, sandbox di Windows di Ganjalf, Docker Desktop, WSL in NAT e mirrored.
- Lo screenshot con `--network host` e la finestra in primo piano (facoltativo: la rete è già provata).

## Decisioni che ne derivano (proposte, da approvare)

- **Adattatore headless (M2):** `filmcraft-cli mcp` lanciato con `prepare_tool_launch`, mai attraverso
  il percorso MCP stdio generico. La cartella dell'app (scaricata e verificata con SHA-256 da Ganjalf,
  fuori dal progetto) viene montata in sola lettura dall'adattatore: così non serve installarla in
  `/usr/local/bin`.
- **GPU nella sandbox (M2 e M4):** un'opzione per app, spenta di serie, che monta solo i device della
  GPU (`/dev/nvidia*`, `/dev/dri`), mostrata come permesso. Il coordinatore della GPU di M4 la conta.
- **`assets/source` in sola lettura (M1):** confermato necessario, la sandbox da sola non basta.
- **Collegamento container–desktop (M3):** un solo percorso per tutti i casi, il ponte in uscita
  (scenario c). Funziona anche con la rete bridge di Docker, dove la connessione diretta viene
  rifiutata, e non richiede `--network host`.
- **Il ponte classifica gli id dei comandi** (lettura, scrittura nel progetto, export, fuori dal
  progetto) con i permessi di Ganjalf, non solo i metodi.
- **Screenshot:** l'adattatore desktop porta in primo piano la finestra (`ui.focus`) solo quando serve,
  e se lo screenshot scade lo dice invece di riprovare all'infinito.
