# Rapporto M0 — prove di fattibilità

Stato al 15/12/2026. **M0 non è completata**: le prove sul tuo PC (sandbox di Ganjalf, GPU, Docker,
Windows) non sono ancora state fatte. Qui sotto c'è solo ciò che è stato misurato davvero.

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

## Cosa resta da misurare sul tuo PC

- La prova headless dentro la sandbox vera di Ganjalf (bwrap): stessi passi e prove di fuga.
- La VRAM e i tempi con la GPU NVIDIA, in software e con NVENC.
- L'app con la finestra sul tuo desktop: latenza reale, screenshot.
- Docker: `--network host`, `host-gateway` e il ponte da container (scenari a, b, c).
- Windows: nativo, sandbox di Windows di Ganjalf, Docker Desktop, WSL in NAT e mirrored.

## Decisioni che ne derivano (proposte)

- **Adattatore headless (M2):** `filmcraft-cli mcp` lanciato con `prepare_tool_launch` e la cartella
  dell'app montata in sola lettura; mai attraverso il percorso MCP stdio generico.
- **Ponte desktop (M3):** il modello "il desktop chiama in uscita" regge, con la latenza del giro
  dominata dall'app e non dal ponte. Va aggiunta la classificazione dei comandi.
- **Rendering in Docker:** da decidere dopo le tue misure (scenario a contro c).
