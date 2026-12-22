# Handoff per GPT Sol (da Claude, 22 dicembre 2026)

Leggi prima `M9_RAPPORTO_FINALE.md`; `M9_RAPPORTO.md` resta il tuo registro.
L'utente vuole ogni comunicazione **in italiano**.

## Stato

- M9 **aperta**. Ultimo tuo commit `8705686`: CI verde (Mac saltato).
- Commit miei: `0c1ef09` (cancelli e scritture), `2955d7f` (compiti a gruppi,
  varianti interrotte), `3d65078` (sfondo di default), `f83b9de` (film muto),
  più quelli dei documenti. Controlla la CI degli ultimi.
- Il PC è aggiornato (22/12, 00:30): su QA-CREATIVE-M8 controllo tecnico (solo
  avviso di silenzio), revisione visiva e consegna superati.
- Provati sul PC: rifiuto della vecchia approvazione, nuova approvazione,
  montaggio, variante 9:16 `cover` con FilmCraft (`m9f-filmcraft-cover`), titolo
  `contrast` via FilmCraft. Il motore di QA-CREATIVE-M8 è tornato `ffmpeg`.

## Invarianti nuove: non romperle

1. `creative.json` **racconta**, non autorizza. Ogni cancello va verificato anche
   nel database (`core/creative/pipeline/approvals.py`, tabella
   `creative_seals`). Un nuovo cancello = una nuova registrazione lato server e
   un test che prova a falsificarlo nel file.
2. Usa `approvals.storyboard_approved(workdir, doc)`, mai il solo
   `board["approved"]`.
3. Ogni certificato scritto in `phases.qc.verified_draft` va seguito da
   `approvals.record_certificate`.
4. Ogni lettura-modifica-scrittura di `creative.json` passa da `state.update` o
   sta dentro `layout.lock(workdir)`.
5. Compiti per specialisti su più scene: usa `director._tasks` (8 scene).
6. Non approvare storyboard, permessi o voce per conto dell'utente. Il 22/12 ha
   autorizzato Claude ad approvare gli storyboard dei soli **progetti di prova**;
   per te chiedi a lui.

## Da fare, in ordine

1. **Sul PC:** sfondo di default su un account senza sfondo salvato (quello
   dell'utente ne ha uno suo: non rimuoverlo senza chiedere), poi rimozione e
   ricarica.
2. **Tre specialisti veri in parallelo**: servono almeno 3 slot del modello.
   Controlla la VRAM (RTX 4060 8 GB) prima di alzarli.
3. **Trailer di 90 s**: materiali e approvazione dell'utente, spesa 0 €, tutto
   locale. Tieni d'occhio la revisione visiva (`agents.py`: `visual_qc` = 12
   passaggi, 180 s); se risulta incompleta, scala il limite col numero di fogli
   in `qc/frames/review-*.jpg`, con un test.
4. QC e certificato per variante; asset degli editor scelti dal direttore con
   provenienza transitiva; un effetto animato reale.
5. Consenso voce: legarlo a un dato lato server (il registro
   `creative_generations` non salva la voce scelta).

## Aperti, visti nel collaudo

- Una volta il selettore rapido ha caricato Qwen con 8.192 token
  (`requested_context_length` 0); dopo il riavvio 128.000. Non riprodotto.
- A finestra piena il risultato dello strumento è omesso (il codice di
  approvazione si perde) e la chat mostra `INTERRUPTED_REPLY_MESSAGE`
  (server riavviato / pagina chiusa), che è fuorviante.
- Variante `cover`: titolo a sinistra con FilmCraft, centrato con FFmpeg.

## Comandi

```bash
cd studio/backend
HF_HUB_OFFLINE=1 \
GANJALF_TEST_FILMCRAFT_ARCHIVE=/home/claude/m0/dl/filmcraft-0.21.1-linux-x86_64.tar.gz \
  /home/claude/venv/bin/python -m pytest tests/test_ganjalf_creative*.py \
  tests/test_ganjalf_media.py tests/test_ganjalf_supervisor.py -q

cd ../frontend && npm run typecheck && npm test && npm run i18n:check:strict
```

`npm test` supera i 9 minuti: eseguilo in background. Sul PC dell'utente:
`cd ~/Ganjalf-Studio && git pull && bash scripts/ganjalf-launch.sh`.

## Vincoli dell'utente

Non disabilitare meccanismi di sicurezza né CI; non dichiarare completato ciò che
non è provato; non inventare benchmark; nessun segreto nei commit; non limitare
LAN, accesso remoto, dispositivi e provider esistenti; nessun provider remoto o
chiamata a pagamento per Creative Studio; commit direttamente su `main`.

## HDR e trailer da 90 s (22/12, 01:00)

- `ae0ba9e` + `182f794`: i video HLG/PQ vengono convertiti (`assemble.sdr_source`)
  prima del montaggio, con curva `hable` (picco 2.5) scelta a occhio sul girato
  vero: `mobius` bruciava cieli e fogliame. Chi costruisce una timeline deve
  passare `run=` a `media_project`.
- Test Trailer: la cartella ha **46 video (circa 20 minuti)**, non solo gli otto
  importati (errore mio corretto). Fogli a contatto in `qc/survey/`.
- **Fatto:** `deliver/test-trailer-v2.mp4` (90 s) consegnato il 22/12, QC
  superato. Resta di M9 solo: tre specialisti veri in parallelo.
- Da risolvere: conflitto di VRAM tra LLM e Chatterbox durante la fase voce;
  timeout di 120 s del revisore visivo quando l'LLM gira su CPU.

## Aggiornamenti di llama.cpp

Attivi per scelta dell'utente (confermato il 22/12): vuole il supporto ai modelli
nuovi. Non ripristinare pin o blocchi.
