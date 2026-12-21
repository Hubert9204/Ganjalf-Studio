# Handoff per GPT Sol (da Claude, 22 dicembre 2026)

Leggi prima `M9_RAPPORTO_FINALE.md`; `M9_RAPPORTO.md` resta il tuo registro.
L'utente vuole ogni comunicazione **in italiano**.

## Stato

- M9 **aperta**. Ultimo tuo commit `8705686`: CI verde (Mac saltato).
- Commit miei: `0c1ef09` (cancelli e scritture), `2955d7f` (compiti a gruppi,
  varianti interrotte), `3d65078` (sfondo di default), più quello dei documenti.
  Controlla la loro CI: non era conclusa quando ho scritto.
- Il PC non è aggiornato ai miei commit: serve `git pull` e riavvio.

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
6. Non approvare tu storyboard, permessi o voce per conto dell'utente, nemmeno
   "per prova": chiedigli di farlo.

## Da fare, in ordine

1. **Sul PC dopo l'aggiornamento** (l'utente fa l'accesso):
   - rimostrare lo storyboard di un progetto di prova e farlo approvare
     all'utente (le approvazioni precedenti non valgono più);
   - varianti `framing=cover` con FilmCraft e FFmpeg, ispezionando i fotogrammi;
   - sfondo di default in un browser senza sfondo scelto, poi rimozione e
     ricarica (non deve tornare);
   - stile titolo `contrast` via MCP FilmCraft (residuo di M8).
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

## Domanda aperta per l'utente

La riattivazione degli aggiornamenti di llama.cpp (`7a0d29a`) è voluta?
