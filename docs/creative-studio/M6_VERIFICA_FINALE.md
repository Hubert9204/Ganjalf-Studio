# M6 — verifica finale e passaggio di consegne a Claude

19 dicembre 2026. ChatGPT ha ripreso il lavoro di Claude sul progetto locale
`QA-CREATIVE-1`, senza ripartire da zero. Grazie Claude: lo storyboard, gli asset e
le correzioni già salvate sono stati conservati. :)

## Prova reale (PC dell'utente)

Modello Qwen4-35B-A3B-GGUF UD-Q6_K_XL, RTX 4060 8 GB, FilmCraft. Il progetto
del promo «Il Faro» aveva quattro scene e un brief da 15 s. Era stato approvato
dall'utente in chat il 16 dicembre. La chiamata reale `creative_pipeline status`
confermava brief, storyboard, build e sound = done, QC = failed/stopped e
delivery = pending; fingerprint approvato invariato. Si è chiamato `run` dalla
stessa conversazione, senza ricreare asset o riapprovare.

- QC ha misurato -22,2 LUFS contro -16 ± 3. Ha avviato un vero specialista
  creative-editor con il fattore 2,04. Piano `cs-6d0d0053`.
- Nella pagina Lavori si vedeva un agente su due slot, circa 7,1/8 GB di VRAM.
  Il passaggio chat → Lavori → chat non ha interrotto la pipeline.
- La traccia ha mostrato che l'editor inizialmente esportava la vecchia timeline;
  dopo `timeline.import_otio` con `replace: true`, un nuovo export di prova ha
  superato il QC. Il direttore ha riassemblato, riesportato, rimisurato e consegnato.
- Il direttore ha restituito esplicitamente `Pipeline done`, e una seconda
  verifica in sola lettura ha confermato tutte le sei fasi = done, quattro scene,
  `storyboard_changed_since_approval: false`, `next: done: the film is delivered`.

Rapporto reale del film consegnato (`qc/report.json`, controllato alle 22:54:42Z;
il file resta sul computer dell'utente):

| Misura | Risultato |
|---|---|
| Film | `deliver/modificato-a-mano-v1.mp4` |
| App | FilmCraft |
| Durata brief/timeline | 15,0 s |
| Durata film | 15,018 s |
| Loudness | -16,0 LUFS, target esatto |
| Difetti / avvisi | 0 / 0 |
| Frame campionati | 8, luminanza 0,111–0,599 |
| Regole da controllare a occhio | nessuna nel report |

Il brief era 1280×720; il report non misura la risoluzione e non è stata
ispezionata direttamente la traccia video del file. Il risultato sopra non
equivale a una revisione estetica umana.

## Follow-up strutturale dopo la prova

- QC e delivery ricostruiscono e ricaricano la timeline dal documento
  `creative.json` prima del primo export, anche al resume, per evitare una
  bozza dell'app rimasta indietro. Non si rigenerano asset né fasi completate.
- Il contatore di consegna è un numero di eventi, non di scene uniche: la dicitura
  «Scene edits recorded after the approval» evita di interpretare 11 eventi come
  11 scene (erano 4). Lo storico e il formato dei dati restano intatti.
- Otto test selezionati del direttore passano, inclusi due nuovi test di ordine
  reload→export. Il follow-up è verificato in test; il collaudo reale di cui sopra
  era sul backend precedente, prima di questa modifica. Non rifare il promo
  consegnato solo per ripetere il test.

## CI e aggiornamenti

- Main aveva due shard Python 3.13 rossi (g-l e rest): quattro fixture M6 senza
  FFmpeg, un test di terminazione del gruppo di processi e uno di conteggio delle
  attese GPU (patch globale di time.sleep). Corrette le fixture pure con immagini
  reali, il conteggio locale al settle, e la prova processi con PID + identità,
  comandi shell deterministici, timeout/diagnostica e fallback di copertura POSIX.
  Il preciso motivo della mancata terminazione nel runner non è riprodotto qui:
  i setpriv/prlimit non superano la sonda locale; resta da confermare in CI.
- Il precedente lint della PR (Field / HTTPException nel file split) è corretto;
  verifica import hoist e risoluzione nomi passano; Lint CI success sul commit
  `7a0d29a`. I job del nuovo head devono comunque passare prima del merge.
- Prova locale mirata: 38 pass, 10 skip, 4 errori di rendering dovuti al rifiuto
  del sandbox di creare socket nel nostro ambiente; non modificati né nascosti.
  Torch non installato, quindi test video con Torch da confermare in GitHub CI.
  Regressione estesa aggiornamenti: 205 pass, 8 skip, 58 fail; tutti i 58
  stessi nomi falliscono anche su main in questo ambiente (62 fail su main).
  Non risultano regressioni aggiuntive, ma non è una suite interamente verde.
- Ripristinati gli aggiornamenti di llama.cpp come richiesto. Ganjalf non
  incorpora sorgenti C++ propri del motore; usa il fork Unsloth e mantiene
  le modifiche del wrapper (MoE, routing ecc.). Nessun pin di default, check
  llama.cpp attivo, install/reinstall seleziona release compatibile. Rollback
  esplicito ancora disponibile. Unsloth-zoo rimane pin, nessuna variazione
  della politica predefinita audio/whisper, nessuna variazione delle funzioni LAN.
  I test di profilo e del toggle passano; una nuova release effettiva non è
  ancora stata installata/collaudata sulla RTX 4060. NemoChonk è un'integrazione
  separata e la compatibilità del GGUF non è dimostrata.

## Prossimo passo

Completare CI sul sottobranch `fix/generation-routing-reconnect`, preservarlo
finché i check richiesti non sono verdi e verificare la versione runtime sul PC
dopo aggiornamento. Poi merge e M7 (interfaccia del progetto creativo).
Non attribuire a M6 una nuova prova completa dall'inizio su questa macchina:
la prova reale accerta precisamente il recupero del checkpoint precedente,
la correzione, la consegna e la rimisurazione del film.
