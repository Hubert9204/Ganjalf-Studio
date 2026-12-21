# M9 — estensione Creative Studio: incrementi A, B, C e D

## Stato e consegna al prossimo agente

M8 è stato accettato dall'utente, con la precisazione che il trailer v1 non
è visivamente migliorato rispetto ai tentativi precedenti. Vedi
M8_QC_HANDOFF.md. Non modificare la consegna v1 e non retrodatare un esito
di qualità o un'autorizzazione.

**M9 è aperta. Questo incremento non è il collaudo M9 completo.**

### Implementato

- Preferenza per progetto in `creative.json` (`extra.apps.engine`: `auto`,
  `filmcraft`, `ffmpeg`), modificabile nella scheda Applicazioni. Salvataggio
  con SHA-256 atteso, preservando gli altri campi extra. Il valore storico
  `extra.apps.prefer` rimane un ordine di preferenza per la modalità automatica.
- Il router automatico richiede importazione OTIO, esportazione e ispezione
  nello stesso motore; una scelta manuale indisponibile genera un errore
  esplicito, non un fallback silenzioso. Le chiamate con un'app esplicita
  restano possibili. Il direttore conserva il motore dopo l'importazione;
  le nuove certificazioni di QC lo registrano per la consegna dopo un reboot.
  Una certificazione preesistente può non contenere tale provenienza.
- Il registro FilmCraft verifica anche sequence.settings, clip.fitToFrame e
  clip.audioGain (comandi usati dall'importazione). FFmpeg non pubblicizza
  più le operazioni riservate alla finestra desktop.
- L'ordine dei formati nel brief conta (prima il formato principale);
  16:9 = 1280x720, 9:16 = 720x1280, 1:1 = 1080x1080. I duplicati
  vengono rimossi. I formati espliciti in pixel sono supportati.
- Nuova azione `creative_pipeline`:

  ```json
  {"action":"variant","sequence":"verticale-01","format":"9:16"}
  ```

  Richiede storyboard corrente approvato, risorse già presenti, eventuali
  take vocali presenti e consenso valido. Il formato dev'essere nel brief
  approvato. Crea un bundle in `renders/variants/verticale-01/` con media.json,
  OTIO, progetto del motore, draft MP4 e manifest con digest e motore.
  Non sovrascrive una sequenza omonima, la timeline principale, il report
  QC o la consegna. L'output è una **bozza non revisionata**; il QC principale
  rifiuta tali percorsi anziché attribuire loro il report del montaggio
  principale. Un errore lascia il manifest in stato failed per diagnosi.
- I render FFmpeg concorrenti non usano più gli stessi nomi dei file
  temporanei dei titoli né dell'MP4 parziale. Questo evita contaminazioni
  di testo fra due formati dello stesso progetto.

### Verifiche

- Regressione locale Creative Studio: 129 passati, 7 saltati, 8 falliti.
  Tutti gli 8 fallimenti sono dovuti al controllo positivo del sandbox
  impossibile su questo host cloud (socket: Operation not permitted,
  OS_ISOLATION_UNAVAILABLE); 7 sono prove già esistenti, l'ottava è il
  nuovo export verticale in sandbox. Nessun controllo di sicurezza è stato
  alterato e non si deve considerare la regressione integralmente verde.
- Prova FFmpeg vera su fixture sintetica: variante 720x1280 verificata con
  ffprobe, timeline principale invariata. Il runner di fixture esegue
  esclusivamente i comandi su file artificiali: non prova la sicurezza
  del sandbox. Il test parallelo prova la separazione dei titoli.
- Dopo gli ultimi ritocchi: 11 test backend mirati e 8 test UI/API passati;
  Ruff e formatter OK. Typecheck frontend completato senza errori.
  La CI del precedente commit
  runtime M8 d349a6a2 era completa: 14 workflow riusciti, 1 saltato.
  Controllare i workflow di questo nuovo commit prima di dichiarare verde.

### Collaudo reale incremento A — 21 dicembre 2026

Sul PC, tramite Brave e Ganjalf, con Qwen e lo stesso storyboard sintetico
del progetto QA-CREATIVE-M8 (due immagini da tre secondi, titoli, nessuna
musica/voce). Il tester GPT ha approvato **solo lo storyboard sintetico**
come operazione di QA autorizzata; non è una revisione personale dell'utente.
Il trailer Drogo consegnato non è stato modificato. L'importazione incrociata
degli originali protetti è stata correttamente rifiutata; la prova usa due
immagini generate già disponibili. Entrambi gli adattatori risultavano
utilizzabili, FilmCraft 0.21.1 e FFmpeg.

Il solo cambio della preferenza di progetto, senza indicare l'app nella
chiamata `creative_pipeline action=variant`, ha prodotto questi quattro
file effettivamente verificati con ffprobe e SHA-256:

| Sequenza | Motore | Risoluzione | Durata | Codec | SHA-256 (prefisso) |
| --- | --- | --- | --- | --- | --- |
| m9-filmcraft-v | FilmCraft | 720×1280 | 6.016 s | H.264 + AAC | e009e749c168 |
| m9-ffmpeg-v | FFmpeg | 720×1280 | 6.000 s | H.264 + AAC | 5188147d4333 |
| m9-ffmpeg-square | FFmpeg | 1080×1080 | 6.000 s | H.264 + AAC | 508e36b5c9e2 |
| m9-ffmpeg-landscape | FFmpeg | 1280×720 | 6.000 s | H.264 + AAC | 82c623d1c855 |

Tutti i manifest hanno lo stesso digest di produzione:
`1c5a79f79d0a6bbae04bad3d485d9b6367e58b75db77abbd9aa26909c9cd7346`.
L'hash FilmCraft è rimasto invariato anche dopo i render FFmpeg; i due hash
delle immagini originali della prova coincidono con quelli registrati
prima del test. Storyboard approvato, montaggio/audio/QC/consegna principali
rimasti in sospeso. I quattro output sono bozze non certificate.
Non è stato svolto un controllo percettivo dei titoli/audio né un collaudo
della voce o della musica con questo storyboard. Nessuna conclusione sulla
qualità estetica o sul parallelismo di tre specialisti.

### Incremento B — elenco e anteprima delle varianti

- Scheda Varianti separata da Qualità e consegna, con motore, dimensioni,
  stato, errori, segnalazione della produzione precedente e anteprima delle
  bozze. Anche un manifest che afferma di essere certificato resta
  non revisionato.
- Nuovo endpoint autenticato e riservato al proprietario, con nome di
  sequenza validato, percorso obbligatorio della bozza, rifiuto di symlink
  e hardlink, controllo SHA-256 prima della risposta, no-store. Il catalogo
  non esegue hash completi ad ogni polling. L'anteprima riutilizza il limite
  esistente di 128 MiB del browser; per file più grandi usare la cartella.
- La chiamata reale di Qwen a timeline.inspect restituiva solo un messaggio
  di successo, benché Result.details contenesse l'ispezione strutturata:
  ora il testo del tool include i dati della timeline. Non espone
  indiscriminatamente il contenuto di details di altri comandi.
- Test mirati: 3 backend (catalogo, integrità, ispezione), 6 casi di
  isolamento dell'endpoint, 3 verifiche della copertura delle rotte,
  9 test UI/API; tutti passati. Ruff e formatter OK.
  La nuova interfaccia è stata verificata sul PC nel collaudo seguente.

### Collaudo reale incremento B — 21 dicembre 2026

Sul PC, nella scheda Varianti di QA-CREATIVE-M8, tutte e quattro le bozze
sono elencate correttamente come non certificate. Aperta ogni anteprima:
il video del browser ha raggiunto readyState=4 con le rispettive dimensioni
attese e durata di 6 secondi (FilmCraft 6,016 s). Ispezionati i primi frame:
il materiale orizzontale nelle varianti verticali conserva l'inquadratura,
ma lascia ampie bande nere. Il risultato non è un vero reframing verticale
di qualità. Non dichiarare superata la revisione artistica.

In una nuova chat Qwen, due chiamate in sola lettura a timeline.inspect
hanno restituito nel testo del tool dati effettivi: 720×1280 a 30 fps,
due clip da tre secondi, due titoli con bounding box e overflow=false,
nessuna traccia audio. Misurazione FilmCraft dall'app, FFmpeg dal font.
Qwen ha riportato correttamente entrambi gli esiti e non ha scritto file.
Il progetto reale del trailer resta invariato.

### Incremento C — primi adattatori specializzati

Release ufficiali fissate e digest SHA-256 degli asset rilevati dalla
metadata API GitHub per Linux x86_64/aarch64, Windows x64/arm64, macOS
universale. Documentazione MCP e codice delle release consultati:

- [SoundCraft 0.21.0](https://github.com/storytold/soundcraft/releases/tag/v0.21.0):
  `audio.mix`, da 1 a 8 tracce, livelli e posizione temporale, mix WAV
  e sessione modificabile .scraft.
- [PhotoCraft 0.24.6](https://github.com/storytold/photocraft/releases/tag/v0.24.6):
  `photo.sharpen`, intensità controllata, PNG e documento .pcraft.
- [EffectCraft 0.27.0](https://github.com/storytold/effectcraft/releases/tag/v0.27.0):
  `graphics.title_card`, titolo statico trasparente PNG e progetto .ecproj.

Installazione esplicita nella scheda Applicazioni, riservata al proprietario,
archivio verificato contro digest pinned, manifest e percorso CLI controllati.
Il router non confonde questi comandi con il motore timeline. Niente
comandi MCP arbitrari, niente fallback, niente concessioni GPU o cartelle
esterne. Input obbligatoriamente media regolari del progetto, rifiuto
di link e output omonimi; ogni nuovo risultato in una propria cartella
in assets/generated. OS sandbox obbligatorio, cartella applicazione in sola
lettura e MCP limitato a radice di lettura del progetto e radice di scrittura
del singolo risultato. Il probe esegue davvero l'operazione su un progetto
sintetico temporaneo e verifica l'output (mix non silenzioso, PNG modificato,
titolo non vuoto con trasparenza). L'app non si dichiara utilizzabile se il
probe fallisce, anche se il pacchetto è installato.

Queste sono prime capacità specifiche, non integrazioni complete degli
editor: il risultato non è ancora adottato automaticamente nel manifesto
creative.json o nello storyboard approvato. Un'operazione fallita può lasciare
un bundle parziale per diagnosi, non riutilizzato silenziosamente.
Nessuna decorazione animata o integrazione audio con il direttore è
certificata. Nessuna app nuova è stata ancora installata sul PC:
le prove con MCP simulato non sono equivalenti al collaudo reale.

Test locali: 141 passati, 10 saltati (inclusi i tre probe con archivi
ufficiali, opt-in), 9 deselezionati per precedenti incompatibilità
sandbox del cloud. Tre fallimenti ulteriori riguardano il controllo
positivo del sistema sandbox: /usr/bin/bwrap in questa macchina è di
proprietà nobody/nogroup e non è ritenuto affidabile dal runtime; nessuna
deroga alla sicurezza introdotta. Dieci test UI passati, ESLint, TypeScript,
Ruff e formatter OK. CI GitHub da verificare sul nuovo commit.

### Collaudo reale incremento C — 21 dicembre 2026

Sul PC, scheda Sistema: 74,7 GB liberi prima dell'installazione.
Sono state installate dalla scheda Applicazioni le tre release ufficiali;
il registro ha confermato i rispettivi percorsi CLI nel proprio spazio.
EffectCraft 0.27.0 ha superato il probe sandbox con titolo trasparente.
SoundCraft e PhotoCraft non sono ancora pronte: il probe si fermava
prima dell'operazione perché leggeva l'ultima parola del banner
`--version` (rispettivamente `x86_64)` e `2026-12-10)`) anziché la versione.

In QA-CREATIVE-M8 Qwen UD-Q6_K_XL ha chiamato una volta
`creative_app graphics.title_card` con EffectCraft esplicito, senza fallback.
Risultato tool: successo, `assets/generated/effectcraft-qa-m9c-title/title.ecproj`
(32.472 byte), `title.png` (13.873 byte), dimensioni 640×360.
Un successivo comando di sola lettura ha verificato entrambi i file e
Pillow ha riportato PNG RGBA. Questo prova il percorso reale app/tool,
non l'adozione del titolo nella timeline; nessun controllo percettivo
del titolo. Nessuna modifica al trailer Drogo.

Correzione: estrazione della versione semantica completa dal banner,
mantenendo il confronto esatto con il pin e il controllo dell'exit code;
prerelease, build custom e release diverse rifiutate. I test su banner
sono fixture rappresentative dei suffissi osservati, non copie esatte
dell'output upstream. 25 test specialty passati, tre prove con archivio
ufficiale saltate sul cloud. Ruff OK. Serve riavviare il backend e
verificare nuovamente entrambe le app; gli archivi sono già installati
e non devono essere riscaricati. Non dichiarare pronto SoundCraft o
PhotoCraft finché il probe non supera la vera operazione di media.

### Collaudo reale C dopo la correzione del parser — 21 dicembre 2026

Commit in esecuzione sul PC: dd406708. I tre probe in sandbox mostrano
Pronto (SoundCraft 0.21.0, PhotoCraft 0.24.6, EffectCraft 0.27.0).
Con Qwen UD-Q6_K_XL nella chat di QA-CREATIVE-M8:

- SoundCraft: due toni sintetici, 440 e 660 Hz, PCM mono 16 kHz, di un
  secondo, livelli -6 e -12 dB. Il vero tool `audio.mix` ha prodotto
  `assets/generated/soundcraft-qa-m9c-mix/mix.scraft` e `mix.wav`.
  Misure del tool: 1.0 s, 2 canali, -20.93 LUFS, -18.14 dB peak.
  Verifica letta direttamente dal tool terminale: WAV 192690 byte,
  stereo s16le 48 kHz, max abs 4061, 95936 campioni non nulli.
  Il primo script di controllo assumeva erroneamente mono; il secondo
  ha verificato il file con il numero di canali corretto.
- PhotoCraft: `photo.sharpen`, intensità 30 sulla prima PNG sintetica
  del progetto, ha scritto `assets/generated/photocraft-qa-m9c-sharpen/image.pcraft`
  (2518247 byte) e `image.png` (854409 byte). PNG RGB 1024×576,
  252999/589824 pixel diversi dall'originale (mean diff 0.7051, max 34),
  verificati direttamente dalla console di sola lettura.
- EffectCraft: già passato nel test precedente. Entrambi i nuovi
  tool hanno restituito il successo con l'app richiesta, senza fallback.

Tutte e tre le **capacità di base** sono collaudate su PC e accessibili da
Qwen. Nessuna valutazione estetica fotografica né controllo d'ascolto
del mix, nessun asset adottato automaticamente, nessun cambiamento
al trailer reale. Nessuna conclusione sulla produzione parallela.

### Incremento D — registrazione esplicita di risultati specializzati

Il parametro opzionale booleano `register_asset: true` di
`creative_app` permette di registrare il media esportato come nuovo
asset con ID, tipo, hash, dimensione e provenienza `processing`:
editor/versione, capacità, parametri, ID/percorso/hash di ogni input,
percorso/hash del progetto modificabile ed evidenze misurate dal tool.
Si aggiunge un unico asset dopo il render verificato e la chiusura
dell'app; l'output modificabile rimane nello stesso bundle.
Le operazioni senza il flag continuano a produrre copie non registrate.
I registri concorrenti sono serializzati, con il controllo di versione
del manifesto; input cambiati o non registrati sono rifiutati.
Il flag non modifica scene, timeline, fasi, approvazioni o consegna;
l'aggiunta al catalogo modifica conservativamente il digest usato dalle
verifiche di produzione, quindi può invalidare QC e bozze precedenti.
Per usarlo nello storyboard serve una scelta separata dell'asset ID.

Il mix registrato accetta soltanto audio originali importati, non
audio generati o derivati: la futura adozione di mix contenenti voce
generata dovrà tenere la provenienza di ogni take e le autorizzazioni.
Il mix indipendente non registrato rimane disponibile. Non va aggirata
questa restrizione importando come originali take clonati per eludere
l'autorizzazione. Il titolo PNG è disponibile come immagine, non è
ancora una sovrapposizione animata alla timeline.

Nella scheda Risorse si vedono l'editor, la versione, la capacità,
il percorso del progetto modificabile e l'ID del nuovo asset. Test
mirati: 28 passati, 3 skip (archivi opt-in); 9 test UI, ESLint,
TypeScript, Ruff e formatter OK. Regressione Creative Studio più ampia:
157 passati, 10 skip, 11 deselezionati per i test sandbox già falliti
sul cloud (nessuna modifica alle protezioni o ai test CI). Le prove con registrazione dei tre bundle sono eseguite
con MCP simulato, inclusi rifiuti di input non registrato, voce derivata,
modifiche degli input e bandiera non booleana. Collaudo reale del flag
da eseguire dopo l'aggiornamento; verificare anche la resa delle bozze.

### Prova reale D — 21 dicembre, dopo aggiornamento

In QA-CREATIVE-M8 (non nel trailer reale), dall'interfaccia locale
Brave, Qwen UD-Q6_K_XL ha chiamato tutti e tre gli editor con
`register_asset: true`, senza fallback. Due toni sintetici preesistenti
sono stati importati come originali di prova tramite Risorse; non era
voce clonata.

| Asset | App/versione | Output verificato |
|---|---|---|
| photocraft-qa-m9d-photo | PhotoCraft 0.24.6 | PNG 1024×576, 854409 byte |
| effectcraft-qa-m9d-title | EffectCraft 0.27.0 | PNG 640×360, 9894 byte |
| soundcraft-qa-m9d-mix | SoundCraft 0.21.0 | WAV stereo 1 s, 192690 byte, -20.93 LUFS, picco -18.14 dB |

Dai risultati effettivi dei tool e dalla console Python di sola
lettura: nove SHA-256 concordanti (3 media, 3 progetti editabili, 3
input); nessun asset assegnato alle scene. In Risorse: provenienza e
ID visibili per tutti e tre; entrambe le immagini decodificate alle
dimensioni attese e WAV con duration=1, readyState=4. Verifica
originali separata: ok 4, missing/changed/unknown/problems tutti 0.
Nessuna valutazione di ascolto o qualità estetica è certificata.

### Incremento E — reframing esplicito delle varianti

`creative_pipeline action=variant` accetta `framing=contain|cover`.
Il default rimane contain e conserva la resa delle bozze esistenti.
Cover è un ritaglio centrale deliberato (non riconoscimento del
soggetto né tracking), che riempie il frame senza stretching. Il
formato deve comunque essere approvato. Titoli e audio rimangono
indipendenti dal ritaglio. Il montaggio principale non cambia.
La scelta viaggia da media.json a OTIO, progetto editabile e manifesto
della variante; in UI appare Adatta al fotogramma / Ritaglio centrale.
Le vecchie varianti senza il campo vengono lette come contain.

- FFmpeg: crop al rapporto visibile (SAR incluso) prima di scalare
  alla risoluzione finale, così non si creano frame intermedi enormi.
- FilmCraft: usa il comando nativo `clip.fillFrame`, presente nel
  sorgente del tag v0.21.1; stessa classificazione edit di
  `clip.fitToFrame` e stesso controllo in headless e desktop.
  Se l'app non supporta il comando, non avviene un fallback silenzioso.
- Il test sintetico confronta pixel reali di due film FFmpeg, con
  bande nere nel contain e centro colorato a tutta altezza nel cover.
  Test degli adattatori FilmCraft headless e desktop con MCP simulato.
  Collaudo reale FilmCraft/FFmpeg sul PC da fare dopo aggiornamento,
  senza certificare automaticamente i draft.

Correzione indipendente FFmpeg: `test_a_film_is_cut_checked_and_kept`
falliva anche con il file di main verificato allo SHA remoto
(30.183 anziché 30 fps medi con FFmpeg 7.1.6). Il concat può produrre
timestamp non costanti anche quando ogni clip passa da un filtro fps;
ora l'encoder video riceve esplicitamente il frame rate richiesto
dopo il concat. Il test originale, invariato, passa.

Verifiche locali: regressione Creative Studio 163 passati, 11 skip,
11 deselezionati per vincoli sandbox noti; 6 errori di setup desktop
per dipendenza diceware mancante, poi risolti installando la versione
dichiarata dal progetto (6 passati, 1 skip nel rerun desktop).
Dopo la correzione CFR, 22/22 test media e 9/9 test mirati framing,
inclusi i due export FFmpeg completi su fixture sintetiche,
passati. 9 test UI, ESLint, TypeScript, Ruff e formatter OK.
Nessuno skip o filtro è stato aggiunto a GitHub CI; i test sandbox
completi e FilmCraft reale rimangono da eseguire.

### Prossimi passi M9 (per Claude o GPT)

1. Installazione e prove base dei tre editor completate; anche
   registrazione reale Qwen e anteprime verificate.
   Collaudare le nuove varianti cover sul PC, con i due motori.
   Provare la scelta del media registrato in una nuova scena sintetica,
   senza alterare la consegna esistente. Per SoundCraft usare originali
   di test importati, non take vocali generati.
2. Integrare nel direttore la scelta degli asset lavorati, la provenienza
   transitiva e il consenso per il mix di voce e musica autorizzate e
   almeno un effetto animato reale. Il primo reframing centrale è
   implementato; restano tracking del soggetto e confronto percettivo
   di titoli e audio dei motori.
3. Espandere la gestione delle sequenze: edit indipendente, QC e
   certificato per ciascun draft, recupero dei draft in building dopo
   arresto. Le varianti si producono dalla chat e si osservano nella
   nuova scheda; non sono consegne approvate.
4. Provare tre specialisti concorrenti (non solo due render contemporanei),
   integrazione delle nuove applicazioni e trailer da 90 secondi con
   formati 16:9, 9:16 e 1:1. Solo allora chiudere M9 e registrare i dati reali.
   Conservare le regole LAN e non disabilitare aggiornamenti o CI.
