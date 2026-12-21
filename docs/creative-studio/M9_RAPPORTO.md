# M9 — estensione Creative Studio: incrementi A, B e C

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

### Prossimi passi M9 (per Claude o GPT)

1. Installazione completata. Ripetere i probe SoundCraft/PhotoCraft
   dopo la correzione del parser, poi collaudare i comandi con Qwen su
   input sintetici mantenendo intatti gli originali. EffectCraft
   già collaudato per il titolo statico; controllarne anche la resa.
2. Integrare l'adozione esplicita dei nuovi asset e la provenienza nel
   direttore, il mix di voce e musica autorizzate e almeno un effetto
   animato reale. Migliorare il reframing verticale e confrontare
   percettivamente titoli e audio dei motori.
3. Espandere la gestione delle sequenze: edit indipendente, QC e
   certificato per ciascun draft, recupero dei draft in building dopo
   arresto. Le varianti si producono dalla chat e si osservano nella
   nuova scheda; non sono consegne approvate.
4. Provare tre specialisti concorrenti (non solo due render contemporanei),
   integrazione delle nuove applicazioni e trailer da 90 secondi con
   formati 16:9, 9:16 e 1:1. Solo allora chiudere M9 e registrare i dati reali.
   Conservare le regole LAN e non disabilitare aggiornamenti o CI.
