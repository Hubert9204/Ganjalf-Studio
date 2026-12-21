# M9 — estensione Creative Studio: incremento A (motore e varianti)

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

### Prossimi passi M9 (per Claude o GPT)

1. Collaudare su PC il cambio di sola preferenza FilmCraft/FFmpeg sul
   medesimo storyboard, con due sequenze separate, confrontare risoluzione,
   durate, audio e titoli. Non cambiare agenti o pipeline per farlo riuscire.
2. Integrare EffectCraft, SoundCraft e PhotoCraft attraverso capacità
   tipizzate, non tramite comandi arbitrari dell'agente. Verificare release
   e checksum, capacità, contratto MCP in headless, isolamento degli
   originali e permessi minimi di lettura/scrittura prima di pubblicizzare
   ogni app come funzionante. Nessuna installazione fittizia o sostituzione
   silenziosa della suite.
3. Espandere la gestione delle sequenze: elenco/anteprima nell'interfaccia,
   edit indipendente, QC e certificato per ciascun draft, recupero dei draft
   in building dopo arresto. Attualmente le varianti si producono dalla chat
   e si guardano dalla cartella del progetto; non sono consegne approvate.
4. Provare tre specialisti concorrenti (non solo due render contemporanei),
   integrazione delle nuove applicazioni e trailer da 90 secondi con
   formati 16:9, 9:16 e 1:1. Solo allora chiudere M9 e registrare i dati reali.
   Conservare le regole LAN e non disabilitare aggiornamenti o CI.
