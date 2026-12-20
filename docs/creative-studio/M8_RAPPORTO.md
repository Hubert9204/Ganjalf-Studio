# M8 — Promo reale, collaudo di produzione (in corso)

Piano originale recuperato il 20 dicembre 2026 dalla conversazione Claude
documento privato «Ganjalf Creative Studio — piano di implementazione».
M8 dipende da M3, M6 e M7. Non prevede funzionalità nuove: produzione completa,
correzione dei difetti e rapporto. M9 è una milestone separata.

## Criteri di accettazione (dal piano)

- Promo di 15–30 s con materiali dell'utente: video, immagini, musica, logo,
  titoli, transizioni, cartello finale e voce facoltativa.
- Controllo qualità riuscito e approvazione umana del film consegnato.
- Impronte degli originali uguali prima e dopo la produzione.
- Almeno una modifica manuale sul desktop mantenuta dagli agenti.
- Interruzione intenzionale a metà produzione, ripresa senza perdita di lavoro.
- File in renders/ e progetto riapribile/editabile; tempi, GPU e costi misurati.
- Nessun arretramento di rete LAN/remota, collegamento dei dispositivi,
  permessi, provider e protezione degli originali.

## Preparazione sul PC reale

Creato il progetto separato `QA-CREATIVE-M8`, attivato Creative Studio,
tutte le sei fasi da fare, nessun asset importato. I quattro tipi di media
ereditano il routing «Solo locale» e non hanno provider remoto configurato;
limiti progetto e mensile 0 USD, spesa account mostrata 0 USD.
In attesa della scelta materiali e dell'avvio del dispositivo desktop.
Non avviata alcuna generazione né autorizzata alcuna spesa. Non alterati i
precedenti progetti QA-CREATIVE-1 e QA-CREATIVE-M7.

## M9 (non iniziata)

Il piano prevede EffectCraft, SoundCraft e PhotoCraft; più sequenze,
versioni 16:9 / 9:16 / 1:1, tre specialisti concorrenti e trailer da 90 s.
La sostituibilità FilmCraft/FFmpeg va dimostrata cambiando solo preferenza,
senza cambiare agenti e pipeline. M9 dipende dal collaudo M8.

## Sopralluogo con materiale reale e difetto emerso (20 dicembre 2026)

Il progetto reale scelto dall'utente è distinto dal progetto QA vuoto.
Il modello locale ha inventariato con ffprobe 46 riprese, una foto e due
brani; ha creato inventario e contact sheet dentro qc/ e ha invocato
view_image sui fotogrammi. La scelta dei segmenti è ancora in corso.
LAN risulta online con autenticazione; il dispositivo desktop associato
risulta offline. Non sono stati aperti tunnel pubblici né ampliati permessi.

Difetto M8: il direttore generava una traccia per ogni voce ma non aveva
un contratto per la colonna sonora; inserirla direttamente nell'OTIO non
sopravviveva alla ricostruzione delle scene prima di QC/consegna.
Aggiunta musica opzionale nello storyboard: asset audio registrato, punto
di ingresso nel brano, posizione sul montaggio, durata e guadagno lineare.
Il fingerprint comprende la musica quando presente (nessuna invalidazione
delle vecchie approvazioni senza musica); il pannello di approvazione mostra
il brano e i parametri. L'assemblatore ripristina la traccia a ogni passaggio.
Il direttore accetta anche i guadagni iniziali delle riprese e delle voci.
Il caso senza voce ma con musica non salta la fase sound.

Verifica locale: 7 test soundtrack superati, inclusi OTIO, fingerprint,
input non validi e un vero MP4 FFmpeg sintetico con misurazione del silenzio
prima/dopo e audio nel tratto previsto. Typecheck frontend e Ruff OK.
La suite pipeline completa prima dell'ultimo test: 19 passati, 1 saltato,
4 bloccati per OS_ISOLATION_UNAVAILABLE (socket negato dalla macchina di
collaudo); stesso errore dei test di esportazione precedenti alla modifica.
Da verificare su GitHub e su PC reale: FilmCraft, mix effettivo con voce e
brano, protezione degli originali, interruzione/ripresa e approvazioni.
Non dichiarare M8 conclusa fino alla consegna reale. Non sono stati
trasferiti file, fotogrammi o voci del progetto al repository.

## Collaudo del trailer reale — esito intermedio (20 dicembre 2026)

- Cinque voci italiane generate con Chatterbox locale, asset WAV registrati
  con SHA-256; nessun costo remoto. I riferimenti voce sono stati collegati
  al manifest per mezzo di uno script di progetto perché creative_scene non
  era esposto nella chat del direttore. Non è il percorso desiderato.
- Primo render con loudness -23 LUFS; il QC ha rilevato un difetto. L'editor
  ha salvato i nuovi guadagni nelle scene, poi ha esportato più volte dalla
  timeline applicativa non aggiornata. Dopo arresto del tentativo e ripresa
  da una nuova chat, il direttore ha riassemblato dal manifest persistito.
  Il nuovo renders/draft.mp4 (73 MB) ha superato i controlli misurabili:
  zero difetti, zero avvisi. Confermata la presenza della base musicale nel
  PCM del render con confronto quantitativo; non equivale a prova d'ascolto.
- Revisione visiva non certificata: `specialists.py` assegna al QC Read,
  Glob, CreativeCheck, CreativeApp e sostiene erroneamente che read_file
  mostri un'immagine. `agents.py` non mappa view_image nel toolset e usa
  `_strip_images` sui risultati. Renderizzare o leggere metadati non dà
  accesso ai pixel al modello. Il QC ha dichiarato incomplete le regole
  dipendenti dai pixel; il supervisore ha riprovato con Programmatore,
  ripetendo analisi numeriche per oltre 30 minuti. Per un task incapace di
  vedere le immagini occorre un esito esplicito, non un fallback generico.
- In `director.py`, `quality()` ignora il report restituito da `self.plan`
  nello step by_eye e lo marca come eseguito. Distinguere verificato,
  fallito, impossibile e da approvare manualmente; non certificare un QC
  visivo incompleto come superato, e non ripetere involontariamente QC
  tecnico o generazioni già persistite. Aggiungere test con esito incompleto.
- read_file ha rifiutato percorsi fuori progetto, mentre terminal ha letto
  file del checkout backend fuori dalla cartella del trailer. Verificare
  le impostazioni del sandbox e l'eventuale differenza intenzionale fra
  lettura dei tool e lettura del processo shell; nessuna prova di scrittura
  esterna effettuata in questa fase. Proteggere gli originali e non alterare
  l'accesso LAN/remoto autorizzato.
- GitHub commit 70d8287f95daddf26c36f47a54631ad800860887: 15 workflow riusciti,
  uno macOS saltato, nessun fallimento; inclusi Backend CI (g-l e rest) e
  llama.cpp build + smoke. La CI verde non certifica la prova visiva reale.

La consegna definitiva e l'approvazione umana non sono ancora verificate
al momento di questa nota. Non chiudere M8 né iniziare M9 soltanto in base
al QC misurabile. Nessun materiale multimediale privato è stato copiato
nel repository.

## Correzioni dopo l'interruzione del collaudo

Ho confrontato i due MP4 del collaudo (30 s, 1280×720) a livello visivo.
Il titolo finale chiaro sullo sfondo roccioso chiaro era poco leggibile.
Non ho effettuato una prova d'ascolto percettiva; la verifica audio
precedente era strumentale.

- FilmCraft headless e desktop applicano un contorno scuro esterno sul
  testo bianco, usando `graphics.newText` con `newClip` e
  `graphics.set` per il layer appena creato. Parametri confermati
  nel sorgente e nella documentazione FilmCraft v0.21.1
  (`docs/graphics.md`, `crates/engine/src/graphics.rs`).
  FFmpeg già usa un contorno. Non è stato cambiato alcun originale.
- Il direttore espone creative_scene in chat; gli specialisti intervengono
  sul manifest, non fanno export autonomi e non possono ripiegare sul
  Programmatore o su un piano libero quando si bloccano. Il direttore
  riassembla dopo ogni correzione tecnica.
- Una voce troppo lunga per la scena viene rifiutata, e il cambio del
  testo invalida la vecchia registrazione. QC identifica anche i take
  sovradimensionati provenienti da manifest precedenti.
- Il QC produce contact sheet dai fotogrammi estratti dal vero draft.
  L'agente QC ha ViewImage, è in sola lettura e riceve pixel effettivi
  soltanto da view_image; niente base64 nei log. Serve un modello locale
  vision-capable con ingresso immagini abilitato. Il supervisore esige
  prova dell'invio di tutte le pagine e non fa fallback/replan. Il QC ha
  un budget di 12 round/180 s e richiede un verdetto JSON per ciascuna
  regola. Una regola fallita o non verificata blocca la consegna,
  mantiene il draft e produce un report esplicito, non un falso successo.
- La consegna richiede un certificato SHA-256 del draft e un digest delle
  impostazioni di produzione. Copia gli stessi byte verificati, senza
  riesportarli; se cambiano, obbliga a rifare il QC. La revisione nuova
  non riprende il vecchio piano by-eye interrotto.
- Test locali: 219 passati, 2 saltati nella regressione pipeline,
  supervisore, evidence e reviewer. I render sintetici in questa suite
  usano un harness di test temporaneo FFmpeg diretto perché l'ambiente
  di collaudo non permette i socket del sandbox; nessun bypass in
  produzione. Altri quattro test mirati dell'adattatore/app passati.
  Due test mock del modello vision passati (con/senza pixel).
  Ruff OK. Nella suite aggiuntiva 129 passati, 2 saltati, quattro errori
  ambientali (fastmcp non installato e proxy SOCKS senza socksio).
- CI dell'ultimo commit prima di queste modifiche: 15 workflow riusciti,
  1 saltato, 0 fallimenti. Nuova CI da verificare dopo il push.

Per Claude: M8 rimane in corso fino a una nuova prova completa sul PC;
verificare visivamente il nuovo contorno e che il caricamento effettivo
del modello consenta input immagine, ascolto di musica/voce, continuità
e tempi, approvazione umana, hash originali e modifica desktop mantenuta.
Nessuna pretesa di aver eseguito FilmCraft reale in questo ambiente.
Non disattivare la LAN, la CI, gli aggiornamenti llama.cpp o i controlli
della sandbox; non pubblicare asset personali del progetto.

## Ripresa sul PC dopo il commit e0f34f7 (20 dicembre 2026)

- Qwen Q6 locale con Vision attiva; dopo il riavvio storyboard approvato,
  nove scene, cinque voci e colonna sonora sono rimasti persistenti.
- Il direttore ha riaperto correttamente QC, creato i due contact sheet e
  misurato un difetto reale: la voce di s7 era lunga 3,32 s su una scena
  da 3 s. Nessuna consegna, zero avvisi. Quindi la nuova misurazione
  della durata ha funzionato realmente, non solo nei test.
- Difetto ulteriore: la chiave di piano `fix1` era riutilizzata tra
  tentativi. `Run.plan` ha ripreso il piano interrotto per il loudness,
  con lo specialista originario sostituito in precedenza da general-purpose,
  anziché creare quello nuovo per creative-voice. La traccia del tentativo
  documenta cinque chiamate di sola lettura; interrotto intenzionalmente
  prima di qualsiasi modifica registrata da tale agente. Nessuna consegna.
- Correzione: firma delle istruzioni e degli agenti associata al piano,
  confronto con le attività effettivamente persistite prima della ripresa.
  I piani legacy senza firma sono ricreati, riutilizzando gli asset già
  presenti. Ogni round di correzione di un nuovo QC crea sempre un piano
  nuovo e si ferma se non è cambiata nessuna scena, senza esportazioni
  identiche ripetute. Anche action status indica QC da rifare quando il
  controllo precedente è privo del certificato richiesto.
- Verifica locale: 10 test mirati passati; 115 passati e 1 saltato nella
  regressione pipeline/supervisore (harness FFmpeg diretto per i soli
  fixture sintetici, stesso limite del sandbox cloud già documentato).
  Ruff OK. Riprova reale necessaria per la rigenerazione vocale, la
  revisione visiva e la consegna. Nessun materiale personale pubblicato.
