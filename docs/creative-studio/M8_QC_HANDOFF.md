# M8 — Nota tecnica per il prossimo agente

Il collaudo di ripresa ha confermato il nuovo piano creative-voice, la
sostituzione di un take troppo lungo, la riassociazione alla scena e il
superamento dei controlli tecnici sul nuovo draft. La revisione visiva ha
ricevuto le immagini, ma ha raggiunto il limite prima del verdetto.
Il direttore ha bloccato correttamente la consegna.

Correzioni:
- La riparazione della voce riutilizza la voce del take precedente quando
  non è specificata una voce nel brief. Se manca un riferimento necessario,
  non seleziona un'altra voce per supposizione.
- Il revisore riceve il contesto di produzione e le misure dal direttore,
  trova le contact sheet con view_image, può richiedere un batch aggiuntivo
  di fotogrammi e deve poi dare il verdetto senza altri tool. Nessuna
  evidenza mancante è considerata una verifica superata.
- La UI distingue esito tecnico, visivo e motivi di una consegna bloccata.
- Corretto il drift di formattazione tramite il formatter ufficiale del repo.
  Verifiche: 119 test pipeline/supervisore passati, 1 saltato (fixture
  sintetiche FFmpeg con harness di test); 16 test formatter passati;
  Ruff e typecheck OK; 4 test frontend Creative Studio passati.

M8 non è ancora chiusa. Ripetere il collaudo dopo il riavvio, verificare
il verdetto strutturato, la consegna del draft verificato e la revisione
umana di qualità visiva e sonora. Non disabilitare CI, LAN, aggiornamenti
llama.cpp o sandbox; non pubblicare asset privati.

## 21 dicembre — secondo collaudo di ripresa

La revisione ha finalmente prodotto un verdetto strutturato. Il draft ha
superato il controllo tecnico; il revisore ha verificato la leggibilità dei
titoli e le regole visive, ma ha segnalato un conflitto fra i guadagni
espliciti del mix e la correzione di loudness, e non poteva certificare
le impostazioni vocali dai pixel. La consegna è rimasta bloccata.

Correzione:
- Regole opzionali di guadagno lineare: `video_gain_min`,
  `video_gain_max`, `voice_gain`, `music_gain`; riconosciuta anche
  la formulazione precedente esplicita IT/EN. Le regole ambigue restano
  da esaminare, non vengono eliminate. Ripristinare i guadagni scena
  conformi (preferire il valore precedente in cronologia); non modificare
  la colonna sonora approvata. Registrare le correzioni nella cronologia.
- Mastering del solo audio combinato, dopo l'export, con FFmpeg
  in sandbox, video copiato senza ricodifica, limiter e nuova misura
  LUFS; se fallisce conservare l'export originale e non dichiarare
  riuscita la normalizzazione. Il certificato del draft rimane obbligatorio.
- Controllare le regole per tipologia di evidenza: pixel per i requisiti
  visivi; parametri registrati e provenienza per modello, lingua e mix.
  Non dichiarare verificati ascolto, pronuncia, dinamica, consenso alla
  clonazione o fatti storici in assenza delle rispettive evidenze.
- GitHub sul commit precedente ha concluso 16 workflow con successo,
  1 saltato (Mac); nessun workflow fallito.
- Test di regressione: 123 passati, 1 saltato con harness di solo test
  su media sintetici; il probe di isolamento del runner cloud è bloccato
  dal suo ambiente. Prova FFmpeg reale su segnale sintetico: video hash
  invariato, loudness corretto, export preservato in caso di errore.
  Cinque test mirati finali, quattro test UI, typecheck e Ruff: OK.
  Nuova CI GitHub e nuova prova live sul PC ancora da verificare.

M8 ancora in corso. Non approvare al posto dell'utente né trasformare
un controllo non verificato in un successo; in particolare l'ascolto e
l'approvazione umana del film vanno provati separatamente.
